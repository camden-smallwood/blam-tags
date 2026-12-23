//! Halo CE's fog screen as it moves with the camera (the per-window state at
//! MCC `0x563B360`): the wind (`rasterizer_environment_fog_screen_wind_update`
//! MCC `0x84B340`), the frame-to-frame motion, the layers recycled as the eye
//! walks through them and turned as it rolls, and each frame's layer
//! transforms and weights. The settings and the eye density are
//! [`render_fog_halo1`](crate::render::render_fog_halo1)'s; the renderer draws
//! the screen.

use blam_tags::math::real_math::{dot as dot3, unit2_or_x};

use crate::math::random_math::Random;
use crate::render::render_fog_halo1::{FogScreen, SLOT_PHASE};
use crate::render::render_view::{View, view_frame_of};

/// The seed the state's generator starts from (the game's is the local,
/// non-deterministic seed; any start gives the same kind of picture).
pub const FOG_SCREEN_SEED: u32 = 0x1234_5678;

/// A rigid world-to-view map: rows right, up, back (`render_camera_build_frustum`
/// MCC `0x827C90`: z is −forward), and the eye.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewFrame {
    pub axes: [[f32; 3]; 3],
    pub eye: [f32; 3],
}

impl ViewFrame {
    pub fn of(view: &View) -> Self {
        let frame = view_frame_of(view);
        Self { axes: [frame.right, frame.up, frame.forward.map(|x| -x)], eye: frame.eye }
    }

    /// The map applied to a world vector.
    fn linear(&self, v: [f32; 3]) -> [f32; 3] {
        self.axes.map(|axis| dot3(axis, v))
    }

    /// The inverse's linear part applied to a view vector.
    fn unlinear(&self, v: [f32; 3]) -> [f32; 3] {
        std::array::from_fn(|k| self.axes[0][k] * v[0] + self.axes[1][k] * v[1] + self.axes[2][k] * v[2])
    }
}

/// `M = world_to_view(now) ∘ translate(wind) ∘ world_to_view(previous)⁻¹`, as
/// its linear part applied to a view vector and its translation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameMotion {
    pub now: ViewFrame,
    pub previous: ViewFrame,
    pub wind: [f32; 3],
}

impl FrameMotion {
    pub fn vector(&self, v: [f32; 3]) -> [f32; 3] {
        self.now.linear(self.previous.unlinear(v))
    }

    pub fn translation(&self) -> [f32; 3] {
        let moved: [f32; 3] = std::array::from_fn(|k| self.previous.eye[k] + self.wind[k] - self.now.eye[k]);
        self.now.linear(moved)
    }

    pub fn point(&self, p: [f32; 3]) -> [f32; 3] {
        let v = self.vector(p);
        let t = self.translation();
        [v[0] + t[0], v[1] + t[1], v[2] + t[2]]
    }
}

/// The wind: state offsets +44..+76.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct FogWind {
    pub dir: [f32; 2],
    pub speed: f32,
    pub target_dir: [f32; 2],
    pub target_speed: f32,
    pub time_of_last_change: f64,
    pub period: f32,
    pub last_tick: Option<i64>,
}

/// What one frame's screen draws.
#[derive(Debug, Clone, PartialEq)]
pub struct FogScreenFrame {
    /// The fog palette definition whose map supplies the bitmap pages.
    pub map_index: usize,
    /// `XFORM_X[i]`, `XFORM_Y[i]` (c13 + 2i, c14 + 2i).
    pub xform_x: [[f32; 4]; 4],
    pub xform_y: [[f32; 4]; 4],
    /// Per layer the map's R, G, B weights (`weights[i]`; zero past the
    /// layer count).
    pub weights: [[f32; 3]; 4],
    /// Per layer the `map` bitmap it samples.
    pub bitmaps: [usize; 4],
    pub layers: usize,
    /// c4: the screen's `color`, else the planar fog's.
    pub color: [f32; 3],
    /// `(near distance, far distance, near density / far density)`.
    pub gradient: [f32; 3],
    /// Not `no texture-based falloff`: the ramp reads the density map.
    pub texture_falloff: bool,
    pub no_environment_multipass: bool,
    pub no_model_multipass: bool,
    pub equal_densities: bool,
}

impl FogScreenFrame {
    /// Sapien c10: `(forward · (point - eye) - near) / (far - near)`.
    pub fn gradient_plane(&self, view: &View) -> [f32; 4] {
        let [near, far, _] = self.gradient;
        let camera = view_frame_of(view);
        let scale = if far == near { 0.0 } else { (far - near).recip() };
        let [x, y, z] = camera.forward.map(|axis| axis * scale);
        [x, y, z, -(dot3(camera.forward, camera.eye) + near) * scale]
    }
}

/// The per-window state (80 bytes at MCC `0x563B360`).
#[derive(Debug, Clone, PartialEq)]
pub struct FogScreenState {
    pub layer_index: u16,
    pub rotation: f32,
    pub z: f32,
    pub offsets: [[f32; 2]; 4],
    pub wind: FogWind,
    pub previous: Option<ViewFrame>,
    pub random: Random,
    /// The game time of the last step (the frame's seconds are the
    /// difference).
    pub last_time: Option<f64>,
}

impl Default for FogScreenState {
    /// A window that has not drawn yet.
    fn default() -> Self {
        Self::new(FOG_SCREEN_SEED)
    }
}

impl FogScreenState {
    pub fn new(seed: u32) -> Self {
        Self { layer_index: 0, rotation: 0.0, z: 0.0, offsets: [[0.0; 2]; 4], wind: FogWind::default(), previous: None, random: Random(seed), last_time: None }
    }

    /// `rasterizer_environment_fog_screen_wind_update` (MCC `0x84B340`), at
    /// most once a game tick (30 a second); the frame's wind displacement
    /// `(dir.x, dir.y, 0) × speed × frame seconds`.
    fn wind_step(&mut self, screen: &FogScreen, time: f64, dt: f32) -> [f32; 3] {
        if screen.wind_velocity.1 <= 0.0 {
            return [0.0; 3];
        }
        let tick = (time * 30.0).floor() as i64;
        if self.wind.last_tick != Some(tick) {
            self.wind.last_tick = Some(tick);
            let w = screen.wind_acceleration_weight;
            let wind = &mut self.wind;
            wind.dir = unit2_or_x([wind.dir[0] * (1.0 - w) + wind.target_dir[0] * w, wind.dir[1] * (1.0 - w) + wind.target_dir[1] * w]);
            wind.speed = wind.speed * (1.0 - w) + wind.target_speed * w;
            if time - wind.time_of_last_change >= f64::from(wind.period) {
                let p = self.random.unit().powf(1.0 - screen.wind_perpendicular_weight);
                let sign = if self.random.non_negative() { 1.0 } else { -1.0 };
                let wind = &mut self.wind;
                let [x, y] = wind.dir;
                wind.target_dir = unit2_or_x([x * (1.0 - p) - y * sign * p, y * (1.0 - p) + x * sign * p]);
                wind.target_speed = self.random.range(screen.wind_velocity.0, screen.wind_velocity.1);
                self.wind.time_of_last_change = time;
                self.wind.period = self.random.range(screen.wind_period.0, screen.wind_period.1);
            }
        }
        let wind = &self.wind;
        [wind.dir[0] * wind.speed * dt, wind.dir[1] * wind.speed * dt, 0.0]
    }

    /// One frame from `view` at game time `time` (seconds),
    /// with `map_bitmaps` bitmaps in the map and eye density `density`;
    /// `None` when the depth fraction falls outside `[0, 1)` ("base z
    /// failure": the pass is skipped).
    pub fn step(&mut self, screen: &FogScreen, view: &View, time: f64, density: f32, map_bitmaps: usize, planar_color: [f32; 3]) -> Option<FogScreenFrame> {
        let count = usize::from(screen.layer_count.clamp(1, 4));
        let now = ViewFrame::of(view);
        if self.previous.is_none() {
            // The one-time initialization: offsets for the layers of the fog
            // active then, the previous view the current one.
            let Self { offsets, random, .. } = self;
            for offset in offsets.iter_mut().take(count) {
                *offset = [random.unit(), random.unit()];
            }
        }
        let previous = self.previous.unwrap_or(now);
        let dt = self.last_time.map_or(0.0, |last| (time - last).max(0.0) as f32);
        self.last_time = Some(time);
        let wind = self.wind_step(screen, time, dt);
        let motion = FrameMotion { now, previous, wind };
        self.previous = Some(now);

        let (near, far) = screen.distance;
        let spacing = (far - near) / count as f32;
        let [w, h] = view.size.map(|side| side.max(1) as f32);
        let aspect = h / w;
        // tan(fov / 2) from the projection's y scale.
        let tan_half = 1.0 / view.projection[1][1].abs().max(1e-6);
        let k = (screen.map_scale * 0.5) / (tan_half * aspect * far);
        let x_axis = motion.vector([1.0, 0.0, 0.0]);
        self.rotation += x_axis[1].atan2(x_axis[0]) * screen.rotation_multiplier;
        let (sn, cs) = self.rotation.sin_cos();
        let count16 = count as u16;
        if far - near > 0.01 {
            self.z -= screen.zoom_multiplier * motion.translation()[2] / spacing;
            let n = self.z.floor();
            if n > 0.0 {
                let slot = usize::from(self.layer_index.wrapping_sub(1) % count16);
                self.offsets[slot] = [self.random.unit(), self.random.unit()];
            }
            if n < 0.0 {
                let slot = usize::from(self.layer_index % count16);
                self.offsets[slot] = [self.random.unit(), self.random.unit()];
            }
            self.layer_index = self.layer_index.wrapping_sub(n as i32 as u16) % count16;
            self.z -= n;
            if !(0.0..1.0).contains(&self.z) {
                return None;
            }
        }
        // Animation per slot.
        let mut fraction = [0.0f32; 4];
        let mut slot_bitmap = [0usize; 4];
        for (j, phase) in SLOT_PHASE.iter().enumerate() {
            if screen.animation_period > 0.0 {
                let x = map_bitmaps as f64 * f64::from(*phase) + time / f64::from(screen.animation_period);
                fraction[j] = (x - x.floor()) as f32;
                slot_bitmap[j] = (x.floor() as i64).rem_euclid(map_bitmaps.max(1) as i64) as usize;
            } else {
                slot_bitmap[j] = j % map_bitmaps.max(1);
            }
        }
        let mut frame = FogScreenFrame {
            map_index: 0,
            xform_x: [[0.0; 4]; 4],
            xform_y: [[0.0; 4]; 4],
            weights: [[0.0; 3]; 4],
            bitmaps: [0; 4],
            layers: count,
            color: screen.color.unwrap_or(planar_color),
            gradient: [near, far, if screen.density.1 != 0.0 { screen.density.0 / screen.density.1 } else { 0.0 }],
            texture_falloff: !screen.no_texture_based_falloff,
            no_environment_multipass: screen.no_environment_multipass,
            no_model_multipass: screen.no_model_multipass,
            equal_densities: screen.density.0 == screen.density.1,
        };
        for i in 0..count {
            let slot = (i + usize::from(self.layer_index)) % count;
            let f = fraction[slot];
            let dist = (i as f32 + self.z) * spacing + near;
            let t = if far != near { (dist - near) / (far - near) } else { 0.0 };
            let d = (1.0 - (2.0 * t - 1.0).abs().powi(3)).powi(2) * density * screen.density.1;
            frame.weights[i] = if screen.animation_period == 0.0 { [0.0, d, 0.0] } else { [(1.0 - f) * (1.0 - f) * d, 2.0 * f * (1.0 - f) * d, f * f * d] };
            let p = motion.point([0.0, 0.0, -dist]);
            self.offsets[slot][0] -= (p[1] * sn + p[0] * cs) * k * screen.strafing_multiplier;
            self.offsets[slot][1] -= (p[1] * cs - p[0] * sn) * k * screen.strafing_multiplier;
            let s = screen.map_scale * dist / far;
            frame.xform_x[i] = [s * cs / 2.0, s * sn / 2.0 * aspect, 0.0, self.offsets[slot][0]];
            frame.xform_y[i] = [-s * sn / 2.0, s * cs / 2.0 * aspect, 0.0, self.offsets[slot][1]];
            frame.bitmaps[i] = slot_bitmap[slot];
        }
        Some(frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_fog_halo1::{Halo1ViewFog, PlanarFogState, fog_screen_eye_density};
    use crate::render::render_view::{look_along, reversed_projection};

    fn screen() -> FogScreen {
        FogScreen {
            no_environment_multipass: false,
            no_model_multipass: false,
            no_texture_based_falloff: false,
            layer_count: 4,
            distance: (1.0, 6.0),
            density: (0.08, 0.15),
            start_distance_from_fog_plane: 2.5,
            color: Some([0.7, 0.86, 0.85]),
            rotation_multiplier: 1.0,
            strafing_multiplier: 1.0,
            zoom_multiplier: 1.0,
            map_scale: 3.0,
            map: None,
            animation_period: 0.8,
            wind_velocity: (0.0, 0.0),
            wind_period: (1.0, 1.0),
            wind_acceleration_weight: 0.0,
            wind_perpendicular_weight: 0.0,
        }
    }

    fn fog_at(eye: [f32; 3], plane: [f32; 4], depth: f32) -> Halo1ViewFog {
        Halo1ViewFog {
            eye,
            forward: [1.0, 0.0, 0.0],
            z_far: 1024.0,
            atmospheric_color: [0.0; 3],
            atmospheric_density: 0.0,
            atmospheric_start: 0.0,
            atmospheric_end: 1.0,
            planar: PlanarFogState { mode: 1, plane, color: [1.0; 3], maximum_density: 1.0, opaque_distance: 1.0, opaque_depth: depth },
            atmosphere_dominant: false,
        }
    }

    fn view(eye: [f32; 3], forward: [f32; 3]) -> View {
        View {
            position: eye,
            view: look_along(eye, forward, [0.0, 0.0, 1.0]),
            projection: reversed_projection(1.2, 640.0 / 480.0, 0.0078125, Some(1024.0)),
            size: [640, 480],
            forward,
            ..View::default()
        }
    }

    /// The eye density is 0 at `start` above the plane and 1 at `depth`
    /// below it; above `start` the screen is off (the control: a camera
    /// that would draw were the sign of the height ignored).
    #[test]
    fn the_eye_density_runs_from_start_to_the_opaque_depth() {
        let s = screen();
        let plane = [0.0, 0.0, 1.0, 10.0];
        // the screen is off unless the density is above 0
        let eye_density = |s: &FogScreen, external: Option<f32>, fog: &Halo1ViewFog| Some(fog_screen_eye_density(fog, s, external)).filter(|&d| d > 0.0);
        let at = |z: f32| eye_density(&s, None, &fog_at([0.0, 0.0, z], plane, 4.0));
        assert_eq!(at(13.0), None, "above start: off");
        assert_eq!(at(12.5), None, "at start: 0, off");
        let half = at(10.0 + (2.5 - 6.5 / 2.0)).expect("between");
        assert!((half - 0.5).abs() < 1e-5, "{half}");
        assert_eq!(at(5.0), Some(1.0), "below the depth: clamped to 1");
        assert_eq!(eye_density(&s, Some(0.0), &fog_at([0.0; 3], plane, 4.0)), None, "sky case at intensity 0");
        assert_eq!(eye_density(&s, Some(0.6), &fog_at([0.0, 0.0, 99.0], plane, 4.0)), Some(0.6), "the sky case ignores the plane");
    }

    /// The game's generator: the first numbers from seed 0.
    #[test]
    fn the_local_random_steps_as_the_game_does() {
        let mut r = Random(0);
        assert_eq!(r.bits(), 1_013_904_223 >> 16);
        let mut r = Random(0);
        let x = r.unit();
        assert!((x - (1_013_904_223u32 >> 16) as f32 / 65535.0).abs() < 1e-7);
    }

    /// Layers fade in at the far distance and out at the near one, peak
    /// between; with no motion the depth fraction stays and the weights sum
    /// to the layer's density; the weights past the layer count are zero.
    #[test]
    fn layer_densities_peak_between_near_and_far() {
        let s = screen();
        let mut state = FogScreenState::new(7);
        let v = view([0.0; 3], [1.0, 0.0, 0.0]);
        let frame = state.step(&s, &v, 0.0, 1.0, 5, [1.0; 3]).expect("a frame");
        assert_eq!(frame.layers, 4);
        // z = 0: layer i at dist = 1 + 1.25 i, t = i / 4.
        let sums: Vec<f32> = frame.weights.iter().map(|w| w[0] + w[1] + w[2]).collect();
        let expect = |t: f32| (1.0 - (2.0 * t - 1.0).abs().powi(3)).powi(2) * 0.15;
        for (i, sum) in sums.iter().enumerate() {
            assert!((sum - expect(i as f32 / 4.0)).abs() < 1e-5, "layer {i}: {sum}");
        }
        assert!(sums[0].abs() < 1e-6, "the nearest layer (t = 0) has faded out");
        assert!(sums[2] > sums[1] && sums[2] > sums[3], "{sums:?}");
        let one = FogScreen { layer_count: 1, ..s };
        let mut state = FogScreenState::new(7);
        let frame = state.step(&one, &v, 0.0, 1.0, 5, [1.0; 3]).expect("a frame");
        assert_eq!(frame.weights[1..], [[0.0; 3]; 3]);
    }

    /// Walking forward one layer spacing recycles a slot: the layer index
    /// moves and z stays in [0, 1); turning the camera accumulates the
    /// rotation by the yaw (the control: standing still changes neither).
    #[test]
    fn walking_recycles_layers_and_turning_rotates_them() {
        let s = screen();
        let mut state = FogScreenState::new(3);
        let v0 = view([0.0; 3], [1.0, 0.0, 0.0]);
        state.step(&s, &v0, 0.0, 1.0, 5, [1.0; 3]).expect("first");
        let still = state.clone();
        state.step(&s, &v0, 1.0 / 30.0, 1.0, 5, [1.0; 3]).expect("still");
        assert_eq!((state.layer_index, state.z, state.rotation), (still.layer_index, still.z, still.rotation), "no motion, no change");
        // Forward by 1.25 (one spacing) plus a little.
        let v1 = view([1.3, 0.0, 0.0], [1.0, 0.0, 0.0]);
        state.step(&s, &v1, 2.0 / 30.0, 1.0, 5, [1.0; 3]).expect("walked");
        assert_ne!(state.layer_index, still.layer_index, "a layer was recycled");
        assert!((0.0..1.0).contains(&state.z), "{}", state.z);
        // A yaw scrolls the slots (the strafe term, `p` = the spot ahead of
        // last frame's eye now off to the side) and leaves the rotation,
        // which follows the view x axis's turn into y: a roll.
        let before = state.clone();
        let turned = [0.3f32.cos(), 0.3f32.sin(), 0.0];
        state.step(&s, &view([1.3, 0.0, 0.0], turned), 3.0 / 30.0, 1.0, 5, [1.0; 3]).expect("turned");
        assert!((state.rotation - before.rotation).abs() < 1e-4, "a yaw is no roll: {} → {}", before.rotation, state.rotation);
        assert_ne!(state.offsets, before.offsets, "a yaw scrolls the layers");
        let before = state.rotation;
        let (s_a, c_a) = 0.3f32.sin_cos();
        let rolled = View { view: look_along([1.3, 0.0, 0.0], turned, [-s_a * turned[1], s_a * turned[0], c_a]), ..view([1.3, 0.0, 0.0], turned) };
        state.step(&s, &rolled, 4.0 / 30.0, 1.0, 5, [1.0; 3]).expect("rolled");
        assert!(((state.rotation - before).abs() - 0.3).abs() < 2e-3, "a roll turns the layers: {before} → {}", state.rotation);
    }
}
