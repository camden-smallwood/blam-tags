//! How a game makes its render camera of what the observer asks for, and
//! the scales a view's distances take from it: LOD and fade distances read
//! the view's field of view, so they switch where they do in the game.
//!
//! Every game turns the observer's horizontal field of view into the
//! render camera's vertical one the same way: the observer's vertical
//! `2·atan(tan(h/2) / aspect)`, then times `k_single_wide_fov_scale`
//! (`render_camera_build`). The aspect is the observer's, a constant 4/3,
//! not the window's; the window's shape only widens or narrows the
//! horizontal extent of the same vertical field of view:
//! - Halo CE (MCC tag_test `sub_6129D0`): the constant 4/3 (`0xC1FD78`,
//!   written nowhere), whatever the window. The other path (no 0.785,
//!   `sub_511B10`) is taken only while the cinematic globals'
//!   (`sub_511C20`: `dword_F45E08`) byte +10 is set, i.e. in a cinematic;
//! - Halo 2 (Sapien): the observer's update `sub_5A7FE0` and build
//!   `sub_5A6D70` write 4/3 (`[observer+0xF8]`), `sub_5A8F90` makes the
//!   vertical with it, and the render camera `sub_7F7200` takes that × 0.785
//!   (`0xF69600`);
//! - Halo 3, ODST, Reach, Halo 4 and Halo 2 Anniversary multiplayer: each
//!   MCC Sapien writes 4/3 (`0x3FAAAAAB`) into the observer's aspect when it
//!   builds the observer and again on every observer update, and nothing
//!   else writes it (a byte search of each binary for the constant):
//!   - Reach Sapien: build `sub_14055EF00`, update `sub_14055F7D0`
//!     (`[observer+0x58]`); the observer's vertical in `sub_1405617C0`
//!     (`atan2(tan(h/2) / observer[22])`); `render_camera_build`
//!     `sub_140B12EC0` takes it × 0.785 (`0x14193F974`) whenever an
//!     observer is given (the player window `sub_140B75520` passes one);
//!   - Halo 2 Anniversary multiplayer Sapien: update `sub_1405BD950`
//!     (`[observer+0x60]`), observer `sub_1405BFA80`, camera
//!     `sub_140BE3C70` (0.785 at `0x141BF3554`);
//!   - Halo 4 Sapien: update `sub_1405FEAE0` (`[observer+0x60]`), observer
//!     `sub_140600C10`, 0.785 at `0x141BFF954`;
//!   - Halo 3 Sapien: update `sub_1404998C0` (`[observer+0x58]`), observer
//!     `sub_14049B780`, 0.785 at `0x140EB72A0`;
//!   - ODST Sapien: update `sub_1404EE8B0` (`[observer+0x58]`), observer
//!     `sub_1404F0790`; its render camera `sub_140867E20` multiplies by
//!     0.785 × 80 / 70.
//!     The user's forge_halo picture 464 (Sapien's 2249 × 1068 game window)
//!     agrees: at 78° Reach's vertical is 49.10°, and two rocks 54° apart
//!     land within a few pixels of where Sapien draws them.
//!
//! The numbers are [`CameraRules`]'.

use blam_tags::game::GameId;

use crate::camera::camera_rules::CameraRules;
use crate::render::render_view::View;

/// How the first-person pass changes the projection of a game's camera
/// (Halo 4 Sapien `0x140C459B0`, Halo 2 Anniversary `0x140C43FB0`).
#[derive(Clone, Copy, Debug)]
pub struct FirstPersonProjection {
    /// The scale its vertical field of view is brought to, whatever the
    /// camera's own [`CameraRules::fov_scale`] is.
    fov_scale: f32,
    /// How far its depth is moved toward the near plane, 0 to 1.
    nearer: f32,
}

impl FirstPersonProjection {
    /// Halo 4 keeps the depth of the picture: the pass of the effects asks
    /// for that (`0x140C71F50`).
    const HALO4: Self = Self { fov_scale: 0.6908, nearer: 0.0 };
    const H2A: Self = Self { nearer: 0.15, ..Self::HALO4 };

    /// `None` for a game whose effects have no such pass.
    pub fn of(game: GameId) -> Option<Self> {
        match game {
            GameId::Halo4 => Some(Self::HALO4),
            GameId::Halo2Amp => Some(Self::H2A),
            _ => None,
        }
    }

    /// `view`, a camera of `rules`, with the projection of the pass. Only the
    /// camera's axes are scaled, so a tile of a larger picture stays in place.
    pub fn view(self, rules: &CameraRules, view: &View) -> View {
        let vertical = rules.vertical_fov(view.observer_scale * rules.reference);
        let own = vertical * self.fov_scale / view.fov_scale.max(0.0001);
        let scale = (vertical * 0.5).tan() / (own * 0.5).tan();
        let mut out = *view;
        for axis in &mut out.projection[..2] {
            *axis = axis.map(|value| value * scale);
        }
        for column in &mut out.projection {
            column[2] += (column[3] - column[2]) * self.nearer;
        }
        out
    }
}

impl CameraRules {
    /// The render camera's vertical field of view (radians) for a horizontal
    /// one of `horizontal_degrees`, whatever the window's shape.
    pub fn vertical_fov(&self, horizontal_degrees: f32) -> f32 {
        let half = horizontal_degrees.to_radians() * 0.5;
        let observer_vertical = 2.0 * (half.tan() / self.aspect).atan();
        observer_vertical * self.render_factor
    }

    /// Camera distance scale: 0.785 at rest, 0.897 in ODST. Reach reads it
    /// at `0x140B52DA0`; its instance and object LOD use the projection instead.
    pub fn fov_scale(&self, horizontal_degrees: f32) -> f32 {
        self.render_factor * self.observer_scale(horizontal_degrees)
    }

    /// The observer's `field_of_view_scale`, which particle distances
    /// multiply by: its horizontal field of view over the game's default, so
    /// 1 at rest (Ares `observer_result_compute_parameters`,
    /// `observer.cpp:2380`; Reach `0x1405617C0`, ODST `0x1404F0790`).
    pub fn observer_scale(&self, horizontal_degrees: f32) -> f32 {
        horizontal_degrees / self.reference
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render_view::{mat_vec, reversed_projection};

    /// The first-person pass draws a camera at rest through 0.6908 / 0.785 of
    /// its vertical field of view (Halo 4 Sapien `0x140C459B0`), and only Halo
    /// 2 Anniversary moves its depth nearer. A zoomed camera ends at the same
    /// angle, and a game without the pass has none.
    #[test]
    fn the_first_person_pass_has_its_own_field_of_view() {
        let near_far = |rules: &CameraRules, degrees: f32| View {
            projection: reversed_projection(rules.vertical_fov(degrees), 16.0 / 9.0, rules.near, rules.far),
            fov_scale: rules.fov_scale(degrees),
            observer_scale: rules.observer_scale(degrees),
            ..View::default()
        };
        let depth = |view: &View| {
            let [_, _, z, w] = mat_vec(&view.projection, [0.0, 0.0, -2.0, 1.0]);
            z / w
        };
        for (game, rules, nearer) in [(GameId::Halo4, CameraRules::HALO4, 0.0), (GameId::Halo2Amp, CameraRules::H2A, 0.15)] {
            let pass = FirstPersonProjection::of(game).expect("a first-person pass");
            let camera = near_far(&rules, rules.field_of_view);
            let own = pass.view(&rules, &camera);
            let angle = 2.0 * (1.0 / own.projection[1][1]).atan();
            let want = rules.vertical_fov(rules.field_of_view) * 0.6908 / 0.785;
            assert!((angle - want).abs() < 1e-4, "{game:?}: {angle} {want}");
            assert!((own.projection[0][0] / own.projection[1][1] - 9.0 / 16.0).abs() < 1e-5, "{game:?}: the shape of the picture stays");
            let (plain, moved) = (depth(&camera), depth(&own));
            assert!((moved - (plain + (1.0 - plain) * nearer)).abs() < 1e-5, "{game:?}: {plain} {moved}");
        }
        assert!(FirstPersonProjection::of(GameId::HaloReach).is_none());
    }

    /// Halo 4's 78°: the observer's vertical at 4/3 is 2·atan(tan 39° /
    /// (4/3)) ≈ 62.54°, the render camera's 0.785 of it ≈ 49.10°; the 70° of
    /// Halo CE, Halo 2 and Halo 3 give ≈ 43.50° and ODST's 80° with its own
    /// factor ≈ 57.74°. The control: the plain vertical conversion.
    #[test]
    fn each_game_builds_its_vertical_field_of_view() {
        let at_rest = |rules: CameraRules| rules.vertical_fov(rules.field_of_view).to_degrees();
        for (name, rules, want) in [
            ("Halo CE", CameraRules::HALO1, 43.50),
            ("Halo 2", CameraRules::HALO2, 43.50),
            ("Halo 3", CameraRules::HALO3, 43.50),
            ("ODST", CameraRules::ODST, 57.74),
            ("Reach", CameraRules::REACH, 49.10),
            ("Halo 4", CameraRules::HALO4, 49.10),
            ("Halo 2 Anniversary multiplayer", CameraRules::H2A, 49.10),
        ] {
            let got = at_rest(rules);
            assert!((got - want).abs() < 0.05, "{name}: {got}");
        }
        let plain = (2.0 * (39f32.to_radians().tan() / CameraRules::HALO4.aspect).atan()).to_degrees();
        assert!((plain - at_rest(CameraRules::HALO4)).abs() > 10.0, "control: without the 0.785");
    }

    /// At rest every game's observer scale is 1 and its view's the render
    /// camera's factor; a 90° camera in Halo 3 has 90/70 of both.
    #[test]
    fn the_scales_are_the_field_of_view_over_the_games_own() {
        for (name, rules, factor) in [
            ("Halo CE", CameraRules::HALO1, 0.785),
            ("Halo 2", CameraRules::HALO2, 0.785),
            ("Halo 3", CameraRules::HALO3, 0.785),
            ("ODST", CameraRules::ODST, 0.897_143),
            ("Reach", CameraRules::REACH, 0.785),
            ("Halo 4", CameraRules::HALO4, 0.785),
            ("Halo 2 Anniversary multiplayer", CameraRules::H2A, 0.785),
        ] {
            assert_eq!(rules.observer_scale(rules.field_of_view), 1.0, "{name}");
            let scale = rules.fov_scale(rules.field_of_view);
            assert!((scale - factor).abs() < 1e-5, "{name}: {scale}");
        }
        let wide = CameraRules::HALO3;
        assert!((wide.observer_scale(90.0) - 90.0 / 70.0).abs() < 1e-6);
        assert!((wide.fov_scale(90.0) - 0.785 * 90.0 / 70.0).abs() < 1e-6);
    }

    /// The user's forge_halo picture 464: MCC Reach Sapien's 2249 × 1068
    /// game window, camera (22.18, 72.50, 39.54). Two rock tops 54° apart:
    /// the near rock's (50.43, −120.76, 14.34), drawn at (1583, 500), and the
    /// far left rock's (284.75, −64.04, 16.75), drawn at (370, 450) (window
    /// pixels, read off the picture; the world points picked in our level).
    /// With yaw and pitch fitted so the first lands on its pixel, Reach's
    /// field of view puts the second within 10 pixels of Sapien's. The
    /// control: the vertical taken at the window's aspect puts it hundreds of
    /// pixels off.
    #[test]
    fn reach_sapien_464_frames_both_rocks() {
        use crate::camera::flying_camera::FlyingCamera;
        use blam_tags::math::RealPoint3d;
        const SIZE: [u32; 2] = [2249, 1068];
        let near = ([50.43, -120.76, 14.34], [1583.0, 500.0]);
        let far = ([284.75, -64.04, 16.75], [370.0, 450.0]);
        let pixel = |camera: &FlyingCamera, rules: &CameraRules, p: [f32; 3]| -> [f32; 2] {
            let c = camera.view(rules, SIZE).clip(p);
            [(c[0] / c[3] + 1.0) * 0.5 * SIZE[0] as f32, (1.0 - c[1] / c[3]) * 0.5 * SIZE[1] as f32]
        };
        let miss = |a: [f32; 2], b: [f32; 2]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
        // Yaw and pitch putting `near` on its pixel, by a coarse search then
        // finer ones about the best.
        let fitted = |rules: &CameraRules| -> FlyingCamera {
            let mut camera = FlyingCamera { position: RealPoint3d { x: 22.18, y: 72.50, z: 39.54 }, ..Default::default() };
            let (mut yaw, mut pitch, mut step) = (-1.0f32, -0.1f32, 0.02f32);
            for _ in 0..6 {
                let mut best = (f32::MAX, yaw, pitch);
                for i in -25..=25 {
                    for j in -25..=25 {
                        camera.yaw = yaw + i as f32 * step;
                        camera.pitch = pitch + j as f32 * step;
                        let m = miss(pixel(&camera, rules, near.0), near.1);
                        if m < best.0 {
                            best = (m, camera.yaw, camera.pitch);
                        }
                    }
                }
                (yaw, pitch) = (best.1, best.2);
                step *= 0.1;
            }
            camera.yaw = yaw;
            camera.pitch = pitch;
            camera
        };
        let rules = CameraRules::REACH;
        let reach = fitted(&rules);
        assert!(miss(pixel(&reach, &rules, near.0), near.1) < 1.0, "the fit");
        let off = miss(pixel(&reach, &rules, far.0), far.1);
        assert!(off < 10.0, "the far rock lands {off} pixels from Sapien's");
        let at_window = CameraRules { aspect: SIZE[0] as f32 / SIZE[1] as f32, ..rules };
        let window = fitted(&at_window);
        let control = miss(pixel(&window, &at_window, far.0), far.1);
        assert!(control > 200.0, "control: at the window's aspect it lands {control} pixels off");
    }
}
