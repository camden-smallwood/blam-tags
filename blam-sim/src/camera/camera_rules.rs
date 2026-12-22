//! What each game's camera is: how wide it sees when nothing asks for more,
//! what its view's distances are scaled by, and its near and far planes.
//! What is made of the numbers (the render camera's vertical field of view,
//! the scale of a view's distance tests) stands in
//! [`crate::render::render_cameras`].

use crate::camera::flying_camera::PITCH_LIMIT;

/// One game's camera.
#[derive(Clone, Copy, Debug)]
pub struct CameraRules {
    /// The observer's suggested horizontal field of view, degrees: 70 in
    /// Halo CE (`0xC03520`), Halo 2 (`0xBB2F34`) and Halo 3 (halo3.dll
    /// `0x18017EB88`), 80 in ODST (Sapien `0x1404F0DE0`), 78 in Reach (the
    /// global `0x14226C710`), Halo 4 (tag_test's `0x1422E6800`) and Halo 2
    /// Anniversary multiplayer (Sapien's `0x1425F9FF0`).
    pub field_of_view: f32,
    /// What a horizontal field of view is divided by, degrees, for the scale
    /// of a view's distances: the game's own default (ODST `0x1415354F0`,
    /// Reach `0x14226C710`), so the scale is the same at rest in a wide and a
    /// narrow game.
    pub reference: f32,
    /// The render camera's vertical field of view over the observer's: 0.785,
    /// and in ODST 0.785 x 80 / 70 (`0x140867E20`).
    pub render_factor: f32,
    /// Reference vertical FOV in radians when the visibility collector
    /// uses the projection instead of the observer's distance scale.
    pub lod_reference: Option<f32>,
    /// The observer's aspect, width over height: 4/3 in every game, written
    /// with each update of the observer (Halo 2 `0x5A7FE0`). The window's
    /// shape changes only how wide the picture is.
    pub aspect: f32,
    /// The picture's near plane, world units. No level, sky or zoom changes
    /// it or [`Self::far`], and fog does not either: it shortens the
    /// visibility walk alone.
    pub near: f32,
    /// The picture's far plane; `None` draws to any distance.
    pub far: Option<f32>,
    /// The planes the sky is drawn with: Halo CE's own, since it draws its
    /// sky at 1/1024 of its size around the eye (`0x754418`, `0x673290`); the
    /// picture's in the other games.
    pub sky_planes: (f32, Option<f32>),
    /// The planes lens flares are drawn with: Halo CE's own (`0x62CB57`), the
    /// picture's in the other games.
    pub flare_planes: (f32, Option<f32>),
    /// How far up or down the camera turns, radians. Halo 2's Sapien stops at
    /// 89.8 degrees and Halo 2 Anniversary multiplayer's at 85.5. The other
    /// games' stops were not read: theirs is just short of the pole.
    pub pitch_limit: f32,
}

const OBSERVER_ASPECT: f32 = 4.0 / 3.0;

/// `k_single_wide_fov_scale`.
const SINGLE_WIDE_FOV_SCALE: f32 = 0.785;

impl CameraRules {
    /// The gen3 games' camera: one pair of planes, for the sky and the flares
    /// too (none of the callers of Halo 3's projection `0x1407DFFB0` is the
    /// sky's).
    const fn gen3(field_of_view: f32, render_factor: f32, pitch_limit: f32) -> Self {
        const NEAR: f32 = 0.0078125;
        const FAR: Option<f32> = Some(10240.0);
        Self {
            field_of_view,
            reference: field_of_view,
            render_factor,
            lod_reference: None,
            aspect: OBSERVER_ASPECT,
            near: NEAR,
            far: FAR,
            sky_planes: (NEAR, FAR),
            flare_planes: (NEAR, FAR),
            pitch_limit,
        }
    }

    /// Planes: `0x4C0AE0` writes near (`0xA00B6C`) again each frame, and far
    /// (`0xA00B70`) keeps its 1024 (`0x50BFB0`).
    pub const HALO1: Self = Self {
        field_of_view: 70.0,
        reference: 70.0,
        render_factor: SINGLE_WIDE_FOV_SCALE,
        lod_reference: None,
        aspect: OBSERVER_ASPECT,
        near: 0.0078125,
        far: Some(1024.0),
        sky_planes: (0.00390625, Some(4096.0)),
        flare_planes: (0.03125, Some(4096.0)),
        pitch_limit: PITCH_LIMIT,
    };

    /// Planes: `rasterizer_near_clip_distance` (`0xF8DB3C`) and
    /// `rasterizer_far_clip_distance` (`0xF8DB40`), which code only reads.
    pub const HALO2: Self = Self {
        field_of_view: 70.0,
        reference: 70.0,
        render_factor: SINGLE_WIDE_FOV_SCALE,
        lod_reference: None,
        aspect: OBSERVER_ASPECT,
        near: 0.06,
        far: Some(1024.0),
        sky_planes: (0.06, Some(1024.0)),
        flare_planes: (0.06, Some(1024.0)),
        pitch_limit: 89.8 * std::f32::consts::PI / 180.0,
    };

    /// Planes: `rasterizer_get_z_planes` `0x1407EE8A0` (`0x141535FB8`,
    /// `0x141535FBC`).
    pub const HALO3: Self = Self::gen3(70.0, SINGLE_WIDE_FOV_SCALE, PITCH_LIMIT);

    /// Planes: `0x140878D80` (`0x14161E7C4`, `0x14161E7C8`).
    pub const ODST: Self = Self::gen3(80.0, SINGLE_WIDE_FOV_SCALE * 80.0 / 70.0, PITCH_LIMIT);

    /// Planes: `0x140B18890` (`0x1423A4FF8`, `0x1423A4FFC`).
    pub const REACH: Self = Self {
        lod_reference: Some(0.86),
        ..Self::gen3(78.0, SINGLE_WIDE_FOV_SCALE, PITCH_LIMIT)
    };

    /// Planes: `0x140BE9760` (`0x142749B2C`, `0x142749B30`).
    pub const HALO4: Self = Self::gen3(78.0, SINGLE_WIDE_FOV_SCALE, PITCH_LIMIT);

    /// Planes: `0x140BE8910` (`0x14274DFAC`, `0x14274DFB0`).
    pub const H2A: Self = Self::gen3(78.0, SINGLE_WIDE_FOV_SCALE, 85.5 * std::f32::consts::PI / 180.0);

    /// A game with no Sapien to read (Halo 5, Campaign Evolved) and an unknown
    /// one: Halo's 70 degrees, a near plane of about 3 cm and no far plane,
    /// so a level of any size is seen whole.
    pub const PLAIN: Self = Self {
        field_of_view: 70.0,
        reference: 70.0,
        render_factor: SINGLE_WIDE_FOV_SCALE,
        lod_reference: None,
        aspect: OBSERVER_ASPECT,
        near: 0.01,
        far: None,
        sky_planes: (0.01, None),
        flare_planes: (0.01, None),
        pitch_limit: PITCH_LIMIT,
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The clip planes as each Sapien holds them.
    #[test]
    fn each_game_has_its_sapiens_planes() {
        let planes = |rules: &CameraRules| (rules.near, rules.far);
        assert_eq!(planes(&CameraRules::HALO1), (1.0 / 128.0, Some(1024.0)));
        assert_eq!(planes(&CameraRules::HALO2), (0.06, Some(1024.0)));
        for rules in [CameraRules::HALO3, CameraRules::ODST, CameraRules::REACH, CameraRules::HALO4, CameraRules::H2A] {
            assert_eq!(planes(&rules), (1.0 / 128.0, Some(10240.0)));
        }
        assert_eq!(planes(&CameraRules::PLAIN), (0.01, None));
        // Halo CE alone draws its sky and flares through planes of their own.
        assert_eq!(CameraRules::HALO1.sky_planes, (1.0 / 256.0, Some(4096.0)));
        assert_eq!(CameraRules::HALO1.flare_planes, (1.0 / 32.0, Some(4096.0)));
        for rules in [CameraRules::HALO2, CameraRules::HALO3, CameraRules::REACH, CameraRules::PLAIN] {
            assert_eq!(rules.sky_planes, planes(&rules));
            assert_eq!(rules.flare_planes, planes(&rules));
        }
    }
}
