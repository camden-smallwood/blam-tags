//! What each game does to a picture once its solid parts are lit: bloom, sun
//! glow, distortion, flares, smoothing, motion blur, ripples and the fog of
//! particles. One constant per game, in `RenderRules::picture`.

use blam_shade::shader_library::engine_shaders::{self, EngineShaderId};

use crate::render::render_distortions::DistortionRules;
use crate::render::render_flares::{ExpectedSamples, FlareTest, FlareVisibilityRule};
use crate::render::render_stages::TargetSize;
use crate::render::render_sun_glow::SunGlowRules;
use crate::render::screen_bloom::BloomRules;

/// `None` in any field: the game has no such pass.
#[derive(Clone, Copy, Debug)]
pub struct PictureRules {
    pub bloom: Option<BloomRules>,
    pub sun_glow: Option<SunGlowRules>,
    pub distortion: Option<DistortionRules>,
    pub flares: FlareVisibilityRule,
    pub fxaa: Option<FxaaSource>,
    pub motion_blur: Option<MotionBlurSource>,
    /// Half a side of the square about the camera whose water shows ripples, in
    /// world units (`k_ripple_buffer_radius`). 0: the game has no such square.
    pub ripple_radius: f32,
    pub particle_fog: ParticleFogKind,
}

/// Which kit program smooths the image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FxaaSource {
    /// The kit's own text, a row of `ENGINE_SHADERS`.
    Engine(EngineShaderId),
    /// Halo 4 and Halo 2 Anniversary use the console technique and its own tap offsets.
    Halo4,
}

/// The two games blur along the camera's movement by different rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MotionBlurSource {
    Halo3,
    Odst,
}

/// By which game's rule the fog gets onto particles and trails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParticleFogKind {
    None,
    Halo2,
    Halo3,
    Reach,
    Halo4,
}

const RIPPLE_RADIUS: f32 = 10.0;

/// A fully seen flare has as many samples as its patch has pixels.
const AREA_FLARES: FlareVisibilityRule = FlareVisibilityRule { expected: ExpectedSamples::Area, least: 0.0, test: FlareTest::Shrinking };

/// An unsigned half-size target cannot hold a push to the left; the signed ones
/// start at 0.
const SIGNED_DISTORTION: DistortionRules =
    DistortionRules { size: TargetSize::Divided(2), format: wgpu::TextureFormat::Rg16Float, signed: true, depth_test: false };

impl PictureRules {
    pub const HALO1: Self = Self {
        sun_glow: Some(SunGlowRules::HALO1),
        flares: FlareVisibilityRule { expected: ExpectedSamples::Halo1, ..AREA_FLARES },
        ..Self::PLAIN
    };

    /// Its bloom is `Halo2Bloom`, a chain of another kind.
    pub const HALO2: Self = Self {
        sun_glow: Some(SunGlowRules::HALO2),
        flares: FlareVisibilityRule { expected: ExpectedSamples::Halo2, ..AREA_FLARES },
        particle_fog: ParticleFogKind::Halo2,
        ..Self::PLAIN
    };

    pub const HALO3: Self = Self {
        bloom: Some(BloomRules::HALO3),
        sun_glow: None,
        distortion: Some(SIGNED_DISTORTION),
        flares: FlareVisibilityRule { expected: ExpectedSamples::Halo3, least: 0.05, test: FlareTest::Shrinking },
        fxaa: Some(FxaaSource::Engine(engine_shaders::HALO3_FXAA)),
        motion_blur: Some(MotionBlurSource::Halo3),
        ripple_radius: RIPPLE_RADIUS,
        particle_fog: ParticleFogKind::Halo3,
    };

    pub const ODST: Self = Self {
        bloom: Some(BloomRules::ODST),
        flares: FlareVisibilityRule { expected: ExpectedSamples::Odst, least: 0.05, ..AREA_FLARES },
        motion_blur: Some(MotionBlurSource::Odst),
        ..Self::HALO3
    };

    pub const REACH: Self = Self {
        bloom: Some(BloomRules::REACH),
        sun_glow: None,
        // Cleared to 0.5.
        distortion: Some(DistortionRules { format: wgpu::TextureFormat::Rg16Unorm, signed: false, ..SIGNED_DISTORTION }),
        flares: FlareVisibilityRule { expected: ExpectedSamples::Reach, least: 0.05, ..AREA_FLARES },
        fxaa: Some(FxaaSource::Engine(engine_shaders::REACH_FXAA)),
        motion_blur: None,
        ripple_radius: RIPPLE_RADIUS,
        particle_fog: ParticleFogKind::Reach,
    };

    pub const HALO4: Self = Self {
        bloom: Some(BloomRules::HALO4),
        sun_glow: None,
        distortion: Some(DistortionRules::HALO4),
        flares: FlareVisibilityRule { expected: ExpectedSamples::Halo4, ..AREA_FLARES },
        fxaa: Some(FxaaSource::Halo4),
        motion_blur: None,
        ripple_radius: RIPPLE_RADIUS,
        particle_fog: ParticleFogKind::Halo4,
    };

    pub const H2A: Self = Self { bloom: Some(BloomRules::H2A), ..Self::HALO4 };

    /// Campaign Evolved, Halo 5 and an unknown game: the picture as it is.
    pub const PLAIN: Self = Self {
        bloom: None,
        sun_glow: None,
        distortion: None,
        flares: AREA_FLARES,
        fxaa: None,
        motion_blur: None,
        ripple_radius: 0.0,
        particle_fog: ParticleFogKind::None,
    };
}

#[cfg(test)]
mod tests {
    use blam_tags::game::GameId;

    use super::*;
    use crate::render::render_rules::RenderRules;

    /// Halo 2's sun glow fades by 35 and 45 degrees (MCC Sapien `0xAB12D0`,
    /// `0xAB1814`), in the picture's rules as in the glow's own.
    #[test]
    fn halo_2s_sun_glow_fades_by_35_and_45_degrees() {
        let glow = PictureRules::HALO2.sun_glow.expect("Halo 2 draws a sun glow");
        assert_eq!(glow.fade_degrees, [35.0, 45.0]);
        assert_eq!(glow.fade_degrees, crate::render::render_sun_glow::SunGlowRules::HALO2.fade_degrees);
    }

    /// The glow has one set of numbers: the side is Sapien's `0x3E088889`
    /// (`0xA6C823`), 144 pixels at 1080 where `0.1333` gave 143.
    #[test]
    fn the_sun_glow_rules_are_one() {
        assert_eq!(PictureRules::HALO2.sun_glow, Some(SunGlowRules::HALO2));
        assert_eq!(PictureRules::HALO1.sun_glow, Some(SunGlowRules::HALO1));
        let crate::render::render_sun_glow::SunGlowSide::OfHeight(share) = SunGlowRules::HALO2.side else { panic!("Halo 2's side follows the height") };
        assert_eq!(share.to_bits(), 0x3E08_8889);
        assert_eq!((1080.0 * share) as u32, 144);
    }

    /// The bloom of a game's picture is the one its chain is made from.
    #[test]
    fn the_picture_and_the_bloom_agree() {
        for game in [
            GameId::HaloCe,
            GameId::Halo2,
            GameId::Halo2Amp,
            GameId::Halo3,
            GameId::Halo3Odst,
            GameId::HaloReach,
            GameId::Halo4,
            GameId::CampaignEvolved,
            GameId::Halo5,
        ] {
            let of_picture = RenderRules::of(Some(game)).picture.bloom.map(|rules| (rules.curve, rules.sizes, rules.scaled_by_resolution));
            let of_chain = BloomRules::of(game).map(|rules| (rules.curve, rules.sizes, rules.scaled_by_resolution));
            assert_eq!(of_picture, of_chain, "{game:?}");
        }
    }

    /// Halo 3 and ODST share the shader of the smoothing, not that of the motion
    /// blur; Halo CE and Halo 2 have neither.
    #[test]
    fn every_game_smooths_as_its_sapien_does() {
        assert_eq!(PictureRules::HALO3.fxaa, PictureRules::ODST.fxaa);
        assert_ne!(PictureRules::HALO3.motion_blur, PictureRules::ODST.motion_blur);
        assert_eq!(PictureRules::H2A.fxaa, Some(FxaaSource::Halo4));
        for rules in [PictureRules::HALO1, PictureRules::HALO2, PictureRules::PLAIN] {
            assert_eq!((rules.fxaa, rules.motion_blur), (None, None));
        }
    }
}
