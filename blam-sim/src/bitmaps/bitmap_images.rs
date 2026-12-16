//! A decoded map of any shape a pass samples, what its texels mean to the
//! card, and how it is sampled: shared by every game's drawing.

use crate::bitmaps::bitmap_texels::TextureImage;
use crate::bitmaps::bitmap_texels::Texels;
use std::sync::Arc;
use blam_tags::bitmap::{BitmapCurve, BitmapFormat};
use blam_tags::render_method::{BitmapAddressMode, BitmapFilterMode};
use blam_tags::game::GameId;
use blam_tags::TagFile;
use blam_tags::bitmap::SamplerKind;
use crate::bitmaps::bitmap_stored::{
    bitmap_stored_levels, forget_stored_blocks, register_flat_blocks, register_flat_levels, register_stored_blocks,
    register_whole_levels, stored_blocks_of, stored_levels,
};
use crate::tag_files::tag_fields::elements;
use crate::tag_files::tag_loader::TagLoader;

/// A gen3 pass's map: the decode, what its texels mean, and its stored
/// levels.
pub type Gen3Bitmap = (Arc<Image>, ImageTexels, Option<Arc<[Image]>>);

/// A decoded map of any shape a pass samples.
#[derive(Debug, Clone)]
pub enum Image {
    Flat(TextureImage),
    /// Six RGBA faces of `size` texels a side, in +X -X +Y -Y +Z -Z order.
    /// Each decoded when first read, shared as a flat's texels are
    /// ([`Texels`]; H4-WARTHOG).
    Cube {
        size: usize,
        faces: [Arc<Texels>; 6],
    },
    Volume {
        width: usize,
        height: usize,
        depth: usize,
        rgba: Arc<Texels>,
    },
}

impl Image {
    /// A cube of `faces`, decoded already.
    pub fn cube_of(size: usize, faces: [Vec<u8>; 6]) -> Self {
        Self::Cube { size, faces: faces.map(Texels::shared) }
    }

    /// A volume of `rgba`, decoded already.
    pub fn volume_of(width: usize, height: usize, depth: usize, rgba: Vec<u8>) -> Self {
        Self::Volume { width, height, depth, rgba: Texels::shared(rgba) }
    }

    /// Whether its pixels fill its size, which is how much GL reads.
    pub fn whole(&self) -> bool {
        use crate::bitmaps::bitmap_texels::rgba_fills;
        match self {
            Self::Flat(image) => image.whole(),
            Self::Cube { size, faces } => {
                faces.iter().all(|face| rgba_fills(face, &[*size, *size]))
            }
            Self::Volume {
                width,
                height,
                depth,
                rgba,
            } => rgba_fills(rgba, &[*width, *height, *depth]),
        }
    }
}

/// A texture's address and filter modes, from the bake.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Sampler {
    pub address: [BitmapAddressMode; 2],
    pub filter: BitmapFilterMode,
    /// The mip levels the level of detail is clamped to, finest first
    /// (Direct3D 11's `MinLOD`, `MaxLOD`; `None`: unclamped). Only Halo 4
    /// and H2AMP materials set them (`h4::materials::options::h4_sampler`).
    pub mips: [Option<u8>; 2],
}

/// A texture sampler's mip-LOD bias as the MCC renderers pack it: a mode,
/// `MipLODBias = 2 − 0.25 × mode` (H2AMP sapien 0x140C96E60, Halo 3
/// 0x140858450, Reach haloreach.dll 0x1802A19C4; 8 is none). The
/// translated stages read it as `<texture>_lod_bias`
/// (`TranslateOptions::lod_bias`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LodBias {
    pub mode: u8,
    /// Reach's submit (haloreach.dll 0x1802637F4) moves the mode of a bitmap
    /// whose usage is 5 by `(int)(−4 · log2(window height / 720))`, clamped
    /// to 0..12.
    pub by_height: bool,
}

impl LodBias {
    /// No bias (mode 8): what every sampler starts with (H2AMP sapien
    /// 0x140C74060, Halo 3 sapien 0x140809B10: 0x10000 / 0x80000).
    pub const NONE: Self = Self { mode: 8, by_height: false };

    /// The bias for a window `height` pixels tall.
    pub fn at(self, height: u32) -> f32 {
        let mut mode = i32::from(self.mode);
        if self.by_height {
            let shift = ((height.max(1) as f32 / 720.0).ln() / std::f32::consts::LN_2 * -4.0) as i32;
            mode = (mode + shift).clamp(0, 12);
        }
        2.0 - 0.25 * mode as f32
    }
}

impl Sampler {
    /// This sampler with its stored filter mode as `game`'s renderer
    /// samples it ([`mcc_sampler_filter`]).
    pub fn sampled_by(self, game: Option<GameId>) -> Self {
        Self { filter: mcc_sampler_filter(game, self.filter), ..self }
    }
}

/// A performance throttle's `anisotropy level` (under 1 off, 1 is 4×, over
/// 1 is 8×; Halo 3 +0x38, Reach +0x48, Halo 4 and H2AMP +0x44). Every
/// Halo 3, ODST, Reach, Halo 4 and H2AMP kit throttle, the defaults' among
/// them, sets 1 for one player (the element a one-player view takes:
/// H2AMP sapien `update_current_performance_throttles` 0x140C098A0, Halo 3
/// sapien 0x1408090B0), so the preview takes 1.
pub const MCC_ANISOTROPY_LEVEL: f32 = 1.0;

/// One entry of an MCC renderer's sampler filter table: what the D3D11
/// filter samples like, and `MaxAnisotropy` for the anisotropic ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum McFilter {
    Point,
    Bilinear,
    Trilinear,
    Anisotropic(u16),
}

/// A game's filter table by stored index, the throttle's cap and whether
/// index 9 falls to 8 under a lower cap, as its sampler builder reads them:
/// Halo 3 sapien 0x140858450 (table 0x141052A90; 8 and 9 are the
/// comparison filters 0x80 and 0x94, sampled here without the
/// comparison), ODST sapien 0x1408E2960 (0x141102140), Reach sapien
/// 0x140BDE520 (0x141B531E0), Halo 4 sapien 0x140C93BE0 and H2AMP sapien
/// 0x140C96E60 (the same entries as Reach). The caps are the highest index
/// an anisotropic entry keeps at a level under, at and over 1
/// ([`mcc_capped_filter_index`]).
fn mcc_filter_table(game: GameId) -> Option<([McFilter; 10], [u8; 3], bool)> {
    use McFilter::{Anisotropic as A, Bilinear as B, Point as P, Trilinear as T};
    Some(match game {
        GameId::Halo3 => ([T, P, B, A(1), A(4), A(8), A(16), B, P, B], [3, 4, 5], false),
        GameId::Halo3Odst => ([T, P, B, A(1), A(2), A(3), A(4), A(8), A(16), B], [3, 6, 7], false),
        GameId::HaloReach | GameId::Halo4 | GameId::Halo2Amp => ([T, P, B, A(1), A(4), A(8), A(16), B, T, A(4)], [3, 4, 5], true),
        _ => return None,
    })
}

/// The stored filter index after the throttle's cap at anisotropy `level`:
/// an anisotropic entry past the cap (the table's caps for a level under,
/// at and over 1) takes the cap's index; in Reach, Halo 4 and H2AMP index
/// 9 instead falls to 8 when the cap's anisotropy is under its own.
fn mcc_capped_filter_index(game: GameId, index: u8, level: f32) -> u8 {
    let Some((table, caps, nine_falls)) = mcc_filter_table(game) else { return index };
    if !matches!(table.get(usize::from(index)), Some(McFilter::Anisotropic(_))) {
        return index;
    }
    let cap = caps[if level == 1.0 { 1 } else if level > 1.0 { 2 } else { 0 }];
    if index <= cap {
        index
    } else if index == 9 && nine_falls {
        let anisotropy = |i: u8| match table[usize::from(i)] {
            McFilter::Anisotropic(n) => n,
            _ => 1,
        };
        if anisotropy(cap) < anisotropy(9) { 8 } else { 9 }
    } else {
        cap
    }
}

/// A stored `bitmap filter mode` (`stored`: its index, as
/// `BitmapFilterMode::from_index` decodes it by Halo 3's positions) as
/// `game`'s renderer samples it, after the cap at
/// [`MCC_ANISOTROPY_LEVEL`], in the shared enum's meanings: point,
/// bilinear, trilinear (anisotropic with a limit of 1 among it), or
/// anisotropic 2, 3 or 4 (`Anisotropic2Expensive`..`Anisotropic4Expensive`,
/// as the samplers map them). A game without such a table keeps `stored`.
pub fn mcc_sampler_filter(game: Option<GameId>, stored: BitmapFilterMode) -> BitmapFilterMode {
    let index = stored as u32;
    let (Some(game), Ok(index)) = (game, u8::try_from(index)) else { return stored };
    let Some((table, _, _)) = mcc_filter_table(game).filter(|_| index < 10) else { return stored };
    match table[usize::from(mcc_capped_filter_index(game, index, MCC_ANISOTROPY_LEVEL))] {
        McFilter::Point => BitmapFilterMode::Point,
        McFilter::Bilinear => BitmapFilterMode::Bilinear,
        McFilter::Trilinear | McFilter::Anisotropic(1) => BitmapFilterMode::Trilinear,
        McFilter::Anisotropic(2) => BitmapFilterMode::Anisotropic2Expensive,
        McFilter::Anisotropic(3) => BitmapFilterMode::Anisotropic3Expensive,
        // Past the cap at level 1 no entry is over 4.
        McFilter::Anisotropic(_) => BitmapFilterMode::Anisotropic4Expensive,
    }
}

/// What a texel means to the card, from the bitmap's format and curve as
/// `bitmap_format_to_hardware_format_pc_unchecked` chooses its DXGI format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImageTexels {
    Linear,
    /// The card decodes the `sRGB` curve as it samples.
    Srgb,
    /// `_SNORM`: the shaders read -1..1 directly, and DirectX 11's
    /// `BUMP_CONVERT` does nothing to them.
    Signed,
}

impl ImageTexels {
    pub fn of(format: BitmapFormat, srgb_curve: bool) -> Self {
        match format {
            BitmapFormat::DxnSnorm
            | BitmapFormat::V8u8
            | BitmapFormat::Q8w8v8u8
            | BitmapFormat::V16u16
            | BitmapFormat::Signedr16g16b16a16 => Self::Signed,
            _ if srgb_curve => Self::Srgb,
            _ => Self::Linear,
        }
    }

    /// Halo 4's MCC upload (`halo4_tag_test` 0x1408D93B0, sRGB views
    /// 0x1408D9510). Only the five formats with an sRGB twin can read
    /// sRGB, when the curve is xRGB, sRGB or unknown; `dxn` is BC5_SNORM.
    pub fn of_halo4(format: BitmapFormat, curve: BitmapCurve) -> Self {
        match format {
            BitmapFormat::Dxn
            | BitmapFormat::DxnSnorm
            | BitmapFormat::V8u8
            | BitmapFormat::Q8w8v8u8
            | BitmapFormat::V16u16
            | BitmapFormat::Signedr16g16b16a16 => Self::Signed,
            BitmapFormat::X8r8g8b8
            | BitmapFormat::A8r8g8b8
            | BitmapFormat::Dxt1
            | BitmapFormat::Dxt3
            | BitmapFormat::Dxt5
                if matches!(
                    curve,
                    BitmapCurve::Unknown | BitmapCurve::XrgbGamma2 | BitmapCurve::Srgb
                ) =>
            {
                Self::Srgb
            }
            _ => Self::Linear,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::bitmaps::bitmap_images::*;

    /// An image short of its size is not whole: a cube is square, so a face
    /// as wide as the image but shorter would be read past its end.
    #[test]
    fn an_image_short_of_its_size_is_not_whole() {
        let face = |side: usize| vec![0u8; side * side * 4];
        let cube = |last: Vec<u8>| Image::cube_of(4, [face(4), face(4), face(4), face(4), face(4), last]);
        assert!(cube(face(4)).whole());
        assert!(!cube(vec![0; 4 * 2 * 4]).whole());
        let volume = |bytes: usize| Image::volume_of(2, 2, 3, vec![0; bytes]);
        assert!(volume(48).whole());
        assert!(!volume(47).whole());
        let huge = Image::volume_of(usize::MAX, 2, 1, Vec::new());
        assert!(
            !huge.whole(),
            "a size past the address space is never whole"
        );
    }
}

#[cfg(test)]
mod texel_tests {
    use crate::bitmaps::bitmap_images::*;
    use blam_tags::bitmap::{BitmapCurve, BitmapFormat};

    #[test]
    fn the_dxgi_tables_signed_formats_read_signed_whatever_the_curve() {
        for format in [
            BitmapFormat::DxnSnorm,
            BitmapFormat::V8u8,
            BitmapFormat::Q8w8v8u8,
            BitmapFormat::V16u16,
        ] {
            assert_eq!(ImageTexels::of(format, false), ImageTexels::Signed);
            assert_eq!(ImageTexels::of(format, true), ImageTexels::Signed);
        }
    }

    #[test]
    fn unsigned_formats_follow_the_curve() {
        assert_eq!(
            ImageTexels::of(BitmapFormat::A8r8g8b8, true),
            ImageTexels::Srgb
        );
        assert_eq!(
            ImageTexels::of(BitmapFormat::A8r8g8b8, false),
            ImageTexels::Linear
        );
        assert_eq!(
            ImageTexels::of(BitmapFormat::Dxn, false),
            ImageTexels::Linear
        );
    }

    #[test]
    fn halo4_reads_srgb_only_through_formats_with_an_srgb_twin() {
        assert_eq!(
            ImageTexels::of_halo4(BitmapFormat::Dxt1, BitmapCurve::Srgb),
            ImageTexels::Srgb
        );
        assert_eq!(
            ImageTexels::of_halo4(BitmapFormat::A8r8g8b8, BitmapCurve::Unknown),
            ImageTexels::Srgb,
            "unknown curve, colour format"
        );
        // Halo 3's rule would read these sRGB; Halo 4 has no sRGB view for them.
        assert_eq!(
            ImageTexels::of_halo4(BitmapFormat::Dxt5a, BitmapCurve::Srgb),
            ImageTexels::Linear
        );
        assert_eq!(
            ImageTexels::of_halo4(BitmapFormat::A4r4g4b4, BitmapCurve::XrgbGamma2),
            ImageTexels::Linear
        );
        assert_eq!(
            ImageTexels::of_halo4(BitmapFormat::Dxt5, BitmapCurve::Gamma2),
            ImageTexels::Linear,
            "gamma 2.0 is never sRGB"
        );
        assert_eq!(
            ImageTexels::of_halo4(BitmapFormat::Dxt5, BitmapCurve::Linear),
            ImageTexels::Linear,
            "nor linear"
        );
        assert_eq!(
            ImageTexels::of_halo4(BitmapFormat::Dxn, BitmapCurve::Unknown),
            ImageTexels::Signed,
            "dxn is BC5_SNORM"
        );
        assert_eq!(
            ImageTexels::of(BitmapFormat::Dxn, false),
            ImageTexels::Linear,
            "Halo 3 reads its `dxn` differently"
        );
    }

    #[test]
    fn an_unknown_curve_falls_back_on_the_format() {
        assert!(BitmapFormat::Dxt1.is_default_srgb());
        assert!(BitmapFormat::A8r8g8b8.is_default_srgb());
        assert!(!BitmapFormat::DxnSnorm.is_default_srgb());
        assert!(!BitmapFormat::Abgrfp16.is_default_srgb());
    }

    /// The half-float, 16-bit and normal-map formats are linear, as the
    /// engine's list has them, and a signed 16-bit format reads signed.
    #[test]
    fn high_precision_and_normal_map_formats_are_not_srgb() {
        for format in [BitmapFormat::F16Mono, BitmapFormat::F16Red, BitmapFormat::L16, BitmapFormat::R16g16, BitmapFormat::Dxt5nm] {
            assert!(!format.is_default_srgb(), "{format:?}");
        }
        assert_eq!(ImageTexels::of(BitmapFormat::Signedr16g16b16a16, false), ImageTexels::Signed);
    }
}

#[cfg(test)]
mod mcc_filter_tests {
    use crate::bitmaps::bitmap_images::*;

    /// Each game's stored filter index after the throttle's cap, as its
    /// sampler builder makes it (the tables and caps in
    /// [`mcc_filter_table`]). At level 1: Halo 3, Reach, Halo 4 and H2AMP
    /// cap anisotropy at index 4 (4×), ODST at 6 (4×); Reach's 9 stays. The
    /// controls: level 0 caps every game at 3 and turns Reach's 9 into 8;
    /// level 2 lets one more step through; Halo 3's 8 and 9 (comparison)
    /// are never capped.
    #[test]
    fn mcc_filter_indices_take_the_throttles_anisotropy_cap() {
        let at = |game: GameId, level: f32| (0u8..10).map(|i| mcc_capped_filter_index(game, i, level)).collect::<Vec<_>>();
        assert_eq!(at(GameId::Halo3, 1.0), [0, 1, 2, 3, 4, 4, 4, 7, 8, 9]);
        assert_eq!(at(GameId::Halo3Odst, 1.0), [0, 1, 2, 3, 4, 5, 6, 6, 6, 9]);
        assert_eq!(at(GameId::HaloReach, 1.0), [0, 1, 2, 3, 4, 4, 4, 7, 8, 9]);
        assert_eq!(at(GameId::Halo4, 1.0), at(GameId::HaloReach, 1.0));
        assert_eq!(at(GameId::HaloReach, 0.0), [0, 1, 2, 3, 3, 3, 3, 7, 8, 8], "control: anisotropy off");
        assert_eq!(at(GameId::Halo3, 0.0), [0, 1, 2, 3, 3, 3, 3, 7, 8, 9], "control: Halo 3's 9 is no anisotropic entry");
        assert_eq!(at(GameId::Halo3Odst, 2.0), [0, 1, 2, 3, 4, 5, 6, 7, 7, 9], "control: 8×");
        assert_eq!(mcc_capped_filter_index(GameId::Halo2, 6, 1.0), 6, "control: a game without the table");
    }

    /// The stored modes as the samplers take them at level 1. Halo 3's
    /// "anisotropic (2) expensive" (4) is 4×, not 2×; its "(1)" is
    /// trilinear; ODST's 4 is 2×; Reach's 9 (texture array
    /// quadanisotropic) is 4×. The control: Halo 2 keeps the stored mode.
    #[test]
    fn stored_filter_modes_sample_as_each_games_table_says() {
        use BitmapFilterMode as M;
        let modes = |game: GameId| (0..10).map(|i| mcc_sampler_filter(Some(game), M::from_index(i).expect("a mode"))).collect::<Vec<_>>();
        let a4 = M::Anisotropic4Expensive;
        assert_eq!(modes(GameId::Halo3), [M::Trilinear, M::Point, M::Bilinear, M::Trilinear, a4, a4, a4, M::Bilinear, M::Point, M::Bilinear]);
        assert_eq!(modes(GameId::Halo3Odst), [M::Trilinear, M::Point, M::Bilinear, M::Trilinear, M::Anisotropic2Expensive, M::Anisotropic3Expensive, a4, a4, a4, M::Bilinear]);
        assert_eq!(modes(GameId::HaloReach), [M::Trilinear, M::Point, M::Bilinear, M::Trilinear, a4, a4, a4, M::Bilinear, M::Trilinear, a4]);
        assert_eq!(mcc_sampler_filter(Some(GameId::Halo2), M::Anisotropic2Expensive), M::Anisotropic2Expensive, "control: no table");
        assert_eq!(mcc_sampler_filter(None, M::Point), M::Point, "control: no game");
    }
}

#[cfg(test)]
mod lod_bias_tests {
    use crate::bitmaps::bitmap_images::LodBias;

    /// `2 − 0.25 × mode`: none at 8, Reach's default 10 is −0.5, a
    /// sharpen mode of 12 is −1. A self-illum bitmap's mode moves by
    /// `(int)(−4 · log2(height / 720))`: none at 720, −2 at 1080 (so mode 10
    /// samples unbiased), +2 at 360, clamped to 0..12. The control: the same
    /// modes not by height do not move.
    #[test]
    fn lod_bias_modes_and_the_height_shift() {
        assert_eq!(LodBias::NONE.at(1080), 0.0);
        assert_eq!(LodBias { mode: 10, by_height: false }.at(1080), -0.5);
        assert_eq!(LodBias { mode: 12, by_height: false }.at(1080), -1.0);
        let lit = LodBias { mode: 10, by_height: true };
        assert_eq!(lit.at(720), -0.5);
        assert_eq!(lit.at(1080), 0.0);
        assert_eq!(lit.at(360), -1.0);
        assert_eq!(LodBias { mode: 12, by_height: true }.at(180), -1.0, "clamped at 12");
        assert_eq!(LodBias { mode: 0, by_height: true }.at(4320), 2.0, "clamped at 0");
    }
}

/// Longest edge a decode for a pass is made at.
///
/// Shipped base maps are commonly 2048², and a model carries one per slot per
/// material. A view draws at a few hundred points, so the full mip costs
/// GPU memory and decode time for detail no one can see.
pub const MAX_TEXTURE_EDGE: u32 = 1024;

/// Levels past the top, as the tag stores them (MIP-RULE: the game uploads
/// these and generates none, `materials::bitmap_stored_levels`): the ones
/// `decode_image` registered for a flat, read here for a cube or volume.
/// Always known: none for a bitmap built without mips, and a flat decoded
/// below its tag's size (above `MAX_TEXTURE_EDGE`) continues from its level
/// where before it fell back to a generated chain, as a volume did.
///
/// Every game's binding reads them so: a gen3 pass's map
/// ([`read_gen3_bitmap`]), a Halo 2 pass's and its flipbook frames.
pub fn bitmap_stored_mips(loader: &TagLoader, path: &str, tag: &TagFile, index: usize, image: &Image) -> Arc<[Image]> {
    stored_levels(image)
        .unwrap_or_else(|| bitmap_stored_levels_lazy(loader, path, tag, index, image))
}

/// What an `a8` texel samples as: MCC's Halo 3 (`halo3.dll` 0x180801D30) and
/// Reach (`haloreach.dll` 0x180A32D70) upload it as `DXGI_FORMAT_A8_UNORM`,
/// which reads black with its alpha. Reach's `color_black` change-color map is
/// one, and two_change_color reads its red and green.
#[allow(clippy::explicit_auto_deref, reason = "`Arc::make_mut` is generic: the `**` reaches the `Vec` inside the `Texels`, which auto-deref does not")]
fn alpha_only(image: &mut Image) {
    let blacken = |rgba: &mut Vec<u8>| {
        rgba.as_chunks_mut::<4>().0.iter_mut()
            .for_each(|texel| texel[..3].fill(0))
    };
    match image {
        Image::Flat(flat) => blacken(&mut **std::sync::Arc::make_mut(&mut flat.rgba)),
        Image::Cube { faces, .. } => faces.iter_mut().for_each(|face| blacken(&mut **std::sync::Arc::make_mut(face))),
        Image::Volume { rgba, .. } => blacken(&mut **std::sync::Arc::make_mut(rgba)),
    }
}

/// What an R8_UNORM texel samples as: (r, 0, 0, 1).
#[allow(clippy::explicit_auto_deref, reason = "`Arc::make_mut` is generic: the `**` reaches the `Vec` inside the `Texels`, which auto-deref does not")]
fn red_only(image: &mut Image) {
    let keep_red = |rgba: &mut Vec<u8>| {
        rgba.as_chunks_mut::<4>().0.iter_mut().for_each(|texel| {
            texel[1] = 0;
            texel[2] = 0;
            texel[3] = 255;
        })
    };
    match image {
        Image::Flat(flat) => keep_red(&mut **std::sync::Arc::make_mut(&mut flat.rgba)),
        Image::Cube { faces, .. } => faces.iter_mut().for_each(|face| keep_red(&mut **std::sync::Arc::make_mut(face))),
        Image::Volume { rgba, .. } => keep_red(&mut **std::sync::Arc::make_mut(rgba)),
    }
}

/// Image `index` of the bitmap at `path` for a pass, what its texels mean,
/// and its stored mips: decoded once per load, however many materials,
/// flares or volumes ask for it (`TagReader::gen3_bitmap`).
pub fn read_gen3_bitmap(
    loader: &TagLoader,
    path: &str,
    index: i16,
    kind: SamplerKind,
) -> Option<Gen3Bitmap> {
    loader.gen3_bitmap(path, index, kind as usize, || {
        decode_gen3_bitmap(loader, path, index, kind)
    })
}

fn decode_gen3_bitmap(
    loader: &TagLoader,
    path: &str,
    index: i16,
    kind: SamplerKind,
) -> Option<Gen3Bitmap> {
    let tag = loader.load(path, "bitmap", *b"bitm").ok();
    // `render_method_submit`: an index past the last image takes the last.
    let images = tag
        .as_ref()
        .map_or(1, |tag| elements(tag.root(), "bitmaps*").len());
    let index = (index.max(0) as usize).min(images.saturating_sub(1)) as i16;
    let image = decode_image(loader, path, kind, index as usize);
    image.map(|mut image| {
        // `c_rasterizer_texture_ref::allocate`: xRGB and sRGB curves.
        let stored = tag.as_ref().and_then(|tag| {
            let bitmap = blam_tags::bitmap::Bitmap::new(tag).ok()?;
            let image = bitmap.image(index.max(0) as usize)?;
            Some((image.curve(), image.format().ok()))
        });
        let curve = stored.map_or(BitmapCurve::Unknown, |(curve, _)| curve);
        let format = stored.and_then(|(_, format)| format);
        let own_texels = loader.rules().bitmap_texels;
        let texels = format.map_or(ImageTexels::Linear, |format| {
            if let Some(texels) = own_texels {
                return texels(format, curve);
            }
            let srgb = match curve {
                BitmapCurve::Unknown => format.is_default_srgb(),
                curve => matches!(curve, BitmapCurve::XrgbGamma2 | BitmapCurve::Srgb),
            };
            ImageTexels::of(format, srgb)
        });
        let mut mips: Option<Vec<Image>> = tag
            .as_ref()
            .map(|tag| bitmap_stored_mips(loader, path, tag, index.max(0) as usize, &image).to_vec());
        let alpha = format == Some(blam_tags::bitmap::BitmapFormat::A8);
        let red = loader.rules().luminance_as_red
            && matches!(
                format,
                Some(blam_tags::bitmap::BitmapFormat::Y8 | blam_tags::bitmap::BitmapFormat::Ay8)
            );
        if alpha {
            std::iter::once(&mut image)
                .chain(mips.iter_mut().flatten())
                .for_each(alpha_only);
        }
        if red {
            std::iter::once(&mut image)
                .chain(mips.iter_mut().flatten())
                .for_each(red_only);
        }
        let mips: Option<Arc<[Image]>> = mips.map(Arc::from);
        let image = Arc::new(image);
        // The bitmap's blocks as stored, at its own size with every level,
        // for a renderer that uploads them as the game does (H4-WARTHOG). A
        // recolored decode has no stored twin.
        // `decode_image` registered the classic (linear) reading of a flat;
        // this decode's texels replace it, or drop it where recolored.
        match tag.as_ref().filter(|_| !alpha && !red).and_then(|tag| stored_blocks_of(loader, path, tag, index.max(0) as usize, texels)) {
            Some(blocks) => register_stored_blocks(&image, Arc::new(blocks)),
            None => forget_stored_blocks(&image),
        }
        // Recolored texels are a new decode, and a cube's or volume's levels
        // `decode_image` could not register: its own levels go with it, for
        // a path that takes the image without them (`stored_levels`).
        if (alpha || red || !matches!(*image, Image::Flat(_)))
            && let Some(mips) = &mips
        {
            match &*image {
                Image::Flat(flat) => register_flat_levels(&flat.rgba, Arc::clone(mips)),
                _ => register_whole_levels(&image, Arc::clone(mips)),
            }
        }
        (image, texels, mips)
    })
}


/// Image `index` of the bitmap `tag` at `path` as `decode_thumbnail` would
/// decode it within `MAX_TEXTURE_EDGE`, its size worked out from the tag and
/// its texels decoded (from the tags again) only when first read.
pub fn lazy_thumbnail(
    loader: &TagLoader,
    path: &str,
    tag: &blam_tags::TagFile,
    index: usize,
) -> Option<(Arc<crate::bitmaps::bitmap_texels::Texels>, usize, usize)> {
    let bitmap = blam_tags::bitmap::Bitmap::new(tag).ok()?;
    let count = bitmap.len();
    if count == 0 {
        return None;
    }
    let index = index.min(count - 1);
    let image = bitmap.image(index)?;
    image.format().ok()?;
    let (base_width, base_height) = (image.width(), image.height());
    if base_width == 0 || base_height == 0 {
        return None;
    }
    let level = blam_tags::bitmap::level::smallest_mip_covering(base_width, base_height, (image.mipmap_levels() as usize).max(1), MAX_TEXTURE_EDGE) as u32;
    let (w, h) = ((base_width >> level).max(1) as usize, (base_height >> level).max(1) as usize);
    // `downscale_rgba`'s size for a level still above the edge.
    let (width, height) = if w.max(h) <= MAX_TEXTURE_EDGE as usize {
        (w, h)
    } else {
        let scale = (MAX_TEXTURE_EDGE as f32 / w.max(h) as f32).min(1.0);
        (((w as f32 * scale).round() as usize).max(1), ((h as f32 * scale).round() as usize).max(1))
    };
    let (reread, path) = (loader.reread(), path.to_owned());
    let texels = crate::bitmaps::bitmap_texels::Texels::lazy(width, height, move || {
        reread.load(&path, "bitmap", *b"bitm")
            .ok()
            .and_then(|tag| blam_tags::bitmap::level::decode_thumbnail(&tag, index, MAX_TEXTURE_EDGE).ok())
            .filter(|decoded| decoded.width == width && decoded.height == height)
            .map(|decoded| decoded.rgba)
            .unwrap_or_default()
    });
    Some((Arc::new(texels), width, height))
}

/// [`bitmap_stored_levels`] for a flat at `width × height`, each level's
/// texels decoded (from the tags again) only when read.
fn lazy_stored_levels(loader: &TagLoader, path: &str, tag: &blam_tags::TagFile, index: usize, width: usize, height: usize) -> Arc<[Image]> {
    let Some(stored) = blam_tags::bitmap::Bitmap::new(tag).ok().and_then(|bitmap| {
        let image = bitmap.image(index)?;
        (!image.is_cube() && !image.is_volume() && !image.is_array()).then(|| (image.width(), image.height(), image.mipmap_levels().max(1)))
    }) else {
        return Arc::from(Vec::new());
    };
    let (base_width, base_height, levels) = stored;
    let side = |size: u32, level: u32| (size >> level).max(1) as usize;
    let Some(first) = (0..levels).find(|&level| side(base_width, level) == width && side(base_height, level) == height) else {
        return Arc::from(Vec::new());
    };
    (first + 1..levels)
        .map(|level| {
            let (w, h) = (side(base_width, level), side(base_height, level));
            let (reread, path) = (loader.reread(), path.to_owned());
            let texels = crate::bitmaps::bitmap_texels::Texels::lazy(w, h, move || {
                reread.load(&path, "bitmap", *b"bitm")
                    .ok()
                    .and_then(|tag| blam_tags::bitmap::level::decoded_bitmap_level(&tag, index, level as usize).ok())
                    .filter(|data| data.width as usize == w && data.height as usize == h)
                    .map(|data| data.rgba)
                    .unwrap_or_default()
            });
            Image::Flat(TextureImage { rgba: Arc::new(texels), width: w, height: h, repeat_x: true, repeat_y: true, scale: [1.0, 1.0] })
        })
        .collect()
}

/// Decode a map in the shape its sampler asks for.
pub fn decode_image(
    loader: &TagLoader,
    path: &str,
    kind: SamplerKind,
    index: usize,
) -> Option<Image> {
    let tag = loader.load(path, "bitmap", *b"bitm").ok()?;
    if kind == SamplerKind::Texture2D {
        // Decoded only when a CPU reader asks (`Texels`): a map the GPU takes
        // as its stored blocks keeps no capped copy (H4-WARTHOG).
        let (rgba, width, height) = lazy_thumbnail(loader, path, &tag, index)?;
        let image = Image::Flat(TextureImage {
            rgba: Arc::clone(&rgba),
            width,
            height,
            repeat_x: true,
            repeat_y: true,
            scale: [1.0, 1.0],
        });
        // MIP-RULE: the levels the game uploads past it, found again by
        // its texels wherever the image goes (`stored_levels`), each decoded
        // only when read.
        register_flat_levels(&rgba, lazy_stored_levels(loader, path, &tag, index, width, height));
        // The bitmap's own levels at its own size, read as Halo 2's and
        // Halo CE's dx9 passes read a decode (linear), for a renderer that
        // uploads them as the game does (H4-WARTHOG); a gen3 decode replaces
        // this with its own texels (`read_gen3_bitmap`).
        if let Some(blocks) = stored_blocks_of(
            loader,
            path,
            &tag,
            index,
            crate::bitmaps::bitmap_images::ImageTexels::Linear,
        )
        .filter(|blocks| !blocks.cube)
        {
            register_flat_blocks(&rgba, Arc::new(blocks));
        }
        return Some(image);
    }
    let bitmap = blam_tags::bitmap::Bitmap::new(&tag).ok()?;
    let image = bitmap.image(index)?;
    let (width, height) = (image.width(), image.height());
    image.format().ok()?;
    // Each face or the volume decoded (from the tags again) only when read
    // (H4-WARTHOG); where its bytes are not all there, no image, as before.
    if kind == SamplerKind::Cube {
        if !image.is_cube() || (0..6).any(|face| image.cube_face_bytes(face).is_err()) {
            return None;
        }
        let faces = std::array::from_fn(|face| {
            lazy_from_tag(loader, path, index, width as usize, height as usize, move |image, palette| {
                let format = image.format().ok()?;
                blam_tags::bitmap::decode::decode_to_rgba8(format, image.width(), image.height(), image.cube_face_bytes(face as u32).ok()?, palette).ok()
            })
        });
        let image = Image::Cube { size: width as usize, faces };
        register_cube_blocks(loader, path, &tag, index, &image);
        return Some(image);
    }
    let depth = image.depth() as usize;
    let slices_there = (0..depth as u32).all(|at| if image.is_array() { array_layer_bytes(&image, at, 0).is_some() } else { image.volume_slice_bytes(at).is_ok() });
    if !slices_there {
        return None;
    }
    let rgba = lazy_from_tag(loader, path, index, width as usize, height as usize * depth, move |image, palette| {
        let format = image.format().ok()?;
        let mut rgba = Vec::new();
        for at in 0..image.depth() {
            let slice = if image.is_array() { array_layer_bytes(image, at, 0)? } else { image.volume_slice_bytes(at).ok()? };
            rgba.extend(blam_tags::bitmap::decode::decode_to_rgba8(format, image.width(), image.height(), slice, palette).ok()?);
        }
        Some(rgba)
    });
    Some(Image::Volume { width: width as usize, height: height as usize, depth, rgba })
}

/// Texels of `width × height` that `decode` makes from image `index` of the
/// bitmap at `path`, read again through the load's store when first asked for.
fn lazy_from_tag(
    loader: &TagLoader,
    path: &str,
    index: usize,
    width: usize,
    height: usize,
    decode: impl Fn(&blam_tags::bitmap::BitmapImage<'_>, blam_tags::bitmap::P8Palette) -> Option<Vec<u8>> + Send + Sync + 'static,
) -> Arc<crate::bitmaps::bitmap_texels::Texels> {
    let (reread, path) = (loader.reread(), path.to_owned());
    Arc::new(crate::bitmaps::bitmap_texels::Texels::lazy(width, height, move || {
        reread.load(&path, "bitmap", *b"bitm")
            .ok()
            .and_then(|tag| {
                let bitmap = blam_tags::bitmap::Bitmap::new(&tag).ok()?;
                let image = bitmap.image(index)?;
                decode(&image, bitmap.p8_palette())
            })
            .unwrap_or_default()
    }))
}

/// A cube decode's stored blocks, read as Halo 2's and Halo CE's dx9
/// passes read a decode (linear): every game's cube goes up as its BC
/// cube where the GPU reads it (H4-WARTHOG); a gen3 read replaces this with
/// its own texels.
fn register_cube_blocks(loader: &TagLoader, path: &str, tag: &blam_tags::TagFile, index: usize, image: &Image) {
    if let Some(blocks) = stored_blocks_of(loader, path, tag, index, crate::bitmaps::bitmap_images::ImageTexels::Linear)
        .filter(|blocks| blocks.cube)
        && let Image::Cube { faces, .. } = image
    {
        register_flat_blocks(&faces[0], Arc::new(blocks));
    }
}

/// [`bitmap_stored_levels`] with each level decoded (read again through the load's store)
/// only when read: a flat's ([`lazy_stored_levels`]), a cube's and a
/// volume's; a texture array's as the eager rule reads it.
pub fn bitmap_stored_levels_lazy(loader: &TagLoader, path: &str, tag: &blam_tags::TagFile, index: usize, image: &Image) -> Arc<[Image]> {
    let Some((base_width, base_height, levels, is_cube, is_volume, depth)) = blam_tags::bitmap::Bitmap::new(tag).ok().and_then(|bitmap| {
        let stored = bitmap.image(index)?;
        Some((stored.width(), stored.height(), stored.mipmap_levels().max(1), stored.is_cube(), stored.is_volume(), stored.depth()))
    }) else {
        return Arc::from(Vec::new());
    };
    let side = |size: u32, level: u32| (size >> level).max(1) as usize;
    match image {
        Image::Flat(top) if !is_cube && !is_volume => lazy_stored_levels(loader, path, tag, index, top.width, top.height),
        Image::Cube { size, .. } if is_cube && *size == base_width as usize => (1..levels)
            .map(|level| {
                let edge = side(base_width, level);
                let faces = std::array::from_fn(|face| {
                    lazy_from_tag(loader, path, index, edge, edge, move |image, palette| {
                        let format = image.format().ok()?;
                        let data = image.cube_face_level_bytes(level, face as u32).ok()?;
                        blam_tags::bitmap::decode::decode_to_rgba8(format, edge as u32, edge as u32, data, palette).ok()
                    })
                });
                Image::Cube { size: edge, faces }
            })
            .collect(),
        Image::Volume { width, height, depth: top_depth, .. }
            if is_volume && *width == base_width as usize && *height == base_height as usize && *top_depth == depth as usize =>
        {
            (1..levels)
                .map(|level| {
                    let (w, h, d) = (side(base_width, level), side(base_height, level), side(depth, level));
                    let rgba = lazy_from_tag(loader, path, index, w, h * d, move |image, palette| {
                        let format = image.format().ok()?;
                        let mut rgba = Vec::new();
                        for slice in 0..d as u32 {
                            let data = image.volume_level_bytes(level, slice).ok()?;
                            rgba.extend(blam_tags::bitmap::decode::decode_to_rgba8(format, w as u32, h as u32, data, palette).ok()?);
                        }
                        Some(rgba)
                    });
                    Image::Volume { width: w, height: h, depth: d, rgba }
                })
                .collect()
        }
        _ => bitmap_stored_levels(tag, index, image),
    }
}

/// Image `index` of the bitmap at `path` as a 2D image, in a shared `Arc`:
/// how a texture with no pass binding reads its bitmap (a light volume's, a
/// liquid's, the globals' glow, a detail object plate).
pub fn read_bitmap_2d(loader: &TagLoader, path: &str, index: usize) -> Option<Arc<Image>> {
    decode_image(loader, path, SamplerKind::Texture2D, index).map(Arc::new)
}

/// [`decode_image`] in a shared `Arc`, with the levels its bitmap stores
/// registered for a cube or volume too ([`stored_levels`]), which
/// [`decode_image`] cannot do for an image it hands back by value. For a
/// game bitmap a renderer uploads without carrying its levels itself.
pub fn decode_game_image(
    loader: &TagLoader,
    path: &str,
    kind: SamplerKind,
    index: usize,
) -> Option<Arc<Image>> {
    let image = Arc::new(decode_image(loader, path, kind, index)?);
    if !matches!(*image, Image::Flat(_))
        && let Ok(tag) = loader.load(path, "bitmap", *b"bitm")
    {
        register_whole_levels(&image, bitmap_stored_levels_lazy(loader, path, &tag, index, &image));
    }
    Some(image)
}


/// One layer of a texture array at mip `level`. Each layer keeps its whole
/// chain, one after another (`globals\global_render_texture` is 14 chains
/// of 21844 bytes), where a volume's slices lie together a level at a time.
pub fn array_layer_bytes<'a>(
    image: &blam_tags::bitmap::BitmapImage<'a>,
    layer: u32,
    level: u32,
) -> Option<&'a [u8]> {
    let format = image.format().ok()?;
    let (width, height) = (image.width(), image.height());
    let chain = format.surface_bytes(width, height, image.mipmap_levels());
    let before = format.surface_bytes(width, height, level);
    let size = format.level_bytes((width >> level).max(1), (height >> level).max(1));
    let start = usize::try_from(layer as u64 * chain + before).ok()?;
    image
        .pixel_bytes()
        .ok()?
        .get(start..start.checked_add(size as usize)?)
}

/// Reach's LOD bias for a map bound to `bitmap`: the parameter's own `(bitmap flags, bitmap
/// sharpen mode)` when it names a bitmap of its own.
pub fn reach_lod_bias_with(loader: &TagLoader, own: Option<(i16, i16)>, bitmap: &str) -> LodBias {
    const SHARPEN: i16 = 0x20;
    let mode = match own {
        Some((flags, sharpen)) if flags & SHARPEN != 0 => (sharpen & 0xF) as u8,
        _ => 10,
    };
    let by_height = loader
        .load(bitmap, "bitmap", *b"bitm")
        .ok()
        .and_then(|tag| tag.root().read_enum_name("Usage"))
        .is_some_and(|usage| usage.eq_ignore_ascii_case("self-illum map"));
    LodBias { mode, by_height }
}

