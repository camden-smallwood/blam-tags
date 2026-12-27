//! What each game does with a bitmap once it is read: which image a number
//! names, which stored levels and formats the card gets, which of them it
//! reads as sRGB, and the filter a stored filter mode becomes.

use blam_tags::bitmap::{BitmapCurve, BitmapFormat};
use blam_tags::render_method::BitmapFilterMode;

use crate::bitmaps::bitmap_images::ImageTexels;

pub use blam_tags::bitmap::PastEnd;

/// The bitmap a texture slot shows for a reference that cannot be loaded.
const INVALID: MissingBitmap = MissingBitmap::Tag(r"rasterizer\invalid");

/// How one game reads bitmaps.
#[derive(Clone, Copy, Debug)]
pub struct BitmapRules {
    /// What a reference that cannot be loaded shows. Halo CE's Sapien does not
    /// load a level with one, so white with a note is our own answer there.
    pub missing: MissingBitmap,
    /// What an image number past the last image names.
    pub past_end: PastEnd,
    /// How many of the stored levels the card gets.
    pub chain: ChainRule,
    /// Which stored formats the card reads as sRGB.
    pub srgb: SrgbFormats,
    /// `y8` and `ay8` read (L, 0, 0, 1): Halo 4 (`halo4_tag_test` 0x141B7E080)
    /// and Halo 2 Anniversary upload them as R8_UNORM, and Direct3D 11's views
    /// have no swizzle. Halo 3 (0x140861E40) and ODST (0x1408E5620) write them
    /// out to RGBA8 before they make the texture: `y8` (L, L, L, 1), `ay8`
    /// (L, L, L, L), `a8y8` (Y, Y, Y, A). Halo CE and Halo 2 expand them too.
    pub luminance_as_red: bool,
    /// The formats the game makes another texture of.
    pub upload: UploadFormats,
    /// `None`: the stored filter mode stays (Halo CE and Halo 2 bake their own
    /// sampler states).
    pub filters: Option<&'static FilterTable>,
    signed_g8b8: bool,
}

impl BitmapRules {
    pub const HALO1: Self = Self {
        missing: MissingBitmap::White,
        past_end: PastEnd::Wrap,
        chain: ChainRule::Halo1Cut,
        srgb: SrgbFormats::None,
        luminance_as_red: false,
        upload: UploadFormats::AsStored,
        filters: None,
        signed_g8b8: false,
    };

    /// The 1999 Halo CE. Its cards read no sRGB texture and got the stored
    /// levels; what a missing bitmap shows is our own answer.
    pub const SPEARTEST: Self = Self {
        missing: MissingBitmap::White,
        past_end: PastEnd::Last,
        chain: ChainRule::Stored,
        srgb: SrgbFormats::None,
        luminance_as_red: false,
        upload: UploadFormats::AsStored,
        filters: None,
        signed_g8b8: false,
    };

    /// A missing bitmap: 0x56ACF0.
    pub const HALO2: Self = Self {
        missing: INVALID,
        past_end: PastEnd::None,
        chain: ChainRule::Stored,
        srgb: SrgbFormats::None,
        luminance_as_red: false,
        upload: UploadFormats::AsStored,
        filters: None,
        // The rasterizer binds the two bytes as R8G8_SNORM (0xF8E2F0).
        signed_g8b8: true,
    };

    /// A missing bitmap: 0x1406BBD60. An image number past the end, a stored
    /// -1 among them: 0x14081D93E.
    pub const HALO3: Self = Self {
        missing: INVALID,
        past_end: PastEnd::Last,
        chain: ChainRule::Stored,
        srgb: SrgbFormats::Five,
        luminance_as_red: false,
        upload: UploadFormats::AsStored,
        filters: Some(&FilterTable::HALO3),
        signed_g8b8: false,
    };

    /// A missing bitmap: 0x1403E7C60.
    pub const ODST: Self = Self {
        missing: INVALID,
        past_end: PastEnd::Last,
        chain: ChainRule::Stored,
        srgb: SrgbFormats::Five,
        luminance_as_red: false,
        upload: UploadFormats::AsStored,
        filters: Some(&FilterTable::ODST),
        signed_g8b8: false,
    };

    /// A missing bitmap: 0x140809470.
    pub const REACH: Self = Self {
        missing: INVALID,
        past_end: PastEnd::Last,
        chain: ChainRule::Stored,
        srgb: SrgbFormats::ByCurve,
        luminance_as_red: false,
        upload: UploadFormats::Reach,
        filters: Some(&FilterTable::REACH),
        signed_g8b8: false,
    };

    /// A missing bitmap: 0x140C279A0.
    pub const HALO4: Self = Self {
        missing: MissingBitmap::Zero,
        past_end: PastEnd::Last,
        chain: ChainRule::Stored,
        srgb: SrgbFormats::Five,
        luminance_as_red: true,
        upload: UploadFormats::Halo4,
        filters: Some(&FilterTable::REACH),
        signed_g8b8: false,
    };

    /// A missing bitmap: 0x140C762B0.
    pub const H2A: Self = Self {
        missing: MissingBitmap::Zero,
        past_end: PastEnd::Last,
        chain: ChainRule::Stored,
        srgb: SrgbFormats::Five,
        luminance_as_red: true,
        upload: UploadFormats::Halo4,
        filters: Some(&FilterTable::REACH),
        signed_g8b8: false,
    };

    /// The shared readers' own behavior, for a game whose renderer was not
    /// read.
    pub const PLAIN: Self = Self {
        missing: MissingBitmap::White,
        past_end: PastEnd::Last,
        chain: ChainRule::Stored,
        srgb: SrgbFormats::ByCurve,
        luminance_as_red: false,
        upload: UploadFormats::AsStored,
        filters: None,
        signed_g8b8: false,
    };

    /// What a texel of a stored `format` means to the card, as
    /// `bitmap_format_to_hardware_format_pc_unchecked` chooses its DXGI
    /// format. Asked with the format the tag stores, not with the one
    /// [`Self::upload`] makes of it.
    pub fn texels(&self, format: BitmapFormat, curve: BitmapCurve) -> ImageTexels {
        if format.is_signed() || (self.signed_g8b8 && format == BitmapFormat::G8b8) {
            return ImageTexels::Signed;
        }
        match self.srgb {
            SrgbFormats::None => ImageTexels::Linear,
            // The Xbox 360's `dxn`, which these games' own table has as
            // BC5_SNORM.
            SrgbFormats::Five if format == BitmapFormat::Dxn => ImageTexels::Signed,
            SrgbFormats::Five => {
                let twin = matches!(
                    format,
                    BitmapFormat::X8r8g8b8 | BitmapFormat::A8r8g8b8 | BitmapFormat::Dxt1 | BitmapFormat::Dxt3 | BitmapFormat::Dxt5
                );
                let decoded = matches!(curve, BitmapCurve::Unknown | BitmapCurve::XrgbGamma2 | BitmapCurve::Srgb);
                if twin && decoded { ImageTexels::Srgb } else { ImageTexels::Linear }
            }
            SrgbFormats::ByCurve => {
                let decoded = match curve {
                    BitmapCurve::Unknown => format.is_default_srgb(),
                    BitmapCurve::XrgbGamma2 | BitmapCurve::Srgb => true,
                    BitmapCurve::Gamma2 | BitmapCurve::Linear | BitmapCurve::OffsetLog => false,
                };
                if decoded { ImageTexels::Srgb } else { ImageTexels::Linear }
            }
        }
    }
}

/// Which stored formats have a texture that the card decodes from sRGB.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SrgbFormats {
    /// Halo CE, Halo 2: no sRGB texture anywhere.
    None,
    /// Halo 3 (0x14082CD30 with the row at 0x141047920), ODST (0x1408B99B0),
    /// Halo 4 (0x1408D9510) and Halo 2 Anniversary: only `x8r8g8b8`,
    /// `a8r8g8b8`, `dxt1`, `dxt3` and `dxt5` have an sRGB twin, taken when the
    /// curve is unknown, xRGB or sRGB. Every other format is linear, whatever
    /// its curve.
    Five,
    /// Reach: any unsigned format whose curve is xRGB or sRGB, or unknown with
    /// [`BitmapFormat::is_default_srgb`].
    ByCurve,
}

/// What a reference that cannot be loaded shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MissingBitmap {
    White,
    /// The slot has no texture and reads 0 in every channel.
    Zero,
    /// This bitmap in its place.
    Tag(&'static str),
}

/// How many of a bitmap's stored levels the card gets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChainRule {
    /// Exactly the stored levels: none is made, none is left out.
    Stored,
    /// Halo CE (0x716C70, asked by the texture maker 0x600620): a block format
    /// stops at its 4x4 level, and a picture whose sides are not powers of two
    /// has its largest level only.
    Halo1Cut,
}

impl ChainRule {
    /// How many levels, the largest among them, of a picture of `size` (width,
    /// height, depth) that stores `stored` of them.
    pub fn levels(self, format: BitmapFormat, size: [u32; 3], stored: u32) -> u32 {
        match self {
            Self::Stored => stored,
            Self::Halo1Cut => {
                let [width, height, depth] = size;
                if !(width.is_power_of_two() && height.is_power_of_two()) {
                    return stored.min(1);
                }
                if !format.is_compressed() {
                    return stored;
                }
                let blocks = (width / 4).max(height / 4).max(depth).max(1);
                stored.min(1 + blocks.ilog2())
            }
        }
    }
}

/// The formats a game makes another texture of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UploadFormats {
    AsStored,
    /// `dxn_mono_alpha` goes up as BC5 (0x140B70010): it reads (L, A, 0, 1).
    Reach,
    /// As [`Self::Reach`], and `dxn` as BC5_SNORM.
    Halo4,
}

impl UploadFormats {
    /// The format whose texture the game makes of a stored one: the blocks are
    /// the same, the card reads them as the other.
    pub fn format(self, stored: BitmapFormat) -> BitmapFormat {
        match (self, stored) {
            (Self::Reach | Self::Halo4, BitmapFormat::DxnMonoAlpha) => BitmapFormat::Dxn,
            (Self::Halo4, BitmapFormat::Dxn) => BitmapFormat::DxnSnorm,
            (Self::AsStored | Self::Reach | Self::Halo4, format) => format,
        }
    }
}

/// One entry of a renderer's filter table: what its Direct3D 11 filter samples
/// like, and `MaxAnisotropy` for the anisotropic ones.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TableFilter {
    Point,
    Bilinear,
    Trilinear,
    Anisotropic(u16),
}

/// A renderer's filter for each stored filter mode, as its sampler builder
/// reads it, under the throttle's `anisotropy level` (Halo 3 +0x38, Reach
/// +0x48, Halo 4 and Halo 2 Anniversary +0x44).
#[derive(Clone, Copy, Debug)]
pub struct FilterTable {
    rows: [TableFilter; 10],
    /// The highest place an anisotropic entry keeps at a level under, at and
    /// over 1.
    caps: [u8; 3],
    /// Place 9 falls to 8, not to the cap, when the cap's anisotropy is under
    /// its own.
    nine_falls: bool,
    /// The mode every stored one is replaced with before the table is asked.
    forced: Option<[u8; 10]>,
}

impl FilterTable {
    /// 0x140858450 with the table at 0x141052A90. Places 8 and 9 are the
    /// comparison filters 0x80 and 0x94, sampled here without the comparison.
    const HALO3: Self = {
        use TableFilter::{Anisotropic as A, Bilinear as B, Point as P, Trilinear as T};
        Self { rows: [T, P, B, A(1), A(4), A(8), A(16), B, P, B], caps: [3, 4, 5], nine_falls: false, forced: None }
    };

    /// 0x1408E2960 with the table at 0x141102140. The material's submit
    /// (0x1408A6660) first replaces the stored mode with a row of its own
    /// (0x1410F47F0 + 16), which makes nearly every one 8x, cut to 4x at level
    /// 1.
    const ODST: Self = {
        use TableFilter::{Anisotropic as A, Bilinear as B, Point as P, Trilinear as T};
        Self {
            rows: [T, P, B, A(1), A(2), A(3), A(4), A(8), A(16), B],
            caps: [3, 6, 7],
            nine_falls: false,
            forced: Some([7, 1, 7, 7, 7, 7, 7, 9, 7, 8]),
        }
    };

    /// Reach 0x140BDE520 (table 0x141B531E0), and the same entries in Halo 4
    /// 0x140C93BE0 and Halo 2 Anniversary 0x140C96E60. None of the three
    /// forces a mode.
    const REACH: Self = {
        use TableFilter::{Anisotropic as A, Bilinear as B, Point as P, Trilinear as T};
        Self { rows: [T, P, B, A(1), A(4), A(8), A(16), B, T, A(4)], caps: [3, 4, 5], nine_falls: true, forced: None }
    };

    /// The mode a stored one samples as at the throttle's anisotropy `level`,
    /// in the shared enum's meanings: point, bilinear, trilinear (anisotropy
    /// of 1 among it), or anisotropy of 2, 3, 4, 8 or 16. A mode the table has
    /// no place for stays as it is.
    pub fn filter(&self, stored: BitmapFilterMode, level: f32) -> BitmapFilterMode {
        let Some(place) = self.place(stored) else { return stored };
        let place = self.forced.map_or(place, |forced| forced[usize::from(place)]);
        match self.rows[usize::from(self.capped(place, level))] {
            TableFilter::Point => BitmapFilterMode::Point,
            TableFilter::Bilinear => BitmapFilterMode::Bilinear,
            TableFilter::Trilinear | TableFilter::Anisotropic(0 | 1) => BitmapFilterMode::Trilinear,
            TableFilter::Anisotropic(2) => BitmapFilterMode::Anisotropic2Expensive,
            TableFilter::Anisotropic(3) => BitmapFilterMode::Anisotropic3Expensive,
            TableFilter::Anisotropic(4..=7) => BitmapFilterMode::Anisotropic4Expensive,
            TableFilter::Anisotropic(8..=15) => BitmapFilterMode::Anisotropic8,
            TableFilter::Anisotropic(16..) => BitmapFilterMode::Anisotropic16,
        }
    }

    /// The stored index of a mode. The shared enum has Halo 3's order, in
    /// which the 8x and 16x that ODST stores as 8 and 9 come last.
    fn place(&self, stored: BitmapFilterMode) -> Option<u8> {
        use BitmapFilterMode as Mode;
        Some(match stored {
            Mode::Trilinear => 0,
            Mode::Point => 1,
            Mode::Bilinear => 2,
            Mode::Anisotropic1 => 3,
            Mode::Anisotropic2Expensive => 4,
            Mode::Anisotropic3Expensive => 5,
            Mode::Anisotropic4Expensive => 6,
            Mode::LightprobeTextureArray => 7,
            Mode::ComparisonPoint => 8,
            Mode::ComparisonBilinear => 9,
            Mode::Anisotropic8 if self.forced.is_some() => 8,
            Mode::Anisotropic16 if self.forced.is_some() => 9,
            Mode::Anisotropic8
            | Mode::Anisotropic16
            | Mode::Unused0
            | Mode::Unused1
            | Mode::TextureArrayQuadlinear
            | Mode::TextureArrayQuadanisotropic2 => return None,
        })
    }

    /// `place` after the cap: an anisotropic entry past it takes the cap's own
    /// place, other entries stay.
    fn capped(&self, place: u8, level: f32) -> u8 {
        let anisotropy = |place: u8| match self.rows[usize::from(place)] {
            TableFilter::Anisotropic(most) => Some(most),
            TableFilter::Point | TableFilter::Bilinear | TableFilter::Trilinear => None,
        };
        let Some(own) = anisotropy(place) else { return place };
        let [under, at, over] = self.caps;
        let cap = if level < 1.0 {
            under
        } else if level > 1.0 {
            over
        } else {
            at
        };
        if place <= cap {
            place
        } else if place == 9 && self.nine_falls {
            if anisotropy(cap).unwrap_or(1) < own { 8 } else { 9 }
        } else {
            cap
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ImageTexels::{Linear, Signed, Srgb};

    const FIVE: [BitmapFormat; 5] =
        [BitmapFormat::X8r8g8b8, BitmapFormat::A8r8g8b8, BitmapFormat::Dxt1, BitmapFormat::Dxt3, BitmapFormat::Dxt5];

    /// The five formats with an sRGB twin, `y8` with an xRGB curve and `dxn`,
    /// in each game. `y8` is the one that tells Halo 3's rule from Reach's.
    #[test]
    fn each_game_reads_srgb_through_its_own_formats() {
        for format in FIVE {
            for rules in [BitmapRules::HALO1, BitmapRules::HALO2] {
                assert_eq!(rules.texels(format, BitmapCurve::Srgb), Linear, "{format:?}: no sRGB texture");
            }
            for rules in [BitmapRules::HALO3, BitmapRules::ODST, BitmapRules::REACH, BitmapRules::HALO4, BitmapRules::H2A, BitmapRules::PLAIN] {
                for curve in [BitmapCurve::Unknown, BitmapCurve::XrgbGamma2, BitmapCurve::Srgb] {
                    assert_eq!(rules.texels(format, curve), Srgb, "{format:?} {curve:?}");
                }
                for curve in [BitmapCurve::Gamma2, BitmapCurve::Linear, BitmapCurve::OffsetLog] {
                    assert_eq!(rules.texels(format, curve), Linear, "{format:?} {curve:?}");
                }
            }
        }
        let gray = |rules: BitmapRules| rules.texels(BitmapFormat::Y8, BitmapCurve::XrgbGamma2);
        for rules in [BitmapRules::HALO3, BitmapRules::ODST, BitmapRules::HALO4, BitmapRules::H2A] {
            assert_eq!(gray(rules), Linear);
            assert_eq!(rules.texels(BitmapFormat::Dxn, BitmapCurve::Unknown), Signed);
        }
        assert_eq!(gray(BitmapRules::REACH), Srgb);
        assert_eq!(BitmapRules::REACH.texels(BitmapFormat::Dxn, BitmapCurve::Unknown), Linear);
    }

    #[test]
    fn signed_formats_read_signed_in_every_game_whatever_the_curve() {
        let signed = [
            BitmapFormat::DxnSnorm,
            BitmapFormat::V8u8,
            BitmapFormat::Q8w8v8u8,
            BitmapFormat::V16u16,
            BitmapFormat::Signedr16g16b16a16,
        ];
        let games = [
            BitmapRules::HALO1,
            BitmapRules::HALO2,
            BitmapRules::HALO3,
            BitmapRules::ODST,
            BitmapRules::REACH,
            BitmapRules::HALO4,
            BitmapRules::H2A,
            BitmapRules::PLAIN,
        ];
        for format in signed {
            for rules in games {
                assert_eq!(rules.texels(format, BitmapCurve::Linear), Signed);
                assert_eq!(rules.texels(format, BitmapCurve::Srgb), Signed);
            }
        }
    }

    #[test]
    fn only_halo2_reads_g8b8_as_signed_components() {
        assert_eq!(BitmapRules::HALO2.texels(BitmapFormat::G8b8, BitmapCurve::Unknown), Signed);
        assert_eq!(BitmapRules::HALO1.texels(BitmapFormat::G8b8, BitmapCurve::Unknown), Linear);
        assert_eq!(BitmapRules::HALO3.texels(BitmapFormat::G8b8, BitmapCurve::Unknown), Linear);
    }

    /// Where the curve is unknown, Reach goes by the format: float, 16-bit and
    /// normal-map formats are linear.
    #[test]
    fn an_unknown_curve_falls_back_on_the_format() {
        let unknown = |format| BitmapRules::REACH.texels(format, BitmapCurve::Unknown);
        assert_eq!(unknown(BitmapFormat::Dxt5a), Srgb);
        for format in [
            BitmapFormat::Abgrfp16,
            BitmapFormat::F16Mono,
            BitmapFormat::F16Red,
            BitmapFormat::L16,
            BitmapFormat::R16g16,
            BitmapFormat::Dxt5nm,
        ] {
            assert_eq!(unknown(format), Linear, "{format:?}");
        }
    }

    /// Halo CE's chain: a 128x128 block map keeps 128 to 4 of its eight levels,
    /// and one with sides that are no powers of two its largest. The controls:
    /// the same map uncompressed, a chain that is short already, and the rule
    /// of the other games.
    #[test]
    fn halo1_stops_a_block_chain_at_four_by_four() {
        let cut = |format, size, stored| ChainRule::Halo1Cut.levels(format, size, stored);
        assert_eq!(cut(BitmapFormat::Dxt1, [128, 128, 1], 8), 6);
        assert_eq!(cut(BitmapFormat::Bc7, [256, 64, 1], 9), 7, "the longer side counts");
        assert_eq!(cut(BitmapFormat::Dxt5, [4, 4, 1], 3), 1);
        assert_eq!(cut(BitmapFormat::Dxt5, [2, 2, 1], 2), 1);
        assert_eq!(cut(BitmapFormat::Dxt3, [60, 60, 1], 6), 1);
        assert_eq!(cut(BitmapFormat::A8r8g8b8, [30, 48, 1], 5), 1);
        assert_eq!(cut(BitmapFormat::A8r8g8b8, [128, 128, 1], 8), 8, "control: no blocks");
        assert_eq!(cut(BitmapFormat::Dxt1, [128, 128, 1], 3), 3, "control: short already");
        assert_eq!(ChainRule::Stored.levels(BitmapFormat::Dxt1, [128, 128, 1], 8), 8, "control: the other games");
    }

    #[test]
    fn two_channel_blocks_go_up_as_the_games_texture() {
        use BitmapFormat::{Dxn, DxnMonoAlpha, DxnSnorm, Dxt5a};
        assert_eq!([DxnMonoAlpha, Dxn, DxnSnorm, Dxt5a].map(|format| UploadFormats::Reach.format(format)), [Dxn, Dxn, DxnSnorm, Dxt5a]);
        assert_eq!([DxnMonoAlpha, Dxn, DxnSnorm, Dxt5a].map(|format| UploadFormats::Halo4.format(format)), [Dxn, DxnSnorm, DxnSnorm, Dxt5a]);
        assert_eq!([DxnMonoAlpha, Dxn].map(|format| UploadFormats::AsStored.format(format)), [DxnMonoAlpha, Dxn], "control");
    }

    /// The places of a table after the cap. At level 1 Halo 3, Reach, Halo 4
    /// and Halo 2 Anniversary stop at place 4 (4x) and ODST at 6 (4x); Reach's
    /// 9 stays. Under 1 every table stops at 3 and Reach's 9 falls to 8; over
    /// 1 one more step gets through. Halo 3's 8 and 9 (comparison) are never
    /// capped.
    #[test]
    fn places_take_the_throttles_anisotropy_cap() {
        let at = |table: FilterTable, level: f32| (0u8..10).map(|place| table.capped(place, level)).collect::<Vec<_>>();
        assert_eq!(at(FilterTable::HALO3, 1.0), [0, 1, 2, 3, 4, 4, 4, 7, 8, 9]);
        assert_eq!(at(FilterTable::ODST, 1.0), [0, 1, 2, 3, 4, 5, 6, 6, 6, 9]);
        assert_eq!(at(FilterTable::REACH, 1.0), [0, 1, 2, 3, 4, 4, 4, 7, 8, 9]);
        assert_eq!(at(FilterTable::REACH, 0.0), [0, 1, 2, 3, 3, 3, 3, 7, 8, 8]);
        assert_eq!(at(FilterTable::HALO3, 0.0), [0, 1, 2, 3, 3, 3, 3, 7, 8, 9]);
        assert_eq!(at(FilterTable::ODST, 2.0), [0, 1, 2, 3, 4, 5, 6, 7, 7, 9]);
    }

    /// The first twelve modes of the shared enum, in its order.
    fn modes() -> [BitmapFilterMode; 12] {
        use BitmapFilterMode as M;
        [
            M::Trilinear,
            M::Point,
            M::Bilinear,
            M::Anisotropic1,
            M::Anisotropic2Expensive,
            M::Anisotropic3Expensive,
            M::Anisotropic4Expensive,
            M::LightprobeTextureArray,
            M::ComparisonPoint,
            M::ComparisonBilinear,
            M::Anisotropic8,
            M::Anisotropic16,
        ]
    }

    /// Halo 3's "anisotropic (2) expensive" is 4x, its "(1)" trilinear;
    /// Reach's 9 (texture array quadanisotropic) is 4x.
    #[test]
    fn stored_modes_sample_as_the_tables_say() {
        use BitmapFilterMode as M;
        let a4 = M::Anisotropic4Expensive;
        let first_ten = |table: FilterTable| modes().map(|mode| table.filter(mode, 1.0))[..10].to_vec();
        assert_eq!(
            first_ten(FilterTable::HALO3),
            [M::Trilinear, M::Point, M::Bilinear, M::Trilinear, a4, a4, a4, M::Bilinear, M::Point, M::Bilinear]
        );
        assert_eq!(
            first_ten(FilterTable::REACH),
            [M::Trilinear, M::Point, M::Bilinear, M::Trilinear, a4, a4, a4, M::Bilinear, M::Trilinear, a4]
        );
        assert_eq!(FilterTable::HALO3.filter(M::Anisotropic4Expensive, 2.0), M::Anisotropic8);
        assert_eq!(FilterTable::HALO3.filter(M::TextureArrayQuadlinear, 1.0), M::TextureArrayQuadlinear, "control: no place in the table");
    }

    /// ODST's materials read nearly every texture alike: all but `point` and
    /// the lightprobe array take the throttle's highest anisotropy.
    #[test]
    fn odst_forces_the_modes_of_its_materials() {
        use BitmapFilterMode as M;
        for (level, forced) in [(0.5, M::Trilinear), (1.0, M::Anisotropic4Expensive), (2.0, M::Anisotropic8)] {
            for mode in modes() {
                let expected = match mode {
                    M::Point => M::Point,
                    M::LightprobeTextureArray => M::Bilinear,
                    _ => forced,
                };
                assert_eq!(FilterTable::ODST.filter(mode, level), expected, "{mode:?} at {level}");
            }
        }
    }
}
