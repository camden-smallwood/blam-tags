//! Pictures our own code makes, what a texel means to the card and how it is
//! sampled, and the few texels that code reads itself: shared by every game's
//! drawing.

use blam_tags::bitmap::{BitmapFormat, BitmapHeader, BitmapUsage};
use blam_tags::game::GameId;
use blam_tags::math::color_math::{linear_to_srgb, srgb_to_linear};
use blam_tags::render_method::{BitmapAddressMode, BitmapFilterMode};

use crate::bitmaps::bitmap_header::{not_usable, read_level, readable_image};
use crate::game::game_rules::GameRules;
use crate::tag_files::{TagLoadError, Tags};

/// A picture our own code makes: noise, a gradient, a normalization cube, a
/// table. A tag's pictures are never held like this.
#[derive(Clone, Debug, PartialEq)]
pub struct MadeImage {
    pub shape: ImageShape,
    pub width: u32,
    pub height: u32,
    pub texels: ImageTexels,
    /// RGBA8, the largest level first; one entry is a picture without mips.
    /// The faces (+X -X +Y -Y +Z -Z), layers or slices of a level lie one
    /// behind the other. A [`ImageTexels::Signed`] byte is the value plus 128,
    /// as the bitmap decoders write one.
    pub levels: Vec<Vec<u8>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImageShape {
    Flat,
    Cube,
    Volume { depth: u32 },
    Array { layers: u32 },
}

impl MadeImage {
    /// A flat picture without mips.
    pub fn flat(width: u32, height: u32, texels: ImageTexels, rgba: Vec<u8>) -> Self {
        Self { shape: ImageShape::Flat, width, height, texels, levels: vec![rgba] }
    }

    /// With every level down to 1x1 (a volume to 1x1x1), each averaged from the
    /// one above it in the space of `texels`: sRGB colors as light, signed
    /// texels as signed values.
    pub fn with_chain(mut self) -> Self {
        self.levels.truncate(1);
        let (layers, depth) = match self.shape {
            ImageShape::Flat => (1, 1),
            ImageShape::Cube => (6, 1),
            ImageShape::Volume { depth } => (1, depth),
            ImageShape::Array { layers } => (layers, 1),
        };
        let mut size = [self.width, self.height, depth].map(|side| side.max(1) as usize);
        while size != [1; 3] {
            let Some(above) = self.levels.last() else { break };
            let next = level_below(above, size, layers as usize, self.texels);
            self.levels.push(next);
            size = size.map(|side| (side / 2).max(1));
        }
        self
    }
}

/// The level below `level`, which holds `layers` pictures of `size` (width,
/// height, depth): each texel is the mean of the two texels on each side that
/// it covers. A side of one texel counts that texel twice.
fn level_below(level: &[u8], size: [usize; 3], layers: usize, texels: ImageTexels) -> Vec<u8> {
    let [width, height, depth] = size;
    let [half_width, half_height, half_depth] = size.map(|side| (side / 2).max(1));
    let covered = |at: usize, side: usize| [(2 * at).min(side - 1), (2 * at + 1).min(side - 1)];
    let mut out = Vec::with_capacity(half_width * half_height * half_depth * layers * 4);
    for layer in 0..layers {
        for z in 0..half_depth {
            for y in 0..half_height {
                for x in 0..half_width {
                    let mut sums = [0.0f32; 4];
                    for slice in covered(z, depth) {
                        for row in covered(y, height) {
                            for column in covered(x, width) {
                                let at = (((layer * depth + slice) * height + row) * width + column) * 4;
                                let texel = level.get(at..at + 4).unwrap_or(&[0; 4]);
                                for (channel, (sum, byte)) in sums.iter_mut().zip(texel).enumerate() {
                                    *sum += texels.averaged(channel, *byte);
                                }
                            }
                        }
                    }
                    out.extend((0..4).map(|channel| texels.stored(channel, sums[channel] / 8.0)));
                }
            }
        }
    }
    out
}

/// A texture's address and filter modes, as its material bakes them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Sampler {
    /// U and V.
    pub address: [BitmapAddressMode; 2],
    /// The third axis of a volume. Halo 2 sets it from a field of its own;
    /// cubes ignore all three.
    pub address_w: BitmapAddressMode,
    /// The mode as the tag stores it. [`mcc_sampler_filter`] says how a game
    /// samples it, once, where the sampler is made.
    pub filter: BitmapFilterMode,
    /// The mip levels the level of detail is clamped to, finest first
    /// (Direct3D 11's `MinLOD`, `MaxLOD`; `None`: unclamped). Only Halo 4 and
    /// H2AMP materials set them.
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

/// The filter a stored mode becomes in `game` ([`BitmapRules::filters`]) under
/// the throttle's anisotropy `level`, which is 1.0 without a throttle: every
/// kit throttle's element for one player holds that (H2AMP sapien
/// `update_current_performance_throttles` 0x140C098A0, Halo 3 sapien
/// 0x1408090B0). `game` `None`: a pass that sets its sampler itself, whose mode
/// stays.
///
/// [`BitmapRules::filters`]: crate::bitmaps::bitmap_rules::BitmapRules::filters
pub fn mcc_sampler_filter(game: Option<GameId>, stored: BitmapFilterMode, level: f32) -> BitmapFilterMode {
    GameRules::of(game).bitmaps.filters.map_or(stored, |table| table.filter(stored, level))
}

/// Reach's LOD bias for a map bound to the bitmap of `header`: `own` is the
/// parameter's `(bitmap flags, bitmap sharpen mode)` when it names a bitmap of
/// its own. Without flag 0x20 the mode is 10.
pub fn reach_lod_bias(own: Option<(i16, i16)>, header: &BitmapHeader) -> LodBias {
    const SHARPEN: i16 = 0x20;
    let mode = match own {
        Some((flags, sharpen)) if flags & SHARPEN != 0 => (sharpen & 0xF) as u8,
        Some(_) | None => 10,
    };
    LodBias { mode, by_height: header.usage.is_some_and(|usage| usage.get() == BitmapUsage::SelfIllumMap) }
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
    /// A byte of `channel` as the value that averages are taken of: sRGB as
    /// light but for the alpha, signed as the signed number.
    fn averaged(self, channel: usize, byte: u8) -> f32 {
        let value = f32::from(byte);
        match self {
            Self::Srgb if channel < 3 => srgb_to_linear(value / 255.0),
            Self::Linear | Self::Srgb => value,
            Self::Signed => value - 128.0,
        }
    }

    /// The byte of such a value: the inverse of [`Self::averaged`].
    fn stored(self, channel: usize, value: f32) -> u8 {
        let byte = match self {
            Self::Srgb if channel < 3 => (linear_to_srgb(value) * 255.0).round(),
            Self::Linear | Self::Srgb => value.round(),
            Self::Signed => value.round() + 128.0,
        };
        byte as u8
    }
}

/// How a texture coordinate finds its texel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fetch {
    /// Halo CE's `bitmap_2d_get_pixel` (0x4E73A0): `int(size * uv - 0.5)`, cut
    /// toward zero, and always wrapped.
    Halo1,
    /// The texel the coordinate lies in, by the address mode.
    Floor,
}

/// One level of one image for code that reads texels itself: light samples,
/// tints of effects, movement by a picture.
#[derive(Clone)]
pub struct TexelReader {
    width: u32,
    height: u32,
    texels: ImageTexels,
    fetch: Fetch,
    rgba: Vec<u8>,
}

/// Its size, not its texels.
impl std::fmt::Debug for TexelReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TexelReader({}x{} {:?} {:?})", self.width, self.height, self.texels, self.fetch)
    }
}

impl TexelReader {
    /// Level `level` of the image that `image` means in this game, or its
    /// smallest one if there are fewer. The first face, layer or slice of an
    /// image that has several. Reads that level's bytes only.
    pub fn load(tags: &Tags, header: &BitmapHeader, image: u32, level: u32) -> Result<Self, TagLoadError> {
        let rules = tags.rules().bitmaps;
        let halo1 = tags.game() == Some(GameId::HaloCe);
        let image = readable_image(header, image, rules.past_end)?;
        let stored = header.first_part_of_level(image, level).ok_or_else(|| not_usable("the image has no levels"))?;
        let texels = rules.texels(stored.format, stored.curve);
        let mut rgba = read_level(tags, &stored)?;
        match stored.format {
            // A8_UNORM reads black with its alpha (Halo 2 0xF8E2F0, Halo 3
            // `halo3.dll` 0x180801D30, Reach `haloreach.dll` 0x180A32D70).
            BitmapFormat::A8 if !halo1 => rgba.as_chunks_mut::<4>().0.iter_mut().for_each(|[red, green, blue, _]| {
                [*red, *green, *blue] = [0; 3];
            }),
            BitmapFormat::Y8 | BitmapFormat::Ay8 if rules.luminance_as_red => {
                rgba.as_chunks_mut::<4>().0.iter_mut().for_each(|[_, green, blue, alpha]| {
                    [*green, *blue, *alpha] = [0, 0, 255];
                });
            }
            // The export decoder interprets these bytes as unsigned blue and
            // green; Halo 2 binds them as signed red and green (0xF8E2F0).
            BitmapFormat::G8b8 if texels == ImageTexels::Signed => {
                for texel in rgba.as_chunks_mut::<4>().0 {
                    let [_, green, blue, _] = *texel;
                    *texel = [blue ^ 128, green ^ 128, 128, 255];
                }
            }
            _ => {}
        }
        Ok(Self {
            width: stored.width,
            height: stored.height,
            texels,
            fetch: if halo1 { Fetch::Halo1 } else { Fetch::Floor },
            rgba,
        })
    }

    pub fn size(&self) -> [u32; 2] {
        [self.width, self.height]
    }

    /// The texel at `uv`, unfiltered. 0..1 as stored, an sRGB one not made
    /// linear; a signed one -1..1. Outside a border address mode's picture: 0.
    pub fn texel(&self, uv: [f32; 2], address: [BitmapAddressMode; 2]) -> [f32; 4] {
        let at = |axis: usize, size: u32| match self.fetch {
            Fetch::Halo1 => Some(wrapped_halo1(uv[axis], size)),
            Fetch::Floor => addressed((uv[axis] * size as f32).floor() as i64, i64::from(size), address[axis]),
        };
        let (Some(x), Some(y)) = (at(0, self.width), at(1, self.height)) else { return [0.0; 4] };
        self.rgba8(x, y).map(|byte| match self.texels {
            ImageTexels::Linear | ImageTexels::Srgb => f32::from(byte) / 255.0,
            ImageTexels::Signed => ((f32::from(byte) - 128.0) / 127.0).max(-1.0),
        })
    }

    /// The bytes of one texel, signed ones plus 128. Zeros outside the picture.
    pub fn rgba8(&self, x: u32, y: u32) -> [u8; 4] {
        if x >= self.width || y >= self.height {
            return [0; 4];
        }
        let at = y as usize * self.width as usize + x as usize;
        self.rgba.as_chunks::<4>().0.get(at).copied().unwrap_or([0; 4])
    }
}

#[cfg(test)]
impl TexelReader {
    /// Stored bytes as a linear picture fetched as from Halo 2 on: what a test
    /// reads without a bitmap tag.
    pub(crate) fn of_rgba8(width: u32, height: u32, rgba: Vec<u8>) -> Self {
        Self { width, height, texels: ImageTexels::Linear, fetch: Fetch::Floor, rgba }
    }
}

/// Halo CE's texel of `size` at a coordinate: a mask where the size is a power
/// of two, else a remainder brought up from below zero.
fn wrapped_halo1(coordinate: f32, size: u32) -> u32 {
    let size = size.max(1) as i32;
    let texel = (size as f32 * coordinate - 0.5) as i32;
    if size & (size - 1) == 0 { (texel & (size - 1)) as u32 } else { texel.rem_euclid(size) as u32 }
}

/// Which texel of `size` a card's address mode gives for a whole texel number.
/// `None`: the border.
fn addressed(texel: i64, size: i64, address: BitmapAddressMode) -> Option<u32> {
    let last = size - 1;
    // Mirrored about 0: -1 is texel 0 again.
    let mirrored = if texel < 0 { -1 - texel } else { texel };
    let texel = match address {
        BitmapAddressMode::Wrap => texel.rem_euclid(size),
        BitmapAddressMode::Clamp => texel.clamp(0, last),
        BitmapAddressMode::Mirror => {
            let turn = texel.rem_euclid(2 * size);
            turn.min(2 * size - 1 - turn)
        }
        BitmapAddressMode::MirrorOnce => mirrored.min(last),
        BitmapAddressMode::BlackBorder => Some(texel).filter(|texel| (0..size).contains(texel))?,
        BitmapAddressMode::MirrorOnceBorder => Some(mirrored).filter(|texel| *texel < size)?,
    };
    u32::try_from(texel).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn filled(shape: ImageShape, size: [u32; 2], texels: ImageTexels, parts: usize) -> MadeImage {
        let [width, height] = size;
        let level = (0..parts * (width * height) as usize * 4).map(|at| (at % 251) as u8).collect();
        MadeImage { shape, width, height, texels, levels: vec![level] }
    }

    /// Every shape goes down to one texel a layer, with all its layers in every
    /// level; a volume loses slices with each.
    #[test]
    fn a_chain_ends_at_one_texel() {
        let lengths = |image: MadeImage| image.with_chain().levels.iter().map(Vec::len).collect::<Vec<_>>();
        assert_eq!(lengths(filled(ImageShape::Flat, [4, 2], ImageTexels::Linear, 1)), [32, 8, 4]);
        assert_eq!(lengths(filled(ImageShape::Cube, [2, 2], ImageTexels::Linear, 6)), [96, 24]);
        assert_eq!(lengths(filled(ImageShape::Array { layers: 3 }, [2, 1], ImageTexels::Linear, 3)), [24, 12]);
        assert_eq!(lengths(filled(ImageShape::Volume { depth: 4 }, [2, 2], ImageTexels::Linear, 4)), [64, 8, 4]);
        assert_eq!(lengths(filled(ImageShape::Flat, [1, 1], ImageTexels::Linear, 1)), [4]);
    }

    /// The mean of black and white: half the byte for linear texels, half the
    /// light for sRGB ones with a linear alpha, and 0 for signed -1 and 1.
    #[test]
    fn levels_average_in_the_space_of_the_texels() {
        let mean = |low: u8, high: u8, texels| {
            let made = MadeImage::flat(2, 1, texels, vec![low, low, low, low, high, high, high, high]).with_chain();
            made.levels[1].clone()
        };
        assert_eq!(mean(0, 255, ImageTexels::Linear), [128; 4]);
        assert_eq!(mean(0, 255, ImageTexels::Srgb), [188, 188, 188, 128]);
        assert_eq!(mean(1, 255, ImageTexels::Signed), [128; 4]);
        assert_eq!(mean(128, 128 + 64, ImageTexels::Signed), [160; 4]);
    }

    /// A layer averages its own texels only.
    #[test]
    fn layers_do_not_run_into_each_other() {
        let level = [vec![10u8; 16], vec![200u8; 16]].concat();
        let made = MadeImage { shape: ImageShape::Array { layers: 2 }, width: 2, height: 2, texels: ImageTexels::Linear, levels: vec![level] };
        assert_eq!(made.with_chain().levels[1], [10, 10, 10, 10, 200, 200, 200, 200]);
    }

    /// A row of `width` texels whose red is their number.
    fn row(width: u8, texels: ImageTexels, fetch: Fetch) -> TexelReader {
        let rgba = (0..width).flat_map(|red| [red, 0, 0, 255]).collect();
        TexelReader { width: u32::from(width), height: 1, texels, fetch, rgba }
    }

    fn red_at(reader: &TexelReader, u: f32, address: BitmapAddressMode) -> f32 {
        (reader.texel([u, 0.0], [address; 2])[0] * 255.0).round()
    }

    /// `int(size * uv - 0.5)`: half a texel lower than the card's, and cut
    /// toward zero, so what lies just below the first texel is still it.
    #[test]
    fn halo1_fetches_half_a_texel_lower_and_wraps() {
        for width in [8, 6] {
            let halo1 = row(width, ImageTexels::Linear, Fetch::Halo1);
            let red = |texel: f32| red_at(&halo1, texel / f32::from(width), BitmapAddressMode::Clamp);
            assert_eq!(red(3.6), 3.0);
            assert_eq!(red(3.4), 2.0, "the control below takes 3");
            assert_eq!(red(0.0), 0.0);
            assert_eq!(red(-0.75), f32::from(width - 1));
            assert_eq!(red(f32::from(width) + 1.75), 1.0);
        }
        let card = row(8, ImageTexels::Linear, Fetch::Floor);
        assert_eq!(red_at(&card, 3.4 / 8.0, BitmapAddressMode::Wrap), 3.0, "control");
    }

    #[test]
    fn a_texel_outside_follows_the_address_mode() {
        use BitmapAddressMode as Mode;
        let reader = row(4, ImageTexels::Linear, Fetch::Floor);
        let at = |mode| [-5.5f32, -0.5, 4.5, 9.5].map(|texel| red_at(&reader, texel / 4.0, mode));
        assert_eq!(at(Mode::Wrap), [2.0, 3.0, 0.0, 1.0]);
        assert_eq!(at(Mode::Clamp), [0.0, 0.0, 3.0, 3.0]);
        assert_eq!(at(Mode::Mirror), [2.0, 0.0, 3.0, 1.0]);
        assert_eq!(at(Mode::MirrorOnce), [3.0, 0.0, 3.0, 3.0]);
        assert_eq!(reader.texel([1.1, 0.0], [Mode::BlackBorder; 2]), [0.0; 4]);
        assert_eq!(reader.texel([-1.1, 0.0], [Mode::MirrorOnceBorder; 2]), [0.0; 4]);
        assert_eq!(red_at(&reader, -0.3, Mode::MirrorOnceBorder), 1.0);
        for mode in [Mode::Wrap, Mode::Clamp, Mode::Mirror] {
            assert_eq!(red_at(&reader, f32::NAN, mode), 0.0, "a broken coordinate still reads");
        }
    }

    #[test]
    fn signed_texels_read_from_minus_one_to_one() {
        let reader = TexelReader { width: 1, height: 1, texels: ImageTexels::Signed, fetch: Fetch::Floor, rgba: vec![255, 128, 1, 0] };
        assert_eq!(reader.texel([0.0; 2], [BitmapAddressMode::Wrap; 2]), [1.0, 0.0, -1.0, -1.0]);
        assert_eq!(reader.rgba8(0, 0), [255, 128, 1, 0]);
        assert_eq!(reader.rgba8(1, 0), [0; 4]);
    }

    /// Flag 0x20 takes the parameter's own mode, and a self-illum map's moves
    /// with the window.
    #[test]
    fn reach_sharpens_by_flag_and_usage() {
        let plain = BitmapHeader::default();
        assert_eq!(reach_lod_bias(None, &plain), LodBias { mode: 10, by_height: false });
        assert_eq!(reach_lod_bias(Some((0x1, 12)), &plain), LodBias { mode: 10, by_height: false });
        assert_eq!(reach_lod_bias(Some((0x21, 12)), &plain), LodBias { mode: 12, by_height: false });
        let lit = BitmapHeader { usage: Some(blam_tags::typed_enums::Enum::from_variant(BitmapUsage::SelfIllumMap)), ..Default::default() };
        assert_eq!(reach_lod_bias(None, &lit), LodBias { mode: 10, by_height: true });
    }

    /// Only the games with a table of their own change a mode.
    #[test]
    fn a_game_without_a_filter_table_keeps_the_stored_mode() {
        let stored = BitmapFilterMode::Anisotropic2Expensive;
        for game in [None, Some(GameId::HaloCe), Some(GameId::Halo2), Some(GameId::CampaignEvolved)] {
            assert_eq!(mcc_sampler_filter(game, stored, 1.0), stored);
        }
        for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp] {
            assert_eq!(mcc_sampler_filter(Some(game), stored, 1.0), BitmapFilterMode::Anisotropic4Expensive);
        }
    }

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
