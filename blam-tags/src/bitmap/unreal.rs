//! Unreal `EPixelFormat`s, as cooked `Texture2D`s name them: each format's
//! block geometry, its `DXGI_FORMAT` for a DDS export, and its decode to RGBA8.
//!
//! A format whose bytes a Halo [`BitmapFormat`] stores and decodes alike
//! decodes through that format in [`super::decode`]; the few with no Halo
//! counterpart (signed BC4, BC6H, `R8G8B8A8`, red-low `A2B10G10R10`) decode
//! through the same walkers there.

use super::dds::*;
use super::decode::{decode_bc4_snorm_mono, decode_bc6h, decode_pixels, decode_to_rgba8};
use super::{BitmapError, BitmapFormat, P8Palette};
use crate::io::slice;

/// An Unreal `EPixelFormat`, parsed from the name a cooked texture carries.
///
/// The name is matched without regard to case or surrounding space. A name this
/// reader does not know is kept in [`Self::Unknown`], so it can still be shown
/// and reported.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum UePixelFormat {
    /// `PF_DXT1` (also read from `PF_BC1`).
    Dxt1,
    /// `PF_DXT3` (also read from `PF_BC2`).
    Dxt3,
    /// `PF_DXT5` (also read from `PF_BC3`).
    Dxt5,
    Bc4,
    Bc4Snorm,
    Bc5,
    Bc5Snorm,
    Bc6h,
    Bc7,
    G8,
    R8,
    L8,
    A8,
    G16,
    R16F,
    R16FFilter,
    R16Uint,
    R16Sint,
    R5G6B5Unorm,
    B5G5R5A1Unorm,
    B8G8R8A8,
    R8G8B8A8,
    A8R8G8B8,
    R8G8B8A8Snorm,
    R8G8B8A8Uint,
    A2B10G10R10,
    G16R16,
    G16R16Snorm,
    R16G16Uint,
    R32Float,
    R32Uint,
    R32Sint,
    FloatR11G11B10,
    FloatRgb,
    FloatRgba,
    A16B16G16R16,
    R16G16B16A16Unorm,
    R16G16B16A16Snorm,
    R16G16B16A16Uint,
    G32R32F,
    A32B32G32R32F,
    /// A name this reader does not know, as the texture spelled it.
    Unknown(String),
}

/// How a format's bytes decode to RGBA8.
#[derive(Clone, Copy)]
enum UeDecode {
    /// Exactly as this Halo format's bytes decode.
    Bitmap(BitmapFormat),
    /// `R8G8B8A8`: already RGBA8.
    Rgba8,
    /// `A2B10G10R10`: red in the low ten bits, the reverse of Halo's
    /// `a2r10g10b10`.
    A2b10g10r10,
    Bc4Snorm,
    Bc6h,
    /// Not decoded.
    None,
}

/// One format's row: its name, `(block width, block height, bytes per
/// block)`, `DXGI_FORMAT` and decode.
struct UeRow {
    name: &'static str,
    block: (u32, u32, u32),
    dxgi: Option<u32>,
    decode: UeDecode,
}

const fn row(name: &'static str, block: (u32, u32, u32), dxgi: Option<u32>, decode: UeDecode) -> UeRow {
    UeRow { name, block, dxgi, decode }
}

const BC8: (u32, u32, u32) = (4, 4, 8);
const BC16: (u32, u32, u32) = (4, 4, 16);
const fn texel(bytes: u32) -> (u32, u32, u32) { (1, 1, bytes) }

impl UePixelFormat {
    /// Every format this reader knows, for [`Self::parse`].
    const KNOWN: [Self; 41] = {
        use UePixelFormat::*;
        [
            Dxt1, Dxt3, Dxt5, Bc4, Bc4Snorm, Bc5, Bc5Snorm, Bc6h, Bc7, G8, R8, L8, A8, G16, R16F,
            R16FFilter, R16Uint, R16Sint, R5G6B5Unorm, B5G5R5A1Unorm, B8G8R8A8, R8G8B8A8, A8R8G8B8,
            R8G8B8A8Snorm, R8G8B8A8Uint, A2B10G10R10, G16R16, G16R16Snorm, R16G16Uint, R32Float,
            R32Uint, R32Sint, FloatR11G11B10, FloatRgb, FloatRgba, A16B16G16R16, R16G16B16A16Unorm,
            R16G16B16A16Snorm, R16G16B16A16Uint, G32R32F, A32B32G32R32F,
        ]
    };

    /// The one table: every known format's row, `None` for [`Self::Unknown`].
    ///
    /// A block of `(1, 1, n)` is an uncompressed format of `n` bytes a pixel,
    /// so every surface is sized by the same formula. Every format with a row
    /// can be sized, which is what lets a stored mip's length be checked
    /// exactly; only some can be decoded or named in a DDS.
    fn row(&self) -> Option<UeRow> {
        use UeDecode as D;
        use UePixelFormat::*;
        let bitmap = UeDecode::Bitmap;
        Some(match self {
            Dxt1 => row("PF_DXT1", BC8, Some(DXGI_FORMAT_BC1_UNORM), bitmap(BitmapFormat::Dxt1)),
            Dxt3 => row("PF_DXT3", BC16, Some(DXGI_FORMAT_BC2_UNORM), bitmap(BitmapFormat::Dxt3)),
            Dxt5 => row("PF_DXT5", BC16, Some(DXGI_FORMAT_BC3_UNORM), bitmap(BitmapFormat::Dxt5)),
            // Grey and opaque, as `dxt5a_mono`, which PC uploads as `BC4_UNORM`.
            Bc4 => row("PF_BC4", BC8, Some(DXGI_FORMAT_BC4_UNORM), bitmap(BitmapFormat::Dxt5aMono)),
            Bc4Snorm => row("PF_BC4_SNORM", BC8, Some(DXGI_FORMAT_BC4_SNORM), D::Bc4Snorm),
            Bc5 => row("PF_BC5", BC16, Some(DXGI_FORMAT_BC5_UNORM), bitmap(BitmapFormat::Dxn)),
            Bc5Snorm => row("PF_BC5_SNORM", BC16, Some(DXGI_FORMAT_BC5_SNORM), bitmap(BitmapFormat::DxnSnorm)),
            Bc6h => row("PF_BC6H", BC16, Some(DXGI_FORMAT_BC6H_UF16), D::Bc6h),
            Bc7 => row("PF_BC7", BC16, Some(DXGI_FORMAT_BC7_UNORM), bitmap(BitmapFormat::Bc7)),
            G8 => row("PF_G8", texel(1), Some(DXGI_FORMAT_R8_UNORM), bitmap(BitmapFormat::Y8)),
            R8 => row("PF_R8", texel(1), Some(DXGI_FORMAT_R8_UNORM), bitmap(BitmapFormat::Y8)),
            L8 => row("PF_L8", texel(1), Some(DXGI_FORMAT_R8_UNORM), D::None),
            A8 => row("PF_A8", texel(1), Some(DXGI_FORMAT_A8_UNORM), bitmap(BitmapFormat::A8)),
            G16 => row("PF_G16", texel(2), Some(DXGI_FORMAT_R16_UNORM), bitmap(BitmapFormat::L16)),
            R16F => row("PF_R16F", texel(2), Some(DXGI_FORMAT_R16_FLOAT), bitmap(BitmapFormat::F16Mono)),
            R16FFilter => row("PF_R16F_FILTER", texel(2), Some(DXGI_FORMAT_R16_FLOAT), bitmap(BitmapFormat::F16Mono)),
            R16Uint => row("PF_R16_UINT", texel(2), Some(DXGI_FORMAT_R16_UINT), D::None),
            R16Sint => row("PF_R16_SINT", texel(2), Some(DXGI_FORMAT_R16_SINT), D::None),
            R5G6B5Unorm => row("PF_R5G6B5_UNORM", texel(2), Some(DXGI_FORMAT_B5G6R5_UNORM), bitmap(BitmapFormat::R5g6b5)),
            B5G5R5A1Unorm => row("PF_B5G5R5A1_UNORM", texel(2), Some(DXGI_FORMAT_B5G5R5A1_UNORM), D::None),
            B8G8R8A8 => row("PF_B8G8R8A8", texel(4), Some(DXGI_FORMAT_B8G8R8A8_UNORM), bitmap(BitmapFormat::A8r8g8b8)),
            R8G8B8A8 => row("PF_R8G8B8A8", texel(4), Some(DXGI_FORMAT_R8G8B8A8_UNORM), D::Rgba8),
            A8R8G8B8 => row("PF_A8R8G8B8", texel(4), None, D::None),
            R8G8B8A8Snorm => row("PF_R8G8B8A8_SNORM", texel(4), Some(DXGI_FORMAT_R8G8B8A8_SNORM), D::None),
            R8G8B8A8Uint => row("PF_R8G8B8A8_UINT", texel(4), Some(DXGI_FORMAT_R8G8B8A8_UINT), D::None),
            A2B10G10R10 => row("PF_A2B10G10R10", texel(4), Some(DXGI_FORMAT_R10G10B10A2_UNORM), D::A2b10g10r10),
            G16R16 => row("PF_G16R16", texel(4), Some(DXGI_FORMAT_R16G16_UNORM), bitmap(BitmapFormat::R16g16)),
            G16R16Snorm => row("PF_G16R16_SNORM", texel(4), Some(DXGI_FORMAT_R16G16_SNORM), D::None),
            R16G16Uint => row("PF_R16G16_UINT", texel(4), Some(DXGI_FORMAT_R16G16_UINT), D::None),
            R32Float => row("PF_R32_FLOAT", texel(4), Some(DXGI_FORMAT_R32_FLOAT), D::None),
            R32Uint => row("PF_R32_UINT", texel(4), Some(DXGI_FORMAT_R32_UINT), D::None),
            R32Sint => row("PF_R32_SINT", texel(4), Some(DXGI_FORMAT_R32_SINT), D::None),
            FloatR11G11B10 => row("PF_FloatR11G11B10", texel(4), Some(DXGI_FORMAT_R11G11B10_FLOAT), D::None),
            FloatRgb => row("PF_FloatRGB", texel(4), Some(DXGI_FORMAT_R11G11B10_FLOAT), D::None),
            FloatRgba => row("PF_FloatRGBA", texel(8), Some(DXGI_FORMAT_R16G16B16A16_FLOAT), bitmap(BitmapFormat::Abgrfp16)),
            A16B16G16R16 => row("PF_A16B16G16R16", texel(8), Some(DXGI_FORMAT_R16G16B16A16_UNORM), bitmap(BitmapFormat::A16b16g16r16)),
            R16G16B16A16Unorm => row("PF_R16G16B16A16_UNORM", texel(8), Some(DXGI_FORMAT_R16G16B16A16_UNORM), bitmap(BitmapFormat::A16b16g16r16)),
            R16G16B16A16Snorm => row("PF_R16G16B16A16_SNORM", texel(8), Some(DXGI_FORMAT_R16G16B16A16_SNORM), D::None),
            R16G16B16A16Uint => row("PF_R16G16B16A16_UINT", texel(8), Some(DXGI_FORMAT_R16G16B16A16_UINT), D::None),
            G32R32F => row("PF_G32R32F", texel(8), Some(DXGI_FORMAT_R32G32_FLOAT), D::None),
            A32B32G32R32F => row("PF_A32B32G32R32F", texel(16), Some(DXGI_FORMAT_R32G32B32A32_FLOAT), bitmap(BitmapFormat::Abgrfp32)),
            Unknown(_) => return None,
        })
    }

    /// The format a cooked texture names, matched without regard to case or
    /// surrounding space. `PF_BC1`, `PF_BC2` and `PF_BC3` read as the `PF_DXT`
    /// formats they are.
    pub fn parse(name: &str) -> Self {
        let trimmed = name.trim();
        let alias = match trimmed.to_ascii_uppercase().as_str() {
            "PF_BC1" => Some(Self::Dxt1),
            "PF_BC2" => Some(Self::Dxt3),
            "PF_BC3" => Some(Self::Dxt5),
            _ => None,
        };
        alias
            .or_else(|| {
                Self::KNOWN
                    .into_iter()
                    .find(|format| format.row().is_some_and(|row| row.name.eq_ignore_ascii_case(trimmed)))
            })
            .unwrap_or_else(|| Self::Unknown(name.to_owned()))
    }

    /// The format's `EPixelFormat` name, or an unknown one as it was spelled.
    pub fn name(&self) -> &str {
        match (self, self.row()) {
            (Self::Unknown(name), _) => name,
            (_, Some(row)) => row.name,
            (_, None) => "",
        }
    }

    /// `(block width, block height, bytes per block)`. Uncompressed formats
    /// report a 1x1 block whose size is the per-pixel stride, so callers can
    /// size every surface with one formula.
    ///
    /// `None` for a format this reader cannot measure, which is also every
    /// format it cannot decode, so `None` is the honest "unsupported" answer
    /// rather than a guess that silently mis-sizes a mip.
    pub fn block_info(&self) -> Option<(u32, u32, u32)> {
        self.row().map(|row| row.block)
    }

    /// Exact byte length of one `width` x `height` surface in this format.
    ///
    /// This is the length a stored mip must have. Accepting anything longer is
    /// how a wrong-chunk read reaches a block decoder and comes out as noise, so
    /// every caller compares against this rather than against a lower bound.
    pub fn surface_len(&self, width: u32, height: u32) -> Option<usize> {
        let (block_x, block_y, block_bytes) = self.block_info()?;
        let blocks_x = width.div_ceil(block_x) as usize;
        let blocks_y = height.div_ceil(block_y) as usize;
        blocks_x.checked_mul(blocks_y)?.checked_mul(block_bytes as usize)
    }

    /// The `DXGI_FORMAT` a DDS export names, or `None` for a format with no
    /// DDS expression, so a caller can say what it could not export rather than
    /// writing a file that lies about its contents.
    pub fn dxgi_format(&self) -> Option<u32> {
        self.row()?.dxgi
    }

    /// The Halo format whose bytes store and decode exactly as this one's, if
    /// there is one.
    pub fn to_bitmap_format(&self) -> Option<BitmapFormat> {
        match self.row()?.decode {
            UeDecode::Bitmap(format) => Some(format),
            _ => None,
        }
    }

    /// Decode one `width` x `height` surface to straight RGBA8 (`[R, G, B, A]`
    /// per pixel). `input` must hold at least [`Self::surface_len`] bytes; HDR
    /// formats clamp to `[0, 1]`.
    ///
    /// [`BitmapError::FormatNotSupported`] for a format this cannot decode.
    pub fn decode_to_rgba8(&self, width: u32, height: u32, input: &[u8]) -> Result<Vec<u8>, BitmapError> {
        let unsupported = || BitmapError::FormatNotSupported(self.name().to_owned());
        let row = self.row().ok_or_else(unsupported)?;
        let decode: fn(&[u8], u32, u32, &mut [u8]) = match row.decode {
            // The palette is only read by `p8`, which no Unreal format maps to.
            UeDecode::Bitmap(format) => return decode_to_rgba8(format, width, height, input, P8Palette::Halo2),
            UeDecode::None => return Err(unsupported()),
            UeDecode::Rgba8 => |input, _, _, out| decode_pixels(input, out, |pixel: [u8; 4]| pixel),
            UeDecode::A2b10g10r10 => |input, _, _, out| decode_pixels(input, out, a2b10g10r10),
            UeDecode::Bc4Snorm => decode_bc4_snorm_mono,
            UeDecode::Bc6h => decode_bc6h,
        };
        let need = self.surface_len(width, height).ok_or_else(unsupported)?;
        let input = slice::bytes(input, 0, need)?;
        let mut out = vec![0u8; width as usize * height as usize * 4];
        decode(input, width, height, &mut out);
        Ok(out)
    }
}

/// `PF_A2B10G10R10`: u32 LE with red in the low ten bits, then green, blue and
/// two bits of alpha. Top 8 bits of each 10-bit channel; the alpha pair expands
/// to `0/85/170/255`.
fn a2b10g10r10(pixel: [u8; 4]) -> [u8; 4] {
    let packed = u32::from_le_bytes(pixel);
    let ten = |shift: u32| (((packed >> shift) & 0x3ff) >> 2) as u8;
    let alpha = ((packed >> 30) & 0x3) as u8;
    [ten(0), ten(10), ten(20), alpha * 85]
}

impl std::fmt::Display for UePixelFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl From<&str> for UePixelFormat {
    fn from(name: &str) -> Self {
        Self::parse(name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every known format's name parses back to it, whatever its case, and an
    /// unknown name is kept as spelled.
    #[test]
    fn every_known_name_parses_back_to_its_format() {
        for format in UePixelFormat::KNOWN {
            assert_eq!(UePixelFormat::parse(format.name()), format);
            assert_eq!(UePixelFormat::parse(&format!(" {} ", format.name().to_ascii_lowercase())), format);
        }
        assert_eq!(UePixelFormat::parse("PF_BC1"), UePixelFormat::Dxt1);
        assert_eq!(UePixelFormat::parse("PF_ASTC_4x4"), UePixelFormat::Unknown("PF_ASTC_4x4".into()));
        assert_eq!(UePixelFormat::parse("PF_ASTC_4x4").to_string(), "PF_ASTC_4x4");
        assert_eq!(UePixelFormat::parse("PF_ASTC_4x4").block_info(), None);
    }

    /// Every Unreal format the texture reader sizes and DXGI can name maps
    /// to a DXGI format, so its textures are not refused for DDS export.
    #[test]
    fn every_sized_unreal_format_with_a_dxgi_form_has_one() {
        for format in [
            "PF_FloatR11G11B10", "PF_FloatRGB", "PF_B5G5R5A1_UNORM", "PF_G16R16_SNORM",
            "PF_R16G16B16A16_SNORM", "PF_G32R32F", "PF_L8", "PF_R16_UINT", "PF_R16_SINT",
            "PF_R8G8B8A8_UINT", "PF_R16G16_UINT", "PF_R32_UINT", "PF_R32_SINT",
            "PF_R16G16B16A16_UINT",
        ] {
            assert!(UePixelFormat::parse(format).dxgi_format().is_some(), "{format}");
        }
        assert_eq!(UePixelFormat::FloatRgb.dxgi_format(), Some(26));
        assert_eq!(UePixelFormat::R8G8B8A8Snorm.dxgi_format(), Some(31));
    }

    /// A signed BC5 block with known endpoints decodes to the signed values,
    /// re-biased: red -64 (0xC0) and green +64 (0x40) are 64 and 192, and blue
    /// is the normal's Z from them.
    #[test]
    fn a_signed_bc5_block_decodes_to_its_signed_endpoints() {
        let mut block = [0u8; 16];
        block[0] = 0xC0;
        block[1] = 0xC0;
        block[8] = 0x40;
        block[9] = 0x40;
        let out = UePixelFormat::Bc5Snorm.decode_to_rgba8(4, 4, &block).unwrap();
        let unsigned = UePixelFormat::Bc5.decode_to_rgba8(4, 4, &block).unwrap();
        for texel in out.as_chunks::<4>().0 {
            assert_eq!(texel[..2], [64, 192]);
            assert_eq!(texel[3], 255);
        }
        assert_eq!(unsigned[..2], [0xC0, 0x40], "the unsigned read keeps the raw endpoints");
        assert_eq!(out[2], unsigned[2], "Z reconstructs from the same two channels either way");
    }
}
