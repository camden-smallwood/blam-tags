//! DDS writer + Halo-specific decompressors used by the bitmap →
//! DDS pipeline.
//!
//! Two output paths:
//!
//! - [`write_dds`] — legacy DDS (4-byte magic + 124-byte header +
//!   raw pixels), the path most readers handle. Used for every
//!   format that has a clean legacy `D3DFMT` / `DDPF_*` expression.
//! - [`write_dds_dx10`] — adds the 20-byte `DDS_HEADER_DXT10`
//!   extension, used for texture arrays (no legacy `arraySize`
//!   slot) and for formats with a DXGI name but no legacy
//!   expression (`signedr16g16b16a16`, signed `dxn` and `bc7`).
//!
//! Formats no DDS reader understands — the Halo-specific BC5-shaped
//! `(luminance, alpha)` `dxn_mono_alpha` among them — are decoded to
//! A8R8G8B8 through [`super::decode`] before writing
//! (see `needs_decode_for_dds`).

use std::io::Write;

use super::BitmapFormat;

const DDS_MAGIC: &[u8; 4] = b"DDS ";

const DDSD_CAPS: u32 = 0x1;
const DDSD_HEIGHT: u32 = 0x2;
const DDSD_WIDTH: u32 = 0x4;
const DDSD_PITCH: u32 = 0x8;
const DDSD_PIXELFORMAT: u32 = 0x1000;
const DDSD_MIPMAPCOUNT: u32 = 0x20000;
const DDSD_LINEARSIZE: u32 = 0x80000;

const DDPF_ALPHAPIXELS: u32 = 0x1;
const DDPF_ALPHA: u32 = 0x2;
const DDPF_FOURCC: u32 = 0x4;
const DDPF_RGB: u32 = 0x40;
const DDPF_LUMINANCE: u32 = 0x20000;

const DDSCAPS_COMPLEX: u32 = 0x8;
const DDSCAPS_TEXTURE: u32 = 0x1000;
const DDSCAPS_MIPMAP: u32 = 0x400000;

const DDSCAPS2_CUBEMAP: u32 = 0x200;
const DDSCAPS2_CUBEMAP_ALL_FACES: u32 = 0xFC00;

fn fourcc(s: [u8; 4]) -> u32 { u32::from_le_bytes(s) }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PixelFormat {
    flags: u32, fourcc: u32, rgb_bit_count: u32,
    r_mask: u32, g_mask: u32, b_mask: u32, a_mask: u32,
}

/// A pixelformat named by its fourcc alone: a real fourcc, or a D3DFMT enum
/// value (readers treat a fourcc below `0x10000` as a D3DFMT identifier).
const fn pf_fourcc(value: u32) -> PixelFormat {
    PixelFormat {
        flags: DDPF_FOURCC, fourcc: value, rgb_bit_count: 0,
        r_mask: 0, g_mask: 0, b_mask: 0, a_mask: 0,
    }
}

/// A pixelformat described by its bit count and channel masks.
const fn pf_masks(flags: u32, rgb_bit_count: u32, [r_mask, g_mask, b_mask, a_mask]: [u32; 4]) -> PixelFormat {
    PixelFormat { flags, fourcc: 0, rgb_bit_count, r_mask, g_mask, b_mask, a_mask }
}

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R16G16B16A16_UNORM: u32 = 11;
const DXGI_FORMAT_R16G16B16A16_UINT: u32 = 12;
const DXGI_FORMAT_R16G16B16A16_SNORM: u32 = 13;
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R10G10B10A2_UNORM: u32 = 24;
const DXGI_FORMAT_R11G11B10_FLOAT: u32 = 26;
const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R8G8B8A8_UINT: u32 = 30;
const DXGI_FORMAT_R8G8B8A8_SNORM: u32 = 31;
const DXGI_FORMAT_R16G16_UNORM: u32 = 35;
const DXGI_FORMAT_R16G16_UINT: u32 = 36;
const DXGI_FORMAT_R16G16_SNORM: u32 = 37;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_R32_SINT: u32 = 43;
const DXGI_FORMAT_R8G8_SNORM: u32 = 51;
const DXGI_FORMAT_R16_FLOAT: u32 = 54;
const DXGI_FORMAT_R16_UNORM: u32 = 56;
const DXGI_FORMAT_R16_UINT: u32 = 57;
const DXGI_FORMAT_R16_SINT: u32 = 59;
const DXGI_FORMAT_R8_UNORM: u32 = 61;
const DXGI_FORMAT_A8_UNORM: u32 = 65;
const DXGI_FORMAT_BC1_UNORM: u32 = 71;
const DXGI_FORMAT_BC2_UNORM: u32 = 74;
const DXGI_FORMAT_BC3_UNORM: u32 = 77;
const DXGI_FORMAT_BC4_UNORM: u32 = 80;
const DXGI_FORMAT_BC4_SNORM: u32 = 81;
const DXGI_FORMAT_BC5_UNORM: u32 = 83;
const DXGI_FORMAT_BC5_SNORM: u32 = 84;
const DXGI_FORMAT_B5G6R5_UNORM: u32 = 85;
const DXGI_FORMAT_B5G5R5A1_UNORM: u32 = 86;
const DXGI_FORMAT_B8G8R8A8_UNORM: u32 = 87;
const DXGI_FORMAT_B8G8R8X8_UNORM: u32 = 88;
const DXGI_FORMAT_BC6H_UF16: u32 = 95;
const DXGI_FORMAT_BC7_UNORM: u32 = 98;
const DXGI_FORMAT_B4G4R4A4_UNORM: u32 = 115;

const D3D10_RESOURCE_DIMENSION_TEXTURE2D: u32 = 3;

/// The two ways a format's bytes can be written verbatim: under a legacy
/// (pre-DXT10) pixelformat and under a DXT10 header's DXGI format. `None` in
/// either says that header cannot name the format, which then has to be decoded
/// first.
#[derive(Clone, Copy)]
struct DdsFormats {
    legacy: Option<PixelFormat>,
    dxgi: Option<u32>,
}

/// Every format's row of DDS names: the one table both headers and the decode
/// decision read.
///
/// `A2r10g10b10` has a legacy mask but no DXGI format (DXGI's `R10G10B10A2`
/// keeps red in the low bits), so an array of it is decoded. DXGI has no
/// luminance formats, so `Y8` and `A8y8` are decoded rather than written as
/// red (and red-green) where the legacy header and the decoder show grey.
/// Neither header names `Dxt5a`: it is intensity replicated to ARGB, which any
/// reader of a BC4 file shows as opaque red.
fn dds_formats(format: BitmapFormat) -> DdsFormats {
    use BitmapFormat::*;
    let (legacy, dxgi) = match format {
        Dxt1 => (Some(pf_fourcc(fourcc(*b"DXT1"))), Some(DXGI_FORMAT_BC1_UNORM)),
        Dxt3 => (Some(pf_fourcc(fourcc(*b"DXT3"))), Some(DXGI_FORMAT_BC2_UNORM)),
        Dxt5 => (Some(pf_fourcc(fourcc(*b"DXT5"))), Some(DXGI_FORMAT_BC3_UNORM)),
        Dxn => (Some(pf_fourcc(fourcc(*b"ATI2"))), Some(DXGI_FORMAT_BC5_UNORM)),
        // The legacy `ATI2` fourcc says nothing about signedness.
        DxnSnorm => (None, Some(DXGI_FORMAT_BC5_SNORM)),
        Bc7 => (None, Some(DXGI_FORMAT_BC7_UNORM)),

        Q8w8v8u8 => (Some(pf_fourcc(63)), Some(DXGI_FORMAT_R8G8B8A8_SNORM)), // D3DFMT_Q8W8V8U8
        Abgrfp16 => (Some(pf_fourcc(113)), Some(DXGI_FORMAT_R16G16B16A16_FLOAT)), // D3DFMT_A16B16G16R16F
        Abgrfp32 => (Some(pf_fourcc(116)), Some(DXGI_FORMAT_R32G32B32A32_FLOAT)), // D3DFMT_A32B32G32R32F
        A16b16g16r16 => (Some(pf_fourcc(36)), Some(DXGI_FORMAT_R16G16B16A16_UNORM)), // D3DFMT_A16B16G16R16
        Signedr16g16b16a16 => (None, Some(DXGI_FORMAT_R16G16B16A16_SNORM)),

        // `Ay8` is 8-bit replicated to ARGB; TagTool mirrors the A8 layout
        // here (alpha-only readers see the right shape), and both headers read
        // it as alpha.
        A8 | Ay8 => (Some(pf_masks(DDPF_ALPHA, 8, [0, 0, 0, 0xFF])), Some(DXGI_FORMAT_A8_UNORM)),
        Y8 => (Some(pf_masks(DDPF_LUMINANCE, 8, [0xFF, 0, 0, 0])), None),
        // Red alone, as the decoder reads it; a luminance header would show
        // it grey.
        R8 => (Some(pf_masks(DDPF_RGB, 8, [0xFF, 0, 0, 0])), Some(DXGI_FORMAT_R8_UNORM)),
        A8y8 => (Some(pf_masks(DDPF_LUMINANCE | DDPF_ALPHAPIXELS, 16, [0x00FF, 0, 0, 0xFF00])), None),
        R5g6b5 => (
            Some(pf_masks(DDPF_RGB, 16, [0xF800, 0x07E0, 0x001F, 0])),
            Some(DXGI_FORMAT_B5G6R5_UNORM),
        ),
        A1r5g5b5 => (
            Some(pf_masks(DDPF_RGB | DDPF_ALPHAPIXELS, 16, [0x7C00, 0x03E0, 0x001F, 0x8000])),
            Some(DXGI_FORMAT_B5G5R5A1_UNORM),
        ),
        A4r4g4b4 | A4r4g4b4Font => (
            Some(pf_masks(DDPF_RGB | DDPF_ALPHAPIXELS, 16, [0x0F00, 0x00F0, 0x000F, 0xF000])),
            Some(DXGI_FORMAT_B4G4R4A4_UNORM),
        ),
        X8r8g8b8 => (
            Some(pf_masks(DDPF_RGB, 32, [0x00FF0000, 0x0000FF00, 0x000000FF, 0])),
            Some(DXGI_FORMAT_B8G8R8X8_UNORM),
        ),
        A8r8g8b8 => (
            Some(pf_masks(DDPF_RGB | DDPF_ALPHAPIXELS, 32, [0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000])),
            Some(DXGI_FORMAT_B8G8R8A8_UNORM),
        ),
        A2r10g10b10 => (
            Some(pf_masks(DDPF_RGB | DDPF_ALPHAPIXELS, 32, [0x3FF00000, 0x000FFC00, 0x000003FF, 0xC0000000])),
            None,
        ),
        // Signed bumpmap: U (byte 0) is red and V green, as the decoder reads
        // it. Signedness interpretation is up to the reader.
        V8u8 => (Some(pf_masks(DDPF_RGB, 16, [0x00FF, 0xFF00, 0, 0])), Some(DXGI_FORMAT_R8G8_SNORM)),

        _ => (None, None),
    };
    DdsFormats { legacy, dxgi }
}

/// How a format's bytes reach the DDS header a writer emits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DdsRoute {
    /// Verbatim, under this legacy pixelformat.
    Legacy(PixelFormat),
    /// Verbatim, under this DXGI format in a DXT10 header.
    Dxgi(u32),
    /// The header cannot name the format: decode to A8R8G8B8 first.
    Decode,
}

/// The route `format` takes into the legacy header, or the DXT10 one when
/// `dx10`. Read from [`dds_formats`], so a format is written verbatim exactly
/// when that header can name it.
fn dds_route(format: BitmapFormat, dx10: bool) -> DdsRoute {
    let formats = dds_formats(format);
    let route = if dx10 { formats.dxgi.map(DdsRoute::Dxgi) } else { formats.legacy.map(DdsRoute::Legacy) };
    route.unwrap_or(DdsRoute::Decode)
}

/// Whether the format must be CPU-decoded to RGBA8 before reaching the DDS
/// writer that `dx10` names (see [`dds_route`]).
pub(crate) fn needs_decode_for_dds(format: BitmapFormat, dx10: bool) -> bool {
    dds_route(format, dx10) == DdsRoute::Decode
}

fn unwritable(format: BitmapFormat, header: &str) -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        format!("`{format:?}` has no {header} DDS format; decode it to A8R8G8B8 first"),
    )
}

/// The header's `dwPitchOrLinearSize`: which one, and its value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DdsSize {
    /// Bytes in one row of the base level, for an uncompressed format.
    Pitch(u32),
    /// Bytes in the whole base level, for a block-compressed format.
    LinearSize(u32),
}

impl DdsSize {
    /// A block-compressed base level: `(block width, block height, bytes per
    /// block)` blocks covering `width` x `height`.
    pub fn blocks(width: u32, height: u32, (block_x, block_y, block_bytes): (u32, u32, u32)) -> Self {
        Self::LinearSize(width.div_ceil(block_x) * height.div_ceil(block_y) * block_bytes)
    }

    /// An uncompressed base level `width` pixels wide at `bits_per_pixel`.
    pub fn bits(width: u32, bits_per_pixel: u32) -> Self {
        Self::Pitch((width * bits_per_pixel).div_ceil(8))
    }
}

/// The surface a DDS header describes: its base level, how many levels each
/// layer holds, and how many layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DdsSurface {
    pub width: u32,
    pub height: u32,
    /// Levels in each layer's chain, the base included.
    pub mipmap_levels: u32,
    /// Array layers; `1` for a single image. Only the DXT10 header carries it.
    pub layers: u32,
    pub size: DdsSize,
}

/// Write the magic and the 124-byte header, then the 20-byte DXT10 extension
/// when `dxgi` names a DXGI format (the legacy pixelformat then only carries the
/// `DX10` marker). `cube` lays out six faces, which only the legacy header says.
fn write_header(
    out: &mut impl Write,
    surface: &DdsSurface,
    cube: bool,
    pixel_format: PixelFormat,
    dxgi: Option<u32>,
) -> std::io::Result<()> {
    let mut flags = DDSD_CAPS | DDSD_HEIGHT | DDSD_WIDTH | DDSD_PIXELFORMAT;
    if surface.mipmap_levels > 1 {
        flags |= DDSD_MIPMAPCOUNT;
    }
    // Pitch (uncompressed) or linear size (compressed). DDS requires one or
    // the other; most readers ignore the value if the surface bytes are
    // correctly sized but some older tools care.
    let pitch_or_linear_size = match surface.size {
        DdsSize::Pitch(pitch) => {
            flags |= DDSD_PITCH;
            pitch
        }
        DdsSize::LinearSize(size) => {
            flags |= DDSD_LINEARSIZE;
            size
        }
    };

    let mut caps = DDSCAPS_TEXTURE;
    if surface.mipmap_levels > 1 {
        caps |= DDSCAPS_MIPMAP | DDSCAPS_COMPLEX;
    }
    if cube || surface.layers > 1 {
        caps |= DDSCAPS_COMPLEX;
    }
    let caps2 = if cube { DDSCAPS2_CUBEMAP | DDSCAPS2_CUBEMAP_ALL_FACES } else { 0 };

    out.write_all(DDS_MAGIC)?;
    write_u32(out, 124)?;                    // dwSize
    write_u32(out, flags)?;                  // dwFlags
    write_u32(out, surface.height)?;         // dwHeight
    write_u32(out, surface.width)?;          // dwWidth
    write_u32(out, pitch_or_linear_size)?;   // dwPitchOrLinearSize
    write_u32(out, 0)?;                      // dwDepth (3D only)
    write_u32(out, surface.mipmap_levels)?;  // dwMipMapCount
    for _ in 0..11 { write_u32(out, 0)?; }   // dwReserved1[11]

    // DDS_PIXELFORMAT (32 bytes)
    write_u32(out, 32)?;                     // dwSize
    write_u32(out, pixel_format.flags)?;
    write_u32(out, pixel_format.fourcc)?;
    write_u32(out, pixel_format.rgb_bit_count)?;
    write_u32(out, pixel_format.r_mask)?;
    write_u32(out, pixel_format.g_mask)?;
    write_u32(out, pixel_format.b_mask)?;
    write_u32(out, pixel_format.a_mask)?;

    write_u32(out, caps)?;                   // dwCaps
    write_u32(out, caps2)?;                  // dwCaps2
    write_u32(out, 0)?;                      // dwCaps3
    write_u32(out, 0)?;                      // dwCaps4
    write_u32(out, 0)?;                      // dwReserved2

    if let Some(dxgi_format) = dxgi {
        // DDS_HEADER_DXT10 (20 bytes)
        write_u32(out, dxgi_format)?;
        write_u32(out, D3D10_RESOURCE_DIMENSION_TEXTURE2D)?;
        write_u32(out, 0)?;                  // miscFlag (0; cubemap arrays would set bit 2)
        write_u32(out, surface.layers)?;     // arraySize
        write_u32(out, 0)?;                  // miscFlags2 (alpha mode unknown)
    }
    Ok(())
}

fn write_u32(out: &mut impl Write, v: u32) -> std::io::Result<()> {
    out.write_all(&v.to_le_bytes())
}

/// Write a DDS file: 4-byte magic + 124-byte header + raw pixel
/// bytes. `mipmap_levels` is the total count including the base.
/// `is_cube` lays out 6 faces — caller is responsible for ensuring
/// `pixel_bytes` already has them in DDS face order
/// (+X, -X, +Y, -Y, +Z, -Z), each face's mip chain laid out
/// contiguously.
pub fn write_dds(
    out: &mut impl Write,
    format: BitmapFormat,
    width: u32,
    height: u32,
    mipmap_levels: u32,
    is_cube: bool,
    pixel_bytes: &[u8],
) -> std::io::Result<()> {
    let DdsRoute::Legacy(pixel_format) = dds_route(format, false) else {
        return Err(unwritable(format, "legacy"));
    };
    let size = if format.is_compressed() {
        DdsSize::LinearSize(format.level_bytes(width, height) as u32)
    } else {
        // From the format, not the pixel format's bit count: a format
        // carried as a D3DFMT fourcc (`Q8w8v8u8`, `A16b16g16r16`, the float
        // ones) has no RGB bit count and would write a pitch of 0.
        DdsSize::Pitch(width * format.bytes_per_pixel())
    };
    let surface = DdsSurface { width, height, mipmap_levels, layers: 1, size };
    write_header(out, &surface, is_cube, pixel_format, None)?;
    out.write_all(pixel_bytes)
}

//================================================================================
// DXT10 extension (texture arrays)
//================================================================================
//
// Legacy DDS has no slot for `arraySize`, so for `type = array`
// bitmaps we emit the DDS_HEADER_DXT10 extension. The pixelformat in
// the legacy header carries fourcc "DX10" as a marker; the real
// format identification lives in the DXT10 header's `dxgiFormat`.

/// Write a DDS file with the DXT10 extension header. Used for
/// texture arrays (set `layer_count > 1`) and for formats with no
/// clean legacy DDS expression (e.g. `signedr16g16b16a16`). Surface
/// bytes are laid out layer-major: layer 0 mip 0 → layer 0 mip N →
/// layer 1 mip 0 → … (matching what the bitmap tag stores).
pub fn write_dds_dx10(
    out: &mut impl Write,
    format: BitmapFormat,
    width: u32,
    height: u32,
    mipmap_levels: u32,
    layer_count: u32,
    pixel_bytes: &[u8],
) -> std::io::Result<()> {
    let DdsRoute::Dxgi(dxgi_format) = dds_route(format, true) else {
        return Err(unwritable(format, "DXGI"));
    };
    let size = if format.is_compressed() {
        DdsSize::blocks(width, height, (4, 4, format.level_bytes(4, 4) as u32))
    } else {
        DdsSize::bits(width, format.bytes_per_pixel() * 8)
    };
    let surface = DdsSurface { width, height, mipmap_levels, layers: layer_count, size };
    write_dds_dxgi(out, dxgi_format, &surface, pixel_bytes)
}

/// Write a DDS file with the DXT10 extension header for a caller that already
/// knows its `DXGI_FORMAT`.
///
/// This is the format-agnostic half of [`write_dds_dx10`]. It exists because the
/// `BitmapFormat` enum describes Halo's formats and has no expression for BC7 or
/// BC6H, which cooked Unreal textures use constantly — those callers know the
/// DXGI value directly and should not have to round-trip through a Halo enum.
///
/// `surface` sizes the header ([`DdsSize::blocks`] for a compressed format,
/// [`DdsSize::bits`] for an uncompressed one). Surface bytes are written as
/// given, so they must already be layer-major (layer 0's whole mip chain, then
/// layer 1's, ...), the order DDS expects.
pub fn write_dds_dxgi(
    out: &mut impl Write,
    dxgi_format: u32,
    surface: &DdsSurface,
    pixel_bytes: &[u8],
) -> std::io::Result<()> {
    write_header(out, surface, false, pf_fourcc(fourcc(*b"DX10")), Some(dxgi_format))?;
    out.write_all(pixel_bytes)
}

/// Map an Unreal `EPixelFormat` name to its `DXGI_FORMAT`.
///
/// Returns `None` for a format with no DDS expression, so a caller can say what
/// it could not export rather than writing a file that lies about its contents.
pub fn ue_dxgi_format(format: &str) -> Option<u32> {
    let normalized = format.trim().to_ascii_uppercase();
    Some(match normalized.as_str() {
        "PF_DXT1" | "PF_BC1" => DXGI_FORMAT_BC1_UNORM,
        "PF_DXT3" | "PF_BC2" => DXGI_FORMAT_BC2_UNORM,
        "PF_DXT5" | "PF_BC3" => DXGI_FORMAT_BC3_UNORM,
        "PF_BC4" => DXGI_FORMAT_BC4_UNORM,
        "PF_BC4_SNORM" => DXGI_FORMAT_BC4_SNORM,
        "PF_BC5" => DXGI_FORMAT_BC5_UNORM,
        "PF_BC5_SNORM" => DXGI_FORMAT_BC5_SNORM,
        "PF_BC6H" => DXGI_FORMAT_BC6H_UF16,
        "PF_BC7" => DXGI_FORMAT_BC7_UNORM,
        "PF_B8G8R8A8" => DXGI_FORMAT_B8G8R8A8_UNORM,
        "PF_R8G8B8A8" => DXGI_FORMAT_R8G8B8A8_UNORM,
        "PF_R8G8B8A8_SNORM" => DXGI_FORMAT_R8G8B8A8_SNORM,
        "PF_G8" | "PF_R8" | "PF_L8" => DXGI_FORMAT_R8_UNORM,
        "PF_A8" => DXGI_FORMAT_A8_UNORM,
        "PF_G16" => DXGI_FORMAT_R16_UNORM,
        "PF_R16F" | "PF_R16F_FILTER" => DXGI_FORMAT_R16_FLOAT,
        "PF_R32_FLOAT" => DXGI_FORMAT_R32_FLOAT,
        "PF_G16R16" => DXGI_FORMAT_R16G16_UNORM,
        "PF_A2B10G10R10" => DXGI_FORMAT_R10G10B10A2_UNORM,
        "PF_R5G6B5_UNORM" => DXGI_FORMAT_B5G6R5_UNORM,
        "PF_B5G5R5A1_UNORM" => DXGI_FORMAT_B5G5R5A1_UNORM,
        "PF_FLOATR11G11B10" | "PF_FLOATRGB" => DXGI_FORMAT_R11G11B10_FLOAT,
        "PF_G16R16_SNORM" => DXGI_FORMAT_R16G16_SNORM,
        "PF_R16G16B16A16_SNORM" => DXGI_FORMAT_R16G16B16A16_SNORM,
        "PF_G32R32F" => DXGI_FORMAT_R32G32_FLOAT,
        "PF_R16_UINT" => DXGI_FORMAT_R16_UINT,
        "PF_R16_SINT" => DXGI_FORMAT_R16_SINT,
        "PF_R8G8B8A8_UINT" => DXGI_FORMAT_R8G8B8A8_UINT,
        "PF_R16G16_UINT" => DXGI_FORMAT_R16G16_UINT,
        "PF_R32_UINT" => DXGI_FORMAT_R32_UINT,
        "PF_R32_SINT" => DXGI_FORMAT_R32_SINT,
        "PF_R16G16B16A16_UINT" => DXGI_FORMAT_R16G16B16A16_UINT,
        "PF_FLOATRGBA" => DXGI_FORMAT_R16G16B16A16_FLOAT,
        "PF_A16B16G16R16" | "PF_R16G16B16A16_UNORM" => DXGI_FORMAT_R16G16B16A16_UNORM,
        "PF_A32B32G32R32F" => DXGI_FORMAT_R32G32B32A32_FLOAT,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A format the dispatch writes verbatim is one its header can name: every
    /// uncompressed format, through either header, writes or is sent to be
    /// decoded -- none reaches a writer that refuses it. `R5g6b5` and
    /// `A1r5g5b5` in an array used to pass the decode check and panic in the
    /// DXGI table.
    #[test]
    fn every_format_written_verbatim_is_one_its_header_names() {
        use BitmapFormat::*;
        let formats = [
            A8, Y8, R8, Ay8, A8y8, R5g6b5, A1r5g5b5, A4r4g4b4, A4r4g4b4Font,
            X8r8g8b8, A8r8g8b8, A2r10g10b10, V8u8, Q8w8v8u8, A16b16g16r16,
            Abgrfp16, Abgrfp32, Signedr16g16b16a16,
        ];
        for format in formats {
            let bytes = vec![0u8; format.level_bytes(4, 4) as usize * 2];
            if !needs_decode_for_dds(format, false) {
                write_dds(&mut Vec::new(), format, 4, 4, 1, false, &bytes[..bytes.len() / 2])
                    .unwrap_or_else(|e| panic!("{format:?} legacy: {e}"));
            }
            if !needs_decode_for_dds(format, true) {
                write_dds_dx10(&mut Vec::new(), format, 4, 4, 1, 2, &bytes)
                    .unwrap_or_else(|e| panic!("{format:?} DXT10: {e}"));
            }
        }
        assert!(!needs_decode_for_dds(R5g6b5, true), "R5g6b5 has a DXGI format");
        assert!(!needs_decode_for_dds(A1r5g5b5, true), "A1r5g5b5 has a DXGI format");
        assert!(needs_decode_for_dds(A2r10g10b10, true), "no DXGI format keeps red high");
        assert_eq!(dds_formats(Ay8).dxgi, Some(DXGI_FORMAT_A8_UNORM), "both headers read Ay8 as alpha");
    }

    /// Every format, laid out as a 2D image, an array and a cube, goes to the
    /// header the image writer picks for it (DXT10 for an array or a
    /// DXT10-only format). A format that header names writes its header and
    /// its bytes, no more and no less; one it cannot name is refused, not
    /// panicked on, and is one the decoder takes instead.
    #[test]
    fn every_format_in_every_layout_writes_a_whole_header_or_is_sent_to_the_decoder() {
        const LEGACY_HEADER: usize = 4 + 124;
        const DXT10_HEADER: usize = LEGACY_HEADER + 20;
        let (width, height, levels) = (8u32, 4u32, 2u32);
        for format in crate::bitmap::decode::every_format() {
            for (layout, layers) in [("2D", 1u32), ("array", 3), ("cube", 6)] {
                let dx10 = layout == "array" || format.requires_dxt10();
                let bytes = vec![0x5Au8; format.surface_bytes(width, height, levels) as usize * layers as usize];
                let mut out = Vec::new();
                let written = if dx10 {
                    write_dds_dx10(&mut out, format, width, height, levels, layers, &bytes).map(|()| DXT10_HEADER)
                } else {
                    write_dds(&mut out, format, width, height, levels, layout == "cube", &bytes).map(|()| LEGACY_HEADER)
                };
                match written {
                    Ok(header) => {
                        assert!(!needs_decode_for_dds(format, dx10), "{format:?} {layout}");
                        assert_eq!(out.len(), header + bytes.len(), "{format:?} {layout}");
                        assert_eq!(&out[..4], b"DDS ");
                        assert_eq!(u32::from_le_bytes(out[4..8].try_into().unwrap()), 124);
                        let caps2 = u32::from_le_bytes(out[112..116].try_into().unwrap());
                        assert_eq!(caps2 != 0, layout == "cube" && !dx10, "{format:?} {layout} caps2");
                        if dx10 {
                            let array_size = u32::from_le_bytes(out[140..144].try_into().unwrap());
                            assert_eq!(array_size, layers, "{format:?} {layout}");
                        }
                    }
                    Err(error) => {
                        assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput, "{format:?} {layout}");
                        assert!(out.is_empty(), "{format:?} {layout} wrote before refusing");
                        assert!(needs_decode_for_dds(format, dx10), "{format:?} {layout}");
                    }
                }
            }
        }
    }

    /// Both headers show a format the way the decoder does: R8 red, Y8 and
    /// A8y8 grey (decoded for DXT10, which has no luminance format), V8u8 with
    /// U in red, and Dxt5a as replicated intensity rather than BC4's red.
    #[test]
    fn the_two_headers_and_the_decoder_agree_on_channels() {
        use BitmapFormat::*;
        let r8 = dds_formats(R8).legacy.unwrap();
        assert_eq!((r8.flags, r8.r_mask), (DDPF_RGB, 0xFF));
        assert_eq!(dds_formats(R8).dxgi, Some(DXGI_FORMAT_R8_UNORM));
        assert_eq!(dds_formats(Y8).legacy.unwrap().flags, DDPF_LUMINANCE);
        assert!(needs_decode_for_dds(Y8, true));
        assert!(needs_decode_for_dds(A8y8, true));
        let v8u8 = dds_formats(V8u8).legacy.unwrap();
        assert_eq!((v8u8.r_mask, v8u8.g_mask), (0x00FF, 0xFF00));
        assert_eq!(dds_formats(V8u8).dxgi, Some(DXGI_FORMAT_R8G8_SNORM));
        assert!(needs_decode_for_dds(Dxt5a, false));
        assert!(needs_decode_for_dds(Dxt5a, true));
        assert_eq!(dds_formats(Q8w8v8u8).dxgi, Some(31), "R8G8B8A8_SNORM, not _SINT");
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
            assert!(ue_dxgi_format(format).is_some(), "{format}");
        }
        assert_eq!(ue_dxgi_format("PF_FloatRGB"), Some(26));
        assert_eq!(ue_dxgi_format("PF_R8G8B8A8_SNORM"), Some(31));
    }

    /// The legacy header's pitch is a row of the format's bytes, including
    /// for formats the header names by fourcc.
    #[test]
    fn a_fourcc_format_writes_its_real_pitch() {
        use BitmapFormat::*;
        for (format, bytes_per_pixel) in [(Q8w8v8u8, 4), (A16b16g16r16, 8), (Abgrfp32, 16), (A8r8g8b8, 4)] {
            let bytes = vec![0u8; format.level_bytes(4, 4) as usize];
            let mut out = Vec::new();
            write_dds(&mut out, format, 4, 4, 1, false, &bytes).unwrap();
            // Magic, then dwSize, dwFlags, dwHeight, dwWidth, dwPitchOrLinearSize.
            let pitch = u32::from_le_bytes(out[20..24].try_into().unwrap());
            assert_eq!(pitch, 4 * bytes_per_pixel, "{format:?}");
        }
    }
}
