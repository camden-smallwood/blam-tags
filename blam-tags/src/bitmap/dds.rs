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

struct PixelFormat {
    flags: u32, fourcc: u32, rgb_bit_count: u32,
    r_mask: u32, g_mask: u32, b_mask: u32, a_mask: u32,
}

fn pf_fourcc(value: u32) -> PixelFormat {
    PixelFormat {
        flags: DDPF_FOURCC, fourcc: value, rgb_bit_count: 0,
        r_mask: 0, g_mask: 0, b_mask: 0, a_mask: 0,
    }
}

/// The legacy (pre-DXT10) pixelformat a format's bytes are written under
/// verbatim, or `None` for one that has to be decoded first.
fn pixel_format(format: BitmapFormat) -> Option<PixelFormat> {
    use BitmapFormat::*;
    Some(match format {
        Dxt1 => pf_fourcc(fourcc(*b"DXT1")),
        Dxt3 => pf_fourcc(fourcc(*b"DXT3")),
        Dxt5 => pf_fourcc(fourcc(*b"DXT5")),
        Dxn => pf_fourcc(fourcc(*b"ATI2")),

        // D3DFMT enum value passed verbatim through fourcc — readers
        // treat fourcc values < 0x10000 as D3DFMT identifiers.
        Q8w8v8u8 => pf_fourcc(63),     // D3DFMT_Q8W8V8U8
        Abgrfp16 => pf_fourcc(113),    // D3DFMT_A16B16G16R16F
        Abgrfp32 => pf_fourcc(116),    // D3DFMT_A32B32G32R32F
        A16b16g16r16 => pf_fourcc(36), // D3DFMT_A16B16G16R16

        A8 => PixelFormat {
            flags: DDPF_ALPHA, fourcc: 0, rgb_bit_count: 8,
            r_mask: 0, g_mask: 0, b_mask: 0, a_mask: 0xFF,
        },
        Y8 => PixelFormat {
            flags: DDPF_LUMINANCE, fourcc: 0, rgb_bit_count: 8,
            r_mask: 0xFF, g_mask: 0, b_mask: 0, a_mask: 0,
        },
        // Red alone, as the decoder and the DXT10 `R8_UNORM` arm read it;
        // a luminance header would show it grey.
        R8 => PixelFormat {
            flags: DDPF_RGB, fourcc: 0, rgb_bit_count: 8,
            r_mask: 0xFF, g_mask: 0, b_mask: 0, a_mask: 0,
        },
        Ay8 => PixelFormat {
            // 8-bit replicated to ARGB — TagTool mirrors the A8 layout
            // here (alpha-only readers see the right shape).
            flags: DDPF_ALPHA, fourcc: 0, rgb_bit_count: 8,
            r_mask: 0, g_mask: 0, b_mask: 0, a_mask: 0xFF,
        },
        A8y8 => PixelFormat {
            flags: DDPF_LUMINANCE | DDPF_ALPHAPIXELS, fourcc: 0, rgb_bit_count: 16,
            r_mask: 0x00FF, g_mask: 0, b_mask: 0, a_mask: 0xFF00,
        },
        R5g6b5 => PixelFormat {
            flags: DDPF_RGB, fourcc: 0, rgb_bit_count: 16,
            r_mask: 0xF800, g_mask: 0x07E0, b_mask: 0x001F, a_mask: 0,
        },
        A1r5g5b5 => PixelFormat {
            flags: DDPF_RGB | DDPF_ALPHAPIXELS, fourcc: 0, rgb_bit_count: 16,
            r_mask: 0x7C00, g_mask: 0x03E0, b_mask: 0x001F, a_mask: 0x8000,
        },
        A4r4g4b4 | A4r4g4b4Font => PixelFormat {
            flags: DDPF_RGB | DDPF_ALPHAPIXELS, fourcc: 0, rgb_bit_count: 16,
            r_mask: 0x0F00, g_mask: 0x00F0, b_mask: 0x000F, a_mask: 0xF000,
        },
        X8r8g8b8 => PixelFormat {
            flags: DDPF_RGB, fourcc: 0, rgb_bit_count: 32,
            r_mask: 0x00FF0000, g_mask: 0x0000FF00, b_mask: 0x000000FF, a_mask: 0,
        },
        A8r8g8b8 => PixelFormat {
            flags: DDPF_RGB | DDPF_ALPHAPIXELS, fourcc: 0, rgb_bit_count: 32,
            r_mask: 0x00FF0000, g_mask: 0x0000FF00, b_mask: 0x000000FF, a_mask: 0xFF000000,
        },
        A2r10g10b10 => PixelFormat {
            flags: DDPF_RGB | DDPF_ALPHAPIXELS, fourcc: 0, rgb_bit_count: 32,
            r_mask: 0x3FF00000, g_mask: 0x000FFC00, b_mask: 0x000003FF, a_mask: 0xC0000000,
        },
        V8u8 => PixelFormat {
            // Signed bumpmap: U (byte 0) is red and V green, as the
            // decoder and the DXT10 `R8G8_SNORM` arm read it.
            // Signedness interpretation is up to the reader.
            flags: DDPF_RGB, fourcc: 0, rgb_bit_count: 16,
            r_mask: 0x00FF, g_mask: 0xFF00, b_mask: 0, a_mask: 0,
        },

        _ => return None,
    })
}

/// Whether the format must be CPU-decoded to RGBA8 before reaching the DDS
/// writer that `dx10` names. Answered from the writers' own tables
/// ([`pixel_format`], [`dxgi_format`]), so a format is written verbatim exactly
/// when that writer can name it: `A2r10g10b10` has a legacy mask but no DXGI
/// format (DXGI's `R10G10B10A2` keeps red in the low bits), so an array of it is
/// decoded. Neither table names `Dxt5a`: it is intensity replicated to ARGB,
/// which any reader of a BC4 file shows as opaque red.
pub(crate) fn needs_decode_for_dds(format: BitmapFormat, dx10: bool) -> bool {
    if dx10 {
        dxgi_format(format).is_none()
    } else {
        pixel_format(format).is_none()
    }
}

fn unwritable(format: BitmapFormat, header: &str) -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        format!("`{format:?}` has no {header} DDS format; decode it to A8R8G8B8 first"),
    )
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
    let pf = pixel_format(format).ok_or_else(|| unwritable(format, "legacy"))?;

    let mut flags = DDSD_CAPS | DDSD_HEIGHT | DDSD_WIDTH | DDSD_PIXELFORMAT;
    if mipmap_levels > 1 {
        flags |= DDSD_MIPMAPCOUNT;
    }

    // Pitch (uncompressed) or linear size (compressed). DDS requires
    // one or the other; most readers ignore the value if the surface
    // bytes are correctly sized but some older tools care.
    let (pitch_or_linear_size, size_flag) = if format.is_compressed() {
        (format.level_bytes(width, height) as u32, DDSD_LINEARSIZE)
    } else {
        // From the format, not the pixel format's bit count: a format
        // carried as a D3DFMT fourcc (`Q8w8v8u8`, `A16b16g16r16`, the float
        // ones) has no RGB bit count and would write a pitch of 0.
        (width * format.bytes_per_pixel(), DDSD_PITCH)
    };
    flags |= size_flag;

    let mut caps = DDSCAPS_TEXTURE;
    if mipmap_levels > 1 {
        caps |= DDSCAPS_MIPMAP | DDSCAPS_COMPLEX;
    }
    if is_cube {
        caps |= DDSCAPS_COMPLEX;
    }
    let caps2 = if is_cube {
        DDSCAPS2_CUBEMAP | DDSCAPS2_CUBEMAP_ALL_FACES
    } else {
        0
    };

    out.write_all(DDS_MAGIC)?;
    write_u32(out, 124)?;                    // dwSize
    write_u32(out, flags)?;                  // dwFlags
    write_u32(out, height)?;                 // dwHeight
    write_u32(out, width)?;                  // dwWidth
    write_u32(out, pitch_or_linear_size)?;   // dwPitchOrLinearSize
    write_u32(out, 0)?;                      // dwDepth
    write_u32(out, mipmap_levels)?;          // dwMipMapCount
    for _ in 0..11 { write_u32(out, 0)?; }   // dwReserved1[11]

    // DDS_PIXELFORMAT (32 bytes)
    write_u32(out, 32)?;                     // dwSize
    write_u32(out, pf.flags)?;
    write_u32(out, pf.fourcc)?;
    write_u32(out, pf.rgb_bit_count)?;
    write_u32(out, pf.r_mask)?;
    write_u32(out, pf.g_mask)?;
    write_u32(out, pf.b_mask)?;
    write_u32(out, pf.a_mask)?;

    write_u32(out, caps)?;                   // dwCaps
    write_u32(out, caps2)?;                  // dwCaps2
    write_u32(out, 0)?;                      // dwCaps3
    write_u32(out, 0)?;                      // dwCaps4
    write_u32(out, 0)?;                      // dwReserved2

    out.write_all(pixel_bytes)?;
    Ok(())
}

fn write_u32(out: &mut impl Write, v: u32) -> std::io::Result<()> {
    out.write_all(&v.to_le_bytes())
}

//================================================================================
// DXT10 extension (texture arrays)
//================================================================================
//
// Legacy DDS has no slot for `arraySize`, so for `type = array`
// bitmaps we emit the DDS_HEADER_DXT10 extension. The pixelformat in
// the legacy header carries fourcc "DX10" as a marker; the real
// format identification lives in the DXT10 header's `dxgiFormat`.

const DXGI_FORMAT_R32G32B32A32_FLOAT: u32 = 2;
const DXGI_FORMAT_R16G16B16A16_FLOAT: u32 = 10;
const DXGI_FORMAT_R16G16B16A16_UNORM: u32 = 11;
const DXGI_FORMAT_R16G16B16A16_SNORM: u32 = 13;
const DXGI_FORMAT_R8G8B8A8_SNORM: u32 = 31;
const DXGI_FORMAT_R8G8_SNORM: u32 = 51;
const DXGI_FORMAT_R8_UNORM: u32 = 61;
const DXGI_FORMAT_A8_UNORM: u32 = 65;
const DXGI_FORMAT_BC1_UNORM: u32 = 71;
const DXGI_FORMAT_BC2_UNORM: u32 = 74;
const DXGI_FORMAT_BC3_UNORM: u32 = 77;
const DXGI_FORMAT_BC4_UNORM: u32 = 80;
const DXGI_FORMAT_BC5_UNORM: u32 = 83;
const DXGI_FORMAT_B8G8R8A8_UNORM: u32 = 87;
const DXGI_FORMAT_B8G8R8X8_UNORM: u32 = 88;
const DXGI_FORMAT_B4G4R4A4_UNORM: u32 = 115;

const D3D10_RESOURCE_DIMENSION_TEXTURE2D: u32 = 3;

/// The DXGI format a format's bytes are written under verbatim in a DXT10
/// header, or `None` for one that has to be decoded first.
fn dxgi_format(format: BitmapFormat) -> Option<u32> {
    use BitmapFormat::*;
    Some(match format {
        // `Ay8` is alpha-only here as in the legacy header (`DDPF_ALPHA`), so
        // the two headers read it alike.
        // DXGI has no luminance formats, so `Y8` and `A8y8` are decoded
        // rather than written as red (and red-green) the legacy header and
        // the decoder would show grey.
        A8 | Ay8 => DXGI_FORMAT_A8_UNORM,
        R8 => DXGI_FORMAT_R8_UNORM,
        R5g6b5 => DXGI_FORMAT_B5G6R5_UNORM,
        A1r5g5b5 => DXGI_FORMAT_B5G5R5A1_UNORM,
        A4r4g4b4 | A4r4g4b4Font => DXGI_FORMAT_B4G4R4A4_UNORM,
        X8r8g8b8 => DXGI_FORMAT_B8G8R8X8_UNORM,
        A8r8g8b8 => DXGI_FORMAT_B8G8R8A8_UNORM,
        Dxt1 => DXGI_FORMAT_BC1_UNORM,
        Dxt3 => DXGI_FORMAT_BC2_UNORM,
        Dxt5 => DXGI_FORMAT_BC3_UNORM,
        Dxn => DXGI_FORMAT_BC5_UNORM,
        DxnSnorm => DXGI_FORMAT_BC5_SNORM,
        V8u8 => DXGI_FORMAT_R8G8_SNORM,
        Q8w8v8u8 => DXGI_FORMAT_R8G8B8A8_SNORM,
        Abgrfp16 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        Abgrfp32 => DXGI_FORMAT_R32G32B32A32_FLOAT,
        A16b16g16r16 => DXGI_FORMAT_R16G16B16A16_UNORM,
        Signedr16g16b16a16 => DXGI_FORMAT_R16G16B16A16_SNORM,
        Bc7 => DXGI_FORMAT_BC7_UNORM,
        _ => return None,
    })
}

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
    let block = format
        .is_compressed()
        .then(|| (4, 4, format.level_bytes(4, 4) as u32));
    write_dds_dxgi(
        out,
        dxgi_format(format).ok_or_else(|| unwritable(format, "DXGI"))?,
        width,
        height,
        mipmap_levels,
        layer_count,
        block,
        (!format.is_compressed()).then(|| format.bytes_per_pixel() * 8),
        pixel_bytes,
    )
}

/// Write a DDS file with the DXT10 extension header for a caller that already
/// knows its `DXGI_FORMAT`.
///
/// This is the format-agnostic half of [`write_dds_dx10`]. It exists because the
/// `BitmapFormat` enum describes Halo's formats and has no expression for BC7 or
/// BC6H, which cooked Unreal textures use constantly — those callers know the
/// DXGI value directly and should not have to round-trip through a Halo enum.
///
/// `block` is `(block width, block height, bytes per block)` for a compressed
/// format; pass `None` and `bits_per_pixel` for an uncompressed one. Surface
/// bytes are written as given, so they must already be layer-major (layer 0's
/// whole mip chain, then layer 1's, ...), the order DDS expects.
#[allow(clippy::too_many_arguments)]
pub fn write_dds_dxgi(
    out: &mut impl Write,
    dxgi_format: u32,
    width: u32,
    height: u32,
    mipmap_levels: u32,
    layer_count: u32,
    block: Option<(u32, u32, u32)>,
    bits_per_pixel: Option<u32>,
    pixel_bytes: &[u8],
) -> std::io::Result<()> {
    // Pixelformat block uses fourcc "DX10" as the extension marker.
    let mut flags = DDSD_CAPS | DDSD_HEIGHT | DDSD_WIDTH | DDSD_PIXELFORMAT;
    if mipmap_levels > 1 { flags |= DDSD_MIPMAPCOUNT; }
    let pitch_or_linear_size = match block {
        Some((block_x, block_y, block_bytes)) => {
            flags |= DDSD_LINEARSIZE;
            width.div_ceil(block_x) * height.div_ceil(block_y) * block_bytes
        }
        None => {
            flags |= DDSD_PITCH;
            (width * bits_per_pixel.unwrap_or(32)).div_ceil(8)
        }
    };

    let mut caps = DDSCAPS_TEXTURE;
    if mipmap_levels > 1 { caps |= DDSCAPS_MIPMAP | DDSCAPS_COMPLEX; }
    if layer_count > 1 { caps |= DDSCAPS_COMPLEX; }

    out.write_all(DDS_MAGIC)?;
    write_u32(out, 124)?;
    write_u32(out, flags)?;
    write_u32(out, height)?;
    write_u32(out, width)?;
    write_u32(out, pitch_or_linear_size)?;
    write_u32(out, 0)?;                    // dwDepth (3D only)
    write_u32(out, mipmap_levels)?;
    for _ in 0..11 { write_u32(out, 0)?; }

    // DDS_PIXELFORMAT — DX10 marker
    write_u32(out, 32)?;
    write_u32(out, DDPF_FOURCC)?;
    write_u32(out, fourcc(*b"DX10"))?;
    write_u32(out, 0)?;
    write_u32(out, 0)?;
    write_u32(out, 0)?;
    write_u32(out, 0)?;
    write_u32(out, 0)?;

    write_u32(out, caps)?;
    write_u32(out, 0)?;                    // dwCaps2
    write_u32(out, 0)?;
    write_u32(out, 0)?;
    write_u32(out, 0)?;

    // DDS_HEADER_DXT10 (20 bytes)
    write_u32(out, dxgi_format)?;
    write_u32(out, D3D10_RESOURCE_DIMENSION_TEXTURE2D)?;
    write_u32(out, 0)?;                    // miscFlag (0; cubemap arrays would set bit 2)
    write_u32(out, layer_count)?;          // arraySize
    write_u32(out, 0)?;                    // miscFlags2 (alpha mode unknown)

    out.write_all(pixel_bytes)?;
    Ok(())
}

const DXGI_FORMAT_R8G8B8A8_UNORM: u32 = 28;
const DXGI_FORMAT_R32_FLOAT: u32 = 41;
const DXGI_FORMAT_R16_FLOAT: u32 = 54;
const DXGI_FORMAT_R16_UNORM: u32 = 56;
const DXGI_FORMAT_R10G10B10A2_UNORM: u32 = 24;
const DXGI_FORMAT_R16G16_UNORM: u32 = 35;
const DXGI_FORMAT_B5G6R5_UNORM: u32 = 85;
const DXGI_FORMAT_B5G5R5A1_UNORM: u32 = 86;
const DXGI_FORMAT_BC6H_UF16: u32 = 95;
const DXGI_FORMAT_BC7_UNORM: u32 = 98;
const DXGI_FORMAT_BC4_SNORM: u32 = 81;
const DXGI_FORMAT_BC5_SNORM: u32 = 84;
const DXGI_FORMAT_R16G16B16A16_UINT: u32 = 12;
const DXGI_FORMAT_R32G32_FLOAT: u32 = 16;
const DXGI_FORMAT_R11G11B10_FLOAT: u32 = 26;
const DXGI_FORMAT_R8G8B8A8_UINT: u32 = 30;
const DXGI_FORMAT_R16G16_UINT: u32 = 36;
const DXGI_FORMAT_R16G16_SNORM: u32 = 37;
const DXGI_FORMAT_R32_UINT: u32 = 42;
const DXGI_FORMAT_R32_SINT: u32 = 43;
const DXGI_FORMAT_R16_UINT: u32 = 57;
const DXGI_FORMAT_R16_SINT: u32 = 59;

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
        assert_eq!(dxgi_format(Ay8), Some(DXGI_FORMAT_A8_UNORM), "both headers read Ay8 as alpha");
    }

    /// Both headers show a format the way the decoder does: R8 red, Y8 and
    /// A8y8 grey (decoded for DXT10, which has no luminance format), V8u8 with
    /// U in red, and Dxt5a as replicated intensity rather than BC4's red.
    #[test]
    fn the_two_headers_and_the_decoder_agree_on_channels() {
        use BitmapFormat::*;
        let r8 = pixel_format(R8).unwrap();
        assert_eq!((r8.flags, r8.r_mask), (DDPF_RGB, 0xFF));
        assert_eq!(dxgi_format(R8), Some(DXGI_FORMAT_R8_UNORM));
        assert_eq!(pixel_format(Y8).unwrap().flags, DDPF_LUMINANCE);
        assert!(needs_decode_for_dds(Y8, true));
        assert!(needs_decode_for_dds(A8y8, true));
        let v8u8 = pixel_format(V8u8).unwrap();
        assert_eq!((v8u8.r_mask, v8u8.g_mask), (0x00FF, 0xFF00));
        assert_eq!(dxgi_format(V8u8), Some(DXGI_FORMAT_R8G8_SNORM));
        assert!(needs_decode_for_dds(Dxt5a, false));
        assert!(needs_decode_for_dds(Dxt5a, true));
        assert_eq!(dxgi_format(Q8w8v8u8), Some(31), "R8G8B8A8_SNORM, not _SINT");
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
