//! Decode raw `.bitmap` pixel bytes into RGBA8 (memory order
//! `[R, G, B, A]`) for downstream TIFF / preview pipelines.
//!
//! Covers the uncompressed formats, BC1/2/3/5 and BC7 via `bcdec_rs`,
//! and the Halo-specific block formats (`dxt5a`/`dxt3a` families,
//! `dxn_mono_alpha`, `ctx1`, `dxt5nm`, the single-channel `dxt5`s).
//!
//! Channel-mapping conventions matched to the engine pipeline:
//! - Packed integer formats (`a8r8g8b8`, `x8r8g8b8`, `a4r4g4b4`,
//!   `a8y8`) follow D3D9 MSB-to-LSB naming → little-endian memory
//!   has the lowest-named channel at byte 0.
//! - "Multi-cell" formats with one cell per channel (`abgrfp16`,
//!   `abgrfp32`, `a16b16g16r16`, `signedr16g16b16a16`,
//!   `q8w8v8u8`) use DXGI-equivalent memory order (R first), per
//!   the `dxgi_format` map in [`super::dds`].
//! - Single-channel formats expand to RGBA8 with the engine's
//!   "useful preview" convention: `a8` → white-with-alpha, `y8` →
//!   replicated grey, `r8` → red-only.
//! - Signed normalmap formats (`v8u8`, `q8w8v8u8`,
//!   `signedr16g16b16a16`) are biased by +128 (or +32768 for
//!   16-bit) per channel, matching the engine's
//!   `s*(1/256)+0.5` rebias in `extract_debug_plate_copy`.
//! - HDR float formats clamp to `[0, 1]` and scale to 255 — the
//!   same loss the engine's debug-plate path applies. A future
//!   float-TIFF path can take a different lane.

use super::{BitmapError, BitmapFormat};
use crate::io::slice;
use crate::math::{clamp_unit_to_u8, half_to_f32};

/// Decode one mip level of the given format into RGBA8 (memory order
/// `[R, G, B, A]`). Output length is always `width * height * 4`.
///
/// `input` must hold at least `format.level_bytes(width, height)`
/// bytes — block-compressed formats round dimensions up to the 4×4
/// block grid.
pub fn decode_to_rgba8(
    format: BitmapFormat,
    width: u32,
    height: u32,
    input: &[u8],
    p8_palette: super::p8::P8Palette,
) -> Result<Vec<u8>, BitmapError> {
    let need = format.level_bytes(width, height) as usize;
    let input = slice::bytes(input, 0, need)?;

    let pixels = (width as usize) * (height as usize);
    let mut out = vec![0u8; pixels * 4];

    use BitmapFormat::*;
    match format {
        // 8-bit single-channel
        A8 => decode_a8(input, &mut out),
        Y8 => decode_y8(input, &mut out),
        R8 => decode_r8(input, &mut out),
        Ay8 => decode_ay8(input, &mut out),

        // Classic palettized 8-bit (fixed 256-entry palette).
        P8 | P8Bump => super::p8::decode_p8(input, &mut out, p8_palette),

        // 16-bit packed
        A8y8 => decode_a8y8(input, &mut out),
        R5g6b5 => decode_r5g6b5(input, &mut out),
        A1r5g5b5 => decode_a1r5g5b5(input, &mut out),
        A4r4g4b4 => decode_a4r4g4b4(input, &mut out),
        // The font variant has the plain format's 16-bit storage, which is how the
        // DDS writer already stores it (`B4G4R4A4`), so both read it one way.
        A4r4g4b4Font => decode_a4r4g4b4(input, &mut out),
        G8b8 => decode_g8b8(input, &mut out),
        V8u8 => decode_v8u8(input, &mut out),
        L16 => decode_l16(input, &mut out),
        F16Mono => decode_f16_mono(input, &mut out),
        F16Red => decode_f16_red(input, &mut out),

        // 32-bit packed
        X8r8g8b8 => decode_x8r8g8b8(input, &mut out),
        A8r8g8b8 => decode_a8r8g8b8(input, &mut out),
        Q8w8v8u8 => decode_q8w8v8u8(input, &mut out),
        A2r10g10b10 => decode_a2r10g10b10(input, &mut out),
        V16u16 => decode_v16u16(input, &mut out),
        R16g16 => decode_r16g16(input, &mut out),

        // 64-bit / 128-bit multi-cell
        A16b16g16r16 => decode_a16b16g16r16(input, &mut out),
        Signedr16g16b16a16 => decode_signedr16g16b16a16(input, &mut out),
        Abgrfp16 => decode_abgrfp16(input, &mut out),
        Abgrfp32 => decode_abgrfp32(input, &mut out),

        // Block-compressed formats — bcdec_rs ports of bcdec.
        Dxt1 => decode_bc1(input, width, height, &mut out),
        Dxt3 => decode_bc2(input, width, height, &mut out),
        Dxt5 => decode_bc3(input, width, height, &mut out),
        Dxt5a => decode_bc4_rgba(input, width, height, &mut out, ChannelMask::ALL),
        Dxt5aMono => decode_bc4_rgba(input, width, height, &mut out, ChannelMask::MONO),
        Dxt5aAlpha => decode_bc4_rgba(input, width, height, &mut out, ChannelMask::ALPHA_ONLY),
        Dxn => decode_bc5(input, width, height, &mut out, false),
        DxnSnorm => decode_bc5(input, width, height, &mut out, true),
        Dxt3a => decode_dxt3a(input, width, height, &mut out, ChannelMask::ALL),
        Dxt3aMono => decode_dxt3a(input, width, height, &mut out, ChannelMask::MONO),
        Dxt3aAlpha => decode_dxt3a(input, width, height, &mut out, ChannelMask::ALPHA_ONLY),
        Dxt3a1111 => decode_dxt3a_1111(input, width, height, &mut out),
        Dxt5nm => decode_dxt5nm(input, width, height, &mut out),
        Ctx1 => decode_ctx1(input, width, height, &mut out),
        Dxt5Red => decode_bc3_single_channel(input, width, height, &mut out, 0),
        Dxt5Green => decode_bc3_single_channel(input, width, height, &mut out, 1),
        Dxt5Blue => decode_bc3_single_channel(input, width, height, &mut out, 2),
        DxnMonoAlpha => decode_dxn_mono_alpha_rgba(input, width, height, &mut out),
        Bc7 => decode_bc7(input, width, height, &mut out),

        // Schema-reserved / not-observed slots. Surface as an
        // explicit unsupported error rather than silently producing
        // garbage — keeps caller behavior predictable for future
        // corpora that surface these.
        Unused2 | Unused3 | Unused4 | Unused7 | Unused8 | Unused9
        | SoftwareRgbfp32 | Depth24 => {
            return Err(BitmapError::FormatNotSupported(format!("{format:?}")));
        }
    }

    Ok(out)
}

/// Decode a single pixel from a multi-mip compressed or uncompressed
/// bitmap input. Walks the mip chain to `mip_index` (clamped to
/// available mips by the caller — this function only validates byte
/// bounds, not mip count), then fetches the pixel.
///
/// Returns `None` when the format isn't in the supported subset:
/// currently `Dxt1` / `Dxt3` / `Dxt5` / `Bc7` / `A8r8g8b8` / `X8r8g8b8`.
/// These cover the formats observed on Halo 3 MCC postprocess albedo +
/// blend_map textures. Other formats can round-trip through
/// [`decode_to_rgba8`] which allocates a per-mip RGBA8 surface; this
/// helper exists so hot-path callers (decorator/lightprobe bakes
/// running 100K+ sample queries) can keep per-call allocation at zero.
pub fn decode_pixel_at(
    format: BitmapFormat,
    base_width: u32,
    base_height: u32,
    input: &[u8],
    mip_index: u32,
    x: u32,
    y: u32,
) -> Option<[u8; 4]> {
    let mut w = base_width.max(1);
    let mut h = base_height.max(1);
    let mut offset = 0usize;
    for _ in 0..mip_index {
        offset = offset.checked_add(format.level_bytes(w, h) as usize)?;
        w = (w / 2).max(1);
        h = (h / 2).max(1);
    }
    let mip = slice::bytes(input, offset, format.level_bytes(w, h) as usize).ok()?;
    if x >= w || y >= h {
        return None;
    }

    use BitmapFormat::*;
    match format {
        Dxt1 => bc_decode_pixel(mip, w, x, y, 8, |block, out| bcdec_rs::bc1(block, out, 16)),
        Dxt3 => bc_decode_pixel(mip, w, x, y, 16, |block, out| bcdec_rs::bc2(block, out, 16)),
        Dxt5 => bc_decode_pixel(mip, w, x, y, 16, |block, out| bcdec_rs::bc3(block, out, 16)),
        Bc7 => bc_decode_pixel(mip, w, x, y, 16, |block, out| bcdec_rs::bc7(block, out, 16)),
        A8r8g8b8 => {
            // Stored little-endian as (B, G, R, A) per dword.
            let [b, g, r, a] = slice::bytes_at::<4>(mip, (y as usize * w as usize + x as usize) * 4).ok()?;
            Some([r, g, b, a])
        }
        X8r8g8b8 => {
            // Same layout as A8r8g8b8 with alpha forced to 0xFF.
            let [b, g, r, _] = slice::bytes_at::<4>(mip, (y as usize * w as usize + x as usize) * 4).ok()?;
            Some([r, g, b, 0xFF])
        }
        _ => None,
    }
}

fn bc_decode_pixel(
    mip: &[u8],
    mip_width: u32,
    x: u32,
    y: u32,
    block_bytes: usize,
    decode: impl FnOnce(&[u8], &mut [u8]),
) -> Option<[u8; 4]> {
    let bx = (x / 4) as usize;
    let by = (y / 4) as usize;
    let blocks_w = mip_width.div_ceil(4).max(1) as usize;
    let block_idx = by * blocks_w + bx;
    let block = slice::bytes(mip, block_idx * block_bytes, block_bytes).ok()?;
    let mut staging = [0u8; 64];
    decode(block, &mut staging);
    let in_x = (x & 3) as usize;
    let in_y = (y & 3) as usize;
    staging.as_chunks::<4>().0.get(in_y * 4 + in_x).copied()
}

/// Channel-mask flag for BC4-derived decoders that all share the
/// "decode a single value per pixel and splat it" shape. The R/G/B
/// flags carry the value to the named output channel; `ALPHA` carries
/// it to the alpha channel. Flags are independent so callers can pick
/// any subset.
#[derive(Debug, Clone, Copy)]
struct ChannelMask {
    r: u8,
    g: u8,
    b: u8,
    a: u8,
    /// OR-ed into alpha after the mask, so a format whose alpha the
    /// engine reads as 1 comes out opaque.
    a_fill: u8,
}

impl ChannelMask {
    /// The source value through the mask, as `[R, G, B, A]`.
    fn apply(self, v: u8) -> [u8; 4] {
        [v & self.r, v & self.g, v & self.b, (v & self.a) | self.a_fill]
    }
}

impl ChannelMask {
    /// Splat the source value into all four channels. Matches
    /// TagTool's `DecompressDXT5a` / `DecompressDXT3a` (full).
    const ALL: Self = Self { r: 0xFF, g: 0xFF, b: 0xFF, a: 0xFF, a_fill: 0 };
    /// Splat into RGB with alpha forced to `255`, for the `*Mono`
    /// variants. TagTool zeroes alpha here, but the engine samples them
    /// opaque: the Xenos formats swizzle to XYZ1 and PC `dxt5a_mono`
    /// is `BC4_UNORM`, whose alpha is 1.
    const MONO: Self = Self { r: 0xFF, g: 0xFF, b: 0xFF, a: 0, a_fill: 0xFF };
    /// Splat into alpha only; RGB forced to `0`. Matches the
    /// `*Alpha` variants.
    const ALPHA_ONLY: Self = Self { r: 0, g: 0, b: 0, a: 0xFF, a_fill: 0 };
}

//================================================================================
// Single-channel formats
//================================================================================

/// `a8`: 1 byte = alpha. Expand as `(255, 255, 255, alpha)` so the
/// alpha channel carries the data and viewers see white-on-alpha.
fn decode_a8(input: &[u8], out: &mut [u8]) {
    for (i, &a) in input.iter().enumerate() {
        let p = i * 4;
        out[p] = 255;
        out[p + 1] = 255;
        out[p + 2] = 255;
        out[p + 3] = a;
    }
}

/// `y8`: 1 byte = luminance. Replicate to RGB, full alpha.
fn decode_y8(input: &[u8], out: &mut [u8]) {
    for (i, &y) in input.iter().enumerate() {
        let p = i * 4;
        out[p] = y;
        out[p + 1] = y;
        out[p + 2] = y;
        out[p + 3] = 255;
    }
}

/// `r8`: 1 byte = red. Other channels zero, full alpha.
fn decode_r8(input: &[u8], out: &mut [u8]) {
    for (i, &r) in input.iter().enumerate() {
        let p = i * 4;
        out[p] = r;
        out[p + 1] = 0;
        out[p + 2] = 0;
        out[p + 3] = 255;
    }
}

/// `ay8`: 1 byte replicated to alpha *and* luminance. Output the byte
/// in all four channels.
fn decode_ay8(input: &[u8], out: &mut [u8]) {
    for (i, &v) in input.iter().enumerate() {
        let p = i * 4;
        out[p] = v;
        out[p + 1] = v;
        out[p + 2] = v;
        out[p + 3] = v;
    }
}

//================================================================================
// 16-bit packed
//================================================================================

/// `a8y8`: u16 LE = `(A << 8) | Y`. Memory `[Y, A]`. Replicate Y to
/// RGB; A goes to alpha.
fn decode_a8y8(input: &[u8], out: &mut [u8]) {
    for (i, chunk) in input.as_chunks::<2>().0.iter().enumerate() {
        let y = chunk[0];
        let a = chunk[1];
        let p = i * 4;
        out[p] = y;
        out[p + 1] = y;
        out[p + 2] = y;
        out[p + 3] = a;
    }
}

/// `a4r4g4b4`: u16 LE with bits `AAAA RRRR GGGG BBBB`. Each 4-bit
/// nibble expanded to 8 bits via `n * 0x11` (bit replication).
fn decode_a4r4g4b4(input: &[u8], out: &mut [u8]) {
    for (i, chunk) in input.as_chunks::<2>().0.iter().enumerate() {
        let v = u16::from_le_bytes([chunk[0], chunk[1]]);
        let a = ((v >> 12) & 0xF) as u8;
        let r = ((v >> 8) & 0xF) as u8;
        let g = ((v >> 4) & 0xF) as u8;
        let b = (v & 0xF) as u8;
        let p = i * 4;
        out[p] = r * 0x11;
        out[p + 1] = g * 0x11;
        out[p + 2] = b * 0x11;
        out[p + 3] = a * 0x11;
    }
}

/// `v8u8`: 16-bit signed normalmap. u16 packed `V<<8 | U` → memory
/// `[U, V]` (V is the high byte). The engine uploads it as
/// `R8G8_SNORM` and its CPU decoder puts the low byte in red, so U is
/// red and V green. Bias by `+128` so signed bytes display as
/// unsigned, then reconstruct Z from X and Y.
fn decode_v8u8(input: &[u8], out: &mut [u8]) {
    for (i, chunk) in input.as_chunks::<2>().0.iter().enumerate() {
        let u = chunk[0] as i8;
        let v = chunk[1] as i8;
        let p = i * 4;
        let r = (u as i16 + 128) as u8;        // R = U
        let g = (v as i16 + 128) as u8;        // G = V
        out[p] = r;
        out[p + 1] = g;
        out[p + 2] = calculate_normal_z(r, g);
        out[p + 3] = 255;
    }
}

//================================================================================
// 32-bit packed
//================================================================================

/// `x8r8g8b8`: u32 LE bytes `[B, G, R, X]`. Output `(R, G, B, 255)`.
fn decode_x8r8g8b8(input: &[u8], out: &mut [u8]) {
    for (i, chunk) in input.as_chunks::<4>().0.iter().enumerate() {
        let p = i * 4;
        out[p] = chunk[2];
        out[p + 1] = chunk[1];
        out[p + 2] = chunk[0];
        out[p + 3] = 255;
    }
}

/// `a8r8g8b8`: u32 LE bytes `[B, G, R, A]`. Output `(R, G, B, A)`.
fn decode_a8r8g8b8(input: &[u8], out: &mut [u8]) {
    for (i, chunk) in input.as_chunks::<4>().0.iter().enumerate() {
        let p = i * 4;
        out[p] = chunk[2];
        out[p + 1] = chunk[1];
        out[p + 2] = chunk[0];
        out[p + 3] = chunk[3];
    }
}

/// `q8w8v8u8`: u32 packed `Q<<24 | W<<16 | V<<8 | U` MSB-to-LSB.
/// Memory `[U, V, W, Q]`. Per DXGI map, treats as
/// `R8G8B8A8_SNORM` → `(U, V, W, Q)` in `(R, G, B, A)`. Bias each
/// signed byte by `+128`.
fn decode_q8w8v8u8(input: &[u8], out: &mut [u8]) {
    for (i, chunk) in input.as_chunks::<4>().0.iter().enumerate() {
        let p = i * 4;
        for c in 0..4 {
            out[p + c] = ((chunk[c] as i8) as i16 + 128) as u8;
        }
    }
}

//================================================================================
// 64-bit / 128-bit multi-cell
//================================================================================

/// `a16b16g16r16`: 4×u16 LE in memory order `[R, G, B, A]`. Truncate
/// each u16 to its high byte (`>> 8`).
fn decode_a16b16g16r16(input: &[u8], out: &mut [u8]) {
    for (i, chunk) in input.as_chunks::<8>().0.iter().enumerate() {
        let r = u16::from_le_bytes([chunk[0], chunk[1]]);
        let g = u16::from_le_bytes([chunk[2], chunk[3]]);
        let b = u16::from_le_bytes([chunk[4], chunk[5]]);
        let a = u16::from_le_bytes([chunk[6], chunk[7]]);
        let p = i * 4;
        out[p] = (r >> 8) as u8;
        out[p + 1] = (g >> 8) as u8;
        out[p + 2] = (b >> 8) as u8;
        out[p + 3] = (a >> 8) as u8;
    }
}

/// `signedr16g16b16a16`: 4×i16 LE in memory order `[R, G, B, A]`.
/// Bias by `+32768`, then truncate to high byte.
fn decode_signedr16g16b16a16(input: &[u8], out: &mut [u8]) {
    for (i, chunk) in input.as_chunks::<8>().0.iter().enumerate() {
        let r = i16::from_le_bytes([chunk[0], chunk[1]]) as i32 + 32768;
        let g = i16::from_le_bytes([chunk[2], chunk[3]]) as i32 + 32768;
        let b = i16::from_le_bytes([chunk[4], chunk[5]]) as i32 + 32768;
        let a = i16::from_le_bytes([chunk[6], chunk[7]]) as i32 + 32768;
        let p = i * 4;
        out[p] = (r >> 8) as u8;
        out[p + 1] = (g >> 8) as u8;
        out[p + 2] = (b >> 8) as u8;
        out[p + 3] = (a >> 8) as u8;
    }
}

/// `abgrfp16`: 4×half-float in memory order `[R, G, B, A]`. Clamp
/// `[0, 1]`, scale to 255. Lossy for HDR — float TIFF will skip
/// this path.
fn decode_abgrfp16(input: &[u8], out: &mut [u8]) {
    for (i, chunk) in input.as_chunks::<8>().0.iter().enumerate() {
        let r = half_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
        let g = half_to_f32(u16::from_le_bytes([chunk[2], chunk[3]]));
        let b = half_to_f32(u16::from_le_bytes([chunk[4], chunk[5]]));
        let a = half_to_f32(u16::from_le_bytes([chunk[6], chunk[7]]));
        let p = i * 4;
        out[p] = clamp_unit_to_u8(r);
        out[p + 1] = clamp_unit_to_u8(g);
        out[p + 2] = clamp_unit_to_u8(b);
        out[p + 3] = clamp_unit_to_u8(a);
    }
}

/// `abgrfp32`: 4×f32 in memory order `[R, G, B, A]`. Same clamp as
/// `abgrfp16`.
fn decode_abgrfp32(input: &[u8], out: &mut [u8]) {
    for (i, chunk) in input.as_chunks::<16>().0.iter().enumerate() {
        let r = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let g = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        let b = f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
        let a = f32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]);
        let p = i * 4;
        out[p] = clamp_unit_to_u8(r);
        out[p + 1] = clamp_unit_to_u8(g);
        out[p + 2] = clamp_unit_to_u8(b);
        out[p + 3] = clamp_unit_to_u8(a);
    }
}

//================================================================================
// Block-compressed formats
//================================================================================
//
// All BC walkers share the same outer shape:
//   1. Allocate a 4×4 staging buffer (RGBA8 = 64 bytes; smaller for
//      single/dual-channel BC4/BC5).
//   2. For each block, decode into staging via bcdec_rs.
//   3. Blit the (clipped) staging rectangle into the output mip,
//      converting channel layout for BC4/BC5 (which produce R8 / RG8,
//      not RGBA8).

/// Walk a block-compressed mip 4×4 block at a time. `prepare` turns each
/// `block_bytes`-byte block into whatever its texels are read from, and
/// `texel` gives the RGBA of texel `t` (`t = row * 4 + column` within the
/// block) from it. Texels past the image's right or bottom edge are skipped.
///
/// Every block codec below is this walk; they differ only in the block size
/// (`BLOCK` bytes) and those two steps. Generic, so each instantiation
/// compiles to the loop its codec used to spell out by hand.
///
/// The blocks are taken whole from `input` in row-major order, so a codec
/// reads its block as a fixed-size array; an input that runs out of blocks
/// leaves the rest of `out` as it was (the caller checks the level's size
/// first, so on real data it never does).
fn decode_blocks<const BLOCK: usize, S>(
    input: &[u8],
    width: u32,
    height: u32,
    out: &mut [u8],
    mut prepare: impl FnMut(&[u8; BLOCK]) -> S,
    mut texel: impl FnMut(&S, usize) -> [u8; 4],
) {
    let blocks_w = width.div_ceil(4).max(1) as usize;
    let w = width as usize;
    let h = height as usize;
    let out = out.as_chunks_mut::<4>().0;
    for (block_idx, block) in input.as_chunks::<BLOCK>().0.iter().enumerate() {
        let (by, bx) = (block_idx / blocks_w, block_idx % blocks_w);
        if by * 4 >= h.max(1) {
            break;
        }
        let state = prepare(block);
        for j in 0..4 {
            let py = by * 4 + j;
            if py >= h { break; }
            for i in 0..4 {
                let px = bx * 4 + i;
                if px >= w { break; }
                if let Some(destination) = out.get_mut(py * w + px) {
                    *destination = texel(&state, j * 4 + i);
                }
            }
        }
    }
}

/// A codec `bcdec_rs` decodes straight to RGBA8: each block into a 4×4
/// staging buffer, whose texels are copied out.
fn decode_bcdec_rgba<const BLOCK: usize>(
    input: &[u8],
    width: u32,
    height: u32,
    out: &mut [u8],
    decode: fn(&[u8], &mut [u8], usize),
) {
    decode_blocks::<BLOCK, _>(
        input,
        width,
        height,
        out,
        |block| {
            let mut staging = [0u8; 64];
            decode(block, &mut staging, 16);
            staging
        },
        |staging, t| staging.as_chunks::<4>().0[t],
    );
}

/// `dxt1` → BC1. 8-byte block. Direct RGBA8 output from bcdec_rs.
fn decode_bc1(input: &[u8], width: u32, height: u32, out: &mut [u8]) {
    decode_bcdec_rgba::<8>(input, width, height, out, bcdec_rs::bc1);
}

/// `dxt3` → BC2. 16-byte block.
fn decode_bc2(input: &[u8], width: u32, height: u32, out: &mut [u8]) {
    decode_bcdec_rgba::<16>(input, width, height, out, bcdec_rs::bc2);
}

/// `dxt5` → BC3. 16-byte block.
fn decode_bc3(input: &[u8], width: u32, height: u32, out: &mut [u8]) {
    decode_bcdec_rgba::<16>(input, width, height, out, bcdec_rs::bc3);
}

/// `bc7` → BC7. 16-byte block, RGBA8 straight out of bcdec_rs.
fn decode_bc7(input: &[u8], width: u32, height: u32, out: &mut [u8]) {
    decode_bcdec_rgba::<16>(input, width, height, out, bcdec_rs::bc7);
}

/// The 16 texels (`t = row * 4 + column`) of one 8-byte BC4-style sub-block.
///
/// MCC uploads every format built from this sub-block (`dxt5a`,
/// `dxt5a_alpha`, `dxt5a_mono`, `dxn_mono_alpha`, `dxt5_red/green/blue`) as
/// `DXGI_FORMAT_BC4_UNORM` or `BC5_UNORM` (Ares
/// `rasterizer/rasterizer_textures.cpp`,
/// `c_rasterizer::bitmap_format_to_hardware_format_pc_unchecked`), so the
/// palette is D3D's rounded weighted mean, which `bcdec_rs::bc4` reproduces.
/// A truncating `/ 7` or `/ 5` came out one step low on most entries, and
/// disagreed with the `dxn` path that already decodes through `bcdec_rs`.
fn bc4_texels(block: [u8; 8]) -> [u8; 16] {
    let mut texels = [0u8; 16];
    bcdec_rs::bc4(&block, &mut texels, 4, false);
    texels
}

/// The two 8-byte halves of a 16-byte block.
fn halves(block: &[u8; 16]) -> ([u8; 8], [u8; 8]) {
    let [a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p] = *block;
    ([a, b, c, d, e, f, g, h], [i, j, k, l, m, n, o, p])
}

/// `dxt5a`-family → BC4 (single 8-byte block, 8 values, 3-bit
/// indices). The decoded value is splatted into the channels selected
/// by `mask`, with the unselected channels zeroed. Matches TagTool's
/// `DecompressDXT5aX` family — different masks produce `Dxt5a` (all),
/// `Dxt5aMono` (RGB), and `Dxt5aAlpha` (alpha-only).
fn decode_bc4_rgba(
    input: &[u8],
    width: u32,
    height: u32,
    out: &mut [u8],
    mask: ChannelMask,
) {
    decode_blocks::<8, _>(
        input,
        width,
        height,
        out,
        |block| bc4_texels(*block),
        |texels, t| mask.apply(texels[t]),
    );
}

/// `dxn` → BC5 (two-channel normal map). Output `(X, Y, Z, 255)` with
/// Z reconstructed from X and Y, as `ctx1` and `dxt5nm` already do —
/// the two channels are a unit normal's tangent components, so the
/// third is derivable rather than a constant.
///
/// `signed` selects how the block's endpoints are read. PC/MCC tags
/// store SNORM endpoints and X360 tags store UNORM ones; the schema
/// spells both `dxn`, so [`super::BitmapImage::format`] resolves which
/// is which and routes here through [`BitmapFormat::DxnSnorm`] or
/// [`BitmapFormat::Dxn`]. `bcdec_rs` hands back the signed values as
/// two's-complement bytes, so they take the same `+128` bias that
/// [`decode_v8u8`] applies.
fn decode_bc5(input: &[u8], width: u32, height: u32, out: &mut [u8], signed: bool) {
    decode_blocks::<16, _>(
        input,
        width,
        height,
        out,
        |block| {
            let mut staging = [0u8; 32]; // 4×4 RG8
            bcdec_rs::bc5(block, &mut staging, 8, signed);
            staging
        },
        |staging, t| {
            let (r, g) = if signed {
                (bias_signed(staging[t * 2]), bias_signed(staging[t * 2 + 1]))
            } else {
                (staging[t * 2], staging[t * 2 + 1])
            };
            [r, g, calculate_normal_z(r, g), 255]
        },
    );
}

/// Re-bias one two's-complement signed byte (`-127..=127`) into the
/// unsigned `1..=255` range the RGBA8 output uses.
pub(crate) fn bias_signed(v: u8) -> u8 {
    ((v as i8) as i16 + 128) as u8
}

/// `dxn_mono_alpha` → custom Halo codec. Each 16-byte block is two
/// BC4-style sub-blocks back to back: `red` carries luminance,
/// `green` carries alpha. Output `(L, L, L, A)`. Mirrors TagTool's
/// `BitmapCompression.DecompressDXNMonoAlpha`.
fn decode_dxn_mono_alpha_rgba(input: &[u8], width: u32, height: u32, out: &mut [u8]) {
    decode_blocks::<16, _>(
        input,
        width,
        height,
        out,
        |block| {
            let (low, high) = halves(block);
            (bc4_texels(low), bc4_texels(high))
        },
        |(red, green), t| [red[t], red[t], red[t], green[t]],
    );
}

/// `r5g6b5`: u16 LE with bits `RRRRR GGGGGG BBBBB`. Bit-replication
/// expansion (`r5 → r8 = (r5 << 3) | (r5 >> 2)`, etc.) matches what
/// hardware samplers do.
fn decode_r5g6b5(input: &[u8], out: &mut [u8]) {
    for (i, chunk) in input.as_chunks::<2>().0.iter().enumerate() {
        let v = u16::from_le_bytes([chunk[0], chunk[1]]);
        let r = ((v >> 11) & 0x1F) as u8;
        let g = ((v >> 5) & 0x3F) as u8;
        let b = (v & 0x1F) as u8;
        let p = i * 4;
        out[p] = (r << 3) | (r >> 2);
        out[p + 1] = (g << 2) | (g >> 4);
        out[p + 2] = (b << 3) | (b >> 2);
        out[p + 3] = 255;
    }
}

/// `a1r5g5b5`: u16 LE with bits `A RRRRR GGGGG BBBBB`. The single
/// alpha bit expands to `0` or `255` (1 → fully opaque).
fn decode_a1r5g5b5(input: &[u8], out: &mut [u8]) {
    for (i, chunk) in input.as_chunks::<2>().0.iter().enumerate() {
        let v = u16::from_le_bytes([chunk[0], chunk[1]]);
        let a = ((v >> 15) & 0x1) as u8;
        let r = ((v >> 10) & 0x1F) as u8;
        let g = ((v >> 5) & 0x1F) as u8;
        let b = (v & 0x1F) as u8;
        let p = i * 4;
        out[p] = (r << 3) | (r >> 2);
        out[p + 1] = (g << 3) | (g >> 2);
        out[p + 2] = (b << 3) | (b >> 2);
        out[p + 3] = a * 0xFF;
    }
}

/// `g8b8`: unsigned 16-bit two-channel, u16 packed `G<<8 | B`, so
/// memory `[B, G]` like the other packed formats (the last-named
/// channel at byte 0), as the engine's CPU decoder reads it. Output
/// `(0, G, B, 255)`.
fn decode_g8b8(input: &[u8], out: &mut [u8]) {
    for (i, chunk) in input.as_chunks::<2>().0.iter().enumerate() {
        let p = i * 4;
        out[p] = 0;
        out[p + 1] = chunk[1];
        out[p + 2] = chunk[0];
        out[p + 3] = 255;
    }
}

/// `l16`: 16-bit unsigned luminance LE. Truncate to high byte and
/// replicate into RGB; alpha = 255.
fn decode_l16(input: &[u8], out: &mut [u8]) {
    for (i, chunk) in input.as_chunks::<2>().0.iter().enumerate() {
        let v = u16::from_le_bytes([chunk[0], chunk[1]]);
        let y = (v >> 8) as u8;
        let p = i * 4;
        out[p] = y;
        out[p + 1] = y;
        out[p + 2] = y;
        out[p + 3] = 255;
    }
}

/// `16f_mono`: single half-float per pixel. Clamp to `[0, 1]` and
/// replicate into RGB; alpha = 255.
fn decode_f16_mono(input: &[u8], out: &mut [u8]) {
    for (i, chunk) in input.as_chunks::<2>().0.iter().enumerate() {
        let f = half_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
        let v = clamp_unit_to_u8(f);
        let p = i * 4;
        out[p] = v;
        out[p + 1] = v;
        out[p + 2] = v;
        out[p + 3] = 255;
    }
}

/// `16f_red`: single half-float per pixel routed to the red channel.
/// Other channels zero; alpha = 255.
fn decode_f16_red(input: &[u8], out: &mut [u8]) {
    for (i, chunk) in input.as_chunks::<2>().0.iter().enumerate() {
        let f = half_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
        let p = i * 4;
        out[p] = clamp_unit_to_u8(f);
        out[p + 1] = 0;
        out[p + 2] = 0;
        out[p + 3] = 255;
    }
}

/// `a2r10g10b10`: u32 LE with bits `AA RRRRRRRRRR GGGGGGGGGG
/// BBBBBBBBBB`. Top 8 bits of each 10-bit channel; alpha bit
/// pair expands to `0/85/170/255`.
fn decode_a2r10g10b10(input: &[u8], out: &mut [u8]) {
    for (i, chunk) in input.as_chunks::<4>().0.iter().enumerate() {
        let v = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let a = ((v >> 30) & 0x3) as u8;
        let r = ((v >> 20) & 0x3FF) as u16;
        let g = ((v >> 10) & 0x3FF) as u16;
        let b = (v & 0x3FF) as u16;
        let p = i * 4;
        // Take the top 8 bits of each 10-bit channel.
        out[p] = (r >> 2) as u8;
        out[p + 1] = (g >> 2) as u8;
        out[p + 2] = (b >> 2) as u8;
        // 2-bit alpha: 0=0, 1=85, 2=170, 3=255 (= a * 85).
        out[p + 3] = a * 85;
    }
}

/// `v16u16`: signed 32-bit two-channel normalmap. Memory `[U_lo, U_hi,
/// V_lo, V_hi]` as two i16s. Bias by `+32768` and truncate to high
/// byte; output `(U, V, z, 255)`, as the engine's `R16G16_SNORM`
/// upload reads it (the first i16 is red), matching `v8u8`.
fn decode_v16u16(input: &[u8], out: &mut [u8]) {
    for (i, chunk) in input.as_chunks::<4>().0.iter().enumerate() {
        let u = i16::from_le_bytes([chunk[0], chunk[1]]) as i32 + 32768;
        let v = i16::from_le_bytes([chunk[2], chunk[3]]) as i32 + 32768;
        let p = i * 4;
        let r = (u >> 8) as u8;
        let g = (v >> 8) as u8;
        out[p] = r;
        out[p + 1] = g;
        out[p + 2] = calculate_normal_z(r, g);
        out[p + 3] = 255;
    }
}

/// `r16g16`: unsigned 32-bit two-channel. Memory `[R_lo, R_hi, G_lo,
/// G_hi]`. Truncate each to high byte; B = 0, alpha = 255.
fn decode_r16g16(input: &[u8], out: &mut [u8]) {
    for (i, chunk) in input.as_chunks::<4>().0.iter().enumerate() {
        let r = u16::from_le_bytes([chunk[0], chunk[1]]);
        let g = u16::from_le_bytes([chunk[2], chunk[3]]);
        let p = i * 4;
        out[p] = (r >> 8) as u8;
        out[p + 1] = (g >> 8) as u8;
        out[p + 2] = 0;
        out[p + 3] = 255;
    }
}

/// `dxt3a`-family: 8-byte block carrying 16 × 4-bit alpha values.
/// Each 4-bit value expands to 8-bit via `* 17` (bit replication),
/// then splatted into channels by `mask`. Different masks produce
/// the `Dxt3a` (all), `Dxt3aMono` (RGB), and `Dxt3aAlpha` (alpha-only)
/// variants. Mirrors TagTool's `DecompressDXT3aX`.
fn decode_dxt3a(input: &[u8], width: u32, height: u32, out: &mut [u8], mask: ChannelMask) {
    decode_blocks::<8, _>(
        input,
        width,
        height,
        out,
        |block| u64::from_le_bytes(*block),
        |alpha_data, t| {
            let nibble = ((alpha_data >> (4 * t)) & 0xF) as u8;
            let value = nibble * 17;
            mask.apply(value)
        },
    );
}

/// `dxt3a_1111`: same 8-byte block as `Dxt3a` but the 4 bits per
/// pixel are 4 binary channels, the high bit first: bit 3 is red,
/// bit 2 green, bit 1 blue and bit 0 alpha. Each bit expands to `0`
/// or `255`.
///
/// That order is Xenos' own: the XG CPU loader linked into
/// `halo3_cache_debug.xex`, `LoadTexelBlock_DXT_A3_1111` (0x831E87F0),
/// splits the block into nibbles as plain DXT3A does and writes each
/// texel as `(X, Y, Z, W) = (bit3, bit2, bit1, bit0)`, and Halo 3's
/// fetch constant for the format uses the identity swizzle. MCC has no
/// PC hardware format for it, so the Xbox 360 is the only reference.
fn decode_dxt3a_1111(input: &[u8], width: u32, height: u32, out: &mut [u8]) {
    decode_blocks::<8, _>(
        input,
        width,
        height,
        out,
        |block| u64::from_le_bytes(*block),
        |bits, t| {
            let nibble = ((bits >> (4 * t)) & 0xF) as u8;
            [(nibble >> 3) & 1, (nibble >> 2) & 1, (nibble >> 1) & 1, nibble & 1].map(|bit| bit * 255)
        },
    );
}

/// `dxt5nm`: BC3-shaped 16-byte block as a normal map. BC4 alpha
/// half carries the X (red) component, the color-block green carries
/// Y, and Z (blue) is reconstructed from `sqrt(1 - x² - y²)`. Alpha
/// is forced to `255`.
fn decode_dxt5nm(input: &[u8], width: u32, height: u32, out: &mut [u8]) {
    decode_blocks::<16, _>(
        input,
        width,
        height,
        out,
        |block| {
            // The whole block as BC3: its color half is always four-color.
            // Decoding that half as BC1 switched to the three-color palette
            // whenever `color0 <= color1`, which an encoder may choose freely
            // and which, with R and B empty, follows green alone -- index 2
            // became the midpoint and index 3 black, so Y read as -1.
            let mut staging = [0u8; 64];
            bcdec_rs::bc3(block, &mut staging, 16);
            staging
        },
        |staging, t| {
            let r = staging[t * 4 + 3];
            let g = staging[t * 4 + 1];
            [r, g, calculate_normal_z(r, g), 255]
        },
    );
}

/// `ctx1`: BC1-shaped 8-byte block carrying two 2-channel endpoints
/// (R/G as 8/8 instead of 5/6/5 RGB) and 32 bits of 2-bit per-pixel
/// indices into 4 lerped endpoints. Z is reconstructed from X/Y;
/// alpha = 255. Mirrors TagTool's `DecompressCTX1`.
fn decode_ctx1(input: &[u8], width: u32, height: u32, out: &mut [u8]) {
    decode_blocks::<8, _>(
        input,
        width,
        height,
        out,
        |block| {
            // Endpoints: 2 × (R, G) pairs at the start. TagTool reads
            // `(R = block[1], G = block[0])` then the second pair the
            // same way — the byte order matches Halo's `g8b8`-style
            // packing.
            let mut endpoints: [[u8; 2]; 4] = [[0; 2]; 4];
            endpoints[0] = [block[1], block[0]];
            endpoints[1] = [block[3], block[2]];
            // 2/3 endpoint0 + 1/3 endpoint1 and the inverse.
            endpoints[2] = [
                ((2 * endpoints[0][0] as u32 + endpoints[1][0] as u32) / 3) as u8,
                ((2 * endpoints[0][1] as u32 + endpoints[1][1] as u32) / 3) as u8,
            ];
            endpoints[3] = [
                ((endpoints[0][0] as u32 + 2 * endpoints[1][0] as u32) / 3) as u8,
                ((endpoints[0][1] as u32 + 2 * endpoints[1][1] as u32) / 3) as u8,
            ];
            let indices = u32::from_le_bytes([block[4], block[5], block[6], block[7]]);
            (endpoints, indices)
        },
        |(endpoints, indices), t| {
            let [r, g] = endpoints[((indices >> (2 * t)) & 0x3) as usize];
            [r, g, calculate_normal_z(r, g), 255]
        },
    );
}

/// `dxt5_red/green/blue` (Reach+): BC3-shaped 16-byte block where
/// the BC4 alpha sub-block carries the single channel of interest
/// and the BC1 color sub-block is ignored. Routes the decoded value
/// to the channel index `target` (0=R, 1=G, 2=B). Other channels
/// zero; alpha = 255.
fn decode_bc3_single_channel(
    input: &[u8],
    width: u32,
    height: u32,
    out: &mut [u8],
    target: usize,
) {
    decode_blocks::<16, _>(
        input,
        width,
        height,
        out,
        |block| bc4_texels(halves(block).0),
        |texels, t| {
            let mut rgba = [0, 0, 0, 255];
            rgba[target] = texels[t];
            rgba
        },
    );
}

/// Reconstruct the Z (blue) component of a unit normal from its X
/// (red) and Y (green) components, both stored as unsigned bytes in
/// `[-1, +1]` range. Mirrors `BitmapUtils.CalculateNormalZ` in
/// TagTool: `z = sqrt(clamp(1 - x² - y², 0, 1))`, then re-biased.
fn calculate_normal_z(r: u8, g: u8) -> u8 {
    let x = (r as f32) / 127.5 - 1.0;
    let y = (g as f32) / 127.5 - 1.0;
    let z = (1.0 - x * x - y * y).clamp(0.0, 1.0).sqrt();
    ((z + 1.0) * 127.5 + 0.5) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rgba(r: u8, g: u8, b: u8, a: u8) -> [u8; 4] { [r, g, b, a] }

    /// A `dxt5nm` color half with `color0 < color1` is still four-color:
    /// index 3 is the far endpoint's green, not black.
    #[test]
    fn dxt5nm_reads_its_color_half_as_four_color_whatever_the_endpoint_order() {
        let mut block = [0u8; 16];
        // Alpha (X) half: both endpoints 200, so every texel's X is 200.
        block[0] = 200;
        block[1] = 200;
        // Color half: color0 is green 16 of 63 and color1 full green, so
        // color0 < color1. Every texel picks index 1 except texel 0, which
        // picks index 3, an interpolated green in four-color mode.
        let color0: u16 = 0x0200; // green 16 of 63
        let color1: u16 = 0x07E0; // green 63 of 63
        block[8..10].copy_from_slice(&color0.to_le_bytes());
        block[10..12].copy_from_slice(&color1.to_le_bytes());
        let indices: u32 = 0x5555_5554 | 0b11;
        block[12..16].copy_from_slice(&indices.to_le_bytes());
        let out = decode_to_rgba8(BitmapFormat::Dxt5nm, 4, 4, &block, crate::bitmap::p8::P8Palette::Halo2).unwrap();
        assert_eq!(out[0], 200, "X comes from the alpha half");
        assert!(out[1] > 0, "index 3 of a four-color block is not black (green {})", out[1]);
        let mut reference = [0u8; 64];
        bcdec_rs::bc3(&block, &mut reference, 16);
        assert_eq!(out[1], reference[1]);
        assert_eq!(out[4 + 1], reference[4 + 1]);
    }

    #[test]
    fn a8_white_with_alpha() {
        let out = decode_to_rgba8(BitmapFormat::A8, 4, 1, &[0x00, 0x80, 0xFF, 0x40], crate::bitmap::p8::P8Palette::Halo2).unwrap();
        assert_eq!(&out[0..4], &rgba(255, 255, 255, 0x00));
        assert_eq!(&out[4..8], &rgba(255, 255, 255, 0x80));
        assert_eq!(&out[8..12], &rgba(255, 255, 255, 0xFF));
        assert_eq!(&out[12..16], &rgba(255, 255, 255, 0x40));
    }

    /// Two bytes a pixel, like the plain format. The old decoder walked bytes
    /// and wrote four out per byte, past the end from the second byte on.
    #[test]
    fn a4r4g4b4_font_is_two_bytes_a_pixel() {
        let input = [0x34, 0x12, 0xBA, 0xFE];
        let font = decode_to_rgba8(BitmapFormat::A4r4g4b4Font, 2, 1, &input, crate::bitmap::p8::P8Palette::Halo2).unwrap();
        let plain = decode_to_rgba8(BitmapFormat::A4r4g4b4, 2, 1, &input, crate::bitmap::p8::P8Palette::Halo2).unwrap();
        assert_eq!(font, plain);
        assert_eq!(&font[0..4], &rgba(0x22, 0x33, 0x44, 0x11));
    }

    #[test]
    fn y8_replicates_to_rgb() {
        let out = decode_to_rgba8(BitmapFormat::Y8, 2, 1, &[0x00, 0x80], crate::bitmap::p8::P8Palette::Halo2).unwrap();
        assert_eq!(&out[0..4], &rgba(0, 0, 0, 255));
        assert_eq!(&out[4..8], &rgba(0x80, 0x80, 0x80, 255));
    }

    #[test]
    fn r8_red_only() {
        let out = decode_to_rgba8(BitmapFormat::R8, 1, 1, &[0xCC], crate::bitmap::p8::P8Palette::Halo2).unwrap();
        assert_eq!(&out, &rgba(0xCC, 0, 0, 255));
    }

    #[test]
    fn ay8_replicates_to_all_four() {
        let out = decode_to_rgba8(BitmapFormat::Ay8, 1, 1, &[0x40], crate::bitmap::p8::P8Palette::Halo2).unwrap();
        assert_eq!(&out, &rgba(0x40, 0x40, 0x40, 0x40));
    }

    #[test]
    fn a8y8_y_in_rgb_a_in_alpha() {
        // bytes [Y, A] in memory
        let out = decode_to_rgba8(BitmapFormat::A8y8, 1, 1, &[0x80, 0x40], crate::bitmap::p8::P8Palette::Halo2).unwrap();
        assert_eq!(&out, &rgba(0x80, 0x80, 0x80, 0x40));
    }

    #[test]
    fn a4r4g4b4_nibble_replication() {
        // u16 LE = 0xFEDC → AAAA=0xF RRRR=0xE GGGG=0xD BBBB=0xC
        let out = decode_to_rgba8(BitmapFormat::A4r4g4b4, 1, 1, &[0xDC, 0xFE], crate::bitmap::p8::P8Palette::Halo2).unwrap();
        assert_eq!(&out, &rgba(0xEE, 0xDD, 0xCC, 0xFF));
    }

    #[test]
    fn x8r8g8b8_alpha_forced_to_255() {
        // Memory [B, G, R, X]
        let out = decode_to_rgba8(BitmapFormat::X8r8g8b8, 1, 1, &[0x10, 0x20, 0x30, 0xAA], crate::bitmap::p8::P8Palette::Halo2).unwrap();
        assert_eq!(&out, &rgba(0x30, 0x20, 0x10, 0xFF));
    }

    #[test]
    fn a8r8g8b8_bgra_to_rgba() {
        // Memory [B, G, R, A]
        let out = decode_to_rgba8(BitmapFormat::A8r8g8b8, 1, 1, &[0x10, 0x20, 0x30, 0x40], crate::bitmap::p8::P8Palette::Halo2).unwrap();
        assert_eq!(&out, &rgba(0x30, 0x20, 0x10, 0x40));
    }

    /// U, the low byte, is red and V green, as the engine's
    /// `R8G8_SNORM` upload reads them.
    #[test]
    fn v8u8_puts_u_in_red_and_v_in_green() {
        // Memory [U, V] = [-1, 0] → (U+128, V+128, z, 255) = (127, 128, z, 255)
        let out = decode_to_rgba8(BitmapFormat::V8u8, 1, 1, &[0xFF, 0x00], crate::bitmap::p8::P8Palette::Halo2).unwrap();
        assert_eq!(&out, &rgba(127, 128, calculate_normal_z(127, 128), 255));

        // Memory [U=+127, V=-128] → (255, 0, z, 255)
        let out = decode_to_rgba8(BitmapFormat::V8u8, 1, 1, &[0x7F, 0x80], crate::bitmap::p8::P8Palette::Halo2).unwrap();
        assert_eq!(&out, &rgba(255, 0, calculate_normal_z(255, 0), 255));
    }

    /// The first i16 (U) is red, the second (V) green.
    #[test]
    fn v16u16_puts_u_in_red_and_v_in_green() {
        // U = +0x7F00, V = -0x8000.
        let out = decode_to_rgba8(BitmapFormat::V16u16, 1, 1, &[0x00, 0x7F, 0x00, 0x80], crate::bitmap::p8::P8Palette::Halo2).unwrap();
        assert_eq!(&out, &rgba(0xFF, 0x00, calculate_normal_z(0xFF, 0x00), 255));
    }

    /// `g8b8` is u16 `G<<8 | B`: byte 0 is blue, byte 1 green.
    #[test]
    fn g8b8_reads_blue_from_byte_zero() {
        let out = decode_to_rgba8(BitmapFormat::G8b8, 1, 1, &[0x11, 0xEE], crate::bitmap::p8::P8Palette::Halo2).unwrap();
        assert_eq!(&out, &rgba(0, 0xEE, 0x11, 255));
    }

    /// `Dxt3aMono` is grey and opaque, like `Dxt5aMono`.
    #[test]
    fn dxt3a_mono_is_grey_and_opaque() {
        let block = [0x77u8; 8];
        let out = decode_to_rgba8(BitmapFormat::Dxt3aMono, 4, 4, &block, crate::bitmap::p8::P8Palette::Halo2).unwrap();
        for i in 0..16 {
            assert_eq!(&out[i * 4..i * 4 + 4], &[0x77, 0x77, 0x77, 0xFF]);
        }
    }

    /// A flat normal — both tangent components at zero — must come back
    /// pointing straight out of the surface, not sideways. `(128, 128)`
    /// is x = y = 0, so z = 1 and blue saturates.
    #[test]
    fn v8u8_flat_normal_reconstructs_full_z() {
        let out = decode_to_rgba8(BitmapFormat::V8u8, 1, 1, &[0x00, 0x00], crate::bitmap::p8::P8Palette::Halo2).unwrap();
        assert_eq!(&out, &rgba(128, 128, 255, 255));
    }

    /// `v16u16` follows the same convention one channel width up:
    /// signed zero in both channels is the flat normal.
    #[test]
    fn v16u16_flat_normal_reconstructs_full_z() {
        let out = decode_to_rgba8(BitmapFormat::V16u16, 1, 1, &[0, 0, 0, 0], crate::bitmap::p8::P8Palette::Halo2).unwrap();
        assert_eq!(&out, &rgba(128, 128, 255, 255));
    }

    #[test]
    fn q8w8v8u8_signed_bias_per_channel() {
        // Memory [U, V, W, Q] = [-128, 0, +127, +1] → (0, 128, 255, 129)
        let out = decode_to_rgba8(BitmapFormat::Q8w8v8u8, 1, 1, &[0x80, 0x00, 0x7F, 0x01], crate::bitmap::p8::P8Palette::Halo2).unwrap();
        assert_eq!(&out, &rgba(0, 128, 255, 129));
    }

    #[test]
    fn a16b16g16r16_high_byte_only() {
        // R=0xFF00, G=0x8000, B=0x0100, A=0xFFFF (LE bytes)
        let bytes = [0x00, 0xFF, 0x00, 0x80, 0x00, 0x01, 0xFF, 0xFF];
        let out = decode_to_rgba8(BitmapFormat::A16b16g16r16, 1, 1, &bytes, crate::bitmap::p8::P8Palette::Halo2).unwrap();
        assert_eq!(&out, &rgba(0xFF, 0x80, 0x01, 0xFF));
    }

    #[test]
    fn signedr16g16b16a16_bias_by_32768() {
        // R=-32768 → 0, G=0 → 128, B=+32767 → 255, A=-1 → 127
        let r = (-32768i16).to_le_bytes();
        let g = 0i16.to_le_bytes();
        let b = 32767i16.to_le_bytes();
        let a = (-1i16).to_le_bytes();
        let bytes = [r[0], r[1], g[0], g[1], b[0], b[1], a[0], a[1]];
        let out = decode_to_rgba8(BitmapFormat::Signedr16g16b16a16, 1, 1, &bytes, crate::bitmap::p8::P8Palette::Halo2).unwrap();
        assert_eq!(&out, &rgba(0, 128, 255, 127));
    }

    #[test]
    fn abgrfp16_clamp_and_scale() {
        // Half-float encodings:
        //   1.0 = 0x3C00, 0.0 = 0x0000, 0.5 = 0x3800, 2.0 = 0x4000 (clamps to 1.0)
        let bytes = [
            0x00, 0x3C, // R = 1.0
            0x00, 0x38, // G = 0.5
            0x00, 0x00, // B = 0.0
            0x00, 0x40, // A = 2.0 → clamps to 1.0
        ];
        let out = decode_to_rgba8(BitmapFormat::Abgrfp16, 1, 1, &bytes, crate::bitmap::p8::P8Palette::Halo2).unwrap();
        assert_eq!(&out, &rgba(255, 128, 0, 255));
    }

    #[test]
    fn abgrfp32_clamp_and_scale() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&1.0_f32.to_le_bytes());   // R
        bytes.extend_from_slice(&0.5_f32.to_le_bytes());   // G
        bytes.extend_from_slice(&(-0.5_f32).to_le_bytes()); // B → clamps to 0
        bytes.extend_from_slice(&3.0_f32.to_le_bytes());   // A → clamps to 1
        let out = decode_to_rgba8(BitmapFormat::Abgrfp32, 1, 1, &bytes, crate::bitmap::p8::P8Palette::Halo2).unwrap();
        assert_eq!(&out, &rgba(255, 128, 0, 255));
    }

    #[test]
    fn input_too_short_returns_oob() {
        let err = decode_to_rgba8(BitmapFormat::A8r8g8b8, 2, 2, &[0u8; 12], crate::bitmap::p8::P8Palette::Halo2);
        assert!(matches!(err, Err(BitmapError::PixelSliceOutOfBounds { .. })));
    }

    // --- BC sanity tests --------------------------------------------------
    //
    // We're testing our walker / dispatch / channel-mapping rather
    // than bcdec_rs's correctness — the upstream library has its
    // own test suite. So each test crafts a block whose decoded
    // output is trivially predictable (uniform color) and checks
    // we splat it across all 16 pixels with the right channel order.

    /// BC1 block with both endpoints = solid red (R5G6B5 = 0xF800).
    /// Expect every pixel to be opaque red.
    #[test]
    fn bc1_solid_red_block() {
        let mut block = [0u8; 8];
        block[0..2].copy_from_slice(&0xF800u16.to_le_bytes()); // color0
        block[2..4].copy_from_slice(&0xF800u16.to_le_bytes()); // color1
        // index bits all 0 → palette[0] = color0 = red
        let out = decode_to_rgba8(BitmapFormat::Dxt1, 4, 4, &block, crate::bitmap::p8::P8Palette::Halo2).unwrap();
        for i in 0..16 {
            assert_eq!(&out[i * 4..i * 4 + 4], &[0xFF, 0x00, 0x00, 0xFF]);
        }
    }

    /// BC4 block (DXT5A) with both endpoints = 0x80. TagTool splats
    /// the decoded value into all four channels (`ChannelMask::ALL`),
    /// so alpha matches the source value rather than being forced to
    /// 0xFF — match that.
    #[test]
    fn bc4_dxt5a_replicates_to_all_four() {
        let mut block = [0u8; 8];
        block[0] = 0x80;
        block[1] = 0x80;
        let out = decode_to_rgba8(BitmapFormat::Dxt5a, 4, 4, &block, crate::bitmap::p8::P8Palette::Halo2).unwrap();
        for i in 0..16 {
            assert_eq!(&out[i * 4..i * 4 + 4], &[0x80, 0x80, 0x80, 0x80]);
        }
    }

    /// `Dxt5aMono` splats the decoded value into RGB and is opaque.
    #[test]
    fn bc4_dxt5a_mono_is_grey_and_opaque() {
        let mut block = [0u8; 8];
        block[0] = 0x60;
        block[1] = 0x60;
        let out = decode_to_rgba8(BitmapFormat::Dxt5aMono, 2, 2, &block, crate::bitmap::p8::P8Palette::Halo2).unwrap();
        for i in 0..4 {
            assert_eq!(&out[i * 4..i * 4 + 4], &[0x60, 0x60, 0x60, 0xFF]);
        }
    }

    /// `Dxt5aAlpha` splats the decoded value into alpha only.
    #[test]
    fn bc4_dxt5a_alpha_only() {
        let mut block = [0u8; 8];
        block[0] = 0xA0;
        block[1] = 0xA0;
        let out = decode_to_rgba8(BitmapFormat::Dxt5aAlpha, 2, 2, &block, crate::bitmap::p8::P8Palette::Halo2).unwrap();
        for i in 0..4 {
            assert_eq!(&out[i * 4..i * 4 + 4], &[0x00, 0x00, 0x00, 0xA0]);
        }
    }

    /// `Dxt3a` block where every nibble = 0xF expands to `0xF * 17`
    /// = 0xFF replicated to all four channels.
    #[test]
    fn dxt3a_all_max_nibbles() {
        let block = [0xFFu8; 8];
        let out = decode_to_rgba8(BitmapFormat::Dxt3a, 4, 4, &block, crate::bitmap::p8::P8Palette::Halo2).unwrap();
        for i in 0..16 {
            assert_eq!(&out[i * 4..i * 4 + 4], &[0xFF, 0xFF, 0xFF, 0xFF]);
        }
    }

    /// `Dxt3a1111` decomposes each 4-bit value into 4 binary
    /// channels, bit 3 first. With nibble `0b1010`, bits 3 and 1 are
    /// set, so (R=255, G=0, B=255, A=0).
    #[test]
    fn dxt3a_1111_unpacks_to_four_binary_channels() {
        let block = [0xAA, 0xAA, 0xAA, 0xAA, 0xAA, 0xAA, 0xAA, 0xAA];
        let out = decode_to_rgba8(BitmapFormat::Dxt3a1111, 2, 2, &block, crate::bitmap::p8::P8Palette::Halo2).unwrap();
        for i in 0..4 {
            assert_eq!(&out[i * 4..i * 4 + 4], &[0xFF, 0x00, 0xFF, 0x00]);
        }
    }

    /// The `dxt3a_1111` channel order is red from the high bit down to
    /// alpha in the low bit, as Xenos' loader reads it; nibbles whose red
    /// and blue bits differ show a swap that a symmetric nibble hides.
    #[test]
    fn dxt3a_1111_puts_the_high_bit_in_red_and_the_low_bit_in_alpha() {
        // Texel 0 nibble 0b0001, texel 1 nibble 0b1000, texel 2 0b0100, texel 3 0b0010.
        let block = [0x81, 0x24, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00];
        let out = decode_to_rgba8(BitmapFormat::Dxt3a1111, 4, 4, &block, crate::bitmap::p8::P8Palette::Halo2).unwrap();
        assert_eq!(&out[0..4], &rgba(0, 0, 0, 255));
        assert_eq!(&out[4..8], &rgba(255, 0, 0, 0));
        assert_eq!(&out[8..12], &rgba(0, 255, 0, 0));
        assert_eq!(&out[12..16], &rgba(0, 0, 255, 0));
    }

    /// Every `dxt3a` texel gets its own nibble, the low nibble of each
    /// byte first, so a reversed nibble order or a wrong shift shows.
    #[test]
    fn dxt3a_reads_each_texel_from_its_own_nibble_low_first() {
        // Texel t holds nibble t: bytes 0x10, 0x32, 0x54, ...
        let block = [0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE];
        let out = decode_to_rgba8(BitmapFormat::Dxt3aAlpha, 4, 4, &block, crate::bitmap::p8::P8Palette::Halo2).unwrap();
        for t in 0..16u8 {
            let i = t as usize * 4;
            assert_eq!(&out[i..i + 4], &rgba(0, 0, 0, t * 17), "texel {t}");
        }
    }

    /// A BC4 sub-block with `a0 > a1` and every index used, so both the
    /// 3-bit index walk and the eight-value palette run. The palette is
    /// D3D's rounded mean (as `bcdec_rs` gives it), not a truncated one:
    /// entry 2 of 255..0 is 219, where `1530 / 7` truncates to 218.
    #[test]
    fn bc4_palette_rounds_like_d3d_across_every_index() {
        // Texel t uses index t % 8.
        let block = [255, 0, 0x88, 0xC6, 0xFA, 0x88, 0xC6, 0xFA];
        let palette = [255u8, 0, 219, 182, 146, 109, 73, 36];
        let out = decode_to_rgba8(BitmapFormat::Dxt5a, 4, 4, &block, crate::bitmap::p8::P8Palette::Halo2).unwrap();
        for t in 0..16 {
            let v = palette[t % 8];
            assert_eq!(&out[t * 4..t * 4 + 4], &rgba(v, v, v, v), "texel {t}");
        }

        // `a0 <= a1` takes the six-value branch with 0 and 255 at the end.
        let block = [0, 255, 0x88, 0xC6, 0xFA, 0x88, 0xC6, 0xFA];
        let palette = [0u8, 255, 51, 102, 153, 204, 0, 255];
        let out = decode_to_rgba8(BitmapFormat::Dxt5aMono, 4, 4, &block, crate::bitmap::p8::P8Palette::Halo2).unwrap();
        for t in 0..16 {
            let v = palette[t % 8];
            assert_eq!(&out[t * 4..t * 4 + 4], &rgba(v, v, v, 255), "texel {t}");
        }
    }

    /// `dxn_mono_alpha`'s two sub-blocks decode alike, the first to the
    /// grey channels and the second to alpha, each with its own indices.
    #[test]
    fn dxn_mono_alpha_routes_each_sub_block_through_its_own_indices() {
        let mut block = [0u8; 16];
        // Luminance: texel t uses index t % 8; alpha: index 7 - t % 8.
        block[0..8].copy_from_slice(&[255, 0, 0x88, 0xC6, 0xFA, 0x88, 0xC6, 0xFA]);
        block[8..16].copy_from_slice(&[255, 0, 0x77, 0x39, 0x05, 0x77, 0x39, 0x05]);
        let palette = [255u8, 0, 219, 182, 146, 109, 73, 36];
        let out = decode_to_rgba8(BitmapFormat::DxnMonoAlpha, 4, 4, &block, crate::bitmap::p8::P8Palette::Halo2).unwrap();
        for t in 0..16 {
            let l = palette[t % 8];
            let a = palette[7 - t % 8];
            assert_eq!(&out[t * 4..t * 4 + 4], &rgba(l, l, l, a), "texel {t}");
        }
    }

    /// `dxt5_red/green/blue` decode the block's first (BC4) half into the
    /// one channel they name and ignore the colour half.
    #[test]
    fn dxt5_single_channel_formats_route_the_alpha_half_to_their_channel() {
        let mut block = [0u8; 16];
        block[0..8].copy_from_slice(&[255, 0, 0x88, 0xC6, 0xFA, 0x88, 0xC6, 0xFA]);
        // A colour half that would decode to something visible if read.
        block[8..10].copy_from_slice(&0xFFFFu16.to_le_bytes());
        let palette = [255u8, 0, 219, 182, 146, 109, 73, 36];
        for (format, channel) in [
            (BitmapFormat::Dxt5Red, 0),
            (BitmapFormat::Dxt5Green, 1),
            (BitmapFormat::Dxt5Blue, 2),
        ] {
            let out = decode_to_rgba8(format, 4, 4, &block, crate::bitmap::p8::P8Palette::Halo2).unwrap();
            for t in 0..16 {
                let mut want = [0u8, 0, 0, 255];
                want[channel] = palette[t % 8];
                assert_eq!(&out[t * 4..t * 4 + 4], &want, "{format:?} texel {t}");
            }
        }
    }

    /// `ctx1` with distinct endpoints and one texel of each palette entry:
    /// red is each endpoint's second byte and green its first, and the
    /// 2-bit index picks the entry, so swapping the bytes or ignoring the
    /// index fails.
    #[test]
    fn ctx1_picks_each_palette_entry_with_red_from_the_second_byte() {
        // Endpoint 0 = (R 0xF0, G 0x10), endpoint 1 = (R 0x10, G 0xF0);
        // the first four texels use indices 0, 1, 2, 3.
        let block = [0x10, 0xF0, 0xF0, 0x10, 0xE4, 0x00, 0x00, 0x00];
        let out = decode_to_rgba8(BitmapFormat::Ctx1, 4, 4, &block, crate::bitmap::p8::P8Palette::Halo2).unwrap();
        let palette = [(0xF0u8, 0x10u8), (0x10, 0xF0), (165, 90), (90, 165)];
        for (t, (r, g)) in palette.into_iter().enumerate() {
            assert_eq!(&out[t * 4..t * 4 + 4], &rgba(r, g, calculate_normal_z(r, g), 0xFF), "texel {t}");
        }
    }

    /// Every channel of the uncompressed two- and four-channel formats
    /// carries a different value, so a swapped channel or a wrong shift
    /// shows.
    #[test]
    fn uncompressed_formats_keep_every_channel_apart() {
        let decode = |format, bytes: &[u8]| {
            decode_to_rgba8(format, 1, 1, bytes, crate::bitmap::p8::P8Palette::Halo2).unwrap()
        };
        // a1r5g5b5 0x4104: A 0, R 16, G 8, B 4, each 5-bit value bit-replicated.
        assert_eq!(decode(BitmapFormat::A1r5g5b5, &[0x04, 0x41]), rgba(132, 66, 33, 0));
        // l16 keeps its high byte.
        assert_eq!(decode(BitmapFormat::L16, &[0x34, 0x12]), rgba(0x12, 0x12, 0x12, 255));
        // 16f_mono 0.5 replicated; 16f_red 1.0 in red alone.
        let half = clamp_unit_to_u8(0.5);
        assert_eq!(decode(BitmapFormat::F16Mono, &0x3800u16.to_le_bytes()), rgba(half, half, half, 255));
        assert_eq!(decode(BitmapFormat::F16Red, &0x3C00u16.to_le_bytes()), rgba(clamp_unit_to_u8(1.0), 0, 0, 255));
        // a2r10g10b10: A 2, R 0x3FC, G 0x100, B 0x004, each to its top 8 bits.
        let word: u32 = (2 << 30) | (0x3FC << 20) | (0x100 << 10) | 0x004;
        assert_eq!(decode(BitmapFormat::A2r10g10b10, &word.to_le_bytes()), rgba(0xFF, 0x40, 0x01, 170));
        // r16g16: red is the first u16, green the second, high bytes kept.
        assert_eq!(decode(BitmapFormat::R16g16, &[0x00, 0x12, 0x00, 0xAB]), rgba(0x12, 0xAB, 0, 255));
    }

    /// `R5g6b5` 0xF800 = pure red (R=31, G=0, B=0) → (0xFF, 0, 0, 255).
    #[test]
    fn r5g6b5_pure_red() {
        let bytes = [0x00, 0xF8]; // LE u16 = 0xF800
        let out = decode_to_rgba8(BitmapFormat::R5g6b5, 1, 1, &bytes, crate::bitmap::p8::P8Palette::Halo2).unwrap();
        assert_eq!(&out, &[0xFF, 0x00, 0x00, 0xFF]);
    }

    /// `A1r5g5b5` 0x8000 = (A=1, R=0, G=0, B=0) → (0, 0, 0, 255).
    #[test]
    fn a1r5g5b5_alpha_only() {
        let bytes = [0x00, 0x80]; // LE u16 = 0x8000
        let out = decode_to_rgba8(BitmapFormat::A1r5g5b5, 1, 1, &bytes, crate::bitmap::p8::P8Palette::Halo2).unwrap();
        assert_eq!(&out, &[0x00, 0x00, 0x00, 0xFF]);
    }

    /// `Ctx1` with both endpoints set to mid-range (R=128, G=128)
    /// decodes to a uniform `(128, 128, 128, 255)` after Z-recovery
    /// (X=Y=0 → Z=1 → byte 0xFF... but only matters if endpoints
    /// differ; for equal endpoints the index field is irrelevant).
    #[test]
    fn ctx1_uniform_mid_range_endpoints() {
        // Endpoint0: bytes[0]=G=0x80, bytes[1]=R=0x80
        // Endpoint1: bytes[2]=G=0x80, bytes[3]=R=0x80
        // Indices: any value (all 4 endpoints decode to same color)
        let block = [0x80, 0x80, 0x80, 0x80, 0x00, 0x00, 0x00, 0x00];
        let out = decode_to_rgba8(BitmapFormat::Ctx1, 2, 2, &block, crate::bitmap::p8::P8Palette::Halo2).unwrap();
        let z = calculate_normal_z(0x80, 0x80);
        for i in 0..4 {
            assert_eq!(&out[i * 4..i * 4 + 4], &[0x80, 0x80, z, 0xFF]);
        }
    }

    /// Unsigned BC5 (`dxn`, the X360 spelling) with red sub-block =
    /// 0x40 and green sub-block = 0xC0. The two channels pass through
    /// untouched and Z is derived from them.
    #[test]
    fn bc5_dxn_two_channel_with_reconstructed_z() {
        let mut block = [0u8; 16];
        // Red sub-block: both endpoints = 0x40
        block[0] = 0x40;
        block[1] = 0x40;
        // Green sub-block: both endpoints = 0xC0
        block[8] = 0xC0;
        block[9] = 0xC0;
        let out = decode_to_rgba8(BitmapFormat::Dxn, 4, 4, &block, crate::bitmap::p8::P8Palette::Halo2).unwrap();
        let z = calculate_normal_z(0x40, 0xC0);
        for i in 0..16 {
            assert_eq!(&out[i * 4..i * 4 + 4], &[0x40, 0xC0, z, 0xFF]);
        }
    }

    /// The bug this variant exists for: PC/MCC `dxn` endpoints are
    /// signed, so a flat normal is stored as 0x00, not 0x80. Read as
    /// unsigned it decodes to black with a dead blue channel; read as
    /// signed it is the neutral normal `(128, 128, 255)`.
    #[test]
    fn bc5_dxn_snorm_flat_normal_points_out_of_the_surface() {
        // Both sub-blocks: endpoints = 0 (signed zero).
        let block = [0u8; 16];
        let out = decode_to_rgba8(BitmapFormat::DxnSnorm, 4, 4, &block, crate::bitmap::p8::P8Palette::Halo2).unwrap();
        for i in 0..16 {
            assert_eq!(&out[i * 4..i * 4 + 4], &[128, 128, 255, 0xFF]);
        }

        // The same bytes read as unsigned are what the old decoder
        // produced — kept here so the two can't silently converge.
        let out = decode_to_rgba8(BitmapFormat::Dxn, 4, 4, &block, crate::bitmap::p8::P8Palette::Halo2).unwrap();
        assert_eq!(&out[0..2], &[0, 0]);
    }

    /// Signed endpoints span `-127..=127`, which biases to `1..=255`
    /// with 128 at zero. Guards the `as i8` round-trip in `bias_signed`.
    #[test]
    fn bc5_dxn_snorm_maps_the_full_signed_range() {
        let mut block = [0u8; 16];
        // Red sub-block: both endpoints = -127 (0x81).
        block[0] = 0x81;
        block[1] = 0x81;
        // Green sub-block: both endpoints = +127 (0x7F).
        block[8] = 0x7F;
        block[9] = 0x7F;
        let out = decode_to_rgba8(BitmapFormat::DxnSnorm, 4, 4, &block, crate::bitmap::p8::P8Palette::Halo2).unwrap();
        for i in 0..16 {
            // x ≈ -1 and y ≈ +1 overshoots the unit circle, so the
            // clamp in `calculate_normal_z` pins z to 0 → 128.
            assert_eq!(&out[i * 4..i * 4 + 4], &[1, 255, 128, 0xFF]);
        }
    }

    /// `dxn_mono_alpha` block with luminance=0xA0, alpha=0x60.
    /// Expect (0xA0, 0xA0, 0xA0, 0x60).
    #[test]
    fn dxn_mono_alpha_lum_in_rgb_alpha_in_alpha() {
        let mut block = [0u8; 16];
        // Red sub-block (luminance) endpoints
        block[0] = 0xA0;
        block[1] = 0xA0;
        // Green sub-block (alpha) endpoints
        block[8] = 0x60;
        block[9] = 0x60;
        let out = decode_to_rgba8(BitmapFormat::DxnMonoAlpha, 4, 4, &block, crate::bitmap::p8::P8Palette::Halo2).unwrap();
        for i in 0..16 {
            assert_eq!(&out[i * 4..i * 4 + 4], &[0xA0, 0xA0, 0xA0, 0x60]);
        }
    }

    /// P8 / P8-bump are palettized; Halo 1 and Halo 2 use different palettes.
    /// decode outputs `[R,G,B,A]`.
    #[test]
    fn p8_bump_palette_lookup() {
        use crate::bitmap::p8::P8Palette;
        // Halo 2 spiral palette: index 0 near-flat, index 10 the exact flat normal.
        let h2 = decode_to_rgba8(BitmapFormat::P8Bump, 2, 1, &[0x00, 0x0A], P8Palette::Halo2).unwrap();
        assert_eq!(&h2[0..4], &rgba(0x7E, 0x7E, 0xFF, 0xFF)); // index 0
        assert_eq!(&h2[4..8], &rgba(0x80, 0x80, 0xFF, 0xFF)); // index 10, flat
        // Halo 1 (CE) palette differs: index 0 is steeply tilted, flat at index 124.
        let h1 = decode_to_rgba8(BitmapFormat::P8Bump, 2, 1, &[0x00, 0x7C], P8Palette::Halo1).unwrap();
        assert_eq!(&h1[0..4], &rgba(0x7A, 0x19, 0xCC, 0xFF)); // index 0
        assert_eq!(&h1[4..8], &rgba(0x80, 0x80, 0xFF, 0xFF)); // index 124, flat
    }

    /// A BC7 mode-6 block: one subset, 7-bit RGBA endpoints plus a p-bit
    /// each, 4-bit indices (3 for the anchor pixel 0). The two colours are
    /// `(20, 40, 60, 254)` and opaque white; index 0 picks one endpoint
    /// exactly and index 15 (weight 64) the other, so every pixel's value
    /// is known without re-deriving the interpolation. The anchor's index
    /// has an implicit 0 top bit, so when pixel 0 is white the endpoints
    /// swap — which is what a real encoder does too.
    fn bc7_mode6_block(low_pixels: &[usize]) -> [u8; 16] {
        let mut bits = 0u128;
        let mut at = 0u32;
        let mut put = |value: u128, width: u32| {
            bits |= value << at;
            at += width;
        };
        // (7-bit value, p-bit) per channel: `(v << 1) | p` is the colour.
        let low = [(10, 0), (20, 0), (30, 0), (127, 0)];
        let white = [(127, 1); 4];
        let swap = !low_pixels.contains(&0);
        let (e0, e1) = if swap { (white, low) } else { (low, white) };
        put(1 << 6, 7); // mode 6
        for channel in 0..4 {
            put(e0[channel].0, 7);
            put(e1[channel].0, 7);
        }
        put(e0[0].1, 1);
        put(e1[0].1, 1);
        for pixel in 0..16 {
            let is_low = low_pixels.contains(&pixel);
            let index = if is_low != swap { 0 } else { 15 };
            put(index, if pixel == 0 { 3 } else { 4 });
        }
        assert_eq!(at, 128);
        bits.to_le_bytes()
    }

    #[test]
    fn bc7_decodes_endpoints_to_the_right_pixels() {
        let low = rgba(20, 40, 60, 254);
        let white = rgba(255, 255, 255, 255);
        // Two blocks side by side: the left one has endpoint 0 at pixels 0
        // and 6, the right one only at pixel 15. Catches a decoder that
        // ignores indices, and a blit that drops blocks in the wrong place.
        let mut input = Vec::new();
        input.extend_from_slice(&bc7_mode6_block(&[0, 6]));
        input.extend_from_slice(&bc7_mode6_block(&[15]));
        let out = decode_to_rgba8(BitmapFormat::Bc7, 8, 4, &input, crate::bitmap::p8::P8Palette::Halo2).unwrap();
        let at = |x: usize, y: usize| -> [u8; 4] { out[(y * 8 + x) * 4..][..4].try_into().unwrap() };
        assert_eq!(at(0, 0), low);
        assert_eq!(at(2, 1), low); // pixel 6 of the left block
        assert_eq!(at(7, 3), low); // pixel 15 of the right block
        assert_eq!(at(1, 0), white);
        assert_eq!(at(4, 0), white); // pixel 0 of the right block
        assert_eq!(at(3, 3), white);
        let lows = out.as_chunks::<4>().0.iter().filter(|p| **p == low).count();
        assert_eq!(lows, 3);

        // The single-pixel sampler agrees with the full decode.
        assert_eq!(decode_pixel_at(BitmapFormat::Bc7, 8, 4, &input, 0, 7, 3), Some(low));
        assert_eq!(decode_pixel_at(BitmapFormat::Bc7, 8, 4, &input, 0, 6, 3), Some(white));
    }

    /// Sub-4-pixel mip (1×1) for a BC format: input is still one
    /// 4×4 block, output should hold one valid pixel.
    #[test]
    fn bc1_1x1_mip_single_pixel_decodes() {
        let mut block = [0u8; 8];
        block[0..2].copy_from_slice(&0x07E0u16.to_le_bytes()); // R5G6B5 green
        block[2..4].copy_from_slice(&0x07E0u16.to_le_bytes());
        let out = decode_to_rgba8(BitmapFormat::Dxt1, 1, 1, &block, crate::bitmap::p8::P8Palette::Halo2).unwrap();
        assert_eq!(out.len(), 4);
        assert_eq!(&out, &[0x00, 0xFF, 0x00, 0xFF]);
    }
}

#[cfg(test)]
mod truncation_tests {
    use super::*;
    use crate::bitmap::p8::P8Palette;

    /// Every format the schema names, plus the SNORM `dxn` only the reader
    /// resolves.
    fn every_format() -> Vec<BitmapFormat> {
        let names = [
            "a8", "y8", "ay8", "a8y8", "r8", "unused2", "r5g6b5", "unused3", "a1r5g5b5", "a4r4g4b4",
            "x8r8g8b8", "a8r8g8b8", "unused4", "dxt5nm", "dxt1", "dxt3", "dxt5", "a4r4g4b4 font",
            "unused7", "unused8", "software rgbfp32", "unused9", "v8u8", "g8b8", "abgrfp32",
            "abgrfp16", "16f_mono", "16f_red", "q8w8v8u8", "a2r10g10b10", "a16b16g16r16", "v16u16",
            "l16", "r16g16", "signedr16g16b16a16", "dxt3a", "dxt5a", "dxt3a_1111", "dxn", "ctx1",
            "dxt3a_alpha", "dxt3a_mono", "dxt5a_alpha", "dxt5a_mono", "dxn_mono_alpha", "dxt5_red",
            "dxt5_green", "dxt5_blue", "depth 24", "p8", "p8-bump", "bc7",
        ];
        let mut formats: Vec<_> = names.iter().map(|name| BitmapFormat::from_schema_name(name).unwrap()).collect();
        formats.push(BitmapFormat::DxnSnorm);
        formats
    }

    fn noise(length: usize) -> Vec<u8> {
        (0..length).map(|i| (i.wrapping_mul(131) ^ (i >> 3)) as u8).collect()
    }

    /// A level of every format, at a size that is not a whole number of
    /// blocks, decodes whole to `width * height` texels; cut short at any
    /// length, it is out of bounds rather than a panic.
    #[test]
    fn a_level_of_every_format_cut_at_any_length_is_out_of_bounds() {
        let (width, height) = (6, 5);
        for format in every_format() {
            let need = format.level_bytes(width, height) as usize;
            let input = noise(need);
            match decode_to_rgba8(format, width, height, &input, P8Palette::Halo2) {
                Ok(rgba) => assert_eq!(rgba.len(), (width * height * 4) as usize, "{format:?}"),
                Err(error) => assert!(matches!(error, BitmapError::FormatNotSupported(_)), "{format:?}: {error}"),
            }
            for length in 0..need {
                let outcome = decode_to_rgba8(format, width, height, &input[..length], P8Palette::Halo2);
                assert!(
                    matches!(outcome, Err(BitmapError::PixelSliceOutOfBounds { .. })),
                    "{format:?} cut at {length}: {:?}",
                    outcome.map(|rgba| rgba.len())
                );
            }
        }
    }

    /// A pixel is read only from a mip chain that holds its whole level: cut
    /// anywhere inside the level, the read is `None`, not a panic.
    #[test]
    fn a_pixel_read_from_a_chain_cut_at_any_length_is_none() {
        use BitmapFormat::*;
        let (width, height) = (8, 8);
        for format in [Dxt1, Dxt3, Dxt5, Bc7, A8r8g8b8, X8r8g8b8] {
            let chain = noise(format.surface_bytes(width, height, 3) as usize);
            let level_end = |mip| (0..=mip).map(|m| format.level_bytes(width >> m, height >> m) as usize).sum::<usize>();
            for mip in 0..3 {
                let (x, y) = ((width >> mip) - 1, (height >> mip) - 1);
                assert!(decode_pixel_at(format, width, height, &chain, mip, x, y).is_some(), "{format:?} mip {mip}");
                for length in 0..level_end(mip) {
                    assert!(
                        decode_pixel_at(format, width, height, &chain[..length], mip, x, y).is_none(),
                        "{format:?} mip {mip} cut at {length}"
                    );
                }
            }
        }
    }
}
