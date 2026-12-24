//! Packed vectors and colours the games store (Ares `math/unit_vector_quantization`).

/// `UDec4N` (H4 fmt 19) — 4-byte packed, 10/10/10 unsigned for XYZ
/// (/ 1023) and 2 bits unsigned for W (/ 3).
pub fn unpack_udec4n(v: u32) -> [f32; 4] {
    [
        (v  & 0x3FF) as f32 / 1023.0,
        ((v >> 10) & 0x3FF) as f32 / 1023.0,
        ((v >> 20) & 0x3FF) as f32 / 1023.0,
        ((v >> 30) & 0x3)   as f32 / 3.0,
    ]
}

/// `DHEN3N` (H4 fmt 14) — 4-byte packed, **signed** 10/11/11 in 2's
/// complement, divisors 511 / 1023 / 1023. Output in `[-1, +1]`.
pub fn unpack_dhen3n(v: u32) -> [f32; 3] {
    let xi = ((v << 22) as i32) >> 22; // bits  0..9  → signed 10
    let yi = ((v << 11) as i32) >> 21; // bits 10..20 → signed 11
    let zi = (v as i32) >> 21;         // bits 21..31 → signed 11
    [xi as f32 / 511.0, yi as f32 / 1023.0, zi as f32 / 1023.0]
}

/// `DEC3N` (H4 fmt 17) — 4-byte packed, **signed** 10/10/10 in 2's
/// complement (high 2 bits typically reserved / tangent sign).
/// Divisor 511 for all three components. Output in `[-1, +1]`.
pub fn unpack_dec3n(v: u32) -> [f32; 3] {
    let xi = ((v << 22) as i32) >> 22;  // bits  0..9  signed 10
    let yi = ((v << 12) as i32) >> 22;  // bits 10..19 signed 10
    let zi = ((v << 2)  as i32) >> 22;  // bits 20..29 signed 10
    [xi as f32 / 511.0, yi as f32 / 511.0, zi as f32 / 511.0]
}

/// HLSL `PackDec3N`: each of x, y, z clamped to −1..1, × 511, truncated,
/// ten bits each from bit 0 (Halo 4's GPU particle state).
pub fn pack_dec3n(x: f32, y: f32, z: f32) -> u32 {
    let signed = |value: f32| ((value.clamp(-1.0, 1.0) * 511.0) as i32 as u32) & 0x3FF;
    signed(x) | (signed(y) << 10) | (signed(z) << 20)
}

/// UHenD3N (M `0x140410840`): each of x, y, z clamped to [0, 1]; x and y
/// × 2047, z × 1023, truncated; `x | y << 11 | z << 22`.
pub fn pack_uhend3n(v: [f32; 3]) -> u32 {
    let c = |x: f32| x.clamp(0.0, 1.0);
    let x = (c(v[0]) * 2047.0) as i32 as u32 & 0x7FF;
    let y = (c(v[1]) * 2047.0) as i32 as u32 & 0x7FF;
    let z = (c(v[2]) * 1023.0) as i32 as u32;
    x | ((z << 11 | y) << 11)
}

/// What the shader decodes from UHenD3N.
pub fn unpack_uhend3n(d: u32) -> [f32; 3] {
    [(d & 0x7FF) as f32 / 2047.0, ((d >> 11) & 0x7FF) as f32 / 2047.0, ((d >> 22) & 0x3FF) as f32 / 1023.0]
}


#[cfg(test)]
mod tests {
    use super::*;

    /// UHenD3N's bit layout and clamp, as the tool's decorator build packs it
    /// (M `0x140410840`): x in the low 11 bits, y the next 11, z the high 10.
    /// A round trip alone could not see a layout changed on both sides.
    #[test]
    fn positions_pack_as_eleven_eleven_ten() {
        assert_eq!(pack_uhend3n([1.0, 0.0, 0.0]), 0x7FF);
        assert_eq!(pack_uhend3n([0.0, 1.0, 0.0]), 0x7FF << 11);
        assert_eq!(pack_uhend3n([0.0, 0.0, 1.0]), 0x3FF << 22);
        assert_eq!(pack_uhend3n([1.0, 0.0, 1.0]), 0x7FF | (0x3FF << 22));
        // Truncated, not rounded: 0.5 · 2047 = 1023.5 gives 1023.
        assert_eq!(pack_uhend3n([0.5, 0.0, 0.0]), 1023);
        // Out of range clamps to 0..1.
        assert_eq!(pack_uhend3n([-1.0, 2.0, 0.0]), 0x7FF << 11);
        let back = unpack_uhend3n(pack_uhend3n([0.25, 0.5, 0.75]));
        assert!((back[0] - 0.25).abs() < 1.0 / 2047.0, "{back:?}");
        assert!((back[1] - 0.5).abs() < 1.0 / 2047.0, "{back:?}");
        assert!((back[2] - 0.75).abs() < 1.0 / 1023.0, "{back:?}");
    }
}
