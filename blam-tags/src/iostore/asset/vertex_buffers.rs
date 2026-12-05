//! The vertex-buffer decoding UE5's static and skeletal meshes share: the
//! packed tangent-basis normal and the half- or full-float UV that both
//! readers decode their vertices from.

use half::f16;

fn packed_component(b: u8) -> f32 {
    // Modern UE stores the SNORM bit pattern; rebias the sign bit before
    // unpacking it as UNORM (RenderingObjectVersion::IncreaseNormalPrecision).
    ((b ^ 0x80) as f32 / 127.5) - 1.0
}

/// Vertex `v`'s normal (tangent Z) from a static or skeletal mesh's tangent
/// buffer of `elem`-byte entries, or `None` when the entry is not inside it.
///
/// Shared by both mesh readers. The entry is bounds-checked rather than
/// indexed: the buffer is found by a heuristic anchor, and a false one must be
/// an error the caller can retry past, not a panic.
pub(super) fn decode_normal(tan: &[u8], v: usize, elem: usize, high: bool) -> Option<[f32; 3]> {
    let base = v.checked_mul(elem)?;
    if high {
        // FPackedRGBA16N: TangentX(8) + TangentZ(8), each 4×u16 → [-1,1].
        let z = tan.get(base.checked_add(8)?..base.checked_add(14)?)?;
        let c = |o: usize| ((u16::from_le_bytes([z[o], z[o + 1]]) ^ 0x8000) as f32 / 32767.5) - 1.0;
        Some(normalize([c(0), c(2), c(4)]))
    } else {
        // FPackedNormal: TangentX(4) + TangentZ(4), each 4×u8.
        let z = tan.get(base.checked_add(4)?..base.checked_add(7)?)?;
        Some(normalize([packed_component(z[0]), packed_component(z[1]), packed_component(z[2])]))
    }
}

/// UV `item` from a buffer of `elem`-byte entries (4: two halves, otherwise
/// two floats), or `None` when the entry is not inside it.
pub(super) fn decode_uv(uv: &[u8], item: usize, elem: usize) -> Option<[f32; 2]> {
    let base = item.checked_mul(elem)?;
    if elem == 4 {
        let b = uv.get(base..base.checked_add(4)?)?;
        Some([f16::from_le_bytes([b[0], b[1]]).to_f32(), f16::from_le_bytes([b[2], b[3]]).to_f32()])
    } else {
        let b = uv.get(base..base.checked_add(8)?)?;
        Some([
            f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            f32::from_le_bytes([b[4], b[5], b[6], b[7]]),
        ])
    }
}

fn normalize(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-6 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}
