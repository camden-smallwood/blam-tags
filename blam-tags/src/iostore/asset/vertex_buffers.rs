//! What UE5's static and skeletal mesh readers share: the checked reader
//! both walk their render data with, the position and tangent/UV vertex
//! buffers both serialize the same way, and the packed tangent-basis normal
//! and half- or full-float UV their vertices decode from.

use anyhow::{anyhow, bail, Result};
use half::f16;

use crate::io::limits::count_within;
use crate::io::slice::{Cursor, OutOfBounds};
use crate::io::Endian;

/// A read position in a cooked mesh's render data, built on
/// [`Cursor`]: every read is checked, and its error names the mesh
/// kind (`what`) so a failure says which reader stopped.
pub(super) struct MeshReader<'a> {
    cursor: Cursor<'a>,
    what: &'static str,
}

impl<'a> MeshReader<'a> {
    /// A reader at `at` in `data` (render data is little-endian).
    pub(super) fn new(data: &'a [u8], at: usize, what: &'static str) -> Self {
        Self { cursor: Cursor::new(data, at, Endian::Le), what }
    }

    /// Where the next read starts.
    pub(super) fn position(&self) -> usize {
        self.cursor.position()
    }

    fn truncated(&self, error: OutOfBounds) -> anyhow::Error {
        anyhow!("{}: {error}", self.what)
    }

    pub(super) fn take(&mut self, size: usize) -> Result<&'a [u8]> {
        self.cursor.take(size).map_err(|e| self.truncated(e))
    }

    /// `count` elements of `elem` bytes each, with the product checked.
    pub(super) fn take_n(&mut self, count: usize, elem: usize) -> Result<&'a [u8]> {
        self.cursor.take_table(count, elem).map_err(|e| self.truncated(e))
    }

    pub(super) fn skip(&mut self, size: usize) -> Result<()> {
        self.cursor.skip(size).map_err(|e| self.truncated(e))
    }

    pub(super) fn u8(&mut self) -> Result<u8> {
        self.cursor.u8().map_err(|e| self.truncated(e))
    }

    pub(super) fn i16(&mut self) -> Result<i16> {
        self.cursor.i16().map_err(|e| self.truncated(e))
    }

    pub(super) fn u16(&mut self) -> Result<u16> {
        self.cursor.u16().map_err(|e| self.truncated(e))
    }

    pub(super) fn i32(&mut self) -> Result<i32> {
        self.cursor.i32().map_err(|e| self.truncated(e))
    }

    pub(super) fn u32(&mut self) -> Result<u32> {
        self.cursor.u32().map_err(|e| self.truncated(e))
    }

    pub(super) fn f32(&mut self) -> Result<f32> {
        self.cursor.f32().map_err(|e| self.truncated(e))
    }

    pub(super) fn f64(&mut self) -> Result<f64> {
        self.cursor.f64().map_err(|e| self.truncated(e))
    }

    /// `FArchive` serializes `bool` as `int32`.
    pub(super) fn boolean(&mut self) -> Result<bool> {
        Ok(self.i32()? != 0)
    }

    /// A count word, refused when negative. The counts come from package
    /// data, so a misread one must be an error, not a cast to a huge `usize`
    /// that a reservation aborts on or a multiply wraps.
    pub(super) fn count(&mut self, what: &str) -> Result<usize> {
        let n = self.i32()?;
        usize::try_from(n).map_err(|_| anyhow!("{}: {what} is negative ({n})", self.what))
    }

    /// Whether `count` elements of at least `elem` bytes could still follow:
    /// the bound a reservation is checked against before it is made.
    pub(super) fn fits(&self, count: usize, elem: usize) -> Result<()> {
        let left = self.cursor.remaining();
        let count = i64::try_from(count).unwrap_or(i64::MAX);
        count_within(count, elem, left)
            .map(drop)
            .map_err(|_| anyhow!("{}: {count} elements of {elem} bytes do not fit the {left} left", self.what))
    }

    /// The `i32` `offset` bytes ahead, without moving.
    pub(super) fn peek_i32(&self, offset: usize) -> Option<i32> {
        self.cursor.peek_i32(offset).ok()
    }
}

/// An `FPositionVertexBuffer`: `Stride`, `NumVertices`, then a bulk array of
/// 12-byte XYZ floats (`[ElementSize=12][Num][data]`).
///
/// The array is taken whole before it is decoded, so a misanchored count is
/// refused by the bytes that are there rather than reserved for.
pub(super) fn read_position_buffer(r: &mut MeshReader) -> Result<Vec<[f32; 3]>> {
    let _stride = r.i32()?;
    let _num_vertices = r.i32()?;
    let elem = r.count("position element size")?;
    let count = r.count("position count")?;
    if elem != 12 {
        bail!("{}: position element size {elem} != 12", r.what);
    }
    Ok(r.take_n(count, 12)?
        .as_chunks::<12>()
        .0
        .iter()
        .map(|p| {
            [
                f32::from_le_bytes([p[0], p[1], p[2], p[3]]),
                f32::from_le_bytes([p[4], p[5], p[6], p[7]]),
                f32::from_le_bytes([p[8], p[9], p[10], p[11]]),
            ]
        })
        .collect())
}

/// An `FStaticMeshVertexBuffer` (both mesh kinds serialize their tangents
/// and UVs through it): `FStripDataFlags`, `NumTexCoords`, `NumVertices`,
/// `bUseFullPrecisionUVs`, `bUseHighPrecisionTangentBasis`, then the tangent
/// and UV bulk arrays, each `[ElementSize][Num][data]`.
pub(super) struct TangentUvBuffer<'a> {
    pub num_uv: usize,
    pub high_tangent: bool,
    pub tan_elem: usize,
    pub tan_count: usize,
    pub tan_data: &'a [u8],
    pub uv_elem: usize,
    pub uv_count: usize,
    pub uv_data: &'a [u8],
}

impl<'a> TangentUvBuffer<'a> {
    pub(super) fn read(r: &mut MeshReader<'a>) -> Result<Self> {
        r.skip(2)?; // FStripDataFlags
        let num_uv = r.count("UV channel count")?;
        let _num_vertices = r.i32()?;
        let _full_uv = r.boolean()?;
        let high_tangent = r.boolean()?;
        let tan_elem = r.count("tangent element size")?;
        let tan_count = r.count("tangent count")?;
        let tan_data = r.take_n(tan_count, tan_elem)?;
        let uv_elem = r.count("UV element size")?;
        let uv_count = r.count("UV count")?;
        let uv_data = r.take_n(uv_count, uv_elem)?;
        Ok(Self { num_uv, high_tangent, tan_elem, tan_count, tan_data, uv_elem, uv_count, uv_data })
    }

    /// Vertex `v`'s normal, or `None` past the tangent array.
    pub(super) fn normal(&self, v: usize) -> Option<[f32; 3]> {
        decode_normal(self.tan_data, v, self.tan_elem, self.high_tangent)
    }

    /// UV entry `item`, or `None` past the UV array.
    pub(super) fn uv(&self, item: usize) -> Option<[f32; 2]> {
        decode_uv(self.uv_data, item, self.uv_elem)
    }
}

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
        let z = tan.get(base.checked_add(8)?..)?.first_chunk::<6>()?;
        let c = |lo: u8, hi: u8| ((u16::from_le_bytes([lo, hi]) ^ 0x8000) as f32 / 32767.5) - 1.0;
        Some(normalize([c(z[0], z[1]), c(z[2], z[3]), c(z[4], z[5])]))
    } else {
        // FPackedNormal: TangentX(4) + TangentZ(4), each 4×u8.
        let z = tan.get(base.checked_add(4)?..)?.first_chunk::<3>()?;
        Some(normalize([packed_component(z[0]), packed_component(z[1]), packed_component(z[2])]))
    }
}

/// UV `item` from a buffer of `elem`-byte entries (4: two halves, otherwise
/// two floats), or `None` when the entry is not inside it.
pub(super) fn decode_uv(uv: &[u8], item: usize, elem: usize) -> Option<[f32; 2]> {
    let base = item.checked_mul(elem)?;
    if elem == 4 {
        let b = uv.get(base..)?.first_chunk::<4>()?;
        Some([f16::from_le_bytes([b[0], b[1]]).to_f32(), f16::from_le_bytes([b[2], b[3]]).to_f32()])
    } else {
        let b = uv.get(base..)?.first_chunk::<8>()?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modern_packed_normals_rebase_the_signed_bit_pattern() {
        let low_positive_x = [0, 0, 0, 0, 0x7f, 0, 0, 0];
        let normal = decode_normal(&low_positive_x, 0, 8, false).unwrap();
        assert!(normal[0] > 0.999);
        assert!(normal[1].abs() < 0.01 && normal[2].abs() < 0.01);

        let mut high_positive_x = [0u8; 16];
        high_positive_x[8..10].copy_from_slice(&0x7fffu16.to_le_bytes());
        let normal = decode_normal(&high_positive_x, 0, 16, true).unwrap();
        assert!(normal[0] > 0.999);
        assert!(normal[1].abs() < 0.001 && normal[2].abs() < 0.001);

        let low_negative_x = [0, 0, 0, 0, 0x80, 0, 0, 0];
        assert!(decode_normal(&low_negative_x, 0, 8, false).unwrap()[0] < -0.999);
    }

    /// A vertex whose tangent or UV entry is not inside its buffer is a
    /// miss, not a slice past the end.
    #[test]
    fn a_vertex_past_its_buffers_decodes_to_none_not_a_panic() {
        let tangents = [0u8; 8];
        assert!(decode_normal(&tangents, 0, 8, false).is_some());
        assert!(decode_normal(&tangents, 1, 8, false).is_none());
        assert!(decode_normal(&tangents, 0, 4, false).is_some(), "the low path reads bytes 4..7");
        assert!(decode_normal(&tangents, 0, 8, true).is_none(), "the high path needs 14 bytes");
        assert!(decode_normal(&tangents, usize::MAX, 8, false).is_none());
        let uvs = [0u8; 8];
        assert!(decode_uv(&uvs, 1, 4).is_some());
        assert!(decode_uv(&uvs, 2, 4).is_none());
        assert!(decode_uv(&uvs, 1, 8).is_none());
    }
}
