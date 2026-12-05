//! Array and matrix readers and writers the tail models share.

use super::*;
use crate::io::Endian;
use crate::io::slice::{self, Cursor, OutOfBounds};

/// A `TArray` written with `BulkSerialize` whose element type is *known*, so it
/// decodes into values instead of a span.
///
/// The declared element size is kept as a field rather than re-derived on write.
/// It is real data in the stream, and an empty array still carries one — a
/// cooked component with no instances writes a size the model has to reproduce,
/// and deriving it from `items` would be guessing at a width nothing observed.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `TArray::BulkSerialize` (Array.h).
pub struct TypedBulkArray<T> {
    pub element_size: i32,
    pub items: Vec<T>,
}

impl<T> TypedBulkArray<T> {
    /// Read `count × element_size` bytes, decoding each element with `f` from
    /// a cursor over that element's bytes alone.
    ///
    /// `expect` is the element width the decoder produces. A mismatch is an
    /// error rather than a fallback: the stream is self-describing here, so a
    /// different width means the element is not what this model thinks it is,
    /// and decoding it anyway would silently produce wrong values.
    pub(super) fn read(
        r: &mut Reader,
        what: &str,
        expect: i32,
        f: impl Fn(&mut Cursor<'_>) -> Result<T, OutOfBounds>,
    ) -> Result<Self> {
        let at = r.o;
        let element_size = slice::i32_at(r.b, at, Endian::Le).unwrap_or(0);
        let count = read_bulk_array(r, what)?;
        if count > 0 && element_size != expect {
            bail!("{what} has {count} elements of {element_size} bytes, expected {expect}");
        }
        let start = at + 8;
        let size = element_size.max(0) as usize;
        let items = (0..count)
            .map(|i| {
                let element = slice::bytes(r.b, start + i * size, size)?;
                Ok(f(&mut Cursor::new(element, 0, Endian::Le))?)
            })
            .collect::<Result<Vec<T>>>()?;
        Ok(TypedBulkArray {
            element_size,
            items,
        })
    }

    pub(super) fn write(&self, ar: &mut impl Ar, f: impl Fn(&T) -> Vec<u8>) -> Result<()> {
        ar.i32(&mut self.element_size.to_owned())?;
        ar.i32(&mut (self.items.len() as i32))?;
        for it in &self.items {
            let mut b = f(it);
            if b.len() != self.element_size.max(0) as usize {
                bail!(
                    "element encoded to {} bytes but the array declares {}",
                    b.len(),
                    self.element_size
                );
            }
            let n = b.len();
            ar.raw(&mut b, n)?;
        }
        Ok(())
    }
}

/// `FInstancedStaticMeshInstanceData::Transform` — an `FMatrix`, which at UE5
/// large-world-coordinate precision is 16 `double`s, hence the 128-byte elements
/// every cooked component in the corpus declares.
pub type InstanceTransform = [f64; 16];

pub(super) fn read_matrix(c: &mut Cursor<'_>) -> Result<InstanceTransform, OutOfBounds> {
    let mut m = [0f64; 16];
    for s in &mut m {
        *s = c.f64()?;
    }
    Ok(m)
}

pub(super) fn write_matrix(m: &InstanceTransform) -> Vec<u8> {
    m.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A bulk managed array's declared element size must be the width its items
/// are encoded at, which is what the reader requires of the file.
pub(super) fn check_managed_width(element_size: i32, len: usize, expect: usize) -> Result<()> {
    if len > 0 && usize::try_from(element_size).ok() != Some(expect) {
        bail!("managed array declares {element_size}-byte elements but holds {expect}-byte items");
    }
    Ok(())
}

/// A `TArray<uint32>` written by the *default* `TArray` operator — a count and
/// then the elements, with no element size. Distinct from [`BulkArray`], which
/// is what `BulkSerialize` writes.
pub(super) fn read_u32_array(r: &mut Reader, what: &str) -> Result<Vec<u32>> {
    let n = {
        let n = r.i32()?;
        super::super::limits::bounded(n, MAX_NATIVE_COUNT, what, r.o - 4)?
    };
    (0..n).map(|_| r.u32()).collect()
}

pub(super) fn write_u32_array(ar: &mut impl Ar, v: &[u32]) -> Result<()> {
    ar.i32(&mut (v.len() as i32))?;
    for x in v {
        ar.u32(&mut x.to_owned())?;
    }
    Ok(())
}

/// Read a `TArray<u16>` written with a bare count — bone indices and node
/// indices, which UE types as `uint16` rather than as an opaque pair of bytes.
pub(super) fn read_u16_array(r: &mut Reader, what: &str) -> Result<Vec<u16>> {
    let n = bounded_count(r.i32()?, what, r.o - 4)?;
    (0..n).map(|_| r.u16()).collect()
}

pub(super) fn write_u16_array(ar: &mut impl Ar, v: &[u16]) -> Result<()> {
    ar.i32(&mut (v.len() as i32))?;
    for x in v {
        ar.u16(&mut x.to_owned())?;
    }
    Ok(())
}

/// Read a `TArray<i32>` written with a bare count. Used for object-reference
/// arrays too — an `FPackageIndex` is an `int32`.
pub(super) fn read_i32_array(r: &mut Reader, what: &str) -> Result<Vec<i32>> {
    let n = bounded_count(r.i32()?, what, r.o - 4)?;
    (0..n).map(|_| r.i32()).collect()
}

pub(super) fn write_i32_array(ar: &mut impl Ar, v: &[i32]) -> Result<()> {
    ar.i32(&mut (v.len() as i32))?;
    for x in v {
        ar.i32(&mut x.to_owned())?;
    }
    Ok(())
}

/// Write a count then a run of engine structs — the bulk form, where the
/// element size has already been written by the caller.
pub(super) fn write_run_counted<T: super::super::ue_struct::UeStruct, A: Ar>(ar: &mut A, v: &[T]) -> Result<()> {
    ar.i32(&mut (v.len() as i32))?;
    for t in v {
        t.clone().ser(ar)?;
    }
    Ok(())
}

/// Read a `TArray<uint8>` written with a bare count — a genuine byte array in
/// the engine too, not a run this model declined to interpret.
pub(super) fn read_byte_array(r: &mut Reader, what: &str) -> Result<Vec<u8>> {
    let n = bounded_count(r.i32()?, what, r.o - 4)?;
    Ok(r.take(n)?.to_vec())
}

pub(super) fn write_byte_array(ar: &mut impl Ar, v: &[u8]) -> Result<()> {
    ar.i32(&mut (v.len() as i32))?;
    let n = v.len();
    ar.raw(&mut v.to_vec(), n)
}

/// Read a `TArray<FName>` written with a bare count.
pub(super) fn read_name_array(r: &mut Reader, what: &str) -> Result<Vec<FName>> {
    let n = bounded_count(r.i32()?, what, r.o - 4)?;
    (0..n).map(|_| r.fname()).collect()
}

pub(super) fn write_name_array(ar: &mut impl Ar, v: &[FName]) -> Result<()> {
    ar.i32(&mut (v.len() as i32))?;
    for x in v {
        ar.fname(&mut x.clone())?;
    }
    Ok(())
}
