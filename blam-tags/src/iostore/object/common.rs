//! Small shared readers: counts, bulk arrays and container removal
//! prefixes. Used by property values, native structs and class tails alike.

use anyhow::{bail, Result};

use super::archive::{Put, Reader};
use super::value::{PropValue, Removals};
use super::limits::{bounded, MAX_CONTAINER_ELEMENTS, MAX_ELEMENT_SIZE, MAX_NATIVE_COUNT};

/// A `TArray` written with `BulkSerialize`: the element size, the count, then
/// `count × size` bytes of blittable elements. Returns the element count.
pub(super) fn read_bulk_array(r: &mut Reader, what: &str) -> Result<usize> {
    let elem = r.i32()?;
    let elem = bounded(elem, MAX_ELEMENT_SIZE, &format!("{what} element size"), r.o - 4)? as i32;
    // Bound the count by the bytes actually left in the export rather than by a
    // flat ceiling. `FRawStaticIndexBuffer` stores its indices as *single-byte*
    // elements, so a 1024x1024 plane's index buffer is a legitimate count of
    // 25,165,824 — which a fixed cap rejects. Sizing against the remainder is
    // both correct for that case and tighter for every smaller one.
    let at = r.o;
    let n = r.i32()?;
    // `BulkSerialize` writes `sizeof(T)`, never 0, and a zero size would let
    // any count "fit" in no bytes, which no writer could reproduce.
    if elem == 0 && n > 0 {
        bail!("{what}: {n} elements of size 0 @ {at}");
    }
    let remaining = r.b.len().saturating_sub(r.o);
    let bytes = usize::try_from(n).ok().and_then(|n| n.checked_mul(elem as usize));
    match bytes {
        Some(b) if b <= remaining => {
            r.take(b)?;
            Ok(n as usize)
        }
        _ => bail!("implausible {what} count {n} (elem {elem}, {remaining} left) @ {at}"),
    }
}

/// A `TArray` written with `BulkSerialize` (`TArray::BulkSerialize`,
/// Array.h): element size, count, then `count × size` blittable bytes, kept as
/// they are because the element type lives in the owner's build settings, not
/// the stream.
///
/// The one definition for the hand-written structs and the class tails: it is
/// read with `read_bulk_array`'s bounds (element size at most
/// `MAX_ELEMENT_SIZE`, the count bounded by the bytes left).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BulkArray {
    pub element_size: i32,
    pub data: Vec<u8>,
}

impl BulkArray {
    pub(super) fn read(r: &mut Reader, what: &str) -> Result<Self> {
        let at = r.o;
        read_bulk_array(r, what)?;
        // `read_bulk_array` has validated and consumed the whole run, so its
        // header and payload are the span it covered.
        let element_size = i32::from_le_bytes([r.b[at], r.b[at + 1], r.b[at + 2], r.b[at + 3]]);
        Ok(BulkArray { element_size, data: r.b[at + 8..r.o].to_vec() })
    }

    pub(super) fn write(&self, ar: &mut impl Put) -> Result<()> {
        if self.element_size > 0 && !self.data.len().is_multiple_of(self.element_size as usize) {
            bail!(
                "bulk array of {}-byte elements has {} bytes, not a whole number of elements",
                self.element_size,
                self.data.len()
            );
        }
        // With no element size the count goes out as 0, so any bytes after it
        // would be read as whatever follows the array.
        if self.element_size <= 0 && !self.data.is_empty() {
            bail!("bulk array has data but an element size of {}", self.element_size);
        }
        ar.put_i32(self.element_size)?;
        let count = if self.element_size > 0 {
            (self.data.len() / self.element_size as usize) as i32
        } else {
            0
        };
        ar.put_i32(count)?;
        let n = self.data.len();
        ar.put_bytes(&self.data, n)
    }
}

/// An `FWeightedRandomSampler` (WeightedRandomSampler.h): parallel probability
/// and alias tables, then the total weight. The one definition for the
/// hand-written structs and the class tails.
#[derive(Debug, Clone, PartialEq)]
pub struct WeightedRandomSampler {
    pub prob: Vec<f32>,
    pub alias: Vec<i32>,
    pub total_weight: f32,
}

impl WeightedRandomSampler {
    pub(super) fn read(r: &mut Reader) -> Result<Self> {
        // One entry per triangle for an area-weighted sampler, so the ceiling
        // is the native one; the bytes left bound it more tightly.
        let table = |r: &mut Reader, what: &str| -> Result<usize> {
            let at = r.o;
            let n = bounded(r.i32()?, MAX_NATIVE_COUNT, what, at)?;
            if n.saturating_mul(4) > r.b.len().saturating_sub(r.o) {
                bail!("implausible {what} count {n} ({} bytes left) @ {at}", r.b.len().saturating_sub(r.o));
            }
            Ok(n)
        };
        let n = table(r, "sampler prob")?;
        let prob = (0..n).map(|_| r.f32()).collect::<Result<Vec<_>>>()?;
        let n = table(r, "sampler alias")?;
        let alias = (0..n).map(|_| r.i32()).collect::<Result<Vec<_>>>()?;
        Ok(WeightedRandomSampler { prob, alias, total_weight: r.f32()? })
    }

    pub(super) fn write(&self, ar: &mut impl Put) -> Result<()> {
        ar.put_i32(self.prob.len() as i32)?;
        for v in &self.prob {
            ar.put_f32(*v)?;
        }
        ar.put_i32(self.alias.len() as i32)?;
        for v in &self.alias {
            ar.put_i32(*v)?;
        }
        ar.put_f32(self.total_weight)
    }

    /// Equality by bit pattern, so a NaN weight still equals itself.
    pub(super) fn semantic_eq(&self, o: &WeightedRandomSampler) -> bool {
        self.prob.len() == o.prob.len()
            && self.prob.iter().zip(&o.prob).all(|(a, b)| a.to_bits() == b.to_bits())
            && self.alias == o.alias
            && self.total_weight.to_bits() == o.total_weight.to_bits()
    }
}

/// The `(offset, size)` entry an `FByteBulkData` index names in the package's
/// bulk-data map.
///
/// A negative or out-of-range index is an error, never "no bulk data": UE
/// 5.5.4 `FExportArchive::SerializeBulkMeta` (AsyncLoading2.cpp:2225-2262)
/// indexes `BulkDataMap[EntryIndex]` directly, with no `INDEX_NONE` case and no
/// range handling, so a cooked Zen package never carries such an index. Reading
/// one as entry 0, or as an empty entry, used to misread every field after it
/// without naming the cause.
pub(super) fn bulk_entry(bulk_data: &[(i64, i64)], index: i32, what: &str) -> Result<(i64, i64)> {
    let Ok(at) = usize::try_from(index) else {
        bail!("{what}: negative bulk data index {index}");
    };
    match bulk_data.get(at) {
        Some(&entry) => Ok(entry),
        None => bail!("{what}: bulk data index {index} out of range ({} entries)", bulk_data.len()),
    }
}

/// The delta-serialization prefix shared by `TSet` and `TMap`: a count of
/// entries to remove, followed by that many keys/elements. `INDEX_NONE` means
/// the container is replaced wholesale and nothing follows.
/// Returns the removed entries, [`Removals::All`] for `INDEX_NONE`, or
/// [`Removals::Nothing`] for a count of 0. They used to be read and dropped,
/// which is invisible while the count is zero — as it is for all but 5 of the
/// 1,153,836 exports — and makes those 5 unwritable.
pub(super) fn read_container_removals(
    r: &mut Reader,
    what: &str,
    mut read_one: impl FnMut(&mut Reader) -> Result<PropValue>,
) -> Result<Removals> {
    let n = r.i32()?;
    if n == -1 {
        return Ok(Removals::All);
    }
    let n = bounded(n, MAX_CONTAINER_ELEMENTS, &format!("{what} removal"), r.o - 4)? as i32;
    if n == 0 {
        return Ok(Removals::Nothing);
    }
    let mut out = Vec::new();
    for _ in 0..n {
        out.push(read_one(r)?);
    }
    Ok(Removals::Keys(out))
}

/// Wrap a container in [`PropValue::WithRemovals`] only when its removal prefix
/// actually carried something, so the overwhelmingly common shape is untouched.
pub(super) fn with_removals(removals: Removals, inner: PropValue) -> PropValue {
    match removals {
        Removals::Nothing => inner,
        removals => PropValue::WithRemovals { removals, inner: Box::new(inner) },
    }
}

/// A natively-serialized array count, with a plausibility guard so a desync
/// fails loudly instead of allocating wildly.
pub(super) fn native_count(r: &mut Reader, what: &str) -> Result<usize> {
    let n = r.i32()?;
    bounded(n, MAX_NATIVE_COUNT, what, r.o - 4)
}

/// A tagged-property container count (`TArray`/`TSet`/`TMap` and their kin),
/// with the property layer's guard. Tails use [`native_count`]'s looser one.
pub(super) fn container_count(r: &mut Reader, what: &str) -> Result<usize> {
    let n = r.i32()?;
    bounded(n, MAX_CONTAINER_ELEMENTS, what, r.o - 4)
}

/// Write an `i32` count, then the elements: the `TArray<int32>` form.
pub(super) fn write_i32_array(ar: &mut impl Put, v: &[i32]) -> Result<()> {
    ar.put_i32(v.len() as i32)?;
    for x in v {
        ar.put_i32(*x)?;
    }
    Ok(())
}

/// Whether two `f64` runs are equal bit for bit: `-0.0` differs from `0.0`
/// and a NaN equals itself, as the round-trip contract needs.
pub(super) fn f64_bits_eq(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The merged bulk array keeps the stricter reader's bounds: an element
    /// size past `MAX_ELEMENT_SIZE`, or a count the bytes left cannot hold, is
    /// refused; a well-formed one reads its payload and writes it back.
    #[test]
    fn a_bulk_array_reads_within_its_bounds_and_round_trips() {
        let mut big = (MAX_ELEMENT_SIZE + 1).to_le_bytes().to_vec();
        big.extend_from_slice(&0i32.to_le_bytes());
        assert!(BulkArray::read(&mut Reader::new(&big, &[]), "test").is_err());
        let mut short = 4i32.to_le_bytes().to_vec();
        short.extend_from_slice(&3i32.to_le_bytes());
        short.extend_from_slice(&[0; 8]);
        assert!(BulkArray::read(&mut Reader::new(&short, &[]), "test").is_err());
        let mut ok = 2i32.to_le_bytes().to_vec();
        ok.extend_from_slice(&2i32.to_le_bytes());
        ok.extend_from_slice(&[1, 2, 3, 4, 0xEE]);
        let mut r = Reader::new(&ok, &[]);
        let array = BulkArray::read(&mut r, "test").unwrap();
        assert_eq!((array.element_size, array.data.as_slice(), r.o), (2, &[1u8, 2, 3, 4][..], 12));
        let mut w = super::super::archive::Writer::with_resolver(None);
        array.write(&mut w).unwrap();
        assert_eq!(w.into_bytes(), &ok[..12]);
    }

    /// A sampler table longer than the bytes left is refused before anything
    /// is read; a well-formed sampler round-trips.
    #[test]
    fn a_weighted_random_sampler_is_bounded_by_the_bytes_left_and_round_trips() {
        let mut long = 1000i32.to_le_bytes().to_vec();
        long.extend_from_slice(&[0; 16]);
        assert!(WeightedRandomSampler::read(&mut Reader::new(&long, &[])).is_err());
        let mut ok = 1i32.to_le_bytes().to_vec();
        ok.extend_from_slice(&0.5f32.to_le_bytes());
        ok.extend_from_slice(&1i32.to_le_bytes());
        ok.extend_from_slice(&7i32.to_le_bytes());
        ok.extend_from_slice(&2.0f32.to_le_bytes());
        let sampler = WeightedRandomSampler::read(&mut Reader::new(&ok, &[])).unwrap();
        assert_eq!((sampler.prob.as_slice(), sampler.alias.as_slice(), sampler.total_weight), (&[0.5f32][..], &[7][..], 2.0));
        let mut w = super::super::archive::Writer::with_resolver(None);
        sampler.write(&mut w).unwrap();
        assert_eq!(w.into_bytes(), ok);
    }

    #[test]
    fn a_bulk_array_of_zero_sized_elements_with_a_count_is_refused() {
        let mut bytes = 0i32.to_le_bytes().to_vec();
        bytes.extend_from_slice(&5i32.to_le_bytes());
        assert!(read_bulk_array(&mut Reader::new(&bytes, &[]), "test").is_err());
        let mut empty = 0i32.to_le_bytes().to_vec();
        empty.extend_from_slice(&0i32.to_le_bytes());
        assert_eq!(read_bulk_array(&mut Reader::new(&empty, &[]), "test").unwrap(), 0);
    }

    #[test]
    fn a_negative_bulk_data_index_is_an_error_rather_than_no_bulk_data() {
        // Entry 0's payload starts right after the index, so mapping -1 to
        // entry 0 would have consumed it, and treating it as "none" would
        // have hidden a corrupt package.
        assert!(bulk_entry(&[(4, 8)], -1, "test").is_err());
    }

    #[test]
    fn an_out_of_range_bulk_data_index_is_an_error_and_an_in_range_one_names_its_entry() {
        assert!(bulk_entry(&[(4, 8)], 1, "test").is_err());
        assert!(bulk_entry(&[], 0, "test").is_err());
        assert_eq!(bulk_entry(&[(4, 8), (12, 3)], 1, "test").unwrap(), (12, 3));
    }
}
