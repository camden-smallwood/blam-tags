//! Small shared readers: counts, bulk arrays and container removal
//! prefixes. Used by property values, native structs and class tails alike.

use anyhow::{bail, Result};

use super::archive::Reader;
use super::value::PropValue;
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

/// An `FByteBulkData` whose payload the cook forced inline.
///
/// In a Zen package the bulk-data *header* is just an `int32` index into the
/// package's bulk-data map; the payload, when inlined, follows immediately.
/// Checking the mapped offset against the cursor is what distinguishes the two
/// — a payload that lives in the sibling `.ubulk` must be left alone.
pub(super) fn read_inline_bulk_data(r: &mut Reader, bulk_data: &[(i64, i64)], what: &str) -> Result<()> {
    let index = r.i32()?;
    let (offset, size) = bulk_entry(bulk_data, index, what)?;
    if offset as usize == r.o {
        r.take(size.max(0) as usize)?;
    }
    Ok(())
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
/// Returns the removed entries, or `None` for `INDEX_NONE`. They used to be
/// read and dropped, which is invisible while the count is zero — as it is for
/// all but 5 of the 1,153,836 exports — and makes those 5 unwritable.
pub(super) fn read_container_removals(
    r: &mut Reader,
    what: &str,
    mut read_one: impl FnMut(&mut Reader) -> Result<PropValue>,
) -> Result<Option<Vec<PropValue>>> {
    let n = r.i32()?;
    if n == -1 {
        return Ok(None);
    }
    let n = bounded(n, MAX_CONTAINER_ELEMENTS, &format!("{what} removal"), r.o - 4)? as i32;
    let mut out = Vec::new();
    for _ in 0..n {
        out.push(read_one(r)?);
    }
    Ok(Some(out))
}

/// Wrap a container in [`PropValue::WithRemovals`] only when its removal prefix
/// actually carried something, so the overwhelmingly common shape is untouched.
pub(super) fn with_removals(removals: Option<Vec<PropValue>>, inner: PropValue) -> PropValue {
    match removals {
        Some(r) if r.is_empty() => inner,
        removals => PropValue::WithRemovals { removals, inner: Box::new(inner) },
    }
}

/// A natively-serialized array count, with a plausibility guard so a desync
/// fails loudly instead of allocating wildly.
pub(super) fn native_count(r: &mut Reader, what: &str) -> Result<usize> {
    let n = r.i32()?;
    bounded(n, MAX_NATIVE_COUNT, what, r.o - 4)
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let mut bytes = (-1i32).to_le_bytes().to_vec();
        bytes.extend_from_slice(&[0; 8]);
        let mut reader = Reader::new(&bytes, &[]);
        assert!(read_inline_bulk_data(&mut reader, &[(4, 8)], "test").is_err());
        assert!(bulk_entry(&[(4, 8)], -1, "test").is_err());
    }

    #[test]
    fn an_out_of_range_bulk_data_index_is_an_error_and_an_in_range_one_names_its_entry() {
        assert!(bulk_entry(&[(4, 8)], 1, "test").is_err());
        assert!(bulk_entry(&[], 0, "test").is_err());
        assert_eq!(bulk_entry(&[(4, 8), (12, 3)], 1, "test").unwrap(), (12, 3));
        // An inline payload is still taken when the entry's offset is the cursor.
        let mut bytes = 0i32.to_le_bytes().to_vec();
        bytes.extend_from_slice(&[0; 8]);
        let mut reader = Reader::new(&bytes, &[]);
        read_inline_bulk_data(&mut reader, &[(4, 8)], "test").unwrap();
        assert_eq!(reader.o, 12);
    }
}
