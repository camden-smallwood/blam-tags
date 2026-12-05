//! Checked reads from a byte slice at an offset, for formats read whole
//! into memory rather than streamed.

use super::Endian;

/// A read from a byte slice that runs past its end: `size` bytes at
/// `offset` in data `length` bytes long. A size or offset too large to add
/// up is past the end too.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OutOfBounds {
    pub offset: usize,
    pub size: usize,
    pub length: usize,
}

impl std::fmt::Display for OutOfBounds {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{:#x} bytes at {:#x} run past the end of {:#x} bytes",
            self.size, self.offset, self.length
        )
    }
}

impl std::error::Error for OutOfBounds {}

/// For the readers whose errors are plain text (audio).
impl From<OutOfBounds> for String {
    fn from(error: OutOfBounds) -> Self {
        error.to_string()
    }
}

/// The range of `size` bytes at `offset`, if it lies within `length` bytes.
#[inline]
pub(crate) fn range(offset: usize, size: usize, length: usize) -> Result<std::ops::Range<usize>, OutOfBounds> {
    match offset.checked_add(size) {
        Some(end) if end <= length => Ok(offset..end),
        _ => Err(OutOfBounds { offset, size, length }),
    }
}

/// Where a table of `count` entries of `stride` bytes at `start` ends, if
/// it lies within `length` bytes.
pub(crate) fn table_end(start: usize, count: usize, stride: usize, length: usize) -> Result<usize, OutOfBounds> {
    Ok(range(start, count.saturating_mul(stride), length)?.end)
}

/// The `size` bytes at `offset` in `data`.
#[inline]
pub(crate) fn bytes(data: &[u8], offset: usize, size: usize) -> Result<&[u8], OutOfBounds> {
    Ok(&data[range(offset, size, data.len())?])
}

/// The byte at `offset` in `data`.
#[inline]
pub(crate) fn u8_at(data: &[u8], offset: usize) -> Result<u8, OutOfBounds> {
    data.get(offset).copied().ok_or(OutOfBounds { offset, size: 1, length: data.len() })
}

/// The `N` bytes at `offset` in `data`.
#[inline]
pub(crate) fn bytes_at<const N: usize>(data: &[u8], offset: usize) -> Result<[u8; N], OutOfBounds> {
    let bytes = &data[range(offset, N, data.len())?];
    Ok(bytes.try_into().expect("range is N bytes long"))
}

/// The `u16` at `offset` in `data`, in `endian`.
#[inline]
pub(crate) fn u16_at(data: &[u8], offset: usize, endian: Endian) -> Result<u16, OutOfBounds> {
    let bytes = bytes_at(data, offset)?;
    Ok(match endian {
        Endian::Le => u16::from_le_bytes(bytes),
        Endian::Be => u16::from_be_bytes(bytes),
    })
}

/// The `i16` at `offset` in `data`, in `endian`.
#[inline]
pub(crate) fn i16_at(data: &[u8], offset: usize, endian: Endian) -> Result<i16, OutOfBounds> {
    Ok(u16_at(data, offset, endian)? as i16)
}

/// The `u32` at `offset` in `data`, in `endian`.
#[inline]
pub(crate) fn u32_at(data: &[u8], offset: usize, endian: Endian) -> Result<u32, OutOfBounds> {
    let bytes = bytes_at(data, offset)?;
    Ok(match endian {
        Endian::Le => u32::from_le_bytes(bytes),
        Endian::Be => u32::from_be_bytes(bytes),
    })
}

/// The `i32` at `offset` in `data`, in `endian`.
#[inline]
pub(crate) fn i32_at(data: &[u8], offset: usize, endian: Endian) -> Result<i32, OutOfBounds> {
    Ok(u32_at(data, offset, endian)? as i32)
}

/// The `f32` at `offset` in `data`, in `endian`.
#[inline]
pub(crate) fn f32_at(data: &[u8], offset: usize, endian: Endian) -> Result<f32, OutOfBounds> {
    Ok(f32::from_bits(u32_at(data, offset, endian)?))
}

/// The `u64` at `offset` in `data`, in `endian`.
#[inline]
pub(crate) fn u64_at(data: &[u8], offset: usize, endian: Endian) -> Result<u64, OutOfBounds> {
    let bytes = bytes_at(data, offset)?;
    Ok(match endian {
        Endian::Le => u64::from_le_bytes(bytes),
        Endian::Be => u64::from_be_bytes(bytes),
    })
}

/// Write `value` at `offset` in `data`, in `endian`. Panics when the two
/// bytes are not all inside `data`: for writers whose offset the caller
/// has already bounded against the element.
#[inline]
pub(crate) fn put_u16(data: &mut [u8], offset: usize, value: u16, endian: Endian) {
    let bytes = match endian { Endian::Le => value.to_le_bytes(), Endian::Be => value.to_be_bytes() };
    data[offset..offset + 2].copy_from_slice(&bytes);
}

/// Write `value` at `offset` in `data`, in `endian`. Panics when out of
/// bounds, as [`put_u16`] does.
#[inline]
pub(crate) fn put_u32(data: &mut [u8], offset: usize, value: u32, endian: Endian) {
    let bytes = match endian { Endian::Le => value.to_le_bytes(), Endian::Be => value.to_be_bytes() };
    data[offset..offset + 4].copy_from_slice(&bytes);
}

/// Write `value` at `offset` in `data`, in `endian`. Panics when out of
/// bounds, as [`put_u16`] does.
#[inline]
pub(crate) fn put_u64(data: &mut [u8], offset: usize, value: u64, endian: Endian) {
    let bytes = match endian { Endian::Le => value.to_le_bytes(), Endian::Be => value.to_be_bytes() };
    data[offset..offset + 8].copy_from_slice(&bytes);
}

/// The `N` bytes at `offset` in `data`, with every byte past the end (or
/// at an offset too large to add up) read as zero.
///
/// For formats whose own reader over-reads by design, such as Nanite's
/// page decoder, which fetches whole dwords at a page's last bytes. Use
/// [`bytes_at`] everywhere a short read is an error.
#[inline]
pub(crate) fn bytes_at_zero_filled<const N: usize>(data: &[u8], offset: usize) -> [u8; N] {
    let mut bytes = [0u8; N];
    if let Some(tail) = data.get(offset..) {
        let len = tail.len().min(N);
        bytes[..len].copy_from_slice(&tail[..len]);
    }
    bytes
}

/// A read position in a byte slice, for formats laid out as a run of
/// fields rather than at fixed offsets. Every read is checked: one that
/// runs past the end is [`OutOfBounds`] and leaves the position where it
/// was.
#[derive(Debug, Clone)]
pub(crate) struct Cursor<'a> {
    data: &'a [u8],
    at: usize,
    endian: Endian,
}

impl<'a> Cursor<'a> {
    /// A cursor at `at` in `data`, reading scalars in `endian`.
    pub(crate) fn new(data: &'a [u8], at: usize, endian: Endian) -> Self {
        Self { data, at, endian }
    }

    /// The whole buffer the cursor reads, for a decoder that takes a
    /// slice and an offset.
    pub(crate) fn data(&self) -> &'a [u8] {
        self.data
    }

    /// Where the next read starts.
    pub(crate) fn position(&self) -> usize {
        self.at
    }

    /// How many bytes are left after the position.
    pub(crate) fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.at)
    }

    /// The next `size` bytes.
    #[inline]
    pub(crate) fn take(&mut self, size: usize) -> Result<&'a [u8], OutOfBounds> {
        let range = range(self.at, size, self.data.len())?;
        self.at = range.end;
        Ok(&self.data[range])
    }

    /// The next `count` entries of `stride` bytes, as one run.
    pub(crate) fn take_table(&mut self, count: usize, stride: usize) -> Result<&'a [u8], OutOfBounds> {
        let end = table_end(self.at, count, stride, self.data.len())?;
        self.take(end - self.at)
    }

    /// Steps over the next `size` bytes.
    pub(crate) fn skip(&mut self, size: usize) -> Result<(), OutOfBounds> {
        self.take(size).map(drop)
    }

    /// The next `N` bytes.
    #[inline]
    pub(crate) fn array<const N: usize>(&mut self) -> Result<[u8; N], OutOfBounds> {
        let bytes = bytes_at(self.data, self.at)?;
        self.at += N;
        Ok(bytes)
    }

    /// The next byte.
    #[inline]
    pub(crate) fn u8(&mut self) -> Result<u8, OutOfBounds> {
        Ok(self.array::<1>()?[0])
    }

    /// The next `u16`.
    #[inline]
    pub(crate) fn u16(&mut self) -> Result<u16, OutOfBounds> {
        let value = u16_at(self.data, self.at, self.endian)?;
        self.at += 2;
        Ok(value)
    }

    /// The next `i16`.
    #[inline]
    pub(crate) fn i16(&mut self) -> Result<i16, OutOfBounds> {
        Ok(self.u16()? as i16)
    }

    /// The next `u32`.
    #[inline]
    pub(crate) fn u32(&mut self) -> Result<u32, OutOfBounds> {
        let value = u32_at(self.data, self.at, self.endian)?;
        self.at += 4;
        Ok(value)
    }

    /// The next `i32`.
    #[inline]
    pub(crate) fn i32(&mut self) -> Result<i32, OutOfBounds> {
        Ok(self.u32()? as i32)
    }

    /// The next `f32`.
    #[inline]
    pub(crate) fn f32(&mut self) -> Result<f32, OutOfBounds> {
        Ok(f32::from_bits(self.u32()?))
    }

    /// The next `u64`.
    #[inline]
    pub(crate) fn u64(&mut self) -> Result<u64, OutOfBounds> {
        let value = u64_at(self.data, self.at, self.endian)?;
        self.at += 8;
        Ok(value)
    }

    /// The next `f64`.
    #[inline]
    pub(crate) fn f64(&mut self) -> Result<f64, OutOfBounds> {
        Ok(f64::from_bits(self.u64()?))
    }

    /// The `i32` `offset` bytes past the position, without moving it.
    pub(crate) fn peek_i32(&self, offset: usize) -> Result<i32, OutOfBounds> {
        let at = self.at.checked_add(offset).ok_or(OutOfBounds {
            offset: usize::MAX,
            size: 4,
            length: self.data.len(),
        })?;
        i32_at(self.data, at, self.endian)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slice_reads_take_the_bytes_at_the_offset_in_either_order() {
        let data = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99];
        assert_eq!(u16_at(&data, 1, Endian::Le), Ok(0x3322));
        assert_eq!(u16_at(&data, 1, Endian::Be), Ok(0x2233));
        assert_eq!(u32_at(&data, 5, Endian::Le), Ok(0x9988_7766));
        assert_eq!(u32_at(&data, 5, Endian::Be), Ok(0x6677_8899));
        assert_eq!(i32_at(&data, 5, Endian::Le), Ok(0x9988_7766u32 as i32));
        assert_eq!(u64_at(&data, 1, Endian::Le), Ok(0x9988_7766_5544_3322));
        assert_eq!(bytes_at::<2>(&data, 7), Ok([0x88, 0x99]));
        assert_eq!(bytes(&data, 7, 2), Ok(&[0x88, 0x99][..]));
        assert_eq!(u8_at(&data, 8), Ok(0x99));
        assert_eq!(i16_at(&data, 0, Endian::Be), Ok(0x1122));
        assert_eq!(f32_at(&1.5f32.to_be_bytes(), 0, Endian::Be), Ok(1.5));
    }

    #[test]
    fn slice_reads_past_the_end_or_that_overflow_are_out_of_bounds() {
        let data = [0u8; 8];
        assert_eq!(u32_at(&data, 4, Endian::Le), Ok(0));
        assert_eq!(u32_at(&data, 5, Endian::Le), Err(OutOfBounds { offset: 5, size: 4, length: 8 }));
        assert_eq!(u64_at(&data, usize::MAX, Endian::Le), Err(OutOfBounds { offset: usize::MAX, size: 8, length: 8 }));
        assert_eq!(range(8, 0, 8), Ok(8..8));
        assert_eq!(u8_at(&data, 8), Err(OutOfBounds { offset: 8, size: 1, length: 8 }));
        assert_eq!(bytes(&data, 6, 3), Err(OutOfBounds { offset: 6, size: 3, length: 8 }));
        assert!(f32_at(&data, 6, Endian::Le).is_err() && i16_at(&data, 7, Endian::Le).is_err());
        assert_eq!(table_end(0, 2, 4, 8), Ok(8));
        assert_eq!(table_end(0, 3, 4, 8), Err(OutOfBounds { offset: 0, size: 12, length: 8 }));
        assert_eq!(table_end(0, usize::MAX, 4, 8), Err(OutOfBounds { offset: 0, size: usize::MAX, length: 8 }));
    }

    #[test]
    fn zero_filled_reads_pad_past_the_end_instead_of_failing() {
        let data = [1u8, 2, 3];
        assert_eq!(bytes_at_zero_filled::<4>(&data, 0), [1, 2, 3, 0]);
        assert_eq!(bytes_at_zero_filled::<4>(&data, 2), [3, 0, 0, 0]);
        assert_eq!(bytes_at_zero_filled::<4>(&data, 3), [0; 4]);
        assert_eq!(bytes_at_zero_filled::<2>(&data, usize::MAX), [0; 2]);
    }

    #[test]
    fn a_cursor_reads_in_order_and_refuses_a_read_past_the_end_without_moving() {
        let mut data = Vec::new();
        data.push(7u8);
        data.extend(0x1234u16.to_be_bytes());
        data.extend((-2i32).to_be_bytes());
        data.extend(1.5f32.to_be_bytes());
        data.extend(0.25f64.to_be_bytes());
        data.extend([9, 9]);
        let mut cursor = Cursor::new(&data, 0, Endian::Be);
        assert_eq!(cursor.u8(), Ok(7));
        assert_eq!(cursor.peek_i32(2), Ok(-2));
        assert_eq!(cursor.u16(), Ok(0x1234));
        assert_eq!(cursor.i32(), Ok(-2));
        assert_eq!(cursor.f32(), Ok(1.5));
        assert_eq!(cursor.f64(), Ok(0.25));
        assert_eq!(cursor.remaining(), 2);
        assert_eq!(cursor.u32(), Err(OutOfBounds { offset: 19, size: 4, length: 21 }));
        assert_eq!(cursor.position(), 19, "a failed read leaves the position");
        assert_eq!(cursor.take_table(usize::MAX, 2).map(<[u8]>::len), Err(OutOfBounds { offset: 19, size: usize::MAX, length: 21 }));
        assert_eq!(cursor.take_table(1, 2), Ok(&[9u8, 9][..]));
        assert!(cursor.u8().is_err() && cursor.skip(1).is_err());
        assert!(cursor.peek_i32(usize::MAX).is_err());
        assert_eq!(cursor.skip(0), Ok(()));
    }
}
