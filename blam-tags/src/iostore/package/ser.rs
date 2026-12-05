// Ported from trumank/retoc (MIT)
use anyhow::{bail, Result};
use byteorder::{LE, ReadBytesExt, WriteBytesExt};
use std::fmt::{Display, Formatter};
use std::ops::{Deref, DerefMut};
use std::{io::Read, io::Write};

pub trait Readable {
    fn de<S: Read>(stream: &mut S) -> Result<Self>
    where
        Self: Sized;
    fn de_vec<S: Read>(len: usize, stream: &mut S) -> Result<Vec<Self>>
    where
        Self: Sized,
    {
        read_array(len, stream, Self::de)
    }
    fn de_array<S: Read, const N: usize>(stream: &mut S) -> Result<[Self; N]>
    where
        Self: Sized + Copy + Default,
    {
        let mut buf = [Default::default(); N];
        for i in buf.iter_mut() {
            *i = Self::de(stream)?;
        }
        Ok(buf)
    }
}
pub trait Writeable {
    fn ser<S: Write>(&self, stream: &mut S) -> Result<()>;
    fn ser_array<S: Write, T: AsRef<[Self]>>(this: T, stream: &mut S) -> Result<()>
    where
        Self: Sized,
    {
        for i in this.as_ref() {
            Self::ser(i, stream)?;
        }
        Ok(())
    }
}
pub trait ReadableCtx<C> {
    fn de<S: Read>(stream: &mut S, ctx: C) -> Result<Self>
    where
        Self: Sized;
}

impl<T> ReadExt for T where T: Read {}
pub trait ReadExt: Read {
    fn de<T: Readable>(&mut self) -> Result<T>
    where
        Self: Sized,
    {
        T::de(self)
    }
    fn de_ctx<T: ReadableCtx<C>, C>(&mut self, ctx: C) -> Result<T>
    where
        Self: Sized,
    {
        T::de(self, ctx)
    }
}
impl<T> WriteExt for T where T: Write {}
pub trait WriteExt: Write {
    fn ser<T: Writeable>(&mut self, value: &T) -> Result<()>
    where
        Self: Sized,
    {
        value.ser(self)
    }
    /// Serialize `&[T]` without length prefix
    fn ser_no_length<T: Writeable, S: AsRef<[T]>>(&mut self, value: &S) -> Result<()>
    where
        Self: Sized,
    {
        T::ser_array(value.as_ref(), self)
    }
}

impl<const N: usize, T: Readable + Default + Copy> Readable for [T; N] {
    fn de<S: Read>(stream: &mut S) -> Result<Self> {
        T::de_array(stream)
    }
}
impl<const N: usize, T: Writeable> Writeable for [T; N] {
    fn ser<S: Write>(&self, stream: &mut S) -> Result<()> {
        T::ser_array(self, stream)
    }
}

impl Readable for String {
    fn de<S: Read>(s: &mut S) -> Result<Self> {
        read_string_data(s.de()?, s)
    }
}
impl Writeable for String {
    fn ser<S: Write>(&self, stream: &mut S) -> Result<()> {
        write_string(stream, self)
    }
}
impl Writeable for &str {
    fn ser<S: Write>(&self, stream: &mut S) -> Result<()> {
        write_string(stream, self)
    }
}

impl<T: Readable> Readable for Vec<T> {
    fn de<S: Read>(stream: &mut S) -> Result<Self> {
        T::de_vec(stream.read_u32::<LE>()? as usize, stream)
    }
}
impl<T: Readable> ReadableCtx<usize> for Vec<T> {
    fn de<S: Read>(stream: &mut S, ctx: usize) -> Result<Self> {
        T::de_vec(ctx, stream)
    }
}
impl<T: Writeable> Writeable for Vec<T> {
    fn ser<S: Write>(&self, stream: &mut S) -> Result<()> {
        stream.write_u32::<LE>(self.len() as u32)?;
        T::ser_array(self, stream)
    }
}

impl Readable for bool {
    fn de<S: Read>(stream: &mut S) -> Result<Self> {
        Ok(stream.read_u32::<LE>()? != 0)
    }
}
impl Writeable for bool {
    fn ser<S: Write>(&self, stream: &mut S) -> Result<()> {
        Ok(stream.write_u32::<LE>(if *self { 1 } else { 0 })?)
    }
}
impl Readable for u8 {
    fn de<S: Read>(stream: &mut S) -> Result<Self> {
        Ok(stream.read_u8()?)
    }
    fn de_vec<S: Read>(len: usize, stream: &mut S) -> Result<Vec<Self>>
    where
        Self: Sized,
    {
        read_exact_bounded(stream, len)
    }
    fn de_array<S: Read, const N: usize>(stream: &mut S) -> Result<[Self; N]>
    where
        Self: Sized + Copy + Default,
    {
        let mut buf = [0; N];
        stream.read_exact(&mut buf)?;
        Ok(buf)
    }
}
impl Writeable for u8 {
    fn ser<S: Write>(&self, stream: &mut S) -> Result<()> {
        Ok(stream.write_u8(*self)?)
    }
    fn ser_array<S: Write, T: AsRef<[Self]>>(this: T, stream: &mut S) -> Result<()>
    where
        Self: Sized,
    {
        Ok(stream.write_all(this.as_ref())?)
    }
}
impl Readable for i8 {
    fn de<S: Read>(stream: &mut S) -> Result<Self> {
        Ok(stream.read_i8()?)
    }
}
impl Writeable for i8 {
    fn ser<S: Write>(&self, stream: &mut S) -> Result<()> {
        Ok(stream.write_i8(*self)?)
    }
}
impl Readable for u16 {
    fn de<S: Read>(stream: &mut S) -> Result<Self> {
        Ok(stream.read_u16::<LE>()?)
    }
}
impl Writeable for u16 {
    fn ser<S: Write>(&self, stream: &mut S) -> Result<()> {
        Ok(stream.write_u16::<LE>(*self)?)
    }
}
impl Readable for i16 {
    fn de<S: Read>(stream: &mut S) -> Result<Self> {
        Ok(stream.read_i16::<LE>()?)
    }
}
impl Writeable for i16 {
    fn ser<S: Write>(&self, stream: &mut S) -> Result<()> {
        Ok(stream.write_i16::<LE>(*self)?)
    }
}
impl Readable for u32 {
    fn de<S: Read>(stream: &mut S) -> Result<Self> {
        Ok(stream.read_u32::<LE>()?)
    }
}
impl Writeable for u32 {
    fn ser<S: Write>(&self, stream: &mut S) -> Result<()> {
        Ok(stream.write_u32::<LE>(*self)?)
    }
}
impl Readable for i32 {
    fn de<S: Read>(stream: &mut S) -> Result<Self> {
        Ok(stream.read_i32::<LE>()?)
    }
}
impl Writeable for i32 {
    fn ser<S: Write>(&self, stream: &mut S) -> Result<()> {
        Ok(stream.write_i32::<LE>(*self)?)
    }
}
impl Readable for u64 {
    fn de<S: Read>(stream: &mut S) -> Result<Self> {
        Ok(stream.read_u64::<LE>()?)
    }
}
impl Writeable for u64 {
    fn ser<S: Write>(&self, stream: &mut S) -> Result<()> {
        Ok(stream.write_u64::<LE>(*self)?)
    }
}
impl Readable for i64 {
    fn de<S: Read>(stream: &mut S) -> Result<Self> {
        Ok(stream.read_i64::<LE>()?)
    }
}
impl Writeable for i64 {
    fn ser<S: Write>(&self, stream: &mut S) -> Result<()> {
        Ok(stream.write_i64::<LE>(*self)?)
    }
}
impl Readable for f32 {
    fn de<S: Read>(stream: &mut S) -> Result<Self> {
        Ok(stream.read_f32::<LE>()?)
    }
}
impl Writeable for f32 {
    fn ser<S: Write>(&self, stream: &mut S) -> Result<()> {
        Ok(stream.write_f32::<LE>(*self)?)
    }
}
impl Readable for f64 {
    fn de<S: Read>(stream: &mut S) -> Result<Self> {
        Ok(stream.read_f64::<LE>()?)
    }
}
impl Writeable for f64 {
    fn ser<S: Write>(&self, stream: &mut S) -> Result<()> {
        Ok(stream.write_f64::<LE>(*self)?)
    }
}


/// Read exactly `len` bytes without trusting `len` enough to allocate it up
/// front.
///
/// `Read::take` + `read_to_end` grows as bytes actually arrive, so the peak
/// allocation is bounded by the input rather than by a number the input claims.
pub fn read_exact_bounded<S: Read>(stream: &mut S, len: usize) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    let read = stream.take(len as u64).read_to_end(&mut buf)?;
    if read != len {
        bail!("stream ended after {read} of {len} bytes");
    }
    Ok(buf)
}

pub fn read_array<S: Read, T, F>(len: usize, stream: &mut S, mut f: F) -> Result<Vec<T>>
where
    F: FnMut(&mut S) -> Result<T>,
{
    // Not `with_capacity(len)`: a length is untrusted input, and an
    // allocation failure aborts rather than panics. See
    // `crate::io::limits::PREALLOC_CAP`.
    let mut array = Vec::with_capacity(crate::io::limits::prealloc(len));
    for _ in 0..len {
        array.push(f(stream)?);
    }
    Ok(array)
}

pub fn read_string_data<S: Read>(len: i32, stream: &mut S) -> Result<String> {
    if len < 0 {
        let Some(count) = len.checked_neg() else {
            bail!("FString length {len} has no UTF-16 character count");
        };
        let chars = read_array(count as usize, stream, |r| Ok(r.read_u16::<LE>()?))?;
        let text = chars.split(|&c| c == 0).next().unwrap_or_default();
        // Lossy, not `unwrap`: a corrupt package is an error to report, not a
        // reason to unwind out of a parser.
        Ok(String::from_utf16_lossy(text))
    } else {
        let chars = read_exact_bounded(stream, len as usize)?;
        let text = chars.split(|&c| c == 0).next().unwrap_or_default();
        Ok(String::from_utf8_lossy(text).into_owned())
    }
}

/// Write string data only. Do not write length prefix
pub fn write_string_data<S: Write>(stream: &mut S, value: &str) -> Result<()> {
    if value.is_empty() {
    } else if value.is_ascii() {
        stream.write_all(value.as_bytes())?;
        stream.write_u8(0)?;
    } else {
        let chars: Vec<u16> = value.encode_utf16().collect();
        for c in chars {
            stream.write_u16::<LE>(c)?;
        }
        stream.write_u16::<LE>(0)?;
    }
    Ok(())
}

pub fn serialized_string_len<S: Write>(_stream: &mut S, value: &str) -> Result<i32> {
    Ok(if value.is_empty() {
        0
    } else if value.is_ascii() {
        value.len() as i32 + 1
    } else {
        -(value.encode_utf16().count() as i32 + 1)
    })
}

/// Decode a UE `FString` from `bytes` at `*cursor`, advancing past it.
///
/// The one slice-based FString decoder: the `.utoc` directory index, its
/// writer and the legacy `.pak` index all read through here. `i32` length:
/// 0 is empty; positive is that many bytes, NUL-terminated; negative is that
/// many UTF-16LE code units, NUL-terminated. The text ends at the first NUL,
/// as UE's does. Every length is checked against `bytes` before slicing, so
/// a lying one is an error naming what ran short.
pub(crate) fn decode_fstring(bytes: &[u8], cursor: &mut usize) -> std::result::Result<String, &'static str> {
    let take = |cursor: &mut usize, len: usize, what: &'static str| {
        let raw = crate::io::slice::bytes(bytes, *cursor, len).map_err(|_| what)?;
        *cursor += len;
        Ok::<_, &'static str>(raw)
    };
    let len = crate::io::slice::i32_at(take(cursor, 4, "FString length")?, 0, crate::io::Endian::Le)
        .map_err(|_| "FString length")?;
    if len >= 0 {
        let raw = take(cursor, len as usize, "FString bytes")?;
        let text = raw.split(|&b| b == 0).next().unwrap_or_default();
        return Ok(String::from_utf8_lossy(text).into_owned());
    }
    let units = len.checked_neg().ok_or("FString length has no UTF-16 character count")? as usize;
    let raw = take(cursor, units.checked_mul(2).ok_or("FString length overflow")?, "FString UTF-16 bytes")?;
    let units: Vec<u16> = raw
        .as_chunks::<2>().0.iter()
        .map(|pair| u16::from_le_bytes(*pair))
        .take_while(|&unit| unit != 0)
        .collect();
    Ok(String::from_utf16_lossy(&units))
}

/// [`decode_fstring`] at a slice cursor's position, advancing the cursor past
/// the string.
pub(crate) fn decode_fstring_from(cursor: &mut crate::io::slice::Cursor<'_>) -> std::result::Result<String, &'static str> {
    let mut end = cursor.position();
    let text = decode_fstring(cursor.data(), &mut end)?;
    cursor.skip(end - cursor.position()).map_err(|_| "FString bytes")?;
    Ok(text)
}

/// Encode a UE `FString` as `FString::operator<<` does: empty as a bare zero
/// length, ASCII as NUL-terminated bytes, anything else as NUL-terminated
/// UTF-16LE with a negated length. Refuses a string too long for the `i32`.
pub(crate) fn encode_fstring(value: &str) -> std::result::Result<Vec<u8>, &'static str> {
    const TOO_LONG: &str = "FString is too long for its i32 length";
    if value.is_empty() {
        return Ok(0i32.to_le_bytes().to_vec());
    }
    if value.is_ascii() {
        let len = i32::try_from(value.len() + 1).map_err(|_| TOO_LONG)?;
        let mut out = Vec::with_capacity(4 + value.len() + 1);
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(value.as_bytes());
        out.push(0);
        return Ok(out);
    }
    let units: Vec<u16> = value.encode_utf16().chain(std::iter::once(0)).collect();
    let len = i32::try_from(units.len()).map_err(|_| TOO_LONG)?;
    let mut out = Vec::with_capacity(4 + units.len() * 2);
    out.extend_from_slice(&(-len).to_le_bytes());
    for unit in units {
        out.extend_from_slice(&unit.to_le_bytes());
    }
    Ok(out)
}

pub fn write_string<S: Write>(stream: &mut S, value: &str) -> Result<()> {
    stream.write_all(&encode_fstring(value).map_err(anyhow::Error::msg)?)?;
    Ok(())
}

pub fn read_utf8_string<S: Read>(stream: &mut S) -> Result<String> {
    let len: i32 = stream.de()?;
    if len < 0 {
        bail!("utf-8 string has a negative length {len}");
    }
    let chars = read_exact_bounded(stream, len as usize)?;
    Ok(String::from_utf8_lossy(&chars).into_owned())
}

pub fn write_utf8_string<S: Write>(stream: &mut S, value: &str) -> Result<()> {
    let len: i32 = value.len() as i32;
    stream.ser(&len)?;
    stream.write_all(value.as_bytes())?;
    Ok(())
}

#[derive(Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Utf8String(pub String);
impl Display for Utf8String {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(f)
    }
}
impl AsRef<str> for Utf8String {
    fn as_ref(&self) -> &str {
        &self.0
    }
}
impl Deref for Utf8String {
    type Target = String;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
impl DerefMut for Utf8String {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}
impl Readable for Utf8String {
    fn de<S: Read>(s: &mut S) -> Result<Self> {
        Ok(Self(read_utf8_string(s)?))
    }
}
impl Writeable for Utf8String {
    fn ser<S: Write>(&self, stream: &mut S) -> Result<()> {
        write_utf8_string(stream, &self.0)
    }
}

#[cfg(test)]
mod fstring_tests {
    use super::*;

    #[test]
    fn an_fstring_round_trips_in_both_encodings_and_empty() {
        for text in ["", "Meteorite", "../../../", "caf\u{e9}", "\u{1F600}"] {
            let bytes = encode_fstring(text).expect("encode");
            let mut cursor = 0;
            assert_eq!(decode_fstring(&bytes, &mut cursor).expect("decode"), text);
            assert_eq!(cursor, bytes.len(), "{text:?} left bytes behind");
        }
        assert_eq!(encode_fstring("").unwrap(), 0i32.to_le_bytes());
        assert_eq!(encode_fstring("ab").unwrap(), [3, 0, 0, 0, b'a', b'b', 0]);
        assert_eq!(encode_fstring("\u{e9}").unwrap(), [0xFE, 0xFF, 0xFF, 0xFF, 0xE9, 0, 0, 0]);
    }

    /// The same bytes as `write_string`, which every package writer uses.
    #[test]
    fn write_string_emits_the_encoded_fstring() {
        for text in ["", "Name", "\u{e9}t\u{e9}"] {
            let mut out = Vec::new();
            write_string(&mut out, text).unwrap();
            assert_eq!(out, encode_fstring(text).unwrap());
        }
    }

    /// The text ends at the first NUL in either encoding; what follows within
    /// the declared length is consumed, not returned.
    #[test]
    fn the_text_ends_at_the_first_nul() {
        let mut bytes = 5i32.to_le_bytes().to_vec();
        bytes.extend_from_slice(b"ab\0cd");
        let mut cursor = 0;
        assert_eq!(decode_fstring(&bytes, &mut cursor).unwrap(), "ab");
        assert_eq!(cursor, bytes.len());

        let mut wide = (-3i32).to_le_bytes().to_vec();
        for unit in [u16::from(b'x'), 0, u16::from(b'y')] {
            wide.extend_from_slice(&unit.to_le_bytes());
        }
        let mut cursor = 0;
        assert_eq!(decode_fstring(&wide, &mut cursor).unwrap(), "x");
        assert_eq!(cursor, wide.len());
    }

    #[test]
    fn a_lying_fstring_length_is_an_error() {
        let cases: [Vec<u8>; 4] = [
            vec![1, 0],                                  // short length
            [9i32.to_le_bytes().as_slice(), b"abc"].concat(),
            [(-4i32).to_le_bytes().as_slice(), &[0; 4]].concat(),
            i32::MIN.to_le_bytes().to_vec(),
        ];
        for bytes in cases {
            let mut cursor = 0;
            assert!(decode_fstring(&bytes, &mut cursor).is_err(), "{bytes:?} decoded");
        }
    }

    /// An ASCII and a UTF-16 `FString`, each cut at any length, are refused.
    #[test]
    fn an_fstring_cut_at_any_length_is_refused() {
        for text in ["abc", "x\u{e9}y"] {
            let bytes = encode_fstring(text).unwrap();
            assert_eq!(decode_fstring(&bytes, &mut 0).unwrap(), text);
            for length in 0..bytes.len() {
                assert!(decode_fstring(&bytes[..length], &mut 0).is_err(), "{text} cut to {length}");
            }
        }
    }
}
