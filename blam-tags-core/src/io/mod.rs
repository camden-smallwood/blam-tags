//! Low-level reading and writing shared across every module: the 12-byte tag
//! chunk header, byte order, and the writers of chunks. Reading is
//! [`slice::Cursor`]'s: a tag file is read whole into memory and taken apart
//! from there.
//!
//! **Byte order:** integers can be either little-endian (PC / MCC, the
//! common case) or big-endian (Xbox 360 / legacy builds). A cursor carries the
//! [`Endian`] of what it reads.
//!
//! **Chunk signatures** are 4 ASCII bytes packed into a `u32` as if
//! read big-endian (e.g. `u32::from_be_bytes(*b"tgst")` is the canonical
//! form), so matching a signature in source reads naturally as the tag
//! it represents. On disk the same bytes are written in the file's
//! endian. For LE files, `to_le_bytes` of a BE-packed u32 reverses the
//! memory order and re-emits the ASCII in source order; for BE files,
//! `to_be_bytes` writes the ASCII bytes directly. Either way, reading
//! with the matching endian recovers the same BE-packed u32 — so
//! downstream signature comparisons work regardless of file endian.
//!
//! **Replacing files** on disk goes through [`atomic`]: a temp file beside
//! the target, flushed, synced and checked before it is committed.

pub mod atomic;
pub mod limits;

use std::io::Write;

use crate::error::TagReadError;

/// Wire byte order, carried by every [`slice::Cursor`].
///
/// Detected once per file in [`crate::TagFile::read`] by peeking the
/// fixed `BLAM` signature in both orientations. The value is also stored on
/// the parsed [`crate::TagFile`]: the classic writers keep it, while the MCC
/// writer emits little-endian only and refuses a big-endian tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Endian {
    /// Little-endian (PC / MCC). The common case.
    Le,
    /// Big-endian (Xbox 360 / legacy debug builds).
    Be,
}

/// Parse a struct GUID written as 32 hex digits, as the definitions JSON
/// writes them. `None` for any other length or a non-hex character; the
/// digits are read as bytes, so a non-ASCII string is refused instead of
/// being sliced at a character boundary. Whether an all-zero GUID means
/// "none" is the caller's call.
pub fn parse_guid_hex(text: &str) -> Option<[u8; 16]> {
    let bytes = text.as_bytes();
    if bytes.len() != 32 {
        return None;
    }
    let digit = |byte: u8| char::from(byte).to_digit(16);
    let mut guid = [0u8; 16];
    for (out, pair) in guid.iter_mut().zip(bytes.as_chunks::<2>().0.iter()) {
        *out = u8::try_from(digit(pair[0])? * 16 + digit(pair[1])?).ok()?;
    }
    Some(guid)
}

/// 12-byte on-disk header that prefixes every tag chunk.
///
/// The layout is three `u32`s, signature, version and size, in the file's
/// byte order (read through [`Endian`]).
/// Each of the live writer paths uses dedicated helpers rather than
/// constructing this struct — it's what the reader produces.
#[derive(Debug)]
pub struct TagChunkHeader {
    /// Four ASCII bytes packed into a `u32`. See the module docs for the
    /// BE-pack / LE-emit convention.
    pub signature: u32,
    /// Per-chunk-type version. Usage varies: `tgly` carries the layout
    /// version (2/3), `bdat` is always 1, `tgst` has the hypothesis that
    /// it always equals `size`, and most leaf chunks are 0. Hypotheses
    /// are asserted at read time; see the individual read sites.
    pub version: u32,
    /// Payload byte count. Excludes the 12-byte header itself.
    pub size: u32,
}

/// Write a 12-byte chunk header: signature (4 bytes LE) + version (4 bytes LE) +
/// size (4 bytes LE). Mirrors [`slice::Cursor::chunk_header`].
pub fn write_tag_chunk_header<W: Write>(
    writer: &mut W,
    signature: u32,
    version: u32,
    size: u32,
) -> std::io::Result<()> {
    writer.write_all(&signature.to_le_bytes())?;
    writer.write_all(&version.to_le_bytes())?;
    writer.write_all(&size.to_le_bytes())?;
    Ok(())
}

/// Write a chunk header followed by its payload bytes. Size is taken from
/// `content.len()`. The read side is [`slice::Cursor::expect_chunk`].
pub fn write_tag_chunk_content<W: Write>(
    writer: &mut W,
    signature: u32,
    version: u32,
    content: &[u8],
) -> std::io::Result<()> {
    write_tag_chunk_header(writer, signature, version, content.len() as u32)?;
    writer.write_all(content)?;
    Ok(())
}

/// Open a chunk in `out`: its header, with a size of zero for
/// [`end_tag_chunk`] to fill in once the payload has been written after it.
/// Returns where the chunk starts.
///
/// Nested chunks are written straight into the one buffer this way. Writing
/// each into its own `Vec` and copying that into its parent re-copied every
/// byte once per level of nesting.
pub(crate) fn begin_tag_chunk(out: &mut Vec<u8>, signature: u32, version: u32) -> usize {
    let start = out.len();
    out.extend_from_slice(&signature.to_le_bytes());
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    start
}

/// Close the chunk [`begin_tag_chunk`] opened at `start`: patch its size to
/// cover everything written after its header. Returns that size.
pub(crate) fn end_tag_chunk(out: &mut [u8], start: usize) -> u32 {
    let size = (out.len() - start - 12) as u32;
    out[start + 8..start + 12].copy_from_slice(&size.to_le_bytes());
    size
}

/// Validate that a header's count field matches the count derived
/// from `payload_size / entry_size`. Returns
/// [`TagReadError::CountMismatch`] when they disagree.
pub(crate) fn check_count_matches_size(
    chunk: &'static str,
    header_count: u32,
    payload_size: u32,
    entry_size: u32,
) -> Result<(), TagReadError> {
    let derived = payload_size / entry_size;
    if header_count != derived {
        return Err(TagReadError::CountMismatch {
            chunk,
            header_count,
            derived_count: derived,
        });
    }
    Ok(())
}

// Some readers are used only by feature-gated formats (Halo 5, audio).
#[cfg_attr(not(all(feature = "halo5", feature = "audio")), allow(dead_code))]
pub mod slice;

#[cfg(test)]
mod guid_text_tests {
    use super::parse_guid_hex;

    #[test]
    fn a_guid_with_non_ascii_or_signed_digits_is_refused_rather_than_sliced() {
        assert_eq!(parse_guid_hex(&"é".repeat(16)), None);
        assert_eq!(parse_guid_hex(&format!("+1{}", "0".repeat(30))), None);
        assert_eq!(parse_guid_hex(&"0".repeat(31)), None);
        let guid = parse_guid_hex("411d27e578471259100c498a81d58751").expect("hex");
        assert_eq!(guid[0], 0x41);
        assert_eq!(guid[15], 0x51);
    }
}
