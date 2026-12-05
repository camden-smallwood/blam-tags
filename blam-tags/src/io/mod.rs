//! Low-level readers/writers shared across every module: primitive
//! fixed-width integers, fixed-size byte arrays, and the 12-byte tag chunk
//! header plus its content helper. Everything on the tag-file wire is
//! either a primitive, a fixed-width array, or a `TagChunkHeader` + payload,
//! so callers never touch `read_exact` directly.
//!
//! **Byte order:** integers can be either little-endian (PC / MCC, the
//! common case) or big-endian (Xbox 360 / legacy builds). The
//! [`Endian`] enum + dispatching readers ([`read_u16`], [`read_u32`],
//! [`read_u64`]) pick the right byte order at runtime; the
//! `_le` and `_be` variants are the internal implementations and only
//! get called directly from the dispatchers + endian detection.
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
pub(crate) mod limits;

use std::io::{self, BufReader, Read, Seek, Write};

use crate::error::TagReadError;

/// Wire byte order. Carried at the top of every read function so the
/// dispatching primitive helpers ([`read_u16`], [`read_u32`], etc.)
/// pick the right `from_le_bytes` / `from_be_bytes` path.
///
/// Detected once per file in [`crate::TagFile::read`] by peeking the
/// fixed `BLAM` signature in both orientations, then threaded through
/// the entire read tree. The value is also stored on the parsed
/// [`crate::TagFile`]: the classic writers keep it, while the MCC writer
/// emits little-endian only and refuses a big-endian tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Endian {
    /// Little-endian (PC / MCC). The common case.
    Le,
    /// Big-endian (Xbox 360 / legacy debug builds).
    Be,
}

/// Read a 2-byte big-endian `u16`. Prefer the dispatching [`read_u16`].
fn read_u16_be<R: Read>(reader: &mut std::io::BufReader<R>) -> io::Result<u16> {
    let mut buffer = [0u8; size_of::<u16>()];
    reader.read_exact(&mut buffer)?;
    Ok(u16::from_be_bytes(buffer))
}

/// Read a 2-byte little-endian `u16`. Prefer the dispatching [`read_u16`].
fn read_u16_le<R: Read>(reader: &mut std::io::BufReader<R>) -> io::Result<u16> {
    let mut buffer = [0u8; size_of::<u16>()];
    reader.read_exact(&mut buffer)?;
    Ok(u16::from_le_bytes(buffer))
}

/// Read a 4-byte big-endian `u32`. Prefer the dispatching [`read_u32`].
fn read_u32_be<R: Read>(reader: &mut std::io::BufReader<R>) -> io::Result<u32> {
    let mut buffer = [0u8; size_of::<u32>()];
    reader.read_exact(&mut buffer)?;
    Ok(u32::from_be_bytes(buffer))
}

/// Read a 4-byte little-endian `u32`. Prefer the dispatching [`read_u32`].
fn read_u32_le<R: Read>(reader: &mut std::io::BufReader<R>) -> io::Result<u32> {
    let mut buffer = [0u8; size_of::<u32>()];
    reader.read_exact(&mut buffer)?;
    Ok(u32::from_le_bytes(buffer))
}

/// Read an 8-byte big-endian `u64`. Prefer the dispatching [`read_u64`].
fn read_u64_be<R: Read>(reader: &mut std::io::BufReader<R>) -> io::Result<u64> {
    let mut buffer = [0u8; size_of::<u64>()];
    reader.read_exact(&mut buffer)?;
    Ok(u64::from_be_bytes(buffer))
}

/// Read an 8-byte little-endian `u64`. Prefer the dispatching [`read_u64`].
fn read_u64_le<R: Read>(reader: &mut std::io::BufReader<R>) -> io::Result<u64> {
    let mut buffer = [0u8; size_of::<u64>()];
    reader.read_exact(&mut buffer)?;
    Ok(u64::from_le_bytes(buffer))
}

/// Read a 2-byte `u16` in the file's wire endian.
#[inline]
pub fn read_u16<R: Read>(reader: &mut BufReader<R>, endian: Endian) -> io::Result<u16> {
    match endian {
        Endian::Le => read_u16_le(reader),
        Endian::Be => read_u16_be(reader),
    }
}

/// Read a 4-byte `u32` in the file's wire endian.
#[inline]
pub fn read_u32<R: Read>(reader: &mut BufReader<R>, endian: Endian) -> io::Result<u32> {
    match endian {
        Endian::Le => read_u32_le(reader),
        Endian::Be => read_u32_be(reader),
    }
}

/// Read an 8-byte `u64` in the file's wire endian.
#[inline]
pub fn read_u64<R: Read>(reader: &mut BufReader<R>, endian: Endian) -> io::Result<u64> {
    match endian {
        Endian::Le => read_u64_le(reader),
        Endian::Be => read_u64_be(reader),
    }
}

/// Read exactly `N` bytes into a fixed-size array. Used for
/// byte-string fields (guids, inline pads, ascii buffers) where byte
/// order isn't meaningful.
pub fn read_u8_array<R: Read, const N: usize>(
    reader: &mut std::io::BufReader<R>,
) -> io::Result<[u8; N]> {
    let mut buffer = [0u8; N];
    reader.read_exact(&mut buffer)?;
    Ok(buffer)
}

/// Read a 16-byte struct GUID, in the byte order the reading side means it.
///
/// A GUID is four 32-bit words, not sixteen loose bytes, so a big-endian tag
/// stores each of them the other way round. Read as raw bytes it never equals
/// the same struct's GUID in a little-endian tag, and a GUID that never matches
/// is worse than no GUID at all: it is the identity key the converter uses to
/// decide two structs are the same type, and every big-endian struct was
/// failing that test against its own PC counterpart.
pub fn read_guid<R: Read>(
    reader: &mut std::io::BufReader<R>,
    endian: crate::Endian,
) -> io::Result<[u8; 16]> {
    let mut guid: [u8; 16] = read_u8_array(reader)?;
    if endian == crate::Endian::Be {
        for word in guid.as_chunks_mut::<4>().0.iter_mut() {
            word.reverse();
        }
    }
    Ok(guid)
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
/// size (4 bytes LE). Mirrors `read_chunk_header`.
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
/// `content.len()`. The read side is `read_leaf_chunk`, for chunks whose
/// payload is carried verbatim.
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

/// Read a version-0 chunk whose payload is carried verbatim, checking its
/// signature (`expected_sig`) and version, and return the payload.
///
/// `end` is the offset the payload must finish by — the end of the enclosing
/// chunk, or of the input — so a size field larger than what is left is an
/// error rather than an allocation.
pub(crate) fn read_leaf_chunk<R: Read + Seek>(
    reader: &mut std::io::BufReader<R>,
    expected_sig: [u8; 4],
    chunk: &'static str,
    endian: Endian,
    end: u64,
) -> Result<Vec<u8>, TagReadError> {
    let header = read_validated_chunk_header(reader, expected_sig, chunk, endian)?;
    read_bounded_bytes(reader, header.size as u64, end, chunk)
}

/// Fail with [`TagReadError::SizeExceedsInput`] unless `size` bytes fit
/// between the reader's position and `end`. Every count or size read from a
/// file passes through here (or [`bounded_capacity`]) before anything is
/// allocated for it: a tiny file can claim gigabytes, and an allocation that
/// large aborts the process instead of returning an error.
pub(crate) fn ensure_available<R: Seek>(
    reader: &mut R,
    size: u64,
    end: u64,
    chunk: &'static str,
) -> Result<(), TagReadError> {
    let available = end.saturating_sub(reader.stream_position()?);
    if size > available {
        return Err(TagReadError::SizeExceedsInput { chunk, size, available });
    }
    Ok(())
}

/// Read `size` bytes, after checking with [`ensure_available`] that they are
/// there.
pub(crate) fn read_bounded_bytes<R: Read + Seek>(
    reader: &mut R,
    size: u64,
    end: u64,
    chunk: &'static str,
) -> Result<Vec<u8>, TagReadError> {
    ensure_available(reader, size, end, chunk)?;
    let mut content = vec![0u8; size as usize];
    reader.read_exact(&mut content)?;
    Ok(content)
}

/// The end offset of a chunk whose payload starts at `start` and runs
/// `size` bytes, checked to lie within `end` (the enclosing chunk's end or
/// the input's).
pub(crate) fn bounded_chunk_end(
    start: u64,
    size: u32,
    end: u64,
    chunk: &'static str,
) -> Result<u64, TagReadError> {
    let chunk_end = start + size as u64;
    if chunk_end > end {
        return Err(TagReadError::SizeExceedsInput {
            chunk,
            size: size as u64,
            available: end.saturating_sub(start),
        });
    }
    Ok(chunk_end)
}

/// The length of everything `reader` holds, leaving it at offset 0.
pub(crate) fn stream_len<R: Seek>(reader: &mut R) -> io::Result<u64> {
    let position = reader.stream_position()?;
    let len = reader.seek(io::SeekFrom::End(0))?;
    reader.seek(io::SeekFrom::Start(position))?;
    Ok(len)
}

//================================================================================
// Typed-error chunk-header readers. These return
// `Result<_, TagReadError>` so the read-side modules can propagate
// `?` cleanly into their own typed-error returns.
//================================================================================

/// Read a 12-byte chunk header without any signature/version validation.
/// Lower-level than [`read_validated_chunk_header`]; used by callers
/// that need to peek a chunk before deciding how to dispatch.
pub(crate) fn read_chunk_header<R: Read>(
    reader: &mut BufReader<R>,
    endian: Endian,
) -> Result<TagChunkHeader, TagReadError> {
    let mut buf = [0u8; 12];
    reader.read_exact(&mut buf)?;
    let (sig, ver, sz) = match endian {
        Endian::Le => (
            u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]),
            u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]),
            u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]),
        ),
        Endian::Be => (
            u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]),
            u32::from_be_bytes([buf[4], buf[5], buf[6], buf[7]]),
            u32::from_be_bytes([buf[8], buf[9], buf[10], buf[11]]),
        ),
    };
    Ok(TagChunkHeader { signature: sig, version: ver, size: sz })
}

/// Read a 12-byte chunk header, validate that its signature matches
/// `expected_sig` and that its version is `0`. Returns the parsed
/// header on success.
///
/// Most chunks in the format use version 0; for the few that don't
/// (`blay`, `tgly`, `bdat`) or whose signature is only known at run time
/// (the outer stream chunk), use [`read_expected_chunk_header`].
pub(crate) fn read_validated_chunk_header<R: Read + Seek>(
    reader: &mut BufReader<R>,
    expected_sig: [u8; 4],
    chunk: &'static str,
    endian: Endian,
) -> Result<TagChunkHeader, TagReadError> {
    read_expected_chunk_header(reader, u32::from_be_bytes(expected_sig), 0, chunk, endian)
}

/// Read a 12-byte chunk header and validate its signature (packed as the
/// chunk constants are, `u32::from_be_bytes(*b"....")`) and its version.
/// Errors name the chunk as `chunk`.
pub(crate) fn read_expected_chunk_header<R: Read + Seek>(
    reader: &mut BufReader<R>,
    signature: u32,
    version: u32,
    chunk: &'static str,
    endian: Endian,
) -> Result<TagChunkHeader, TagReadError> {
    let offset = reader.stream_position()?;
    let header = read_chunk_header(reader, endian)?;
    if header.signature != signature {
        return Err(TagReadError::BadChunkSignature {
            offset,
            expected: signature.to_be_bytes(),
            got: header.signature.to_be_bytes(),
        });
    }
    if header.version != version {
        return Err(TagReadError::BadChunkVersion { chunk, version: header.version });
    }
    Ok(header)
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

/// Validate that a chunk read finished at exactly the offset its
/// header's size field implied.
pub(crate) fn check_chunk_end<R: Seek>(
    reader: &mut R,
    chunk: &'static str,
    started_at: u64,
    expected_size: u32,
) -> Result<(), TagReadError> {
    let ended_at = reader.stream_position()?;
    let expected_end = started_at + expected_size as u64;
    if ended_at != expected_end {
        return Err(TagReadError::ChunkSizeMismatch {
            chunk,
            started_at,
            ended_at,
            expected_end,
        });
    }
    Ok(())
}

/// Checked reads from a byte slice at an offset, for formats read whole
/// into memory rather than streamed.
// Some readers are used only by feature-gated formats (Halo 5, audio).
#[cfg_attr(not(all(feature = "halo5", feature = "audio")), allow(dead_code))]
pub(crate) mod slice {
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
}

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
