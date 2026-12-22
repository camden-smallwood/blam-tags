//! Read-path errors.
//!
//! [`TagReadError`] is the typed error returned by every read-path
//! entry point — [`crate::TagFile::read`], [`crate::TagLayout::read`],
//! and the internal stream/chunk parsers. Each variant carries enough
//! context (offsets, expected/actual values, chunk names) to
//! diagnose a malformed tag without re-running with prints.
//!
//! The enum is `#[non_exhaustive]` — variants may be added in future
//! versions as we encounter new corruption modes. Match with a
//! catch-all arm.
//!
//! Schema-import errors live separately in
//! [`crate::TagSchemaError`] — that's the JSON-schema path, not the
//! binary tag-file path.

use std::error::Error;
use std::fmt;

use crate::io::slice::OutOfBounds;

/// All failures that can happen while reading a tag file or its
/// embedded layout. Variants are categorised by the kind of
/// corruption they describe; see each one's doc for the precise
/// trigger.
#[non_exhaustive]
#[derive(Debug)]
pub enum TagReadError {
    /// Underlying I/O failure — short read, bad descriptor, etc.
    Io(std::io::Error),

    /// A chunk header had the wrong 4-byte signature for its
    /// position. Tag files are heavily structured; an unexpected
    /// signature means the file diverged from the format spec we
    /// understand.
    BadChunkSignature {
        /// Byte offset where the chunk header started.
        offset: u64,
        /// Signature this chunk was expected to carry (ASCII bytes).
        expected: [u8; 4],
        /// Signature actually found on disk (ASCII bytes).
        got: [u8; 4],
    },

    /// An array or trailer in a monolithic index ended in a word other
    /// than its footer.
    UnexpectedFooter {
        /// Which array or trailer the footer closes.
        context: &'static str,
        /// Byte offset of the footer word.
        offset: u64,
        /// Footer expected (ASCII bytes).
        expected: [u8; 4],
        /// Word actually found.
        got: [u8; 4],
    },

    /// A chunk's version number was not one this reader accepts for that
    /// chunk. Most chunks are version 0; among the exceptions, `tgly`
    /// carries the layout's payload version (1..=4), `bdat` is 1, `tgxc`
    /// is 0 or 3, and a `tgst` carries its size in the version slot.
    BadChunkVersion {
        /// Chunk name (e.g. `"blay"`, `"tgft"`, `"blv2"`).
        chunk: &'static str,
        /// Version found on disk.
        version: u32,
    },

    /// A chunk read crossed an offset that didn't match the chunk
    /// header's declared size.
    ChunkSizeMismatch {
        chunk: &'static str,
        /// Offset where the chunk's payload started.
        started_at: u64,
        /// Offset where the parser actually finished reading.
        ended_at: u64,
        /// Offset where the parser was supposed to finish, derived
        /// from the header's `size` field.
        expected_end: u64,
    },

    /// A header field claiming a count of N entries disagreed with
    /// the size of the data following — derived count = size /
    /// entry_size didn't match the header's count.
    CountMismatch {
        chunk: &'static str,
        /// Entry count from the chunk header.
        header_count: u32,
        /// Entry count derived from `payload_size / entry_size`.
        derived_count: u32,
    },

    /// Layout payload version (the `version` field on the layout
    /// chunk's payload header) was outside 1..=4.
    UnsupportedLayoutVersion(u32),

    /// Block-layout sub-version was outside 2..=4.
    ///
    /// Never raised: the layout reader reports any bad layout version as
    /// [`Self::UnsupportedLayoutVersion`]. Kept until the next breaking release.
    #[deprecated(note = "never raised; a bad block-layout version is reported as UnsupportedLayoutVersion")]
    UnsupportedBlockLayoutVersion(u32),

    /// A field carried a type-name string the lib doesn't know how
    /// to dispatch on.
    UnsupportedFieldType {
        type_name: String,
    },

    /// A field type that requires a sub-chunk payload (string_id,
    /// tag_reference, data, api_interop, etc.) was missing one in
    /// the on-disk data.
    ///
    /// Never raised: a missing leaf sub-chunk decodes as an absent value
    /// (`None`) rather than an error. Kept until the next breaking release.
    #[deprecated(note = "never raised; a missing leaf sub-chunk decodes as an absent value")]
    MissingSubChunk {
        /// Field-type name as it appears in the layout's
        /// `string_data` table.
        field_type: &'static str,
    },

    /// A sub-chunk had an unrecognised 4-byte signature for its
    /// position in the parse tree.
    UnknownSubChunkSignature {
        /// Where in the parse tree this sub-chunk was found
        /// (e.g. `"resource chunk"`, `"block element"`).
        context: &'static str,
        signature: [u8; 4],
    },

    /// A monolithic cache's index names a tag it holds no bytes for.
    ///
    /// A `tag_cache` is a build's working store, not an archive: an entry can
    /// name a tag whose data was never written into a partition. Most of a 2011
    /// Reach build's `scenario_lightmap_bsp_data` entries are like this. It is
    /// not a parse failure and nothing on this side can recover the bytes.
    TagHasNoDataInCache {
        /// The tag's name as the index records it.
        name: String,
        /// Its group, as ASCII (e.g. `Lbsp`).
        group: [u8; 4],
    },

    /// A string read from `string_data` (or a tag-reference path)
    /// wasn't valid UTF-8.
    InvalidUtf8 {
        /// Where in the parse tree this string came from
        /// (e.g. `"layout string_data"`, `"tag reference path"`).
        context: &'static str,
    },

    /// A `string_data` offset pointed past end-of-table.
    ///
    /// Never raised: a string lookup past the table returns `None`. Kept until
    /// the next breaking release.
    #[deprecated(note = "never raised; a string lookup past the table returns None")]
    StringOffsetOutOfBounds {
        /// Offset that was requested.
        offset: u32,
        /// Size of the `string_data` table.
        table_size: usize,
    },

    /// A field's `definition` slot indexed past the end of the layout table it
    /// names. The tag's own layout is internally inconsistent, so the field
    /// cannot be resolved — reported rather than panicking, because a shipped tag
    /// really does hit this and a reader must not take the process down.
    LayoutIndexOutOfBounds {
        /// Which layout table was indexed (e.g. `"resource_layouts"`).
        table: &'static str,
        /// Index the field asked for.
        index: u32,
        /// Number of entries the table actually has.
        len: usize,
    },

    /// Two streams of the same kind were found in one tag file.
    /// Tags carry at most one each of `want` / `info` / `assd`. The tag still
    /// opens; see [`crate::TagFile::read_warnings`].
    DuplicateOptionalStream {
        signature: [u8; 4],
    },

    /// File ended before all expected bytes had been read.
    ///
    /// Never raised: end of file surfaces as [`Self::Io`] with
    /// `ErrorKind::UnexpectedEof`, or as [`Self::SizeExceedsInput`] where a
    /// size is checked first. Kept until the next breaking release.
    #[deprecated(note = "never raised; end of file surfaces as Io(UnexpectedEof) or SizeExceedsInput")]
    UnexpectedEof {
        chunk: &'static str,
    },

    /// A size or count in the file asks for more bytes than are left in the
    /// enclosing chunk or the input. Checked before allocating, so a small
    /// malformed file cannot request gigabytes.
    SizeExceedsInput {
        chunk: &'static str,
        /// Bytes the file asked for.
        size: u64,
        /// Bytes actually left.
        available: u64,
    },

    /// The tag's `blay` layout is internally inconsistent: an index past the
    /// end of its table, a struct with no terminator, a struct that contains
    /// itself, nesting deeper than any real layout, or a size that overflows.
    /// Reading the data through it would index out of bounds or recurse
    /// without end, so it is refused as a whole.
    InvalidLayout {
        /// What is wrong, naming the struct, field or table.
        reason: String,
    },

    /// Blocks nest deeper than the reader follows. No shipped layout nests
    /// structs, arrays and blocks more than nine deep; this limit is far
    /// above that and keeps a crafted file from exhausting the stack.
    NestingTooDeep {
        limit: u32,
    },

    /// The main `tag!` stream's root block has no element, so the tag has no
    /// root struct to read.
    EmptyRootBlock,

    /// A monolithic cache data-array entry names a slot past the array's
    /// declared `maximum_count`.
    DatumIndexOutOfRange {
        /// Which array (e.g. `"LruvCache blocks"`).
        context: &'static str,
        index: u32,
        maximum_count: u32,
    },

    /// A count stored as a signed integer is negative.
    NegativeCount {
        context: &'static str,
        count: i32,
    },

    /// A chunk the format requires is absent (e.g. a monolithic
    /// `blob_index.dat` with no `indx`).
    MissingChunk {
        context: &'static str,
        signature: [u8; 4],
    },

    /// A monolithic cache has no tag with this group and name.
    TagNotFound {
        /// Its group, as ASCII (e.g. `bipd`).
        group: [u8; 4],
        name: String,
    },
}

// The deprecated variants still need a message while they exist.
#[allow(deprecated)]
impl fmt::Display for TagReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error reading tag: {e}"),
            Self::BadChunkSignature { offset, expected, got } => write!(
                f,
                "bad chunk signature at offset 0x{offset:X}: expected {}, got {}",
                show_sig(*expected),
                show_sig(*got),
            ),
            Self::UnexpectedFooter { context, offset, expected, got } => write!(
                f,
                "{context} ends at offset 0x{offset:X} in {} where {} was expected",
                show_sig(*got),
                show_sig(*expected),
            ),
            Self::BadChunkVersion { chunk, version } => {
                write!(f, "{chunk:?} chunk has unsupported version {version}")
            }
            Self::ChunkSizeMismatch { chunk, started_at, ended_at, expected_end } => write!(
                f,
                "{chunk:?} chunk size mismatch: started at 0x{started_at:X}, \
                 ended at 0x{ended_at:X}, expected end 0x{expected_end:X}",
            ),
            Self::CountMismatch { chunk, header_count, derived_count } => write!(
                f,
                "{chunk:?} count mismatch: header says {header_count}, \
                 derived from payload size = {derived_count}",
            ),
            Self::UnsupportedLayoutVersion(v) => {
                write!(f, "unsupported layout payload version {v} (expected 1..=4)")
            }
            Self::UnsupportedBlockLayoutVersion(v) => {
                write!(f, "unsupported block-layout sub-version {v} (expected 2..=4)")
            }
            Self::UnsupportedFieldType { type_name } => {
                write!(f, "unsupported field type {type_name:?}")
            }
            Self::MissingSubChunk { field_type } => write!(
                f,
                "field type {field_type:?} requires a sub-chunk payload but none was found",
            ),
            Self::UnknownSubChunkSignature { context, signature } => write!(
                f,
                "unknown sub-chunk signature {} in {context}",
                show_sig(*signature),
            ),
            Self::TagHasNoDataInCache { name, group } => write!(
                f,
                "the build lists {} {name} but kept none of its bytes to read",
                show_sig(*group),
            ),
            Self::InvalidUtf8 { context } => {
                write!(f, "invalid UTF-8 in {context}")
            }
            Self::StringOffsetOutOfBounds { offset, table_size } => write!(
                f,
                "string offset {offset} is past end of string table (size {table_size})",
            ),
            Self::LayoutIndexOutOfBounds { table, index, len } => write!(
                f,
                "layout {table} has {len} entries but a field asked for index {index}",
            ),
            Self::DuplicateOptionalStream { signature } => write!(
                f,
                "duplicate optional stream {} — tags carry at most one each of want / info / assd",
                show_sig(*signature),
            ),
            Self::UnexpectedEof { chunk } => {
                write!(f, "unexpected EOF while reading {chunk:?} chunk")
            }
            Self::SizeExceedsInput { chunk, size, available } => write!(
                f,
                "{chunk:?} asks for {size} bytes but only {available} are left",
            ),
            Self::InvalidLayout { reason } => write!(f, "invalid tag layout: {reason}"),
            Self::NestingTooDeep { limit } => {
                write!(f, "blocks nest more than {limit} deep")
            }
            Self::EmptyRootBlock => f.write_str("the tag's root block has no element"),
            Self::DatumIndexOutOfRange { context, index, maximum_count } => write!(
                f,
                "{context} entry {index} is past the array's maximum count {maximum_count}",
            ),
            Self::NegativeCount { context, count } => write!(f, "{context} count is negative ({count})"),
            Self::MissingChunk { context, signature } => {
                write!(f, "{context} has no {} chunk", show_sig(*signature))
            }
            Self::TagNotFound { group, name } => {
                write!(f, "no {} tag named {name:?} in the cache", show_sig(*group))
            }
        }
    }
}

impl Error for TagReadError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for TagReadError {
    fn from(e: std::io::Error) -> Self { Self::Io(e) }
}

/// A read past the end of bytes held in memory is the short read a file would
/// have given: the kind and text of [`std::io::Read::read_exact`]'s.
impl From<OutOfBounds> for TagReadError {
    fn from(_: OutOfBounds) -> Self {
        Self::Io(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "failed to fill whole buffer"))
    }
}

/// What a tag whose main stream is whole says about damage behind it
/// ([`crate::TagFile::read_warnings`]).
impl TagReadError {
    /// This error with its places counted from `base` bytes further back: the
    /// error of a part of a file, as one of the whole file.
    pub(crate) fn at_base(self, base: u64) -> Self {
        match self {
            Self::BadChunkSignature { offset, expected, got } => {
                Self::BadChunkSignature { offset: offset + base, expected, got }
            }
            Self::UnexpectedFooter { context, offset, expected, got } => {
                Self::UnexpectedFooter { context, offset: offset + base, expected, got }
            }
            Self::ChunkSizeMismatch { chunk, started_at, ended_at, expected_end } => Self::ChunkSizeMismatch {
                chunk,
                started_at: started_at + base,
                ended_at: ended_at + base,
                expected_end: expected_end + base,
            },
            other => other,
        }
    }

    /// The warning for a side stream that starts at `at` in the file and does
    /// not parse for this reason.
    pub(crate) fn damaged_stream_warning(&self, signature: [u8; 4], at: usize) -> String {
        let name = match &signature {
            b"want" => "dependency list",
            b"info" => "import information",
            b"assd" => "asset depot storage",
            _ => "side stream",
        };
        format!(
            "the tag's {name} ({} at 0x{at:X}) is damaged and was not read: {self}; \
             the tag itself is whole, and a save keeps the damaged bytes as they are",
            show_sig(signature),
        )
    }

    /// The warning for the `size` bytes from `at` to the end of the file, which
    /// for this reason are not a side stream.
    pub(crate) fn unknown_tail_warning(&self, at: usize, size: usize) -> String {
        format!(
            "the last {size} bytes of the file, from 0x{at:X}, were not read: {self}; \
             the tag itself is whole, and a save keeps them as they are"
        )
    }
}

/// Render a 4-byte chunk signature as ASCII (e.g. `b"blay"` → `"blay"`).
/// Non-printable bytes are shown as `?`.
fn show_sig(sig: [u8; 4]) -> String {
    let mut s = String::with_capacity(6);
    s.push('"');
    for b in sig {
        if b.is_ascii_graphic() || b == b' ' {
            s.push(b as char);
        } else {
            s.push('?');
        }
    }
    s.push('"');
    s
}
