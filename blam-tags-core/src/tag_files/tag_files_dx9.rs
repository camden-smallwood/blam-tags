//! Classic (Halo CE / Halo 2) loose-tag decoder + encoder.
//!
//! Gen-1/2 tags are *not* MCC self-describing containers: there is no
//! embedded `blay`/`tgly` layout stream and no `tgbl`/`tgst` chunking.
//! The body is flat data laid out depth-first, interpreted entirely by
//! an *external* field definition (synthesized here from a JSON schema
//! via [`crate::tag_files::tag_group_layout::TagLayout::from_json`], ported from the HABT
//! XML layouts).
//!
//! This module owns the classic *encoding*; it borrows the synthesized
//! layout only for structure + field types + nesting. The decoded form
//! is the same `TagBlockData`/`TagStructData` model the MCC reader
//! produces, so the entire downstream API + extractors work unchanged.
//!
//! ## On-disk shape (verified against real MCC CE/H2 bytes + HABT)
//! - 64-byte file header: `group_tag` at offset 36, `engine` word at
//!   offset 60. Every signature is read as a **u32**: CE stores them
//!   big-endian (`blam`), H2 little-endian (`!MLB` == `BLM!` reversed).
//! - The body (everything after the 64-byte header) begins with the
//!   root struct's fixed bytes (`sizeofValue`), followed by all variable
//!   data depth-first.
//! - **tag block** (Bungie's term — never "reflexive"): 12 inline bytes
//!   `count(i32) + pointer(i32) + pointer(i32)` (pointers are runtime
//!   garbage in loose tags). When `count>0`, child elements follow as
//!   `count * element_size` contiguous fixed bytes, *then* each element's
//!   own nested variable data in element order. Halo CE has **no**
//!   per-block tag-block header (that is H2+).
//! - **data reference**: 20 inline bytes (`size` + 4 runtime words),
//!   then `size` blob bytes trailing.
//! - **tag reference**: 16 inline bytes (`group` + ptr + `length` +
//!   tag_id); `group == -1` ⇒ null (no path), else `length+1` trailing
//!   bytes (path + NUL).
//! - **string**: 32 inline bytes, in place (no trailing).
//! - **string id** (H2 only): 4 inline bytes (`pad:u16` + `length:u16`,
//!   big-endian) then `length` trailing bytes.
//!
//! Decoder and encoder share one depth-first traversal and preserve
//! every byte verbatim (fixed bytes in `raw_data`, blobs/paths/children
//! in `sub_chunks`), so read→write is byte-exact by construction.

use std::io::{self, Read, Seek, SeekFrom};
use std::ops::Range;
use std::sync::Arc;

use crate::tag_files::tag_data::{
    ClassicBlockData, ClassicStructHeader, TagBlockData, TagBlockElements, TagStructData, TagSubChunkContent,
    TagSubChunkEntry,
};
use crate::tag_files::tag_field_names::clean_field_name;
use crate::tag_files::tag_fields::TagFieldType;
use crate::tag_files::single_tag_file::{file_bytes, TagContainer, TagFile, TagFileHeader};
use crate::io::Endian;
use crate::io::slice::{self, OutOfBounds};
use crate::tag_files::single_tag_file_layout::SingleTagFileLayoutIdentifier;
use crate::tag_files::tag_group_layout::{AdjustKey, TagFieldLayout, TagLayout};
use crate::tag_files::tag_group_stream_runtime::TagStream;
use crate::tag_files::tag_payload::{TagBytes, TagFileInput, TagPayload};
use crate::tag_files::tag_skim::{SkimmedFile, TagSkim};

/// Which classic engine a tag belongs to. Selects signature byte order
/// and a family of per-field encoding quirks. The four Halo 2 variants
/// are distinguished by the offset-60 engine word (`ambl`/`LAMB`/`MLAB`/
/// `BLM!`, stored little-endian / reversed on disk) — each turns on a
/// different set of "legacy" read rules, matching HABT's
/// `HAS_LEGACY_{HEADER,STRINGS,PADDING}` flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClassicEngine {
    /// Halo 1 / Halo: Combat Evolved (Anniversary). Big-endian signature
    /// words, inline 32-byte strings, no string_id table.
    HaloCe,
    /// Halo: Combat Evolved as its 1999 tools ("Speartest") wrote it. The
    /// file header is Halo CE's, so the bytes do not tell them apart: the
    /// definitions do ([`TagLayout::classic_engine`]). It differs in the body:
    ///
    /// - a block's inline count is 16 bits; the 16 behind it are another
    ///   runtime word (often below the count), kept as read.
    /// - a tag reference is 40 inline bytes and nothing trailing: the group,
    ///   the tag's name in 32 NUL-padded bytes, and a runtime index. A tag is
    ///   known by its group and name; there are no paths.
    /// - bytes a longer earlier save left behind the body stay in the file.
    HaloCeSpeartest,
    /// Halo 2 V1 (`ambl`). 12-byte block/struct headers, 32-byte inline
    /// `old_string_id`, `useless_pad` occupies its real length.
    Halo2V1,
    /// Halo 2 V2 (`LAMB`). 16-byte headers, 32-byte inline
    /// `old_string_id`, `useless_pad` occupies its real length.
    Halo2V2,
    /// Halo 2 V3 (`MLAB`). 16-byte headers, modern (4-byte + trailing)
    /// `old_string_id`, `useless_pad` occupies its real length.
    Halo2V3,
    /// Halo 2 V4 / latest (`BLM!`). The modern MCC form: 16-byte headers,
    /// 4-byte + trailing `old_string_id`, `useless_pad` is 0 bytes.
    Halo2V4,
}

/// The definitions folder (and `_meta.json` game) of the 1999 Halo CE tools'
/// tags ([`ClassicEngine::HaloCeSpeartest`]). It names a form of Halo CE's
/// tags, as the older Halo 2 forms are forms of Halo 2's, so it is no
/// [`GameId`](crate::game::GameId).
pub const SPEARTEST_DEFINITIONS: &str = "haloce_speartest";

impl ClassicEngine {
    /// The engine the tags of a definitions folder are written in; `None` for
    /// a game whose tags are not classic.
    pub fn of_definitions(game: &str) -> Option<ClassicEngine> {
        crate::game::GameId::from_id(game)?.classic_engine()
    }

    /// A stable name for the engine, for output kept as data (bindings,
    /// reports). It does not follow a rename of the variant.
    pub const fn as_str(self) -> &'static str {
        match self {
            ClassicEngine::HaloCe => "HaloCe",
            ClassicEngine::HaloCeSpeartest => "HaloCeSpeartest",
            ClassicEngine::Halo2V1 => "Halo2V1",
            ClassicEngine::Halo2V2 => "Halo2V2",
            ClassicEngine::Halo2V3 => "Halo2V3",
            ClassicEngine::Halo2V4 => "Halo2V4",
        }
    }

    /// Numeric body fields (ints/floats/counts/lengths) byte order.
    /// **CE is big-endian** (MCC's CE tag set is the CEA / Xbox-360
    /// PowerPC-derived form — HABT reads H1 with `file_endian=">"`).
    /// **H2 is little-endian** (x86).
    pub fn body_endian(self) -> Endian {
        match self {
            ClassicEngine::HaloCe | ClassicEngine::HaloCeSpeartest => Endian::Be,
            _ => Endian::Le,
        }
    }

    /// Whether a tag reference holds its tag's name inline, in
    /// [`INLINE_NAME`] bytes behind the group.
    fn inline_references(self) -> bool {
        matches!(self, ClassicEngine::HaloCeSpeartest)
    }

    /// The element count in a block's inline words.
    fn block_count(self, raw: &[u8], at: usize, endian: Endian) -> Result<usize, OutOfBounds> {
        match self {
            ClassicEngine::HaloCeSpeartest => slice::u16_at(raw, at, endian).map(usize::from),
            _ => slice::u32_at(raw, at, endian).map(|count| count as usize),
        }
    }

    fn put_block_count(self, raw: &mut [u8], at: usize, count: usize, endian: Endian) {
        match self {
            ClassicEngine::HaloCeSpeartest => slice::put_u16(raw, at, count as u16, endian),
            _ => slice::put_u32(raw, at, count as u32, endian),
        }
    }

    /// Any of the four Halo 2 variants (i.e. not Halo CE).
    pub fn is_halo2(self) -> bool {
        !matches!(self, ClassicEngine::HaloCe | ClassicEngine::HaloCeSpeartest)
    }

    /// Block/struct headers are the 12-byte legacy form (`4s2hi`:
    /// version + count are `i16`) instead of the 16-byte `4s3i` form.
    /// Only Halo 2 V1 (`ambl`).
    fn legacy_header(self) -> bool {
        matches!(self, ClassicEngine::Halo2V1)
    }

    /// `old_string_id` is a 32-byte inline null-terminated string (like a
    /// CE `string`) rather than a 4-byte length + trailing bytes. Halo 2
    /// V1/V2 (`ambl`/`LAMB`).
    fn legacy_strings(self) -> bool {
        matches!(self, ClassicEngine::Halo2V1 | ClassicEngine::Halo2V2)
    }

    /// `useless_pad` fields occupy their real `length` on disk rather than
    /// 0 bytes. Halo 2 V1/V2/V3 (`ambl`/`LAMB`/`MLAB`).
    fn legacy_padding(self) -> bool {
        matches!(
            self,
            ClassicEngine::Halo2V1 | ClassicEngine::Halo2V2 | ClassicEngine::Halo2V3
        )
    }
}

/// Errors raised while decoding a classic tag body.
#[derive(Debug)]
pub enum ClassicError {
    /// The file is shorter than the 64-byte classic header.
    ShortHeader,
    /// The offset-60 engine word isn't a recognized classic engine —
    /// the caller should route to the MCC reader instead.
    NotClassic,
    /// Ran off the end of the body while reading a fixed/variable region.
    UnexpectedEof {
        context: &'static str,
        need: usize,
        have: usize,
    },
    /// Body had trailing bytes the layout-driven walk never consumed.
    TrailingBytes { consumed: usize, total: usize },
    /// A block declared more element bytes than the body had left. Carries the
    /// block's name and the header's own `count`/`element_size`, because the
    /// product alone cannot say which of the two is wrong.
    ShortBlock {
        block: String,
        count: usize,
        elem_size: usize,
        need: usize,
        have: usize,
        /// Body offset the elements were to be read from. The value that makes
        /// this diagnosable: a plausible `count`/`elem_size` pair read a byte or
        /// two off yields an implausible one, so the offset says where to look.
        at: usize,
    },
    /// A block/struct header's `count`/`element_size` pair is implausible
    /// (count*size overflows, or a nonzero count with a zero element
    /// size). Almost always a cursor desync that read garbage as a
    /// header — caught here so a single tag fails cleanly instead of
    /// driving `Vec::with_capacity(count)` into a multi-gigabyte alloc.
    CorruptBlockHeader { count: usize, elem_size: usize },
    /// A Halo 2 tag whose root block header declares no element, so there is
    /// no root struct to read.
    EmptyRootBlock,
    /// A file of 4 GB or more, which no size or count in a tag can describe.
    FileTooLarge { total: usize },
}

/// A fixed-region read past the end of the bytes it was given.
impl From<OutOfBounds> for ClassicError {
    fn from(error: OutOfBounds) -> Self {
        ClassicError::UnexpectedEof {
            context: "fixed field",
            need: error.size,
            have: error.length.saturating_sub(error.offset),
        }
    }
}

impl std::fmt::Display for ClassicError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ClassicError::ShortHeader => write!(f, "file shorter than 64-byte classic header"),
            ClassicError::NotClassic => write!(f, "not a classic (CE/H2) tag header"),
            ClassicError::EmptyRootBlock => write!(f, "the tag's root block has no element"),
            ClassicError::FileTooLarge { total } => {
                write!(f, "a tag file of 4 GB or more cannot be read (this one is {total} bytes)")
            }
            ClassicError::UnexpectedEof { context, need, have } => {
                write!(f, "unexpected EOF reading {context}: need {need} bytes, have {have}")
            }
            ClassicError::TrailingBytes { consumed, total } => {
                write!(f, "layout walk consumed {consumed} of {total} body bytes")
            }
            ClassicError::ShortBlock { block, count, elem_size, need, have, at } => write!(
                f,
                "block {block:?} at body offset {at} wants {count} x {elem_size} = {need} bytes but only {have} remain",
            ),
            ClassicError::CorruptBlockHeader { count, elem_size } => {
                write!(f, "corrupt block header: count={count} element_size={elem_size}")
            }
        }
    }
}

impl std::error::Error for ClassicError {}

/// The 64-byte classic tag-file header.
#[derive(Debug, Clone)]
pub struct ClassicHeader {
    /// Logical group tag (e.g. `b"bitm"`), un-reversed.
    pub group_tag: [u8; 4],
    /// Logical engine signature (e.g. `b"blam"`, `b"BLM!"`), un-reversed.
    pub engine: [u8; 4],
    /// The group version, at offset 56. The classic container has no
    /// separate tag-file format version.
    pub version: u16,
    /// Stored body checksum (offset 40). `0xFFFFFFFF` is the
    /// "unchecksummed" sentinel some HEK tags ship with.
    pub checksum: u32,
}

impl ClassicHeader {
    /// Parse the 64-byte header and classify the engine from the offset-60
    /// signature word. Returns `None` if the signature isn't a known
    /// classic engine (so the caller can fall through to the MCC reader).
    pub fn parse(bytes: &[u8]) -> Option<(ClassicHeader, ClassicEngine)> {
        if bytes.len() < 64 {
            return None;
        }
        let raw_engine: [u8; 4] = slice::bytes_at(bytes, 60).ok()?;
        let raw_group: [u8; 4] = slice::bytes_at(bytes, 36).ok()?;

        // Read the engine word as a u32 in both orders and match against
        // the known classic engines. The matching order tells us how the
        // engine stores all its signature words.
        let be = u32::from_be_bytes(raw_engine);
        let le = u32::from_le_bytes(raw_engine);

        // CE: big-endian "blam". H2: little-endian — the on-disk word
        // reversed (== `le.to_be_bytes()`) gives the logical engine tag.
        // Each H2 logical tag selects a sub-version with its own legacy
        // read rules: ambl=V1, LAMB=V2, MLAB=V3, BLM!=V4 (latest/MCC).
        let (engine, group_tag, eng_le) = if be == u32::from_be_bytes(*b"blam") {
            (ClassicEngine::HaloCe, raw_group, false)
        } else {
            let h2 = match &le.to_be_bytes() {
            b"ambl" => Some(ClassicEngine::Halo2V1),
            b"LAMB" => Some(ClassicEngine::Halo2V2),
            b"MLAB" => Some(ClassicEngine::Halo2V3),
            b"BLM!" => Some(ClassicEngine::Halo2V4),
            _ => None,
        }?;
            // Reverse the on-disk (little-endian) bytes to get logical order.
            let mut g = raw_group;
            g.reverse();
            (h2, g, true)
        };

        let engine_logical = if eng_le {
            let mut e = raw_engine;
            e.reverse();
            e
        } else {
            raw_engine
        };

        // Version + checksum word byte order matches the engine's
        // signature order: CE big-endian, H2 little-endian.
        let words = match engine {
            ClassicEngine::HaloCe => Endian::Be,
            _ => Endian::Le,
        };
        let version = slice::u16_at(bytes, 56, words).ok()?;
        let checksum = slice::u32_at(bytes, 40, words).ok()?;
        Some((
            ClassicHeader { group_tag, engine: engine_logical, version, checksum },
            engine,
        ))
    }
}

/// The size of the header in front of a classic tag's body.
const HEADER_SIZE: usize = 64;

/// The width of a tag's name in a Speartest reference and file header, with
/// its NUL.
const INLINE_NAME: usize = 32;
/// Where a Speartest file header holds the tag's name.
const HEADER_NAME: Range<usize> = 4..4 + INLINE_NAME;

/// The payload of an inline (Speartest) reference: the group, and the name
/// with its NUL if it has one.
fn inline_reference(raw: &[u8], at: usize) -> Result<Vec<u8>, OutOfBounds> {
    let field = slice::bytes(raw, at, 4 + INLINE_NAME)?;
    let mut payload = field[..4].to_vec();
    let name = field[4..].split(|&byte| byte == 0).next().unwrap_or_default();
    if payload != [0xFF; 4] && !name.is_empty() {
        payload.extend_from_slice(name);
        payload.push(0);
    }
    Ok(payload)
}

/// The name a Speartest tag saved at `path` has: the file's, as every tag
/// those tools wrote. An error if it does not fit the header.
pub(crate) fn speartest_name(path: &std::path::Path) -> io::Result<[u8; INLINE_NAME]> {
    let name = path.file_name().and_then(|name| name.to_str()).unwrap_or_default();
    if name.is_empty() || name.len() >= INLINE_NAME {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("a Speartest tag's name is 1 to {} bytes, and {name:?} is {}", INLINE_NAME - 1, name.len()),
        ));
    }
    let mut bytes = [0; INLINE_NAME];
    bytes[..name.len()].copy_from_slice(name.as_bytes());
    Ok(bytes)
}

/// The tag's name in a Speartest file header.
pub(crate) fn header_name(header: &[u8]) -> Option<String> {
    let name = header.get(HEADER_NAME)?.split(|&byte| byte == 0).next()?;
    Some(String::from_utf8_lossy(name).into_owned())
}

/// Put a tag's name in a Speartest file header.
pub(crate) fn set_header_name(file: &mut [u8], name: &[u8; INLINE_NAME]) {
    if let Some(at) = file.get_mut(HEADER_NAME) {
        at.copy_from_slice(name);
    }
}

/// What of an edited Speartest tag its file cannot hold: a reference to a name
/// that does not fit its 32 bytes, or a block of more elements than 16 bits
/// count. Everything else a classic tag can hold is written as it is.
pub(crate) fn check_speartest(layout: &TagLayout, block: &TagBlockData) -> io::Result<()> {
    fn check_struct(layout: &TagLayout, element: &TagStructData) -> io::Result<()> {
        element.sub_chunks.iter().try_for_each(|entry| match &entry.content {
            TagSubChunkContent::TagReference(p) if p.len() > 4 + INLINE_NAME => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "a Speartest reference holds a name of up to {} bytes, and {:?} is {}",
                    INLINE_NAME - 1,
                    String::from_utf8_lossy(&p[4..p.len() - 1]),
                    p.len() - 5
                ),
            )),
            TagSubChunkContent::Block(block) => check_speartest(layout, block),
            TagSubChunkContent::Struct(child) => check_struct(layout, child),
            TagSubChunkContent::Array(elements) => elements.iter().try_for_each(|child| check_struct(layout, child)),
            _ => Ok(()),
        })
    }
    if block.elements.len() > usize::from(u16::MAX) {
        let name = layout.get_string(layout.block_layouts[block.block_index as usize].name_offset).unwrap_or("?");
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("a Speartest block holds up to {} elements, and {name:?} has {}", u16::MAX, block.elements.len()),
        ));
    }
    block.elements.iter().try_for_each(|element| check_struct(layout, element))
}

/// A forward-only cursor over the classic tag body. A bitmap skim has two
/// buffers separated by the omitted root data; only `data_payload` may advance
/// across that gap. Positions are counted from the start of the body.
struct Cursor<'a> {
    file: &'a TagBytes,
    tail: Option<&'a TagBytes>,
    body_at: usize,
    pos: usize,
}

impl<'a> Cursor<'a> {
    /// A cursor over the body that starts at `body_at` in `file`; an empty one
    /// if the file ends before that.
    fn new(file: &'a TagBytes, body_at: usize) -> Self {
        Cursor { file, tail: None, body_at: body_at.min(file.len()), pos: 0 }
    }

    /// Where the next read starts.
    fn pos(&self) -> usize {
        self.pos
    }

    fn len(&self) -> usize {
        self.tail.map_or(self.file.len(), |tail| tail.at() as usize + tail.len()) - self.body_at
    }

    /// The backing bytes of one contiguous range, and its place in them.
    fn backing(&self, range: Range<usize>) -> (&'a TagBytes, Range<usize>) {
        let start = self.body_at + range.start;
        let end = self.body_at + range.end;
        if let Some(tail) = self.tail {
            let at = tail.at() as usize;
            if start >= at {
                return (tail, start - at..end - at);
            }
        }
        (self.file, start..end)
    }

    fn bytes(&self, len: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(len).filter(|&end| end <= self.len())?;
        let (buffer, range) = self.backing(self.pos..end);
        buffer.get(range)
    }

    /// A range of the body, as a payload: a large one stays in the file.
    fn payload(&self, range: Range<usize>) -> TagPayload {
        let (buffer, range) = self.backing(range);
        TagPayload::of_file(buffer, range)
    }

    fn take(&mut self, n: usize, context: &'static str) -> Result<&'a [u8], ClassicError> {
        let bytes = self.bytes(n).ok_or_else(|| ClassicError::UnexpectedEof {
            context, need: n, have: self.len() - self.pos,
        })?;
        self.pos += n;
        Ok(bytes)
    }

    fn data_payload(&mut self, len: usize) -> Result<TagPayload, ClassicError> {
        let pos = self.pos;
        let at = (self.body_at + pos) as u64;
        if len > TagSkim::PAYLOAD
            && at >= self.file.len() as u64
            && self.tail.is_some_and(|tail| at + len as u64 <= tail.at())
        {
            self.pos += len;
            return Ok(TagPayload::Passed { at, len: len as u32 });
        }
        self.take(len, "data blob")?;
        Ok(self.payload(pos..self.pos))
    }

    /// The little-endian `u32` at the position, without moving it.
    fn peek_u32_le(&self) -> Option<u32> {
        slice::u32_at(self.bytes(4)?, 0, Endian::Le).ok()
    }

    /// Whether the next `len + 1` bytes are a tag path: `len` printable
    /// characters, then a NUL.
    fn holds_path(&self, len: usize) -> bool {
        len.checked_add(1)
            .and_then(|size| self.bytes(size))
            .is_some_and(|bytes| bytes.split_last().is_some_and(|(nul, path)| *nul == 0 && is_printable_path(path)))
    }
}

/// Whether a stored path is the printable ASCII the reader takes as a path
/// after a `NONE` group (see `Cursor::holds_path`).
fn is_printable_path(path: &[u8]) -> bool {
    path.iter().all(|byte| (0x20..0x7f).contains(byte))
}

/// Whether a reference payload (`group + path + NUL`) puts its path on disk.
/// The reader only takes a path after a `NONE` group when it is printable,
/// so the writer must agree: a `NONE` reference with any other path is
/// written as a canonical null, or the reader would skip bytes the writer
/// wrote and read everything after from the wrong place.
fn reference_path_is_written(payload: &[u8]) -> bool {
    payload.len() > 5
        && (payload[0..4] != [0xFF; 4] || is_printable_path(&payload[4..payload.len() - 1]))
}

/// Resolve a base (latest) struct index to the variant for on-disk
/// `version`, using the layout's per-base version table. Returns `base`
/// for single-version structs, an out-of-range version, or any engine
/// with an empty table (MCC / Halo CE). See
/// [`TagLayout::struct_version_table`].
fn resolve_version_variant(layout: &TagLayout, base: u32, version: u32) -> u32 {
    match layout.struct_version_table.get(base as usize) {
        Some(Some(v)) => v.get(version as usize).copied().unwrap_or(base),
        _ => base,
    }
}

/// Extract the `version` field from a 12/16-byte Halo 2 block/struct
/// header (little-endian): an `i32` at +4 for the modern 16-byte form, an
/// `i16` at +4 for the legacy 12-byte (`4s2hi`) form.
fn header_version(h: &[u8], engine: ClassicEngine) -> u32 {
    let version = if engine.legacy_header() {
        slice::i16_at(h, 4, Endian::Le).map(|v| v as u32)
    } else {
        slice::u32_at(h, 4, Endian::Le)
    };
    // Every header this is given was read whole (12 or 16 bytes).
    version.unwrap_or(0)
}

/// Inverse of [`resolve_version_variant`]: given a block's base struct and
/// the resolved variant its live elements use, find the on-disk version
/// index to stamp into a rebuilt H2 block header. Falls back to 0 (the
/// latest/base variant convention) when there's no version table or the
/// variant isn't found.
fn infer_struct_version(layout: &TagLayout, base: u32, resolved: u32) -> u32 {
    match layout.struct_version_table.get(base as usize) {
        Some(Some(versions)) => versions
            .iter()
            .position(|candidate| *candidate == resolved)
            .map(|index| index as u32)
            .unwrap_or(0),
        _ => 0,
    }
}

#[inline]
fn h2_classic_block_signature() -> [u8; 4] {
    *b"dfbt"
}

/// Build the Halo 2 inline-struct header for a freshly-created tagged
/// struct (one with no preserved `classic_struct_header`). Returns `None`
/// when no header should be written:
///   * non-Halo-2 engines (CE has no inline struct headers),
///   * untagged structs (`struct_tags == 0` — never headered on disk),
///   * a struct whose resolved variant equals the *headerless* default
///     (version 0 → `resolve_version_variant(base, 0)`): omitting the
///     header is exactly how that variant reads back, and writing one
///     would diverge from a byte-exact headerless round-trip.
///
/// Otherwise it stamps the `4cc + version + count(1) + size` header (16
/// bytes, or the legacy 12-byte `4s2hi` form) whose `version` selects
/// `child`'s variant via [`infer_struct_version`]. The 4cc is the base
/// struct's tag (the read path looks it up by base index too), written
/// little-endian to match on-disk byte order.
fn synthesize_h2_struct_header(
    layout: &TagLayout,
    base_si: u32,
    child: &TagStructData,
    engine: ClassicEngine,
) -> Option<Vec<u8>> {
    if !engine.is_halo2() {
        return None;
    }
    let tag = layout.struct_tags.get(base_si as usize).copied().unwrap_or(0);
    if tag == 0 {
        return None;
    }
    let resolved_si = child.struct_index;
    if resolved_si == resolve_version_variant(layout, base_si, 0) {
        return None;
    }
    let version = infer_struct_version(layout, base_si, resolved_si);
    let size = layout
        .struct_layouts
        .get(resolved_si as usize)
        .map(|s| s.size)
        .unwrap_or(0);
    let mut hdr = Vec::with_capacity(16);
    hdr.extend_from_slice(&tag.to_le_bytes());
    if engine.legacy_header() {
        hdr.extend_from_slice(&(version as i16).to_le_bytes());
        hdr.extend_from_slice(&1i16.to_le_bytes());
        hdr.extend_from_slice(&(size as u32).to_le_bytes());
    } else {
        hdr.extend_from_slice(&version.to_le_bytes());
        hdr.extend_from_slice(&1u32.to_le_bytes());
        hdr.extend_from_slice(&(size as u32).to_le_bytes());
    }
    Some(hdr)
}

/// The struct index to use when statically sizing an inline `<Struct>`
/// field. An UNTAGGED inline struct is always on-disk version 0 (HABT
/// picks `version==0`), so it resolves to its v0 variant. A TAGGED inline
/// struct (one that carries a block-style header, e.g. `MAPP`) selects
/// its version from that header at decode time — statically we use the
/// base (latest); the decoder/encoder override the size from the live
/// element's resolved `struct_index`.
fn inline_struct_static_index(layout: &TagLayout, base: u32) -> u32 {
    let tagged = layout.struct_tags.get(base as usize).copied().unwrap_or(0) != 0;
    if tagged {
        base
    } else {
        resolve_version_variant(layout, base, 0)
    }
}

/// On-disk size (bytes) of a single struct field for `engine`, using
/// classic packed layout (no alignment). Two field kinds change width
/// across the Halo 2 legacy variants, so the running offset has to be
/// computed per engine rather than read from the precomputed
/// `field.offset` (which always reflects the non-legacy form):
/// - `useless_pad`: its real `length` when legacy-padding, else 0.
/// - `old_string_id`: a 32-byte inline string when legacy-strings, else
///   the modern 4-byte length slot.
// Inlined: the field walks call this for every leaf field of every element.
// The struct/array arms recurse, which kept the whole function out of line.
#[inline]
fn classic_field_size(layout: &TagLayout, field: &TagFieldLayout, engine: ClassicEngine) -> usize {
    match field.field_type {
        TagFieldType::Terminator => 0,
        TagFieldType::Struct | TagFieldType::Array => classic_container_size(layout, field, engine),
        TagFieldType::Pad | TagFieldType::Skip => field.definition as usize,
        TagFieldType::UselessPad => {
            if engine.legacy_padding() {
                field.definition as usize
            } else {
                0
            }
        }
        TagFieldType::OldStringId => {
            if engine.legacy_strings() {
                32
            } else {
                4
            }
        }
        TagFieldType::Custom => field.definition as usize,
        _ => layout.field_types[field.type_index as usize].size as usize,
    }
}

/// [`classic_field_size`] of an inline struct or array field.
#[inline(never)]
fn classic_container_size(layout: &TagLayout, field: &TagFieldLayout, engine: ClassicEngine) -> usize {
    if field.field_type == TagFieldType::Struct {
        return classic_struct_size(layout, inline_struct_static_index(layout, field.definition), engine);
    }
    // Array element structs are versionless on disk (always v0, like an
    // untagged inline struct).
    let a = &layout.array_layouts[field.definition as usize];
    let esi = resolve_version_variant(layout, a.struct_index, 0);
    classic_struct_size(layout, esi, engine) * a.count as usize
}

/// On-disk size of a struct's fixed region for `engine` (sum of its
/// fields). For non-legacy engines this equals `struct_layouts[i].size`;
/// for legacy variants it grows by the `useless_pad` / `old_string_id`
/// deltas above. Field offsets within a struct are the running prefix
/// sums of [`classic_field_size`].
fn classic_struct_size(layout: &TagLayout, struct_index: u32, engine: ClassicEngine) -> usize {
    let mut size = 0;
    let mut fi = layout.struct_layouts[struct_index as usize].first_field_index as usize;
    loop {
        let f = &layout.fields[fi];
        if f.field_type == TagFieldType::Terminator {
            break;
        }
        size += classic_field_size(layout, f, engine);
        fi += 1;
    }
    size
}

/// Some LAMB sound roots (including the Warthog's in/out sounds) stamp
/// `snpl` version 1 on both 44- and 60-byte playback parameters. Use the
/// compact variant only when the root and first inline header agree. Such a
/// tag reads through a layout whose playback field is the compact struct, set
/// before its offsets are computed, so reads, edits and saves all put pitch
/// ranges at the same address. Both headers are preserved.
///
/// The root sizes that hold the compact struct, as the sum of its fields:
///
/// - version 1, 136: 12 of flags and enums, 44 of playback, 24 of scale, 4 of
///   encoding and compression, 28 of promotion, 12 of padding and 12 of pitch
///   ranges. The platform parameters had not been added.
/// - version 2, 148: the same, and 12 of platform parameters.
/// - version 2 or 3, 156: the same, with the 36-byte promotion struct.
///
/// The 28-byte promotion struct has no `snpr` header, which is how the decoder
/// knows it, and [`TagStructData::field_offset`] places what follows by the
/// size it was decoded at. Only the playback struct's header is ambiguous.
fn holds_compact_sound_playback(layout: &TagLayout, mut cursor: Cursor<'_>) -> bool {
    let engine = ClassicEngine::Halo2V2;
    let Ok((root, 1, root_size)) = read_h2_block_header(&mut cursor, engine) else { return false };
    let version = header_version(&root, engine);
    if !matches!((version, root_size), (1, 136) | (2, 148) | (2 | 3, 156))
        || cursor.take(root_size, "sound root").is_err()
    {
        return false;
    }
    let Some((field, _)) = compact_playback_field(layout, version) else { return false };
    let playback = layout.fields[field].definition;
    let Ok(Some(header)) = read_h2_struct_header(layout, playback, &mut cursor, engine) else { return false };
    header_version(&header, engine) == 1
        && header[8..12] == 1u32.to_le_bytes()
        && header[12..16] == 44u32.to_le_bytes()
}

/// The playback field of a LAMB sound root of this version, and the compact
/// struct it can hold; `None` if the layout has no such pair, or already has
/// the compact one there.
fn compact_playback_field(layout: &TagLayout, version: u32) -> Option<(usize, u32)> {
    let engine = ClassicEngine::Halo2V2;
    let base = layout.block_layouts[layout.header.tag_group_block_index as usize].struct_index;
    let si = resolve_version_variant(layout, base, version);
    let first = layout.struct_layouts[si as usize].first_field_index as usize;
    let (index, field) = layout
        .fields
        .iter()
        .enumerate()
        .skip(first)
        .take_while(|(_, field)| field.field_type != TagFieldType::Terminator)
        .find(|(_, field)| field.field_type == TagFieldType::Struct)?;
    let playback = field.definition;
    if layout.struct_tags.get(playback as usize) != Some(&u32::from_be_bytes(*b"snpl")) {
        return None;
    }
    let compact = resolve_version_variant(layout, playback, 0);
    (classic_struct_size(layout, compact, engine) == 44 && classic_struct_size(layout, playback, engine) == 60)
        .then_some((index, compact))
}

/// The layout a classic tag reads through: `layout` itself where its widths are
/// the engine's, else the one adjusted copy every tag of this layout and form
/// shares.
fn layout_for_tag(layout: Arc<TagLayout>, header: &ClassicHeader, engine: ClassicEngine, file: &TagBytes) -> Arc<TagLayout> {
    if engine == ClassicEngine::Halo2V2
        && header.group_tag == *b"snd!"
        && holds_compact_sound_playback(&layout, Cursor::new(file, HEADER_SIZE))
    {
        return TagLayout::adjusted(&layout, AdjustKey::CompactSound(engine), |layout| {
            // Every root version that can hold it: the copy serves them all.
            for version in 1..=3 {
                if let Some((field, compact)) = compact_playback_field(layout, version) {
                    layout.fields[field].definition = compact;
                }
            }
            adjust_layout_for_engine(layout, engine);
        });
    }
    if engine.legacy_strings() || engine.legacy_padding() {
        return TagLayout::adjusted(&layout, AdjustKey::Engine(engine), |layout| adjust_layout_for_engine(layout, engine));
    }
    layout
}

/// Rewrite a layout's precomputed field offsets, struct sizes, and
/// `old_string_id` width to the ones `engine` actually uses on disk.
///
/// The decoder and encoder already walk per engine — they advance by
/// [`classic_field_size`] and never consult `field.offset`. Everything that
/// *reads a value*, though, addresses the field at `layout.fields[i].offset`,
/// which is precomputed for the modern form. On a legacy-width tag the element
/// stride is therefore right and every field inside it is at the wrong place:
/// `LAMB` stores an `old_string_id` as 32 inline bytes rather than a 4-byte
/// slot, so everything after a name is read 28 bytes early. A Halo 2
/// `render_model` node is 124 bytes there against the layout's 96, and its
/// `parent node` was read out of the middle of the name.
///
/// Adjusting the layout once, here, fixes every reader and every editor at the
/// same time, because they all go through those two numbers. The width of the
/// `old_string_id` field *type* is updated too: it is what tells a reader with
/// no engine in hand that the string is inline rather than in a sub-chunk.
fn adjust_layout_for_engine(layout: &mut TagLayout, engine: ClassicEngine) {
    if engine.legacy_strings() {
        for field in &layout.fields {
            if field.field_type == TagFieldType::OldStringId {
                layout.field_types[field.type_index as usize].size = 32;
            }
        }
    }
    // Computed first, applied after: `classic_field_size` reads the layout, and
    // recursing into an inline struct would otherwise see a half-adjusted one.
    // It never reads `offset` or `size`, so the order it sees does not matter —
    // but keeping the passes separate makes that independence explicit.
    let mut offsets: Vec<(usize, u32)> = Vec::new();
    let mut sizes: Vec<(usize, usize)> = Vec::new();
    for (struct_index, struct_layout) in layout.struct_layouts.iter().enumerate() {
        let mut offset = 0usize;
        let mut field_index = struct_layout.first_field_index as usize;
        loop {
            let field = &layout.fields[field_index];
            if field.field_type == TagFieldType::Terminator {
                break;
            }
            offsets.push((field_index, offset as u32));
            offset += classic_field_size(layout, field, engine);
            field_index += 1;
        }
        sizes.push((struct_index, offset));
    }
    for (field_index, offset) in offsets {
        layout.fields[field_index].offset = offset;
    }
    for (struct_index, size) in sizes {
        layout.struct_layouts[struct_index].size = size;
    }
}

/// Decode then re-encode a classic tag body, returning the re-encoded
/// bytes. The byte-exact roundtrip gate: `classic_roundtrip(body, ..) ==
/// body` for a well-formed tag. Keeps the internal
/// `TagBlockData` model crate-private.
pub fn classic_roundtrip(
    body: &[u8],
    layout: &TagLayout,
    engine: ClassicEngine,
) -> Result<Vec<u8>, ClassicError> {
    let root = read_classic_body(Cursor::new(&TagBytes::of(body.to_vec()), 0), layout, engine)?;
    let mut out = Vec::with_capacity(body.len());
    write_classic_body(layout, &root, engine, &mut out);
    Ok(out)
}

/// Refuse a classic tag just written that would not read back: its header must
/// name a classic engine, and its body must decode through the layout and as
/// the engine it was written with.
pub(crate) fn check_classic_tag(saved: Vec<u8>, layout: &TagLayout, engine: ClassicEngine) -> Result<(), ClassicError> {
    ClassicHeader::parse(&saved).ok_or(ClassicError::NotClassic)?;
    read_classic_body(Cursor::new(&classic_file_bytes(saved.into())?, HEADER_SIZE), layout, engine).map(drop)
}

/// The bytes of a classic tag file as its parts are shared.
fn classic_file_bytes(bytes: TagFileInput) -> Result<TagBytes, ClassicError> {
    let total = bytes.as_ref().len();
    file_bytes(bytes).map_err(|_| ClassicError::FileTooLarge { total })
}

/// Read a complete classic (Halo CE / H2) tag into a [`TagFile`], using
/// `layout` (synthesized from the group's JSON def) for structure. The
/// resulting `TagFile` behaves like any MCC-loaded tag — the same
/// navigation/inspect API, field readers, and extractors apply (field
/// byte order comes from the engine: CE big-endian, H2 little-endian).
///
/// Returns [`ClassicError::NotClassic`] if the offset-60 engine word
/// isn't a known classic engine (caller should route to the MCC reader).
///
/// `layout` may be owned or shared ([`TagLayout::from_json_shared`]). An older
/// Halo 2 form whose widths differ reads through an adjusted copy, which every
/// tag of that layout and form shares.
///
/// Copies `bytes` once; a caller that owns them as a `Vec` saves that copy with
/// [`read_classic_tag_file_vec`].
pub fn read_classic_tag_file<L: Into<Arc<TagLayout>>>(
    bytes: &[u8],
    layout: L,
) -> Result<TagFile, ClassicError> {
    read_classic_tag_file_vec(bytes.to_vec(), layout)
}

/// [`read_classic_tag_file`] of bytes it can keep: the tag's big payloads
/// (pixels, sound samples, vertices) stay where they are in them.
pub fn read_classic_tag_file_vec<L: Into<Arc<TagLayout>>>(
    bytes: Vec<u8>,
    layout: L,
) -> Result<TagFile, ClassicError> {
    read_classic_tag_file_input(bytes.into(), layout)
}

/// [`read_classic_tag_file`] using an existing shared backing buffer.
pub fn read_classic_tag_file_shared<L: Into<Arc<TagLayout>>>(
    bytes: Arc<Vec<u8>>,
    layout: L,
) -> Result<TagFile, ClassicError> {
    read_classic_tag_file_input(bytes.into(), layout)
}

#[doc(hidden)]
pub fn read_classic_tag_file_input<L: Into<Arc<TagLayout>>>(
    bytes: TagFileInput,
    layout: L,
) -> Result<TagFile, ClassicError> {
    let (header, engine) = ClassicHeader::parse(bytes.as_ref()).ok_or(ClassicError::NotClassic)?;
    let layout = layout.into();
    let engine = layout.engine_of(engine);
    let file = classic_file_bytes(bytes)?;
    let header_bytes = file.get(..HEADER_SIZE).ok_or(ClassicError::ShortHeader)?.to_vec();
    // The layout at the widths this engine actually uses, before anything
    // reads a field through it.
    let layout = layout_for_tag(layout, &header, engine, &file);
    let root = read_classic_body(Cursor::new(&file, HEADER_SIZE), &layout, engine)?;
    classic_tag(&header, engine, header_bytes, layout, root, file.len())
}

/// Try a CE or H2V4 loose bitmap skim. `input` is the open file just after the
/// supplied header. `None` means to retry the normal parser from that position
/// after seeking back, including when the file or layout has an unexpected
/// shape. No skipped bytes are allocated, synthesized or exposed as data.
pub fn skim_classic_bitmap(
    mut input: impl Read + Seek,
    header_bytes: &[u8; HEADER_SIZE],
    file_len: u64,
    layout: Arc<TagLayout>,
) -> io::Result<Option<SkimmedFile>> {
    let Some((header, engine)) = ClassicHeader::parse(header_bytes) else { return Ok(None) };
    let engine = layout.engine_of(engine);
    if header.group_tag != *b"bitm" || header.version != 7
        || !matches!(engine, ClassicEngine::HaloCe | ClassicEngine::Halo2V4)
        || file_len > u64::from(u32::MAX)
    {
        return Ok(None);
    }
    let file_len = file_len as usize;
    let mut prefix = header_bytes.to_vec();
    let block = &layout.block_layouts[layout.header.tag_group_block_index as usize];
    let struct_index = resolve_version_variant(&layout, block.struct_index, 0);
    let root_size = classic_struct_size(&layout, struct_index, engine);
    let (row_at, on_disk_size) = if engine.is_halo2() {
        let mut root_header = [0; 16];
        input.read_exact(&mut root_header)?;
        // Only the one-row version-zero root verified for MCC H2 bitmaps.
        if root_header[..4] != h2_classic_block_signature()
            || root_header[4..12] != [0, 0, 0, 0, 1, 0, 0, 0]
        {
            return Ok(None);
        }
        let size = slice::u32_at(&root_header, 12, Endian::Le).unwrap_or(0) as usize;
        prefix.extend_from_slice(&root_header);
        (prefix.len(), size)
    } else {
        (HEADER_SIZE, root_size)
    };
    if on_disk_size == 0 || on_disk_size > root_size || on_disk_size > file_len.saturating_sub(row_at) {
        return Ok(None);
    }
    let row_end = row_at + on_disk_size;
    prefix.resize(row_end, 0);
    input.read_exact(&mut prefix[row_at..])?;
    let Some(gap) = bitmap_payload_gap(&layout, struct_index, engine, &prefix[row_at..], row_end, file_len) else {
        return Ok(None);
    };

    // The bytes around the hole have separate backing buffers at their true
    // file offsets. The ordinary decoder still checks the metadata after it.
    prefix.resize(gap.start, 0);
    input.read_exact(&mut prefix[row_end..])?;
    input.seek(SeekFrom::Start(gap.end as u64))?;
    let tail_len = file_len - gap.end;
    let mut tail = Vec::new();
    tail.try_reserve_exact(tail_len).map_err(io::Error::other)?;
    tail.resize(tail_len, 0);
    input.read_exact(&mut tail)?;
    if input.read(&mut [0u8; 1])? != 0 {
        return Ok(None);
    }
    let prefix = TagBytes::of(prefix);
    let tail = TagBytes::placed(tail, gap.end as u64);
    let mut cursor = Cursor::new(&prefix, HEADER_SIZE);
    cursor.tail = Some(&tail);
    let Ok(root) = read_classic_body(cursor, &layout, engine) else { return Ok(None) };
    let tag = classic_tag(&header, engine, header_bytes.to_vec(), layout, root, file_len);
    Ok(tag.ok().map(SkimmedFile::without_payloads))
}

/// Prove that the two named data fields are the first two trailing payloads
/// and fit in the file. Pass only the large fields, which are adjacent when
/// both are large. A small plate before large pixels stays in the prefix.
fn bitmap_payload_gap(
    layout: &TagLayout,
    struct_index: u32,
    engine: ClassicEngine,
    row: &[u8],
    row_end: usize,
    file_len: usize,
) -> Option<Range<usize>> {
    let first = layout.struct_layouts[struct_index as usize].first_field_index as usize;
    let mut offset = 0;
    let mut start = row_end;
    let mut payloads = ["compressed color plate data", "processed pixel data"].into_iter();
    let mut gap: Option<Range<usize>> = None;
    for field in &layout.fields[first..] {
        match field.field_type {
            TagFieldType::Data => {
                let name = payloads.next()?;
                if layout.get_string(field.name_offset).map(clean_field_name).as_deref() != Some(name) {
                    return None;
                }
                let len = slice::u32_at(row, offset, engine.body_endian()).ok()? as usize;
                let end = start.checked_add(len).filter(|&end| end <= file_len)?;
                if len > TagSkim::PAYLOAD {
                    let gap = gap.get_or_insert(start..start);
                    gap.end = end;
                }
                if name == "processed pixel data" {
                    return gap;
                }
                start = end;
            }
            // Only scalar/marker fields from the two verified bitmap roots
            // can precede the blobs. In particular no inline struct headers.
            TagFieldType::Custom | TagFieldType::Explanation | TagFieldType::ShortEnum
            | TagFieldType::WordFlags | TagFieldType::Real | TagFieldType::RealFraction
            | TagFieldType::ShortInteger => {}
            _ => return None,
        }
        offset += classic_field_size(layout, field, engine);
    }
    None
}

fn classic_tag(
    header: &ClassicHeader,
    engine: ClassicEngine,
    header_bytes: Vec<u8>,
    layout: Arc<TagLayout>,
    root: TagBlockData,
    file_len: usize,
) -> Result<TagFile, ClassicError> {
    // `TagFile::root()` hands out the first root element.
    if root.elements.is_empty() {
        return Err(ClassicError::EmptyRootBlock);
    }

    let file_header = TagFileHeader {
        pad: [0u8; 36],
        build_version: 0,
        build_number: 0,
        version: header.version as u32,
        group_tag: u32::from_be_bytes(header.group_tag),
        group_version: header.version as u32,
        // Preserve the original stored checksum; the writer recomputes
        // it unless it's the "unchecksummed" 0xFFFFFFFF sentinel.
        checksum: header.checksum,
        signature: u32::from_be_bytes(*b"BLAM"),
    };

    Ok(TagFile::from_parts(
        file_header,
        TagContainer::Classic { engine, header: header_bytes },
        engine.body_endian(),
        TagStream { layout, identifier: SingleTagFileLayoutIdentifier::default(), data: root },
    )
    .read_from_size(file_len))
}

/// Why [`TagFile::new_classic`] could not create a tag.
#[derive(Debug)]
pub enum NewClassicTagError {
    /// The group's definition did not build a layout.
    Schema(crate::tag_files::tag_group_table::TagSchemaError),
    /// A Halo 2 form older than `BLM!`. Those exist only as tags written by
    /// older tools; nothing writes a new one, so there is nothing to match.
    LegacyEngine(ClassicEngine),
}

impl std::fmt::Display for NewClassicTagError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Schema(error) => write!(f, "{error}"),
            Self::LegacyEngine(engine) => {
                write!(f, "{engine:?} is a legacy Halo 2 form; new tags are written as Halo2V4")
            }
        }
    }
}

impl std::error::Error for NewClassicTagError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Schema(error) => Some(error),
            Self::LegacyEngine(_) => None,
        }
    }
}

impl From<crate::tag_files::tag_group_table::TagSchemaError> for NewClassicTagError {
    fn from(error: crate::tag_files::tag_group_table::TagSchemaError) -> Self {
        Self::Schema(error)
    }
}

/// The 64-byte header of a new classic tag of `group_tag` at
/// `group_version`, as the MCC tool.exe writes one: no name, the group, a
/// checksum slot (the writer fills it), the header size, the group version,
/// `0x00 0xFF`, and the engine signature. Halo CE stores the words big-endian;
/// Halo 2 stores them little-endian, so its FOURCCs read reversed on disk.
fn new_classic_header(group_tag: u32, group_version: u16, engine: ClassicEngine) -> Vec<u8> {
    let mut header = vec![0u8; 64];
    match engine {
        ClassicEngine::HaloCe | ClassicEngine::HaloCeSpeartest => {
            header[36..40].copy_from_slice(&group_tag.to_be_bytes());
            header[44..48].copy_from_slice(&64u32.to_be_bytes());
            header[56..58].copy_from_slice(&group_version.to_be_bytes());
            header[60..64].copy_from_slice(b"blam");
        }
        _ => {
            header[36..40].copy_from_slice(&group_tag.to_le_bytes());
            header[44..48].copy_from_slice(&64u32.to_le_bytes());
            header[56..58].copy_from_slice(&group_version.to_le_bytes());
            header[60..64].copy_from_slice(&u32::from_be_bytes(*b"BLM!").to_le_bytes());
        }
    }
    header[59] = 0xFF;
    header
}

impl TagFile {
    /// Create a new classic (Halo CE or Halo 2) tag from its group's JSON
    /// definition: a header as tool.exe writes one, and a root block holding
    /// one zero-filled element (nested blocks empty, references null), the
    /// classic counterpart of [`TagFile::new`]. [`TagFile::write_to_bytes`]
    /// serializes it in the classic flat form and computes its checksum.
    ///
    /// Halo 2 tags are created in the current `BLM!` form
    /// ([`ClassicEngine::Halo2V4`]); the older forms are refused.
    pub fn new_classic<P: AsRef<std::path::Path>>(
        schema_path: P,
        engine: ClassicEngine,
    ) -> Result<Self, NewClassicTagError> {
        if !matches!(engine, ClassicEngine::HaloCe | ClassicEngine::HaloCeSpeartest | ClassicEngine::Halo2V4) {
            return Err(NewClassicTagError::LegacyEngine(engine));
        }
        // A classic tag has no `blay`, so the cached build's layout serves as
        // it is; there is no layout identifier to make fresh.
        let (layout, meta) = TagLayout::from_json_shared(schema_path)?;
        let root_block_index = layout.header.tag_group_block_index;
        // A Halo 2 body opens with the root block's header; the encoder builds
        // it from the element the block holds (signature, the variant's
        // version, count, size), as it does for any block that has none.
        let root = TagBlockData::new_root_default(&layout, root_block_index, engine.body_endian());
        let file_header = TagFileHeader {
            pad: [0u8; 36],
            build_version: 0,
            build_number: 0,
            version: meta.version,
            group_tag: meta.tag,
            group_version: meta.version,
            checksum: 0,
            signature: u32::from_be_bytes(*b"BLAM"),
        };
        let header = new_classic_header(meta.tag, meta.version as u16, engine);
        let mut tag = TagFile::from_parts(
            file_header,
            TagContainer::Classic { engine, header },
            engine.body_endian(),
            TagStream { layout, identifier: SingleTagFileLayoutIdentifier::default(), data: root },
        );
        // As for an added element: block indices and references start NONE.
        crate::tag_files::tag_groups::default_new_element_fields(tag.root_mut());
        Ok(tag)
    }
}

/// Classic tag checksum: CRC32 (poly `0xEDB88320`, init `0xFFFFFFFF`)
/// over the body, with **no final XOR inversion** (matches HABT
/// `checksum_calculate`). Verified against real CE tags.
pub fn classic_checksum(body: &[u8]) -> u32 {
    // The standard CRC32 is this register with the final XOR applied; undo it.
    // `crc32fast` runs on the CPU's CRC instructions, where a table walk goes a
    // byte at a time — the walk was most of the time spent writing a classic tag.
    !crc32fast::hash(body)
}

/// Serialize a complete classic tag: the original 64-byte header
/// preserved verbatim (with only the checksum patched), followed by the
/// re-encoded flat body. The first 36 header bytes can carry per-tag
/// build strings, so reconstructing from scratch would lose them —
/// preserving keeps every byte while still recomputing the checksum.
///
/// The checksum is recomputed from the body, except the "unchecksummed"
/// `0xFFFFFFFF` sentinel (some HEK tags) is preserved so an unmodified
/// tag round-trips byte-exact.
///
/// A Speartest header differs: its tool continues the checksum from the value
/// the last save left (guerillabeta 0x467B00), so it tells the file's history
/// rather than its body, and loading does not compare it (0x46AD80). It is kept
/// as read, and is the body's CRC, as a first save makes it, in a new tag. The
/// header also holds the body's size at 48 and, for `objects`, the group its
/// `type` names at 52 (0x43D560), both of which an edit can change.
pub(crate) fn write_classic_tag(file: &TagFile, engine: ClassicEngine, header: &[u8]) -> Vec<u8> {
    let stream = file.main_stream();
    let mut out = file.output_buffer();
    out.extend_from_slice(header);
    write_classic_body(&stream.layout, &stream.data, engine, &mut out);
    let speartest = matches!(engine, ClassicEngine::HaloCeSpeartest);
    let checksum = if file.header.checksum == 0xFFFF_FFFF || (speartest && file.header.checksum != 0) {
        file.header.checksum
    } else {
        classic_checksum(&out[header.len()..])
    };
    let checksum_bytes = match engine {
        ClassicEngine::HaloCe | ClassicEngine::HaloCeSpeartest => checksum.to_be_bytes(),
        _ => checksum.to_le_bytes(),
    };
    out[40..44].copy_from_slice(&checksum_bytes);
    if speartest {
        let size = (out.len() - header.len()) as u32;
        out[48..52].copy_from_slice(&size.to_be_bytes());
        if file.header.group_tag == u32::from_be_bytes(*b"obje") {
            // The root's first field.
            out.copy_within(header.len()..header.len() + 4, 52);
        }
    }
    out
}

/// Read a Halo 2 block header, little-endian. The modern (V2/V3/V4) form
/// is 16 bytes — `4cc name + version(i32) + count(i32) + size(i32)`. The
/// legacy V1 (`ambl`) form is 12 bytes — `4cc + version(i16) + count(i16) +
/// size(i32)`. The `size` is the element struct size (H2 blocks are
/// self-describing). Returns the raw header bytes (preserved for write)
/// plus the count + element size.
fn read_h2_block_header(
    cur: &mut Cursor,
    engine: ClassicEngine,
) -> Result<(Vec<u8>, usize, usize), ClassicError> {
    if engine.legacy_header() {
        let h = cur.take(12, "h2 block header (legacy)")?.to_vec();
        let count = slice::i16_at(&h, 6, Endian::Le)? as usize;
        let size = slice::u32_at(&h, 8, Endian::Le)? as usize;
        Ok((h, count, size))
    } else {
        let h = cur.take(16, "h2 block header")?.to_vec();
        let count = slice::u32_at(&h, 8, Endian::Le)? as usize;
        let size = slice::u32_at(&h, 12, Endian::Le)? as usize;
        Ok((h, count, size))
    }
}

/// Validate a block/struct header's `(count, element_size)` and return
/// the total fixed-region byte length, guarding against the allocation
/// blow-ups a desynced cursor can trigger. A garbage header may carry an
/// enormous `count` (the legacy 12-byte form reads it as an `i16`, so a
/// negative value sign-extends to ~1.8e19) and/or a zero `element_size`;
/// either lets the subsequent `cur.take` pass while
/// `Vec::with_capacity(count)` allocates gigabytes from one tag. We reject
/// a count above one with a zero element size (a single empty element is a
/// Speartest `objects.placeholders` tag, whose group has no fields) and use a
/// checked multiply; the `take` that follows then bounds `count` by the remaining bytes.
fn checked_block_extent(count: usize, elem_size: usize) -> Result<usize, ClassicError> {
    if elem_size == 0 && count > 1 {
        return Err(ClassicError::CorruptBlockHeader { count, elem_size });
    }
    count
        .checked_mul(elem_size)
        .ok_or(ClassicError::CorruptBlockHeader { count, elem_size })
}

/// Halo 2 only: if struct `child_si` is tagged (e.g. `MAPP`) and the
/// next 4 trailing bytes match its tag (the 4cc is stored little-endian,
/// so an LE read equals the BE-packed tag), consume + return its 16-byte
/// block-style header. Otherwise no header is present.
fn read_h2_struct_header(
    layout: &TagLayout,
    child_si: u32,
    cur: &mut Cursor,
    engine: ClassicEngine,
) -> Result<Option<Vec<u8>>, ClassicError> {
    if !engine.is_halo2() {
        return Ok(None);
    }
    let tag = layout.struct_tags.get(child_si as usize).copied().unwrap_or(0);
    if tag == 0 {
        return Ok(None);
    }
    if cur.peek_u32_le() == Some(tag) {
        let n = if engine.legacy_header() { 12 } else { 16 };
        Ok(Some(cur.take(n, "h2 struct header")?.to_vec()))
    } else {
        Ok(None)
    }
}

/// Decode a classic tag body, which starts at `body_at` in `file` (behind the
/// 64-byte header), into the root [`TagBlockData`] using `layout` for structure.
fn read_classic_body(
    mut cur: Cursor<'_>,
    layout: &TagLayout,
    engine: ClassicEngine,
) -> Result<TagBlockData, ClassicError> {
    let endian = engine.body_endian();

    let root_block_index = layout.header.tag_group_block_index;
    let struct_index = layout.block_layouts[root_block_index as usize].struct_index;

    // Halo 2: a block header (count + element size) leads the body.
    // Halo CE: headerless — the single root element leads directly.
    let (header, count, elem_size) = if engine.is_halo2() {
        let (h, c, s) = read_h2_block_header(&mut cur, engine)?;
        (Some(h), c, s)
    } else {
        (None, 1usize, layout.struct_layouts[struct_index as usize].size)
    };

    // The root block header's version selects the root struct FieldSet.
    let version = header.as_ref().map_or(0, |h| header_version(h, engine));
    let struct_index = resolve_version_variant(layout, struct_index, version);

    let total = checked_block_extent(count, elem_size)?;
    let elements_at = cur.pos();
    let raw = cur.take(total, "root struct")?;
    let raw_data = cur.payload(elements_at..cur.pos());
    let elements = decode_elements(layout, struct_index, raw, count, elem_size, &mut cur, engine, endian)?;

    // Bytes after the structured body are appended sample/cache data that
    // no layout field references (e.g. multi-MB ambience-sound audio).
    // Both we and HABT read only the fixed structure (the trailing is
    // loaded by offset/cache, not via a tag field); preserve it verbatim
    // for a byte-exact round-trip. A Speartest tag can end in what a longer
    // earlier save left. Halo CE has no such appendage, so any CE trailing is
    // a real desync and still errors.
    let body_size = cur.len();
    let trailing = if cur.pos() != body_size {
        if engine == ClassicEngine::HaloCe {
            return Err(ClassicError::TrailingBytes { consumed: cur.pos(), total: body_size });
        }
        let at = cur.pos();
        cur.take(body_size - at, "trailing data")?;
        Some(cur.payload(at..body_size))
    } else {
        None
    };

    Ok(TagBlockData {
        block_index: root_block_index,
        flags: 0,
        raw_data,
        endian,
        elements,
        classic: classic_block_data(header, trailing),
    })
}

/// What a block read from a classic tag keeps for its write: a Halo 2 block's
/// header, and the bytes behind the whole body for the root. A Halo CE block
/// has neither.
fn classic_block_data(header: Option<Vec<u8>>, trailing: Option<TagPayload>) -> Option<Box<ClassicBlockData>> {
    (header.is_some() || trailing.is_some())
        .then(|| Box::new(ClassicBlockData { header, structural_dirty: false, trailing }))
}

/// The trees of a block's `count` elements, whose fixed bytes are `raw`: each
/// element's variable data follows in the body, in element order.
///
/// Rows of a struct with no variable data are their fixed bytes and nothing
/// else, so they share the one tree that says so. On a Halo 2 level's vertices
/// a tree each was most of the tag's memory.
#[allow(clippy::too_many_arguments)]
fn decode_elements(
    layout: &TagLayout,
    struct_index: u32,
    raw: &[u8],
    count: usize,
    elem_size: usize,
    cur: &mut Cursor,
    engine: ClassicEngine,
    endian: Endian,
) -> Result<TagBlockElements, ClassicError> {
    let mut element = |index: usize| {
        let elem_raw = slice::bytes(raw, index * elem_size, elem_size)?;
        let sub = decode_struct_element(layout, struct_index, elem_raw, cur, engine, endian)?;
        Ok::<_, ClassicError>(TagStructData { struct_index, sub_chunks: sub.into(), classic_struct_header: None })
    };
    if count > 1 && !layout.has_trailing(struct_index as usize) {
        return Ok(TagBlockElements::repeat(element(0)?, count));
    }
    (0..count).map(element).collect::<Result<Vec<_>, _>>().map(TagBlockElements::from)
}

/// Decode one struct element: walk its fields from offset 0 of `raw`.
/// Thin wrapper over [`decode_struct_trailing`] for the block/root
/// callers (which pass a whole element's fixed bytes).
fn decode_struct_element(
    layout: &TagLayout,
    struct_index: u32,
    raw: &[u8],
    cur: &mut Cursor,
    engine: ClassicEngine,
    endian: Endian,
) -> Result<Vec<TagSubChunkEntry>, ClassicError> {
    let mut off = 0usize;
    decode_struct_trailing(layout, struct_index, raw, &mut off, cur, engine, endian)
}

/// Walk a struct's fields in order, pulling each field's trailing/variable
/// data from the cursor and building the `sub_chunks` list. `raw` is the
/// enclosing element's fixed bytes and `off` the running position into it,
/// shared with the parent: an inline `<Struct>` (and array elements) keep
/// reading from the SAME `raw`/`off`, so a tag'd struct whose on-disk
/// version makes it wider/narrower advances the parent's cursor by exactly
/// what it consumes — mirroring HABT's sequential read of the fixed-data
/// stream. The block header's element size stays authoritative for `raw`.
fn decode_struct_trailing(
    layout: &TagLayout,
    struct_index: u32,
    raw: &[u8],
    off: &mut usize,
    cur: &mut Cursor,
    engine: ClassicEngine,
    endian: Endian,
) -> Result<Vec<TagSubChunkEntry>, ClassicError> {
    let mut entries = Vec::new();
    let first = layout.struct_layouts[struct_index as usize].first_field_index as usize;
    let mut fi = first;
    loop {
        let field = &layout.fields[fi];
        if field.field_type == TagFieldType::Terminator {
            break;
        }
        // Truncated element: when an on-disk element is shorter than its
        // (newer/larger) layout, the trailing fields simply aren't present
        // — HABT clamps reads to the available bytes and treats the rest as
        // absent defaults (tag_interface.py:1487). Offsets only grow, so
        // once `*off` reaches the element end every remaining field is
        // absent: no fixed bytes (they aren't in `raw`/`raw_data` either,
        // so re-emitting `raw_data` stays byte-exact), no trailing data, no
        // sub-chunk. Stop here. (E.g. a v1 `model` element stored at the
        // older 208-byte size: fields past 208 carry no `default dialogue`
        // tag_reference, etc.)
        if *off >= raw.len() {
            break;
        }
        // Inline structs/arrays recurse on the shared `raw`/`off` and
        // advance it themselves; every other field reads `fsize` fixed
        // bytes at `*off` then advances past them.
        if field.field_type == TagFieldType::Struct {
            // A TAGGED inline struct carries a block-style header (4cc +
            // version + count + size) at the front of the trailing stream;
            // its version selects the FieldSet variant. Consume + preserve
            // it. An untagged inline struct is always version 0.
            let base_si = field.definition;
            let struct_header = read_h2_struct_header(layout, base_si, cur, engine)?;
            let version = struct_header.as_ref().map_or(0, |h| header_version(h, engine));
            let child_si = resolve_version_variant(layout, base_si, version);
            let child_sub =
                decode_struct_trailing(layout, child_si, raw, off, cur, engine, endian)?;
            entries.push(TagSubChunkEntry {
                field_index: Some(fi as u32),
                content: TagSubChunkContent::Struct(TagStructData {
                    struct_index: child_si,
                    sub_chunks: child_sub.into(),
                    classic_struct_header: struct_header.as_deref().and_then(ClassicStructHeader::new).map(Box::new),
                }),
            });
            fi += 1;
            continue;
        }
        if field.field_type == TagFieldType::Array {
            let array = &layout.array_layouts[field.definition as usize];
            let count = array.count as usize;
            // Array element structs are versionless (always v0).
            let asi = resolve_version_variant(layout, array.struct_index, 0);
            let mut elems = Vec::with_capacity(count);
            for _ in 0..count {
                let sub = decode_struct_trailing(layout, asi, raw, off, cur, engine, endian)?;
                elems.push(TagStructData {
                    struct_index: asi,
                    sub_chunks: sub.into(),
                    classic_struct_header: None,
                });
            }
            entries.push(TagSubChunkEntry {
                field_index: Some(fi as u32),
                content: TagSubChunkContent::Array(elems.into()),
            });
            fi += 1;
            continue;
        }

        let fsize = classic_field_size(layout, field, engine);
        // A sub-chunk field needs its 4-byte inline slot (count / size /
        // length) fully present to know whether — and how much — trailing
        // data to read. At a truncated element's tail that slot can fall
        // partly past the end; like HABT's clamp, treat such a field as
        // absent (no sub-chunk, no trailing) and advance past its nominal
        // fixed bytes. Plain fields carry no sub-chunk and need no guard.
        if (matches!(
            field.field_type,
            TagFieldType::Block | TagFieldType::Data | TagFieldType::TagReference | TagFieldType::StringId
        ) || (field.field_type == TagFieldType::OldStringId && !engine.legacy_strings()))
            && *off + 4 > raw.len() {
                *off += fsize;
                fi += 1;
                continue;
            }
        match field.field_type {
            TagFieldType::Block => {
                // An empty block has no on-disk presence (no H2 header, no
                // elements).
                let count = engine.block_count(raw, *off, endian)?;
                let content = if count == 0 {
                    TagSubChunkContent::EmptyBlock { block_index: field.definition, flags: 0 }
                } else {
                    TagSubChunkContent::Block(Arc::new(decode_block(layout, field.definition, count, cur, engine, endian)?))
                };
                entries.push(TagSubChunkEntry { field_index: Some(fi as u32), content });
            }
            TagFieldType::Data => {
                let len = slice::u32_at(raw, *off, endian)? as usize;
                entries.push(TagSubChunkEntry {
                    field_index: Some(fi as u32),
                    content: TagSubChunkContent::Data(cur.data_payload(len)?),
                });
            }
            TagFieldType::TagReference if engine.inline_references() => {
                entries.push(TagSubChunkEntry {
                    field_index: Some(fi as u32),
                    content: TagSubChunkContent::TagReference(inline_reference(raw, *off)?),
                });
            }
            TagFieldType::TagReference => {
                let group = slice::i32_at(raw, *off, endian)?;
                // The length is signed: H2 null references carry a valid
                // group but length -1 (CE used group == -1). Treat any
                // non-positive length as "no path". At a truncated tail the
                // group (off..off+4) can be present while the length word
                // (off+8..off+12) is past the end — then there's no path.
                let len_i = slice::i32_at(raw, *off + 8, endian).unwrap_or(0);
                let len = if len_i > 0 { len_i as usize } else { 0 };
                // The MCC `TagReference` payload is `group_tag(4) +
                // null-terminated path`. The classic inline header keeps
                // the group (raw[off..off+4]); only `path + NUL` is
                // trailing. Prepend the inline group bytes so the payload
                // matches the MCC convention; the encoder strips them back.
                let mut payload = slice::bytes(raw, *off, 4)?.to_vec();
                // Guerilla keeps a path whose type was cleared to NONE: a
                // Halo 2 reference can hold group -1 and a path, and the path
                // is on disk. Skipping it read the rest of the tag from the
                // wrong place. With group -1 the path is read only when one
                // is really there (printable, then its NUL), so a CE null
                // with a stale length still reads as before.
                if len != 0 && (group != -1 || cur.holds_path(len)) {
                    payload.extend_from_slice(cur.take(len + 1, "tag_reference path")?);
                }
                entries.push(TagSubChunkEntry {
                    field_index: Some(fi as u32),
                    content: TagSubChunkContent::TagReference(payload),
                });
            }
            TagFieldType::StringId => {
                // Inline (pad:u16, length:u16) big-endian, then `length`
                // trailing string bytes.
                let len = slice::u16_at(raw, *off + 2, Endian::Be)? as usize;
                let s = cur.take(len, "string_id value")?.to_vec();
                entries.push(TagSubChunkEntry {
                    field_index: Some(fi as u32),
                    content: TagSubChunkContent::StringId(s),
                });
            }
            TagFieldType::OldStringId => {
                if engine.legacy_strings() {
                    // Legacy (ambl/LAMB): a 32-byte inline null-terminated
                    // string living entirely in the fixed bytes — no
                    // trailing data, no sub-chunk for a byte-exact round.
                } else {
                    let len = slice::u16_at(raw, *off + 2, Endian::Be)? as usize;
                    let s = cur.take(len, "old_string_id value")?.to_vec();
                    entries.push(TagSubChunkEntry {
                        field_index: Some(fi as u32),
                        content: TagSubChunkContent::OldStringId(s),
                    });
                }
            }
            // Everything else lives entirely in the fixed bytes (already
            // captured in `raw`) — nothing trailing to read.
            _ => {}
        }
        *off += fsize;
        fi += 1;
    }
    Ok(entries)
}

/// Decode a tag block whose inline count is not zero: all element fixed bytes
/// are contiguous, then each element's nested variable data in element order.
fn decode_block(
    layout: &TagLayout,
    block_index: u32,
    inline_count: usize,
    cur: &mut Cursor,
    engine: ClassicEngine,
    endian: Endian,
) -> Result<TagBlockData, ClassicError> {
    let struct_index = layout.block_layouts[block_index as usize].struct_index;

    // Halo 2: a block header (authoritative count + element size)
    // precedes the elements. Halo CE: headerless, size from layout.
    let (header, count, elem_size) = if engine.is_halo2() {
        let (h, c, s) = read_h2_block_header(cur, engine)?;
        (Some(h), c, s)
    } else {
        (None, inline_count, layout.struct_layouts[struct_index as usize].size)
    };

    // The block header's version selects which FieldSet variant the
    // elements use (older versions have a different on-disk layout).
    let version = header.as_ref().map_or(0, |h| header_version(h, engine));
    let struct_index = resolve_version_variant(layout, struct_index, version);

    let total = checked_block_extent(count, elem_size)?;
    // Name the block and quote the header's own numbers. A bare "need N bytes,
    // have M" cannot be acted on: N is `count * element_size`, so the interesting
    // question is always which of the two is wrong and for which block, and
    // recovering that from the product alone is guesswork.
    let elements_at = cur.pos();
    let raw = cur
        .take(total, "block elements")
        .map_err(|error| match error {
            ClassicError::UnexpectedEof { need, have, .. } => ClassicError::ShortBlock {
                block: layout
                    .get_string(layout.block_layouts[block_index as usize].name_offset)
                    .unwrap_or("?")
                    .to_owned(),
                count,
                elem_size,
                need,
                have,
                at: elements_at,
            },
            other => other,
        })?;
    let raw_data = cur.payload(elements_at..cur.pos());
    let elements = decode_elements(layout, struct_index, raw, count, elem_size, cur, engine, endian)?;

    Ok(TagBlockData {
        block_index,
        flags: 0,
        raw_data,
        endian,
        elements,
        classic: classic_block_data(header, None),
    })
}

/// Re-encode a classic tag body from the root [`TagBlockData`], behind what
/// `out` already holds.
///
/// Inline counts/lengths (tag-block element count, data size, tag-ref
/// path length + group, string_id length) are **derived from the live
/// model** before each struct's fixed bytes are emitted — so structural
/// edits (add/remove block elements, resize data) serialize correctly.
/// The adjacent runtime-pointer bytes are left untouched. For an
/// unmodified tree this is a no-op, so read→write stays byte-exact.
fn write_classic_body(layout: &TagLayout, root: &TagBlockData, engine: ClassicEngine, out: &mut Vec<u8>) {
    // The root is just a block (1 element) — emit it the same way,
    // including the Halo 2 block header if present.
    encode_block(layout, root, engine, out);
    // Re-emit any appended sample/cache data captured past the structured
    // body (Halo 2 root only — preserved verbatim for byte-exactness).
    if let Some(trailing) = root.classic.as_ref().and_then(|classic| classic.trailing.as_ref()) {
        out.extend_from_slice(trailing.as_slice());
    }
}

/// The header a block was read with; `None` for Halo CE and for a block that
/// was not read from a tag.
fn block_header(block: &TagBlockData) -> Option<&Vec<u8>> {
    block.classic.as_ref()?.header.as_ref()
}

/// Whether a block's elements changed in number or order since it was read.
fn is_structurally_dirty(block: &TagBlockData) -> bool {
    block.classic.as_ref().is_some_and(|classic| classic.structural_dirty)
}

/// Rewrite one element's inline count/length slots from the live model.
/// Thin wrapper over [`sync_fixed_counts`] for the block encoder.
fn sync_fixed_counts_element(
    layout: &TagLayout,
    raw: &mut [u8],
    elem: &TagStructData,
    engine: ClassicEngine,
    endian: Endian,
) {
    let mut off = 0usize;
    sync_fixed_counts(layout, raw, &mut off, elem, engine, endian);
}

/// Rewrite a struct's inline count/length slots from the live model,
/// recursing through inline structs/arrays on the shared `raw`/`off` (so a
/// version-resized inline struct advances the parent's cursor exactly as
/// the decoder did). Leaves runtime-pointer bytes intact.
fn sync_fixed_counts(
    layout: &TagLayout,
    raw: &mut [u8],
    off: &mut usize,
    elem: &TagStructData,
    engine: ClassicEngine,
    endian: Endian,
) {
    let first = layout.struct_layouts[elem.struct_index as usize].first_field_index as usize;
    let mut fi = first;
    loop {
        let field = &layout.fields[fi];
        if field.field_type == TagFieldType::Terminator {
            break;
        }
        // Mirror the decoder's truncation rule: once past the on-disk
        // element end, every remaining field is absent (no sub-chunk to
        // sync, no inline slot to write).
        if *off >= raw.len() {
            break;
        }
        let content = elem
            .sub_chunks
            .iter()
            .find(|e| e.field_index == Some(fi as u32))
            .map(|e| &e.content);
        // Inline structs/arrays recurse on the shared `raw`/`off`,
        // advancing it through the child's fields (its resolved
        // `struct_index` gives the right widths). Other fields write at
        // `*off` then step past their `fsize` fixed bytes.
        match (field.field_type, content) {
            (TagFieldType::Struct, Some(TagSubChunkContent::Struct(child))) => {
                sync_fixed_counts(layout, raw, off, child, engine, endian);
                fi += 1;
                continue;
            }
            (TagFieldType::Array, Some(TagSubChunkContent::Array(elems))) => {
                for child in elems.iter() {
                    sync_fixed_counts(layout, raw, off, child, engine, endian);
                }
                fi += 1;
                continue;
            }
            (TagFieldType::Block, Some(TagSubChunkContent::Block(b))) => {
                // count(i32) + 2 runtime pointers. On CE the inline count
                // is authoritative, so sync it. On unmodified H2 the element
                // count lives in the block's own trailing header (synced in
                // `encode_block`) and this inline word is runtime garbage —
                // preserve it verbatim (some tags, e.g. speedtree foliage,
                // store a non-count value here that must round-trip). Once a
                // block is structurally edited, the inline word must match
                // the trailing block we emit (in particular its zero/
                // non-zero state gates the empty-block decode), so sync it.
                // So must that of a block with no header: it was made here.
                if !engine.is_halo2() || is_structurally_dirty(b) || block_header(b).is_none() {
                    engine.put_block_count(raw, *off, b.elements.len(), endian);
                }
            }
            // Nothing is written for it, so the word must say so. It is zero
            // already in a block read this way.
            (TagFieldType::Block, Some(TagSubChunkContent::EmptyBlock { .. })) => {
                engine.put_block_count(raw, *off, 0, endian);
            }
            (TagFieldType::Data, Some(TagSubChunkContent::Data(blob))) => {
                // size(i32) + 4 runtime words; rewrite only the size.
                slice::put_u32(raw, *off, blob.len() as u32, endian);
            }
            (TagFieldType::TagReference, Some(TagSubChunkContent::TagReference(p))) if engine.inline_references() => {
                // Only a changed reference is written, so the runtime index of
                // the others stays. An edit to null has no payload at all.
                if inline_reference(raw, *off).is_ok_and(|held| held != *p) {
                    let (group, name) = p.split_at_checked(4).unwrap_or((&[0xFF; 4], &[]));
                    let field = &mut raw[*off..*off + 8 + INLINE_NAME];
                    field[..4].copy_from_slice(group);
                    field[4..4 + INLINE_NAME].fill(0);
                    // `check_speartest` refused a longer name before this.
                    let len = name.len().min(INLINE_NAME - 1);
                    field[4..4 + len].copy_from_slice(&name[..len]);
                    field[4 + INLINE_NAME..].fill(0xFF);
                }
            }
            (TagFieldType::TagReference, Some(TagSubChunkContent::TagReference(p))) => {
                // 16-byte inline header: group(4) + ptr(4) + length(4) +
                // tag_id(4). Payload is `group(4) + path + NUL`. Sync the
                // group + the path length (excluding the NUL).
                // The setter refuses a value whose inline header is cut
                // off, so the length word is present here; the bound only
                // keeps a hand-built element from panicking the save.
                if reference_path_is_written(p) && *off + 12 <= raw.len() {
                    // group + path + NUL.
                    raw[*off..*off + 4].copy_from_slice(&p[0..4]);
                    let path_len = p.len() - 5; // minus 4 group + 1 NUL
                    slice::put_u32(raw, *off + 8, path_len as u32, endian);
                } else if p.len() == 4 {
                    // A null reference read from disk keeps its 4-byte
                    // (group-only) payload and its original length field (H2
                    // stores -1 there, not 0), so leave the inline word alone.
                    raw[*off..*off + 4].copy_from_slice(&p[0..4]);
                } else if *off + 12 <= raw.len() {
                    // Two cases reach here, and both mean "no path".
                    //
                    // An **empty payload**: the reference was edited to null
                    // (`TagReferenceData::to_bytes(None)` yields no bytes),
                    // unlike an originally-null ref whose decoded payload is
                    // the 4 group bytes. Neither the group nor the length was
                    // touched above, so the stale on-disk group + path length
                    // would survive while no trailing path is emitted — the
                    // decoder then tries to read a phantom path and hits EOF
                    // ("need N bytes, have M"), corrupting the saved tag.
                    //
                    // A **5-byte payload** — group plus a bare NUL — is a
                    // reference edited to the empty *string*, which a read can
                    // never produce (a real path decodes to `4 + len + 1`
                    // bytes). It used to take the path branch above, which
                    // wrote `len = 5 - 5 = 0` while
                    // `encode_struct_trailing` still emitted the NUL. The
                    // decoder reads `len == 0` as "no path" and consumes
                    // nothing, so every empty-path reference shifted the rest
                    // of the body one byte and the next block header was read
                    // off by one.
                    //
                    // Write a canonical null: group = -1 and length = 0, which
                    // the decoder treats as NONE for both CE and H2.
                    raw[*off..*off + 4].copy_from_slice(&[0xFF; 4]);
                    slice::put_u32(raw, *off + 8, 0, endian);
                }
            }
            (
                TagFieldType::StringId | TagFieldType::OldStringId,
                Some(TagSubChunkContent::StringId(s) | TagSubChunkContent::OldStringId(s)),
            ) => {
                // Inline (pad:u16, length:u16) big-endian. Sync length.
                // (Legacy 32-byte inline old_string_id has no sub-chunk and
                // is preserved verbatim, so it never reaches this arm.)
                //
                // Both field types accept either content variant on purpose.
                // `encode_struct_trailing` already emits the bytes for either,
                // so requiring the variant to match the field type left the
                // inline length stale whenever a writer set a `string_id` value
                // on an `old_string_id` field — the trailing bytes were the new
                // string's while the length word was still the old string's, and
                // the decoder then read the following block header off by the
                // difference.
                raw[*off + 2..*off + 4].copy_from_slice(&(s.len() as u16).to_be_bytes());
            }
            _ => {}
        }
        *off += classic_field_size(layout, field, engine);
        fi += 1;
    }
}

fn encode_struct_trailing(
    layout: &TagLayout,
    elem: &TagStructData,
    engine: ClassicEngine,
    out: &mut Vec<u8>,
) {
    let first = layout.struct_layouts[elem.struct_index as usize].first_field_index as usize;
    let mut fi = first;
    loop {
        let field = &layout.fields[fi];
        if field.field_type == TagFieldType::Terminator {
            break;
        }
        if matches!(
            field.field_type,
            TagFieldType::Block
                | TagFieldType::Data
                | TagFieldType::TagReference
                | TagFieldType::StringId
                | TagFieldType::OldStringId
                | TagFieldType::Struct
                | TagFieldType::Array
        ) {
            let content = elem
                .sub_chunks
                .iter()
                .find(|e| e.field_index == Some(fi as u32))
                .map(|e| &e.content);
            if let Some(content) = content {
                match content {
                    TagSubChunkContent::Block(block) => encode_block(layout, block, engine, out),
                    TagSubChunkContent::Data(blob) => out.extend_from_slice(blob.as_slice()),
                    // Payload is `group_tag(4) + path + NUL`; the group
                    // already lives in raw_data, so only `path + NUL`
                    // (payload[4..]) is trailing on disk.
                    TagSubChunkContent::TagReference(p) => {
                        // `> 5`, not `> 4`: a 5-byte payload is group + a bare
                        // NUL, i.e. an empty path, which `sync_fixed_counts`
                        // encodes as a canonical null. Emitting its NUL here
                        // would put a byte on disk that the decoder does not
                        // read, desyncing everything after it.
                        if !engine.inline_references() && reference_path_is_written(p) {
                            out.extend_from_slice(&p[4..]);
                        }
                    }
                    TagSubChunkContent::StringId(s)
                    | TagSubChunkContent::OldStringId(s) => out.extend_from_slice(s),
                    TagSubChunkContent::Struct(child) => {
                        // H2 tag'd-struct header precedes the struct's
                        // trailing data. A struct read from disk carries its
                        // original header verbatim; a freshly-created one has
                        // none, so synthesize the header that selects its
                        // on-disk version variant (else the reader defaults to
                        // version 0 and resolves the wrong FieldSet — e.g. a
                        // new `mapping_function` decodes as `__v0`, corrupting
                        // the tag on the next open).
                        if let Some(hdr) = &child.classic_struct_header {
                            out.extend_from_slice(hdr.as_bytes());
                        } else if let Some(hdr) =
                            synthesize_h2_struct_header(layout, field.definition, child, engine)
                        {
                            out.extend_from_slice(&hdr);
                        }
                        encode_struct_trailing(layout, child, engine, out);
                    }
                    TagSubChunkContent::Array(elems) => {
                        for child in elems {
                            encode_struct_trailing(layout, child, engine, out);
                        }
                    }
                    _ => {}
                }
            }
        }
        fi += 1;
    }
}

fn encode_block(layout: &TagLayout, block: &TagBlockData, engine: ClassicEngine, out: &mut Vec<u8>) {
    let elem_count = block.elements.len();
    // Use the on-disk element size (raw_data is preserved verbatim) so
    // the Halo 2 header's authoritative size is honoured even when the
    // synthesized layout size disagrees.
    let sz = block.raw_data.len().checked_div(elem_count).unwrap_or(0);
    // Halo 2: re-emit the block header, re-syncing the count from the live
    // element count. The modern 16-byte header stores count as an LE i32
    // at offset 8; the legacy 12-byte (`ambl`) header stores it as an LE
    // i16 at offset 6. An empty H2 block carries no trailing header/data,
    // even if a now-deleted edit left a synthesized header behind.
    // An empty H2 block emitted no header once an edit emptied it (or it
    // never had one). An unmodified block read with a count-0 header keeps
    // it: its inline count word is preserved as read, possibly nonzero
    // garbage, and a reader seeing that word reads the next bytes as this
    // header.
    if engine.is_halo2()
        && elem_count == 0
        && (is_structurally_dirty(block) || block_header(block).is_none())
    {
        // No trailing header/data.
    } else if let Some(hdr) = canonical_h2_block_header(layout, block, elem_count, sz, engine) {
        out.extend_from_slice(&hdr);
    }
    // The body goes straight into `out` and its counts are synced there, not
    // in a copy first: a sound tag's body runs to megabytes.
    let start = out.len();
    out.extend_from_slice(block.raw_data.as_slice());
    // Rows of a struct with no variable data have no count to sync and nothing
    // behind them.
    if let TagBlockElements::Uniform { scaffold, .. } = &block.elements
        && !layout.has_trailing(scaffold.struct_index as usize)
    {
        return;
    }
    if sz > 0 {
        let raw = &mut out[start..];
        for (i, elem) in block.elements.iter().enumerate() {
            sync_fixed_counts_element(layout, &mut raw[i * sz..(i + 1) * sz], elem, engine, block.endian);
        }
    }
    for elem in &block.elements {
        encode_struct_trailing(layout, elem, engine, out);
    }
}

/// Produce the on-disk block header bytes for `block`. For unmodified
/// blocks (or any non-H2 engine) the original header is preserved and only
/// the count word re-synced. For a structurally edited H2 block the 16-byte
/// header is rebuilt from scratch (`dfbt` + inferred version + count +
/// on-disk element size) so it matches the body we emit; the legacy 12-byte
/// form only carries a count, so it is just re-synced. A non-empty H2 block
/// with no header gets a fresh one. Returns `None` when the block has no
/// header (Halo CE, or an empty H2 block).
fn canonical_h2_block_header(
    layout: &TagLayout,
    block: &TagBlockData,
    elem_count: usize,
    sz: usize,
    engine: ClassicEngine,
) -> Option<Vec<u8>> {
    let Some(hdr) = block_header(block) else {
        // A Halo 2 block that has elements but no header gained them after it
        // was read (or was never read). The editors make no header -- they
        // do not know the engine, and an `ambl` (V1) header is 12 bytes where
        // the later forms are 16 -- so the encoder, which does, writes it.
        if !engine.is_halo2() || elem_count == 0 {
            return None;
        }
        let base_struct_index = layout.block_layouts[block.block_index as usize].struct_index;
        let resolved_struct_index = block.elements[0].struct_index;
        let version = infer_struct_version(layout, base_struct_index, resolved_struct_index);
        let mut out = Vec::with_capacity(16);
        out.extend_from_slice(&h2_classic_block_signature());
        if engine.legacy_header() {
            out.extend_from_slice(&(version as i16).to_le_bytes());
            out.extend_from_slice(&(elem_count as i16).to_le_bytes());
        } else {
            out.extend_from_slice(&version.to_le_bytes());
            out.extend_from_slice(&(elem_count as u32).to_le_bytes());
        }
        out.extend_from_slice(&(sz as u32).to_le_bytes());
        return Some(out);
    };
    let mut out = hdr.clone();
    if !engine.is_halo2() || !is_structurally_dirty(block) {
        if out.len() == 12 {
            out[6..8].copy_from_slice(&(elem_count as u16).to_le_bytes());
        } else {
            out[8..12].copy_from_slice(&(elem_count as u32).to_le_bytes());
        }
        return Some(out);
    }

    if out.len() == 12 {
        out[6..8].copy_from_slice(&(elem_count as u16).to_le_bytes());
        return Some(out);
    }

    let base_struct_index = layout.block_layouts[block.block_index as usize].struct_index;
    let resolved_struct_index = block
        .elements
        .first()
        .map(|element| element.struct_index)
        .unwrap_or(base_struct_index);
    let version = infer_struct_version(layout, base_struct_index, resolved_struct_index);
    out[0..4].copy_from_slice(&h2_classic_block_signature());
    out[4..8].copy_from_slice(&version.to_le_bytes());
    out[8..12].copy_from_slice(&(elem_count as u32).to_le_bytes());
    out[12..16].copy_from_slice(&(sz as u32).to_le_bytes());
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::classic_checksum;

    /// A Halo 2 tag whose root block header declares no element reads to
    /// a tag with no root struct, which `TagFile::root()` would panic on.
    #[test]
    fn an_empty_halo_2_root_block_is_refused() {
        let layout = crate::TagLayout::from_json(crate::test_kits::definition("halo2_mcc/sound_mix.json"))
            .expect("H2 sound_mix layout");
        let mut bytes = vec![0u8; 64];
        bytes[36..40].copy_from_slice(b"xim!"); // `!mix`, stored reversed
        bytes[60..64].copy_from_slice(b"!MLB"); // `BLM!`, stored reversed
        // Root block header: 4cc, version, count 0, element size.
        bytes.extend_from_slice(b"dfbt");
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&4u32.to_le_bytes());

        let result = super::read_classic_tag_file(&bytes, layout.clone());
        assert!(matches!(result, Err(super::ClassicError::EmptyRootBlock)), "{:?}", result.err());

        // The same header with one (zeroed) element reads.
        let root = layout.block_layouts[layout.header.tag_group_block_index as usize].struct_index as usize;
        let size = layout.struct_layouts[root].size;
        bytes[64 + 8..64 + 12].copy_from_slice(&1u32.to_le_bytes());
        bytes[64 + 12..64 + 16].copy_from_slice(&(size as u32).to_le_bytes());
        bytes.resize(bytes.len() + size, 0);
        let tag = super::read_classic_tag_file(&bytes, layout).expect("one element");
        let _ = tag.root();
    }

    /// A `LAMB` tag stores every `old_string_id` as 32 inline bytes, not the
    /// modern 4-byte slot, so each one shifts everything after it by 28. The
    /// layout's precomputed offsets describe the modern form, and every reader
    /// and editor addresses fields through them — so on the Halo 2 banshee the
    /// names came back empty and `parent node` was read out of the middle of
    /// the name. 458 of the 1,095 Halo 2 render_models are `LAMB`.
    ///
    /// The two halves of the fix are both load-bearing and this checks both:
    /// the adjusted offsets (node parents, and section indices that are in
    /// range — 5 distinct with 17 out of range before, 35 with 0 after), and
    /// the inline read that makes a name resolve at all.
    ///
    /// Ignored by default — it needs a loose Halo 2 tag tree.
    ///
    /// Run with:
    ///   BLAM_TEST_H2EK=~/Halo/halo2_mcc \
    ///     cargo test legacy_string_tag -- --ignored
    /// A property's `mapping_function` is stored at the version its own header
    /// names: on these tags the older 32 bytes, where the layout allows 12.
    /// Everything after the first property has to be found past that, and
    /// writing to one must not reach into the next.
    ///
    /// Run with `BLAM_TEST_H2EK` naming the Halo 2 kit, as above.
    #[test]
    #[ignore = "requires the Halo 2 editing kit; set BLAM_TEST_H2EK to its root"]
    fn an_inline_struct_of_an_older_version_moves_what_follows_it() {
        let Some(tags) = crate::test_kits::kit_tags("BLAM_TEST_H2EK") else { return };
        let defs = crate::test_kits::definition("halo2_mcc");
        let definition = defs.join("particle.json");
        let mut files = Vec::new();
        let mut folders = vec![std::path::PathBuf::from(&tags)];
        while let Some(folder) = folders.pop() {
            for entry in std::fs::read_dir(folder).unwrap().flatten() {
                let path = entry.path();
                if path.is_dir() {
                    folders.push(path);
                } else if path.extension().is_some_and(|extension| extension == "particle") {
                    files.push(path);
                }
            }
        }
        assert!(files.len() > 200, "{} particles", files.len());
        let mut older = 0;
        for path in &files {
            let bytes = std::fs::read(path).unwrap();
            let layout = crate::TagLayout::from_json(&definition).unwrap();
            let tag = super::read_classic_tag_file(&bytes, layout).unwrap();
            for name in ["color", "alpha", "scale", "rotation", "frame index"] {
                let mapping = tag.root().descend(name).and_then(|property| property.descend("Mapping")).unwrap();
                if let Some(kind) = mapping.read_int_any("Function Type") {
                    older += 1;
                    assert!((0..=10).contains(&kind), "{}: {name} is function type {kind}", path.display());
                }
            }
            assert_eq!(tag.write_to_bytes().unwrap(), bytes, "{} changed", path.display());
        }
        assert!(older > 500, "only {older} older properties: this proves nothing");

        let path = std::path::PathBuf::from(&tags).join("effects/generic/fires/fire_bits.particle");
        let bytes = std::fs::read(path).unwrap();
        let layout = crate::TagLayout::from_json(&definition).unwrap();
        let mut tag = super::read_classic_tag_file(&bytes, layout).unwrap();
        let kind = |tag: &crate::TagFile, name: &str| {
            tag.root().descend(name).unwrap().descend("Mapping").unwrap().read_int_any("Function Type").unwrap()
        };
        let color = kind(&tag, "color");
        assert_eq!((color, kind(&tag, "alpha")), (5, 7));
        tag.root_mut()
            .field_path_mut("alpha/Mapping/Function Type")
            .unwrap()
            .set(crate::TagFieldData::CharInteger(3))
            .unwrap();
        let written = tag.write_to_bytes().unwrap();
        let layout = crate::TagLayout::from_json(&definition).unwrap();
        let read = super::read_classic_tag_file(&written, layout).unwrap();
        assert_eq!((kind(&read, "color"), kind(&read, "alpha")), (color, 3));
        let body = written[64..].iter().zip(&bytes[64..]);
        assert_eq!(body.filter(|(a, b)| a != b).count(), 1, "one byte, in its place");
    }

    /// Each `LAMB` sound root size the kit holds, built field by field: what
    /// lies in the playback struct, between it and the promotion struct, and
    /// after both is read from its own place, and the tag writes back byte for
    /// byte.
    #[test]
    fn a_lamb_sound_is_read_past_either_playback_and_promotion_struct() {
        let (layout, _) = crate::TagLayout::from_json_shared(crate::test_kits::definition("halo2_mcc/sound.json")).unwrap();
        let header = |signature: &[u8; 4], version: u32, size: usize| {
            [*signature, version.to_le_bytes(), 1u32.to_le_bytes(), (size as u32).to_le_bytes()].concat()
        };
        // The layouts the two forms are read through: one each, whatever the
        // root's version.
        let mut forms: [Option<std::sync::Arc<crate::TagLayout>>; 2] = [None, None];
        // Root version and size, playback size, promotion size.
        for (version, size, playback, promotion) in
            [(1, 136, 44, 28), (2, 148, 44, 28), (2, 156, 44, 36), (3, 156, 44, 36), (3, 172, 60, 36)]
        {
            let old_promotion = promotion == 28;
            let mut root = 3u32.to_le_bytes().to_vec(); // flags
            for word in [0u16, 1, 0, 2] {
                root.extend_from_slice(&word.to_le_bytes()); // class to import type
            }
            for index in 1..=playback / 4 + 6 {
                root.extend_from_slice(&(index as f32).to_le_bytes()); // playback, then scale
            }
            for word in [1u16, 1] {
                root.extend_from_slice(&word.to_le_bytes()); // stereo, xbox adpcm
            }
            if old_promotion {
                root.extend_from_slice(b"!dns");
                root.extend_from_slice(&[0u8; 4]);
                root.extend_from_slice(&3u32.to_le_bytes()); // path length
                root.extend_from_slice(&[0xFFu8; 4]);
                root.extend_from_slice(&7u16.to_le_bytes()); // promotion count
                root.extend_from_slice(&[0u8; 10]);
            } else {
                root.extend_from_slice(&[0u8; 36]);
            }
            root.extend_from_slice(&[0u8; 12]);
            root.extend_from_slice(&1u32.to_le_bytes()); // pitch ranges
            root.extend_from_slice(&[0u8; 8]);
            if version > 1 {
                root.extend_from_slice(&[0u8; 12]); // platform parameters
            }
            assert_eq!(root.len(), size, "the root this test builds");

            let mut bytes = vec![0u8; 64];
            bytes[36..40].copy_from_slice(b"!dns"); // `snd!`, stored reversed
            bytes[40..44].copy_from_slice(&[0xFF; 4]); // no checksum, and it stays that way
            bytes[60..64].copy_from_slice(b"BMAL");
            bytes.extend(header(b"dfbt", version, size));
            bytes.extend(root);
            bytes.extend(header(b"lpns", 1, playback));
            bytes.extend(header(b"csns", 0, 24));
            if old_promotion {
                bytes.extend_from_slice(b"x\\y\0");
            } else {
                bytes.extend(header(b"rpns", 1, promotion));
            }
            bytes.extend(header(b"dfbt", 0, 80));
            let mut range = [0u8; 80];
            range[3] = 4; // the name's length
            range[4..8].copy_from_slice(&1.5f32.to_le_bytes());
            bytes.extend_from_slice(&range);
            bytes.extend_from_slice(b"only");
            bytes.extend(header(b"PPAM", 0, 32));

            let what = format!("version {version}, {size} bytes");
            let tag = super::read_classic_tag_file(&bytes, layout.clone()).unwrap_or_else(|e| panic!("{what}: {e}"));
            let form = forms[usize::from(playback == 44)].get_or_insert_with(|| tag.main_stream().layout.clone());
            assert!(std::sync::Arc::ptr_eq(form, &tag.main_stream().layout), "{what}: a layout of its own");
            let root = tag.root();
            let inline = |name: &str| root.field(name).and_then(|field| field.as_struct()).unwrap();
            assert_eq!(inline("playback").size(), playback, "{what}");
            assert_eq!(inline("playback").read_real("outer cone gain"), Some(11.0), "{what}");
            let gain = inline("scale").read_real_bounds("gain modifier");
            assert_eq!(gain.lower, (playback / 4 + 1) as f32, "{what}");
            assert_eq!(root.read_enum_name("encoding").as_deref(), Some("stereo"), "{what}");
            assert_eq!(root.read_enum_name("compression").as_deref(), Some("xbox adpcm"), "{what}");
            assert_eq!(inline("promotion").size(), promotion, "{what}");
            if old_promotion {
                assert_eq!(inline("promotion").read_int_any("promotion count"), Some(7), "{what}");
                assert_eq!(inline("promotion").read_tag_ref_path("promotion sound").as_deref(), Some("x\\y"), "{what}");
            }
            let ranges = root.block_containing("pitch range").unwrap_or_else(|| panic!("{what}: no pitch ranges"));
            assert_eq!(ranges.len(), 1, "{what}");
            let range = ranges.element(0).unwrap();
            assert_eq!(range.read_string_id("name").as_deref(), Some("only"), "{what}");
            assert_eq!(range.read_real("natural pitch"), Some(1.5), "{what}");
            assert!(tag.write_to_bytes().unwrap() == bytes, "{what}: the tag changed on the way through");

            // The layout a read tag holds is settled: reading a save of it
            // through that layout, as a save's check does, changes nothing.
            let again = super::read_classic_tag_file(&bytes, tag.main_stream().layout.clone()).unwrap();
            assert!(again.write_to_bytes().unwrap() == bytes, "{what}: the second read differs");
        }
    }

    /// The kit's sounds with either playback struct, and the three that hold
    /// the older promotion struct as well.
    #[test]
    #[ignore = "read-only Halo 2 sound tags; set BLAM_TEST_H2EK"]
    fn lamb_sounds_keep_both_playback_widths_and_roundtrip() {
        let Some(tags) = crate::test_kits::kit_tags("BLAM_TEST_H2EK") else { return };
        let (layout, _) = crate::TagLayout::from_json_shared(crate::test_kits::definition("halo2_mcc/sound.json")).unwrap();
        // Path, playback width, pitch ranges, permutations and samples of the first.
        for (path, width, count, permutations, first_bytes) in [
            ("vehicles/warthog/new_warthog_left/track1/in", 44, 1, 1, 58932),
            ("vehicles/warthog/new_warthog_left/track1/loop", 60, 4, 1, 127404),
            ("vehicles/warthog/new_warthog_left/track1/out", 44, 1, 1, 46368),
            ("vehicles/warthog/new_warthog_right/track1/in", 44, 1, 1, 58932),
            ("vehicles/warthog/new_warthog_right/track1/loop", 60, 4, 1, 127404),
            ("vehicles/warthog/new_warthog_right/track1/out", 44, 1, 1, 46368),
            ("ambience/alphamoon/alphamoon_canyon/front_speakers/loop", 44, 1, 6, 365616),
            ("ambience/alphamoon/alphamoon_canyon/rear_speakers/loop", 44, 1, 6, 365616),
            ("ambience/alphamoon/alphamoon_canyon/details/alphamoon_canyon", 44, 1, 9, 168516),
        ] {
            let bytes = std::fs::read(tags.join(format!("sound/{path}.sound"))).unwrap();
            let tag = super::read_classic_tag_file(&bytes, layout.clone()).unwrap();
            let root = tag.root();
            let params = root.field("playback").unwrap().as_struct().unwrap();
            assert_eq!(params.size(), width, "{path}");
            assert_eq!(root.read_enum_name("compression").as_deref(), Some("xbox adpcm"), "{path}");
            let ranges = root.block_containing("pitch range").unwrap();
            assert_eq!(ranges.len(), count, "{path}");
            let perms = ranges.element(0).unwrap().block_containing("permutation").unwrap();
            assert_eq!(perms.len(), permutations, "{path}");
            let perm = perms.element(0).unwrap();
            let data = perm.fields_all().find(|f| f.data_definition_name() == Some("large_permutation_sound_samples")).unwrap();
            assert_eq!(data.as_data().unwrap().len(), first_bytes, "{path}");
            let written = tag.write_to_bytes().unwrap();
            assert!(written[64..] == bytes[64..], "{path}: body changed");
            assert_eq!(written[..64], bytes[..64], "{path}: header changed");
            eprintln!("{path}: playback {width}, {count} ranges, first payload {first_bytes}, body identical");
        }
    }

    #[test]
    #[ignore = "requires the Halo 2 editing kit; set BLAM_TEST_H2EK to its root"]
    fn legacy_string_tag_reads_its_names_and_the_fields_after_them() {
        let Some(tags) = crate::test_kits::kit_tags("BLAM_TEST_H2EK") else { return };
        let defs = crate::test_kits::definition("halo2_mcc");
        let path = tags
            .join("objects/vehicles/banshee/banshee.render_model");
        let bytes = std::fs::read(&path)
            .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        // The premise: this tag is one of the legacy-string ones.
        assert_eq!(&bytes[60..64], b"BMAL", "banshee is supposed to be a LAMB tag");

        let layout = crate::TagLayout::from_json(
            defs.join("render_model.json"),
        )
        .expect("render_model layout");
        let tag = super::read_classic_tag_file(&bytes, layout).expect("decode banshee");
        let root = tag.root();

        assert_eq!(root.read_string_id("name").as_deref(), Some("banshee"));

        let nodes = root.field("nodes").and_then(|f| f.as_block()).expect("nodes");
        let first = nodes.element(0).expect("a node");
        assert_eq!(first.read_string_id("name").as_deref(), Some("hull"));
        assert_eq!(
            first.read_block_index("parent node"),
            -1,
            "the first node is the root; reading it out of the name gives garbage"
        );

        // Every permutation's section index has to address a real section —
        // this is what the preview draws, and it is a field after the name.
        let sections = root
            .field("sections")
            .and_then(|f| f.as_block())
            .expect("sections")
            .len();
        let regions = root.field("regions").and_then(|f| f.as_block()).expect("regions");
        assert!(regions.len() > 1, "banshee has several regions");
        let mut named = 0usize;
        let mut checked = 0usize;
        for ri in 0..regions.len() {
            let region = regions.element(ri).expect("region");
            if !region.read_string_id("name").unwrap_or_default().is_empty() {
                named += 1;
            }
            let Some(perms) = region.field("permutations").and_then(|f| f.as_block()) else {
                continue;
            };
            for pi in 0..perms.len() {
                let perm = perms.element(pi).expect("permutation");
                let index = perm.read_int_any("L1 section index").unwrap_or(-1);
                assert!(
                    index >= 0 && (index as usize) < sections,
                    "region {ri} permutation {pi} names section {index} of {sections}"
                );
                checked += 1;
            }
        }
        assert_eq!(named, regions.len(), "every region is named");
        assert!(checked > 30, "only {checked} permutations checked");
    }

    /// An element added to a `LAMB` tag carries no phantom `old_string_id`
    /// sub-chunk for its 32-byte inline names, so saving it does not stamp a
    /// zero length over the name's third and fourth characters.
    ///
    /// Run with `BLAM_TEST_H2EK` naming the Halo 2 kit, as above.
    #[test]
    #[ignore = "requires the Halo 2 editing kit; set BLAM_TEST_H2EK to its root"]
    fn a_node_added_to_a_legacy_string_tag_keeps_its_whole_name_on_save() {
        let Some(tags) = crate::test_kits::kit_tags("BLAM_TEST_H2EK") else { return };
        let defs = crate::test_kits::definition("halo2_mcc");
        let path = tags.join("objects/vehicles/banshee/banshee.render_model");
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        assert_eq!(&bytes[60..64], b"BMAL", "banshee is supposed to be a LAMB tag");
        let definition = defs.join("render_model.json");
        let mut tag = super::read_classic_tag_file(&bytes, crate::TagLayout::from_json(&definition).unwrap()).unwrap();
        let added = {
            let mut root = tag.root_mut();
            let mut field = root.field_mut("nodes").expect("nodes");
            let mut nodes = field.as_block_mut().expect("nodes is a block");
            let index = nodes.add_element();
            let mut node = nodes.element_mut(index).unwrap();
            node.field_mut("name")
                .unwrap()
                .set(crate::TagFieldData::OldStringId(crate::tag_files::tag_fields::StringIdData { string: "added_node".to_owned() }))
                .unwrap();
            index
        };
        let written = tag.write_to_bytes().unwrap();
        let read = super::read_classic_tag_file(&written, crate::TagLayout::from_json(&definition).unwrap()).unwrap();
        let nodes = read.root().field("nodes").and_then(|f| f.as_block()).unwrap();
        assert_eq!(nodes.element(added).unwrap().read_string_id("name").as_deref(), Some("added_node"));
    }

    /// A new Halo CE tag has tool.exe's header — big-endian group, header
    /// size, group version, `00 FF`, `blam` — a checksum over its body, a body
    /// exactly one root element long, and it reads back to the same bytes.
    #[test]
    fn a_new_halo_ce_tag_has_tool_s_header_and_reads_back() {
        let path = &crate::test_kits::definition("haloce_mcc/scenery.json");
        let tag = crate::TagFile::new_classic(path, super::ClassicEngine::HaloCe).expect("new scenery");
        let bytes = tag.write_to_bytes().unwrap();
        let root_size = crate::TagLayout::from_json(path)
            .map(|layout| {
                let root = layout.block_layouts[layout.header.tag_group_block_index as usize].struct_index;
                layout.struct_layouts[root as usize].size
            })
            .unwrap();
        assert_eq!(bytes.len(), 64 + root_size);
        assert_eq!(&bytes[..36], &[0u8; 36]);
        assert_eq!(&bytes[36..40], b"scen");
        assert_eq!(bytes[40..44], classic_checksum(&bytes[64..]).to_be_bytes());
        assert_eq!(&bytes[44..64], &[0, 0, 0, 0x40, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0xFF, b'b', b'l', b'a', b'm']);

        let layout = crate::TagLayout::from_json(path).unwrap();
        let read = super::read_classic_tag_file(&bytes, layout).expect("read back");
        assert_eq!(read.classic_engine(), Some(super::ClassicEngine::HaloCe));
        assert_eq!(read.header.group_tag, u32::from_be_bytes(*b"scen"));
        assert_eq!(read.write_to_bytes().unwrap(), bytes);
    }

    /// A new Halo 2 tag stores its words little-endian, opens its body with
    /// the root block's `dfbt` header (count 1, the root element's size, and
    /// the version of the newest variant), and reads back to the same bytes.
    #[test]
    fn a_new_halo_2_tag_has_a_root_block_header_and_reads_back() {
        let path = &crate::test_kits::definition("halo2_mcc/weapon.json");
        let tag = crate::TagFile::new_classic(path, super::ClassicEngine::Halo2V4).expect("new weapon");
        assert_eq!(tag.header.group_version, 2);
        let bytes = tag.write_to_bytes().unwrap();
        assert_eq!(&bytes[36..40], b"paew");
        assert_eq!(bytes[40..44], classic_checksum(&bytes[64..]).to_le_bytes());
        assert_eq!(&bytes[44..64], &[0x40, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0xFF, b'!', b'M', b'L', b'B']);

        let layout = crate::TagLayout::from_json(path).unwrap();
        let root = layout.block_layouts[layout.header.tag_group_block_index as usize].struct_index;
        let versions = layout.struct_version_table[root as usize].clone().unwrap_or_default();
        let newest = versions.iter().position(|variant| *variant == root).unwrap_or(0) as u32;
        let size = layout.struct_layouts[root as usize].size as u32;
        assert_eq!(&bytes[64..68], b"dfbt");
        assert_eq!(bytes[68..72], newest.to_le_bytes(), "root block version");
        assert_eq!(bytes[72..76], 1u32.to_le_bytes(), "root block count");
        assert_eq!(bytes[76..80], size.to_le_bytes(), "root element size");

        let read = super::read_classic_tag_file(&bytes, layout).expect("read back");
        assert_eq!(read.header.group_version, 2, "the header's version, as the definitions give it");
        assert_eq!(read.classic_engine(), Some(super::ClassicEngine::Halo2V4));
        assert_eq!(read.header.group_tag, u32::from_be_bytes(*b"weap"));
        assert_eq!(read.write_to_bytes().unwrap(), bytes);
    }

    /// A Halo 2 block that gains its first element is written with a block
    /// header, whatever its layout looks like. The editors synthesize one only
    /// for layouts with tagged or versioned structs; `color_table` has neither,
    /// so adding a colour wrote the element with no header, and the reader then
    /// took the element's first 16 bytes for one (33 of the 120 Halo 2 groups
    /// were affected).
    #[test]
    fn a_halo_2_block_that_gains_elements_is_written_with_a_header() {
        let layout = crate::TagLayout::from_json(crate::test_kits::definition("halo2_mcc/color_table.json"))
            .expect("H2 color_table layout");
        // The premise: nothing in this layout looks like Halo 2.
        assert!(layout.struct_tags.iter().all(|tag| *tag == 0));
        assert!(layout.struct_version_table.iter().all(Option::is_none));

        let mut bytes = vec![0u8; 64];
        bytes[36..40].copy_from_slice(b"oloc"); // `colo`, stored reversed
        bytes[60..64].copy_from_slice(b"!MLB");
        bytes.extend_from_slice(b"dfbt");
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&12u32.to_le_bytes());
        bytes.extend_from_slice(&[0u8; 12]); // `colors`: empty
        let mut tag = super::read_classic_tag_file(&bytes, layout.clone()).expect("read");

        {
            let mut root = tag.root_mut();
            let mut colors = root.field_mut("colors").unwrap();
            let mut colors = colors.as_block_mut().unwrap();
            for name in ["red", "green"] {
                let index = colors.add_element();
                let mut color = colors.element_mut(index).unwrap();
                color
                    .field_mut("name")
                    .unwrap()
                    .set(crate::TagFieldData::String(name.to_owned()))
                    .unwrap();
            }
        }
        let written = tag.write_to_bytes().unwrap();
        // Root header + root element + block header + two 48-byte colours.
        assert_eq!(written.len(), 64 + 16 + 12 + 16 + 2 * 48);
        assert_eq!(&written[92..96], b"dfbt");
        assert_eq!(written[100..104], 2u32.to_le_bytes(), "count");
        assert_eq!(written[104..108], 48u32.to_le_bytes(), "element size");

        let read = super::read_classic_tag_file(&written, layout).expect("read back");
        let colors = read.root().field("colors").and_then(|f| f.as_block()).unwrap();
        let names: Vec<String> =
            colors.iter().map(|color| color.read_string("name").unwrap_or_default()).collect();
        assert_eq!(names, ["red", "green"]);
        assert_eq!(read.write_to_bytes().unwrap(), written);
    }

    /// A Halo 2 reference whose type was cleared to NONE keeps its path on
    /// disk, as Guerilla saves it (the H2CE kit's flamethrower has four in
    /// its attachments). The path is read, so what follows it is too, and
    /// the tag writes back byte for byte.
    #[test]
    fn a_halo_2_reference_with_no_type_but_a_path_reads_its_path() {
        let layout = crate::TagLayout::from_json(crate::test_kits::definition("halo2_mcc/particle_physics.json"))
            .expect("H2 particle_physics layout");
        let path = b"effects\\fire";
        let mut bytes = vec![0u8; 64];
        bytes[36..40].copy_from_slice(b"vomp"); // `pmov`, stored reversed
        bytes[60..64].copy_from_slice(b"!MLB");
        bytes.extend_from_slice(b"dfbt");
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&32u32.to_le_bytes());
        // `template`: group NONE, a path length, then `flags` = 5 and an
        // empty `movements` block.
        bytes.extend_from_slice(&[0xFF; 4]);
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&(path.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&[0xFF; 4]);
        bytes.extend_from_slice(&5u32.to_le_bytes());
        bytes.extend_from_slice(&[0u8; 12]);
        bytes.extend_from_slice(path);
        bytes.push(0);

        let tag = super::read_classic_tag_file(&bytes, layout).expect("read");
        let template = tag.root().field("template").and_then(|field| field.value());
        let Some(crate::TagFieldData::TagReference(reference)) = template else {
            panic!("not a reference: {template:?}");
        };
        let (_, name) = reference.group_tag_and_name.expect("the path is kept");
        assert_eq!(name, "effects\\fire");
        assert_eq!(tag.root().read_int_any("flags"), Some(5));
        // The body byte for byte; the header gains its checksum.
        assert_eq!(tag.write_to_bytes().unwrap()[64..], bytes[64..]);
    }

    /// A Halo 2 block whose inline count word is nonzero but whose header
    /// declares no elements writes back as it was read: dropping the header
    /// while keeping the word made the next read take the bytes after it for
    /// a header.
    #[test]
    fn an_empty_halo_2_block_behind_a_nonzero_count_word_round_trips() {
        let layout = crate::TagLayout::from_json(crate::test_kits::definition("halo2_mcc/particle_physics.json"))
            .expect("H2 particle_physics layout");
        let mut bytes = vec![0u8; 64];
        bytes[36..40].copy_from_slice(b"vomp");
        bytes[60..64].copy_from_slice(b"!MLB");
        bytes.extend_from_slice(b"dfbt");
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&32u32.to_le_bytes());
        // `template`: a null reference; `flags`; then `movements` with an
        // inline count word of 1.
        bytes.extend_from_slice(&[0xFF; 4]);
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&[0xFF; 4]);
        bytes.extend_from_slice(&5u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&[0u8; 8]);
        // The movements header: no elements.
        bytes.extend_from_slice(b"dfbt");
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());

        let tag = super::read_classic_tag_file(&bytes, layout).expect("read");
        assert_eq!(tag.write_to_bytes().unwrap()[64..], bytes[64..]);
    }

    /// A NONE reference given a path the reader would not take (a tab, a
    /// non-ASCII byte) is written as a canonical null, so writer and reader
    /// agree and the fields after it still read where they are.
    #[test]
    fn a_none_reference_with_an_unreadable_path_is_written_as_null() {
        let layout = crate::TagLayout::from_json(crate::test_kits::definition("halo2_mcc/particle_physics.json"))
            .expect("H2 particle_physics layout");
        let mut bytes = vec![0u8; 64];
        bytes[36..40].copy_from_slice(b"vomp");
        bytes[60..64].copy_from_slice(b"!MLB");
        bytes.extend_from_slice(b"dfbt");
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&32u32.to_le_bytes());
        bytes.extend_from_slice(&[0xFF; 4]);
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&[0xFF; 4]);
        bytes.extend_from_slice(&5u32.to_le_bytes());
        bytes.extend_from_slice(&[0u8; 12]);

        let mut tag = super::read_classic_tag_file(&bytes, layout).expect("read");
        tag.root_mut()
            .field_mut("template")
            .expect("template")
            .set(crate::TagFieldData::TagReference(crate::tag_files::tag_fields::TagReferenceData {
                group_tag_and_name: Some((u32::MAX, "effects\\fire\tbad".to_owned())),
            }))
            .expect("set the reference");
        let written = tag.write_to_bytes().expect("write");
        let layout = crate::TagLayout::from_json(crate::test_kits::definition("halo2_mcc/particle_physics.json")).unwrap();
        let read = super::read_classic_tag_file(&written, layout).expect("read back");
        assert_eq!(read.root().read_int_any("flags"), Some(5));
        let template = read.root().field("template").and_then(|field| field.value());
        let Some(crate::TagFieldData::TagReference(reference)) = template else {
            panic!("not a reference: {template:?}");
        };
        assert!(reference.group_tag_and_name.as_ref().is_none_or(|(_, path)| path.is_empty()), "{reference:?}");
    }

    /// How a tag is held -- its big payloads in the file's bytes, its plain rows
    /// under one tree, a block without elements as no block at all -- shows in
    /// nothing it writes, and an edit changes its own bytes only.
    #[test]
    fn payloads_in_the_file_and_plain_rows_write_back_as_they_were() {
        use super::{ClassicEngine, TagBlockElements, TagSubChunkContent};
        use crate::{TagFieldData, TagFile};

        fn add(tag: &mut TagFile, path: &str) {
            tag.root_mut().field_path_mut(path).unwrap().as_block_mut().unwrap().add_element();
        }
        fn set(tag: &mut TagFile, path: &str, value: TagFieldData) {
            tag.root_mut().field_path_mut(path).unwrap().set(value).unwrap();
        }

        for (schema, engine) in [
            ("haloce_mcc/bitmap.json", ClassicEngine::HaloCe),
            ("halo2_mcc/bitmap.json", ClassicEngine::Halo2V4),
        ] {
            let path = crate::test_kits::definition(schema);
            let pixels: Vec<u8> = (0..40_000u32).map(|index| (index % 251) as u8).collect();
            let mut made = TagFile::new_classic(&path, engine).unwrap();
            set(&mut made, "processed pixel data", TagFieldData::Data(pixels.clone()));
            for width in 1..=3i16 {
                add(&mut made, "bitmaps");
                set(&mut made, &format!("bitmaps[{}]/width", width - 1), TagFieldData::ShortInteger(width));
            }
            add(&mut made, "sequences");
            add(&mut made, "sequences");
            add(&mut made, "sequences[0]/sprites");
            let file = made.write_to_bytes().unwrap();

            let (layout, _) = crate::TagLayout::from_json_shared(&path).unwrap();
            let shared_file = std::sync::Arc::new(file.clone());
            let mut tag = super::read_classic_tag_file_shared(shared_file.clone(), layout.clone()).unwrap();
            assert!(tag.write_to_bytes().unwrap() == file, "{schema}: the tag changed on the way through");
            let contents: Vec<_> =
                tag.main_stream().data.elements[0].sub_chunks.iter().map(|entry| &entry.content).collect();
            assert!(
                contents.iter().any(|content| matches!(content, TagSubChunkContent::Data(data)
                    if data.shared().is_some_and(|bytes| bytes.buffer().0 == std::sync::Arc::as_ptr(&shared_file) as usize))),
                "{schema}: the pixels were copied"
            );
            // A Halo 2 bitmap has a block of its own in each row, so a tree each.
            let one_tree = contents.iter().any(|content| matches!(
                content,
                TagSubChunkContent::Block(block)
                    if matches!(block.elements, TagBlockElements::Uniform { count: 3, .. })
            ));
            assert_eq!(one_tree, !engine.is_halo2(), "{schema}: the trees of the three bitmaps");
            let sprites = |tag: &TagFile, index: usize| {
                tag.root().field_path(&format!("sequences[{index}]/sprites")).unwrap().as_block().unwrap().len()
            };
            assert_eq!((sprites(&tag, 0), sprites(&tag, 1)), (1, 0), "{schema}");

            set(&mut tag, "bitmaps[1]/width", TagFieldData::ShortInteger(7));
            let written = tag.write_to_bytes().unwrap();
            let changed = written[64..].iter().zip(&file[64..]).filter(|(new, old)| new != old).count();
            assert_eq!((written.len(), changed), (file.len(), 1), "{schema}: one byte, in its place");

            // A block that had no elements gains one, and loses it again.
            add(&mut tag, "sequences[1]/sprites");
            let grown = tag.write_to_bytes().unwrap();
            let read = super::read_classic_tag_file(&grown, layout.clone()).unwrap();
            assert_eq!((sprites(&read, 0), sprites(&read, 1)), (1, 1), "{schema}");
            assert_eq!(read.root().field_path("processed pixel data").unwrap().as_data(), Some(&pixels[..]), "{schema}");
            tag.root_mut().field_path_mut("sequences[1]/sprites").unwrap().as_block_mut().unwrap().clear();
            assert!(tag.write_to_bytes().unwrap() == written, "{schema}: emptying the block leaves something behind");

            // Halo 2 only: bytes no field names, behind the body.
            if engine.is_halo2() {
                let longer = [file, vec![7; 20_000]].concat();
                let tag = super::read_classic_tag_file(&longer, layout).unwrap();
                assert!(tag.write_to_bytes().unwrap()[64..] == longer[64..], "{schema}: the appended bytes changed");
            }
        }
    }

    /// A block that gains its first element is saved with a header in its
    /// engine's width. The editors used to make a 16-byte one for any layout
    /// with tagged or versioned structs, which an `ambl` (V1) reader takes 12
    /// bytes of, reading the count from the version's high half.
    #[test]
    fn a_block_that_gains_elements_gets_its_engine_s_header() {
        use super::{ClassicEngine, Cursor, Endian, TagBlockData, TagBytes, TagPayload, encode_block, read_h2_block_header};
        let layout = crate::TagLayout::from_json(crate::test_kits::definition("halo2_mcc/model.json")).unwrap();
        let block_index = layout
            .block_layouts
            .iter()
            .position(|block| layout.get_string(block.name_offset).is_some_and(|name| name == "model_variant_block"))
            .unwrap();
        let mut block = TagBlockData {
            block_index: block_index as u32,
            flags: 0,
            raw_data: TagPayload::Own(Vec::new()),
            endian: Endian::Le,
            elements: Default::default(),
            classic: None,
        };
        block.add_element(&layout);
        for (engine, width) in [(ClassicEngine::Halo2V1, 12), (ClassicEngine::Halo2V4, 16)] {
            let mut out = Vec::new();
            encode_block(&layout, &block, engine, &mut out);
            assert_eq!(&out[..4], b"dfbt", "{engine:?}");
            let written = out.len();
            let (header, count, size) =
                read_h2_block_header(&mut Cursor::new(&TagBytes::of(out), 0), engine).unwrap();
            assert_eq!(header.len(), width, "{engine:?}");
            assert_eq!((count, size), (1, block.raw_data.len()), "{engine:?} header read back");
            assert_eq!(written - width, block.raw_data.len(), "{engine:?}: the element follows the header");
        }
    }

    /// Only the forms tools write today can be created.
    #[test]
    fn a_legacy_halo_2_form_is_refused() {
        for engine in [super::ClassicEngine::Halo2V1, super::ClassicEngine::Halo2V2, super::ClassicEngine::Halo2V3] {
            let result = crate::TagFile::new_classic(crate::test_kits::definition("halo2_mcc/weapon.json"), engine);
            assert!(matches!(result, Err(super::NewClassicTagError::LegacyEngine(e)) if e == engine));
        }
    }

    #[test]
    fn checksum_matches_crc32_without_final_xor() {
        // Standard CRC32("123456789") = 0xCBF43926 (with final inversion).
        // The classic algorithm omits the final XOR, so the result is the
        // standard value XOR 0xFFFFFFFF.
        assert_eq!(classic_checksum(b"123456789"), 0xCBF4_3926 ^ 0xFFFF_FFFF);
        // Empty input returns the init value (no bytes processed).
        assert_eq!(classic_checksum(b""), 0xFFFF_FFFF);
    }

    /// Every cut of a classic tag is refused, and none panics: a new Halo CE
    /// and Halo 2 tag (no kit needed), then shipped ones with blocks,
    /// references, string ids and data when the kits are set. A Halo CE body
    /// must be read exactly, so every cut is an error; a Halo 2 tag may keep
    /// bytes past its structure, so a cut there can still read.
    #[test]
    fn a_classic_tag_cut_at_any_length_is_refused_without_panicking() {
        fn cut_everywhere(bytes: &[u8], layout: &crate::TagLayout, engine: super::ClassicEngine, what: &str) {
            super::read_classic_tag_file(bytes, layout.clone()).unwrap_or_else(|e| panic!("{what} reads whole: {e}"));
            let mut refused = 0;
            for length in 0..bytes.len() {
                if super::read_classic_tag_file(&bytes[..length], layout.clone()).is_err() {
                    refused += 1;
                }
            }
            if engine == super::ClassicEngine::HaloCe {
                assert_eq!(refused, bytes.len(), "{what}: every cut is refused");
            } else {
                assert!(refused >= 64, "{what}: at least every cut into the header is refused ({refused})");
            }
        }

        for (schema, engine) in
            [("haloce_mcc/weapon.json", super::ClassicEngine::HaloCe), ("halo2_mcc/weapon.json", super::ClassicEngine::Halo2V4)]
        {
            let path = crate::test_kits::definition(schema);
            let bytes = crate::TagFile::new_classic(&path, engine).unwrap().write_to_bytes().unwrap();
            cut_everywhere(&bytes, &crate::TagLayout::from_json(&path).unwrap(), engine, schema);
        }

        for (var, schema, tag) in [
            ("BLAM_TEST_HCEEK", "haloce_mcc/weapon.json", "weapons/pistol/pistol.weapon"),
            ("BLAM_TEST_HCEEK", "haloce_mcc/projectile.json", "weapons/pistol/bullet.projectile"),
            ("BLAM_TEST_H2EK", "halo2_mcc/weapon.json", "objects/weapons/pistol/magnum/magnum.weapon"),
        ] {
            let Some(tags) = crate::test_kits::kit_tags(var) else { continue };
            let bytes = std::fs::read(tags.join(tag)).unwrap();
            let (_, engine) = super::ClassicHeader::parse(&bytes).expect("a classic tag");
            let layout = crate::TagLayout::from_json(crate::test_kits::definition(schema)).unwrap();
            cut_everywhere(&bytes, &layout, engine, tag);
        }
    }
}
