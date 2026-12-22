//! The chunks of the monolithic index file.
//!
//! `blob_index.dat` is a tree of the tag files' own chunks (a 4-byte
//! signature, a version and a size, all big-endian), but it is read
//! differently: a reader walks an unknown run of sibling chunks and decides
//! by the signature. [`MonolithicChunk`] is one of them with its content as a
//! cursor of its own, so what reads the content cannot run into the next
//! chunk, and a chunk nobody reads is passed over by doing nothing:
//!
//! ```ignore
//! while input.remaining() > 0 {
//!     let chunk = MonolithicChunk::read(input)?;
//!     match &chunk.signature.to_be_bytes() {
//!         b"indx" => index = Some(TagFileIndex::read(chunk)?),
//!         // …
//!         _ => {}
//!     }
//! }
//! ```

use crate::error::TagReadError;
use crate::io::slice::Cursor;

/// A chunk of `blob_index.dat`: its header, and a cursor over its content.
/// Positions of the cursor are those of the whole file.
#[derive(Debug, Clone)]
pub struct MonolithicChunk<'a> {
    /// 4-byte signature, BE-packed (use `signature.to_be_bytes()` to
    /// recover ASCII).
    pub signature: u32,
    /// Per-chunk-type version. Most chunks are v0; `tgin` is v1;
    /// `blok` is v1; the rest are inspection-as-found.
    pub version: u32,
    /// The declared content, without the 12-byte header.
    pub content: Cursor<'a>,
}

impl<'a> MonolithicChunk<'a> {
    /// The chunk at `input`'s position; `input` moves behind its content.
    ///
    /// The content must sit inside what `input` reads: an oversized unknown
    /// chunk would otherwise be passed over together with the siblings after
    /// it (which then read as missing), and an oversized container would claim
    /// its parent's siblings as its own children.
    pub fn read(input: &mut Cursor<'a>) -> Result<Self, TagReadError> {
        let header = input.chunk_header()?;
        let content = input.within(header.size, chunk_name(header.signature))?;
        Ok(Self { signature: header.signature, version: header.version, content })
    }
}

/// A cursor over the next `count` records of `stride` bytes; `input` moves
/// behind them. A count `chunk` has no room for is refused here, before
/// anything is allocated for it.
pub(super) fn records<'a>(
    input: &mut Cursor<'a>,
    count: u32,
    stride: u32,
    chunk: &'static str,
) -> Result<Cursor<'a>, TagReadError> {
    let size = u64::from(count) * u64::from(stride);
    let size = u32::try_from(size).map_err(|_| TagReadError::SizeExceedsInput {
        chunk,
        size,
        available: input.remaining() as u64,
    })?;
    input.within(size, chunk)
}

/// The name an extent error reports for a chunk: the known ones by
/// signature, anything else generically.
fn chunk_name(signature: u32) -> &'static str {
    match &signature.to_be_bytes() {
        b"tgin" => "tgin",
        b"mtfi" => "mtfi",
        b"mtag" => "mtag",
        b"indx" => "indx",
        b"tags" => "tags",
        b"cash" => "cash",
        b"blok" => "blok",
        b"hpls" => "hpls",
        b"part" => "part",
        b"mtdp" => "mtdp",
        b"mreg" => "mreg",
        _ => "tag index child",
    }
}
