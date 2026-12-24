//! Top-level tag stream: the `tag!` / `want` / `info` / `assd`
//! chunks that sit directly under the tag file header. Each stream
//! wraps a `blay` block layout and a `bdat` root block data chunk —
//! same structure, different content (main data, dependency list,
//! import info, asset depot storage).

use std::io::{Read, Seek, SeekFrom};
use std::sync::Arc;

use crate::error::TagReadError;
use crate::io::slice::Cursor;
use crate::io::{begin_tag_chunk, end_tag_chunk, Endian};
use crate::tag_files::single_tag_file::{detect_endian, TagFileHeader};
use crate::tag_files::single_tag_file_layout::SingleTagFileLayoutIdentifier;
use crate::tag_files::tag_data::{TagBlockData, TreeReader};
use crate::tag_files::tag_group_layout::TagLayout;
use crate::tag_files::tag_payload::TagBytes;
use crate::tag_files::tag_skim::passes_over_rows;

/// One of the four top-level chunks in a tag file: `tag!` (main
/// payload), `want` (dependency list), `info` (import info), or
/// `assd` (asset depot storage). All four share the same structure:
/// a `blay` block layout followed by a `bdat` block data. The chunk
/// signature is passed in by the caller since it determines *which*
/// stream is being read, not *how* it's shaped.
#[derive(Debug, Clone)]
pub struct TagStream {
    /// The `blay` chunk — the schema (structs, blocks, fields, types)
    /// used to interpret `data`.
    ///
    /// Shared: a layout is never changed once built, so a cloned tag and
    /// every tag read through one cached definition hold the same one. The
    /// rare caller that does change it (the classic reader's per-engine
    /// sizes) goes through [`Arc::make_mut`], which copies it only while it
    /// is shared.
    pub layout: Arc<TagLayout>,
    /// What stands in front of the layout in this file's `blay` chunk. It is
    /// the file's own: tags of different builds share one layout.
    pub identifier: SingleTagFileLayoutIdentifier,
    /// The `bdat` chunk — the root block whose elements are the actual
    /// tag values, shaped by `layout`.
    pub data: TagBlockData,
}

impl TagStream {
    /// Read a stream chunk. Caller supplies the expected outer signature
    /// (`b"tag!"`, `b"want"`, `b"info"`, or `b"assd"`); the function
    /// validates it and parses the `blay` + `bdat` body. `input` is left behind
    /// the body.
    ///
    /// `file` is the bytes `input` reads, for the long payloads: the tree
    /// points into them. With `skip`, payloads of more than
    /// [`TagSkim::PAYLOAD`](crate::tag_files::tag_skim::TagSkim::PAYLOAD) bytes
    /// are passed over
    /// ([`TagPayload::Passed`](crate::tag_files::tag_payload::TagPayload::Passed)).
    pub fn read(
        chunk_signature: u32,
        input: &mut Cursor<'_>,
        file: &TagBytes,
        skip: bool,
    ) -> Result<Self, TagReadError> {
        let mut reader = TreeReader::in_memory(input, file, skip)?;
        let stream = Self::read_chunks(chunk_signature, &mut reader)?;
        let behind = reader.position();
        input.seek(behind)?;
        Ok(stream)
    }

    /// The header and the `tag!` stream of a tag file that is not in memory,
    /// with seeks past the big payloads. What is behind the stream is not
    /// looked at.
    pub(in crate::tag_files) fn skim(
        input: &mut (impl Read + Seek),
    ) -> Result<(TagFileHeader, Endian, Self), TagReadError> {
        let size = input.seek(SeekFrom::End(0))?;
        input.seek(SeekFrom::Start(0))?;
        let mut head = [0u8; 64];
        input.read_exact(&mut head)?;
        let endian = detect_endian(&head)?;
        let header = TagFileHeader::read(&mut Cursor::new(&head, 0, endian))?;

        let mut reader = TreeReader::of_file(input, size, head.len(), endian)?;
        reader.skip_rows = passes_over_rows(header.group_tag);
        let stream = Self::read_chunks(u32::from_be_bytes(*b"tag!"), &mut reader)?;
        // As for a tag read whole: `TagFile::root` hands out the first element.
        if stream.data.elements.is_empty() {
            return Err(TagReadError::EmptyRootBlock);
        }
        Ok((header, endian, stream))
    }

    fn read_chunks(chunk_signature: u32, reader: &mut TreeReader<'_>) -> Result<Self, TagReadError> {
        // Outer chunk: one of tag!/want/info/assd. Errors name it "tag
        // stream" since the dynamic name can't be a `&'static str`.
        // Its size is read but not checked; see the note after `bdat`.
        reader.expect_chunk(chunk_signature, 0, "tag stream")?;

        // Shared with every tag read before whose `blay` chunk is the same
        // bytes, as tool's layout cache shares it.
        let (layout, identifier) = reader.layout()?;
        let root_block_layout = &layout.block_layouts[layout.header.tag_group_block_index as usize];

        // The 'bdat' chunk — version 1, not 0.
        let block_data_header = reader.expect_chunk(u32::from_be_bytes(*b"bdat"), 1, "bdat")?;
        let block_data = reader.enter(block_data_header.size, "bdat")?;
        let data = TagBlockData::read(&layout, root_block_layout, reader, 0)?;
        reader.leave(&block_data)?;

        // The outer stream size is deliberately NOT validated. MCC's current
        // tool.exe rewrites a recompiled tag's inner chunk sizes — blay,
        // tgbl, tgst, bdat — but leaves this outer one stale, and it drifts
        // in BOTH directions: a render_method_definition it injects
        // material-model options into (`two_lobe_ggx`; on Reach also
        // `pbr_metallic_roughness`) declares less than it holds, while a
        // recompiled render_method_option that shrank declares more, reaching
        // into the middle of the `want` stream that follows. In both shipped
        // failure cases the next stream's header sits exactly at the walked
        // position, so the strictly-validated inner chunks above are the
        // truth and the callers all continue from the reader's position, not
        // from this size.

        Ok(Self { layout, identifier, data })
    }

    /// Build a new stream containing the given layout and a root
    /// block with exactly one zero-filled default element. Used by
    /// `TagFile::new` when creating a tag from a schema.
    pub fn new_default(layout: impl Into<Arc<TagLayout>>) -> Self {
        let layout = layout.into();
        let root_block_index = layout.header.tag_group_block_index;
        // MCC tags are written little-endian.
        let data = TagBlockData::new_root_default(&layout, root_block_index, Endian::Le);
        let identifier = layout.identifier();
        Self { layout, identifier, data }
    }

    /// Write this stream as a `tag!` / `want` / `info` / `assd` chunk.
    /// The payload is a `blay` chunk (block layout) followed by a
    /// `bdat` chunk (block data). Both the outer stream chunk and
    /// `blay` have version 0; `bdat` has version 1.
    pub fn write(&self, chunk_signature: u32, out: &mut Vec<u8>) -> std::io::Result<()> {
        let stream = begin_tag_chunk(out, chunk_signature, 0);

        // blay chunk
        self.layout.write_as(&self.identifier, out)?;

        // bdat chunk — wraps the root TagBlockData chunk (tgbl).
        let bdat = begin_tag_chunk(out, u32::from_be_bytes(*b"bdat"), 1);
        self.data.write(&self.layout, out)?;
        end_tag_chunk(out, bdat);

        end_tag_chunk(out, stream);
        Ok(())
    }
}
