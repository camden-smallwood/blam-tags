//! Top-level tag stream: the `tag!` / `want` / `info` / `assd`
//! chunks that sit directly under the tag file header. Each stream
//! wraps a `blay` block layout and a `bdat` root block data chunk —
//! same structure, different content (main data, dependency list,
//! import info, asset depot storage).

use std::io::{Read, Seek};
use std::sync::Arc;

use crate::tag_files::tag_data::TagBlockData;
use crate::error::TagReadError;
use crate::io::*;
use crate::tag_files::tag_group_layout::TagLayout;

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
    /// The `bdat` chunk — the root block whose elements are the actual
    /// tag values, shaped by `layout`.
    pub data: TagBlockData,
}

impl TagStream {
    /// Read a stream chunk. Caller supplies the expected outer signature
    /// (`b"tag!"`, `b"want"`, `b"info"`, or `b"assd"`); the function
    /// validates it and parses the `blay` + `bdat` body.
    ///
    /// `end` is the length of the input: no chunk inside may claim bytes
    /// past it.
    pub fn read<R: Seek + Read>(
        chunk_signature: u32,
        reader: &mut std::io::BufReader<R>,
        endian: Endian,
        end: u64,
    ) -> Result<Self, TagReadError> {
        // Outer chunk: one of tag!/want/info/assd. Errors name it "tag
        // stream" since the dynamic name can't be a `&'static str`.
        // Its size is read but not checked; see the note after `bdat`.
        let _chunk_header = read_expected_chunk_header(reader, chunk_signature, 0, "tag stream", endian)?;

        //
        // Now we're inside the chunk, read the 'blay' chunk
        //

        // Shared with every tag read before whose `blay` chunk is the same
        // bytes, as tool's layout cache shares it (`layout_cache`).
        let layout = crate::tag_files::single_tag_file_layout::read_layout_shared(reader, endian, end)?;
        let root_block_layout = &layout.block_layouts[layout.header.tag_group_block_index as usize];

        // The 'bdat' chunk — version 1, not 0.
        let block_data_header =
            read_expected_chunk_header(reader, u32::from_be_bytes(*b"bdat"), 1, "bdat", endian)?;
        let block_data_offset = reader.stream_position()?;

        let block_data_end = bounded_chunk_end(block_data_offset, block_data_header.size, end, "bdat")?;
        let tag_block_data = TagBlockData::read(
            &layout,
            root_block_layout,
            reader,
            endian,
            block_data_end,
            0,
            &mut crate::tag_files::tag_data::ReadCache::default(),
        )?;

        check_chunk_end(reader, "bdat", block_data_offset, block_data_header.size)?;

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

        Ok(Self {
            layout,
            data: tag_block_data,
        })
    }

    /// Build a new stream containing the given layout and a root
    /// block with exactly one zero-filled default element. Used by
    /// `TagFile::new` when creating a tag from a schema.
    pub fn new_default(layout: impl Into<Arc<TagLayout>>) -> Self {
        let layout = layout.into();
        let root_block_index = layout.header.tag_group_block_index;
        // MCC tags are written little-endian.
        let data = TagBlockData::new_root_default(&layout, root_block_index, Endian::Le);
        Self { layout, data }
    }

    /// Write this stream as a `tag!` / `want` / `info` / `assd` chunk.
    /// The payload is a `blay` chunk (block layout) followed by a
    /// `bdat` chunk (block data). Both the outer stream chunk and
    /// `blay` have version 0; `bdat` has version 1.
    pub fn write(&self, chunk_signature: u32, out: &mut Vec<u8>) -> std::io::Result<()> {
        let stream = begin_tag_chunk(out, chunk_signature, 0);

        // blay chunk
        self.layout.write(out)?;

        // bdat chunk — wraps the root TagBlockData chunk (tgbl).
        let bdat = begin_tag_chunk(out, u32::from_be_bytes(*b"bdat"), 1);
        self.data.write(&self.layout, out)?;
        end_tag_chunk(out, bdat);

        end_tag_chunk(out, stream);
        Ok(())
    }
}
