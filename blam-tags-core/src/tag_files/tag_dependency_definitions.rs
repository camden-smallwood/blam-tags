//! A tag's dependency list: the `want` stream (reach-tool_faux
//! `tag_dependency_definitions.h`, `tag_dependency_list_stream`;
//! `s_tag_dependency_list_definition` holding one
//! `s_tag_dependency_definition` per referenced tag), which the tools write
//! beside a tag's data so its references can be listed without reading it.
//!
//! What references what across tags is
//! [`tag_group_dependencies`](crate::tag_files::tag_group_dependencies).

use std::error::Error;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use crate::error::TagReadError;
use crate::io::*;
use crate::tag_files::single_tag_file::{TagFile, TagFileHeader, detect_endian};
use crate::tag_files::tag_group_layout::TagLayout;
use crate::tag_files::tag_group_stream_runtime::TagStream;

impl TagFile {
    /// Read only the optional dependency-list (`want`) stream from a tag file.
    /// Returns `Ok(None)` when the tag has no dependency-list stream.
    ///
    /// This intentionally skips the main `tag!` payload, which is useful for
    /// indexing references across very large tag folders.
    pub fn read_dependency_references<P: AsRef<Path>>(
        path: P,
    ) -> Result<Option<Vec<(u32, String)>>, TagReadError> {
        let mut reader = std::io::BufReader::with_capacity(64 * 1024, std::fs::File::open(path)?);
        reader.seek(SeekFrom::End(0))?;
        let tag_file_size = reader.stream_position()?;
        reader.seek(SeekFrom::Start(0))?;

        let mut fixed_header = [0u8; 64];
        if tag_file_size >= fixed_header.len() as u64 {
            reader.read_exact(&mut fixed_header)?;
            reader.seek(SeekFrom::Start(0))?;
            if crate::tag_files::tag_files_dx9::ClassicHeader::parse(&fixed_header).is_some() {
                return Ok(None);
            }
            // A Halo 5 tag has no dependency-list stream either, and no
            // `BLAM` header to find one by: answered as "none" like a classic
            // tag, so a caller falls back to reading it whole instead of
            // taking the error as an unreadable tag.
            #[cfg(feature = "halo5")]
            if crate::tag_files::single_tag_file_halo5::looks_like_halo5(&fixed_header) {
                return Ok(None);
            }
        }

        let endian = detect_endian(&mut reader, tag_file_size)?;
        let _header = TagFileHeader::read(&mut reader, endian)?;

        let tag_chunk_header = read_chunk_header(&mut reader, endian)?;
        if tag_chunk_header.signature != u32::from_be_bytes(*b"tag!") {
            return Ok(None);
        }
        if tag_chunk_header.version != 0 {
            return Err(TagReadError::BadChunkVersion {
                chunk: "tag stream",
                version: tag_chunk_header.version,
            });
        }
        // Skip the tag stream by its INNER chunk sizes, not the outer size:
        // MCC's current tool.exe leaves recompiled render_method_definitions
        // with an outer size short of the content it wrote (see the tolerant
        // check in `TagStream::read`), and a stale-size seek here lands
        // mid-`tgst` and misreads the next stream's signature.
        for expected in [*b"blay", *b"bdat"] {
            let offset = reader.stream_position()?;
            let header = read_chunk_header(&mut reader, endian)?;
            if header.signature != u32::from_be_bytes(expected) {
                return Err(TagReadError::BadChunkSignature {
                    offset,
                    expected,
                    got: header.signature.to_be_bytes(),
                });
            }
            let payload = reader.stream_position()?;
            reader.seek(SeekFrom::Start(payload + u64::from(header.size)))?;
        }

        while reader.stream_position()? != tag_file_size {
            let chunk_header_offset = reader.stream_position()?;
            let chunk_signature = read_u32(&mut reader, endian)?;
            reader.seek(SeekFrom::Start(chunk_header_offset))?;
            match &chunk_signature.to_be_bytes() {
                b"want" => {
                    let stream = TagStream::read(chunk_signature, &mut reader, endian, tag_file_size)?;
                    let Some(root) = crate::tag_files::tag_groups::stream_root(&stream) else {
                        return Ok(Some(Vec::new()));
                    };
                    let mut refs = Vec::new();
                    collect_tag_references(&root, &mut refs);
                    return Ok(Some(refs));
                }
                b"info" | b"assd" => {
                    let chunk_header = read_chunk_header(&mut reader, endian)?;
                    let payload_start = reader.stream_position()?;
                    reader.seek(SeekFrom::Start(
                        payload_start + u64::from(chunk_header.size),
                    ))?;
                }
                signature => {
                    return Err(TagReadError::UnknownSubChunkSignature {
                        context: "tag-file top-level",
                        signature: *signature,
                    });
                }
            }
        }

        Ok(None)
    }

    /// Attach an empty `want` (dependency list) stream with one
    /// zero-filled root element. No-op if a dependency list is
    /// already present. `schema_path` is the per-group JSON for
    /// `tag_dependency_list` — required only if no stream exists.
    pub fn add_dependency_list<P: AsRef<Path>>(
        &mut self,
        schema_path: P,
    ) -> Result<(), Box<dyn Error>> {
        if self.dependency_list_stream.is_some() {
            return Ok(());
        }
        let layout = TagLayout::from_json(schema_path)?;
        self.dependency_list_stream = Some(TagStream::new_default(layout));
        Ok(())
    }

    /// Drop the `want` stream if present.
    pub fn remove_dependency_list(&mut self) {
        self.dependency_list_stream = None;
    }

    /// Rebuild the `want` stream's dependency list from this tag's
    /// own data. Walks the `tag!` root recursively, collects every
    /// non-null `tag_reference` (duplicates preserved, in encounter
    /// order), filters out `impo`-group references, and writes one
    /// dependency entry per remaining ref (flags=0). Creates the
    /// stream first via `schema_path` if missing.
    ///
    /// Matches 98.8% of observed tag bytes exactly; the rest are
    /// covered by the `impo` filter (measured by a corpus-wide
    /// want-vs-dependencies correlation study).
    pub fn rebuild_dependency_list<P: AsRef<Path>>(
        &mut self,
        schema_path: P,
    ) -> Result<(), Box<dyn Error>> {
        // 1. Collect every non-null tag_reference in the tag's data.
        let impo = u32::from_be_bytes(*b"impo");
        let mut refs: Vec<(u32, String)> = Vec::new();
        collect_tag_references(&self.root(), &mut refs);
        refs.retain(|(g, _)| *g != impo);

        // 2. Ensure the stream exists.
        if self.dependency_list_stream.is_none() {
            self.add_dependency_list(schema_path)?;
        }

        // 3. Populate its dependencies block.
        let mut root = self
            .dependency_list_mut()
            .ok_or("dependency_list_stream missing after add")?;
        let mut dep_field = root
            .field_path_mut("dependencies")
            .ok_or("want root missing `dependencies` field")?;
        let mut deps = dep_field
            .as_block_mut()
            .ok_or("`dependencies` is not a block")?;
        deps.clear();
        for (g, p) in refs {
            let i = deps.add_element();
            let mut elem = deps
                .element_mut(i)
                .expect("newly added element should be accessible");
            let mut df = elem
                .field_path_mut("dependency")
                .ok_or("dependency element missing `dependency` field")?;
            df.set(crate::TagFieldData::TagReference(crate::TagReferenceData {
                group_tag_and_name: Some((g, p)),
            }))
            .map_err(|e| format!("set tag_reference failed: {e:?}"))?;
        }
        Ok(())
    }
}

//
// Private walker — collects every non-null tag_reference in a tag's
// data tree. Recurses into struct / block / array fields. Resources
// are intentionally not walked; corpus correlation showed 98.8%
// exact match without them (the rest accounted for by the `impo`
// filter applied by the caller).
//
fn collect_tag_references(st: &crate::TagStruct<'_>, out: &mut Vec<(u32, String)>) {
    for f in st.fields() {
        collect_from_field(&f, out);
    }
}

fn collect_from_field(f: &crate::TagField<'_>, out: &mut Vec<(u32, String)>) {
    if let Some(nested) = f.as_struct() {
        collect_tag_references(&nested, out);
        return;
    }
    if let Some(block) = f.as_block() {
        for elem in block.iter() {
            collect_tag_references(&elem, out);
        }
        return;
    }
    if let Some(arr) = f.as_array() {
        for elem in arr.iter() {
            collect_tag_references(&elem, out);
        }
        return;
    }
    // Check the type before decoding: `value()` would copy every data blob and
    // name every enum and flag in the tag just to find the references.
    if f.field_type() == crate::TagFieldType::TagReference
        && let Some(crate::TagFieldData::TagReference(r)) = f.value()
        && let Some((g, p)) = r.group_tag_and_name {
            out.push((g, p));
    }
}
