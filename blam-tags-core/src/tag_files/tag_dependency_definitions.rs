//! A tag's dependency list: the `want` stream (reach-tool_faux
//! `tag_dependency_definitions.h`, `tag_dependency_list_stream`;
//! `s_tag_dependency_list_definition` holding one
//! `s_tag_dependency_definition` per referenced tag), which the tools write
//! beside a tag's data so its references can be listed without reading it.
//!
//! What references what across tags is
//! [`tag_group_dependencies`](crate::tag_files::tag_group_dependencies).

use std::error::Error;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use crate::error::TagReadError;
use crate::io::slice::Cursor;
use crate::io::{Endian, TagChunkHeader};
use crate::tag_files::single_tag_file::{detect_endian, file_bytes, TagFile};
use crate::tag_files::tag_group_stream_runtime::TagStream;
use crate::tag_files::tag_groups::{stream_root, stream_root_mut, TagStruct, TagStructMut};

impl TagFile {
    /// Root element of the `want` stream — the dependency list — if
    /// this tag has one that reads. Most tags do.
    pub fn dependency_list(&self) -> Option<TagStruct<'_>> {
        stream_root(self.side_stream(*b"want")?)
    }

    /// Mutable counterpart of [`TagFile::dependency_list`].
    pub fn dependency_list_mut(&mut self) -> Option<TagStructMut<'_>> {
        stream_root_mut(self.side_stream_mut(*b"want")?)
    }

    /// Read only the optional dependency-list (`want`) stream from a tag file.
    /// Returns `Ok(None)` when the tag has no dependency-list stream.
    ///
    /// This intentionally skips the main `tag!` payload, which is useful for
    /// indexing references across very large tag folders.
    pub fn read_dependency_references<P: AsRef<Path>>(
        path: P,
    ) -> Result<Option<Vec<(u32, String)>>, TagReadError> {
        let mut file = File::open(path)?;
        let file_size = file.seek(SeekFrom::End(0))?;
        file.seek(SeekFrom::Start(0))?;
        let mut fixed_header = Vec::with_capacity(64);
        file.by_ref().take(64).read_to_end(&mut fixed_header)?;
        if fixed_header.len() == 64 {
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
        let endian = detect_endian(&fixed_header)?;

        let mut at = 64;
        let main_stream = chunk_header_at(&mut file, at, endian)?;
        if main_stream.signature != u32::from_be_bytes(*b"tag!") {
            return Ok(None);
        }
        if main_stream.version != 0 {
            return Err(TagReadError::BadChunkVersion { chunk: "tag stream", version: main_stream.version });
        }
        at = stream_end(&mut file, at, endian)?;

        while at != file_size {
            let signature = chunk_header_at(&mut file, at, endian)?.signature;
            match &signature.to_be_bytes() {
                b"want" => {
                    let end = stream_end(&mut file, at, endian)?;
                    file.seek(SeekFrom::Start(at))?;
                    let mut bytes = Vec::new();
                    file.by_ref().take(end - at).read_to_end(&mut bytes)?;
                    let bytes = file_bytes(bytes)?;
                    let stream = TagStream::read(signature, &mut Cursor::new(&bytes, 0, endian), &bytes, false)
                        .map_err(|error| error.at_base(at))?;
                    let mut refs = Vec::new();
                    if let Some(root) = stream_root(&stream) {
                        collect_tag_references(&root, &mut refs);
                    }
                    return Ok(Some(refs));
                }
                b"info" | b"assd" => at = stream_end(&mut file, at, endian)?,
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
        self.attach_side_stream(*b"want", schema_path.as_ref())
    }

    /// Drop the `want` stream if present.
    pub fn remove_dependency_list(&mut self) {
        self.detach_side_stream(*b"want");
    }

    /// Rebuild the `want` stream's dependency list from this tag's
    /// own data. Walks the `tag!` root recursively, collects every
    /// non-null `tag_reference` (duplicates preserved, in encounter
    /// order), filters out `impo`-group references, and writes one
    /// dependency entry per remaining ref (flags=0). Creates the
    /// stream first via `schema_path` if missing.
    ///
    /// A damaged list is replaced, since nothing of it is kept anyway. Only
    /// where its end cannot be found, and other streams may be behind it, is
    /// that an error: [`Self::remove_dependency_list`] drops all of it.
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

        // 2. Ensure the stream exists and can be changed.
        if !self.drop_damaged_side_stream(*b"want") {
            return Err("the tag's dependency list is damaged and where it ends is not known, so it cannot be rebuilt".into());
        }
        self.add_dependency_list(schema_path)?;

        // 3. Populate its dependencies block.
        let mut root = self
            .dependency_list_mut()
            .ok_or("no dependency list after adding one")?;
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

/// The chunk header at `at` in `file`, read on its own.
fn chunk_header_at(file: &mut File, at: u64, endian: Endian) -> Result<TagChunkHeader, TagReadError> {
    let mut bytes = [0u8; 12];
    file.seek(SeekFrom::Start(at))?;
    file.read_exact(&mut bytes)?;
    Cursor::new(&bytes, 0, endian).chunk_header()
}

/// Where the stream at `at` in `file` ends, by the sizes of the two chunks
/// inside it, not by the stream's own: MCC's current tool.exe leaves
/// recompiled render_method_definitions with an outer size short of the
/// content it wrote (see [`TagStream::read`]), and a seek by it lands
/// mid-`tgst` and misreads the next stream's signature.
fn stream_end(file: &mut File, at: u64, endian: Endian) -> Result<u64, TagReadError> {
    let mut at = at + 12;
    for expected in [*b"blay", *b"bdat"] {
        let header = chunk_header_at(file, at, endian)?;
        if header.signature != u32::from_be_bytes(expected) {
            return Err(TagReadError::BadChunkSignature {
                offset: at,
                expected,
                got: header.signature.to_be_bytes(),
            });
        }
        at += 12 + u64::from(header.size);
    }
    Ok(at)
}

//
// Private walker — collects every non-null tag_reference in a tag's
// data tree. Recurses into struct / block / array fields. Resources
// are intentionally not walked; corpus correlation showed 98.8%
// exact match without them (the rest accounted for by the `impo`
// filter applied by the caller).
//
fn collect_tag_references(st: &TagStruct<'_>, out: &mut Vec<(u32, String)>) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_kits::{definition, TempDir};
    use crate::{TagFieldData, TagReferenceData};

    /// The list read on its own, past the main stream, is the list the tag
    /// holds; a stale size in the main stream's own header does not matter, and
    /// a tag without one has none.
    #[test]
    fn the_dependency_list_reads_without_the_rest_of_the_tag() {
        let dir = TempDir::new("blam-tags-dependency-references");
        let path = dir.join("list.scenery");
        let mut tag = TagFile::new(definition("halo3_mcc/scenery.json")).expect("a new Halo 3 scenery");
        tag.write(&path).unwrap();
        assert!(matches!(TagFile::read_dependency_references(&path), Ok(None)));

        let model = (u32::from_be_bytes(*b"hlmt"), "objects\\crate".to_owned());
        tag.root_mut()
            .field_path_mut("object/model")
            .expect("a scenery names its model")
            .set(TagFieldData::TagReference(TagReferenceData { group_tag_and_name: Some(model.clone()) }))
            .expect("set the model");
        tag.rebuild_dependency_list(definition("halo3_mcc/tag_dependency_list.json")).expect("the list is made");
        let mut file = tag.write_to_bytes().unwrap();
        file[64 + 8..64 + 12].copy_from_slice(&16u32.to_le_bytes());
        std::fs::write(&path, &file).unwrap();
        assert_eq!(TagFile::read_dependency_references(&path).unwrap(), Some(vec![model]));

        file.truncate(file.len() - 1);
        std::fs::write(&path, &file).unwrap();
        assert!(TagFile::read_dependency_references(&path).is_err(), "a list cut short is an error");
    }
}
