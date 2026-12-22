//! How much heap memory a parsed [`TagFile`] holds, for a caller that keeps
//! many of them (the raw table, an editor's undo history) and budgets by size.
//!
//! An estimate, counted by walking the tag and summing what each container has
//! allocated: every `Vec`'s capacity times its element size, each nested
//! block's and struct's own records, the file's buffer if a payload is a part
//! of it, the layouts and, for a Halo 5 tag, its native tables. It does not
//! count the allocator's per-allocation overhead, so the process's real use is
//! somewhat higher, and a Halo 5 tag's hash maps are counted by their capacity,
//! not by the table the standard library allocates.
//!
//! What tags share is held once and counted once: [`SeenBlocks`] remembers
//! what was counted.

use std::collections::HashSet;
use std::mem::{size_of, size_of_val};
use std::sync::Arc;

use crate::tag_files::single_tag_file::{TagContainer, TagFile};
use crate::tag_files::tag_data::{
    ClassicBlockData, ClassicStructHeader, TagBlockData, TagBlockElements, TagResourceChunk, TagStructData,
    TagSubChunkContent, TagSubChunkEntry,
};
use crate::tag_files::tag_group_layout::TagLayout;
use crate::tag_files::tag_group_stream_runtime::TagStream;
use crate::tag_files::tag_payload::{TagBytes, TagPayload};
use crate::xsync::XSyncState;

/// The heap memory a [`TagFile`] holds.
///
/// A clone of a tag shares everything with it at first: layouts, child blocks,
/// the file's bytes. An edit gives it copies of the blocks on the way to what
/// it changed. [`TagFile::heap_size`] counts what one tag keeps alive;
/// [`TagFile::heap_size_unseen`] what each of several adds.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TagHeapSize {
    /// The field values and their tree: element bytes, nested blocks and
    /// structs, strings, data fields, resources, classic headers, and the
    /// whole buffer of the file when some payload is still in it. Bytes.
    pub data: usize,
    /// The layouts of the tag's streams, which every tag read through the same
    /// definition shares. Bytes.
    pub layouts: usize,
    /// A Halo 5 tag's original native file and relocation tables; zero for any
    /// other tag. Bytes.
    pub native: usize,
}

impl TagHeapSize {
    /// Everything the tag holds alive: `data + layouts + native`.
    pub fn total(&self) -> usize {
        self.data + self.layouts + self.native
    }
}

/// Addresses of shared blocks, layouts and file buffers already counted: what
/// [`TagFile::heap_size_unseen`] is asked with for a row of tags. Good for as
/// long as the tags counted into it live, as an address is used again.
#[derive(Default)]
pub struct SeenBlocks(HashSet<usize>);

impl TagFile {
    /// An estimate of the heap memory this tag holds; see [`TagHeapSize`] for
    /// what is counted and what a clone shares.
    pub fn heap_size(&self) -> TagHeapSize {
        self.heap_size_unseen(&mut SeenBlocks::default())
    }

    /// Only what is not in `seen` yet, which it is afterwards: call it for a
    /// row of tags that share blocks, newest first, with one set.
    pub fn heap_size_unseen(&self, seen: &mut SeenBlocks) -> TagHeapSize {
        let mut size = TagHeapSize {
            data: self.held_warnings().map(|warning| size_of::<String>() + warning.capacity()).sum(),
            ..TagHeapSize::default()
        };
        match &self.container {
            TagContainer::Classic { header, .. } => size.data += header.capacity(),
            // Ahead of the tree, whose payloads are parts of the native file.
            #[cfg(feature = "halo5")]
            TagContainer::Halo5(native) => {
                if seen.is_first(native) {
                    size.native = size_of::<crate::tag_files::single_tag_file_halo5::NativeTag>() + native.heap_size();
                }
                size.native += seen.buffer(native.file());
            }
            TagContainer::Mcc => {}
        }
        seen.stream(self.main_stream(), &mut size);
        for (bytes, stream) in self.held_side_streams() {
            size.data += bytes.map_or(0, |bytes| seen.buffer(bytes));
            if let Some(stream) = stream {
                seen.stream(stream, &mut size);
            }
        }
        size
    }
}

impl SeenBlocks {
    /// Whether `shared` was not counted yet; it is from now on.
    fn is_first<T>(&mut self, shared: &Arc<T>) -> bool {
        self.0.insert(Arc::as_ptr(shared) as usize)
    }

    fn stream(&mut self, stream: &TagStream, size: &mut TagHeapSize) {
        size.data += self.block(&stream.data);
        if self.is_first(&stream.layout) {
            size.layouts += size_of::<TagLayout>() + layout_heap_size(&stream.layout);
        }
    }

    /// The buffer `bytes` are a part of, all of which they keep.
    fn buffer(&mut self, bytes: &TagBytes) -> usize {
        let (address, size) = bytes.buffer();
        if self.0.insert(address) { size } else { 0 }
    }

    fn payload(&mut self, payload: &TagPayload) -> usize {
        match payload {
            TagPayload::Own(bytes) => bytes.capacity(),
            TagPayload::Shared(bytes) => self.buffer(bytes),
            TagPayload::Passed { .. } => 0,
        }
    }

    fn block(&mut self, block: &TagBlockData) -> usize {
        self.payload(&block.raw_data)
            + self.elements(&block.elements)
            + block.classic.as_ref().map_or(0, |classic| {
                size_of::<ClassicBlockData>()
                    + classic.header.as_ref().map_or(0, Vec::capacity)
                    + classic.trailing.as_ref().map_or(0, |trailing| self.payload(trailing))
            })
    }

    /// A uniform block's shared tree counts once, as it is held.
    fn elements(&mut self, elements: &TagBlockElements) -> usize {
        match elements {
            TagBlockElements::Tree(trees) => {
                vec_bytes(trees) + trees.iter().map(|tree| self.structure(tree)).sum::<usize>()
            }
            TagBlockElements::Uniform { scaffold, .. } => size_of::<TagStructData>() + self.structure(scaffold),
        }
    }

    fn structure(&mut self, structure: &TagStructData) -> usize {
        structure.classic_struct_header.as_ref().map_or(0, |_| size_of::<ClassicStructHeader>())
            + slice_bytes::<TagSubChunkEntry>(&structure.sub_chunks)
            + structure.sub_chunks.iter().map(|entry| self.content(&entry.content)).sum::<usize>()
    }

    fn content(&mut self, content: &TagSubChunkContent) -> usize {
        match content {
            TagSubChunkContent::Struct(structure) => self.structure(structure),
            TagSubChunkContent::Block(block) => {
                if self.is_first(block) { size_of::<TagBlockData>() + self.block(block) } else { 0 }
            }
            TagSubChunkContent::Array(elements) => {
                slice_bytes(elements) + elements.iter().map(|element| self.structure(element)).sum::<usize>()
            }
            TagSubChunkContent::Data(payload) => self.payload(payload),
            TagSubChunkContent::TagReference(bytes)
            | TagSubChunkContent::StringId(bytes)
            | TagSubChunkContent::OldStringId(bytes)
            | TagSubChunkContent::ApiInterop(bytes) => bytes.capacity(),
            TagSubChunkContent::Resource(resource) => size_of::<TagResourceChunk>() + self.resource(resource),
            TagSubChunkContent::EmptyBlock { .. } | TagSubChunkContent::EmptyPlaceholder => 0,
        }
    }

    fn resource(&mut self, resource: &TagResourceChunk) -> usize {
        match resource {
            TagResourceChunk::Null => 0,
            TagResourceChunk::Exploded { exploded, struct_data, xsync_state } => {
                self.payload(exploded)
                    + self.structure(struct_data)
                    + xsync_state.as_ref().map_or(0, |state| {
                        size_of::<XSyncState>()
                            + state.body.capacity()
                            + state.control_data.capacity()
                            + vec_bytes(&state.control_fixups)
                            + vec_bytes(&state.pageable_fixups)
                            + vec_bytes(&state.optional_fixups)
                            + vec_bytes(&state.interop_guids)
                    })
            }
            TagResourceChunk::Xsync { payload, .. } => self.payload(payload),
        }
    }
}

fn vec_bytes<T>(vec: &Vec<T>) -> usize {
    vec.capacity() * size_of::<T>()
}

fn slice_bytes<T>(slice: &[T]) -> usize {
    size_of_val(slice)
}

fn layout_heap_size(layout: &TagLayout) -> usize {
    layout.string_data.capacity()
        + vec_bytes(&layout.string_offsets)
        + vec_bytes(&layout.string_lists)
        + vec_bytes(&layout.custom_block_index_search_names_offsets)
        + vec_bytes(&layout.data_definition_name_offsets)
        + vec_bytes(&layout.array_layouts)
        + vec_bytes(&layout.field_types)
        + vec_bytes(&layout.fields)
        + vec_bytes(&layout.block_layouts)
        + vec_bytes(&layout.resource_layouts)
        + vec_bytes(&layout.interop_layouts)
        + vec_bytes(&layout.struct_layouts)
        + vec_bytes(&layout.struct_tags)
        + vec_bytes(&layout.struct_version_table)
        + layout.struct_version_table.iter().flatten().map(vec_bytes).sum::<usize>()
        + vec_bytes(&layout.tmpl_holes)
}

#[cfg(test)]
mod tests {
    use super::SeenBlocks;
    use crate::TagFile;

    /// The data count follows the data: an element added to a block grows it
    /// by at least the element's bytes, and leaves the shared parts alone.
    #[test]
    fn an_added_element_grows_the_data_and_nothing_else() {
        let mut tag = TagFile::new(crate::test_kits::definition("halo3_mcc/collision_model.json")).unwrap();
        let before = tag.heap_size();
        assert!(before.data > 0 && before.layouts > 0, "{before:?}");
        assert_eq!(before.native, 0, "an MCC tag has no native file");
        tag.root_mut().field_path_mut("materials").unwrap().as_block_mut().unwrap().add_element();
        let element_size =
            tag.root().field_path("materials").unwrap().as_block().unwrap().element(0).unwrap().raw().len();
        let after = tag.heap_size();
        assert!(after.data >= before.data + element_size, "{before:?} -> {after:?}");
        assert_eq!(after.layouts, before.layouts);
        assert_eq!(after.total(), after.data + after.layouts + after.native);
    }

    /// A row of versions of one tag costs one tag and what the edits copied.
    #[test]
    fn a_version_adds_only_what_it_does_not_share() {
        let mut tag = TagFile::new(crate::test_kits::definition("halo3_mcc/collision_model.json")).unwrap();
        for block in ["materials", "regions"] {
            tag.root_mut().field_path_mut(block).unwrap().as_block_mut().unwrap().add_element();
        }
        let mut edited = tag.clone();
        edited.root_mut().field_path_mut("materials").unwrap().as_block_mut().unwrap().add_element();

        let mut seen = SeenBlocks::default();
        let first = edited.heap_size_unseen(&mut seen);
        assert_eq!(first, edited.heap_size(), "nothing was seen before it");
        let second = tag.heap_size_unseen(&mut seen);
        assert_eq!((second.layouts, second.native), (0, 0));
        assert!(second.data < tag.heap_size().data, "the block that was not edited is counted once");
    }
}
