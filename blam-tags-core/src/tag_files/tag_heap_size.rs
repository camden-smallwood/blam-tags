//! How much heap memory a parsed [`TagFile`] holds, for a caller that keeps
//! many of them (an editor's undo history) and budgets by size.
//!
//! An estimate, counted by walking the tag and summing what each container has
//! allocated: every `Vec`'s capacity times its element size, each nested
//! block's and struct's own records, the layouts and, for a Halo 5 tag, its
//! native file. It does not count the allocator's per-allocation overhead, so
//! the process's real use is somewhat higher, and a Halo 5 tag's hash maps are
//! counted by their capacity, not by the table the standard library allocates.

use std::mem::{size_of, size_of_val};

use crate::tag_files::tag_data::{TagBlockData, TagBlockElements, TagResourceChunk, TagStructData, TagSubChunkContent, TagSubChunkEntry};
use crate::tag_files::single_tag_file::{TagContainer, TagFile};
use crate::tag_files::tag_group_layout::TagLayout;
use crate::tag_files::tag_group_stream_runtime::TagStream;

/// The heap memory a [`TagFile`] holds, split by what a clone of it copies.
///
/// [`TagFile::clone`] copies [`Self::data`] and shares the rest: a layout is
/// shared by every clone of a tag (and by every tag read through one cached
/// definition), and a Halo 5 tag's native file by every clone of it. Ten clones
/// of a tag therefore hold about ten times `data` and one `layouts` and
/// `native` between them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TagHeapSize {
    /// The field values and their tree: element bytes, nested blocks and
    /// structs, strings, data fields, resources, classic headers. Bytes.
    pub data: usize,
    /// The layouts of the tag's streams. Bytes, counted in full for each
    /// stream even when shared.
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

impl TagFile {
    /// An estimate of the heap memory this tag holds; see [`TagHeapSize`] for
    /// what is counted and what a clone shares.
    pub fn heap_size(&self) -> TagHeapSize {
        let mut size = TagHeapSize {
            data: self.read_warnings.capacity() * size_of::<String>()
                + self.read_warnings.iter().map(String::capacity).sum::<usize>(),
            ..TagHeapSize::default()
        };
        if let TagContainer::Classic { header, .. } = &self.container {
            size.data += header.capacity();
        }
        #[cfg(feature = "halo5")]
        if let TagContainer::Halo5(native) = &self.container {
            size.native = size_of::<crate::tag_files::single_tag_file_halo5::NativeTag>() + native.heap_size();
        }
        let streams = [
            Some(&self.tag_stream),
            self.dependency_list_stream.as_ref(),
            self.import_info_stream.as_ref(),
            self.asset_depot_storage_stream.as_ref(),
        ];
        for stream in streams.into_iter().flatten() {
            let TagStream { layout, data } = stream;
            size.data += block_heap_size(data);
            size.layouts += size_of::<TagLayout>() + layout_heap_size(layout);
        }
        size
    }
}

fn vec_bytes<T>(vec: &Vec<T>) -> usize {
    vec.capacity() * size_of::<T>()
}

fn slice_bytes<T>(slice: &[T]) -> usize {
    size_of_val(slice)
}

fn optional_bytes(bytes: &Option<Vec<u8>>) -> usize {
    bytes.as_ref().map_or(0, Vec::capacity)
}

fn block_heap_size(block: &TagBlockData) -> usize {
    block.raw_data.capacity()
        + elements_heap_size(&block.elements)
        + optional_bytes(&block.classic_block_header)
        + optional_bytes(&block.classic_trailing)
}

/// A uniform block's shared tree counts once, as it is held.
fn elements_heap_size(elements: &TagBlockElements) -> usize {
    match elements {
        TagBlockElements::Tree(trees) => vec_bytes(trees) + trees.iter().map(struct_heap_size).sum::<usize>(),
        TagBlockElements::Uniform { scaffold, .. } => size_of::<TagStructData>() + struct_heap_size(scaffold),
    }
}

fn struct_heap_size(structure: &TagStructData) -> usize {
    structure.classic_struct_header.as_ref().map_or(0, |_| size_of::<crate::tag_files::tag_data::ClassicStructHeader>())
        + slice_bytes::<TagSubChunkEntry>(&structure.sub_chunks)
        + structure.sub_chunks.iter().map(|entry| content_heap_size(&entry.content)).sum::<usize>()
}

fn content_heap_size(content: &TagSubChunkContent) -> usize {
    match content {
        TagSubChunkContent::Struct(structure) => struct_heap_size(structure),
        TagSubChunkContent::Block(block) => size_of::<TagBlockData>() + block_heap_size(block),
        TagSubChunkContent::Array(elements) => {
            slice_bytes(elements) + elements.iter().map(struct_heap_size).sum::<usize>()
        }
        TagSubChunkContent::TagReference(bytes)
        | TagSubChunkContent::StringId(bytes)
        | TagSubChunkContent::OldStringId(bytes)
        | TagSubChunkContent::Data(bytes)
        | TagSubChunkContent::ApiInterop(bytes) => bytes.capacity(),
        TagSubChunkContent::Resource(resource) => size_of::<TagResourceChunk>() + resource_heap_size(resource),
        TagSubChunkContent::EmptyPlaceholder => 0,
    }
}

fn resource_heap_size(resource: &TagResourceChunk) -> usize {
    match resource {
        TagResourceChunk::Null => 0,
        TagResourceChunk::Exploded { exploded, struct_data, xsync_state } => {
            exploded.capacity()
                + struct_heap_size(struct_data)
                + xsync_state.as_ref().map_or(0, |state| {
                    size_of::<crate::xsync::XSyncState>()
                        + state.body.capacity()
                        + state.control_data.capacity()
                        + vec_bytes(&state.control_fixups)
                        + vec_bytes(&state.pageable_fixups)
                        + vec_bytes(&state.optional_fixups)
                        + vec_bytes(&state.interop_guids)
                })
        }
        TagResourceChunk::Xsync { payload, .. } => payload.capacity(),
    }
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
}
