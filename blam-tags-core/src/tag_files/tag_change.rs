//! One tag went from one version to another: the message, and what differs.
//!
//! Whoever holds something made from tags hears of every change, asks its
//! [`TagReadList`](crate::tag_files::tag_groups::tag_instances::TagReadList)
//! whether it is concerned, and [`ChangedParts`] what it has to make again.

use std::sync::Arc;

use crate::tag_files::single_tag_file::TagFile;
use crate::tag_files::tag_data::{TagBlockData, TagBlockElements, TagResourceChunk, TagStructData, TagSubChunkContent};
use crate::tag_files::tag_field_locator::{TagFieldPath, TagFieldPathSegment};
use crate::tag_files::tag_field_names::clean_field_name;
use crate::tag_files::tag_field_resolve::sub_chunk;
use crate::tag_files::tag_fields::TagFieldType;
use crate::tag_files::tag_group_layout::TagLayout;
use crate::tag_files::tag_key::{TagKey, TagVersion};
use crate::tag_files::tag_payload::TagPayload;

/// One tag went from one version to another.
#[derive(Clone, Debug)]
pub struct TagChange {
    pub tag: TagKey,
    pub from: TagVersion,
    pub to: TagVersion,
    pub parts: ChangedParts,
    pub cause: ChangeCause,
    /// False while a value is still being dragged or typed: a holder may
    /// update cheap parts now and wait with costly ones for the settled
    /// change.
    pub settled: bool,
}

/// What made a tag change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChangeCause {
    Edit,
    Undo,
    Save,
    Disk,
    Import,
    Rename,
    Delete,
    Mount,
    Close,
}

/// What differs between two versions of a tag.
#[derive(Clone, Debug, PartialEq)]
pub enum ChangedParts {
    /// The same content under a new version (a save, or closing an unchanged
    /// document): holders note the version and do nothing else.
    Nothing,
    /// Only these fields. A path to a block means elements came, went or
    /// moved; a path to a field inside an element means that value. Never
    /// empty.
    Fields(Vec<TagFieldPath>),
    /// Unknown or too much (another file on disk, another layout, a whole
    /// import).
    Whole,
}

impl ChangedParts {
    /// Compares two states of one document. Blocks the two share by `Arc` are
    /// skipped unread, so an edit of one field in a large tag costs next to
    /// nothing. `Whole` if the layouts differ or more than `limit` paths would
    /// come out.
    ///
    /// Compared is what a tag's fields say. The rest of its header and the
    /// streams beside the main one (the dependency list, the import info) are
    /// no part of that: a save may write them anew, and nothing is made from
    /// them.
    pub fn between(old: &TagFile, new: &TagFile, limit: usize) -> ChangedParts {
        let (before, after) = (old.main_stream(), new.main_stream());
        if (old.header.group_tag, old.header.group_version) != (new.header.group_tag, new.header.group_version)
            || !Arc::ptr_eq(&before.layout, &after.layout)
            || before.data.endian != after.data.endian
            || before.data.elements.len() != after.data.elements.len()
        {
            return ChangedParts::Whole;
        }
        let mut comparison = Comparison { layout: &before.layout, limit, at: Vec::new(), found: Vec::new() };
        for index in 0..before.data.elements.len() {
            let (old, new) = (comparison.row(&before.data, index), comparison.row(&after.data, index));
            if comparison.element(old, new).is_err() {
                return ChangedParts::Whole;
            }
        }
        if comparison.found.is_empty() { ChangedParts::Nothing } else { ChangedParts::Fields(comparison.found) }
    }

    /// Whether anything at or below `path` changed. `Whole` is always true,
    /// `Nothing` never. What `path` leaves out (an element's index, a field's
    /// place among fields of its name) fits any.
    pub fn touches(&self, path: &TagFieldPath) -> bool {
        self.any_field(|changed| {
            // One is at or below the other: a value under `path`, or elements
            // that moved in a block `path` leads through.
            changed.segments.iter().zip(&path.segments).all(|(changed, asked)| {
                changed.name == asked.name
                    && agree(changed.ordinal, asked.ordinal)
                    && agree(changed.index, asked.index)
            })
        })
    }

    /// The same with a plain path without indices, for tables:
    /// `lights[3]/radius` touches `lights/radius` and `lights`.
    pub fn touches_name(&self, path: &str) -> bool {
        self.any_field(|changed| {
            let asked = path.split('/').filter(|name| !name.is_empty());
            changed.segments.iter().zip(asked).all(|(changed, asked)| changed.name == clean_field_name(asked))
        })
    }

    fn any_field(&self, touched: impl Fn(&TagFieldPath) -> bool) -> bool {
        match self {
            ChangedParts::Nothing => false,
            ChangedParts::Fields(changed) => changed.iter().any(touched),
            ChangedParts::Whole => true,
        }
    }
}

fn agree(changed: Option<usize>, asked: Option<usize>) -> bool {
    changed.is_none() || asked.is_none() || changed == asked
}

/// More paths than were asked for.
struct TooMany;

/// One field on the way from the root to what is compared.
#[derive(Clone, Copy)]
struct Step {
    /// The field, in [`TagLayout::fields`].
    field: usize,
    /// Its place in its struct ([`TagField::ordinal`](crate::TagField::ordinal)).
    ordinal: usize,
    /// The element, inside a block or an array.
    index: Option<usize>,
}

/// One element of a block, an array or a struct field: its tree and its bytes.
#[derive(Clone, Copy)]
struct Row<'a> {
    data: &'a TagStructData,
    bytes: &'a [u8],
}

/// Two states of a tag of one layout, walked side by side.
struct Comparison<'a> {
    layout: &'a TagLayout,
    limit: usize,
    at: Vec<Step>,
    found: Vec<TagFieldPath>,
}

impl Comparison<'_> {
    /// What is compared now differs.
    fn note(&mut self) -> Result<(), TooMany> {
        if self.found.len() >= self.limit {
            return Err(TooMany);
        }
        let segments = self.at.iter().map(|step| TagFieldPathSegment {
            type_filter: None,
            name: self.name_of(step.field),
            ordinal: Some(step.ordinal),
            index: step.index,
        });
        let path = TagFieldPath { segments: segments.collect() };
        self.found.push(path);
        Ok(())
    }

    fn name_of(&self, field: usize) -> String {
        let name = self.layout.get_string(self.layout.fields[field].name_offset);
        clean_field_name(name.unwrap_or_default()).into_owned()
    }

    /// Element `index` of `block`.
    fn row<'b>(&self, block: &'b TagBlockData, index: usize) -> Row<'b> {
        let size = block.element_size(self.layout);
        Row { data: &block.elements[index], bytes: cut(block.raw_data.as_slice(), index * size, size) }
    }

    /// Two states of a block that has elements in both.
    fn block(&mut self, old: &TagBlockData, new: &TagBlockData) -> Result<(), TooMany> {
        let count = old.elements.len();
        if count != new.elements.len() || old.endian != new.endian {
            return self.note();
        }
        if are_plain(&old.elements, &new.elements) && same_bytes(&old.raw_data, &new.raw_data) {
            return Ok(());
        }
        // As many as can be told; one more says that there are too many.
        let mut differing = Vec::new();
        let mut last = 0;
        for index in 0..count {
            if !self.is_same_row(old, index, new, index) {
                last = index;
                if differing.len() <= self.limit {
                    differing.push(index);
                }
            }
        }
        let Some(&first) = differing.first() else {
            return Ok(());
        };
        if first != last && self.is_moved(old, new, first, last) {
            return self.note();
        }
        for index in differing {
            self.element_at(index, self.row(old, index), self.row(new, index))?;
        }
        Ok(())
    }

    /// Whether the rows from `first` to `last` are the same ones in another
    /// order: one was put elsewhere, or two changed places.
    fn is_moved(&self, old: &TagBlockData, new: &TagBlockData, first: usize, last: usize) -> bool {
        let same = |before: usize, after: usize| self.is_same_row(old, before, new, after);
        let moved_down = same(first, last) && (first..last).all(|index| same(index + 1, index));
        let moved_up = || same(last, first) && (first..last).all(|index| same(index, index + 1));
        let swapped =
            || same(first, last) && same(last, first) && (first + 1..last).all(|index| same(index, index));
        moved_down || moved_up() || swapped()
    }

    fn is_same_row(&self, old: &TagBlockData, before: usize, new: &TagBlockData, after: usize) -> bool {
        let mut comparison = Comparison { layout: self.layout, limit: 0, at: Vec::new(), found: Vec::new() };
        comparison.element(self.row(old, before), self.row(new, after)).is_ok()
    }

    /// Element `index` of the block or array compared now.
    fn element_at(&mut self, index: usize, old: Row<'_>, new: Row<'_>) -> Result<(), TooMany> {
        self.set_index(Some(index));
        self.element(old, new)?;
        self.set_index(None);
        Ok(())
    }

    fn set_index(&mut self, index: Option<usize>) {
        if let Some(step) = self.at.last_mut() {
            step.index = index;
        }
    }

    fn element(&mut self, old: Row<'_>, new: Row<'_>) -> Result<(), TooMany> {
        if old.data.struct_index != new.data.struct_index || old.bytes.len() != new.bytes.len() {
            return self.note();
        }
        if old.bytes == new.bytes && are_alike(old.data, new.data) {
            return Ok(());
        }
        let layout = self.layout;
        let first = layout.struct_layouts[old.data.struct_index as usize].first_field_index as usize;
        let fields = layout.fields[first..].iter().take_while(|field| field.field_type != TagFieldType::Terminator);
        for ordinal in 0..fields.count() {
            self.at.push(Step { field: first + ordinal, ordinal, index: None });
            self.field(first + ordinal, old, new)?;
            self.at.pop();
        }
        Ok(())
    }

    /// Field `index` of the layout, in two states of its struct.
    fn field(&mut self, index: usize, old: Row<'_>, new: Row<'_>) -> Result<(), TooMany> {
        let layout = self.layout;
        let field = &layout.fields[index];
        let struct_size = |index: u32| layout.struct_layouts.get(index as usize).map_or(0, |layout| layout.size);
        let children = (sub_chunk(layout, old.data, index), sub_chunk(layout, new.data, index));
        match field.field_type {
            TagFieldType::Struct => match (
                old.data.nested_struct(layout, old.bytes, index),
                new.data.nested_struct(layout, new.bytes, index),
            ) {
                (Some((old, old_bytes)), Some((new, new_bytes))) => {
                    self.element(Row { data: old, bytes: old_bytes }, Row { data: new, bytes: new_bytes })
                }
                (None, None) => self.bytes(index, struct_size(field.definition), old, new),
                (Some(_), None) | (None, Some(_)) => self.note(),
            },
            TagFieldType::Array => {
                let array = layout.array_layouts.get(field.definition as usize);
                let size = array.map_or(0, |array| struct_size(array.struct_index));
                match children {
                    (Some(TagSubChunkContent::Array(before)), Some(TagSubChunkContent::Array(after)))
                        if before.len() == after.len() =>
                    {
                        let at = (old.data.field_offset(layout, index), new.data.field_offset(layout, index));
                        for (row, (before, after)) in before.iter().zip(after.iter()).enumerate() {
                            self.element_at(
                                row,
                                Row { data: before, bytes: cut(old.bytes, at.0 + row * size, size) },
                                Row { data: after, bytes: cut(new.bytes, at.1 + row * size, size) },
                            )?;
                        }
                        Ok(())
                    }
                    (None, None) => {
                        self.bytes(index, size * array.map_or(0, |array| array.count as usize), old, new)
                    }
                    _ => self.note(),
                }
            }
            // The count beside a block in its struct's bytes says nothing that
            // the elements do not.
            TagFieldType::Block => match (elements_of(children.0), elements_of(children.1)) {
                (Some(old), Some(new)) if Arc::ptr_eq(old, new) => Ok(()),
                (Some(old), Some(new)) => self.block(old, new),
                (None, None) => Ok(()),
                (Some(_), None) | (None, Some(_)) => self.note(),
            },
            // Their values are the sub-chunks; the words in the struct's bytes
            // are the tools' own.
            TagFieldType::TagReference
            | TagFieldType::StringId
            | TagFieldType::OldStringId
            | TagFieldType::Data
            | TagFieldType::ApiInterop
            | TagFieldType::PageableResource => match children {
                (Some(old), Some(new)) => self.leaf(old, new),
                (None, None) => self.bytes(index, field.byte_width(layout), old, new),
                (Some(_), None) | (None, Some(_)) => self.note(),
            },
            // Padding too: nobody reads it, but an edit of it is a change.
            TagFieldType::Unknown
            | TagFieldType::String
            | TagFieldType::LongString
            | TagFieldType::CharInteger
            | TagFieldType::ShortInteger
            | TagFieldType::LongInteger
            | TagFieldType::Int64Integer
            | TagFieldType::ByteInteger
            | TagFieldType::WordInteger
            | TagFieldType::DwordInteger
            | TagFieldType::QwordInteger
            | TagFieldType::Angle
            | TagFieldType::Tag
            | TagFieldType::CharEnum
            | TagFieldType::ShortEnum
            | TagFieldType::LongEnum
            | TagFieldType::LongFlags
            | TagFieldType::WordFlags
            | TagFieldType::ByteFlags
            | TagFieldType::Point2d
            | TagFieldType::Rectangle2d
            | TagFieldType::RgbColor
            | TagFieldType::ArgbColor
            | TagFieldType::Real
            | TagFieldType::RealSlider
            | TagFieldType::RealFraction
            | TagFieldType::RealPoint2d
            | TagFieldType::RealPoint3d
            | TagFieldType::RealVector2d
            | TagFieldType::RealVector3d
            | TagFieldType::RealQuaternion
            | TagFieldType::RealEulerAngles2d
            | TagFieldType::RealEulerAngles3d
            | TagFieldType::RealPlane2d
            | TagFieldType::RealPlane3d
            | TagFieldType::RealRgbColor
            | TagFieldType::RealArgbColor
            | TagFieldType::RealHsvColor
            | TagFieldType::RealAhsvColor
            | TagFieldType::ShortIntegerBounds
            | TagFieldType::AngleBounds
            | TagFieldType::RealBounds
            | TagFieldType::FractionBounds
            | TagFieldType::LongBlockFlags
            | TagFieldType::WordBlockFlags
            | TagFieldType::ByteBlockFlags
            | TagFieldType::CharBlockIndex
            | TagFieldType::CustomCharBlockIndex
            | TagFieldType::ShortBlockIndex
            | TagFieldType::CustomShortBlockIndex
            | TagFieldType::LongBlockIndex
            | TagFieldType::CustomLongBlockIndex
            | TagFieldType::VertexBuffer
            | TagFieldType::Pointer
            | TagFieldType::RealMatrix3x3
            | TagFieldType::Pad
            | TagFieldType::UselessPad
            | TagFieldType::Skip
            | TagFieldType::Explanation
            | TagFieldType::Custom
            | TagFieldType::Terminator
            | TagFieldType::NonCacheRuntimeValue => self.bytes(index, field.byte_width(layout), old, new),
        }
    }

    /// The `width` bytes of field `index` in its struct's bytes.
    fn bytes(&mut self, index: usize, width: usize, old: Row<'_>, new: Row<'_>) -> Result<(), TooMany> {
        let layout = self.layout;
        let before = cut(old.bytes, old.data.field_offset(layout, index), width);
        let after = cut(new.bytes, new.data.field_offset(layout, index), width);
        if before == after { Ok(()) } else { self.note() }
    }

    /// A value that is kept beside its struct's bytes.
    fn leaf(&mut self, old: &TagSubChunkContent, new: &TagSubChunkContent) -> Result<(), TooMany> {
        let (TagSubChunkContent::Resource(before), TagSubChunkContent::Resource(after)) = (old, new) else {
            return if is_same_leaf(old, new) { Ok(()) } else { self.note() };
        };
        match (&**before, &**after) {
            (TagResourceChunk::Null, TagResourceChunk::Null) => Ok(()),
            (
                TagResourceChunk::Xsync { version: before, payload: old },
                TagResourceChunk::Xsync { version: after, payload: new },
            ) if before == after && same_bytes(old, new) => Ok(()),
            (
                TagResourceChunk::Exploded { exploded: old_bytes, struct_data: old, .. },
                TagResourceChunk::Exploded { exploded: new_bytes, struct_data: new, .. },
            ) if same_bytes(old_bytes, new_bytes) => {
                // Its struct's bytes are the first of the payload.
                let size = self.layout.struct_layouts.get(old.struct_index as usize).map_or(0, |layout| layout.size);
                self.element(
                    Row { data: old, bytes: cut(old_bytes.as_slice(), 0, size) },
                    Row { data: new, bytes: cut(new_bytes.as_slice(), 0, size) },
                )
            }
            _ => self.note(),
        }
    }
}

/// `width` bytes from `start`, or what there is of them: an element of an
/// older version of its struct can be short.
fn cut(bytes: &[u8], start: usize, width: usize) -> &[u8] {
    let start = start.min(bytes.len());
    &bytes[start..start.saturating_add(width).min(bytes.len())]
}

/// The block a field holds, if it has elements. A block that was emptied and
/// one that never had an element are the same.
fn elements_of(content: Option<&TagSubChunkContent>) -> Option<&Arc<TagBlockData>> {
    match content {
        Some(TagSubChunkContent::Block(block)) if !block.elements.is_empty() => Some(block),
        _ => None,
    }
}

/// Whether both have nothing beside their rows' bytes.
fn are_plain(old: &TagBlockElements, new: &TagBlockElements) -> bool {
    match (old, new) {
        (TagBlockElements::Uniform { scaffold: old, .. }, TagBlockElements::Uniform { scaffold: new, .. }) => {
            old.struct_index == new.struct_index
        }
        (TagBlockElements::Tree(_), _) | (_, TagBlockElements::Tree(_)) => false,
    }
}

fn same_bytes(old: &TagPayload, new: &TagPayload) -> bool {
    let (old, new) = (old.as_slice(), new.as_slice());
    std::ptr::eq(old, new) || old == new
}

/// Whether two trees of one struct are the same as far as can be seen without
/// going into blocks. `false` says nothing.
fn are_alike(old: &TagStructData, new: &TagStructData) -> bool {
    old.sub_chunks.len() == new.sub_chunks.len()
        && old.sub_chunks.iter().zip(new.sub_chunks.iter()).all(|(old, new)| {
            old.field_index == new.field_index
                && match (&old.content, &new.content) {
                    (TagSubChunkContent::Struct(old), TagSubChunkContent::Struct(new)) => {
                        old.struct_index == new.struct_index && are_alike(old, new)
                    }
                    (TagSubChunkContent::Array(old), TagSubChunkContent::Array(new)) => {
                        old.len() == new.len() && old.iter().zip(new.iter()).all(|(old, new)| are_alike(old, new))
                    }
                    (TagSubChunkContent::Block(old), TagSubChunkContent::Block(new)) => Arc::ptr_eq(old, new),
                    (old, new) => is_same_leaf(old, new),
                }
        })
}

/// Whether two values without anything below them are the same. `false` for
/// everything else.
fn is_same_leaf(old: &TagSubChunkContent, new: &TagSubChunkContent) -> bool {
    match (old, new) {
        (TagSubChunkContent::TagReference(old), TagSubChunkContent::TagReference(new))
        | (TagSubChunkContent::StringId(old), TagSubChunkContent::StringId(new))
        | (TagSubChunkContent::OldStringId(old), TagSubChunkContent::OldStringId(new))
        | (TagSubChunkContent::ApiInterop(old), TagSubChunkContent::ApiInterop(new)) => old == new,
        (TagSubChunkContent::Data(old), TagSubChunkContent::Data(new)) => same_bytes(old, new),
        (TagSubChunkContent::EmptyBlock { .. }, TagSubChunkContent::EmptyBlock { .. })
        | (TagSubChunkContent::EmptyPlaceholder, TagSubChunkContent::EmptyPlaceholder) => true,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tag_files::tag_fields::TagFieldData;

    /// Two muffin types and a marker.
    fn muffin() -> TagFile {
        let mut tag = TagFile::new(crate::test_kits::definition("halo3_mcc/muffin.json")).unwrap();
        for block in ["muffin types", "muffin types", "muffin markers"] {
            tag.root_mut().field_mut(block).unwrap().as_block_mut().unwrap().add_element();
        }
        tag
    }

    fn set(tag: &mut TagFile, path: &str, value: f32) {
        tag.root_mut().field_path_mut(path).unwrap().set(TagFieldData::Real(value)).unwrap();
    }

    /// The paths without the ordinals, as far as they came out.
    fn paths(parts: &ChangedParts) -> Vec<String> {
        let ChangedParts::Fields(fields) = parts else { panic!("{parts:?}") };
        fields
            .iter()
            .map(|path| {
                let plain = path.segments.iter().map(|segment| TagFieldPathSegment { ordinal: None, ..segment.clone() });
                TagFieldPath { segments: plain.collect() }.to_string()
            })
            .collect()
    }

    fn block(tag: &TagFile, name: &str) -> Arc<TagBlockData> {
        let stream = tag.main_stream();
        let root = &stream.data.elements[0];
        let entry = root.sub_chunks.iter().find(|entry| {
            entry.field_index.is_some_and(|field| {
                let name_offset = stream.layout.fields[field as usize].name_offset;
                clean_field_name(stream.layout.get_string(name_offset).unwrap_or_default()) == name
            })
        });
        Arc::clone(elements_of(entry.map(|entry| &entry.content)).unwrap())
    }

    #[test]
    fn an_edit_is_told_by_its_path_and_shares_every_other_block() {
        let old = muffin();
        assert_eq!(ChangedParts::between(&old, &old.clone(), 8), ChangedParts::Nothing);
        let mut new = old.clone();
        set(&mut new, "muffin types[1]/jiggle", 0.5);
        let parts = ChangedParts::between(&old, &new, 8);
        assert_eq!(paths(&parts), ["muffin types[1]/jiggle"]);
        assert!(Arc::ptr_eq(&block(&old, "muffin markers"), &block(&new, "muffin markers")));
        assert!(!Arc::ptr_eq(&block(&old, "muffin types"), &block(&new, "muffin types")));

        // The path leads back to the field.
        let ChangedParts::Fields(fields) = &parts else { panic!("{parts:?}") };
        let root = new.root();
        let field = root.field_path(&fields[0].to_string()).unwrap();
        assert!(matches!(field.value(), Some(TagFieldData::Real(value)) if value == 0.5));

        set(&mut new, "muffin types[1]/jiggle", 0.0);
        assert_eq!(ChangedParts::between(&old, &new, 8), ChangedParts::Nothing, "set back, though a block was copied");
    }

    #[test]
    fn elements_that_come_go_or_move_change_their_block() {
        let mut old = muffin();
        set(&mut old, "muffin types[1]/jiggle", 0.5);
        let mut longer = old.clone();
        longer.root_mut().field_mut("muffin types").unwrap().as_block_mut().unwrap().add_element();
        assert_eq!(paths(&ChangedParts::between(&old, &longer, 8)), ["muffin types"]);
        let mut swapped = old.clone();
        swapped.root_mut().field_mut("muffin types").unwrap().as_block_mut().unwrap().swap_elements(0, 1).unwrap();
        assert_eq!(paths(&ChangedParts::between(&old, &swapped, 8)), ["muffin types"]);
    }

    #[test]
    fn too_many_paths_are_the_whole_tag() {
        let old = muffin();
        let mut new = old.clone();
        for path in ["muffin types[0]/jiggle", "muffin types[0]/growth time", "muffin types[1]/growth time"] {
            set(&mut new, path, 2.0);
        }
        assert_eq!(paths(&ChangedParts::between(&old, &new, 3)).len(), 3);
        assert_eq!(ChangedParts::between(&old, &new, 2), ChangedParts::Whole);
        let other = TagFile::new(crate::test_kits::definition("halo3_mcc/camera_track.json")).unwrap();
        assert_eq!(ChangedParts::between(&old, &other, 8), ChangedParts::Whole);
    }

    #[test]
    fn a_path_is_touched_from_above_and_from_below() {
        let parts = ChangedParts::Fields(vec![
            TagFieldPath::parse("lights#4[3]/radius#1"),
            TagFieldPath::parse("objects#7"),
        ]);
        let touches = |path: &str| parts.touches(&TagFieldPath::parse(path));
        assert!(touches("lights") && touches("lights[3]") && touches("lights[3]/radius") && touches("lights/radius"));
        assert!(!touches("lights[2]") && !touches("lights[3]/color") && !touches("lights#5"));
        assert!(touches("objects[1]/name"), "elements of the block moved");
        assert!(touches(""), "the whole tag");
        assert!(parts.touches_name("lights/radius") && parts.touches_name("lights") && parts.touches_name("objects/name"));
        assert!(!parts.touches_name("lights/color") && !parts.touches_name("scenery"));
        assert!(ChangedParts::Whole.touches_name("anything") && !ChangedParts::Nothing.touches_name("lights"));
    }
}
