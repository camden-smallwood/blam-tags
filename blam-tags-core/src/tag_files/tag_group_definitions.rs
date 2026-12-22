//! Facade API — concept-oriented access over the schema types in
//! [`crate::tag_files::tag_group_layout`].
//!
//! Mirrors the data-side facade in [`crate::tag_files::tag_groups`]: structural records
//! (`TagStructLayout`, `TagFieldLayout`, `TagBlockLayout`,
//! `TagArrayLayout`, `TagResourceLayout`, `TagInteropLayout`) are
//! wrapped by lightweight handles that carry a `&TagLayout` plus the
//! relevant table index. This lets callers walk the schema without
//! ever touching `layout.fields[i].name_offset` /
//! `layout.get_string(...)` / `layout.struct_layouts[j]` directly.
//!
//! Entry point: [`crate::tag_files::single_tag_file::TagFile::definitions`] returns a
//! [`TagDefinitions`] rooted at the tag's schema.

use crate::tag_files::tag_fields::TagFieldType;
use crate::tag_files::single_tag_file::TagFile;
use crate::tag_files::tag_group_layout::TagLayout;

impl TagFile {
    /// Schema facade — navigate the definitions tree without touching
    /// the underlying [`TagLayout`] tables directly.
    pub fn definitions(&self) -> TagDefinitions<'_> {
        TagDefinitions { layout: &self.main_stream().layout }
    }
}

/// Root handle over a [`TagLayout`]. Produced by
/// [`TagFile::definitions`].
#[derive(Clone, Copy)]
pub struct TagDefinitions<'a> {
    layout: &'a TagLayout,
}

impl<'a> TagDefinitions<'a> {
    /// The root struct definition — the tag group's top-level struct
    /// (reached via `block_layouts[header.tag_group_block_index].struct_index`).
    pub fn root_struct(&self) -> TagStructDefinition<'a> {
        let root_block_index = self.layout.header.tag_group_block_index as usize;
        let struct_index = self.layout.block_layouts[root_block_index].struct_index as usize;
        TagStructDefinition { layout: self.layout, struct_index }
    }
}

//================================================================================
// TagStructDefinition
//================================================================================

/// A struct definition wrapper — bundles a [`TagLayout`] with a
/// specific [`crate::tag_files::tag_group_layout::TagStructLayout`] index.
#[derive(Clone, Copy)]
pub struct TagStructDefinition<'a> {
    layout: &'a TagLayout,
    struct_index: usize,
}

impl<'a> TagStructDefinition<'a> {
    pub(crate) fn new(layout: &'a TagLayout, struct_index: usize) -> Self {
        Self { layout, struct_index }
    }

    /// Struct display name (e.g. `"biped"`).
    pub fn name(&self) -> &'a str {
        let record = &self.layout.struct_layouts[self.struct_index];
        self.layout.get_string(record.name_offset).unwrap_or("")
    }

    /// Size in bytes of one instance of this struct.
    pub fn size(&self) -> usize {
        self.layout.struct_layouts[self.struct_index].size
    }

    /// Stable 16-byte identifier. Changes across layout versions when
    /// the struct's shape materially changes.
    pub fn guid(&self) -> [u8; 16] {
        self.layout.struct_layouts[self.struct_index].guid
    }

    /// Schema-version tag — nonzero only on V4 layouts.
    pub fn version(&self) -> u32 {
        self.layout.struct_layouts[self.struct_index].version
    }

    /// This struct's position in its layout's `struct_layouts` table.
    ///
    /// A layout-local coordinate, not an identity: the same struct has
    /// different indices in two tags. Callers that need to *translate* between
    /// two layouts (see [`crate::tag_files::schema_compat`]) key on it; callers comparing
    /// two schemas should not.
    pub fn index(&self) -> usize {
        self.struct_index
    }

    /// Walk this struct's field definitions in declaration order,
    /// stopping before the terminator. Does *not* skip padding — use
    /// [`TagFieldDefinition::is_padding`] to filter if needed.
    pub fn fields(&self) -> impl Iterator<Item = TagFieldDefinition<'a>> + 'a {
        let layout = self.layout;
        let record = &layout.struct_layouts[self.struct_index];
        let start = record.first_field_index as usize;
        (start..)
            .take_while(move |&i| layout.fields[i].field_type != TagFieldType::Terminator)
            .map(move |i| TagFieldDefinition { layout, field_index: i })
    }
}

//================================================================================
// TagFieldDefinition
//================================================================================

/// A field definition wrapper — one row in `layout.fields`, indexed
/// by its position.
#[derive(Clone, Copy)]
pub struct TagFieldDefinition<'a> {
    pub(in crate::tag_files) layout: &'a TagLayout,
    field_index: usize,
}

impl<'a> TagFieldDefinition<'a> {
    pub(crate) fn new(layout: &'a TagLayout, field_index: usize) -> Self {
        Self { layout, field_index }
    }

    /// Field display name (e.g. `"jump velocity"`).
    pub fn name(&self) -> &'a str {
        let record = &self.layout.fields[self.field_index];
        self.layout.get_string(record.name_offset).unwrap_or("")
    }

    /// Canonical type name (e.g. `"real point 3d"`).
    pub fn type_name(&self) -> &'a str {
        let record = &self.layout.fields[self.field_index];
        let type_name_offset = self.layout.field_types[record.type_index as usize].name_offset;
        self.layout.get_string(type_name_offset).unwrap_or("")
    }

    /// Resolved type discriminant.
    pub fn field_type(&self) -> TagFieldType {
        self.layout.fields[self.field_index].field_type
    }

    /// If this field is a `tmpl` custom, which template fills it and how wide.
    ///
    /// A caller that sees `Some` is looking at an anonymous byte range standing
    /// in for another group's inlined body, not at a zero-byte editor sentinel —
    /// the two are both `custom` and cannot otherwise be told apart. Always
    /// `None` for a layout that came from a tag's own `blay`, which does not
    /// record the provenance; see [`TagLayout::tmpl_holes`].
    pub fn template_hole(&self) -> Option<crate::tag_files::tag_group_layout::TagTemplateHole> {
        self.layout.template_hole(self.field_index).copied()
    }

    /// For a `custom` field, how many bytes it occupies in its struct; zero for
    /// every other field type.
    ///
    /// Non-zero only for a template hole, and unlike [`Self::template_hole`]
    /// it is known however the layout was built, because a tag's own `blay`
    /// stores the width even though it does not record the template.
    pub fn custom_width(&self) -> u32 {
        let record = &self.layout.fields[self.field_index];
        if record.field_type == TagFieldType::Custom { record.definition } else { 0 }
    }

    /// Byte offset of this field's raw data within its containing
    /// struct. Set after layout read; zero for padding.
    pub fn offset(&self) -> u32 {
        self.layout.fields[self.field_index].offset
    }

    /// This field's position in its layout's `fields` table. Layout-local, with
    /// the same caveat as [`TagStructDefinition::index`].
    pub fn index(&self) -> usize {
        self.field_index
    }

    /// Bytes this field's *type* occupies in its containing struct's raw
    /// region. 0 for `pad`, `skip` and `custom`, whose width lives in the
    /// field's own definition slot ([`crate::tag_files::tag_group_layout::TagFieldLayout::byte_width`]).
    ///
    /// Read from the field *type* table rather than inferred from the type
    /// name, so `long integer` and `dword integer` — the same four bytes under
    /// two spellings — report the same width. That equivalence is what lets
    /// cross-game comparison accept a signedness rename without a hand-written
    /// table of synonyms.
    pub fn wire_width(&self) -> u32 {
        let record = &self.layout.fields[self.field_index];
        self.layout.field_types[record.type_index as usize].size
    }

    /// Option names for an enum or flags field, in declaration order. Empty for
    /// every other field type.
    ///
    /// Cross-game matching pairs options by *name*, never by ordinal: two games
    /// routinely declare the same options in a different order, and an ordinal
    /// carried across would silently mean something else.
    pub fn option_names(&self) -> impl Iterator<Item = &'a str> + 'a {
        let record = &self.layout.fields[self.field_index];
        crate::tag_files::tag_fields::field_option_names(self.layout, record)
    }

    /// `true` for pad / useless_pad / skip / explanation / unknown /
    /// terminator fields. These have no user-visible value.
    pub fn is_padding(&self) -> bool {
        let ty = self.field_type();
        ty.is_hidden() || ty == TagFieldType::Terminator
    }

    /// For a `Data` field, the name of the data definition it references
    /// (e.g. `"aligned_animation_data_definition_v1"`). `None` for every other
    /// field type.
    ///
    /// The payload itself is opaque bytes, so the definition *name* is the only
    /// thing that says whether two games mean the same thing by it.
    pub fn data_definition_name(&self) -> Option<&'a str> {
        let record = &self.layout.fields[self.field_index];
        if record.field_type != TagFieldType::Data {
            return None;
        }
        self.layout
            .data_definition_name_offsets
            .get(record.definition as usize)
            .and_then(|&offset| self.layout.get_string(offset))
    }

    /// If this is a `Struct` field, return the nested struct
    /// definition. `None` for any other field type.
    pub fn as_struct(&self) -> Option<TagStructDefinition<'a>> {
        let record = &self.layout.fields[self.field_index];
        if record.field_type != TagFieldType::Struct {
            return None;
        }
        Some(TagStructDefinition {
            layout: self.layout,
            struct_index: record.definition as usize,
        })
    }

    /// If this is a `Block` field, return the block definition.
    pub fn as_block(&self) -> Option<TagBlockDefinition<'a>> {
        let record = &self.layout.fields[self.field_index];
        if record.field_type != TagFieldType::Block {
            return None;
        }
        Some(TagBlockDefinition {
            layout: self.layout,
            block_layout_index: record.definition as usize,
        })
    }

    /// For a (non-custom) block-index field, the block definition it indexes
    /// into — its `definition` holds the target block's layout index. `None`
    /// for other field types and for `custom_*_block_index` fields (whose
    /// target search-name isn't carried in the definition data).
    pub fn block_index_target(&self) -> Option<TagBlockDefinition<'a>> {
        let record = &self.layout.fields[self.field_index];
        if !matches!(
            record.field_type,
            TagFieldType::CharBlockIndex
                | TagFieldType::ShortBlockIndex
                | TagFieldType::LongBlockIndex
        ) {
            return None;
        }
        // The definition comes from the file and is not range-checked when
        // the layout is read (shipped tags carry out-of-range ones), so a
        // field naming no entry has no target rather than a panicking one.
        let block_layout_index = record.definition as usize;
        if block_layout_index >= self.layout.block_layouts.len() {
            return None;
        }
        Some(TagBlockDefinition {
            layout: self.layout,
            block_layout_index,
        })
    }

    /// For a block-flags field, the block definition whose elements its bits
    /// stand for: bit `n` is element `n`. Its `definition` holds the block's
    /// layout index, as a block index's does. `None` for other field types.
    pub fn block_flags_target(&self) -> Option<TagBlockDefinition<'a>> {
        let record = &self.layout.fields[self.field_index];
        if !matches!(
            record.field_type,
            TagFieldType::ByteBlockFlags
                | TagFieldType::WordBlockFlags
                | TagFieldType::LongBlockFlags
        ) {
            return None;
        }
        // The definition comes from the file and is not range-checked when
        // the layout is read (shipped tags carry out-of-range ones), so a
        // field naming no entry has no target rather than a panicking one.
        let block_layout_index = record.definition as usize;
        if block_layout_index >= self.layout.block_layouts.len() {
            return None;
        }
        Some(TagBlockDefinition {
            layout: self.layout,
            block_layout_index,
        })
    }

    /// If this is an `Array` field, return the array definition.
    pub fn as_array(&self) -> Option<TagArrayDefinition<'a>> {
        let record = &self.layout.fields[self.field_index];
        if record.field_type != TagFieldType::Array {
            return None;
        }
        Some(TagArrayDefinition {
            layout: self.layout,
            array_layout_index: record.definition as usize,
        })
    }

    /// If this is a `PageableResource` field, return the resource
    /// definition.
    pub fn as_resource(&self) -> Option<TagResourceDefinition<'a>> {
        let record = &self.layout.fields[self.field_index];
        if record.field_type != TagFieldType::PageableResource {
            return None;
        }
        // The definition comes from the file and is not range-checked when
        // the layout is read (shipped tags carry out-of-range ones), so a
        // field naming no entry has no target rather than a panicking one.
        let resource_layout_index = record.definition as usize;
        if resource_layout_index >= self.layout.resource_layouts.len() {
            return None;
        }
        Some(TagResourceDefinition {
            layout: self.layout,
            resource_layout_index,
        })
    }

    /// If this is an `ApiInterop` field, return the interop
    /// definition — gives the linked descriptor struct and stable
    /// guid for the interop's runtime type.
    pub fn as_api_interop(&self) -> Option<TagApiInteropDefinition<'a>> {
        let record = &self.layout.fields[self.field_index];
        if record.field_type != TagFieldType::ApiInterop {
            return None;
        }
        // The definition comes from the file and is not range-checked when
        // the layout is read (shipped tags carry out-of-range ones), so a
        // field naming no entry has no target rather than a panicking one.
        let interop_layout_index = record.definition as usize;
        if interop_layout_index >= self.layout.interop_layouts.len() {
            return None;
        }
        Some(TagApiInteropDefinition {
            layout: self.layout,
            interop_layout_index,
        })
    }
}

//================================================================================
// TagBlockDefinition / TagArrayDefinition / TagResourceDefinition
//================================================================================

/// A block definition — names a block whose elements are instances
/// of a struct.
#[derive(Clone, Copy)]
pub struct TagBlockDefinition<'a> {
    layout: &'a TagLayout,
    block_layout_index: usize,
}

impl<'a> TagBlockDefinition<'a> {
    pub(crate) fn new(layout: &'a TagLayout, block_layout_index: usize) -> Self {
        Self { layout, block_layout_index }
    }

    /// Block display name (e.g. `"materials"`, `"contact points"`).
    pub fn name(&self) -> &'a str {
        let record = &self.layout.block_layouts[self.block_layout_index];
        self.layout.get_string(record.name_offset).unwrap_or("")
    }

    /// Element-count cap declared by the schema. Not enforced at
    /// runtime.
    pub fn max_count(&self) -> u32 {
        self.layout.block_layouts[self.block_layout_index].max_count
    }

    /// This block's position in its layout's `block_layouts` table.
    /// Layout-local, with the same caveat as [`TagStructDefinition::index`].
    pub fn index(&self) -> usize {
        self.block_layout_index
    }

    /// The struct definition for one element of this block.
    pub fn struct_definition(&self) -> TagStructDefinition<'a> {
        let struct_index = self.layout.block_layouts[self.block_layout_index].struct_index as usize;
        TagStructDefinition { layout: self.layout, struct_index }
    }
}

/// An array definition — a fixed-count inline array of a struct.
#[derive(Clone, Copy)]
pub struct TagArrayDefinition<'a> {
    layout: &'a TagLayout,
    array_layout_index: usize,
}

impl<'a> TagArrayDefinition<'a> {
    pub(crate) fn new(layout: &'a TagLayout, array_layout_index: usize) -> Self {
        Self { layout, array_layout_index }
    }

    /// Array display name.
    pub fn name(&self) -> &'a str {
        let record = &self.layout.array_layouts[self.array_layout_index];
        self.layout.get_string(record.name_offset).unwrap_or("")
    }

    /// Schema-declared element count (fixed at layout-compile time).
    pub fn count(&self) -> u32 {
        self.layout.array_layouts[self.array_layout_index].count
    }

    /// The struct definition for one element of this array.
    pub fn struct_definition(&self) -> TagStructDefinition<'a> {
        let struct_index = self.layout.array_layouts[self.array_layout_index].struct_index as usize;
        TagStructDefinition { layout: self.layout, struct_index }
    }
}

/// An api-interop definition — declares the runtime type an
/// `api_interop` field points at. Sourced from the `]==[` chunk.
#[derive(Clone, Copy)]
pub struct TagApiInteropDefinition<'a> {
    layout: &'a TagLayout,
    interop_layout_index: usize,
}

impl<'a> TagApiInteropDefinition<'a> {
    /// Declared name of the interop type.
    pub fn name(&self) -> &'a str {
        let record = &self.layout.interop_layouts[self.interop_layout_index];
        self.layout.get_string(record.name_offset).unwrap_or("")
    }

    /// Stable 16-byte identifier for the interop type across layout
    /// versions. Same role as [`TagStructDefinition::guid`].
    pub fn guid(&self) -> [u8; 16] {
        self.layout.interop_layouts[self.interop_layout_index].guid
    }

    /// The descriptor struct — the runtime object's schema shape.
    /// Not a struct of on-disk data; only useful for introspection.
    pub fn descriptor(&self) -> TagStructDefinition<'a> {
        let struct_index =
            self.layout.interop_layouts[self.interop_layout_index].struct_index as usize;
        TagStructDefinition::new(self.layout, struct_index)
    }
}

/// A pageable-resource definition — declares a resource field's
/// shape.
#[derive(Clone, Copy)]
pub struct TagResourceDefinition<'a> {
    layout: &'a TagLayout,
    resource_layout_index: usize,
}

impl<'a> TagResourceDefinition<'a> {
    pub(crate) fn new(layout: &'a TagLayout, resource_layout_index: usize) -> Self {
        Self { layout, resource_layout_index }
    }

    /// Resource definition display name.
    pub fn name(&self) -> &'a str {
        let record = &self.layout.resource_layouts[self.resource_layout_index];
        self.layout.get_string(record.name_offset).unwrap_or("")
    }

    /// The struct definition wrapping the resource's exploded payload
    /// (non-null resources carry their own struct tree at this shape).
    pub fn struct_definition(&self) -> TagStructDefinition<'a> {
        let struct_index =
            self.layout.resource_layouts[self.resource_layout_index].struct_index as usize;
        TagStructDefinition { layout: self.layout, struct_index }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A field whose `definition` names no entry in the table it indexes has
    /// no target, rather than a target whose accessors index out of range.
    #[test]
    fn a_field_definition_past_its_table_has_no_target() {
        let mut layout = TagLayout::from_json(crate::test_kits::definition("halo4_mcc/device_control.json")).unwrap();
        let field_index = layout.struct_layouts[0].first_field_index as usize;
        for field_type in [
            TagFieldType::PageableResource,
            TagFieldType::ApiInterop,
            TagFieldType::ShortBlockIndex,
            TagFieldType::WordBlockFlags,
        ] {
            layout.fields[field_index].field_type = field_type;
            layout.fields[field_index].definition = u32::MAX;
            let field = TagFieldDefinition::new(&layout, field_index);
            assert!(field.as_resource().is_none(), "{field_type:?}");
            assert!(field.as_api_interop().is_none(), "{field_type:?}");
            assert!(field.block_index_target().is_none(), "{field_type:?}");
            assert!(field.block_flags_target().is_none(), "{field_type:?}");
        }
        // In range, the target is still there.
        layout.fields[field_index].field_type = TagFieldType::ShortBlockIndex;
        layout.fields[field_index].definition = 0;
        assert!(TagFieldDefinition::new(&layout, field_index).block_index_target().is_some());
    }
}
