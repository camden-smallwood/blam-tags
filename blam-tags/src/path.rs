//! Path-based navigation into a tag's data tree.
//!
//! A path is a `/`-separated sequence of segments. Each segment names
//! a field; sub-chunk-bearing fields (structs / blocks / arrays) are
//! transparently stepped into by intermediate segments, and blocks /
//! arrays accept an optional `[N]` suffix to select a specific
//! element. If a descent hits a block/array without an explicit
//! index, element 0 is chosen — matching the CLI's behavior.
//!
//! Segment grammar: `[Type:]name[#ordinal][\[index\]]`
//! - `Type:` — optional case-insensitive filter on the field-type
//!   name (e.g. `Block:regions`), used to disambiguate fields that
//!   share a name across types.
//! - `name` — case-sensitive field name, looked up against the
//!   containing struct's fields via `layout.get_string`.
//! - `#ordinal` — optional 0-based field position within the containing
//!   struct (`field_index - first_field_index`). When present, resolution
//!   targets that exact field (Foundation-style positional addressing),
//!   unambiguous even when several fields share a name/type. A stale
//!   ordinal falls back to name resolution only when the name picks out a
//!   single field; otherwise the segment does not resolve. See
//!   `TagField::ordinal` for building these.
//! - `[index]` — block / array element index. Ignored on the final
//!   segment (the caller decides what to do with it).
//!
//! Fields that are *not* the last segment must resolve to a container
//! (struct/block/array/resource); a same-named non-container leaf (e.g.
//! the H2 particle "Mapping" custom placeholder) is skipped on descent.
//!
//! Lookups return a `TagFieldCursor` / `TagFieldCursorMut` bundling the
//! enclosing block's `raw_data` slice, the containing
//! `crate::data::TagStructData`, and the final field's index. Read
//! primitives via `TagFieldCursor::parse`; write via
//! `TagFieldCursorMut::set`.

use crate::data::{TagBlockData, TagResourceChunk, TagStructData, TagSubChunkContent};
use crate::fields::TagFieldType;
use crate::layout::TagLayout;

/// Immutable cursor at a resolved field. `struct_raw` is the slice
/// from the enclosing block's `raw_data` covering exactly the
/// containing struct's bytes; `field_index` indexes into
/// `layout.fields`.
pub(crate) struct TagFieldCursor<'a> {
    pub struct_raw: &'a [u8],
    pub struct_data: &'a TagStructData,
    pub field_index: usize,
}

/// Mutable cursor. Same shape as [`TagFieldCursor`] but with mutable
/// references, so the facade's write-side handles (`TagStructMut`,
/// `TagFieldMut`, …) can split-borrow into it to mutate in place.
pub(crate) struct TagFieldCursorMut<'a> {
    pub struct_raw: &'a mut [u8],
    pub struct_data: &'a mut TagStructData,
    pub field_index: usize,
}

/// The `/`-separated segments of `path`, with empty ones dropped as
/// [`descend_from_struct`] drops them. An empty segment would otherwise go
/// to the name lookup, where an empty query matches the first unnamed field
/// (a custom, explanation or pad), so `""` or `"block[0]/"` would land on
/// that field instead of nothing.
///
/// Returned as the segments before the last, lazily, and the last one, so a
/// lookup (run for every field read by path) collects nothing. `None` when
/// there is no non-empty segment at all.
fn split_path(path: &str) -> Option<(impl Iterator<Item = &str>, &str)> {
    let trimmed = path.trim_end_matches('/');
    let (head, last) = trimmed.rsplit_once('/').unwrap_or(("", trimmed));
    if last.is_empty() {
        return None;
    }
    Some((head.split('/').filter(|s| !s.is_empty()), last))
}

/// Resolve `path` against a starting struct + raw slice and return a
/// [`TagFieldCursor`] at the final field. Used by the facade's
/// [`crate::api::TagStruct::field_path`]; callers at the tag root
/// pass `tag.tag_stream.data.elements[0]` and `element_raw(0)`.
pub(crate) fn lookup_from_struct<'a>(
    layout: &'a TagLayout,
    start_struct: &'a TagStructData,
    start_raw: &'a [u8],
    path: &str,
) -> Option<TagFieldCursor<'a>> {
    let (preceding, final_segment) = split_path(path)?;
    let (struct_data, struct_raw) = descend_segments(layout, start_struct, start_raw, preceding)?;
    let field_index = final_field(layout, struct_data, final_segment)?;
    Some(TagFieldCursor { struct_raw, struct_data, field_index })
}

/// Walk `path` treating every `/`-separated segment as an intermediate
/// descent (struct sub-chunk / block element at `[i]` / array element
/// at `[i]`). Returns the struct + raw slice at the terminal position.
///
/// Unlike [`lookup_from_struct`], there's no "final-segment lookup" —
/// the caller just wants to *reach* a struct, not the field that
/// points to it. Used by the facade's [`crate::api::TagStruct::descend`].
pub(crate) fn descend_from_struct<'a>(
    layout: &'a TagLayout,
    start_struct: &'a TagStructData,
    start_raw: &'a [u8],
    path: &str,
) -> Option<(&'a TagStructData, &'a [u8])> {
    descend_segments(layout, start_struct, start_raw, path.split('/').filter(|s| !s.is_empty()))
}

/// Mutable counterpart to [`lookup_from_struct`]. Descends through
/// disjoint field splits to maintain simultaneous `&mut` access to
/// the enclosing block's `raw_data` slice and the containing
/// `TagStructData`.
pub(crate) fn lookup_mut_from_struct<'a>(
    layout: &'a TagLayout,
    start_struct: &'a mut TagStructData,
    start_raw: &'a mut [u8],
    path: &str,
) -> Option<TagFieldCursorMut<'a>> {
    let (preceding, final_segment) = split_path(path)?;

    let mut current_raw: &mut [u8] = start_raw;
    let mut current_struct: &mut TagStructData = start_struct;
    for segment in preceding {
        match plan_step(layout, current_struct, current_raw.len(), segment)? {
            Step::Struct { field_index, range } => {
                let new_struct = descend_struct_mut(current_struct, field_index)?;
                current_raw = &mut current_raw[range];
                current_struct = new_struct;
            }
            Step::Block { field_index, element, range } => {
                let block = descend_block_data_mut(current_struct, field_index)?;
                current_raw = &mut block.raw_data[range];
                current_struct = block.elements.get_mut(element)?;
            }
            Step::Array { field_index, element, range } => {
                let elements = descend_array_mut(current_struct, field_index)?;
                current_raw = &mut current_raw[range];
                current_struct = elements.get_mut(element)?;
            }
            Step::Resource { field_index } => {
                let (new_struct, new_raw) = descend_resource_mut(layout, current_struct, field_index)?;
                current_raw = new_raw;
                current_struct = new_struct;
            }
        }
    }

    let field_index = final_field(layout, current_struct, final_segment)?;
    Some(TagFieldCursorMut { struct_raw: current_raw, struct_data: current_struct, field_index })
}

/// Take each of `segments` as a descent step (see [`plan_step`]) from
/// `start_struct`, returning the struct and raw bytes reached.
fn descend_segments<'a, 's>(
    layout: &'a TagLayout,
    start_struct: &'a TagStructData,
    start_raw: &'a [u8],
    segments: impl IntoIterator<Item = &'s str>,
) -> Option<(&'a TagStructData, &'a [u8])> {
    let mut current_raw = start_raw;
    let mut current_struct = start_struct;
    for segment in segments {
        match plan_step(layout, current_struct, current_raw.len(), segment)? {
            Step::Struct { field_index, range } => {
                current_raw = &current_raw[range];
                current_struct = descend_struct(current_struct, field_index)?;
            }
            Step::Block { field_index, element, range } => {
                let block = descend_block_data(current_struct, field_index)?;
                current_raw = &block.raw_data[range];
                current_struct = block.elements.get(element)?;
            }
            Step::Array { field_index, element, range } => {
                current_raw = &current_raw[range];
                current_struct = descend_array(current_struct, field_index)?.get(element)?;
            }
            Step::Resource { field_index } => {
                (current_struct, current_raw) = descend_resource(layout, current_struct, field_index)?;
            }
        }
    }
    Some((current_struct, current_raw))
}

/// One step of a path descent, worked out from shared references so the
/// shared and the mutable walk take exactly the same one. Ranges are into the
/// current struct's raw bytes, except a block's, which is into the block's own.
enum Step {
    /// Into an inline struct.
    Struct { field_index: usize, range: std::ops::Range<usize> },
    /// Into element `element` of a block.
    Block { field_index: usize, element: usize, range: std::ops::Range<usize> },
    /// Into element `element` of an inline array.
    Array { field_index: usize, element: usize, range: std::ops::Range<usize> },
    /// Into a pageable resource's header struct.
    Resource { field_index: usize },
}

/// Resolve one intermediate `segment` against `current_struct`, whose raw
/// bytes are `raw_len` long, into the [`Step`] that descends through it.
/// `None` when the segment names nothing to descend into, or its bytes run
/// past what is there.
fn plan_step(
    layout: &TagLayout,
    current_struct: &TagStructData,
    raw_len: usize,
    segment: &str,
) -> Option<Step> {
    let (type_filter, name, ordinal, index) = parse_segment(segment);
    let field_index = find_field_in_struct(layout, current_struct, name, type_filter, ordinal, true)?;
    let field = &layout.fields[field_index];
    let element = index.unwrap_or(0) as usize;
    Some(match field.field_type {
        TagFieldType::Struct => {
            // A truncated (clamped) element can end partway through an inline
            // struct, or before it: take what is there.
            let offset = current_struct.field_offset(layout, field_index);
            if offset >= raw_len {
                return None;
            }
            let nested = current_struct.sub_chunks.iter().find_map(|entry| match &entry.content {
                TagSubChunkContent::Struct(nested) if entry.field_index == Some(field_index as u32) => Some(nested),
                _ => None,
            });
            let size = nested.map_or(layout.struct_layouts[field.definition as usize].size, |nested| {
                nested.stored_size(layout)
            });
            Step::Struct { field_index, range: offset..(offset + size).min(raw_len) }
        }
        TagFieldType::Block => {
            let block = descend_block_data(current_struct, field_index)?;
            // Use the VERSION-AWARE element size (`raw_data / count`), not the
            // base struct size: H2 has versioned classic blocks whose on-disk
            // element is a different size than their base/latest struct (e.g.
            // `bitmap_data` v1 = 116 vs base 140). Using the base size here
            // made the bounds check reject the descent. Matches
            // `TagBlock::element_size`.
            let element_size = block.element_size(layout);
            // Bounds check: a block can legitimately be empty
            // (X360 monolithic tags with pageable resources push
            // their element data into the cache partition and
            // leave the on-disk block at 0 elements).
            let start = element * element_size;
            let end = start + element_size;
            if end > block.raw_data.len() {
                return None;
            }
            Step::Block { field_index, element, range: start..end }
        }
        TagFieldType::Array => {
            let array_def = &layout.array_layouts[field.definition as usize];
            let element_size = layout.struct_layouts[array_def.struct_index as usize].size;
            let start = current_struct.field_offset(layout, field_index) + element * element_size;
            let end = start + element_size;
            if end > raw_len {
                return None;
            }
            Step::Array { field_index, element, range: start..end }
        }
        TagFieldType::PageableResource => Step::Resource { field_index },
        _ => return None,
    })
}

/// Resolve a path's final segment to a field of `struct_data`.
fn final_field(layout: &TagLayout, struct_data: &TagStructData, segment: &str) -> Option<usize> {
    let (type_filter, name, ordinal, _index) = parse_segment(segment);
    find_field_in_struct(layout, struct_data, name, type_filter, ordinal, false)
}

//================================================================================
// Segment parsing
//================================================================================

/// Whether `prefix` names a field type, in any letter case. Lowercased only
/// when it has an uppercase letter, so the common lowercase spelling (and every
/// `:units` name, which is not a type) costs no allocation.
fn names_a_field_type(prefix: &str) -> bool {
    let known = if prefix.bytes().any(|b| b.is_ascii_uppercase()) {
        TagFieldType::from_name(&prefix.to_ascii_lowercase())
    } else {
        TagFieldType::from_name(prefix)
    };
    known != TagFieldType::Unknown
}

/// Parse one path segment into `(type_filter, name, ordinal, index)`.
///
/// Grammar: `[Type:]name[#ordinal][[index]]`
/// - `Type:` — optional field-type filter (case-insensitive).
/// - `#ordinal` — optional 0-based field position within the containing struct
///   (`field_index - first_field_index`). When present, resolution targets that
///   exact field (Foundation-style positional addressing) — ambiguity-free even
///   when several fields share a name/type. A stale ordinal falls back to
///   name resolution only when the name picks out a single field.
/// - `[index]` — optional block/array element index.
///
/// **`name` is returned raw** (markup and all); [`find_field_in_struct`] matches
/// it through [`crate::data::field_name_matches`], which cleans both sides. So a
/// segment built from a raw name like `ambient color:[0,255]#5` still resolves.
///
/// Parsing is **tolerant** (matching Foundation's `TagFieldPath.Parse`): each
/// token is only consumed when it is unambiguously that token, so field-name
/// markup that happens to reuse a grammar character is left in the name rather
/// than mis-consumed:
/// - `[index]` — only a trailing `[…]` whose interior parses as an integer.
///   A non-trailing or non-numeric `[…]` (e.g. a `[0,255]` range hint) stays in
///   the name.
/// - `Type:` — only when the text before the first `:` names a real
///   [`TagFieldType`]. A `:units` marker (e.g. `ambient color:…`) stays in the
///   name.
/// - `#ordinal` — only a trailing `#<digits>`. A `#comment` marker (or a raw
///   `#help` preceding an appended `#ordinal`) is handled by taking the *last*
///   `#`, so `name#help#5` still yields ordinal 5.
pub(crate) fn parse_segment(segment: &str) -> (Option<&str>, &str, Option<usize>, Option<u32>) {
    // 1. Trailing `[index]` — only if the segment ends `]` and the interior of
    //    the last `[…]` parses as an integer. (Foundation's `EndsWith("]")`.)
    let (head, index) = split_trailing_index(segment);

    // 2. `Type:` prefix — only if the text before the first `:` is a real
    //    field-type name; otherwise the `:` belongs to the name (`:units`).
    let (type_filter, rest) = match head.find(':') {
        Some(colon) if names_a_field_type(&head[..colon]) => {
            (Some(&head[..colon]), &head[colon + 1..])
        }
        _ => (None, head),
    };

    // 3. `#ordinal` — only a trailing `#<digits>`. Use the *last* `#` so a raw
    //    `#help` marker before an appended `#ordinal` doesn't swallow it.
    let (name, ordinal) = match rest.rfind('#') {
        Some(hash) => match rest[hash + 1..].parse::<usize>() {
            Ok(ord) => (&rest[..hash], Some(ord)),
            Err(_) => (rest, None),
        },
        None => (rest, None),
    };

    (type_filter, name, ordinal, index)
}

/// Split a trailing `[index]` element selector off a segment. Returns
/// `(name_part, Some(index))` only when `segment` ends with `]` and the interior
/// of its last `[…]` parses as a `u32`; otherwise `(segment, None)` — so a
/// bracketed range hint like `max sounds [1,16]` keeps its brackets in the name.
fn split_trailing_index(segment: &str) -> (&str, Option<u32>) {
    let Some(inner) = segment.strip_suffix(']') else {
        return (segment, None);
    };
    let Some(open) = inner.rfind('[') else {
        return (segment, None);
    };
    match inner[open + 1..].parse::<u32>() {
        Ok(index) => (&segment[..open], Some(index)),
        Err(_) => (segment, None),
    }
}

/// Field types a path segment can descend *into*.
fn is_container_field(field_type: TagFieldType) -> bool {
    matches!(
        field_type,
        TagFieldType::Struct
            | TagFieldType::Block
            | TagFieldType::Array
            | TagFieldType::PageableResource
    )
}

/// Whether `field`'s type is named `filter` (a path's `Type:` token).
fn field_type_is(layout: &TagLayout, field: &crate::layout::TagFieldLayout, filter: &str) -> bool {
    let type_name_offset = layout.field_types[field.type_index as usize].name_offset;
    layout.get_string(type_name_offset).unwrap_or("").eq_ignore_ascii_case(filter)
}

fn find_field_in_struct(
    layout: &TagLayout,
    struct_data: &TagStructData,
    name: &str,
    type_filter: Option<&str>,
    ordinal: Option<usize>,
    require_container: bool,
) -> Option<usize> {
    let struct_layout = &layout.struct_layouts[struct_data.struct_index as usize];
    let first_field_index = struct_layout.first_field_index as usize;

    // Positional resolution (Foundation's `tagFields[fieldIndex]`): a `#ordinal`
    // token pins the exact field regardless of duplicate names/types. We
    // soft-verify the field's name and (for intermediate segments) container-ness
    // so a stale ordinal — e.g. a path built against a different layout — falls
    // through to name resolution (when the name is unambiguous) rather than
    // editing the wrong field.
    if let Some(ord) = ordinal {
        let idx = first_field_index.saturating_add(ord);
        // An ordinal past this struct's terminator lands in the next struct's
        // fields, where a common name (`name`, `flags`, `type`) can match and
        // hand back another struct's offset. Only fields before the
        // terminator are this struct's.
        let within_struct = layout
            .fields
            .get(first_field_index..idx)
            .is_some_and(|run| run.iter().all(|field| field.field_type != TagFieldType::Terminator));
        if within_struct && idx < layout.fields.len() {
            let field = &layout.fields[idx];
            let name_ok = field.field_type != TagFieldType::Terminator
                && crate::data::field_name_matches(layout.get_string(field.name_offset), name);
            let container_ok = !require_container || is_container_field(field.field_type);
            // A `Type:` filter pins the type too: a stale ordinal landing on
            // a same-named field of another type falls through like any
            // other stale ordinal.
            let type_ok = type_filter.is_none_or(|filter| field_type_is(layout, field, filter));
            if name_ok && container_ok && type_ok {
                return Some(idx);
            }
        }
        // A stale ordinal falls back to name resolution only when the name
        // picks out one field: an unnamed field (whose segment is just `#N`)
        // or a name the struct repeats would otherwise resolve to the first
        // of them, and a write would edit a different field than the path
        // was built for.
        let clean_name = crate::field_name::clean_field_name(name);
        let candidates = (first_field_index..layout.fields.len())
            .take_while(|&index| layout.fields[index].field_type != TagFieldType::Terminator)
            .filter(|&index| {
                let field = &layout.fields[index];
                crate::data::layout_field_name_matches(layout, field.name_offset, &clean_name)
                    && type_filter.is_none_or(|filter| field_type_is(layout, field, filter))
                    && (!require_container || is_container_field(field.field_type))
            })
            .take(2)
            .count();
        if clean_name.is_empty() || candidates != 1 {
            return None;
        }
    }

    // Fast path: unfiltered final-segment lookup → first name match.
    if type_filter.is_none() && !require_container {
        return struct_data.find_field_by_name(layout, name);
    }

    // Walk the fields, accepting the first name match that also satisfies the
    // `Type:name` filter (if any) and, for intermediate segments, is a
    // container. `require_container` matters when a name is ambiguous: the H2
    // particle/effect schemas place a `custom` placeholder field *before* the
    // real struct of the same name (e.g. two "Mapping" fields), so an
    // intermediate segment must skip the leaf and resolve to the struct —
    // otherwise the descent hits a non-container and the whole path fails.
    let clean_name = crate::field_name::clean_field_name(name);
    let mut field_index = first_field_index;

    loop {
        let field = &layout.fields[field_index];
        if field.field_type == TagFieldType::Terminator {
            return None;
        }
        if crate::data::layout_field_name_matches(layout, field.name_offset, &clean_name) {
            let type_ok = type_filter.is_none_or(|filter| field_type_is(layout, field, filter));
            if type_ok && (!require_container || is_container_field(field.field_type)) {
                return Some(field_index);
            }
        }
        field_index += 1;
    }
}

/// The sub-chunk entry content for layout field `field_index`, if the struct
/// holds one.
fn sub_chunk(struct_data: &TagStructData, field_index: usize) -> Option<&TagSubChunkContent> {
    let field_index = Some(field_index as u32);
    struct_data.sub_chunks.iter().find(|entry| entry.field_index == field_index).map(|entry| &entry.content)
}

fn sub_chunk_mut(struct_data: &mut TagStructData, field_index: usize) -> Option<&mut TagSubChunkContent> {
    let field_index = Some(field_index as u32);
    struct_data.sub_chunks.iter_mut().find(|entry| entry.field_index == field_index).map(|entry| &mut entry.content)
}

fn descend_struct(struct_data: &TagStructData, field_index: usize) -> Option<&TagStructData> {
    match sub_chunk(struct_data, field_index)? {
        TagSubChunkContent::Struct(nested) => Some(nested),
        _ => None,
    }
}

fn descend_struct_mut(struct_data: &mut TagStructData, field_index: usize) -> Option<&mut TagStructData> {
    match sub_chunk_mut(struct_data, field_index)? {
        TagSubChunkContent::Struct(nested) => Some(nested),
        _ => None,
    }
}

fn descend_block_data(struct_data: &TagStructData, field_index: usize) -> Option<&TagBlockData> {
    match sub_chunk(struct_data, field_index)? {
        TagSubChunkContent::Block(block) => Some(block),
        _ => None,
    }
}

fn descend_block_data_mut(struct_data: &mut TagStructData, field_index: usize) -> Option<&mut TagBlockData> {
    match sub_chunk_mut(struct_data, field_index)? {
        TagSubChunkContent::Block(block) => Some(block),
        _ => None,
    }
}

fn descend_array(struct_data: &TagStructData, field_index: usize) -> Option<&[TagStructData]> {
    match sub_chunk(struct_data, field_index)? {
        TagSubChunkContent::Array(elements) => Some(elements),
        _ => None,
    }
}

fn descend_array_mut(struct_data: &mut TagStructData, field_index: usize) -> Option<&mut [TagStructData]> {
    match sub_chunk_mut(struct_data, field_index)? {
        TagSubChunkContent::Array(elements) => Some(elements),
        _ => None,
    }
}

/// Step into a `PageableResource` field. The resource's header struct
/// lives in the `tgdt` payload bytes (the leading `struct_size` of
/// them); `struct_data` is the parsed sub-chunk tree. Returns `None`
/// for null / xsync resources, where there's no parsed struct.
fn descend_resource<'a>(
    layout: &'a TagLayout,
    struct_data: &'a TagStructData,
    field_index: usize,
) -> Option<(&'a TagStructData, &'a [u8])> {
    // A resource hydrated from a monolithic cache (with an xsync state) holds
    // a raw buffer, not a header struct.
    let TagSubChunkContent::Resource(TagResourceChunk::Exploded { struct_data, exploded, xsync_state: None }) =
        sub_chunk(struct_data, field_index)?
    else {
        return None;
    };
    let struct_size = layout.struct_layouts[struct_data.struct_index as usize].size;
    let header_raw = exploded.get(..struct_size)?;
    Some((struct_data, header_raw))
}

fn descend_resource_mut<'a>(
    layout: &'a TagLayout,
    struct_data: &'a mut TagStructData,
    field_index: usize,
) -> Option<(&'a mut TagStructData, &'a mut [u8])> {
    let TagSubChunkContent::Resource(TagResourceChunk::Exploded { struct_data, exploded, xsync_state: None }) =
        sub_chunk_mut(struct_data, field_index)?
    else {
        return None;
    };
    let struct_size = layout.struct_layouts[struct_data.struct_index as usize].size;
    let header_raw = exploded.get_mut(..struct_size)?;
    Some((struct_data, header_raw))
}

#[cfg(test)]
mod tests {
    use super::parse_segment;

    /// A stale `#ordinal` past the struct's terminator must not resolve to the
    /// next struct's field of the same name.
    #[test]
    fn an_ordinal_past_the_terminator_does_not_reach_the_next_struct() {
        use crate::fields::TagFieldType;
        let layout = crate::layout::TagLayout::from_json(crate::test_kits::definition("halo4_mcc/device_control.json")).unwrap();
        // A struct whose terminator has another struct's fields after it.
        let (struct_index, first, terminator) = (0..layout.struct_layouts.len())
            .find_map(|index| {
                let first = layout.struct_layouts[index].first_field_index as usize;
                let terminator = (first..layout.fields.len())
                    .find(|&field| layout.fields[field].field_type == TagFieldType::Terminator)?;
                (terminator + 1 < layout.fields.len()).then_some((index, first, terminator))
            })
            .expect("a struct followed by another");
        let beyond = terminator + 1;
        let name = layout.get_string(layout.fields[beyond].name_offset).unwrap_or_default().to_owned();
        let data = crate::data::TagStructData::new_default(&layout, struct_index, crate::io::Endian::Le);
        let found = super::find_field_in_struct(&layout, &data, &name, None, Some(beyond - first), false);
        assert!(
            found.is_none_or(|index| (first..terminator).contains(&index)),
            "resolved to field {found:?}, outside struct {struct_index} ({first}..{terminator})"
        );
    }

    /// A `Type:` filter holds on the positional path too: an ordinal that
    /// lands on a same-named field of another type does not resolve to it.
    #[test]
    fn a_positional_segment_still_honours_its_type_filter() {
        let layout = crate::layout::TagLayout::from_json(crate::test_kits::definition("halo3_mcc/biped.json")).unwrap();
        let struct_index = layout.block_layouts[0].struct_index as usize;
        let start = layout.struct_layouts[struct_index].first_field_index as usize;
        // The first named field, and its ordinal.
        let first = (start..layout.fields.len())
            .take_while(|&i| layout.fields[i].field_type != crate::fields::TagFieldType::Terminator)
            .find(|&i| layout.get_string(layout.fields[i].name_offset).is_some_and(|name| !name.is_empty()))
            .expect("a named field");
        let ordinal = first - start;
        let field = &layout.fields[first];
        let name = layout.get_string(field.name_offset).unwrap_or_default().to_owned();
        let type_name = layout
            .get_string(layout.field_types[field.type_index as usize].name_offset)
            .unwrap_or_default();
        let other = if type_name.eq_ignore_ascii_case("block") { "struct" } else { "block" };
        let data = crate::data::TagStructData::new_default(&layout, struct_index, crate::io::Endian::Le);

        let typed = super::find_field_in_struct(&layout, &data, &name, Some(type_name), Some(ordinal), false);
        assert_eq!(typed, Some(first), "the matching type resolves");
        let mismatched = super::find_field_in_struct(&layout, &data, &name, Some(other), Some(ordinal), false);
        assert_ne!(mismatched, Some(first), "{other}:{name}#{ordinal} resolved to a {type_name}");
    }

    /// An empty path, or one ending in `/`, names no field: it must not fall
    /// through to the first unnamed field (a custom or pad) of the struct.
    #[test]
    fn an_empty_or_slash_terminated_path_resolves_to_nothing() {
        let layout = crate::layout::TagLayout::from_json(crate::test_kits::definition("halo3_mcc/biped.json")).unwrap();
        let struct_index = layout.block_layouts[0].struct_index as usize;
        let mut data = crate::data::TagStructData::new_default(&layout, struct_index, crate::io::Endian::Le);
        let mut raw = vec![0u8; layout.struct_layouts[struct_index].size];
        for path in ["", "/", "unit/"] {
            assert!(super::lookup_from_struct(&layout, &data, &raw, path).is_none(), "{path:?} resolved");
            assert!(super::lookup_mut_from_struct(&layout, &mut data, &mut raw, path).is_none(), "{path:?} resolved");
        }
        let segments = |path: &'static str| {
            super::split_path(path).map(|(preceding, last)| (preceding.collect::<Vec<_>>(), last))
        };
        assert_eq!(segments("a//b/"), Some((vec!["a"], "b")));
        assert_eq!(segments("/a"), Some((vec![], "a")));
        assert_eq!(segments("x/a//b"), Some((vec!["x", "a"], "b")));
        assert_eq!(segments("//"), None);
    }

    /// A stale ordinal on an unnamed field (a segment that is only `#N`)
    /// resolves to nothing rather than to the first unnamed field.
    #[test]
    fn a_stale_ordinal_on_an_unnamed_field_does_not_resolve() {
        use crate::fields::TagFieldType;
        let layout = crate::layout::TagLayout::from_json(crate::test_kits::definition("halo2_mcc/weapon.json")).unwrap();
        let padding = |t: TagFieldType| {
            matches!(t, TagFieldType::Pad | TagFieldType::UselessPad | TagFieldType::Skip | TagFieldType::Explanation | TagFieldType::Custom | TagFieldType::Unknown)
        };
        let struct_index = (0..layout.struct_layouts.len())
            .find(|&index| {
                let first = layout.struct_layouts[index].first_field_index as usize;
                (first..layout.fields.len())
                    .take_while(|&field| layout.fields[field].field_type != TagFieldType::Terminator)
                    .any(|field| {
                        !padding(layout.fields[field].field_type)
                            && layout.get_string(layout.fields[field].name_offset).is_none_or(str::is_empty)
                    })
            })
            .expect("a Halo 2 weapon struct with an unnamed field");
        let data = crate::data::TagStructData::new_default(&layout, struct_index, crate::io::Endian::Le);
        assert_eq!(super::find_field_in_struct(&layout, &data, "", None, Some(9_999), false), None);
    }

    #[test]
    fn parse_segment_parses_type_name_ordinal_and_index() {
        // Plain name.
        assert_eq!(parse_segment("color"), (None, "color", None, None));
        // Ordinal only.
        assert_eq!(parse_segment("Mapping#5"), (None, "Mapping", Some(5), None));
        // Element index only.
        assert_eq!(parse_segment("params[2]"), (None, "params", None, Some(2)));
        // Type + name.
        assert_eq!(parse_segment("struct:Mapping"), (Some("struct"), "Mapping", None, None));
        // Ordinal + element index.
        assert_eq!(parse_segment("params#7[2]"), (None, "params", Some(7), Some(2)));
        // Everything: type + name + ordinal + index.
        assert_eq!(
            parse_segment("block:params#7[2]"),
            (Some("block"), "params", Some(7), Some(2))
        );
        // A name containing spaces stays intact.
        assert_eq!(parse_segment("Function Type#1"), (None, "Function Type", Some(1), None));
        // A non-numeric `#x` is NOT an ordinal — it's a `#comment` marker, so it
        // stays in the name (cleaned away later by field_name_matches).
        assert_eq!(parse_segment("foo#x"), (None, "foo#x", None, None));
    }

    #[test]
    fn parse_segment_is_tolerant_of_field_name_markup() {
        // `:units` before a bracket range — `ambient color` is not a field type,
        // so the `:` stays in the name; the `#5` is still read as the ordinal.
        assert_eq!(
            parse_segment("ambient color:[0,255]#5"),
            (None, "ambient color:[0,255]", Some(5), None)
        );
        // A bare `[range]` is not a trailing integer index → stays in the name.
        assert_eq!(
            parse_segment("max sounds [1,16]"),
            (None, "max sounds [1,16]", None, None)
        );
        assert_eq!(
            parse_segment("max sounds [1,16]#5"),
            (None, "max sounds [1,16]", Some(5), None)
        );
        // A raw `#help` marker before the appended `#ordinal`: take the last `#`.
        assert_eq!(parse_segment("foo#help#5"), (None, "foo#help", Some(5), None));
        // Known ambiguity, documented: a field literally named like a type with a
        // `:units` marker parses the type as a filter. Clean-name path emission
        // (which never carries markup) avoids ever producing this.
        assert_eq!(parse_segment("angle:degrees"), (Some("angle"), "degrees", None, None));
    }

    /// Integration: `name#ordinal` positional resolution on a real H2 particle
    /// (two "Mapping" fields per struct — the reported bug). Needs the Halo 2
    /// kit (`BLAM_TEST_H2EK`, its root).
    #[test]
    fn positional_path_resolves_exact_field_h2_particle() {
        use crate::classic::read_classic_tag_file;
        use crate::layout::TagLayout;
        let Some(kit) = std::env::var_os("BLAM_TEST_H2EK").map(std::path::PathBuf::from) else {
            eprintln!("skipped: no BLAM_TEST_H2EK");
            return;
        };
        let tag_path = kit.join("tags/effects/generic/smoke/steam.particle");
        let def = &crate::test_kits::definition("halo2_mcc/particle.json");
        if !tag_path.exists() || !std::path::Path::new(def).exists() {
            eprintln!("skipping: H2 particle/definition not present");
            return;
        }
        let bytes = std::fs::read(&tag_path).unwrap();
        let layout = TagLayout::from_json(def).unwrap();
        let tag = read_classic_tag_file(&bytes, layout).unwrap();
        let root = tag.root();

        let color = root.field("color").and_then(|f| f.as_struct()).unwrap();
        // `color` used to hold two fields named `Mapping` -- the struct, and a
        // `custom` leaf ahead of it -- and this test reached the struct through
        // that ambiguity. The ambiguity was Baboon's own: a kit-authored layout
        // names no `custom` at all, and once we stopped naming them too the
        // duplicate here went away. The leaf is still present, unnamed.
        //
        // Real duplicates are common and unaffected -- 709 of 28,195 H2 tags
        // carry one -- so the disambiguation this used to gate now runs against
        // one of those, in `positional_path_resolves_a_real_duplicate_h2_contrail`.
        assert!(
            color.fields_all().any(|f| f.name().is_empty()),
            "the custom leaf should still be there, just unnamed"
        );
        // Capture the struct Mapping's ordinal and resolve positionally.
        let map_ord = color
            .fields_all()
            .find(|f| f.name() == "Mapping" && f.as_struct().is_some())
            .map(|f| f.ordinal())
            .unwrap();
        let color_ord = root
            .fields_all()
            .find(|f| f.name() == "color" && f.as_struct().is_some())
            .map(|f| f.ordinal())
            .unwrap();

        // Positional path resolves the exact struct field.
        let path = format!("color#{color_ord}/Mapping#{map_ord}/Function Type");
        assert!(root.field_path(&path).is_some(), "positional path {path} failed");
        // Plain path resolves too (require_container fallback).
        assert!(root.field_path("color/Mapping/Function Type").is_some());
        // A stale ordinal falls back by name, the name picking out one container.
        assert!(root.field_path("color#99/Mapping#99/Function Type").is_some());

        // The reported bug, on real tag data: a segment carrying field-name
        // markup that reuses a grammar character still resolves. The resolver
        // must NOT read `[0,1]` as an element index or `:` as a type filter — it
        // cleans the name and matches. (A raw-name path producer would emit these
        // for a field like `intensity:[0,1]`.)
        assert!(
            root.field_path("color/Mapping/Function Type:[0,1]").is_some(),
            "range-hint markup on a segment must not be read as an index"
        );
        assert!(
            root.field_path("color/Mapping/Function Type#dynamic range comment").is_some(),
            "`#comment` markup must not break resolution"
        );
        // …and combined with a (correct) positional ordinal.
        let path = format!("color#{color_ord}/Mapping#{map_ord}/Function Type:[0,1]");
        assert!(root.field_path(&path).is_some(), "positional + markup path {path} failed");
    }

    /// An ordinal reaches a field a name alone cannot.
    ///
    /// This is what positional paths exist for, gated on a duplicate the tag
    /// really has rather than one Baboon created by naming a `custom`: an H2
    /// contrail declares `bitmap` twice at its root, and 709 of the kit's 28,195
    /// tags carry a duplicate somewhere.
    #[test]
    fn positional_path_resolves_a_real_duplicate_h2_contrail() {
        use crate::classic::read_classic_tag_file;
        use crate::layout::TagLayout;
        let Some(kit) = std::env::var_os("BLAM_TEST_H2EK").map(std::path::PathBuf::from) else {
            eprintln!("skipped: no BLAM_TEST_H2EK");
            return;
        };
        let tag_path = kit.join("tags/effects/objects/weapons/rifle/sniper_rifle/sniper.contrail");
        let def = &crate::test_kits::definition("halo2_mcc/contrail.json");
        if !tag_path.exists() || !std::path::Path::new(def).exists() {
            eprintln!("skipping: H2 contrail/definition not present");
            return;
        }
        let bytes = std::fs::read(&tag_path).unwrap();
        let layout = TagLayout::from_json(def).unwrap();
        let tag = read_classic_tag_file(&bytes, layout).unwrap();
        let root = tag.root();

        let ordinals: Vec<usize> = root
            .fields_all()
            .filter(|f| f.name() == "bitmap")
            .map(|f| f.ordinal())
            .collect();
        assert_eq!(
            ordinals.len(),
            2,
            "this contrail should declare `bitmap` twice; got {ordinals:?}"
        );

        // A name alone can only ever reach one of them, and it is the first.
        assert_eq!(
            root.field("bitmap").map(|f| f.ordinal()),
            Some(ordinals[0]),
            "a bare name should resolve to the first match"
        );

        // Each ordinal reaches its own field -- including the one the bare name
        // cannot, which is the whole point.
        for &ordinal in &ordinals {
            let field = root
                .field_path(&format!("bitmap#{ordinal}"))
                .unwrap_or_else(|| panic!("positional path bitmap#{ordinal} failed"));
            assert_eq!(field.ordinal(), ordinal, "bitmap#{ordinal} resolved elsewhere");
        }
    }
}
