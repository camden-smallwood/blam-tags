//! Keeping block-index and block-flags fields on the elements they name when a
//! block's elements are inserted, removed or reordered.
//!
//! [`crate::tag_files::tag_groups::TagBlockMut`]'s element operations only move element data. A
//! block index elsewhere in the tag (or inside the moved elements) still holds
//! its old number afterwards, and so names a different element, or one past
//! the end. [`remap_block_index_references`] rewrites every index and flags
//! field that targets the block, through a [`BlockElementRemap`] describing how
//! the operation moved the old elements. Editors and the shell share it, so a
//! structural edit leaves the same tag whichever of them made it.

use crate::tag_files::tag_group_editing::block_index_targets::IndexTargets;
use crate::{TagFieldData, TagFieldType, TagFile, TagStruct};
use std::collections::HashMap;
use std::ops::Range;

/// An old block index to its new position. `None` means the old element no
/// longer exists. The same mapping repairs references after insertions,
/// deletions and reordering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockElementRemap {
    old_to_new: Vec<Option<usize>>,
    /// Fresh clipboard or default elements were not part of the old ordering,
    /// so the index values they carry must not be read through `old_to_new`.
    excluded_new_elements: Option<Range<usize>>,
}

impl BlockElementRemap {
    /// `count` elements inserted at `at` in a block of `old_len`.
    pub fn inserted(old_len: usize, at: usize, count: usize) -> Self {
        Self {
            old_to_new: (0..old_len)
                .map(|old| Some(if old >= at { old + count } else { old }))
                .collect(),
            excluded_new_elements: None,
        }
    }

    /// The element at `at` removed from a block of `old_len`.
    pub fn deleted(old_len: usize, at: usize) -> Self {
        Self {
            old_to_new: (0..old_len)
                .map(|old| match old.cmp(&at) {
                    std::cmp::Ordering::Less => Some(old),
                    std::cmp::Ordering::Equal => None,
                    std::cmp::Ordering::Greater => Some(old - 1),
                })
                .collect(),
            excluded_new_elements: None,
        }
    }

    /// The elements at `removed` (old indices, in any order) taken out of a
    /// block of `old_len` at once, the ones left closing up in order: what
    /// deleting them one at a time does, as one remap. An index past the end
    /// removes nothing.
    pub fn deleted_many(old_len: usize, removed: &[usize]) -> Self {
        let mut gone = vec![false; old_len];
        for &index in removed {
            if let Some(slot) = gone.get_mut(index) {
                *slot = true;
            }
        }
        let mut next = 0;
        Self {
            old_to_new: gone
                .into_iter()
                .map(|gone| {
                    (!gone).then(|| {
                        next += 1;
                        next - 1
                    })
                })
                .collect(),
            excluded_new_elements: None,
        }
    }

    /// The element at `at` replaced by `replacement_count` new ones.
    pub fn replaced(old_len: usize, at: usize, replacement_count: usize) -> Self {
        Self {
            old_to_new: (0..old_len)
                .map(|old| {
                    if old < at {
                        Some(old)
                    } else if old == at {
                        (replacement_count > 0).then_some(at)
                    } else {
                        Some(old + replacement_count - 1)
                    }
                })
                .collect(),
            excluded_new_elements: None,
        }
    }

    /// Every element of a block of `old_len` removed.
    pub fn removed_all(old_len: usize) -> Self {
        Self {
            old_to_new: vec![None; old_len],
            excluded_new_elements: None,
        }
    }

    /// The elements of `a` and `b` swapped.
    pub fn swapped(old_len: usize, a: usize, b: usize) -> Self {
        Self {
            old_to_new: (0..old_len)
                .map(|old| {
                    Some(if old == a {
                        b
                    } else if old == b {
                        a
                    } else {
                        old
                    })
                })
                .collect(),
            excluded_new_elements: None,
        }
    }

    /// The element at `from` moved to `to`, the ones between closing up, as
    /// [`crate::tag_files::tag_groups::TagBlockMut::move_element`] does.
    pub fn moved(old_len: usize, from: usize, to: usize) -> Self {
        Self {
            old_to_new: (0..old_len)
                .map(|old| {
                    Some(if old == from {
                        to
                    } else if from < to && old > from && old <= to {
                        old - 1
                    } else if to < from && old >= to && old < from {
                        old + 1
                    } else {
                        old
                    })
                })
                .collect(),
            excluded_new_elements: None,
        }
    }

    /// The block reordered so its new element `n` is old element `order[n]`.
    /// `None` unless `order` names every old element exactly once.
    pub fn reordered(order: &[usize]) -> Option<Self> {
        let mut old_to_new = vec![None; order.len()];
        for (new, &old) in order.iter().enumerate() {
            if old >= order.len() || old_to_new[old].replace(new).is_some() {
                return None;
            }
        }
        Some(Self {
            old_to_new,
            excluded_new_elements: None,
        })
    }

    /// The same remap, with the new elements in `range` left as they are.
    pub fn excluding_new_elements(mut self, range: Range<usize>) -> Self {
        self.excluded_new_elements = Some(range);
        self
    }

    /// Where old element `old` went.
    pub fn map(&self, old: i64) -> Remapped {
        match usize::try_from(old).ok().and_then(|old| self.old_to_new.get(old)) {
            None => Remapped::NotAnOldIndex,
            Some(None) => Remapped::Removed,
            Some(&Some(new)) => Remapped::To(new),
        }
    }
}

/// Where [`BlockElementRemap::map`] says an old element number went.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Remapped {
    /// The number named no element of the old block (negative, or past its
    /// end), so the operation did not move anything it stands for.
    NotAnOldIndex,
    /// The old element was removed.
    Removed,
    /// The old element is now at this index.
    To(usize),
}

impl Remapped {
    /// The new index, when the old element still exists.
    pub fn to_index(self) -> Option<usize> {
        match self {
            Self::To(new) => Some(new),
            Self::NotAnOldIndex | Self::Removed => None,
        }
    }
}

/// One index or flags field to rewrite, found by the walk.
#[derive(Debug)]
struct BlockIndexEdit {
    path: String,
    value: TagFieldData,
}

/// Rewrite every block-index and block-flags field in `tag` that targets the
/// block at `target_path`, through `remap`, after the structural operation it
/// describes has been applied. `targets` resolves fields whose target is not
/// the one their definition declares. Returns how many fields were rewritten.
///
/// Fields inside moved, duplicated or pasted elements are found at their new
/// paths and rewritten along with every outside one.
pub fn remap_block_index_references(
    tag: &mut TagFile,
    target_path: &str,
    remap: &BlockElementRemap,
    targets: &IndexTargets,
) -> Result<usize, String> {
    let root = tag.root();
    let target_path = path_without_field_ordinals(target_path);
    let mut edits = Vec::new();
    collect_block_index_edits(root, &target_path, remap, &mut edits, targets);

    let count = edits.len();
    let mut root = tag.root_mut();
    for edit in edits {
        let mut field = root
            .field_path_mut(&edit.path)
            .ok_or_else(|| format!("{} no longer resolves", edit.path))?;
        field
            .set(edit.value)
            .map_err(|error| format!("could not rewrite {}: {error:?}", edit.path))?;
    }
    Ok(count)
}

fn field_segment(struct_path: &str, field: &crate::TagField<'_>) -> String {
    let segment = format!("{}#{}", field.clean_name(), field.ordinal());
    if struct_path.is_empty() {
        segment
    } else {
        format!("{struct_path}/{segment}")
    }
}

/// Call `visit` with every struct in the tree under `tag_struct` (itself
/// first) and its path, entering blocks, arrays and inline structs: the walk
/// the index rewrites share.
fn for_each_struct<'a>(tag_struct: TagStruct<'a>, struct_path: &str, visit: &mut dyn FnMut(TagStruct<'a>, &str)) {
    visit(tag_struct, struct_path);
    for field in tag_struct.fields_all() {
        if let Some(block) = field.as_block() {
            let field_path = field_segment(struct_path, &field);
            for (index, element) in block.iter().enumerate() {
                for_each_struct(element, &format!("{field_path}[{index}]"), visit);
            }
        } else if let Some(array) = field.as_array() {
            let field_path = field_segment(struct_path, &field);
            for (index, element) in array.iter().enumerate() {
                for_each_struct(element, &format!("{field_path}[{index}]"), visit);
            }
        } else if let Some(nested) = field.as_struct() {
            for_each_struct(nested, &field_segment(struct_path, &field), visit);
        }
    }
}

/// Whether `field` is a block index or block flags field: one with a declared
/// target, or a custom index (whose target only an annotation names).
fn is_index_field(field: &crate::TagField<'_>) -> bool {
    let definition = field.definition();
    definition.block_index_target().is_some()
        || definition.block_flags_target().is_some()
        || matches!(
            field.field_type(),
            TagFieldType::CustomCharBlockIndex
                | TagFieldType::CustomShortBlockIndex
                | TagFieldType::CustomLongBlockIndex
        )
}

fn collect_block_index_edits(
    root: TagStruct<'_>,
    target_path: &str,
    remap: &BlockElementRemap,
    edits: &mut Vec<BlockIndexEdit>,
    targets: &IndexTargets,
) {
    // The tag is only read while the walk runs, so each element's inline
    // search for a target is made once, not once per element beneath it.
    let mut searches = crate::tag_files::tag_group_editing::block_index_targets::InlineBlockSearches::default();
    for_each_struct(root, "", &mut |tag_struct, struct_path| {
        // New elements keep what they were given; existing references are
        // resolved against the same table the editor's picker uses.
        let is_new_element = remap
            .excluded_new_elements
            .as_ref()
            .is_some_and(|range| path_is_within_target_element(struct_path, target_path, range));
        if is_new_element {
            return;
        }
        // Unannotated fields sharing a declared target resolve alike, so that is
        // worked out once per struct: resolution descends from the root once per
        // ancestor, and this runs over the whole tag on every structural edit.
        let mut declared: HashMap<String, Option<bool>> = HashMap::new();
        for field in tag_struct.fields_all() {
            if !is_index_field(&field) {
                continue;
            }
            let definition = field.definition();
            let declared_target = definition
                .block_index_target()
                .or_else(|| definition.block_flags_target());
            let mut is_target = || {
                targets
                    .resolve_field_in_walk(root, tag_struct, struct_path, field, &mut searches)
                    .map(|target| path_without_field_ordinals(&target.path) == target_path)
            };
            let declared_state = match declared_target {
                Some(target) if !targets.is_annotated(tag_struct, field) => {
                    *declared.entry(target.name().to_owned()).or_insert_with(is_target)
                }
                _ => is_target(),
            };
            if declared_state == Some(true)
                && let Some(value) = field.value()
                && let Some(new) = remapped_value(&value, remap)
            {
                edits.push(BlockIndexEdit {
                    path: field_segment(struct_path, &field),
                    value: new,
                });
            }
        }
    });
}

/// Set every block index in `tag` that names an element past the end of its
/// target block to NONE, as a converter must after cutting a block to the
/// target's maximum: the indices into the cut elements would otherwise be
/// written dangling. Targets resolve through `targets`, custom indices
/// included. Returns each rewritten field's path and the block it pointed
/// into. Block flags are left alone: a bit past the end names no element and
/// reads as unset.
pub fn clear_block_indices_past_the_end(tag: &mut TagFile, targets: &IndexTargets) -> Result<Vec<(String, String)>, String> {
    clear_block_indices_past_the_end_under(tag, targets, "")
}

/// [`clear_block_indices_past_the_end`] for the fields under `struct_path`
/// alone (a block element's path, such as `ai objectives[3]`; empty for the
/// whole tag): what was just pasted can be made safe without touching
/// anything else in the tag.
pub fn clear_block_indices_past_the_end_under(
    tag: &mut TagFile,
    targets: &IndexTargets,
    under: &str,
) -> Result<Vec<(String, String)>, String> {
    let root = tag.root();
    let mut cleared = Vec::new();
    let mut searches = crate::tag_files::tag_group_editing::block_index_targets::InlineBlockSearches::default();
    let inside = |path: &str| {
        under.is_empty()
            || path == under
            || path.strip_prefix(under).is_some_and(|rest| rest.starts_with('/') || rest.starts_with('['))
    };
    for_each_struct(root, "", &mut |tag_struct, struct_path| {
        if !inside(struct_path) {
            return;
        }
        for field in tag_struct.fields_all() {
            if !is_index_field(&field) {
                continue;
            }
            let Some(value) = field.value() else { continue };
            let Some(index) = value.block_index().and_then(|index| usize::try_from(index).ok()) else { continue };
            let Some(target) = targets.resolve_field_in_walk(root, tag_struct, struct_path, field, &mut searches) else { continue };
            if index >= target.len
                && let Some(none) = remapped_value(&value, &BlockElementRemap::removed_all(index + 1))
            {
                cleared.push((BlockIndexEdit { path: field_segment(struct_path, &field), value: none }, target.path));
            }
        }
    });
    let mut root = tag.root_mut();
    let mut paths = Vec::with_capacity(cleared.len());
    for (edit, target) in cleared {
        let mut field = root
            .field_path_mut(&edit.path)
            .ok_or_else(|| format!("{} no longer resolves", edit.path))?;
        field
            .set(edit.value)
            .map_err(|error| format!("could not rewrite {}: {error:?}", edit.path))?;
        paths.push((edit.path, target));
    }
    Ok(paths)
}

/// `value` with its element number (or flags) moved through `remap`, in the
/// same variant; `None` when nothing changes or `value` is neither.
fn remapped_value(value: &TagFieldData, remap: &BlockElementRemap) -> Option<TagFieldData> {
    use TagFieldData as D;
    let index = |old: i64| -> Option<i64> {
        let new = match remap.map(old) {
            Remapped::NotAnOldIndex => return None,
            Remapped::Removed => -1,
            Remapped::To(index) => index as i64,
        };
        (new != old).then_some(new)
    };
    let flags = |old: u32, bits: u32| -> Option<u32> {
        let new = remap_block_flags(old, bits, remap);
        (new != old).then_some(new)
    };
    Some(match *value {
        D::CharBlockIndex(v) => D::CharBlockIndex(index(i64::from(v))? as i8),
        D::CustomCharBlockIndex(v) => D::CustomCharBlockIndex(index(i64::from(v))? as i8),
        D::ShortBlockIndex(v) => D::ShortBlockIndex(index(i64::from(v))? as i16),
        D::CustomShortBlockIndex(v) => D::CustomShortBlockIndex(index(i64::from(v))? as i16),
        D::LongBlockIndex(v) => D::LongBlockIndex(index(i64::from(v))? as i32),
        D::CustomLongBlockIndex(v) => D::CustomLongBlockIndex(index(i64::from(v))? as i32),
        D::ByteBlockFlags(v) => D::ByteBlockFlags(flags(u32::from(v), 8)? as u8),
        D::WordBlockFlags(v) => D::WordBlockFlags(flags(u32::from(v), 16)? as u16),
        D::LongBlockFlags(v) => D::LongBlockFlags(flags(v, 32)?),
        _ => return None,
    })
}

/// Bit `n` of a block-flags field stands for element `n`, so each set bit
/// follows its element: it moves where the element moves and is cleared when
/// the element is removed. A bit past the old block's end stands for no
/// element and stays where it is; one carried past the field's width is lost,
/// as there is no bit left to hold it.
pub fn remap_block_flags(mask: u32, bits: u32, remap: &BlockElementRemap) -> u32 {
    (0..bits)
        .filter(|bit| mask & (1 << bit) != 0)
        .filter_map(|bit| match remap.map(i64::from(bit)) {
            Remapped::To(new) => u32::try_from(new).ok().filter(|new| *new < bits),
            Remapped::Removed => None,
            Remapped::NotAnOldIndex => Some(bit),
        })
        .fold(0, |mask, bit| mask | (1 << bit))
}

fn path_is_within_target_element(struct_path: &str, target_path: &str, range: &Range<usize>) -> bool {
    let normalized = path_without_field_ordinals(struct_path);
    let Some(suffix) = normalized.strip_prefix(target_path) else {
        return false;
    };
    let Some(index) = suffix
        .strip_prefix('[')
        .and_then(|suffix| suffix.split_once(']'))
        .and_then(|(index, _)| index.parse::<usize>().ok())
    else {
        return false;
    };
    range.contains(&index)
}

/// A field path with every `#ordinal` dropped and its element subscripts
/// kept, for comparing paths: written paths carry ordinals, hand-written ones
/// often do not, and both name the same field.
pub fn path_without_field_ordinals(path: &str) -> String {
    let mut out = String::with_capacity(path.len());
    let mut ordinal = false;
    for ch in path.chars() {
        match ch {
            '#' => ordinal = true,
            '/' | '[' if ordinal => {
                ordinal = false;
                out.push(ch);
            }
            _ if ordinal => {}
            _ => out.push(ch),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_moved_element_takes_its_number_and_the_ones_between_close_up() {
        let remap = BlockElementRemap::moved(5, 1, 3);
        let moved: Vec<_> = (0..5).map(|old| remap.map(old).to_index()).collect();
        assert_eq!(moved, [Some(0), Some(3), Some(1), Some(2), Some(4)]);
        let remap = BlockElementRemap::moved(5, 3, 1);
        let moved: Vec<_> = (0..5).map(|old| remap.map(old).to_index()).collect();
        assert_eq!(moved, [Some(0), Some(2), Some(3), Some(1), Some(4)]);
    }

    #[test]
    fn deleting_an_element_moves_the_ones_after_it_down_and_unsets_its_own() {
        let remap = BlockElementRemap::deleted(3, 0);
        assert_eq!(remap.map(0), Remapped::Removed);
        assert_eq!(remap.map(1), Remapped::To(0));
        assert_eq!(remap.map(3), Remapped::NotAnOldIndex, "past the old end: no element");
        assert_eq!(remap.map(-1), Remapped::NotAnOldIndex, "an unset index names no element");
        assert!(matches!(
            remapped_value(&TagFieldData::ShortBlockIndex(1), &remap),
            Some(TagFieldData::ShortBlockIndex(0))
        ));
        assert!(matches!(
            remapped_value(&TagFieldData::ShortBlockIndex(0), &remap),
            Some(TagFieldData::ShortBlockIndex(-1))
        ));
        assert!(remapped_value(&TagFieldData::ShortBlockIndex(-1), &remap).is_none());
        assert_eq!(remap_block_flags(0b110, 8, &remap), 0b011);
    }

    #[test]
    fn deleting_several_at_once_is_deleting_them_one_at_a_time() {
        // Old 1, 3 and 4 of 6 go: deleting 4, then 3, then 1 one at a time.
        let at_once = BlockElementRemap::deleted_many(6, &[3, 1, 4]);
        let one_by_one = [4, 3, 1].iter().fold((0..6).map(Some).collect::<Vec<Option<usize>>>(), |positions, &at| {
            let step = BlockElementRemap::deleted(6 - positions.iter().filter(|p| p.is_none()).count(), at);
            positions.into_iter().map(|p| p.and_then(|p| step.map(p as i64).to_index())).collect()
        });
        assert_eq!(at_once.old_to_new, one_by_one);
        assert_eq!(at_once.old_to_new, vec![Some(0), None, Some(1), None, None, Some(2)]);
        // The disagreeing case: a single delete is not the same remap.
        assert_ne!(at_once, BlockElementRemap::deleted(6, 1));
        assert_eq!(BlockElementRemap::deleted_many(3, &[]), BlockElementRemap::deleted_many(3, &[7]));
    }

    #[test]
    fn a_reorder_must_name_every_element_once() {
        assert!(BlockElementRemap::reordered(&[2, 0, 1]).is_some());
        assert!(BlockElementRemap::reordered(&[0, 0, 1]).is_none());
        assert!(BlockElementRemap::reordered(&[0, 3, 1]).is_none());
    }

    /// An index past its block's end becomes NONE and is listed; one in range
    /// and one already NONE are left alone.
    #[test]
    fn an_index_past_the_end_of_its_block_is_cleared_and_listed() {
        let mut tag = TagFile::new(crate::test_kits::definition("halo3_mcc/render_model.json")).unwrap();
        {
            let mut root = tag.root_mut();
            let mut field = root.field_mut("nodes").unwrap();
            let mut nodes = field.as_block_mut().unwrap();
            nodes.resize(2);
        }
        let set = |tag: &mut TagFile, path: &str, value: i16| {
            let mut root = tag.root_mut();
            root.field_path_mut(path).unwrap().set(TagFieldData::ShortBlockIndex(value)).unwrap();
        };
        set(&mut tag, "nodes[0]/parent node", 5);
        set(&mut tag, "nodes[1]/parent node", 0);
        set(&mut tag, "nodes[1]/first child node", -1);
        let cleared = clear_block_indices_past_the_end(&mut tag, &IndexTargets::default()).unwrap();
        assert_eq!(cleared.len(), 1, "{cleared:?}");
        assert_eq!(path_without_field_ordinals(&cleared[0].0), "nodes[0]/parent node");
        assert_eq!(path_without_field_ordinals(&cleared[0].1), "nodes");
        let read = |path: &str| tag.root().field_path(path).and_then(|field| field.value()).and_then(|value| value.block_index());
        assert_eq!(read("nodes[0]/parent node"), Some(-1));
        assert_eq!(read("nodes[1]/parent node"), Some(0));
        assert_eq!(read("nodes[1]/first child node"), Some(-1));
    }

    #[test]
    fn ordinals_are_dropped_and_subscripts_kept() {
        assert_eq!(path_without_field_ordinals("a#2/b#0[3]/c"), "a/b[3]/c");
    }
}
