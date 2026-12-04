//! Keeping block-index and block-flags fields on the elements they name when a
//! block's elements are inserted, removed or reordered.
//!
//! [`crate::api::TagBlockMut`]'s element operations only move element data. A
//! block index elsewhere in the tag (or inside the moved elements) still holds
//! its old number afterwards, and so names a different element, or one past
//! the end. [`remap_block_index_references`] rewrites every index and flags
//! field that targets the block, through a [`BlockElementRemap`] describing how
//! the operation moved the old elements. Editors and the shell share it, so a
//! structural edit leaves the same tag whichever of them made it.

use crate::index_targets::IndexTargets;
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
    /// [`crate::api::TagBlockMut::move_element`] does.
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

    /// Where old element `old` went: `Some(None)` when it was removed, `None`
    /// when `old` named no element of the old block.
    pub fn map(&self, old: i64) -> Option<Option<usize>> {
        usize::try_from(old)
            .ok()
            .and_then(|old| self.old_to_new.get(old).copied())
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
    collect_block_index_edits(&root, "", root, &target_path, remap, &mut edits, targets);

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

fn collect_block_index_edits(
    tag_struct: &TagStruct<'_>,
    struct_path: &str,
    root: TagStruct<'_>,
    target_path: &str,
    remap: &BlockElementRemap,
    edits: &mut Vec<BlockIndexEdit>,
    targets: &IndexTargets,
) {
    // New elements keep what they were given; existing references are
    // resolved against the same table the editor's picker uses.
    let is_new_element = remap
        .excluded_new_elements
        .as_ref()
        .is_some_and(|range| path_is_within_target_element(struct_path, target_path, range));
    // Unannotated fields sharing a declared target resolve alike, so that is
    // worked out once per struct: resolution descends from the root once per
    // ancestor, and this runs over the whole tag on every structural edit.
    let mut declared: HashMap<String, Option<bool>> = HashMap::new();
    for field in tag_struct.fields_all() {
        let definition = field.definition();
        let declared_target = definition
            .block_index_target()
            .or_else(|| definition.block_flags_target());
        let is_index = declared_target.is_some()
            || matches!(
                field.field_type(),
                TagFieldType::CustomCharBlockIndex
                    | TagFieldType::CustomShortBlockIndex
                    | TagFieldType::CustomLongBlockIndex
            );
        let is_target = || {
            targets
                .resolve_field(root, *tag_struct, struct_path, field)
                .map(|target| path_without_field_ordinals(&target.path) == target_path)
        };
        let declared_state = if is_new_element || !is_index {
            None
        } else {
            match declared_target {
                Some(target) if !targets.is_annotated(*tag_struct, field) => {
                    *declared.entry(target.name().to_owned()).or_insert_with(is_target)
                }
                _ => is_target(),
            }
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

        if let Some(block) = field.as_block() {
            let field_path = field_segment(struct_path, &field);
            for (index, element) in block.iter().enumerate() {
                collect_block_index_edits(
                    &element,
                    &format!("{field_path}[{index}]"),
                    root,
                    target_path,
                    remap,
                    edits,
                    targets,
                );
            }
        } else if let Some(array) = field.as_array() {
            let field_path = field_segment(struct_path, &field);
            for (index, element) in array.iter().enumerate() {
                collect_block_index_edits(
                    &element,
                    &format!("{field_path}[{index}]"),
                    root,
                    target_path,
                    remap,
                    edits,
                    targets,
                );
            }
        } else if let Some(nested) = field.as_struct() {
            let field_path = field_segment(struct_path, &field);
            collect_block_index_edits(&nested, &field_path, root, target_path, remap, edits, targets);
        }
    }
}

/// `value` with its element number (or flags) moved through `remap`, in the
/// same variant; `None` when nothing changes or `value` is neither.
fn remapped_value(value: &TagFieldData, remap: &BlockElementRemap) -> Option<TagFieldData> {
    use TagFieldData as D;
    let index = |old: i64| -> Option<i64> {
        let new = remap.map(old)?.map_or(-1, |index| index as i64);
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
        D::LongBlockFlags(v) => D::LongBlockFlags(flags(v as u32, 32)? as _),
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
            Some(Some(new)) => u32::try_from(new).ok().filter(|new| *new < bits),
            Some(None) => None,
            None => Some(bit),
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
        let moved: Vec<_> = (0..5).map(|old| remap.map(old).flatten()).collect();
        assert_eq!(moved, [Some(0), Some(3), Some(1), Some(2), Some(4)]);
        let remap = BlockElementRemap::moved(5, 3, 1);
        let moved: Vec<_> = (0..5).map(|old| remap.map(old).flatten()).collect();
        assert_eq!(moved, [Some(0), Some(2), Some(3), Some(1), Some(4)]);
    }

    #[test]
    fn deleting_an_element_moves_the_ones_after_it_down_and_unsets_its_own() {
        let remap = BlockElementRemap::deleted(3, 0);
        assert_eq!(remap.map(0), Some(None));
        assert_eq!(remap.map(1), Some(Some(0)));
        assert_eq!(remap.map(3), None, "past the old end: no element");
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
    fn a_reorder_must_name_every_element_once() {
        assert!(BlockElementRemap::reordered(&[2, 0, 1]).is_some());
        assert!(BlockElementRemap::reordered(&[0, 0, 1]).is_none());
        assert!(BlockElementRemap::reordered(&[0, 3, 1]).is_none());
    }

    #[test]
    fn ordinals_are_dropped_and_subscripts_kept() {
        assert_eq!(path_without_field_ordinals("a#2/b#0[3]/c"), "a/b[3]/c");
    }
}
