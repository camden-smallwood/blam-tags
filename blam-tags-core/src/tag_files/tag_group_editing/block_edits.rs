//! Structural edits to a block (faux `tag_block_add_element`,
//! `duplicate_recursive_tag_block`, `tag_remove_block_element`,
//! `tag_block_delete_all_elements`, …), each applied with the block-index
//! references into the block repaired after it
//! ([`super::block_references::remap_block_index_references`]).
//!
//! Faux calls those functions directly; an editor collects its edits while it
//! draws and applies them afterwards, so here an edit is a value
//! ([`BlockEdit`]) applied by [`apply_block_edit`].

use std::sync::Arc;

use super::block_index_targets::IndexTargets;
use super::block_references::{BlockElementRemap, remap_block_index_references};
use super::{FieldInputParser, TagEditError, set_field_from_input};
use crate::{TagBlockElement, TagBlockMut, TagFile};

/// A missing or zero schema limit means the block has no count limit.
pub fn block_capacity(max_count: Option<u32>) -> Option<usize> {
    max_count.filter(|&limit| limit != 0).map(|limit| limit as usize)
}

/// Existing oversized tags can still be repaired or replaced in place.
pub fn block_count_fits(max_count: Option<u32>, current: usize, next: usize) -> bool {
    next <= current || block_capacity(max_count).is_none_or(|limit| next <= limit)
}

/// A structural edit to a block (add/insert/duplicate/delete…), applied to the
/// tag after the immutable render borrow ends.
/// The copied elements a paste, duplicate or replace carries are shared
/// (`Arc<[_]>`), as the clipboard holds them: staging an edit, and the editor's
/// candidate it applies to first, take no copy of them.
#[derive(Clone)]
pub enum BlockEdit {
    Add,
    Insert(usize),
    Duplicate(usize),
    Delete(usize),
    DeleteAll,
    /// Final ordering: each new position identifies its original element.
    Reorder { order: Vec<usize> },
    /// Insert copied element(s) at the given index.
    Paste { at: usize, elements: Arc<[TagBlockElement]> },
    /// Insert copies of elements of this same block, taken in its current
    /// order, at the given index. The insert is `Paste`'s; the difference is
    /// what the copies' index fields mean. A pasted element came from another
    /// tag or another time, so its indices are left as authored. A duplicate's
    /// mean exactly what the original's do, so they are remapped with every
    /// other reference -- as a single `Duplicate` does -- and a copy that named
    /// the entry after it still names that entry once the copies push it along.
    Duplicates { at: usize, elements: Arc<[TagBlockElement]> },
    /// Replace the element at `at` with the copied element(s).
    ReplaceElement { at: usize, elements: Arc<[TagBlockElement]> },
    /// Clear the block and fill it with the copied element(s).
    ReplaceBlock { elements: Arc<[TagBlockElement]> },
    /// Append zero-filled elements until the block holds at least `len`,
    /// set `field` of every other appended element to `fill` when there is
    /// one, then set `field` of element `index` to `input`. One edit, so the
    /// new slots and the value apply (and undo) together; field edits
    /// otherwise apply before block edits and could not reach a slot added in
    /// the same batch. Appending moves no index, so nothing is remapped.
    GrowAndSet { len: usize, index: usize, field: String, input: String, fill: Option<String> },
}

/// What a block edit did, by kind.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BlockEditOutcome {
    Added { index: usize },
    Inserted { at: usize },
    Duplicated { from: usize, to: usize },
    Deleted { at: usize },
    Cleared,
    Reorganized,
    Pasted { count: usize },
    DuplicatedMany { count: usize },
    ReplacedElement { at: usize, count: usize },
    /// An array's element replaced in place.
    ReplacedArrayElement { at: usize },
    ReplacedBlock { count: usize },
    Set { index: usize },
}

/// A block edit that applied: the block's path and what happened to it.
/// Displays as an editor's status line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockEditReport {
    pub path: String,
    pub outcome: BlockEditOutcome,
}

impl std::fmt::Display for BlockEditReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let path = &self.path;
        match self.outcome {
            BlockEditOutcome::Added { index } => write!(f, "Added element {index} to {path}"),
            BlockEditOutcome::Inserted { at } => write!(f, "Inserted element at {at} in {path}"),
            BlockEditOutcome::Duplicated { from, to } => write!(f, "Duplicated element {from} → {to} in {path}"),
            BlockEditOutcome::Deleted { at } => write!(f, "Deleted element {at} from {path}"),
            BlockEditOutcome::Cleared => write!(f, "Cleared {path}"),
            BlockEditOutcome::Reorganized => write!(f, "Reorganized {path}"),
            BlockEditOutcome::Pasted { count } => write!(f, "Pasted {count} element(s) into {path}"),
            BlockEditOutcome::DuplicatedMany { count } => write!(f, "Duplicated {count} element(s) into {path}"),
            BlockEditOutcome::ReplacedElement { at, count } => {
                write!(f, "Replaced element {at} with {count} element(s) in {path}")
            }
            BlockEditOutcome::ReplacedArrayElement { at } => write!(f, "Replaced element {at} in {path}"),
            BlockEditOutcome::ReplacedBlock { count } => write!(f, "Replaced {path} with {count} element(s)"),
            BlockEditOutcome::Set { index } => write!(f, "Set {path}[{index}]"),
        }
    }
}

/// Apply `edit` to the block (or array) at `path`, then repair every block
/// index and block flags field that targets it. `targets` resolves fields
/// whose target is not the one their definition declares; `parser` parses a
/// [`BlockEdit::GrowAndSet`]'s values.
///
/// An edit refused before it writes leaves the tag as it was. One that fails
/// after it has started changing the tag (a structure edit of several steps,
/// or a reference remap after the structure landed) fails with
/// [`TagEditError::Partial`].
pub fn apply_block_edit(
    tag: &mut TagFile,
    path: &str,
    edit: &BlockEdit,
    targets: &IndexTargets,
    parser: &dyn FieldInputParser,
) -> Result<BlockEditReport, TagEditError> {
    let partial = |error| TagEditError::Partial(Box::new(error));
    let remap = block_element_remap(tag, path, edit)?;
    let grown_from = matches!(edit, BlockEdit::GrowAndSet { .. })
        .then(|| tag.root().field_path(path)?.as_block().map(|block| block.len()))
        .flatten();
    let outcome = apply_block_structure_edit(tag, path, edit).map_err(partial)?;
    if let BlockEdit::GrowAndSet { len, index, field, input, fill } = edit {
        if let Some(fill) = fill {
            for slot in grown_from.unwrap_or(*len)..*len {
                if slot == *index {
                    continue;
                }
                set_field_from_input(tag, &format!("{path}[{slot}]/{field}"), fill, parser).map_err(partial)?;
            }
        }
        set_field_from_input(tag, &format!("{path}[{index}]/{field}"), input, parser).map_err(partial)?;
    }

    // Repair index-based links only after the structural operation succeeds.
    // The walker sees references inside moved, duplicated, or pasted elements
    // at their new paths and adjusts those along with every outside reference.
    if let Some(remap) = remap {
        remap_block_index_references(tag, path, &remap, targets)
            .map_err(|error| partial(TagEditError::References(error)))?;
    }

    Ok(BlockEditReport { path: path.to_owned(), outcome })
}

/// A run of `Delete` edits on the block at `path`, applied as one change: the
/// elements go and every index into the block is remapped in one walk of the
/// tag, where deleting them one at a time walked it once per element, which
/// made a 500-row delete in a 1,000-entry scenario block take over a minute.
///
/// `deletes` are the edits' indices in order, each into the block as the ones
/// before it left it, exactly as the separate edits take them. The tag ends as
/// those edits would leave it. A run naming an index out of range is refused
/// with nothing changed, so a caller can replay it edit by edit for that
/// edit's own error.
pub fn apply_block_deletes(
    tag: &mut TagFile,
    path: &str,
    deletes: &[usize],
    targets: &IndexTargets,
) -> Result<(), TagEditError> {
    let len = tag
        .root()
        .field_path(path)
        .ok_or(TagEditError::BlockPathUnresolved)?
        .as_block()
        .ok_or(TagEditError::NotABlock)?
        .len();
    let removed = original_positions_of_deletes(len, deletes)
        .ok_or_else(|| TagEditError::DeleteOutOfRange { path: path.to_owned() })?;
    {
        let mut root = tag.root_mut();
        let mut field = root.field_path_mut(path).ok_or(TagEditError::BlockPathUnresolved)?;
        let mut block = field.as_block_mut().ok_or(TagEditError::NotABlock)?;
        let mut descending = removed.clone();
        descending.sort_unstable_by(|a, b| b.cmp(a));
        for index in descending {
            block.delete_element(index)?;
        }
    }
    remap_block_index_references(tag, path, &BlockElementRemap::deleted_many(len, &removed), targets)
        .map_err(TagEditError::References)?;
    Ok(())
}

/// The original positions, in a block of `len`, of the elements a run of
/// one-at-a-time deletes at `deletes` removes; `None` when one is out of
/// range for the block as the deletes before it left it.
pub fn original_positions_of_deletes(len: usize, deletes: &[usize]) -> Option<Vec<usize>> {
    // Deleting from the bottom up, as a selection is deleted, leaves every
    // earlier position where it was.
    if deletes.windows(2).all(|pair| pair[0] > pair[1]) {
        return deletes.iter().all(|&at| at < len).then(|| deletes.to_vec());
    }
    let mut remaining: Vec<usize> = (0..len).collect();
    deletes.iter().map(|&at| (at < remaining.len()).then(|| remaining.remove(at))).collect()
}

fn apply_block_structure_edit(tag: &mut TagFile, path: &str, edit: &BlockEdit) -> Result<BlockEditOutcome, TagEditError> {
    let mut root = tag.root_mut();
    let mut field = root.field_path_mut(path).ok_or(TagEditError::BlockPathUnresolved)?;
    if let Some(mut block) = field.as_block_mut() {
        return match edit {
            BlockEdit::Add => Ok(BlockEditOutcome::Added { index: block.add_element() }),
            BlockEdit::Insert(i) => {
                block.insert_element(*i)?;
                Ok(BlockEditOutcome::Inserted { at: *i })
            }
            BlockEdit::Duplicate(i) => {
                let to = block.duplicate_element(*i)?;
                Ok(BlockEditOutcome::Duplicated { from: *i, to })
            }
            BlockEdit::Delete(i) => {
                block.delete_element(*i)?;
                Ok(BlockEditOutcome::Deleted { at: *i })
            }
            BlockEdit::DeleteAll => {
                block.clear();
                Ok(BlockEditOutcome::Cleared)
            }
            BlockEdit::Reorder { order } => {
                // Swap entries and raw regions together, retaining all child data.
                let mut at_position: Vec<usize> = (0..order.len()).collect();
                let mut position_of = at_position.clone();
                for (new, &old) in order.iter().enumerate() {
                    let from = position_of[old];
                    block.swap_elements(new, from)?;
                    let displaced = at_position[new];
                    at_position.swap(new, from);
                    position_of[old] = new;
                    position_of[displaced] = from;
                }
                Ok(BlockEditOutcome::Reorganized)
            }
            BlockEdit::Paste { at, elements } => {
                paste_elements(&mut block, *at, elements)?;
                Ok(BlockEditOutcome::Pasted { count: elements.len() })
            }
            BlockEdit::Duplicates { at, elements } => {
                paste_elements(&mut block, *at, elements)?;
                Ok(BlockEditOutcome::DuplicatedMany { count: elements.len() })
            }
            BlockEdit::ReplaceElement { at, elements } => {
                block.delete_element(*at)?;
                paste_elements(&mut block, *at, elements)?;
                Ok(BlockEditOutcome::ReplacedElement { at: *at, count: elements.len() })
            }
            BlockEdit::ReplaceBlock { elements } => {
                block.clear();
                paste_elements(&mut block, 0, elements)?;
                Ok(BlockEditOutcome::ReplacedBlock { count: elements.len() })
            }
            BlockEdit::GrowAndSet { len, index, .. } => {
                if index >= len {
                    return Err(TagEditError::GrowIndexPastLength { index: *index, len: *len });
                }
                while block.len() < *len {
                    block.add_element();
                }
                Ok(BlockEditOutcome::Set { index: *index })
            }
        };
    }
    // Arrays are fixed-count: insert/delete can't apply, but an element can be
    // replaced in place with a copied element of the same struct.
    if let Some(mut array) = field.as_array_mut() {
        return match edit {
            BlockEdit::ReplaceElement { at, elements } => {
                let element = elements.first().ok_or(TagEditError::NoCopiedElement)?;
                array.replace_element(*at, element)?;
                Ok(BlockEditOutcome::ReplacedArrayElement { at: *at })
            }
            _ => Err(TagEditError::ArrayFixedSize),
        };
    }
    Err(TagEditError::NotABlockOrArray)
}

/// Validate a structural edit and describe how it moves the old entries.
/// Appending does not move any old index, so it needs no remap.
fn block_element_remap(tag: &TagFile, path: &str, edit: &BlockEdit) -> Result<Option<BlockElementRemap>, TagEditError> {
    let field = tag.root().field_path(path).ok_or(TagEditError::BlockPathUnresolved)?;
    // Arrays are fixed-count and their only supported operation replaces an
    // element in place, so no index can move.
    let Some(block) = field.as_block() else {
        return Ok(None);
    };
    let len = block.len();
    // Validate every edit that grows the block before deleting/replacing
    // anything, so the limit holds here and not only where a caller gated
    // it. Preserve the ability to repair existing over-limit blocks without
    // growing them.
    let next_len = match edit {
        BlockEdit::Add | BlockEdit::Insert(_) | BlockEdit::Duplicate(_) => Some(len.saturating_add(1)),
        BlockEdit::Paste { elements, .. } | BlockEdit::Duplicates { elements, .. } => {
            Some(len.saturating_add(elements.len()))
        }
        BlockEdit::ReplaceElement { elements, .. } => Some(len.saturating_sub(1).saturating_add(elements.len())),
        BlockEdit::ReplaceBlock { elements } => Some(elements.len()),
        BlockEdit::GrowAndSet { len: grown, .. } => Some(len.max(*grown)),
        _ => None,
    };
    let max_count = block.definition().max_count();
    if next_len.is_some_and(|new_len| !block_count_fits(Some(max_count), len, new_len)) {
        return Err(TagEditError::ExceedsMaximum { path: path.to_owned(), max_count });
    }

    let out_of_range = |index: usize| TagEditError::IndexOutOfRange { index, len };
    let remap = match edit {
        BlockEdit::Add => None,
        BlockEdit::Reorder { order } => {
            if order.len() != len {
                return Err(TagEditError::ReorderIncomplete);
            }
            Some(BlockElementRemap::reordered(order).ok_or(TagEditError::ReorderInvalid)?)
        }
        BlockEdit::Insert(at) => {
            if *at > len {
                return Err(out_of_range(*at));
            }
            Some(BlockElementRemap::inserted(len, *at, 1).excluding_new_elements(*at..*at + 1))
        }
        BlockEdit::Duplicate(at) | BlockEdit::Delete(at) => {
            if *at >= len {
                return Err(out_of_range(*at));
            }
            if matches!(edit, BlockEdit::Duplicate(_)) {
                Some(BlockElementRemap::inserted(len, at + 1, 1))
            } else {
                Some(BlockElementRemap::deleted(len, *at))
            }
        }
        BlockEdit::DeleteAll => Some(BlockElementRemap::removed_all(len)),
        BlockEdit::Paste { at, elements } => {
            if *at > len {
                return Err(out_of_range(*at));
            }
            (!elements.is_empty()).then(|| {
                BlockElementRemap::inserted(len, *at, elements.len()).excluding_new_elements(*at..*at + elements.len())
            })
        }
        // Copies of this block's own entries: their indices mean what the
        // originals' do, so they go through the same map as every other
        // reference -- no exclusion, as a single `Duplicate` has none.
        BlockEdit::Duplicates { at, elements } => {
            if *at > len {
                return Err(out_of_range(*at));
            }
            (!elements.is_empty()).then(|| BlockElementRemap::inserted(len, *at, elements.len()))
        }
        BlockEdit::ReplaceElement { at, elements } => {
            if *at >= len {
                return Err(out_of_range(*at));
            }
            Some(BlockElementRemap::replaced(len, *at, elements.len()).excluding_new_elements(*at..*at + elements.len()))
        }
        // A wholesale replacement has no defensible identity correspondence.
        // References to old entries are therefore cleared instead of silently
        // retargeted to unrelated pasted entries.
        BlockEdit::ReplaceBlock { elements } => {
            Some(BlockElementRemap::removed_all(len).excluding_new_elements(0..elements.len()))
        }
        BlockEdit::GrowAndSet { .. } => None,
    };
    Ok(remap)
}

/// Insert `elements` consecutively starting at `at`, preserving their order.
fn paste_elements(block: &mut TagBlockMut<'_>, at: usize, elements: &[TagBlockElement]) -> Result<(), TagEditError> {
    for (offset, element) in elements.iter().enumerate() {
        block.paste_element(at + offset, element)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tag_files::tag_group_editing::{add_block_element, test_parser};
    use crate::test_kits::definition;

    #[allow(clippy::needless_pass_by_value, reason = "the tests build each edit in the call")]
    fn apply_one_block_edit(tag: &mut TagFile, path: &str, edit: BlockEdit) -> Result<BlockEditReport, TagEditError> {
        apply_block_edit(tag, path, &edit, &Default::default(), &test_parser)
    }

    fn set(tag: &mut TagFile, path: &str, input: &str) {
        set_field_from_input(tag, path, input, &test_parser).unwrap();
    }

    fn test_tag() -> TagFile {
        TagFile::new(definition("haloreach_mcc/test_tag.json")).expect("load test-tag definition")
    }

    fn add_basic_elements(tag: &mut TagFile, count: usize) {
        add_elements_at(tag, "basic block", count);
    }

    fn set_test_indices(tag: &mut TagFile, char_index: i64, short_index: i64, long_index: i64) {
        set(tag, "char block index", &char_index.to_string());
        set(tag, "short block index", &short_index.to_string());
        set(tag, "long block index", &long_index.to_string());
    }

    fn test_indices(tag: &TagFile) -> [i128; 3] {
        let root = tag.root();
        [
            root.read_int_any("char block index").unwrap(),
            root.read_int_any("short block index").unwrap(),
            root.read_int_any("long block index").unwrap(),
        ]
    }

    fn add_elements_at(tag: &mut TagFile, path: &str, count: usize) {
        for _ in 0..count {
            apply_one_block_edit(tag, path, BlockEdit::Add).unwrap();
        }
    }

    fn block_len(tag: &TagFile, path: &str) -> usize {
        tag.root().field_path(path).unwrap().as_block().unwrap().len()
    }

    #[test]
    fn halo2_hud_effect_paste_cannot_exceed_single_entry_limit() {
        let mut tag = TagFile::new(definition("halo2_mcc/new_hud_definition.json")).unwrap();
        add_elements_at(&mut tag, "bitmap widgets", 1);
        let path = "bitmap widgets[0]/effect";
        add_elements_at(&mut tag, path, 1);
        let block = tag.root().field_path(path).unwrap().as_block().unwrap();
        assert_eq!(block.definition().max_count(), 1);
        let copied = block.element_snapshot(0).unwrap();
        for edit in [
            BlockEdit::Paste { at: 1, elements: vec![copied.clone()].into() },
            BlockEdit::ReplaceElement { at: 0, elements: vec![copied.clone(), copied.clone()].into() },
            BlockEdit::ReplaceBlock { elements: vec![copied.clone(), copied.clone()].into() },
        ] {
            let result = apply_one_block_edit(&mut tag, path, edit);
            assert!(result.is_err(), "An oversized HUD effect paste must be refused: {result:?}");
            assert_eq!(block_len(&tag, path), 1, "Refused replacements must leave the original block intact");
        }
        for edit in [
            BlockEdit::ReplaceElement { at: 0, elements: vec![copied.clone()].into() },
            BlockEdit::ReplaceBlock { elements: vec![copied.clone()].into() },
        ] {
            apply_one_block_edit(&mut tag, path, edit).unwrap();
            assert_eq!(block_len(&tag, path), 1);
        }
        apply_one_block_edit(&mut tag, path, BlockEdit::DeleteAll).unwrap();
        apply_one_block_edit(&mut tag, path, BlockEdit::Paste { at: 0, elements: vec![copied].into() }).unwrap();
        assert_eq!(block_len(&tag, path), 1);
    }

    /// The shared entry point holds a block's limit for the edits that grow it
    /// by one as well as for clipboard edits: a full block refuses Add, Insert
    /// and Duplicate and is left as it was, whatever its caller gated.
    #[test]
    fn a_full_block_refuses_add_insert_and_duplicate() {
        let mut tag = TagFile::new(definition("halo2_mcc/new_hud_definition.json")).unwrap();
        add_elements_at(&mut tag, "bitmap widgets", 1);
        let path = "bitmap widgets[0]/effect";
        add_elements_at(&mut tag, path, 1);
        assert_eq!(tag.root().field_path(path).unwrap().as_block().unwrap().definition().max_count(), 1);
        for edit in [BlockEdit::Add, BlockEdit::Insert(0), BlockEdit::Duplicate(0)] {
            let result = apply_one_block_edit(&mut tag, path, edit);
            assert!(result.as_ref().is_err_and(|error| error.to_string().contains("maximum of 1")), "{result:?}");
            assert_eq!(block_len(&tag, path), 1);
        }
    }

    #[test]
    fn entry_replacement_preserves_links_and_whole_block_replacement_clears_them() {
        for whole_block in [false, true] {
            let mut tag = test_tag();
            add_basic_elements(&mut tag, 3);
            set_test_indices(&mut tag, 0, 1, 2);
            let copied =
                tag.root().field_path("basic block").unwrap().as_block().unwrap().element_snapshot(0).unwrap();
            let edit = if whole_block {
                BlockEdit::ReplaceBlock { elements: vec![copied].into() }
            } else {
                BlockEdit::ReplaceElement { at: 1, elements: vec![copied].into() }
            };
            apply_one_block_edit(&mut tag, "basic block", edit).unwrap();
            assert_eq!(test_indices(&tag), if whole_block { [-1, -1, -1] } else { [0, 1, 2] });
        }
    }

    #[test]
    fn over_limit_blocks_allow_same_size_replacement_and_shrinking() {
        let mut tag = TagFile::new(definition("halo2_mcc/new_hud_definition.json")).unwrap();
        add_block_element(&mut tag, "bitmap widgets").unwrap();
        let path = "bitmap widgets[0]/effect";
        // Simulate a pre-existing malformed tag, bypassing command validation.
        for _ in 0..3 {
            add_block_element(&mut tag, path).unwrap();
        }
        let copied = tag.root().field_path(path).unwrap().as_block().unwrap().element_snapshot(0).unwrap();
        for edit in [
            BlockEdit::ReplaceElement { at: 1, elements: vec![copied.clone()].into() },
            BlockEdit::ReplaceBlock { elements: vec![copied.clone(), copied.clone()].into() },
        ] {
            apply_one_block_edit(&mut tag, path, edit).unwrap();
        }
        assert_eq!(block_len(&tag, path), 2);
        assert!(apply_one_block_edit(&mut tag, path, BlockEdit::Paste { at: 0, elements: vec![copied].into() }).is_err());
    }

    #[test]
    fn insert_and_delete_preserve_declared_block_index_targets() {
        let mut tag = test_tag();
        add_basic_elements(&mut tag, 3);
        set_test_indices(&mut tag, 0, 1, 2);

        apply_one_block_edit(&mut tag, "basic block", BlockEdit::Insert(1)).unwrap();
        assert_eq!(test_indices(&tag), [0, 2, 3]);

        // Removing the newly inserted element restores every old position.
        apply_one_block_edit(&mut tag, "basic block", BlockEdit::Delete(1)).unwrap();
        assert_eq!(test_indices(&tag), [0, 1, 2]);

        // A reference to the removed entry becomes <none>; later references
        // move down while earlier references remain unchanged.
        apply_one_block_edit(&mut tag, "basic block", BlockEdit::Delete(1)).unwrap();
        assert_eq!(test_indices(&tag), [0, -1, 1]);
    }

    fn set_test_flags(tag: &mut TagFile, mask: u32) {
        for name in ["byte block flags", "word block flags", "dword block flags"] {
            set(tag, name, &mask.to_string());
        }
    }

    fn test_flags(tag: &TagFile) -> [i128; 3] {
        let root = tag.root();
        ["byte block flags", "word block flags", "dword block flags"].map(|name| root.read_int_any(name).unwrap())
    }

    /// Bit `n` of a block-flags field is element `n`, so the bits follow the
    /// elements through every structural edit, as block indices do.
    #[test]
    fn block_flags_follow_their_elements() {
        let mut tag = test_tag();
        // Three, so the insert stays within the block's limit of 4.
        add_basic_elements(&mut tag, 3);
        let edit = |tag: &mut TagFile, edit| {
            apply_one_block_edit(tag, "basic block", edit).unwrap();
        };

        // Elements 0 and 2 set.
        set_test_flags(&mut tag, 0b0101);
        edit(&mut tag, BlockEdit::Insert(1));
        assert_eq!(test_flags(&tag), [0b1001; 3], "an insert shifts the later bits up");
        edit(&mut tag, BlockEdit::Delete(1));
        assert_eq!(test_flags(&tag), [0b0101; 3], "deleting the new element restores them");
        edit(&mut tag, BlockEdit::Delete(0));
        assert_eq!(test_flags(&tag), [0b0010; 3], "a deleted element's bit is cleared, later bits shift down");
        edit(&mut tag, BlockEdit::Duplicate(0));
        assert_eq!(test_flags(&tag), [0b0100; 3], "a duplicate is not flagged, later bits shift up");
        edit(&mut tag, BlockEdit::Reorder { order: vec![2, 0, 1] });
        assert_eq!(test_flags(&tag), [0b0001; 3], "a reorder carries each bit with its element");
        edit(&mut tag, BlockEdit::DeleteAll);
        assert_eq!(test_flags(&tag), [0; 3], "deleting every element clears every bit");
    }

    /// Bits past the block's end stand for no element: they stay put, and a
    /// bit pushed past the field's width is dropped rather than wrapped.
    ///
    /// `basic block` holds at most 4, and an edit refuses to grow it past
    /// that, so the oversized block is built and the insert made through the
    /// engine, then remapped as an Insert edit remaps.
    #[test]
    fn block_flags_past_the_block_or_the_width() {
        let mut tag = test_tag();
        let grow = |tag: &mut TagFile, insert_at: Option<usize>| {
            let mut root = tag.root_mut();
            let mut field = root.field_path_mut("basic block").unwrap();
            let mut block = field.as_block_mut().unwrap();
            match insert_at {
                Some(at) => block.insert_element(at).unwrap(),
                None => _ = block.add_element(),
            }
        };
        for _ in 0..8 {
            grow(&mut tag, None);
        }
        // Element 7 set, plus (where the field is wide enough) bit 9, which no
        // element has.
        set(&mut tag, "byte block flags", &(1 << 7).to_string());
        for name in ["word block flags", "dword block flags"] {
            set(&mut tag, name, &((1 << 7) | (1 << 9)).to_string());
        }
        grow(&mut tag, Some(0));
        remap_block_index_references(
            &mut tag,
            "basic block",
            &BlockElementRemap::inserted(8, 0, 1).excluding_new_elements(0..1),
            &Default::default(),
        )
        .unwrap();
        let [byte, word, dword] = test_flags(&tag);
        assert_eq!(byte, 0, "element 7 moved to bit 8, past an 8-bit field");
        assert_eq!(word, (1 << 8) | (1 << 9));
        assert_eq!(dword, (1 << 8) | (1 << 9));
    }

    #[test]
    fn duplicate_shifts_only_entries_after_the_copy_source() {
        let mut tag = test_tag();
        add_basic_elements(&mut tag, 3);
        set_test_indices(&mut tag, 0, 1, 2);

        apply_one_block_edit(&mut tag, "basic block", BlockEdit::Duplicate(1)).unwrap();
        assert_eq!(test_indices(&tag), [0, 1, 3]);
    }

    #[test]
    fn reordering_repairs_external_indices_of_every_integer_width() {
        let mut tag = test_tag();
        add_basic_elements(&mut tag, 3);
        set_test_indices(&mut tag, 0, 1, 2);

        apply_one_block_edit(&mut tag, "basic block", BlockEdit::Reorder { order: vec![1, 2, 0] }).unwrap();
        assert_eq!(test_indices(&tag), [2, 0, 1]);
    }

    #[test]
    fn nested_declared_reference_resolves_its_ancestor_target() {
        let mut tag = TagFile::new(definition("halo2_mcc/model.json")).unwrap();
        add_elements_at(&mut tag, "variants", 3);
        add_elements_at(&mut tag, "variants[0]/regions", 1);
        set(&mut tag, "variants[0]/regions[0]/parent variant", "2");

        apply_one_block_edit(&mut tag, "variants", BlockEdit::Insert(1)).unwrap();
        assert_eq!(
            tag.root().descend("variants[0]/regions[0]").and_then(|region| region.read_int_any("parent variant")),
            Some(3)
        );
    }

    #[test]
    fn classic_parent_node_reference_is_remapped() {
        let mut tag = TagFile::new(definition("haloce_mcc/model.json")).unwrap();
        add_elements_at(&mut tag, "nodes", 3);
        set(&mut tag, "nodes[0]/parent node index", "2");

        apply_one_block_edit(&mut tag, "nodes", BlockEdit::Insert(1)).unwrap();
        assert_eq!(tag.root().descend("nodes[0]").and_then(|node| node.read_int_any("parent node index")), Some(3));
    }
}
