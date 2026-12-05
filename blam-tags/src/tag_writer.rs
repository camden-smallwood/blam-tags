//! Helpers the JMS / ASS importers share for filling in a tag built from a
//! schema. Crate-private: each importer surfaces failures through its own
//! error type, which converts from [`MissingField`].

use crate::api::{TagBlockMut, TagStructMut};
use crate::fields::{StringIdData, TagFieldData};

/// A field or block the schema was expected to have and didn't.
pub(crate) struct MissingField(pub String);

/// Run `f` on the block at `path` under `root`.
///
/// `field_path_mut` borrows the struct and `as_block_mut` borrows the field,
/// so the block cannot outlive either — it has to be used in place rather than
/// returned.
pub(crate) fn with_block<T, E: From<MissingField>>(
    root: &mut TagStructMut<'_>,
    path: &str,
    f: impl FnOnce(&mut TagBlockMut<'_>) -> Result<T, E>,
) -> Result<T, E> {
    let mut field = root.field_path_mut(path).ok_or_else(|| MissingField(path.into()))?;
    let mut block = field
        .as_block_mut()
        .ok_or_else(|| MissingField(format!("{path} (not a block)")))?;
    f(&mut block)
}

/// Set a field, ignoring its absence — for fields that differ between schema
/// revisions or carry shipped typos. Returns whether it was set.
pub(crate) fn try_set(element: &mut TagStructMut<'_>, field: &str, value: TagFieldData) -> bool {
    match element.field_mut(field) {
        Some(mut f) => f.set(value).is_ok(),
        None => false,
    }
}

/// The schema's element limit for the block at `path`, or `None` when the
/// tag has no such block. `add_element` does not enforce it, so a writer
/// checks before it fills a block past what the game allows.
pub(crate) fn block_limit(tag: &crate::TagFile, path: &str) -> Option<usize> {
    let root = tag.root();
    let field = root.field_path(path)?;
    Some(field.as_block()?.definition().max_count() as usize)
}

/// Set an index-buffer start or count, a value up to 65,535, at whatever
/// width the schema gives the field. Halo 3's are shorts, which carry the
/// value's bits (read back unsigned); Reach and Halo 4 widened them to longs,
/// where a short's bit pattern would sign-extend into a negative start. The
/// long goes in when it fits the field, the short's bits otherwise.
pub(crate) fn try_set_index_run(element: &mut TagStructMut<'_>, field: &str, value: usize) -> bool {
    try_set(element, field, TagFieldData::LongInteger(value as i32))
        || try_set(element, field, TagFieldData::ShortInteger(value as i16))
}

/// Set a field the output cannot do without, failing when the schema lacks
/// it or refuses the value, rather than leaving the element zeroed.
pub(crate) fn set_required(
    element: &mut TagStructMut<'_>,
    field: &str,
    value: TagFieldData,
) -> Result<(), MissingField> {
    let mut f = element.field_mut(field).ok_or_else(|| MissingField(field.into()))?;
    f.set(value).map_err(|_| MissingField(format!("{field} (does not take this value)")))
}

pub(crate) fn string_id(value: &str) -> TagFieldData {
    TagFieldData::StringId(StringIdData { string: value.to_owned() })
}

/// A JMS node list's parent indices as the tag's tree links: each node's first
/// child and next sibling (`-1` for none), the lowest-numbered child at the
/// head of each list. Both have at least one entry.
///
/// A parent must come before its child. A node naming itself or a later node
/// is linked as a root, as the JMS world-transform walk already treats it:
/// linking it would let a user's file put a cycle in the tag's tree, which
/// anything walking first-child/next-sibling would follow forever.
pub(crate) fn node_links(parents: &[i16]) -> (Vec<i16>, Vec<i16>) {
    let n = parents.len();
    let mut first_child = vec![-1i16; n.max(1)];
    let mut sibling = vec![-1i16; n.max(1)];
    // Backwards, so the lowest-numbered child ends up at the list head.
    for i in (0..n).rev() {
        let Ok(p) = usize::try_from(parents[i]) else { continue };
        let Ok(child) = i16::try_from(i) else { continue };
        if p < i {
            sibling[i] = first_child[p];
            first_child[p] = child;
        }
    }
    (first_child, sibling)
}

#[cfg(test)]
mod tests {
    use super::node_links;

    /// Self-parented and forward-parented nodes become roots, so the links
    /// stay a tree; ordinary parents still link lowest child first.
    #[test]
    fn a_node_parented_to_itself_or_a_later_node_is_linked_as_a_root() {
        // Node 1 names a later node, node 3 itself; 2 and 4 are children of 0.
        let (first_child, sibling) = node_links(&[-1, 4, 0, 3, 0]);
        assert_eq!(first_child, vec![2, -1, -1, -1, -1]);
        assert_eq!(sibling, vec![-1, -1, 4, -1, -1]);
    }
}
