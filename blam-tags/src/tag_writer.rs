//! Helpers the JMS / ASS importers share for filling in a tag built from a
//! schema. Crate-private: each importer surfaces failures through its own
//! error type, which converts from [`MissingField`].

use crate::tag_files::tag_groups::{TagBlockMut, TagStructMut};
use crate::tag_files::tag_fields::{StringIdData, TagFieldData};

/// A field or block the schema was expected to have and didn't.
pub(crate) struct MissingField(pub String);

/// The most regions a model's region table holds (render and collision
/// models alike); more is refused rather than written.
pub(crate) const MAX_REGIONS: usize = 16;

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

/// Point an enum field at the option named `option`, at whatever width the
/// schema gives the enum. By name, because the option list is the schema's
/// and its order differs between games. Returns whether it was set: `false`
/// when the field, or that option, is absent.
pub(crate) fn try_set_option(element: &mut TagStructMut<'_>, field: &str, option: &str) -> bool {
    let value = {
        let read = element.as_ref();
        let Some(found) = read.field(field) else { return false };
        let Some(index) = found.option_index(option) else { return false };
        match found.value() {
            Some(TagFieldData::CharEnum { .. }) => {
                i8::try_from(index).ok().map(|value| TagFieldData::CharEnum { value, name: None })
            }
            Some(TagFieldData::ShortEnum { .. }) => {
                i16::try_from(index).ok().map(|value| TagFieldData::ShortEnum { value, name: None })
            }
            Some(TagFieldData::LongEnum { .. }) => {
                i32::try_from(index).ok().map(|value| TagFieldData::LongEnum { value, name: None })
            }
            _ => None,
        }
    };
    value.is_some_and(|value| try_set(element, field, value))
}

/// Turn on the named bits of a flags field, leaving the others as they are.
/// Returns whether every one was found and set.
pub(crate) fn try_set_flags(element: &mut TagStructMut<'_>, field: &str, flags: &[&str]) -> bool {
    let Some(mut found) = element.field_mut(field) else { return false };
    let mut all = true;
    for name in flags {
        all &= found.flag_mut(name).is_some_and(|mut flag| flag.set(true).is_ok());
    }
    all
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

/// One region's name and its permutations, each permutation's name with
/// its items, as [`group_by_region_permutation`] returns them.
pub(crate) type RegionGroup<T> = (String, Vec<(String, Vec<T>)>);

/// Items grouped by region and then permutation, each list in first-use
/// order: the order the importers write `regions` and their `permutations`
/// in, so a position here is the index the tag gives it.
pub(crate) fn group_by_region_permutation<T>(
    items: impl IntoIterator<Item = (String, String, T)>,
) -> Vec<RegionGroup<T>> {
    let mut regions: Vec<RegionGroup<T>> = Vec::new();
    for (region, permutation, item) in items {
        let at = match regions.iter().position(|(name, _)| *name == region) {
            Some(at) => at,
            None => {
                regions.push((region, Vec::new()));
                regions.len() - 1
            }
        };
        let permutations = &mut regions[at].1;
        match permutations.iter_mut().find(|(name, _)| *name == permutation) {
            Some((_, list)) => list.push(item),
            None => permutations.push((permutation, vec![item])),
        }
    }
    regions
}

/// Whether [`node_links`] links a node graph's roots to each other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RootLinks {
    /// A root's next sibling is NONE, as gen3 tool's node graph has it: H3
    /// tool's `find_root_node` (`sub_1401901F0`) refuses a root with a
    /// sibling. The importers refuse a second root
    /// ([`crate::jms::single_root`]) before linking.
    Unlinked,
    /// Roots are chained as siblings, lowest first: what the Halo CE 8197
    /// JMS writer has always written. CE MCC tool copies the links as given
    /// and its multi-root rule is not settled, so this stays as it was.
    Chained,
}

/// A JMS node list's parent indices as the tag's tree links: each node's first
/// child and next sibling (`-1` for none), the lowest-numbered child at the
/// head of each list, and roots linked as `roots` says. Both have at least
/// one entry.
///
/// A parent must come before its child. A node naming itself or a later node
/// is linked as a root, as the JMS world-transform walk already treats it:
/// linking it would let a user's file put a cycle in the tag's tree, which
/// anything walking first-child/next-sibling would follow forever.
pub(crate) fn node_links(parents: &[i16], roots: RootLinks) -> (Vec<i16>, Vec<i16>) {
    let n = parents.len();
    let mut first_child = vec![-1i16; n.max(1)];
    let mut sibling = vec![-1i16; n.max(1)];
    let mut first_root = -1i16;
    // Backwards, so the lowest-numbered child ends up at the list head.
    for i in (0..n).rev() {
        let Ok(child) = i16::try_from(i) else { continue };
        match usize::try_from(parents[i]) {
            Ok(p) if p < i => {
                sibling[i] = first_child[p];
                first_child[p] = child;
            }
            _ if roots == RootLinks::Chained => {
                sibling[i] = first_root;
                first_root = child;
            }
            _ => {}
        }
    }
    (first_child, sibling)
}

/// Fill a render or collision model `nodes` element from JMS node `index`:
/// its lowercased name (the model binds render, collision and physics nodes
/// by string_id) and its parent, first-child and next-sibling links from
/// [`node_links`] with [`RootLinks::Unlinked`]. Fields the schema lacks are skipped.
pub(crate) fn set_model_node_links(
    element: &mut TagStructMut<'_>,
    node: &crate::jms::JmsNode,
    index: usize,
    first_child: &[i16],
    sibling: &[i16],
) {
    try_set(element, "name", string_id(&node.name.to_ascii_lowercase()));
    try_set(element, "parent node", TagFieldData::ShortBlockIndex(node.parent));
    try_set(element, "first child node", TagFieldData::ShortBlockIndex(first_child[index]));
    try_set(element, "next sibling node", TagFieldData::ShortBlockIndex(sibling[index]));
}

#[cfg(test)]
mod tests {
    use super::{group_by_region_permutation, node_links, try_set_flags, try_set_option, RootLinks};
    use crate::tag_files::tag_fields::TagFieldData;

    /// Enum options and flag bits are written by name, and a name the
    /// schema lacks writes nothing.
    #[test]
    fn options_and_flags_are_written_by_name() {
        let mut tag = crate::tag_files::single_tag_file::TagFile::new(crate::test_kits::definition("halo3_mcc/render_model.json")).unwrap();
        {
            let mut root = tag.root_mut();
            let mut meshes = root.field_path_mut("render geometry/meshes").unwrap();
            let mut meshes = meshes.as_block_mut().unwrap();
            let m = meshes.add_element();
            let mut mesh = meshes.element_mut(m).unwrap();
            assert!(try_set_option(&mut mesh, "index buffer type", "triangle strip"));
            assert!(try_set_option(&mut mesh, "vertex type", "skinned"));
            assert!(!try_set_option(&mut mesh, "vertex type", "no such option"));
            assert!(matches!(
                mesh.as_ref().field("index buffer type").and_then(|f| f.value()),
                Some(TagFieldData::CharEnum { value: 5, .. })
            ));
            assert_eq!(mesh.as_ref().read_enum_name("vertex type").as_deref(), Some("skinned"));
        }
        let mut root = tag.root_mut();
        let mut info = root.field_path_mut("render geometry/compression info").unwrap();
        let mut info = info.as_block_mut().unwrap();
        let i = info.add_element();
        let mut el = info.element_mut(i).unwrap();
        assert!(try_set_flags(&mut el, "compression flags", &["compressed position", "compressed texcoord"]));
        assert!(!try_set_flags(&mut el, "compression flags", &["no such flag"]));
        assert!(matches!(
            el.as_ref().field("compression flags").and_then(|f| f.value()),
            Some(TagFieldData::WordFlags { value: 3, .. })
        ));
    }

    /// Self-parented and forward-parented nodes become roots, so the links
    /// stay a tree; ordinary parents still link lowest child first.
    #[test]
    fn a_node_parented_to_itself_or_a_later_node_is_linked_as_a_root() {
        // Node 1 names a later node, node 3 itself; 2 and 4 are children of 0.
        let (first_child, sibling) = node_links(&[-1, 4, 0, 3, 0], RootLinks::Unlinked);
        assert_eq!(first_child, vec![2, -1, -1, -1, -1]);
        assert_eq!(sibling, vec![-1, -1, 4, -1, -1]);
    }

    /// Regions and permutations come out in first-use order, each item under
    /// the pair it names.
    #[test]
    fn items_group_by_region_then_permutation_in_first_use_order() {
        let s = |x: &str| x.to_owned();
        let grouped = group_by_region_permutation([
            (s("body"), s("base"), 0),
            (s("head"), s("base"), 1),
            (s("body"), s("damaged"), 2),
            (s("body"), s("base"), 3),
        ]);
        assert_eq!(
            grouped,
            vec![
                (s("body"), vec![(s("base"), vec![0, 3]), (s("damaged"), vec![2])]),
                (s("head"), vec![(s("base"), vec![1])]),
            ]
        );
    }

    /// Chained roots link lowest first, as the CE 8197 writer always has;
    /// unlinked roots have no sibling.
    #[test]
    fn chained_roots_link_lowest_first() {
        let (first_child, sibling) = node_links(&[-1, 0, -1, 2], RootLinks::Chained);
        assert_eq!(first_child, vec![1, -1, 3, -1]);
        assert_eq!(sibling, vec![2, -1, -1, -1]);
        let (_, sibling) = node_links(&[-1, 0, -1, 2], RootLinks::Unlinked);
        assert_eq!(sibling, vec![-1, -1, -1, -1]);
    }

}
