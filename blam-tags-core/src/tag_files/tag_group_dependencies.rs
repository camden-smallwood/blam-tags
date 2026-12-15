//! Which tag references which: the tools' tag dependencies (reach-tool_faux
//! `tag_group_dependencies.h`, tool.exe's
//! `tag_files\tag_group_dependencies.cpp`), kept as two link sets,
//! `g_tag_child_to_parent_link_set` (0x159CF5208) and
//! `g_tag_parent_to_child_link_set` (0x159CF5218), so that a changed tag can
//! find the tags that use it.
//!
//! The tools fill the sets as tags load
//! (`tag_group_dependencies_register_dependency`, 0x140DB11C0) and pair tag
//! indices. [`TagDependencies`] is filled from what each tag's references
//! name ([`TagDependencies::of_tag`], a [`tag_field_visitor`] walk, or a loose
//! tag's `want` stream), and names a referencing tag by the caller's key for
//! it and a referenced one by group and path, so it holds tags that are not
//! loaded.
//!
//! [`tag_field_visitor`]: crate::tag_files::tag_field_visitor

use std::collections::BTreeMap;
use std::ops::ControlFlow;

use crate::tag_files::tag_field_visitor::{FieldSegment, visit_fields};
use crate::{TagFieldData, TagStruct};

/// One tag a tag references: its group and its path as the reference spells
/// it (NUL and surrounding whitespace stripped).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TagDependency {
    pub group_tag: u32,
    pub rel_path: String,
}

/// The key a referenced tag is filed under: its group, then its path in
/// lower case ([`normalize_tag_dependency_path`]). Tag paths ignore case,
/// and references spell them in any.
pub fn tag_dependency_key(group_tag: u32, rel_path: &str) -> String {
    format!("{group_tag:08x}\t{}", normalize_tag_dependency_path(rel_path))
}

/// A referenced tag's path as dependencies compare it: lower case.
pub fn normalize_tag_dependency_path(rel_path: &str) -> String {
    rel_path.to_ascii_lowercase()
}

/// Both link sets over a set of tags.
///
/// A referencing tag is named by the caller's key for it (the "parent"); a
/// referenced one by [`tag_dependency_key`] (the "child"). A tag recorded
/// with no references is distinct from a tag not recorded.
#[derive(Clone, Debug, Default)]
pub struct TagDependencies {
    /// `g_tag_parent_to_child_link_set`: each tag's references, sorted by
    /// key, one per referenced tag.
    parent_to_child: BTreeMap<String, Vec<TagDependency>>,
    /// `g_tag_child_to_parent_link_set`: each referenced tag's referrers,
    /// sorted.
    child_to_parent: BTreeMap<String, Vec<String>>,
}

impl TagDependencies {
    /// Every set reference under `root` (a tag's root struct, or any struct
    /// in it), in field order, duplicates kept.
    pub fn of_tag(root: TagStruct<'_>) -> Vec<TagDependency> {
        let mut refs = Vec::new();
        visit_tag_references(root, None, &mut |_, group_tag, rel_path| {
            refs.push(TagDependency { group_tag, rel_path });
        });
        refs
    }

    /// Records `tag_key`'s references as `deps`, replacing what it had
    /// (`tag_group_dependencies_register_dependency` for each).
    pub fn set_tag_dependencies<I>(&mut self, tag_key: String, deps: I)
    where
        I: IntoIterator<Item = TagDependency>,
    {
        self.clear_tag(&tag_key);
        let mut deps = deps.into_iter().collect::<Vec<_>>();
        // Each key built once, not twice per comparison.
        deps.sort_by_cached_key(|dep| tag_dependency_key(dep.group_tag, &dep.rel_path));
        deps.dedup_by(|a, b| {
            a.group_tag == b.group_tag && a.rel_path.eq_ignore_ascii_case(&b.rel_path)
        });
        for dep in &deps {
            let key = tag_dependency_key(dep.group_tag, &dep.rel_path);
            let tags = self.child_to_parent.entry(key).or_default();
            // Kept sorted by inserting in place: a shared target (globals, a
            // common shader) has thousands of dependents, and a push plus a
            // whole sort for each one was quadratic over an index load.
            if let Err(at) = tags.binary_search(&tag_key) {
                tags.insert(at, tag_key.clone());
            }
        }
        self.parent_to_child.insert(tag_key, deps);
    }

    /// Forgets `tag_key` and its references
    /// (`tag_group_dependencies_register_tag_unload`, 0x140DB1250).
    pub fn clear_tag(&mut self, tag_key: &str) {
        let Some(deps) = self.parent_to_child.remove(tag_key) else {
            return;
        };
        for dep in deps {
            let key = tag_dependency_key(dep.group_tag, &dep.rel_path);
            if let Some(tags) = self.child_to_parent.get_mut(&key) {
                tags.retain(|existing| existing != tag_key);
                if tags.is_empty() {
                    self.child_to_parent.remove(&key);
                }
            }
        }
    }

    /// The tags that reference `group_tag` `rel_path`, sorted.
    pub fn dependents_for(&self, group_tag: u32, rel_path: &str) -> &[String] {
        self.child_to_parent
            .get(&tag_dependency_key(group_tag, rel_path))
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// The dependencies a tag declares (what it references).
    pub fn dependencies_of(&self, tag_key: &str) -> &[TagDependency] {
        self.parent_to_child.get(tag_key).map(Vec::as_slice).unwrap_or(&[])
    }

    /// An indexed tag with no references is distinct from a tag not read yet.
    pub fn contains_tag(&self, tag_key: &str) -> bool {
        self.parent_to_child.contains_key(tag_key)
    }

    /// Every recorded tag and its references, by key, sorted.
    pub fn tags(&self) -> impl Iterator<Item = (&str, &[TagDependency])> {
        self.parent_to_child.iter().map(|(key, deps)| (key.as_str(), deps.as_slice()))
    }

    /// Every recorded tag's key, sorted.
    pub fn tag_keys(&self) -> impl Iterator<Item = &str> {
        self.parent_to_child.keys().map(String::as_str)
    }

    /// How many tags are recorded.
    pub fn len(&self) -> usize {
        self.parent_to_child.len()
    }

    pub fn is_empty(&self) -> bool {
        self.parent_to_child.is_empty()
    }
}

/// Every set reference under `tag_struct`: `visit` gets its field path below
/// `path_prefix` when one is given, its group and its path (NUL and
/// surrounding whitespace stripped; empty and `none` paths are skipped).
/// Without a prefix no path is built: indexing every tag has no use for
/// them, and building one per visited field dominated the cost.
pub fn visit_tag_references(
    tag_struct: TagStruct<'_>,
    path_prefix: Option<&str>,
    visit: &mut impl FnMut(Option<String>, u32, String),
) {
    let mut path = path_prefix.map(str::to_owned);
    let _ = visit_fields(tag_struct, path.as_mut().map(|path| (path, FieldSegment::Positional)), &mut |field, field_path| {
        if let Some(TagFieldData::TagReference(reference)) = field.value()
            && let Some((group_tag, rel_path)) = reference.group_tag_and_name
        {
            let rel_path = rel_path.replace('\u{0}', "").trim().to_owned();
            if !rel_path.is_empty() && !rel_path.eq_ignore_ascii_case("none") {
                visit(field_path.map(str::to_owned), group_tag, rel_path);
            }
        }
        ControlFlow::Continue(())
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dep(group: [u8; 4], rel_path: &str) -> TagDependency {
        TagDependency { group_tag: u32::from_be_bytes(group), rel_path: rel_path.to_owned() }
    }

    /// Both sets agree: a reference spelled twice in different case is one
    /// link, a referrer is listed once and sorted, and replacing or clearing a
    /// tag's references takes it out of every referenced tag's list.
    #[test]
    fn both_link_sets_follow_each_change() {
        let mut deps = TagDependencies::default();
        deps.set_tag_dependencies("b".into(), [dep(*b"bitm", r"objects\Tex"), dep(*b"bitm", r"objects\tex")]);
        deps.set_tag_dependencies("a".into(), [dep(*b"bitm", r"objects\tex"), dep(*b"shad", r"a\s")]);
        deps.set_tag_dependencies("empty".into(), []);
        assert_eq!(deps.dependencies_of("b").len(), 1, "one link for two spellings");
        assert_eq!(deps.dependents_for(u32::from_be_bytes(*b"bitm"), r"OBJECTS\TEX"), ["a", "b"]);
        assert!(deps.contains_tag("empty") && deps.dependencies_of("empty").is_empty());
        assert!(!deps.contains_tag("missing"));
        assert_eq!(deps.len(), 3);

        deps.set_tag_dependencies("a".into(), [dep(*b"shad", r"a\s")]);
        assert_eq!(deps.dependents_for(u32::from_be_bytes(*b"bitm"), r"objects\tex"), ["b"]);
        deps.clear_tag("b");
        assert!(deps.dependents_for(u32::from_be_bytes(*b"bitm"), r"objects\tex").is_empty());
        assert_eq!(deps.tag_keys().collect::<Vec<_>>(), ["a", "empty"]);
    }

    #[test]
    fn a_dependency_key_ignores_letter_case() {
        assert_eq!(tag_dependency_key(0x6269746d, r"Objects\Tex"), "6269746d\tobjects\\tex");
    }
}
