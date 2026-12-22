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
//! A kit has a hundred thousand tags and a million references among them, so
//! each name is kept once and the links are numbers: what a caller gets back
//! ([`DependentTags`], [`TagDependencyList`]) looks the names up as it goes.
//!
//! [`tag_field_visitor`]: crate::tag_files::tag_field_visitor

use std::cmp::Ordering;
use std::collections::HashMap;
use std::ops::ControlFlow;
use std::sync::Arc;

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

/// How two paths compare without their letter case: as their lower-case
/// forms ([`normalize_tag_dependency_path`]) would, without making them.
fn compare_paths(a: &str, b: &str) -> Ordering {
    let lower_a = a.bytes().map(|byte| byte.to_ascii_lowercase());
    let lower_b = b.bytes().map(|byte| byte.to_ascii_lowercase());
    lower_a.cmp(lower_b)
}

/// A recorded tag: its key, and the numbers of the tags it references,
/// sorted by what they name, each once.
#[derive(Clone, Debug, Default)]
struct RecordedTag {
    key: Arc<str>,
    references: Vec<u32>,
}

impl RecordedTag {
    fn key(&self) -> &str {
        &self.key
    }
}

/// A referenced tag: its group, its path as the first reference to it spells
/// it, and the numbers of the tags that reference it, sorted by key.
#[derive(Clone, Debug, Default)]
struct ReferencedTag {
    group_tag: u32,
    rel_path: Arc<str>,
    dependents: Vec<u32>,
}

impl ReferencedTag {
    /// How this one sorts against `rel_path` of `group_tag`: as
    /// [`tag_dependency_key`]s do.
    fn compare(&self, group_tag: u32, rel_path: &str) -> Ordering {
        self.group_tag.cmp(&group_tag).then_with(|| compare_paths(&self.rel_path, rel_path))
    }
}

/// Both link sets over a set of tags: one table of keys, one of targets, and
/// links as numbers in both directions.
///
/// A referencing tag is named by the caller's key for it (the "parent"); a
/// referenced one by its group and path, compared as [`tag_dependency_key`]
/// does (the "child"). A tag recorded with no references is distinct from a
/// tag not recorded.
///
/// A number is a place in its table and stays as long as the tag is recorded
/// or referenced; then it is given to the next one. Every list is sorted by
/// name, never by number, so nothing a caller sees depends on the order the
/// tags were recorded in.
#[derive(Clone, Debug, Default)]
pub struct TagDependencies {
    tags: Vec<RecordedTag>,
    /// The numbers in use, sorted by key.
    tag_order: Vec<u32>,
    free_tags: Vec<u32>,
    targets: Vec<ReferencedTag>,
    /// The numbers in use, sorted by group and path.
    target_order: Vec<u32>,
    free_targets: Vec<u32>,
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
        let mut references = Vec::new();
        for dep in deps {
            let target = match self.find_target(dep.group_tag, &dep.rel_path) {
                Ok(at) => self.target_order[at],
                Err(at) => {
                    let target = self.add_target(dep);
                    self.target_order.insert(at, target);
                    target
                }
            };
            references.push(target);
        }
        let targets = &self.targets;
        references.sort_by(|&a, &b| {
            let b = &targets[b as usize];
            targets[a as usize].compare(b.group_tag, &b.rel_path)
        });
        references.dedup();

        let tag = self.add_tag(tag_key);
        // Kept sorted by inserting in place: a shared target (globals, a
        // common shader) has thousands of dependents.
        let tags = &self.tags;
        let key = tags[tag as usize].key();
        for &target in &references {
            let dependents = &mut self.targets[target as usize].dependents;
            if let Err(at) = dependents.binary_search_by(|&other| tags[other as usize].key().cmp(key)) {
                dependents.insert(at, tag);
            }
        }
        if let Err(at) = self.tag_order.binary_search_by(|&other| tags[other as usize].key().cmp(key)) {
            self.tag_order.insert(at, tag);
        }
        self.tags[tag as usize].references = references;
    }

    /// Many at once: each link list is sorted once. For a build, a refresh, a
    /// folder move. A key given twice keeps the last.
    pub fn set_many(&mut self, tags: impl IntoIterator<Item = (String, Vec<TagDependency>)>) {
        let mut given: Vec<(String, Vec<TagDependency>)> = tags.into_iter().collect();
        given.sort_by(|(a, _), (b, _)| a.cmp(b));
        // The later of two equal keys comes first in the reversed list, and
        // the first of a run is what `dedup` keeps.
        given.reverse();
        given.dedup_by(|a, b| a.0 == b.0);
        given.reverse();
        if given.is_empty() {
            return;
        }

        // The numbers of the tags given: a recorded one keeps its own.
        let mut numbers = Vec::with_capacity(given.len());
        let mut added = Vec::new();
        // The targets whose list of dependents changes.
        let mut touched: Vec<u32> = Vec::new();
        let mut links = Vec::with_capacity(given.len());
        for (key, deps) in given {
            let tag = match self.find_tag(&key) {
                Some(at) => {
                    let tag = self.tag_order[at];
                    touched.append(&mut self.tags[tag as usize].references);
                    tag
                }
                None => {
                    let tag = self.add_tag(key);
                    added.push(tag);
                    tag
                }
            };
            numbers.push(tag);
            links.push(deps);
        }
        let mut replaced = vec![false; self.tags.len()];
        for &tag in &numbers {
            replaced[tag as usize] = true;
        }
        touched.sort_unstable();
        touched.dedup();
        for &target in &touched {
            self.targets[target as usize].dependents.retain(|&tag| !replaced[tag as usize]);
        }
        let tag_table = &self.tags;
        self.tag_order.append(&mut added);
        self.tag_order.sort_by(|&a, &b| tag_table[a as usize].key().cmp(tag_table[b as usize].key()));

        // What each reference names. The ordered list is only searched for the
        // targets that were there before; the new ones are put in it at the
        // end, all at once.
        let mut seen: HashMap<(u32, String), u32> = HashMap::new();
        let mut added = Vec::new();
        for (&tag, deps) in numbers.iter().zip(links) {
            let mut references = Vec::with_capacity(deps.len());
            for dep in deps {
                let name = (dep.group_tag, normalize_tag_dependency_path(&dep.rel_path));
                let target = match seen.get(&name) {
                    Some(&target) => target,
                    None => {
                        let target = match self.find_target(dep.group_tag, &dep.rel_path) {
                            Ok(at) => self.target_order[at],
                            Err(_) => {
                                let target = self.add_target(dep);
                                added.push(target);
                                target
                            }
                        };
                        seen.insert(name, target);
                        target
                    }
                };
                references.push(target);
            }
            self.tags[tag as usize].references = references;
        }
        touched.extend(seen.into_values());
        touched.sort_unstable();
        touched.dedup();
        let target_table = &self.targets;
        self.target_order.append(&mut added);
        self.target_order.sort_by(|&a, &b| {
            let b = &target_table[b as usize];
            target_table[a as usize].compare(b.group_tag, &b.rel_path)
        });

        // The lists, sorted by where the tables have the names.
        let target_rank = ranks(&self.target_order, self.targets.len());
        for &tag in &numbers {
            let references = &mut self.tags[tag as usize].references;
            references.sort_unstable_by_key(|&target| target_rank[target as usize]);
            references.dedup();
            references.shrink_to_fit();
            for &target in references.iter() {
                self.targets[target as usize].dependents.push(tag);
            }
        }
        let tag_rank = ranks(&self.tag_order, self.tags.len());
        for &target in &touched {
            let dependents = &mut self.targets[target as usize].dependents;
            dependents.sort_unstable_by_key(|&tag| tag_rank[tag as usize]);
            dependents.shrink_to_fit();
        }

        // Targets nothing references any more.
        touched.retain(|&target| self.targets[target as usize].dependents.is_empty());
        if !touched.is_empty() {
            let targets = &self.targets;
            self.target_order.retain(|&target| !targets[target as usize].dependents.is_empty());
            for target in touched {
                self.targets[target as usize] = ReferencedTag::default();
                self.free_targets.push(target);
            }
        }
    }

    /// Forgets `tag_key` and its references
    /// (`tag_group_dependencies_register_tag_unload`, 0x140DB1250).
    pub fn clear_tag(&mut self, tag_key: &str) {
        let Some(at) = self.find_tag(tag_key) else {
            return;
        };
        let tag = self.tag_order[at];
        for target in std::mem::take(&mut self.tags[tag as usize].references) {
            let tags = &self.tags;
            let dependents = &mut self.targets[target as usize].dependents;
            if let Ok(at) = dependents.binary_search_by(|&other| tags[other as usize].key().cmp(tag_key)) {
                dependents.remove(at);
            }
            if dependents.is_empty() {
                self.remove_target(target);
            }
        }
        // Only now: the lists are searched by the keys of the tags in them.
        self.tag_order.remove(at);
        self.tags[tag as usize] = RecordedTag::default();
        self.free_tags.push(tag);
    }

    /// The tags that reference `group_tag` `rel_path`, sorted.
    pub fn dependents_for(&self, group_tag: u32, rel_path: &str) -> DependentTags<'_> {
        let numbers = match self.find_target(group_tag, rel_path) {
            Ok(at) => self.targets[self.target_order[at] as usize].dependents.as_slice(),
            Err(_) => &[],
        };
        DependentTags { tags: &self.tags, numbers }
    }

    /// The dependencies a tag declares (what it references), sorted by group
    /// and path, one per referenced tag.
    pub fn dependencies_of(&self, tag_key: &str) -> TagDependencyList<'_> {
        let numbers = match self.find_tag(tag_key) {
            Some(at) => self.tags[self.tag_order[at] as usize].references.as_slice(),
            None => &[],
        };
        TagDependencyList { targets: &self.targets, numbers }
    }

    /// An indexed tag with no references is distinct from a tag not read yet.
    pub fn contains_tag(&self, tag_key: &str) -> bool {
        self.find_tag(tag_key).is_some()
    }

    /// Every recorded tag and its references, by key, sorted.
    pub fn tags(&self) -> impl Iterator<Item = (&str, TagDependencyList<'_>)> {
        self.tag_order.iter().map(move |&tag| {
            let tag = &self.tags[tag as usize];
            (tag.key(), TagDependencyList { targets: &self.targets, numbers: &tag.references })
        })
    }

    /// Every recorded tag's key, sorted.
    pub fn tag_keys(&self) -> impl Iterator<Item = &str> {
        self.tag_order.iter().map(move |&tag| self.tags[tag as usize].key())
    }

    /// How many tags are recorded.
    pub fn len(&self) -> usize {
        self.tag_order.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tag_order.is_empty()
    }

    /// The memory the tables, their names and the links hold.
    pub fn heap_bytes(&self) -> usize {
        // The two counts in front of what an `Arc` holds.
        const SHARED: usize = 2 * size_of::<usize>();
        let numbers = self.tag_order.capacity()
            + self.free_tags.capacity()
            + self.target_order.capacity()
            + self.free_targets.capacity()
            + self.tags.iter().map(|tag| tag.references.capacity()).sum::<usize>()
            + self.targets.iter().map(|target| target.dependents.capacity()).sum::<usize>();
        numbers * size_of::<u32>()
            + self.tags.capacity() * size_of::<RecordedTag>()
            + self.targets.capacity() * size_of::<ReferencedTag>()
            + self.tags.iter().map(|tag| tag.key.len() + SHARED).sum::<usize>()
            + self.targets.iter().map(|target| target.rel_path.len() + SHARED).sum::<usize>()
    }

    /// Where `key` is in `tag_order`.
    fn find_tag(&self, key: &str) -> Option<usize> {
        self.tag_order.binary_search_by(|&tag| self.tags[tag as usize].key().cmp(key)).ok()
    }

    /// Where the target is in `target_order`, or where it belongs.
    fn find_target(&self, group_tag: u32, rel_path: &str) -> Result<usize, usize> {
        self.target_order.binary_search_by(|&target| self.targets[target as usize].compare(group_tag, rel_path))
    }

    /// A number for the tag `key`, which is not recorded; the caller puts it
    /// in the order.
    fn add_tag(&mut self, key: String) -> u32 {
        let tag = RecordedTag { key: key.into(), references: Vec::new() };
        put(&mut self.tags, &mut self.free_tags, tag)
    }

    /// A number for the target `dep` names, which has none; the caller puts it
    /// in the order.
    fn add_target(&mut self, dep: TagDependency) -> u32 {
        let target = ReferencedTag { group_tag: dep.group_tag, rel_path: dep.rel_path.into(), dependents: Vec::new() };
        put(&mut self.targets, &mut self.free_targets, target)
    }

    /// Takes out a target nothing references any more.
    fn remove_target(&mut self, target: u32) {
        let ReferencedTag { group_tag, rel_path, .. } = &self.targets[target as usize];
        if let Ok(at) = self.find_target(*group_tag, rel_path) {
            self.target_order.remove(at);
        }
        self.targets[target as usize] = ReferencedTag::default();
        self.free_targets.push(target);
    }
}

/// Puts `item` in `table` at a free number, or at its end.
fn put<T>(table: &mut Vec<T>, free: &mut Vec<u32>, item: T) -> u32 {
    if let Some(number) = free.pop() {
        table[number as usize] = item;
        return number;
    }
    table.push(item);
    (table.len() - 1) as u32
}

/// Each number's place in `order`, for a table of `len`.
fn ranks(order: &[u32], len: usize) -> Vec<u32> {
    let mut ranks = vec![0; len];
    for (rank, &number) in order.iter().enumerate() {
        ranks[number as usize] = rank as u32;
    }
    ranks
}

/// The tags that reference one tag ([`TagDependencies::dependents_for`]), as
/// the keys they are recorded under, sorted.
#[derive(Clone, Copy)]
pub struct DependentTags<'a> {
    tags: &'a [RecordedTag],
    numbers: &'a [u32],
}

impl<'a> DependentTags<'a> {
    pub fn len(self) -> usize {
        self.numbers.len()
    }

    pub fn is_empty(self) -> bool {
        self.numbers.is_empty()
    }

    pub fn get(self, at: usize) -> Option<&'a str> {
        self.numbers.get(at).map(|&tag| self.tags[tag as usize].key())
    }

    pub fn iter(self) -> impl Iterator<Item = &'a str> {
        self.into_iter()
    }

    pub fn to_vec(self) -> Vec<String> {
        self.into_iter().map(str::to_owned).collect()
    }
}

impl<'a> IntoIterator for DependentTags<'a> {
    type Item = &'a str;
    type IntoIter = DependentTagsIter<'a>;

    fn into_iter(self) -> DependentTagsIter<'a> {
        DependentTagsIter { tags: self.tags, numbers: self.numbers.iter() }
    }
}

/// The keys of [`DependentTags`], one after the other.
#[derive(Clone)]
pub struct DependentTagsIter<'a> {
    tags: &'a [RecordedTag],
    numbers: std::slice::Iter<'a, u32>,
}

impl<'a> Iterator for DependentTagsIter<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<&'a str> {
        self.numbers.next().map(|&tag| self.tags[tag as usize].key())
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.numbers.size_hint()
    }
}

impl ExactSizeIterator for DependentTagsIter<'_> {}

/// What one tag references ([`TagDependencies::dependencies_of`]), sorted by
/// group and path, one per referenced tag.
#[derive(Clone, Copy)]
pub struct TagDependencyList<'a> {
    targets: &'a [ReferencedTag],
    numbers: &'a [u32],
}

/// A [`TagDependency`] that borrows its path from the table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TagDependencyRef<'a> {
    pub group_tag: u32,
    pub rel_path: &'a str,
}

impl<'a> TagDependencyList<'a> {
    pub fn len(self) -> usize {
        self.numbers.len()
    }

    pub fn is_empty(self) -> bool {
        self.numbers.is_empty()
    }

    pub fn iter(self) -> impl Iterator<Item = TagDependencyRef<'a>> {
        self.into_iter()
    }

    pub fn to_vec(self) -> Vec<TagDependency> {
        self.into_iter()
            .map(|dep| TagDependency { group_tag: dep.group_tag, rel_path: dep.rel_path.to_owned() })
            .collect()
    }
}

impl<'a> IntoIterator for TagDependencyList<'a> {
    type Item = TagDependencyRef<'a>;
    type IntoIter = TagDependencyListIter<'a>;

    fn into_iter(self) -> TagDependencyListIter<'a> {
        TagDependencyListIter { targets: self.targets, numbers: self.numbers.iter() }
    }
}

/// The references of a [`TagDependencyList`], one after the other.
#[derive(Clone)]
pub struct TagDependencyListIter<'a> {
    targets: &'a [ReferencedTag],
    numbers: std::slice::Iter<'a, u32>,
}

impl<'a> Iterator for TagDependencyListIter<'a> {
    type Item = TagDependencyRef<'a>;

    fn next(&mut self) -> Option<TagDependencyRef<'a>> {
        self.numbers.next().map(|&target| {
            let target = &self.targets[target as usize];
            TagDependencyRef { group_tag: target.group_tag, rel_path: &target.rel_path }
        })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.numbers.size_hint()
    }
}

impl ExactSizeIterator for TagDependencyListIter<'_> {}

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
        assert_eq!(deps.dependents_for(u32::from_be_bytes(*b"bitm"), r"OBJECTS\TEX").to_vec(), ["a", "b"]);
        assert!(deps.contains_tag("empty") && deps.dependencies_of("empty").is_empty());
        assert!(!deps.contains_tag("missing"));
        assert_eq!(deps.len(), 3);

        deps.set_tag_dependencies("a".into(), [dep(*b"shad", r"a\s")]);
        assert_eq!(deps.dependents_for(u32::from_be_bytes(*b"bitm"), r"objects\tex").to_vec(), ["b"]);
        deps.clear_tag("b");
        assert!(deps.dependents_for(u32::from_be_bytes(*b"bitm"), r"objects\tex").is_empty());
        assert_eq!(deps.tag_keys().collect::<Vec<_>>(), ["a", "empty"]);
    }

    /// Recording many at once gives what recording them one by one gives, over
    /// tags that were there, tags that are new, a key given twice, and a
    /// target that loses its last referrer.
    #[test]
    fn many_at_once_are_as_one_by_one() {
        let before = [
            ("m", vec![dep(*b"bitm", r"old\only"), dep(*b"bitm", r"objects\tex")]),
            ("c", vec![dep(*b"bitm", r"objects\tex")]),
        ];
        let change = [
            ("z", vec![dep(*b"shad", r"b"), dep(*b"bitm", r"Objects\Tex"), dep(*b"shad", r"a")]),
            ("m", vec![dep(*b"shad", r"never kept")]),
            ("m", vec![dep(*b"shad", r"A"), dep(*b"bitm", r"objects\tex"), dep(*b"shad", r"a")]),
            ("a", vec![dep(*b"bitm", r"objects\tex")]),
            ("empty", Vec::new()),
        ];
        let mut one = TagDependencies::default();
        let mut many = TagDependencies::default();
        for (key, deps) in &before {
            one.set_tag_dependencies((*key).to_owned(), deps.clone());
            many.set_tag_dependencies((*key).to_owned(), deps.clone());
        }
        for (key, deps) in &change {
            one.set_tag_dependencies((*key).to_owned(), deps.clone());
        }
        many.set_many(change.iter().map(|(key, deps)| ((*key).to_owned(), deps.clone())));

        let listed = |deps: &TagDependencies| -> Vec<(String, Vec<String>)> {
            deps.tags()
                .map(|(key, list)| {
                    let names = list.iter().map(|dep| tag_dependency_key(dep.group_tag, dep.rel_path));
                    (key.to_owned(), names.collect())
                })
                .collect()
        };
        assert_eq!(listed(&one), listed(&many));
        assert_eq!(many.tag_keys().collect::<Vec<_>>(), ["a", "c", "empty", "m", "z"]);
        for (group, path) in [(*b"bitm", r"objects\tex"), (*b"shad", "a"), (*b"shad", "b")] {
            let group = u32::from_be_bytes(group);
            assert_eq!(one.dependents_for(group, path).to_vec(), many.dependents_for(group, path).to_vec(), "{path}");
        }
        assert_eq!(many.dependents_for(u32::from_be_bytes(*b"bitm"), r"objects\tex").to_vec(), ["a", "c", "m", "z"]);
        assert!(many.dependents_for(u32::from_be_bytes(*b"bitm"), r"old\only").is_empty());
        assert!(many.dependents_for(u32::from_be_bytes(*b"shad"), "never kept").is_empty());
    }

    #[test]
    fn a_dependency_key_ignores_letter_case() {
        assert_eq!(tag_dependency_key(0x6269746d, r"Objects\Tex"), "6269746d\tobjects\\tex");
    }
}
