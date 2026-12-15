//! A structured, buildable representation of a tag **field path**.
//!
//! A field path addresses a field somewhere in a tag's data tree, e.g.
//! `damage sections#3[0]/instant responses#5`. [`TagFieldPath`] is the parsed,
//! manipulable form; it round-trips to and from the `/`-separated string the
//! resolver ([`crate::tag_files::tag_groups::TagStruct::field_path`]) consumes.
//!
//! ## Segment grammar
//!
//! ```text
//! segment ::= [ type ':' ] name [ '#' ordinal ] [ '[' index ']' ]
//! ```
//! - `type:` — optional [`crate::TagFieldType`] filter (disambiguates fields
//!   sharing a name). Populated only when the prefix names a real type.
//! - `name` — the **clean** (markup-free) field name (see [`crate::tag_files::tag_field_names`]).
//!   Because clean names carry none of the grammar characters, a rendered
//!   segment is always unambiguous to parse back.
//! - `#ordinal` — the field's 0-based position in its struct
//!   ([`crate::TagField::ordinal`]); Foundation-style positional addressing that
//!   pins the exact field even when siblings share a name/type.
//! - `[index]` — block / array element index.
//!
//! Parsing is tolerant (see `crate::tag_files::tag_field_resolve::parse_segment`): field-name markup
//! that reuses a grammar character (`ambient color:[0,255]`, `max sounds [1,16]`)
//! is cleaned into the name rather than mis-read as a `type:`/`[index]` token.

use std::borrow::Cow;
use std::fmt;
use std::str::Chars;
use std::str::FromStr;

use crate::tag_files::tag_groups::TagField;
use crate::tag_files::tag_field_names::clean_field_name;

/// One `/`-separated component of a [`TagFieldPath`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct TagFieldPathSegment {
    /// Optional `type:` filter — the type-name token, present only when it names
    /// a real [`crate::TagFieldType`]. Compared case-insensitively at resolution.
    pub type_filter: Option<String>,
    /// The clean (markup-free) field name.
    pub name: String,
    /// Optional `#ordinal` positional token.
    pub ordinal: Option<usize>,
    /// Optional `[index]` block/array element selector.
    pub index: Option<usize>,
}

impl TagFieldPathSegment {
    /// A bare-name segment (no type / ordinal / index).
    pub fn new(name: impl Into<String>) -> Self {
        Self { type_filter: None, name: name.into(), ordinal: None, index: None }
    }
}

impl fmt::Display for TagFieldPathSegment {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(type_filter) = &self.type_filter {
            write!(f, "{type_filter}:")?;
        }
        f.write_str(&self.name)?;
        if let Some(ordinal) = self.ordinal {
            write!(f, "#{ordinal}")?;
        }
        if let Some(index) = self.index {
            write!(f, "[{index}]")?;
        }
        Ok(())
    }
}

/// A parsed, manipulable field path — a sequence of [`TagFieldPathSegment`]s,
/// outermost first. Round-trips with the resolver's string form via
/// [`Display`](fmt::Display) / [`FromStr`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct TagFieldPath {
    pub segments: Vec<TagFieldPathSegment>,
}

impl TagFieldPath {
    /// An empty path (the tag root).
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.segments.is_empty()
    }

    /// Append a segment addressing `field` by clean name + positional ordinal —
    /// the resolvable form (targets this exact field even amid same-named
    /// siblings). Mirrors Baboon's old `append_field_path_for`.
    pub fn push_field(&mut self, field: &TagField<'_>) {
        self.segments.push(TagFieldPathSegment {
            type_filter: None,
            name: clean_field_name(field.name()).into_owned(),
            ordinal: Some(field.ordinal()),
            index: None,
        });
    }

    /// Append a bare-name segment (no ordinal). Prefer `push_field` for
    /// resolvable paths; this is for hand-built or legacy names.
    pub fn push_name(&mut self, name: impl AsRef<str>) {
        self.segments
            .push(TagFieldPathSegment::new(clean_field_name(name.as_ref()).into_owned()));
    }

    /// Builder form of `push_field`.
    pub fn with_field(mut self, field: &TagField<'_>) -> Self {
        self.push_field(field);
        self
    }

    /// Set the element index on the last segment (e.g. select block element `i`).
    pub fn with_index(mut self, index: usize) -> Self {
        if let Some(last) = self.segments.last_mut() {
            last.index = Some(index);
        }
        self
    }

    /// Drop element subscripts (`[N]`) from every segment, keeping ordinals.
    /// Two paths differing only in which parent element was selected normalize
    /// to the same value — used to gate the block clipboard on schema position.
    pub fn strip_element_indices(&self) -> TagFieldPath {
        TagFieldPath {
            segments: self
                .segments
                .iter()
                .map(|s| TagFieldPathSegment { index: None, ..s.clone() })
                .collect(),
        }
    }

    /// Drop both element subscripts (`[N]`) and ordinals (`#N`) — the canonical
    /// form used for collapse-state and search-filter keys.
    pub fn strip_node_indices(&self) -> TagFieldPath {
        TagFieldPath {
            segments: self
                .segments
                .iter()
                .map(|s| TagFieldPathSegment { index: None, ordinal: None, ..s.clone() })
                .collect(),
        }
    }

    /// The parent path (all but the last segment), or `None` at the root.
    pub fn parent(&self) -> Option<TagFieldPath> {
        if self.segments.is_empty() {
            return None;
        }
        Some(TagFieldPath { segments: self.segments[..self.segments.len() - 1].to_vec() })
    }

    /// Whether `self` is a (proper or equal) ancestor of `other`: its segments
    /// are a prefix of `other`'s, comparing node identity (name + ordinal) and
    /// ignoring element indices.
    pub fn is_ancestor_of(&self, other: &TagFieldPath) -> bool {
        self.segments.len() <= other.segments.len()
            && self.segments.iter().zip(&other.segments).all(|(a, b)| {
                a.name == b.name && a.ordinal == b.ordinal && a.type_filter == b.type_filter
            })
    }

    /// For every segment carrying an element index, the (ancestor-path, index)
    /// pair identifying that block element — outermost first. The ancestor path
    /// includes the indexed segment (with its index preserved), matching Baboon's
    /// block-selection keys.
    pub fn ancestor_indices(&self) -> Vec<(TagFieldPath, usize)> {
        let mut out = Vec::new();
        for (i, seg) in self.segments.iter().enumerate() {
            if let Some(index) = seg.index {
                out.push((TagFieldPath { segments: self.segments[..=i].to_vec() }, index));
            }
        }
        out
    }

    /// A human-readable breadcrumb: clean segment names joined by ` › `.
    pub fn breadcrumb(&self) -> String {
        self.segments
            .iter()
            .map(|s| s.name.as_str())
            .collect::<Vec<_>>()
            .join(" › ")
    }
}

impl fmt::Display for TagFieldPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, seg) in self.segments.iter().enumerate() {
            if i > 0 {
                f.write_str("/")?;
            }
            write!(f, "{seg}")?;
        }
        Ok(())
    }
}

impl FromStr for TagFieldPath {
    type Err = std::convert::Infallible;

    /// Parse a `/`-separated path, cleaning each segment's name and tolerantly
    /// splitting its `type:`/`#ordinal`/`[index]` tokens. Empty segments are
    /// skipped. Never fails — an unparseable token is folded into the name.
    fn from_str(path: &str) -> Result<Self, Self::Err> {
        let segments = path
            .split('/')
            .filter(|s| !s.is_empty())
            .map(|segment| {
                let (type_filter, name, ordinal, index) = crate::tag_files::tag_field_resolve::parse_segment(segment);
                TagFieldPathSegment {
                    type_filter: type_filter.map(str::to_owned),
                    name: clean_field_name(name).into_owned(),
                    ordinal,
                    index: index.map(|i| i as usize),
                }
            })
            .collect();
        Ok(TagFieldPath { segments })
    }
}

impl TagFieldPath {
    /// Infallible parse (the `FromStr` impl never errors).
    pub fn parse(path: &str) -> TagFieldPath {
        path.parse().unwrap()
    }
}

/// What a string-level strip drops from a field path. Every trigger character
/// is ASCII, so stripping by `char` and by byte agree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StripMode {
    /// Drop `#ordinal` and `[index]` tokens: from a `#` or `[` up to the next
    /// `/`. The canonical form for collapse-state and search-filter keys.
    NodeIndices,
    /// Drop `[index]` tokens only, keeping `#ordinal`s: from a `[` up to its
    /// `]`. A stray `]` is dropped too.
    ElementIndices,
    /// Drop `#ordinal` tokens only: from a `#` up to the next `/` or `[`.
    Ordinals,
}

impl StripMode {
    fn triggers(self, ch: char) -> bool {
        match self {
            StripMode::NodeIndices => ch == '#' || ch == '[',
            StripMode::ElementIndices => ch == '[' || ch == ']',
            StripMode::Ordinals => ch == '#',
        }
    }
}

/// The characters of a path with one [`StripMode`]'s tokens removed, without
/// building a string.
#[derive(Clone)]
struct Stripped<'a> {
    chars: Chars<'a>,
    mode: StripMode,
    skipping: bool,
}

impl<'a> Stripped<'a> {
    fn new(path: &'a str, mode: StripMode) -> Self {
        Self { chars: path.chars(), mode, skipping: false }
    }
}

impl Iterator for Stripped<'_> {
    type Item = char;

    fn next(&mut self) -> Option<char> {
        loop {
            let ch = self.chars.next()?;
            match self.mode {
                StripMode::NodeIndices => match ch {
                    '/' => {
                        self.skipping = false;
                        return Some(ch);
                    }
                    '#' | '[' => self.skipping = true,
                    _ if self.skipping => {}
                    _ => return Some(ch),
                },
                StripMode::ElementIndices => match ch {
                    '[' => self.skipping = true,
                    ']' => self.skipping = false,
                    _ if self.skipping => {}
                    _ => return Some(ch),
                },
                StripMode::Ordinals => match ch {
                    '#' => self.skipping = true,
                    '/' | '[' if self.skipping => {
                        self.skipping = false;
                        return Some(ch);
                    }
                    _ if self.skipping => {}
                    _ => return Some(ch),
                },
            }
        }
    }
}

fn strip(path: &str, mode: StripMode) -> Cow<'_, str> {
    // Up to the first trigger nothing is skipped and the state is still the
    // initial one, so the prefix is copied as is and a path without a trigger
    // is borrowed.
    let Some(start) = path.find(|ch| mode.triggers(ch)) else {
        return Cow::Borrowed(path);
    };
    let mut out = String::with_capacity(path.len());
    out.push_str(&path[..start]);
    out.extend(Stripped::new(&path[start..], mode));
    Cow::Owned(out)
}

/// Drop element subscripts (`[N]`) from a field path string, and its field
/// ordinals (`#N`) too unless `keep_ordinals`. The string form of
/// [`TagFieldPath::strip_element_indices`] (`keep_ordinals`) and
/// [`TagFieldPath::strip_node_indices`] (not), working on the text as given:
/// unlike the typed forms it does not parse segments or clean field-name
/// markup, so a raw name such as `max sounds [1,16]` loses its bracket the
/// same way an index does. Borrows when there is nothing to drop.
///
/// Without ordinals this is the collapse-state and search-filter key: a `#` or
/// `[` drops everything up to the next `/`. With them, everything from a `[`
/// to its `]` is dropped (and a stray `]`), so two paths that differ only in
/// which parent element was selected meet.
pub fn strip_indices(path: &str, keep_ordinals: bool) -> Cow<'_, str> {
    strip(path, if keep_ordinals { StripMode::ElementIndices } else { StripMode::NodeIndices })
}

/// Drop field ordinals (`#N`) from a field path string, keeping element
/// subscripts: a `#` drops everything up to the next `/` or `[`. Lets a path
/// with ordinals meet the same path spelled without them. Borrows when there
/// is nothing to drop.
pub fn strip_ordinals(path: &str) -> Cow<'_, str> {
    strip(path, StripMode::Ordinals)
}

/// Whether two field path strings are equal once [`strip_indices`] has run on
/// both, compared without building either string.
pub fn strip_indices_eq(left: &str, right: &str, keep_ordinals: bool) -> bool {
    let mode = if keep_ordinals { StripMode::ElementIndices } else { StripMode::NodeIndices };
    Stripped::new(left, mode).eq(Stripped::new(right, mode))
}

/// Whether two field path strings are equal once [`strip_ordinals`] has run on
/// both, compared without building either string.
pub fn strip_ordinals_eq(left: &str, right: &str) -> bool {
    Stripped::new(left, StripMode::Ordinals).eq(Stripped::new(right, StripMode::Ordinals))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Baboon's hand-written strippers as they stood when `strip_indices` and
    // `strip_ordinals` replaced them, kept verbatim so the string forms are
    // checked against them byte for byte.
    fn old_strip_node_indices(path: &str) -> String {
        let mut out = String::with_capacity(path.len());
        let mut skipping = false;
        for ch in path.chars() {
            match ch {
                '/' => {
                    skipping = false;
                    out.push('/');
                }
                '#' | '[' => skipping = true,
                _ if skipping => {}
                _ => out.push(ch),
            }
        }
        out
    }

    fn old_strip_element_indices(path: &str) -> String {
        let mut out = String::with_capacity(path.len());
        let mut skipping = false;
        for ch in path.chars() {
            match ch {
                '[' => skipping = true,
                ']' => skipping = false,
                _ if skipping => {}
                _ => out.push(ch),
            }
        }
        out
    }

    fn old_strip_field_ordinals(path: &str) -> String {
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

    fn assert_strips_like_the_old(path: &str) {
        assert_eq!(strip_indices(path, false), old_strip_node_indices(path), "node: {path:?}");
        assert_eq!(strip_indices(path, true), old_strip_element_indices(path), "element: {path:?}");
        assert_eq!(strip_ordinals(path), old_strip_field_ordinals(path), "ordinals: {path:?}");
    }

    fn assert_compares_like_the_old(left: &str, right: &str) {
        assert_eq!(
            strip_indices_eq(left, right, false),
            old_strip_node_indices(left) == old_strip_node_indices(right),
            "node: {left:?} vs {right:?}"
        );
        assert_eq!(
            strip_indices_eq(left, right, true),
            old_strip_element_indices(left) == old_strip_element_indices(right),
            "element: {left:?} vs {right:?}"
        );
        assert_eq!(
            strip_ordinals_eq(left, right),
            old_strip_field_ordinals(left) == old_strip_field_ordinals(right),
            "ordinals: {left:?} vs {right:?}"
        );
    }

    #[test]
    fn string_strips_match_the_old_strippers_on_hand_picked_paths() {
        for path in [
            "",
            "contact points",
            "contact points[0]/markers[12]",
            "unit/object",
            "color#10/Mapping#5/Function Type#1",
            "regions#3[0]/permutations#7[2]",
            "damage sections#3[0]/instant responses#5",
            "ambient color:[0,255]#5",
            "max sounds [1,16]",
            "stray]bracket/a#1]b[2]c",
            "##/[[/]]/#[/[#",
        ] {
            assert_strips_like_the_old(path);
        }
        assert!(matches!(strip_indices("unit/object", false), Cow::Borrowed(_)));
        assert!(matches!(strip_indices("a#1/b", true), Cow::Borrowed(_)));
        assert!(matches!(strip_ordinals("a[1]/b"), Cow::Borrowed(_)));
        assert!(strip_indices_eq(
            "damage sections#3[0]/instant responses#5",
            "damage sections#3[7]/instant responses#5",
            true
        ));
        assert!(!strip_indices_eq("regions#3", "regions#4", true));
        assert!(strip_indices_eq("regions#3", "regions#4", false));
        assert!(strip_ordinals_eq("regions#3[0]/markers", "regions[0]/markers"));
    }

    /// Every field name of every struct in every game's definitions, raw and
    /// clean, built into the paths Baboon keys on (`name`, `name#ordinal`,
    /// `name#ordinal[index]`, and a child under its parent), strips to the same
    /// string as Baboon's old strippers, and compares the same way.
    #[test]
    fn string_strips_match_the_old_strippers_over_every_schema_field_name() {
        let root = crate::test_kits::definitions_root();
        let mut games: Vec<_> = std::fs::read_dir(&root)
            .unwrap_or_else(|e| panic!("read {}: {e}", root.display()))
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.is_dir())
            .collect();
        games.sort();
        let mut names_checked = 0usize;
        for game in &games {
            let mut files: Vec<_> = std::fs::read_dir(game)
                .unwrap()
                .map(|entry| entry.unwrap().path())
                .filter(|path| {
                    path.extension().is_some_and(|ext| ext == "json")
                        && path.file_name().is_some_and(|name| name != "_meta.json")
                })
                .collect();
            files.sort();
            for file in &files {
                let bytes = std::fs::read(file).unwrap();
                let json: serde_json::Value = serde_json::from_slice(&bytes)
                    .unwrap_or_else(|e| panic!("parse {}: {e}", file.display()));
                let Some(structs) = json.get("structs").and_then(|s| s.as_object()) else {
                    continue;
                };
                for definition in structs.values() {
                    let Some(fields) = definition.get("fields").and_then(|f| f.as_array()) else {
                        continue;
                    };
                    let mut parent = String::new();
                    for (ordinal, field) in fields.iter().enumerate() {
                        let Some(raw) = field.get("name").and_then(|n| n.as_str()) else {
                            continue;
                        };
                        let clean = clean_field_name(raw);
                        for name in [raw, clean.as_ref()] {
                            let segment = format!("{name}#{ordinal}");
                            let first = format!("{segment}[0]");
                            let other = format!("{segment}[1]");
                            let child = format!("{parent}[2]/{segment}");
                            let child_elsewhere = format!("{parent}[3]/{segment}[4]");
                            for path in [name, &segment, &first, &child, &child_elsewhere] {
                                assert_strips_like_the_old(path);
                            }
                            assert_compares_like_the_old(&first, &other);
                            assert_compares_like_the_old(&child, &child_elsewhere);
                            assert_compares_like_the_old(name, &segment);
                            names_checked += 1;
                        }
                        parent = format!("{clean}#{ordinal}");
                    }
                }
            }
        }
        assert!(names_checked > 10_000, "only {names_checked} field names found under {}", root.display());
    }

    fn rt(s: &str) -> String {
        TagFieldPath::parse(s).to_string()
    }

    #[test]
    fn round_trips_clean_paths() {
        assert_eq!(rt("color/Mapping#5/Function Type"), "color/Mapping#5/Function Type");
        assert_eq!(rt("params#7[2]"), "params#7[2]");
        assert_eq!(rt("block:regions#1[0]/markers"), "block:regions#1[0]/markers");
    }

    #[test]
    fn cleans_markup_in_segment_names() {
        // Range hint and units are cleaned out of the name; the ordinal survives.
        let p = TagFieldPath::parse("ambient color:[0,255]#5");
        assert_eq!(p.segments.len(), 1);
        assert_eq!(p.segments[0].name, "ambient color");
        assert_eq!(p.segments[0].ordinal, Some(5));
        assert_eq!(p.to_string(), "ambient color#5");
        // Bare bracket range, no ordinal.
        assert_eq!(rt("max sounds [1,16]"), "max sounds");
    }

    #[test]
    fn strip_element_indices_keeps_ordinals() {
        let p = TagFieldPath::parse("damage sections#3[0]/instant responses#5");
        assert_eq!(p.strip_element_indices().to_string(), "damage sections#3/instant responses#5");
    }

    #[test]
    fn strip_node_indices_drops_both() {
        let p = TagFieldPath::parse("damage sections#3[0]/instant responses#5[2]");
        assert_eq!(p.strip_node_indices().to_string(), "damage sections/instant responses");
    }

    #[test]
    fn parent_and_ancestor() {
        let p = TagFieldPath::parse("a#0[1]/b#1[2]/c#2");
        assert_eq!(p.parent().unwrap().to_string(), "a#0[1]/b#1[2]");
        let anc = p.ancestor_indices();
        assert_eq!(anc.len(), 2);
        assert_eq!(anc[0].0.to_string(), "a#0[1]");
        assert_eq!(anc[0].1, 1);
        assert_eq!(anc[1].0.to_string(), "a#0[1]/b#1[2]");
        assert_eq!(anc[1].1, 2);

        let base = TagFieldPath::parse("a#0/b#1");
        assert!(base.is_ancestor_of(&p));
        assert!(!p.is_ancestor_of(&base));
    }

    #[test]
    fn breadcrumb_uses_clean_names() {
        let p = TagFieldPath::parse("damage sections#3[0]/instant responses#5");
        assert_eq!(p.breadcrumb(), "damage sections › instant responses");
    }

    #[test]
    fn with_index_sets_last_segment() {
        let p = TagFieldPath::parse("a#0/b#1").with_index(4);
        assert_eq!(p.to_string(), "a#0/b#1[4]");
    }
}
