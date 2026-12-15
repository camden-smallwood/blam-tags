//! What the generated types decode with: the value types fields hold, and the
//! by-name binding from a tag's fields to a type's.
//!
//! Binding follows tool's layout fixup (Reach `tag_files/tag_group_fixup.cpp`):
//! a field is found by its bare name in its struct (each game's own name, then
//! its `{old}` names), and a field the tag doesn't have is zero — NONE for a
//! block index — not the definition's default. Whatever doesn't bind lands in
//! a [`DecodeReport`], never a panic.
//!
//! Like tool's fixupper, binding is worked out once per layout struct and then
//! reused for every instance of it ([`DecodeContext`] caches it): a struct's
//! fields are keyed once, each name list resolves to a field index once, and a
//! report site renders its path once and then only counts.

mod convert;
mod encode;
mod units;
mod values;

pub use encode::*;
pub use units::*;
pub use values::*;

pub(crate) use convert::integer;

use std::any::TypeId;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

use blam_tags_core::tag_files::tag_fields::TagFieldType;
use blam_tags_core::game::GameId;
use blam_tags_core::{TagField, TagStruct};

/// What the generated modules import: only the macros, so a Bungie type
/// named like a runtime type (`tag_block_index`) can't shadow it — generated
/// code names runtime types by absolute path.
pub mod prelude {
    pub use blam_tags_derive::{tag_definition, tag_enum, tag_flags};
}

/// Where a value sits in the decoded tag, `barrels/firing_error/damage_error`,
/// kept as a chain on the stack and only written out when something is
/// reported. Block elements add no segment: a report counts every element of a
/// field under one path.
#[derive(Clone, Copy)]
pub struct Path<'a> {
    parent: Option<&'a Path<'a>>,
    label: &'a str,
}

impl<'a> Path<'a> {
    pub const ROOT: Path<'static> = Path { parent: None, label: "" };

    pub fn child(&'a self, label: &'a str) -> Path<'a> {
        Path { parent: Some(self), label }
    }

    pub fn render(&self) -> String {
        let mut parts = Vec::new();
        let mut at = Some(self);
        while let Some(p) = at {
            if !p.label.is_empty() {
                parts.push(p.label);
            }
            at = p.parent;
        }
        parts.reverse();
        parts.join("/")
    }
}

impl std::fmt::Debug for Path<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.render())
    }
}

/// Occurrences by path.
pub type Counts = BTreeMap<String, usize>;

/// Everything a decode couldn't bind, by field path, with how often.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct DecodeReport {
    /// A field the game has that the tag doesn't (saved before it was
    /// added), or that the tag's bytes don't reach: zero.
    pub missing: Counts,
    /// A field stored as its game's definitions say whose value the type
    /// couldn't take: a generator bug. Zero.
    pub mismatched: Counts,
    /// A field the tag stores as a different type than its game's
    /// definitions (saved by an older tool) that tool's conversions don't
    /// cover: zero, as tool initializes it. `path (tag type)`.
    pub retyped: Counts,
    /// An option or bit no variant matches, as `path=name`.
    pub unknown_options: Counts,
    /// A field the tag has that the type doesn't read for this game (removed
    /// since, or renamed without an `{old}` name).
    pub unbound: Counts,
    /// Halo 2: a struct saved at an old version, upgraded along the path
    /// derived from the definitions (tool has a proc of its own for nearly
    /// every version, so this is a warning): `path: vN by name, dropped …`.
    pub upgrades: Counts,
    /// Halo 2: an old version that shares no field with the current one and
    /// has no ported upgrade: zero.
    pub upgrade_failures: Counts,
}

impl DecodeReport {
    pub fn is_empty(&self) -> bool {
        self.missing.is_empty()
            && self.mismatched.is_empty()
            && self.retyped.is_empty()
            && self.unknown_options.is_empty()
            && self.unbound.is_empty()
            && self.upgrades.is_empty()
            && self.upgrade_failures.is_empty()
    }
}

/// Which list a report site counts into.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Kind {
    Missing,
    Mismatched,
    Retyped,
    UnknownOption,
}

/// A fast hasher for the caches' integer keys (layout addresses, indices,
/// name-list addresses): looked up once per field of every struct instance,
/// where std's SipHash dominated. Not for untrusted input.
#[derive(Default, Clone, Copy)]
pub(crate) struct FxHasher(u64);

impl std::hash::Hasher for FxHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }

    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }

    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }

    fn write_u32(&mut self, n: u32) {
        self.write_u64(n as u64);
    }
}

type Fast<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<FxHasher>>;

/// A layout struct: (layout index, struct index).
type LayoutStruct = (usize, u32);

/// A field of a layout struct: field index and slot.
type FieldSlot = (usize, u16);

/// A report site's key: kind, site, detail.
type SiteKey = (Kind, (usize, usize), String);

/// A layout struct's fields by key (`name`, `name#n` for the n-th repeat):
/// field index and slot.
struct LayoutFields {
    keys: HashMap<String, FieldSlot>,
    slots: Vec<String>,
}

/// The binding cache and the report sites: what is worked out once per layout.
#[derive(Default)]
struct Caches {
    layouts: Fast<LayoutStruct, Rc<LayoutFields>>,
    /// (layout struct, name list) → field index and slot.
    resolved: Fast<(LayoutStruct, usize), Option<FieldSlot>>,
    /// (layout struct, type) → the keys nothing read, found on its first
    /// instance; counted on every instance.
    unbound: Fast<(LayoutStruct, TypeId), (Vec<String>, usize)>,
    /// (kind, site, detail) → rendered entry, count.
    sites: HashMap<SiteKey, (String, usize)>,
}

/// What decoding needs to know, and what it found wrong.
pub struct DecodeContext {
    /// The game whose shape the value takes: its fields are decoded, its
    /// option lists resolve enums.
    pub game: GameId,
    /// The game the tag was saved by: where it has a field, its names find
    /// it in the tag. The same as `game` except when porting.
    pub source: GameId,
    /// What has been reported directly (upgrades); [`Self::finish`] adds the
    /// counted sites.
    pub report: DecodeReport,
    caches: Caches,
    /// The current field's types in the decoding game's definitions, for
    /// telling drift (`retyped`) from a bug (`mismatched`).
    expected: &'static [&'static str],
}

impl std::fmt::Debug for DecodeContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DecodeContext").field("game", &self.game).field("source", &self.source).finish_non_exhaustive()
    }
}

impl DecodeContext {
    pub fn new(game: GameId) -> Self {
        Self::port(game, game)
    }

    /// Decoding a tag saved by `source` into `game`'s shape.
    pub fn port(source: GameId, game: GameId) -> Self {
        DecodeContext { game, source, report: DecodeReport::default(), caches: Caches::default(), expected: &[] }
    }

    /// The report, with every counted site in it.
    pub fn finish(mut self) -> DecodeReport {
        let caches = std::mem::take(&mut self.caches);
        for ((kind, _, _), (entry, n)) in caches.sites {
            let list = match kind {
                Kind::Missing => &mut self.report.missing,
                Kind::Mismatched => &mut self.report.mismatched,
                Kind::Retyped => &mut self.report.retyped,
                Kind::UnknownOption => &mut self.report.unknown_options,
            };
            *list.entry(entry).or_default() += n;
        }
        for (_, (keys, n)) in caches.unbound {
            for k in keys {
                *self.report.unbound.entry(k).or_default() += n;
            }
        }
        self.report
    }

    /// Count a report site; its entry is rendered on its first occurrence.
    pub(crate) fn note(&mut self, kind: Kind, site: (usize, usize), detail: &str, entry: impl FnOnce() -> String) {
        let key = (kind, site, detail.to_owned());
        match self.caches.sites.get_mut(&key) {
            Some(v) => v.1 += 1,
            None => {
                self.caches.sites.insert(key, (entry(), 1));
            }
        }
    }

    /// A direct report entry (upgrades): rare, so rendered every time.
    pub fn report_upgrade(&mut self, failed: bool, entry: String) {
        let list = if failed { &mut self.report.upgrade_failures } else { &mut self.report.upgrades };
        *list.entry(entry).or_default() += 1;
    }

    fn layout(&mut self, s: &TagStruct<'_>) -> Rc<LayoutFields> {
        let key = s.layout_key();
        if let Some(l) = self.caches.layouts.get(&key) {
            return l.clone();
        }
        let mut keys = HashMap::new();
        let mut slots = Vec::new();
        let mut repeats: HashMap<String, u32> = HashMap::new();
        // `fields()` already skips padding and explanations; custom fields
        // carry no data and the definitions don't count them either.
        for field in s.fields().filter(|f| f.field_type() != TagFieldType::Custom) {
            let base = fold(field.name());
            let n = repeats.entry(base.clone()).or_insert(0);
            let k = if *n == 0 { base } else { format!("{base}#{n}") };
            *n += 1;
            keys.insert(k.clone(), (field.field_index(), slots.len() as u16));
            slots.push(k);
        }
        let l = Rc::new(LayoutFields { keys, slots });
        self.caches.layouts.insert(key, l.clone());
        l
    }
}

/// The key a name is matched on: its base as tool cuts it (to the first of
/// `: * # ^ | ! { } & ~`), lowercase letters and digits only.
pub fn fold(name: &str) -> String {
    let end = name.find([':', '*', '#', '^', '|', '!', '{', '}', '&', '~', '\u{1}']).unwrap_or(name.len());
    name[..end].chars().filter(char::is_ascii_alphanumeric).map(|c| c.to_ascii_lowercase()).collect()
}

/// A Halo 2 struct's version, from the name its layout gives an old version
/// (`mapping_function__v0`); `None` for the current version.
pub fn struct_version(name: &str) -> Option<u32> {
    let (_, n) = name.rsplit_once("__v")?;
    n.parse().ok()
}

/// `parent/child`, for encoding's paths.
pub fn join_path(path: &str, child: &str) -> String {
    if path.is_empty() { child.to_owned() } else { format!("{path}/{child}") }
}

/// One tag struct being decoded: its fields reached through the cached
/// binding of its layout.
pub struct FieldMap<'a> {
    s: Option<TagStruct<'a>>,
    fields: Option<Rc<LayoutFields>>,
    /// Slots read, kept on the first instance of a (layout, type) only.
    used: Option<RefCell<Vec<bool>>>,
    unbound_key: Option<((usize, u32), TypeId)>,
}

impl<'a> FieldMap<'a> {
    /// The fields of `s`, decoded as `T`.
    pub fn new<T: 'static>(s: TagStruct<'a>, cx: &mut DecodeContext) -> Self {
        let fields = cx.layout(&s);
        let key = (s.layout_key(), TypeId::of::<T>());
        let used = (!cx.caches.unbound.contains_key(&key)).then(|| RefCell::new(vec![false; fields.slots.len()]));
        FieldMap { s: Some(s), fields: Some(fields), used, unbound_key: Some(key) }
    }

    /// A struct with no fields: decoding from it gives the game's zero value
    /// (its own fields present and zero, other games' `None`).
    pub fn empty() -> Self {
        FieldMap { s: None, fields: None, used: None, unbound_key: None }
    }

    /// The first of `names` the struct has, resolved once per layout.
    pub fn find(&self, names: &'static [&'static str], cx: &mut DecodeContext) -> Option<TagField<'a>> {
        let (s, fields) = (self.s.as_ref()?, self.fields.as_ref()?);
        let key = (s.layout_key(), names.as_ptr() as usize);
        let found = *cx.caches.resolved.entry(key).or_insert_with(|| names.iter().find_map(|n| fields.keys.get(*n).copied()));
        let (index, slot) = found?;
        if let Some(used) = &self.used {
            used.borrow_mut()[slot as usize] = true;
        }
        s.field_by_index(index)
    }

    /// A field the decoding game has that the struct doesn't: counted.
    fn missing(&self, names: &'static [&'static str], path: &Path<'_>, cx: &mut DecodeContext) {
        let site = match &self.s {
            Some(s) => (s.layout_key().0, names.as_ptr() as usize),
            None => return, // the game's zero value: nothing is missing
        };
        cx.note(Kind::Missing, site, "", || path.render());
    }

    /// Count the struct's fields nothing read: found on the first instance of
    /// its (layout, type), counted on the rest.
    pub fn finish(&self, path: &Path<'_>, cx: &mut DecodeContext) {
        let Some(key) = self.unbound_key else { return };
        match &self.used {
            Some(used) => {
                let fields = self.fields.as_ref().expect("fields");
                let base = path.render();
                let keys = used
                    .borrow()
                    .iter()
                    .enumerate()
                    .filter(|(_, u)| !**u)
                    .map(|(i, _)| if base.is_empty() { fields.slots[i].clone() } else { format!("{base}/{}", fields.slots[i]) })
                    .collect();
                cx.caches.unbound.insert(key, (keys, 1));
            }
            None => {
                if let Some(entry) = cx.caches.unbound.get_mut(&key) {
                    entry.1 += 1;
                }
            }
        }
    }
}

/// A value decoded from one field.
pub trait TagDecode: Sized + Default {
    /// `member` is which member of a super list the game's field uses, for
    /// enums and flags; other types ignore it.
    fn decode(field: TagField<'_>, member: u32, path: &Path<'_>, cx: &mut DecodeContext) -> Self;

    /// An inline struct the tag doesn't have: its fields are looked up in the
    /// enclosing struct instead, as tool "versions from nothing" a struct with
    /// no saved counterpart (`tag_group_fixup.cpp`) — how Halo 2's barrel
    /// fields reach Halo 3's `firing error`. `None` for every other type.
    fn decode_enclosing(_map: &FieldMap<'_>, _path: &Path<'_>, _cx: &mut DecodeContext) -> Option<Self> {
        None
    }

    /// Shape a decoded value to what the decoding game's field holds: a
    /// block decoded where the game has one inline struct becomes exactly one
    /// element (zero if the block was empty, as tool initializes a struct it
    /// can't convert). Identity for everything else.
    fn fit(self, _types: &[&str], _path: &Path<'_>, _cx: &mut DecodeContext) -> Self {
        self
    }
}

/// A struct decoded from a tag struct: what `#[tag_definition]` implements.
pub trait TagStructDecode: Sized + Default + 'static {
    fn decode_struct(s: TagStruct<'_>, path: &Path<'_>, cx: &mut DecodeContext) -> Self;

    /// The fields alone, from a struct's field map (shared with an enclosing
    /// struct's when versioned from nothing).
    fn decode_fields(map: &FieldMap<'_>, path: &Path<'_>, cx: &mut DecodeContext) -> Self;

    /// Decode a tag's root struct.
    fn decode_root(root: TagStruct<'_>, game: GameId) -> (Self, DecodeReport) {
        Self::decode_port(root, game, game)
    }

    /// Decode a tag saved by `source` as `target` would hold it: the first half
    /// of a port. Fields bind by the source game's names where it has the
    /// field, else the target's, through tool's conversions.
    fn decode_port(root: TagStruct<'_>, source: GameId, target: GameId) -> (Self, DecodeReport) {
        let mut cx = DecodeContext::port(source, target);
        let value = Self::decode_struct(root, &Path::ROOT, &mut cx);
        (value, cx.finish())
    }
}

/// Decode a field the game has, by its names: zero when the tag lacks it.
/// `types` are the field's types in the game's definitions; a value of the
/// wrong kind in a tag that stores another type is drift (`retyped`), not a
/// bug.
pub fn decode_field<T: TagDecode>(
    map: &FieldMap<'_>,
    names: &'static [&'static str],
    types: &'static [&'static str],
    member: u32,
    label: &str,
    path: &Path<'_>,
    cx: &mut DecodeContext,
) -> T {
    let path = path.child(label);
    // `.`: the field's struct is the enclosing one (tool's `{.}`).
    if names == ["."]
        && let Some(value) = T::decode_enclosing(map, &path, cx) {
            return value;
        }
    match map.find(names, cx) {
        Some(field) => {
            let outer = std::mem::replace(&mut cx.expected, types);
            let value = T::decode(field, member, &path, cx).fit(types, &path, cx);
            cx.expected = outer;
            value
        }
        None => match T::decode_enclosing(map, &path, cx) {
            Some(value) => value,
            None => {
                map.missing(names, &path, cx);
                T::default()
            }
        },
    }
}

/// A value of the wrong kind: drift if the tag stores another type than the
/// game's definitions, else a bug. Zero either way.
pub(crate) fn mismatched<T: Default>(field: &TagField<'_>, path: &Path<'_>, cx: &mut DecodeContext) -> T {
    let stored = field.type_name().replace(' ', "_");
    let site = field.layout_key();
    if cx.expected.iter().any(|t| *t == stored) || cx.expected.is_empty() {
        cx.note(Kind::Mismatched, site, "", || path.render());
    } else {
        cx.note(Kind::Retyped, site, "", || format!("{} ({stored})", path.render()));
    }
    T::default()
}

/// A field the layout has but the tag's bytes don't reach (an element saved
/// shorter, at an older size) or whose data isn't there: zero, as tool
/// zero-pads a short element.
pub(crate) fn absent<T: Default>(field: &TagField<'_>, path: &Path<'_>, cx: &mut DecodeContext) -> T {
    cx.note(Kind::Missing, field.layout_key(), "", || path.render());
    T::default()
}

/// An option or bit no variant matches.
pub(crate) fn unknown_option(field: &TagField<'_>, name: &str, path: &Path<'_>, cx: &mut DecodeContext) {
    cx.note(Kind::UnknownOption, field.layout_key(), name, || format!("{}={name}", path.render()));
}

impl<T: TagStructDecode> TagDecode for T {
    fn decode(field: TagField<'_>, _member: u32, path: &Path<'_>, cx: &mut DecodeContext) -> Self {
        match field.as_struct() {
            Some(s) => T::decode_struct(s, path, cx),
            None if matches!(field.field_type(), TagFieldType::Struct | TagFieldType::Block | TagFieldType::Array) => absent(&field, path, cx),
            None => mismatched(&field, path, cx),
        }
    }

    fn decode_enclosing(map: &FieldMap<'_>, path: &Path<'_>, cx: &mut DecodeContext) -> Option<Self> {
        Some(T::decode_fields(map, path, cx))
    }
}

/// A block's or array's elements; a game that stores the same thing as one
/// inline struct (Halo 3's melee damage parameters, a block from Reach on)
/// decodes as one element.
impl<T: TagStructDecode> TagDecode for Vec<T> {
    fn fit(mut self, types: &[&str], path: &Path<'_>, cx: &mut DecodeContext) -> Self {
        if !types.is_empty() && types.iter().all(|t| *t == "struct") && self.len() != 1 {
            if self.len() > 1 {
                *cx.report.unbound.entry(format!("{}[1..]", path.render())).or_default() += 1;
                self.truncate(1);
            } else {
                // The game's zero, not `Default` (which leaves every
                // `Option` field `None`).
                let mut scratch = DecodeContext::new(cx.game);
                self.push(T::decode_fields(&FieldMap::empty(), path, &mut scratch));
            }
        }
        self
    }

    fn decode(field: TagField<'_>, _member: u32, path: &Path<'_>, cx: &mut DecodeContext) -> Self {
        if let Some(s) = field.as_struct() {
            return vec![T::decode_struct(s, path, cx)];
        }
        if let Some(block) = field.as_block() {
            return (0..block.len()).filter_map(|i| block.element(i)).map(|e| T::decode_struct(e, path, cx)).collect();
        }
        if let Some(array) = field.as_array() {
            return (0..array.len()).filter_map(|i| array.element(i)).map(|e| T::decode_struct(e, path, cx)).collect();
        }
        match field.field_type() {
            TagFieldType::Struct | TagFieldType::Block | TagFieldType::Array => absent(&field, path, cx),
            _ => mismatched(&field, path, cx),
        }
    }
}
