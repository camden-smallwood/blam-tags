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
//! reused for every instance of it, in every tag that shares the layout: a
//! struct's fields are keyed once, each name list resolves to a field once, and
//! a tag's option list is matched to the type's once. A report site renders its
//! path once per decode and then only counts.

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
use std::sync::{Arc, LazyLock, OnceLock, PoisonError, RwLock, Weak};

use blam_tags_core::tag_files::read_plan::{ReadPlan, Reads, Want};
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

/// A fast hasher for a decode's integer keys (layout addresses, indices, type
/// ids): looked up twice per struct instance, where std's SipHash would
/// dominate. Not for untrusted input.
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

/// One field of a generated type, as `#[tag_definition]` writes it.
#[derive(Debug)]
pub struct FieldBinding {
    /// The Rust field, a report path's segment.
    pub label: &'static str,
    /// How the games find it, one entry for games that agree. The first also
    /// serves a game that none of them names.
    pub games: &'static [GameBinding],
}

/// How some games find a field in a tag, and what it is in their definitions.
#[derive(Debug)]
pub struct GameBinding {
    pub games: &'static [GameId],
    /// As [`fold`] gives them: the field's own (`name#n` for its n-th repeat),
    /// then its `{old}` names. `.` alone: the field's struct is the enclosing
    /// one (tool's `{.}`).
    pub names: &'static [&'static str],
    /// The field's type in these games' definitions (`real`, `word_flags`).
    pub types: &'static [&'static str],
    /// Which member of a super list the field uses, for enums and flags.
    pub member: u32,
}

impl FieldBinding {
    /// What the field is in `game`.
    pub fn in_game(&self, game: GameId) -> &'static GameBinding {
        static NONE: GameBinding = GameBinding { games: &[], names: &[], types: &[], member: 0 };
        self.own(game).or_else(|| self.games.first()).unwrap_or(&NONE)
    }

    fn own(&self, game: GameId) -> Option<&'static GameBinding> {
        self.games.iter().find(|binding| binding.games.contains(&game))
    }
}

/// Where a generated type finds its fields in one struct of one layout, for
/// one pair of games. The layout alone decides it, so it is made once and
/// shared by every tag and every worker.
struct StructPlan {
    /// By the field's number in [`TagStructDecode::FIELDS`].
    fields: Box<[PlannedField]>,
    /// The key of every field of the struct (`name`, `name#n` for the n-th
    /// repeat), by slot.
    keys: Box<[String]>,
    /// The slots nothing reads, known after the first instance was decoded: an
    /// inline struct the tag doesn't have reads the enclosing one too.
    unbound: OnceLock<Box<[usize]>>,
}

struct PlannedField {
    /// What the field is in the decoding game.
    binding: &'static GameBinding,
    place: Place,
    options: OptionPlan,
}

/// Where a field lies: its index in the layout's field table, and its slot in
/// the struct.
#[derive(Clone, Copy)]
enum Place {
    At { index: usize, slot: usize },
    /// It is there, as a type the game doesn't turn into today's.
    Retyped { index: usize, slot: usize },
    /// Its fields are the enclosing struct's.
    Enclosing,
    Missing,
}

impl StructPlan {
    fn new(s: &TagStruct<'_>, fields: &'static [FieldBinding], source: GameId, game: GameId) -> Self {
        let mut keys: Vec<String> = Vec::new();
        let mut places: HashMap<String, (usize, usize)> = HashMap::new();
        let mut repeats: HashMap<String, u32> = HashMap::new();
        // `fields()` already skips padding and explanations; custom fields
        // carry no data and the definitions don't count them either.
        for field in s.fields().filter(|f| f.field_type() != TagFieldType::Custom) {
            let base = fold(field.name());
            let n = repeats.entry(base.clone()).or_insert(0);
            let key = if *n == 0 { base } else { format!("{base}#{n}") };
            *n += 1;
            places.insert(key.clone(), (field.field_index(), keys.len()));
            keys.push(key);
        }
        // A classic tag is read with its game's definitions, so its types are
        // today's; a port converts from one game's types to another's.
        let own_layout = source == game && !matches!(game, GameId::HaloCe | GameId::Halo2);
        let place = |field: &FieldBinding, binding: &GameBinding| {
            let names = field.own(source).unwrap_or(binding).names;
            if names == ["."] {
                return Place::Enclosing;
            }
            let today: &[&str] = if own_layout && field.own(game).is_some() { binding.types } else { &[] };
            // A name whose field has a type the game doesn't convert is passed
            // over for the next one (Reach `0x1406E6AA0`).
            let mut retyped = Place::Missing;
            for &(index, slot) in names.iter().filter_map(|name| places.get(*name)) {
                let fits = today.is_empty()
                    || s.field_by_index(index).is_some_and(|stored| today.iter().any(|t| convert::fits(&stored.definition(), t)));
                if fits {
                    return Place::At { index, slot };
                }
                if matches!(retyped, Place::Missing) {
                    retyped = Place::Retyped { index, slot };
                }
            }
            retyped
        };
        let fields = fields
            .iter()
            .map(|field| {
                let binding = field.in_game(game);
                PlannedField { binding, place: place(field, binding), options: OptionPlan::default() }
            })
            .collect();
        StructPlan { fields, keys: keys.into(), unbound: OnceLock::new() }
    }
}

/// A reader that wants nothing. Its [`ReadPlan`] is kept on the layout, one per
/// struct, and goes with it: [`StructPlans`] knows a struct by it, and whether
/// the struct's layout is still there.
struct LayoutStructMark;

impl Reads for LayoutStructMark {
    const FIELDS: &'static [Want] = &[];
}

/// The address of a struct's mark, the type read from it, the games it is
/// decoded from and to.
type StructPlanKey = (usize, TypeId, GameId, GameId);

/// Every [`StructPlan`] whose layout is alive.
#[derive(Default)]
struct StructPlans {
    /// The weak mark keeps its address from being given to another one.
    plans: HashMap<StructPlanKey, (Weak<ReadPlan>, Arc<StructPlan>)>,
    /// The number of plans at which those of dropped layouts are thrown out.
    sweep_at: usize,
}

impl StructPlans {
    const SWEEP_FROM: usize = 4096;

    fn insert(&mut self, key: StructPlanKey, mark: &Arc<ReadPlan>, plan: StructPlan) -> Arc<StructPlan> {
        if self.plans.len() >= self.sweep_at.max(Self::SWEEP_FROM) {
            self.plans.retain(|_, (mark, _)| mark.strong_count() > 0);
            self.sweep_at = self.plans.len() * 2;
        }
        // Another worker may have made the same plan meanwhile; one is kept.
        self.plans.entry(key).or_insert_with(|| (Arc::downgrade(mark), Arc::new(plan))).1.clone()
    }
}

/// The plan of `T` for a struct, made on the first question.
fn struct_plan<T: TagStructDecode>(s: &TagStruct<'_>, source: GameId, game: GameId) -> Arc<StructPlan> {
    static PLANS: LazyLock<RwLock<StructPlans>> = LazyLock::new(RwLock::default);
    let mark = s.plan::<LayoutStructMark>();
    let key = (Arc::as_ptr(&mark) as usize, TypeId::of::<T>(), source, game);
    if let Some((_, plan)) = PLANS.read().unwrap_or_else(PoisonError::into_inner).plans.get(&key) {
        return plan.clone();
    }
    let plan = StructPlan::new(s, T::FIELDS, source, game);
    PLANS.write().unwrap_or_else(PoisonError::into_inner).insert(key, &mark, plan)
}

/// A struct of the tag, and the type decoded from it: the layout's address,
/// the struct's index there, the type.
type DecodedStruct = ((usize, u32), TypeId);

/// The instances of one struct decoded as one type.
struct Decoded {
    plan: Arc<StructPlan>,
    /// The path of the first.
    path: String,
    count: usize,
}

/// A report site's key: kind, site, detail.
type SiteKey = (Kind, (usize, usize), String);

/// The plans one decode uses, and what it counts.
#[derive(Default)]
struct Caches {
    plans: Fast<DecodedStruct, Arc<StructPlan>>,
    decoded: Fast<DecodedStruct, Decoded>,
    /// (kind, site, detail) → rendered entry, count.
    sites: HashMap<SiteKey, (String, usize)>,
}

/// What decoding one tag needs to know, and what it found wrong.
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
        for Decoded { plan, path, count } in caches.decoded.into_values() {
            for &slot in plan.unbound.get().map(|slots| &**slots).unwrap_or_default() {
                *self.report.unbound.entry(join_path(&path, &plan.keys[slot])).or_default() += count;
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

    fn plan<T: TagStructDecode>(&mut self, s: &TagStruct<'_>) -> Arc<StructPlan> {
        let (source, game) = (self.source, self.game);
        self.caches.plans.entry((s.layout_key(), TypeId::of::<T>())).or_insert_with(|| struct_plan::<T>(s, source, game)).clone()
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

/// `parent/child`; `child` alone at the root.
pub fn join_path(path: &str, child: &str) -> String {
    if path.is_empty() { child.to_owned() } else { format!("{path}/{child}") }
}

/// One tag struct being decoded as one type: its fields reached through the
/// type's plan of the struct's layout.
pub struct FieldMap<'a> {
    fields: &'static [FieldBinding],
    /// `None`: a struct with no fields.
    bound: Option<BoundStruct<'a>>,
}

struct BoundStruct<'a> {
    s: TagStruct<'a>,
    decoded: DecodedStruct,
    plan: Arc<StructPlan>,
    /// The slots read so far, while the plan doesn't know yet which ones the
    /// type leaves. Shared with the structs read out of this one.
    read: Option<Rc<RefCell<Vec<bool>>>>,
}

impl<'a> FieldMap<'a> {
    /// The fields of `s`, decoded as `T`.
    pub fn new<T: TagStructDecode>(s: TagStruct<'a>, cx: &mut DecodeContext) -> Self {
        let plan = cx.plan::<T>(&s);
        let read = plan.unbound.get().is_none().then(|| Rc::new(RefCell::new(vec![false; plan.keys.len()])));
        FieldMap { fields: T::FIELDS, bound: Some(BoundStruct { s, decoded: (s.layout_key(), TypeId::of::<T>()), plan, read }) }
    }

    /// A struct with no fields: decoding from it gives the game's zero value
    /// (its own fields present and zero, other games' `None`).
    pub fn empty<T: TagStructDecode>() -> Self {
        FieldMap { fields: T::FIELDS, bound: None }
    }

    /// The same struct decoded as `T`, an inline struct the tag doesn't have.
    fn enclosed<T: TagStructDecode>(&self, cx: &mut DecodeContext) -> Self {
        let bound = self.bound.as_ref().map(|outer| BoundStruct {
            s: outer.s,
            decoded: (outer.s.layout_key(), TypeId::of::<T>()),
            plan: cx.plan::<T>(&outer.s),
            read: outer.read.clone(),
        });
        FieldMap { fields: T::FIELDS, bound }
    }

    /// Count the struct's fields nothing read.
    pub fn finish(&self, path: &Path<'_>, cx: &mut DecodeContext) {
        let Some(bound) = &self.bound else { return };
        if let Some(read) = &bound.read {
            let unread = read.borrow().iter().enumerate().filter(|(_, read)| !**read).map(|(slot, _)| slot).collect();
            // Another worker may have been first, with the same slots.
            let _ = bound.plan.unbound.set(unread);
        }
        let entry = cx.caches.decoded.entry(bound.decoded).or_insert_with(|| Decoded { plan: bound.plan.clone(), path: path.render(), count: 0 });
        entry.count += 1;
    }
}

impl BoundStruct<'_> {
    fn mark_read(&self, slot: usize) {
        if let Some(read) = &self.read {
            read.borrow_mut()[slot] = true;
        }
    }
}

/// A value decoded from one field.
pub trait TagDecode: Sized + Default {
    /// `member` is which member of a super list the game's field uses, for
    /// enums and flags; other types ignore it.
    fn decode(field: TagField<'_>, member: u32, path: &Path<'_>, cx: &mut DecodeContext) -> Self;

    /// [`Self::decode`] of a field whose struct has a plan: enums and flags
    /// find the tag's options matched there, other types have no use for them.
    fn decode_planned(field: TagField<'_>, _options: &OptionPlan, member: u32, path: &Path<'_>, cx: &mut DecodeContext) -> Self {
        Self::decode(field, member, path, cx)
    }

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
    /// How each game finds each field; a field's number is its place here.
    const FIELDS: &'static [FieldBinding];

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

/// Decode a field the game has, by its number in [`TagStructDecode::FIELDS`]:
/// zero when the tag lacks it. A value of the wrong kind in a tag that stores
/// another type than the game's definitions is drift (`retyped`), not a bug.
pub fn decode_field<T: TagDecode>(map: &FieldMap<'_>, number: usize, path: &Path<'_>, cx: &mut DecodeContext) -> T {
    let path = path.child(map.fields[number].label);
    let Some(bound) = &map.bound else {
        // The game's zero value: nothing is missing.
        return T::decode_enclosing(map, &path, cx).unwrap_or_default();
    };
    let planned = &bound.plan.fields[number];
    if let Place::At { index, slot } | Place::Retyped { index, slot } = planned.place
        && let Some(field) = bound.s.field_by_index(index) {
            bound.mark_read(slot);
            if matches!(planned.place, Place::Retyped { .. }) {
                return retyped(&field, &path, cx);
            }
            let binding = planned.binding;
            let outer = std::mem::replace(&mut cx.expected, binding.types);
            let value = T::decode_planned(field, &planned.options, binding.member, &path, cx).fit(binding.types, &path, cx);
            cx.expected = outer;
            return value;
        }
    if let Some(value) = T::decode_enclosing(map, &path, cx) {
        return value;
    }
    cx.note(Kind::Missing, (Arc::as_ptr(&bound.plan) as usize, number), "", || path.render());
    T::default()
}

/// A value of the wrong kind: drift if the tag stores another type than the
/// game's definitions, else a bug. Zero either way.
pub(crate) fn mismatched<T: Default>(field: &TagField<'_>, path: &Path<'_>, cx: &mut DecodeContext) -> T {
    if cx.expected.is_empty() || cx.expected.iter().any(|t| convert::field_type(t) == field.field_type()) {
        cx.note(Kind::Mismatched, field.layout_key(), "", || path.render());
        return T::default();
    }
    retyped(field, path, cx)
}

/// A value stored as a type the game doesn't turn into today's: zero.
fn retyped<T: Default>(field: &TagField<'_>, path: &Path<'_>, cx: &mut DecodeContext) -> T {
    cx.note(Kind::Retyped, field.layout_key(), "", || format!("{} ({})", path.render(), field.type_name().replace(' ', "_")));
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
        Some(T::decode_fields(&map.enclosed::<T>(cx), path, cx))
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
                self.push(T::decode_fields(&FieldMap::empty::<T>(), path, &mut scratch));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::items::weapon_definitions::WeaponDefinition;

    /// The first decode makes the plans, the second only reads them: both must
    /// find the same things wrong. Reach's layout read as Halo 3's has plenty.
    #[test]
    fn a_kept_plan_reports_what_the_first_decode_did() {
        let schema = blam_tags_core::test_kits::definitions_root().join("haloreach_mcc").join("weapon.json");
        let weapon = blam_tags_core::TagFile::new(schema).unwrap();
        let (_, first) = WeaponDefinition::decode_root(weapon.root(), GameId::Halo3);
        let (_, second) = WeaponDefinition::decode_root(weapon.root(), GameId::Halo3);
        assert!(!first.unbound.is_empty());
        assert_eq!(first, second);
    }
}
