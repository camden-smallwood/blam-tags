//! What the generated types decode with: the value types fields hold, and the
//! by-name binding from a tag's fields to a type's.
//!
//! Binding follows tool's layout fixup (Reach `tag_files/tag_group_fixup.cpp`):
//! a field is found by its bare name in its struct (each game's own name, then
//! its `{old}` names), and a field the tag doesn't have is zero — NONE for a
//! block index — not the definition's default. Whatever doesn't bind lands in
//! a [`DecodeReport`], never a panic.

mod encode;
mod values;

pub use encode::*;
pub use values::*;

use std::collections::HashMap;

use blam_tags::fields::{TagFieldData, TagFieldType};
use blam_tags::game::GameId;
use blam_tags::{TagField, TagStruct};

/// What the generated modules import: only the macros, so a Bungie type
/// named like a runtime type (`tag_block_index`) can't shadow it — generated
/// code names runtime types by absolute path.
pub mod prelude {
    pub use blam_tags_derive::{tag_definition, tag_enum, tag_flags};
}

/// What decoding needs to know, and what it found wrong.
#[derive(Debug)]
pub struct DecodeContext {
    /// The game whose shape the value takes: its fields are decoded, its
    /// option lists resolve enums.
    pub game: GameId,
    /// The game the tag was saved by: where it has a field, its names find
    /// it in the tag. The same as `game` except when porting.
    pub source: GameId,
    pub report: DecodeReport,
}

impl DecodeContext {
    pub fn new(game: GameId) -> Self {
        DecodeContext { game, source: game, report: DecodeReport::default() }
    }

    /// Decoding a tag saved by `source` into `game`'s shape.
    pub fn port(source: GameId, game: GameId) -> Self {
        DecodeContext { game, source, report: DecodeReport::default() }
    }
}

/// Everything a decode couldn't bind, by field path.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct DecodeReport {
    /// A field the game has that the tag doesn't (saved before it was
    /// added): zero.
    pub missing: Vec<String>,
    /// A field stored as its game's definitions say whose value the type
    /// couldn't take: a generator bug. Zero.
    pub mismatched: Vec<String>,
    /// A field the tag stores as a different type than its game's
    /// definitions (saved by an older tool) that tool's conversions don't
    /// cover: zero, as tool initializes it. `path (tag type)`.
    pub retyped: Vec<String>,
    /// An option or bit no variant matches, as `path=name`.
    pub unknown_options: Vec<String>,
    /// A field the tag has that the type doesn't read for this game (removed
    /// since, or renamed without an `{old}` name).
    pub unbound: Vec<String>,
    /// Halo 2: a struct saved at an old version, upgraded along the path
    /// derived from the definitions (tool has a proc of its own for nearly
    /// every version, so this is a warning): `path: vN by name, dropped …`.
    pub upgrades: Vec<String>,
    /// Halo 2: an old version that shares no field with the current one and
    /// has no ported upgrade: zero.
    pub upgrade_failures: Vec<String>,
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

/// `parent/child`.
pub fn join_path(path: &str, child: &str) -> String {
    if path.is_empty() { child.to_owned() } else { format!("{path}/{child}") }
}

/// A struct's fields by folded name, the n-th repeat of a name as `name#n`.
pub struct FieldMap<'a> {
    fields: HashMap<String, TagField<'a>>,
    used: std::cell::RefCell<std::collections::HashSet<String>>,
}

impl<'a> FieldMap<'a> {
    pub fn new(s: TagStruct<'a>) -> Self {
        let mut fields = HashMap::new();
        let mut repeats: HashMap<String, u32> = HashMap::new();
        // `fields()` already skips padding and explanations; custom fields
        // carry no data and the definitions don't count them either.
        for field in s.fields().filter(|f| f.field_type() != TagFieldType::Custom) {
            let base = fold(field.name());
            let n = repeats.entry(base.clone()).or_insert(0);
            let key = if *n == 0 { base } else { format!("{base}#{n}") };
            *n += 1;
            fields.insert(key, field);
        }
        FieldMap { fields, used: Default::default() }
    }

    /// A struct with no fields: decoding from it gives the game's zero value
    /// (its own fields present and zero, other games' `None`).
    pub fn empty() -> Self {
        FieldMap { fields: HashMap::new(), used: Default::default() }
    }

    /// The first of `names` the tag has.
    pub fn find(&self, names: &[&str]) -> Option<TagField<'a>> {
        names.iter().find_map(|n| {
            let field = self.fields.get(*n).copied();
            if field.is_some() {
                self.used.borrow_mut().insert((*n).to_owned());
            }
            field
        })
    }

    /// Report the tag's fields nothing read.
    pub fn finish(&self, path: &str, cx: &mut DecodeContext) {
        let used = self.used.borrow();
        let mut left: Vec<&String> = self.fields.keys().filter(|k| !used.contains(*k)).collect();
        left.sort();
        for key in left {
            cx.report.unbound.push(join_path(path, key));
        }
    }
}

/// A value decoded from one field.
pub trait TagDecode: Sized + Default {
    /// `member` is which member of a super list the game's field uses, for
    /// enums and flags; other types ignore it.
    fn decode(field: TagField<'_>, member: u32, path: &str, cx: &mut DecodeContext) -> Self;

    /// An inline struct the tag doesn't have: its fields are looked up in the
    /// enclosing struct instead, as tool "versions from nothing" a struct with
    /// no saved counterpart (`tag_group_fixup.cpp`) — how Halo 2's barrel
    /// fields reach Halo 3's `firing error`. `None` for every other type.
    fn decode_enclosing(_map: &FieldMap<'_>, _path: &str, _cx: &mut DecodeContext) -> Option<Self> {
        None
    }

    /// Shape a decoded value to what the decoding game's field holds: a
    /// block decoded where the game has one inline struct becomes exactly one
    /// element (zero if the block was empty, as tool initializes a struct it
    /// can't convert). Identity for everything else.
    fn fit(self, _types: &[&str], _path: &str, _cx: &mut DecodeContext) -> Self {
        self
    }
}

/// A struct decoded from a tag struct: what `#[tag_definition]` implements.
pub trait TagStructDecode: Sized + Default {
    fn decode_struct(s: TagStruct<'_>, path: &str, cx: &mut DecodeContext) -> Self;

    /// The fields alone, from a struct's field map (shared with an enclosing
    /// struct's when versioned from nothing).
    fn decode_fields(map: &FieldMap<'_>, path: &str, cx: &mut DecodeContext) -> Self;

    /// Decode a tag's root struct.
    fn decode_root(root: TagStruct<'_>, game: GameId) -> (Self, DecodeReport) {
        Self::decode_port(root, game, game)
    }

    /// Decode a tag saved by `source` as `target` would hold it: the first half
    /// of a port. Fields bind by the source game's names where it has the
    /// field, else the target's, through tool's conversions.
    fn decode_port(root: TagStruct<'_>, source: GameId, target: GameId) -> (Self, DecodeReport) {
        let mut cx = DecodeContext::port(source, target);
        let value = Self::decode_struct(root, "", &mut cx);
        (value, cx.report)
    }
}

/// Decode a field the game has, by its names: zero when the tag lacks it.
/// `types` are the field's types in the game's definitions; a value of the
/// wrong kind in a tag that stores another type is drift (`retyped`), not a
/// bug.
pub fn decode_field<T: TagDecode>(
    map: &FieldMap<'_>,
    names: &[&str],
    types: &[&str],
    member: u32,
    label: &str,
    path: &str,
    cx: &mut DecodeContext,
) -> T {
    let path = join_path(path, label);
    // `.`: the field's struct is the enclosing one (tool's `{.}`).
    if names == ["."] {
        if let Some(value) = T::decode_enclosing(map, &path, cx) {
            return value;
        }
    }
    match map.find(names) {
        None if let Some(value) = T::decode_enclosing(map, &path, cx) => value,
        Some(field) => {
            let before = cx.report.mismatched.len();
            let value = T::decode(field, member, &path, cx).fit(types, &path, cx);
            if cx.report.mismatched.len() > before && cx.report.mismatched.last() == Some(&path) {
                let stored = field.type_name().replace(' ', "_");
                if !types.iter().any(|t| *t == stored) {
                    cx.report.mismatched.pop();
                    cx.report.retyped.push(format!("{path} ({stored})"));
                }
            }
            value
        }
        None => {
            cx.report.missing.push(path);
            T::default()
        }
    }
}

pub(crate) fn mismatched<T: Default>(path: &str, cx: &mut DecodeContext) -> T {
    cx.report.mismatched.push(path.to_owned());
    T::default()
}

/// A field the layout has but the tag's bytes don't reach (an element saved
/// shorter, at an older size) or whose data isn't there: zero, as tool
/// zero-pads a short element.
pub(crate) fn absent<T: Default>(path: &str, cx: &mut DecodeContext) -> T {
    cx.report.missing.push(path.to_owned());
    T::default()
}

impl<T: TagStructDecode> TagDecode for T {
    fn decode(field: TagField<'_>, _member: u32, path: &str, cx: &mut DecodeContext) -> Self {
        match field.as_struct() {
            Some(s) => T::decode_struct(s, path, cx),
            None if matches!(field.field_type(), TagFieldType::Struct | TagFieldType::Block | TagFieldType::Array) => absent(path, cx),
            None => mismatched(path, cx),
        }
    }

    fn decode_enclosing(map: &FieldMap<'_>, path: &str, cx: &mut DecodeContext) -> Option<Self> {
        Some(T::decode_fields(map, path, cx))
    }
}

/// A block's or array's elements; a game that stores the same thing as one
/// inline struct (Halo 3's melee damage parameters, a block from Reach on)
/// decodes as one element.
impl<T: TagStructDecode> TagDecode for Vec<T> {
    fn fit(mut self, types: &[&str], path: &str, cx: &mut DecodeContext) -> Self {
        if !types.is_empty() && types.iter().all(|t| *t == "struct") && self.len() != 1 {
            if self.len() > 1 {
                cx.report.unbound.push(format!("{path}[1..{}]", self.len()));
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

    fn decode(field: TagField<'_>, _member: u32, path: &str, cx: &mut DecodeContext) -> Self {
        if let Some(s) = field.as_struct() {
            return vec![T::decode_struct(s, path, cx)];
        }
        if let Some(block) = field.as_block() {
            return (0..block.len()).filter_map(|i| Some((i, block.element(i)?))).map(|(i, e)| T::decode_struct(e, &format!("{path}[{i}]"), cx)).collect();
        }
        if let Some(array) = field.as_array() {
            return (0..array.len()).filter_map(|i| Some((i, array.element(i)?))).map(|(i, e)| T::decode_struct(e, &format!("{path}[{i}]"), cx)).collect();
        }
        match field.field_type() {
            TagFieldType::Struct | TagFieldType::Block | TagFieldType::Array => absent(path, cx),
            _ => mismatched(path, cx),
        }
    }
}

/// Any integer-like value, widened, so a field one game stores narrower than
/// another still decodes.
pub(crate) fn integer(data: &TagFieldData) -> Option<i64> {
    use TagFieldData as D;
    Some(match *data {
        D::CharInteger(v) | D::CharBlockIndex(v) | D::CustomCharBlockIndex(v) => v as i64,
        D::ShortInteger(v) | D::ShortBlockIndex(v) | D::CustomShortBlockIndex(v) => v as i64,
        D::LongInteger(v) | D::LongBlockIndex(v) | D::CustomLongBlockIndex(v) => v as i64,
        D::Int64Integer(v) => v,
        D::ByteInteger(v) => v as i64,
        D::WordInteger(v) => v as i64,
        D::DwordInteger(v) => v as i64,
        D::QwordInteger(v) => v as i64,
        D::Tag(v) => v as i64,
        D::CharEnum { value, .. } => value as i64,
        D::ShortEnum { value, .. } => value as i64,
        D::LongEnum { value, .. } => value as i64,
        D::ByteFlags { value, .. } => value as i64,
        D::WordFlags { value, .. } => value as i64,
        D::LongFlags { value, .. } => value as u32 as i64,
        D::ByteBlockFlags(v) => v as i64,
        D::WordBlockFlags(v) => v as i64,
        D::LongBlockFlags(v) => v as u32 as i64,
        // Tool converts between integers and reals (`tag_field_fixup.cpp`,
        // numeric), losing precision.
        D::Real(v) | D::Angle(v) | D::RealFraction(v) | D::RealSlider(v) => v as i64,
        _ => return None,
    })
}

macro_rules! integer_decode {
    ($($t:ty),*) => {$(
        impl TagDecode for $t {
            fn decode(field: TagField<'_>, _member: u32, path: &str, cx: &mut DecodeContext) -> Self {
                match field.value() {
                    Some(v) => match integer(&v) {
                        Some(v) => v as $t,
                        None => mismatched(path, cx),
                    },
                    None => absent(path, cx),
                }
            }
        }
    )*};
}
integer_decode!(i8, i16, i32, i64, u8, u16, u32, u64);

impl TagDecode for f32 {
    fn decode(field: TagField<'_>, _member: u32, path: &str, cx: &mut DecodeContext) -> Self {
        use TagFieldData as D;
        match field.value() {
            Some(D::Real(v) | D::Angle(v) | D::RealFraction(v) | D::RealSlider(v)) => v,
            Some(other) => match integer(&other) {
                Some(v) => v as f32,
                None => mismatched(path, cx),
            },
            None => absent(path, cx),
        }
    }
}

impl TagDecode for String {
    fn decode(field: TagField<'_>, _member: u32, path: &str, cx: &mut DecodeContext) -> Self {
        use TagFieldData as D;
        match field.value() {
            Some(D::String(s) | D::LongString(s)) => s,
            Some(D::StringId(s) | D::OldStringId(s)) => s.string,
            Some(_) => mismatched(path, cx),
            None => absent(path, cx),
        }
    }
}

macro_rules! math_decode {
    ($($t:ty => $($variant:ident)|+),* $(,)?) => {$(
        impl TagDecode for $t {
            fn decode(field: TagField<'_>, _member: u32, path: &str, cx: &mut DecodeContext) -> Self {
                match field.value() {
                    $(Some(TagFieldData::$variant(v)) => v,)+
                    Some(other) => match convert(&other) {
                        Some(v) => v,
                        None => mismatched(path, cx),
                    },
                    None => absent(path, cx),
                }
            }
        }
    )*};
}
use blam_tags::math;

/// Tool's conversions between same-base types: any color to any color, short
/// bounds to real bounds.
trait Convert: Sized {
    fn from_data(data: &TagFieldData) -> Option<Self>;
}

fn convert<T: Convert>(data: &TagFieldData) -> Option<T> {
    T::from_data(data)
}

/// A color as real ARGB, whatever its stored form.
fn color(data: &TagFieldData) -> Option<math::RealArgbColor> {
    use TagFieldData as D;
    let unpack = |v: u32| math::RealArgbColor {
        alpha: ((v >> 24) & 0xFF) as f32 / 255.0,
        red: ((v >> 16) & 0xFF) as f32 / 255.0,
        green: ((v >> 8) & 0xFF) as f32 / 255.0,
        blue: (v & 0xFF) as f32 / 255.0,
    };
    Some(match data {
        D::RealArgbColor(c) => *c,
        D::RealRgbColor(c) => math::RealArgbColor { alpha: 1.0, red: c.red, green: c.green, blue: c.blue },
        D::ArgbColor(c) => unpack(c.0),
        D::RgbColor(c) => math::RealArgbColor { alpha: 1.0, ..unpack(c.0) },
        _ => return None,
    })
}

fn pack(c: &math::RealArgbColor, alpha: bool) -> u32 {
    let b = |x: f32| (x.clamp(0.0, 1.0) * 255.0).round() as u32;
    (if alpha { b(c.alpha) << 24 } else { 0 }) | (b(c.red) << 16) | (b(c.green) << 8) | b(c.blue)
}

impl Convert for math::RealArgbColor {
    fn from_data(data: &TagFieldData) -> Option<Self> {
        color(data)
    }
}
impl Convert for math::RealRgbColor {
    fn from_data(data: &TagFieldData) -> Option<Self> {
        color(data).map(|c| math::RealRgbColor { red: c.red, green: c.green, blue: c.blue })
    }
}
impl Convert for math::ArgbColor {
    fn from_data(data: &TagFieldData) -> Option<Self> {
        color(data).map(|c| math::ArgbColor(pack(&c, true)))
    }
}
impl Convert for math::RgbColor {
    fn from_data(data: &TagFieldData) -> Option<Self> {
        color(data).map(|c| math::RgbColor(pack(&c, false)))
    }
}
impl Convert for math::RealBounds {
    fn from_data(data: &TagFieldData) -> Option<Self> {
        match data {
            TagFieldData::ShortIntegerBounds(b) => Some(math::RealBounds { lower: b.lower as f32, upper: b.upper as f32 }),
            _ => None,
        }
    }
}
impl Convert for math::ShortBounds {
    fn from_data(data: &TagFieldData) -> Option<Self> {
        match data {
            TagFieldData::RealBounds(b) | TagFieldData::AngleBounds(b) | TagFieldData::FractionBounds(b) => {
                Some(math::ShortBounds { lower: b.lower as i16, upper: b.upper as i16 })
            }
            _ => None,
        }
    }
}
macro_rules! no_convert {
    ($($t:ty),*) => {$(
        impl Convert for $t {
            fn from_data(_: &TagFieldData) -> Option<Self> { None }
        }
    )*};
}
no_convert!(
    math::Point2d, math::Rectangle2d, math::RealPoint2d, math::RealPoint3d, math::RealVector2d, math::RealVector3d,
    math::RealQuaternion, math::RealEulerAngles2d, math::RealEulerAngles3d, math::RealPlane2d, math::RealPlane3d,
    math::RealHsvColor, math::RealAhsvColor
);

math_decode!(
    math::Point2d => Point2d,
    math::Rectangle2d => Rectangle2d,
    math::RealPoint2d => RealPoint2d,
    math::RealPoint3d => RealPoint3d,
    math::RealVector2d => RealVector2d,
    math::RealVector3d => RealVector3d,
    math::RealQuaternion => RealQuaternion,
    math::RealEulerAngles2d => RealEulerAngles2d,
    math::RealEulerAngles3d => RealEulerAngles3d,
    math::RealPlane2d => RealPlane2d,
    math::RealPlane3d => RealPlane3d,
    math::RgbColor => RgbColor,
    math::ArgbColor => ArgbColor,
    math::RealRgbColor => RealRgbColor,
    math::RealArgbColor => RealArgbColor,
    math::RealHsvColor => RealHsvColor,
    math::RealAhsvColor => RealAhsvColor,
    math::ShortBounds => ShortIntegerBounds,
    math::RealBounds => RealBounds | AngleBounds | FractionBounds,
);
