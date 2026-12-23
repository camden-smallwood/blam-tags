//! Field values as text, for the front ends.
//!
//! The library holds typed values ([`TagFieldData`]) and gives them no
//! `Display`. Baboon and `blam-tag-shell` both render them as one line of text
//! and both name a tag reference by its group's file extension, which they read
//! from the definitions' `_meta.json`. This module is that shared half:
//!
//! - [`TagNameIndex`]: group tag ↔ group name, loaded from `_meta.json`.
//! - [`format_value`]: one value as one line, shaped by [`FormatOptions`].
//! - [`value_to_json`]: one value as JSON, references spelled the same way.
//! - [`parse_value`]: typed text back into the value a field stores.
//!
//! The options carry what the two front ends disagree on: how an angle is
//! shown, and what an unset reference reads as.

#![deny(clippy::panic, clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing, clippy::unreachable)]
#![cfg_attr(test, allow(clippy::panic, clippy::unwrap_used, clippy::expect_used, clippy::indexing_slicing, clippy::unreachable))]

use std::collections::BTreeMap;
use std::fmt::{self, Write};
use std::path::{Path, PathBuf};

use serde::de::{DeserializeSeed, MapAccess, SeqAccess, Visitor};
use serde_json::Value;

use crate::{format_group_tag, parse_group_tag, StringIdData, TagFieldData, TagReferenceData};

mod parse;

pub use parse::{parse_tag_reference, parse_tag_value, parse_value, ParseError};

/// The `definitions/` folder of Halo 5 Guardians. Halo 5 reuses some group
/// tags (`weat`, `cmps`, `hsc*`) for other groups, so a cross-game index lets
/// it fill only the gaps the other games leave.
pub const HALO5_DEFINITIONS: &str = crate::game::GameId::Halo5.as_str();

/// Why a `_meta.json` could not be read into a [`TagNameIndex`].
#[derive(Debug)]
pub enum MetaError {
    /// The file could not be read.
    Read { path: PathBuf, error: std::io::Error },
    /// The file is not JSON.
    Parse { path: PathBuf, error: serde_json::Error },
    /// The document has no `tag_index` object.
    MissingTagIndex { path: Option<PathBuf> },
}

impl fmt::Display for MetaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Read { path, error } => write!(f, "failed to read {}: {error}", path.display()),
            Self::Parse { path, error } => write!(f, "failed to parse {}: {error}", path.display()),
            Self::MissingTagIndex { path: Some(path) } => write!(f, "{} missing tag_index", path.display()),
            Self::MissingTagIndex { path: None } => write!(f, "missing tag_index"),
        }
    }
}

impl std::error::Error for MetaError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Read { error, .. } => Some(error),
            Self::Parse { error, .. } => Some(error),
            Self::MissingTagIndex { .. } => None,
        }
    }
}

/// Keep only the top-level `tag_index`, while still validating every value as
/// JSON. `IgnoredAny` would also skip string and number validation.
enum MetaValue {
    Root,
    Discard,
}

#[derive(serde::Deserialize)]
#[serde(field_identifier, rename_all = "snake_case")]
enum MetaKey {
    TagIndex,
    #[serde(other)]
    Other,
}

impl<'de> DeserializeSeed<'de> for MetaValue {
    type Value = Option<Value>;

    fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl<'de> Visitor<'de> for MetaValue {
    type Value = Option<Value>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON value")
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
        let mut tag_index = None;
        while let Some(key) = map.next_key::<MetaKey>()? {
            if matches!(self, Self::Root) && matches!(key, MetaKey::TagIndex) {
                // Like a JSON object, keep the last value of a repeated key.
                tag_index = Some(map.next_value()?);
            } else {
                map.next_value_seed(Self::Discard)?;
            }
        }
        Ok(tag_index)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> Result<Self::Value, A::Error> {
        while sequence.next_element_seed(Self::Discard)?.is_some() {}
        Ok(None)
    }

    fn visit_str<E: serde::de::Error>(self, _: &str) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_bool<E: serde::de::Error>(self, _: bool) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_i64<E: serde::de::Error>(self, _: i64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_u64<E: serde::de::Error>(self, _: u64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_f64<E: serde::de::Error>(self, _: f64) -> Result<Self::Value, E> {
        Ok(None)
    }

    fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
        Ok(None)
    }
}

/// Group tag ↔ group name (`bipd` ↔ `biped`), from `_meta.json`'s `tag_index`.
///
/// Merging keeps the first mapping seen for a group tag or name.
#[derive(Clone, Debug, Default)]
pub struct TagNameIndex {
    name_for_group_tag: BTreeMap<u32, String>,
    group_tag_for_name: BTreeMap<String, u32>,
}

impl TagNameIndex {
    /// One `_meta.json`.
    pub fn load_meta(meta_path: &Path) -> Result<Self, MetaError> {
        let bytes = std::fs::read(meta_path)
            .map_err(|error| MetaError::Read { path: meta_path.to_owned(), error })?;
        let parse_error = |error| MetaError::Parse { path: meta_path.to_owned(), error };
        let mut deserializer = serde_json::Deserializer::from_slice(&bytes);
        let tag_index = MetaValue::Root.deserialize(&mut deserializer).map_err(parse_error)?;
        deserializer.end().map_err(parse_error)?;
        let map = tag_index
            .as_ref()
            .and_then(Value::as_object)
            .ok_or_else(|| MetaError::MissingTagIndex { path: Some(meta_path.to_owned()) })?;
        Ok(Self::from_tag_index(map))
    }

    /// One game's index: `<definitions_root>/<game_folder>/_meta.json`.
    pub fn load_game_folder(definitions_root: &Path, game_folder: &str) -> Result<Self, MetaError> {
        Self::load_meta(&definitions_root.join(game_folder).join("_meta.json"))
    }

    /// Every game under `definitions_root`, merged in folder order with Halo 5
    /// last (see [`HALO5_DEFINITIONS`]). Folders without a readable
    /// `_meta.json` are skipped.
    pub fn load_from_definitions(definitions_root: &Path) -> Self {
        let mut index = TagNameIndex::default();
        let Ok(games) = std::fs::read_dir(definitions_root) else {
            return index;
        };
        let mut games: Vec<_> = games.flatten().collect();
        games.sort_by_key(|game| game.file_name());
        for game in games {
            if !game.file_type().is_ok_and(|kind| kind.is_dir()) || game.file_name() == HALO5_DEFINITIONS {
                continue;
            }
            if let Ok(game_index) = TagNameIndex::load_meta(&game.path().join("_meta.json")) {
                index.merge_missing(game_index);
            }
        }
        if let Ok(halo5) = TagNameIndex::load_game_folder(definitions_root, HALO5_DEFINITIONS) {
            index.merge_missing(halo5);
        }
        index
    }

    /// A parsed `_meta.json` document. Entries whose key is not a group tag,
    /// or whose value is not a string, are skipped.
    pub fn from_meta_json(value: &Value) -> Result<Self, MetaError> {
        let map = value
            .get("tag_index")
            .and_then(Value::as_object)
            .ok_or(MetaError::MissingTagIndex { path: None })?;
        Ok(Self::from_tag_index(map))
    }

    fn from_tag_index(map: &serde_json::Map<String, Value>) -> Self {
        let mut index = TagNameIndex::default();
        for (group_tag, name) in map {
            let (Some(name), Some(group_tag)) = (name.as_str(), parse_group_tag(group_tag)) else {
                continue;
            };
            index.name_for_group_tag.insert(group_tag, name.to_owned());
            index.group_tag_for_name.insert(name.to_owned(), group_tag);
        }
        index
    }

    /// The group's name (`biped`), if the index has it.
    pub fn name_for(&self, group_tag: u32) -> Option<&str> {
        self.name_for_group_tag.get(&group_tag).map(String::as_str)
    }

    /// The group tag named `name`, if the index has it.
    pub fn group_tag_for(&self, name: &str) -> Option<u32> {
        self.group_tag_for_name.get(name).copied()
    }

    /// Add the mappings this index lacks from `other`, keeping its own.
    pub fn merge_missing(&mut self, other: TagNameIndex) {
        for (group_tag, name) in other.name_for_group_tag {
            self.name_for_group_tag.entry(group_tag).or_insert_with(|| name.clone());
            self.group_tag_for_name.entry(name).or_insert(group_tag);
        }
    }

    /// `bipd (biped)`, or just `bipd` when the index lacks the group.
    pub fn group_label(&self, group_tag: u32) -> String {
        match self.name_for(group_tag) {
            Some(name) => format!("{} ({name})", format_group_tag(group_tag)),
            None => format_group_tag(group_tag),
        }
    }
}

/// The unit angle values are shown in. Tags store radians.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AngleUnit {
    /// `0.5236 rad (30.00 deg)`; Euler angles and angle bounds as stored.
    #[default]
    Radians,
    /// `30.00 deg (0.5236 rad)`; Euler angles and angle bounds in degrees, as
    /// Guerilla shows them.
    Degrees,
}

impl AngleUnit {
    fn shown(self, radians: f32) -> f32 {
        match self {
            Self::Radians => radians,
            Self::Degrees => radians.to_degrees(),
        }
    }
}

/// How [`format_value`] renders a value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FormatOptions {
    /// The eight plain integer types as fixed-width `0x…` hex.
    pub hex: bool,
    /// The unit angles are shown in.
    pub angle_unit: AngleUnit,
    /// What an unset tag reference reads as: `NONE` in the shell, empty in
    /// Baboon's field rows.
    pub unset_reference: &'static str,
}

impl Default for FormatOptions {
    /// Decimal integers, radians, and `NONE` for an unset reference.
    fn default() -> Self {
        Self { hex: false, angle_unit: AngleUnit::Radians, unset_reference: "NONE" }
    }
}

/// One value as one line of text. A tag reference is `<path>.<group name>`
/// when `index` names its group and `<group tag>:<path>` when it does not.
pub fn format_value(index: &TagNameIndex, value: &TagFieldData, options: FormatOptions) -> String {
    let mut out = String::new();
    // Writing into a `String` cannot fail.
    let _ = write_value(&mut out, index, value, options);
    out
}

/// [`format_value`], written into `out`.
pub fn write_value(out: &mut impl Write, index: &TagNameIndex, value: &TagFieldData, options: FormatOptions) -> fmt::Result {
    let hex = options.hex;
    let shown = |radians: f32| options.angle_unit.shown(radians);
    match value {
        TagFieldData::String(s) | TagFieldData::LongString(s) => write!(out, "\"{s}\""),
        TagFieldData::StringId(s) | TagFieldData::OldStringId(s) => write_string_id(out, s),
        TagFieldData::TagReference(r) => write_tag_reference(out, index, r, options.unset_reference),
        TagFieldData::Data(d) => write!(out, "data [{} bytes]", d.len()),
        TagFieldData::ApiInterop(i) => match (i.descriptor(), i.address(), i.definition_address()) {
            (Some(d), Some(a), Some(da)) => write!(
                out,
                "api_interop {{ descriptor=0x{d:08X}, address=0x{a:08X}, definition_address=0x{da:08X} }}"
            ),
            _ => write!(out, "api_interop [{} bytes]", i.raw.len()),
        },

        TagFieldData::CharInteger(v) => write_int(out, i128::from(*v), u128::from(*v as u8), 2, hex),
        TagFieldData::ShortInteger(v) => write_int(out, i128::from(*v), u128::from(*v as u16), 4, hex),
        TagFieldData::LongInteger(v) => write_int(out, i128::from(*v), u128::from(*v as u32), 8, hex),
        TagFieldData::Int64Integer(v) => write_int(out, i128::from(*v), u128::from(*v as u64), 16, hex),
        TagFieldData::ByteInteger(v) => write_int(out, i128::from(*v), u128::from(*v), 2, hex),
        TagFieldData::WordInteger(v) => write_int(out, i128::from(*v), u128::from(*v), 4, hex),
        TagFieldData::DwordInteger(v) => write_int(out, i128::from(*v), u128::from(*v), 8, hex),
        TagFieldData::QwordInteger(v) => write_int(out, i128::from(*v), u128::from(*v), 16, hex),
        TagFieldData::Tag(v) => write_tag_value(out, *v),

        TagFieldData::CharEnum { value, name } => write_enum(out, i64::from(*value), name.as_deref()),
        TagFieldData::ShortEnum { value, name } => write_enum(out, i64::from(*value), name.as_deref()),
        TagFieldData::LongEnum { value, name } => write_enum(out, i64::from(*value), name.as_deref()),

        TagFieldData::ByteFlags { value, names } => write_flags(out, u64::from(*value), names, 2),
        TagFieldData::WordFlags { value, names } => write_flags(out, u64::from(*value), names, 4),
        TagFieldData::LongFlags { value, names } => write_flags(out, u64::from(*value), names, 8),

        TagFieldData::ByteBlockFlags(v) => write!(out, "0x{v:02X}"),
        TagFieldData::WordBlockFlags(v) => write!(out, "0x{v:04X}"),
        TagFieldData::LongBlockFlags(v) => write!(out, "0x{v:08X}"),

        TagFieldData::CharBlockIndex(v) | TagFieldData::CustomCharBlockIndex(v) => write_block_index(out, i64::from(*v)),
        TagFieldData::ShortBlockIndex(v) | TagFieldData::CustomShortBlockIndex(v) => write_block_index(out, i64::from(*v)),
        TagFieldData::LongBlockIndex(v) | TagFieldData::CustomLongBlockIndex(v) => write_block_index(out, i64::from(*v)),

        // Both units, the selected one first.
        TagFieldData::Angle(v) => match options.angle_unit {
            AngleUnit::Degrees => write!(out, "{:.2} deg ({v:.4} rad)", v.to_degrees()),
            AngleUnit::Radians => write!(out, "{v:.4} rad ({:.2} deg)", v.to_degrees()),
        },
        TagFieldData::Real(v) | TagFieldData::RealSlider(v) | TagFieldData::RealFraction(v) => write!(out, "{v}"),

        TagFieldData::Point2d(p) => write!(out, "{}, {}", p.x, p.y),
        TagFieldData::Rectangle2d(r) => write!(out, "{}, {}, {}, {}", r.top, r.left, r.bottom, r.right),
        TagFieldData::RealPoint2d(p) => write!(out, "x={}, y={}", p.x, p.y),
        TagFieldData::RealPoint3d(p) => write!(out, "x={}, y={}, z={}", p.x, p.y, p.z),
        TagFieldData::RealVector2d(v) => write!(out, "i={}, j={}", v.i, v.j),
        TagFieldData::RealVector3d(v) => write!(out, "i={}, j={}, k={}", v.i, v.j, v.k),
        TagFieldData::RealQuaternion(q) => write!(out, "i={}, j={}, k={}, w={}", q.i, q.j, q.k, q.w),
        // Euler angles hold radians like every other angle type.
        TagFieldData::RealEulerAngles2d(e) => write!(out, "yaw={}, pitch={}", shown(e.yaw), shown(e.pitch)),
        TagFieldData::RealEulerAngles3d(e) => {
            write!(out, "yaw={}, pitch={}, roll={}", shown(e.yaw), shown(e.pitch), shown(e.roll))
        }
        TagFieldData::RealPlane2d(p) => write!(out, "i={}, j={}, d={}", p.i, p.j, p.d),
        TagFieldData::RealPlane3d(p) => write!(out, "i={}, j={}, k={}, d={}", p.i, p.j, p.k, p.d),

        TagFieldData::RgbColor(c) => write!(out, "0x{:08X}", c.0),
        TagFieldData::ArgbColor(c) => write!(out, "0x{:08X}", c.0),
        TagFieldData::RealRgbColor(c) => write!(out, "r={}, g={}, b={}", c.red, c.green, c.blue),
        TagFieldData::RealArgbColor(c) => write!(out, "a={}, r={}, g={}, b={}", c.alpha, c.red, c.green, c.blue),
        TagFieldData::RealHsvColor(c) => write!(out, "h={}, s={}, v={}", c.hue, c.saturation, c.value),
        TagFieldData::RealAhsvColor(c) => {
            write!(out, "a={}, h={}, s={}, v={}", c.alpha, c.hue, c.saturation, c.value)
        }

        TagFieldData::ShortIntegerBounds(b) => write!(out, "{}..{}", b.lower, b.upper),
        TagFieldData::AngleBounds(b) => write!(out, "{}..{}", shown(b.lower), shown(b.upper)),
        TagFieldData::RealBounds(b) | TagFieldData::FractionBounds(b) => write!(out, "{}..{}", b.lower, b.upper),

        TagFieldData::Custom(d) => write!(out, "custom [{} bytes]", d.len()),
    }
}

/// A `tag` field's value as it is typed back: `NONE` for -1, nothing for 0,
/// the four characters when all are printable, and hex otherwise, so every
/// value survives a round trip through an edit box.
pub fn write_tag_value(out: &mut impl Write, value: u32) -> fmt::Result {
    match value {
        u32::MAX => out.write_str("NONE"),
        0 => Ok(()),
        _ if value.to_be_bytes().iter().all(|byte| (0x20..=0x7E).contains(byte)) => {
            out.write_str(&format_group_tag(value))
        }
        _ => write!(out, "0x{value:08X}"),
    }
}

/// A tag reference as `<path>.<group name>`, or `<group tag>:<path>` when
/// `index` lacks the group. A null reference, and a classic one with an empty
/// path (CE and Halo 2 keep the group bytes of an unset reference), read as
/// `unset`. The trailing NUL some on-disk paths carry is dropped.
pub fn write_tag_reference(
    out: &mut impl Write,
    index: &TagNameIndex,
    reference: &TagReferenceData,
    unset: &str,
) -> fmt::Result {
    let Some((group_tag, raw_path)) = &reference.group_tag_and_name else {
        return out.write_str(unset);
    };
    let path = raw_path.trim_end_matches('\u{0}');
    if path.trim().is_empty() {
        return out.write_str(unset);
    }
    match index.name_for(*group_tag) {
        Some(name) => write!(out, "{path}.{name}"),
        None => write!(out, "{}:{path}", format_group_tag(*group_tag)),
    }
}

/// One value as JSON ([`TagFieldData::to_json_with`]), with a tag reference
/// spelled as [`write_tag_reference`] spells it and an unset one as `null`.
pub fn value_to_json(index: &TagNameIndex, value: &TagFieldData) -> Value {
    value.to_json_with(|group_tag, path| {
        let reference = TagReferenceData { group_tag_and_name: Some((group_tag, path.to_owned())) };
        let mut text = String::new();
        let _ = write_tag_reference(&mut text, index, &reference, "");
        if text.is_empty() { Value::Null } else { Value::String(text) }
    })
}

fn write_string_id(out: &mut impl Write, s: &StringIdData) -> fmt::Result {
    if s.string.is_empty() {
        out.write_str("NONE")
    } else {
        write!(out, "\"{}\"", s.string)
    }
}

fn write_int(out: &mut impl Write, signed: i128, hex_value: u128, width: usize, hex: bool) -> fmt::Result {
    if hex {
        write!(out, "0x{hex_value:0width$X}")
    } else {
        write!(out, "{signed}")
    }
}

fn write_enum(out: &mut impl Write, value: i64, name: Option<&str>) -> fmt::Result {
    match name {
        Some(name) => write!(out, "{value} ({name})"),
        None => write!(out, "{value}"),
    }
}

fn write_flags(out: &mut impl Write, value: u64, names: &[(u32, String)], hex_width: usize) -> fmt::Result {
    if names.is_empty() {
        write!(out, "0x{value:0hex_width$X} (none set)")
    } else {
        let joined = names.iter().map(|(_, name)| name.as_str()).collect::<Vec<_>>().join(", ");
        write!(out, "0x{value:0hex_width$X} [{joined}]")
    }
}

fn write_block_index(out: &mut impl Write, value: i64) -> fmt::Result {
    if value == -1 {
        out.write_str("NONE")
    } else {
        write!(out, "{value}")
    }
}

#[cfg(test)]
mod tests;
