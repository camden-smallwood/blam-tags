//! Text typed by a person, parsed into the [`TagFieldData`] a field stores.
//!
//! The library offers only typed mutation ([`crate::TagFieldMut::set`]); a
//! front end reads what was typed, parses it here for the field's schema
//! type, and hands the value to `set`. The spellings are the ones
//! [`super::format_value`] writes, plus a few conveniences:
//!
//! - `none` (any case) on a tag reference or a block index is the empty
//!   value.
//! - Flags and block flags take a mask as `0x…` hex or decimal.
//! - A `tag` field takes `NONE`, nothing (zero), `0x` and eight hex digits,
//!   or a 1-4 character group tag.
//! - An enum takes an option name or an integer. A name is matched the way
//!   the engine matches option names ([`TagField::option_index`]), then by
//!   the one option whose stored or shown name it is, ignoring case.
//! - A number too wide for the field is refused, never truncated.
//! - A tag reference is `<path>.<group name>` or `<group tag>:<path>`; a `/`
//!   typed in the path is stored as `\`.
//! - `api_interop` takes `reset`/`none` or a `descriptor,address,
//!   definition_address` triple (each 32-bit, decimal or `0x…`).

use std::fmt;

use super::TagNameIndex;
use crate::{
    option_display_name, parse_group_tag, ApiInteropData, StringIdData, TagField, TagFieldData,
    TagFieldType, TagOptions, TagReferenceData,
};

/// Why typed text could not become a field's value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParseError {
    /// The text does not have the shape this field type takes.
    Bad(String),
    /// The field is a container (struct, block, array, resource), which has
    /// no value of its own to set.
    NotAssignable,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bad(message) => f.write_str(message),
            Self::NotAssignable => f.write_str("cannot set container field types directly"),
        }
    }
}

impl std::error::Error for ParseError {}

fn bad(message: impl Into<String>) -> ParseError {
    ParseError::Bad(message.into())
}

/// `input` as the value `field` stores, without setting it. `index` names
/// the group of a `<path>.<group name>` reference.
pub fn parse_value(index: &TagNameIndex, field: &TagField<'_>, input: &str) -> Result<TagFieldData, ParseError> {
    match field.field_type() {
        TagFieldType::CharInteger => Ok(TagFieldData::CharInteger(input.parse().map_err(|_| bad("expected i8"))?)),
        TagFieldType::ShortInteger => Ok(TagFieldData::ShortInteger(input.parse().map_err(|_| bad("expected i16"))?)),
        TagFieldType::LongInteger => Ok(TagFieldData::LongInteger(input.parse().map_err(|_| bad("expected i32"))?)),
        TagFieldType::Int64Integer => Ok(TagFieldData::Int64Integer(input.parse().map_err(|_| bad("expected i64"))?)),
        TagFieldType::ByteInteger => Ok(TagFieldData::ByteInteger(input.parse().map_err(|_| bad("expected u8"))?)),
        TagFieldType::WordInteger => Ok(TagFieldData::WordInteger(input.parse().map_err(|_| bad("expected u16"))?)),
        TagFieldType::DwordInteger => Ok(TagFieldData::DwordInteger(input.parse().map_err(|_| bad("expected u32"))?)),
        TagFieldType::QwordInteger => Ok(TagFieldData::QwordInteger(input.parse().map_err(|_| bad("expected u64"))?)),
        TagFieldType::Tag => Ok(TagFieldData::Tag(parse_tag_value(input).ok_or_else(|| {
            bad("group tag must be 1..=4 ASCII chars or 0x followed by 8 hex digits")
        })?)),

        TagFieldType::Angle => Ok(TagFieldData::Angle(input.parse().map_err(|_| bad("expected f32"))?)),
        TagFieldType::Real => Ok(TagFieldData::Real(input.parse().map_err(|_| bad("expected f32"))?)),
        TagFieldType::RealSlider => Ok(TagFieldData::RealSlider(input.parse().map_err(|_| bad("expected f32"))?)),
        TagFieldType::RealFraction => Ok(TagFieldData::RealFraction(input.parse().map_err(|_| bad("expected f32"))?)),

        TagFieldType::CharEnum => Ok(TagFieldData::CharEnum {
            value: narrow(parse_enum_value(field, input)?, "char enum")?,
            name: None,
        }),
        TagFieldType::ShortEnum => Ok(TagFieldData::ShortEnum {
            value: narrow(parse_enum_value(field, input)?, "short enum")?,
            name: None,
        }),
        TagFieldType::LongEnum => Ok(TagFieldData::LongEnum { value: parse_enum_value(field, input)?, name: None }),

        TagFieldType::ByteFlags => Ok(TagFieldData::ByteFlags {
            value: narrow(parse_int_mask(input)?, "8-bit flags")?,
            names: Vec::new(),
        }),
        TagFieldType::WordFlags => Ok(TagFieldData::WordFlags {
            value: narrow(parse_int_mask(input)?, "16-bit flags")?,
            names: Vec::new(),
        }),
        TagFieldType::LongFlags => {
            Ok(TagFieldData::LongFlags { value: long_mask(parse_int_mask(input)?)?, names: Vec::new() })
        }

        TagFieldType::ByteBlockFlags => Ok(TagFieldData::ByteBlockFlags(narrow(parse_int_mask(input)?, "8-bit flags")?)),
        TagFieldType::WordBlockFlags => {
            Ok(TagFieldData::WordBlockFlags(narrow(parse_int_mask(input)?, "16-bit flags")?))
        }
        TagFieldType::LongBlockFlags => Ok(TagFieldData::LongBlockFlags(long_mask(parse_int_mask(input)?)?)),

        TagFieldType::CharBlockIndex => {
            Ok(TagFieldData::CharBlockIndex(narrow(parse_block_index(input)?, "char block index")?))
        }
        TagFieldType::CustomCharBlockIndex => {
            Ok(TagFieldData::CustomCharBlockIndex(narrow(parse_block_index(input)?, "char block index")?))
        }
        TagFieldType::ShortBlockIndex => {
            Ok(TagFieldData::ShortBlockIndex(narrow(parse_block_index(input)?, "short block index")?))
        }
        TagFieldType::CustomShortBlockIndex => {
            Ok(TagFieldData::CustomShortBlockIndex(narrow(parse_block_index(input)?, "short block index")?))
        }
        TagFieldType::LongBlockIndex => Ok(TagFieldData::LongBlockIndex(parse_block_index(input)?)),
        TagFieldType::CustomLongBlockIndex => Ok(TagFieldData::CustomLongBlockIndex(parse_block_index(input)?)),

        TagFieldType::String => Ok(TagFieldData::String(fixed_string(input, 32)?)),
        TagFieldType::LongString => Ok(TagFieldData::LongString(fixed_string(input, 256)?)),

        TagFieldType::StringId => Ok(TagFieldData::StringId(StringIdData { string: input.to_owned() })),
        TagFieldType::OldStringId => Ok(TagFieldData::OldStringId(StringIdData { string: input.to_owned() })),

        TagFieldType::TagReference => Ok(TagFieldData::TagReference(parse_tag_reference(index, input)?)),

        TagFieldType::Data => Err(bad("parsing 'data' fields from a string is not supported")),

        TagFieldType::Struct | TagFieldType::Block | TagFieldType::Array | TagFieldType::PageableResource => {
            Err(ParseError::NotAssignable)
        }

        TagFieldType::ApiInterop => Ok(TagFieldData::ApiInterop(parse_api_interop(input)?)),

        TagFieldType::VertexBuffer => Err(bad("parsing vertex_buffer fields is not supported")),

        ty => Err(bad(format!("parsing field type {ty:?} from a string is not supported"))),
    }
}

/// Text for a fixed `size`-byte string field, which keeps a NUL: anything
/// longer would be cut on save while `set` reported the whole text.
fn fixed_string(input: &str, size: usize) -> Result<String, ParseError> {
    if input.len() >= size {
        return Err(bad(format!(
            "at most {} bytes fit this string field, got {}",
            size.saturating_sub(1),
            input.len()
        )));
    }
    Ok(input.to_owned())
}

/// `value` in the field's storage type, or an error naming the field kind.
/// A number that does not fit is refused rather than wrapped: 200 in a char
/// block index used to be written as -56.
fn narrow<T: TryFrom<N>, N: Copy + fmt::Display>(value: N, what: &str) -> Result<T, ParseError> {
    T::try_from(value).map_err(|_| bad(format!("{value} does not fit a {what}")))
}

/// A 32-bit mask, typed either as its bit pattern (`0xFFFFFFFF`) or as the
/// signed value it is stored as (`-1`).
fn long_mask(value: i64) -> Result<u32, ParseError> {
    u32::try_from(value)
        .or_else(|_| i32::try_from(value).map(|signed| signed as u32))
        .map_err(|_| bad(format!("{value} does not fit 32-bit flags")))
}

fn parse_enum_value(field: &TagField<'_>, input: &str) -> Result<i32, ParseError> {
    if let Ok(value) = input.parse::<i64>() {
        return narrow(value, "long enum");
    }
    // Option names carry markup, so the engine decides which option a name
    // means. Ignoring case is a convenience, taken only when it is
    // unambiguous.
    if let Some(index) = field.option_index(input) {
        return narrow(index, "long enum");
    }
    if let Some(TagOptions::Enum { names, .. }) = field.options() {
        let mut matching = names
            .iter()
            .enumerate()
            .filter(|(_, name)| name.eq_ignore_ascii_case(input) || option_display_name(name).eq_ignore_ascii_case(input));
        if let (Some((index, _)), None) = (matching.next(), matching.next()) {
            return narrow(index, "long enum");
        }
    }
    Err(bad(format!("enum option '{input}' not found")))
}

/// A `tag` field, in every spelling [`super::write_tag_value`] writes: `NONE`
/// (any case) for -1, nothing for 0, `0x` and eight hex digits (too long to
/// be a group tag, so the two never collide), and otherwise one to four
/// characters.
pub fn parse_tag_value(input: &str) -> Option<u32> {
    if input.eq_ignore_ascii_case("none") {
        return Some(u32::MAX);
    }
    if input.is_empty() {
        return Some(0);
    }
    if let Some(hex) = input.strip_prefix("0x").or_else(|| input.strip_prefix("0X"))
        && hex.len() == 8
    {
        return u32::from_str_radix(hex, 16).ok();
    }
    parse_group_tag(input)
}

fn parse_int_mask(input: &str) -> Result<i64, ParseError> {
    if let Some(hex) = input.strip_prefix("0x").or_else(|| input.strip_prefix("0X")) {
        i64::from_str_radix(hex, 16).map_err(|_| bad("expected hex integer"))
    } else {
        input.parse::<i64>().map_err(|_| bad("expected integer"))
    }
}

fn parse_block_index(input: &str) -> Result<i32, ParseError> {
    if input.eq_ignore_ascii_case("none") {
        return Ok(-1);
    }
    input.parse().map_err(|_| bad("expected a 32-bit integer or 'none'"))
}

/// An api_interop payload: `reset`/`none` is the canonical reset pattern
/// (`{ 0, UINT_MAX, 0 }`), the usual way to scrub runtime handles out of a
/// tag; otherwise a `descriptor,address,definition_address` triple.
fn parse_api_interop(input: &str) -> Result<ApiInteropData, ParseError> {
    let trimmed = input.trim();
    if trimmed.eq_ignore_ascii_case("reset") || trimmed.eq_ignore_ascii_case("none") {
        return Ok(ApiInteropData::reset());
    }

    let parts: Vec<&str> = trimmed.split(',').map(str::trim).collect();
    let [descriptor, address, definition_address] = parts.as_slice() else {
        return Err(bad(
            "api_interop format: 'reset', or 'descriptor,address,definition_address' (each u32, decimal or 0x…)",
        ));
    };
    let one = |part: &str| -> Result<u32, ParseError> {
        let (radix, body) = match part.strip_prefix("0x").or_else(|| part.strip_prefix("0X")) {
            Some(hex) => (16, hex),
            None => (10, part),
        };
        u32::from_str_radix(body, radix).map_err(|_| bad("expected u32 (decimal or 0x hex)"))
    };
    let mut raw = Vec::with_capacity(12);
    raw.extend_from_slice(&one(descriptor)?.to_le_bytes());
    raw.extend_from_slice(&one(address)?.to_le_bytes());
    raw.extend_from_slice(&one(definition_address)?.to_le_bytes());
    Ok(ApiInteropData { raw, endian: crate::Endian::Le })
}

/// A tag reference as typed: `none` or nothing, `<path>.<group name>` (split
/// on the last `.`, so a path may hold dots), or `<group tag>:<path>`.
pub fn parse_tag_reference(index: &TagNameIndex, input: &str) -> Result<TagReferenceData, ParseError> {
    if input.eq_ignore_ascii_case("none") || input.is_empty() {
        return Ok(TagReferenceData { group_tag_and_name: None });
    }
    if let Some((path, name)) = input.rsplit_once('.')
        && let Some(group_tag) = index.group_tag_for(name)
    {
        return Ok(TagReferenceData { group_tag_and_name: Some((group_tag, tag_path(path))) });
    }
    if let Some((group, path)) = input.split_once(':') {
        let group_tag = parse_group_tag(group).ok_or_else(|| bad("group tag must be 1..=4 ASCII chars"))?;
        return Ok(TagReferenceData { group_tag_and_name: Some((group_tag, tag_path(path))) });
    }
    Err(bad(
        "tag reference format: <path>.<group_name> (e.g. objects\\characters\\elite\\elite.biped), \
         or legacy <group_tag>:<path>, or 'none'",
    ))
}

/// A typed tag path as a tag stores it: tag paths separate with `\`, and a
/// `/` typed from habit would otherwise be written into the tag verbatim.
fn tag_path(path: &str) -> String {
    path.replace('/', "\\")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_number_too_wide_for_the_field_is_refused_rather_than_truncated() {
        assert!(narrow::<i8, i64>(300, "char enum").is_err());
        assert!(narrow::<i8, i32>(200, "char block index").is_err());
        assert!(narrow::<u8, i64>(0x1FF, "8-bit flags").is_err());
        assert_eq!(narrow::<i8, i32>(-1, "char block index").unwrap(), -1);
        assert_eq!(narrow::<u8, i64>(0xFF, "8-bit flags").unwrap(), 0xFF);
    }

    /// Each integer, flags, enum and block-index field takes exactly its
    /// type's range through [`parse_value`], the ends included, and refuses
    /// one past either end rather than wrapping.
    #[test]
    fn parse_value_takes_each_fields_range_and_refuses_one_past_it() {
        let dir = crate::test_kits::TempDir::new("blam-tags-parse-ranges");
        let kinds = [
            "char_integer", "short_integer", "long_integer", "byte_integer", "word_integer", "dword_integer",
            "byte_flags", "word_flags", "long_flags", "char_enum", "short_enum", "char_block_index",
            "short_block_index",
        ];
        let fields: Vec<serde_json::Value> = kinds
            .iter()
            .map(|kind| match *kind {
                "byte_flags" | "word_flags" | "long_flags" | "char_enum" | "short_enum" => {
                    serde_json::json!({"type": kind, "name": kind, "definition": "options"})
                }
                "char_block_index" | "short_block_index" => {
                    serde_json::json!({"type": kind, "name": kind, "definition": "root_block"})
                }
                _ => serde_json::json!({"type": kind, "name": kind}),
            })
            .chain([serde_json::json!({"type": "terminator", "name": null})])
            .collect();
        let size: usize = kinds
            .iter()
            .map(|kind| match *kind {
                "char_integer" | "byte_integer" | "byte_flags" | "char_enum" | "char_block_index" => 1,
                "short_integer" | "word_integer" | "word_flags" | "short_enum" | "short_block_index" => 2,
                _ => 4,
            })
            .sum();
        let schema = serde_json::json!({
            "name": "range_probe",
            "tag": "rngp",
            "version": 1,
            "flags": 0,
            "block": "root_block",
            "blocks": {"root_block": {"max_count": 1, "max_count_string": "1", "struct": "root"}},
            "structs": {"root": {"guid": format!("{:032x}", 1), "size": size, "size_string": "", "flags": 0, "fields": fields}},
            "enums_flags": {"options": {"options": ["a", "b"]}},
        });
        let path = dir.join("range_probe.json");
        std::fs::write(&path, serde_json::to_vec(&schema).unwrap()).unwrap();
        let tag = crate::TagFile::new(&path).unwrap_or_else(|error| panic!("build {}: {error}", path.display()));
        let index = TagNameIndex::default();
        let parse = |name: &str, input: &str| {
            let root = tag.root();
            let field = root.field(name).unwrap_or_else(|| panic!("no {name}"));
            parse_value(&index, &field, input)
        };
        for (name, low, high, below, above) in [
            ("char_integer", "-128", "127", "-129", "128"),
            ("short_integer", "-32768", "32767", "-32769", "32768"),
            ("long_integer", "-2147483648", "2147483647", "-2147483649", "2147483648"),
            ("byte_integer", "0", "255", "-1", "256"),
            ("word_integer", "0", "65535", "-1", "65536"),
            ("dword_integer", "0", "4294967295", "-1", "4294967296"),
            ("byte_flags", "0", "0xFF", "-1", "0x100"),
            ("word_flags", "0", "0xFFFF", "-1", "0x10000"),
            ("long_flags", "-2147483648", "0xFFFFFFFF", "-2147483649", "0x100000000"),
            ("char_enum", "-128", "127", "-129", "128"),
            ("short_enum", "-32768", "32767", "-32769", "32768"),
            ("char_block_index", "-128", "127", "-129", "128"),
            ("short_block_index", "-32768", "32767", "-32769", "32768"),
        ] {
            for input in [low, high] {
                assert!(parse(name, input).is_ok(), "{name} refused {input}");
            }
            for input in [below, above] {
                assert!(parse(name, input).is_err(), "{name} took {input}");
            }
        }
        assert_eq!(parse("short_block_index", "none").unwrap(), TagFieldData::ShortBlockIndex(-1));
        assert_eq!(parse("word_flags", "0xFFFF").unwrap(), TagFieldData::WordFlags { value: u16::MAX, names: Vec::new() });
        assert_eq!(parse("long_flags", "0xFFFFFFFF").unwrap(), TagFieldData::LongFlags { value: u32::MAX, names: Vec::new() });
    }

    #[test]
    fn a_long_mask_takes_its_bit_pattern_or_its_signed_value() {
        assert_eq!(long_mask(0xFFFF_FFFF).unwrap(), u32::MAX);
        assert_eq!(long_mask(-1).unwrap(), u32::MAX);
        assert!(long_mask(0x1_0000_0000).is_err());
    }

    #[test]
    fn a_string_too_long_for_its_field_is_refused() {
        assert!(fixed_string(&"x".repeat(31), 32).is_ok());
        assert!(fixed_string(&"x".repeat(32), 32).is_err(), "no room left for the NUL");
        assert!(fixed_string(&"x".repeat(256), 256).is_err());
    }

    #[test]
    fn a_tag_value_reads_back_from_its_own_text() {
        // Not 0x20202020: `write_tag_value` writes four spaces as the group
        // tag, which `format_group_tag` trims to nothing, so it reads back as 0.
        for tag in [0, 0xFFFF_FFFF, u32::from_be_bytes(*b"bipd"), u32::from_be_bytes(*b"mo  "), 0x0102_0304] {
            let mut text = String::new();
            super::super::write_tag_value(&mut text, tag).unwrap();
            assert_eq!(parse_tag_value(&text), Some(tag), "{tag:#010X} as {text:?}");
        }
        assert_eq!(parse_tag_value("0x00000000"), Some(0));
        assert_eq!(parse_tag_value("none"), Some(u32::MAX));
    }

    #[test]
    fn a_typed_tag_path_is_stored_with_backslashes() {
        assert_eq!(tag_path("objects/characters/elite/elite"), "objects\\characters\\elite\\elite");
        assert_eq!(tag_path("objects\\weapons\\rifle"), "objects\\weapons\\rifle");
        let reference = parse_tag_reference(&TagNameIndex::default(), "bipd:objects/elite").unwrap();
        assert_eq!(reference.group_tag_and_name, Some((u32::from_be_bytes(*b"bipd"), "objects\\elite".to_owned())));
    }
}
