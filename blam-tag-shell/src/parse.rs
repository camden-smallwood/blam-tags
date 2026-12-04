//! Parse CLI-flavored strings into [`TagFieldData`] values.
//!
//! All textual parsing of tag-field values lives here — the library
//! offers only typed mutation via [`blam_tags::TagFieldMut::set`]. The shell
//! reads what the user typed, parses it into the right `TagFieldData`
//! variant for the field's schema type, and hands it to `set`.
//!
//! Conventions (CLI shell-only — not part of the on-disk format):
//! - `none` (case-insensitive) on `tag_reference`/`*_block_index`/
//!   `api_interop` means the canonical empty/sentinel value.
//! - Integer masks on `*_flags` / `*_block_flags` accept `0x…` hex or
//!   plain decimal.
//! - Enums accept either a variant name or a raw integer. A name is matched
//!   the way the engine matches option names (the stored name, else the
//!   one option whose shown name or `{alias}` it is), then ignoring case.
//! - Numbers too wide for the field are refused, never truncated.
//! - `tag_reference` accepts the canonical filename form
//!   `<path>.<group_name>` (e.g. `objects\characters\elite\elite.biped`)
//!   or the legacy `GROUP:path` form (e.g. `hlmt:objects\...`). Tag paths
//!   use `\`; a `/` typed in the path is stored as `\`.
//! - `api_interop` accepts `reset`/`none` or a `desc,addr,def_addr`
//!   triple of u32 values (decimal or `0x…` hex).
//!
//! Entry point: [`parse_field_value`] turns a string into a typed
//! [`TagFieldData`]. Callers do `field.set(value)` themselves once
//! they're on the mutable side — splitting the two halves keeps the
//! borrow checker happy when the caller is also working with
//! `&mut CliContext`.

use std::fmt;

use blam_tags::{
    parse_group_tag, ApiInteropData, StringIdData, TagField, TagFieldData, TagFieldType,
    TagOptions, TagReferenceData, TagSetError,
};

use crate::context::CliContext;

/// Errors emitted by the shell-side parser. The library's
/// [`TagSetError`] is wrapped here for the typed-mutation tail; raw
/// parse failures get their own variant.
#[derive(Debug)]
pub enum ParseError {
    /// The input string didn't match the expected shape for this
    /// field's schema type.
    Bad(String),
    /// The library rejected the typed value (container field type, or
    /// a type mismatch we should never see from this parser).
    Set(TagSetError),
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bad(msg) => f.write_str(msg),
            Self::Set(TagSetError::NotAssignable) => {
                f.write_str("cannot set container field types directly")
            }
            Self::Set(TagSetError::TypeMismatch { expected, got }) => {
                write!(f, "type mismatch: expected {expected}, got {got}")
            }
            Self::Set(other) => write!(f, "{other}"),
        }
    }
}

impl std::error::Error for ParseError {}

impl From<TagSetError> for ParseError {
    fn from(e: TagSetError) -> Self { Self::Set(e) }
}

fn bad(msg: impl Into<String>) -> ParseError { ParseError::Bad(msg.into()) }

/// Parse `input` into the [`TagFieldData`] variant matching this
/// field's schema type, without committing. Useful for `set --dry-run`
/// and any other "validate before mutating" workflow. `ctx` provides
/// the [`crate::tag_index::TagIndex`] used to resolve `<path>.<group_name>`
/// tag references.
pub fn parse_field_value(
    ctx: &CliContext,
    field: &TagField<'_>,
    input: &str,
) -> Result<TagFieldData, ParseError> {
    parse_value(ctx, field, input)
}

fn parse_value(
    ctx: &CliContext,
    field: &TagField<'_>,
    input: &str,
) -> Result<TagFieldData, ParseError> {
    match field.field_type() {
        TagFieldType::CharInteger => Ok(TagFieldData::CharInteger(
            input.parse().map_err(|_| bad("expected i8"))?,
        )),
        TagFieldType::ShortInteger => Ok(TagFieldData::ShortInteger(
            input.parse().map_err(|_| bad("expected i16"))?,
        )),
        TagFieldType::LongInteger => Ok(TagFieldData::LongInteger(
            input.parse().map_err(|_| bad("expected i32"))?,
        )),
        TagFieldType::Int64Integer => Ok(TagFieldData::Int64Integer(
            input.parse().map_err(|_| bad("expected i64"))?,
        )),
        TagFieldType::ByteInteger => Ok(TagFieldData::ByteInteger(
            input.parse().map_err(|_| bad("expected u8"))?,
        )),
        TagFieldType::WordInteger => Ok(TagFieldData::WordInteger(
            input.parse().map_err(|_| bad("expected u16"))?,
        )),
        TagFieldType::DwordInteger => Ok(TagFieldData::DwordInteger(
            input.parse().map_err(|_| bad("expected u32"))?,
        )),
        TagFieldType::QwordInteger => Ok(TagFieldData::QwordInteger(
            input.parse().map_err(|_| bad("expected u64"))?,
        )),
        TagFieldType::Tag => Ok(TagFieldData::Tag(
            parse_group_tag(input).ok_or_else(|| bad("group tag must be 1..=4 ASCII chars"))?,
        )),

        TagFieldType::Angle => Ok(TagFieldData::Angle(
            input.parse().map_err(|_| bad("expected f32"))?,
        )),
        TagFieldType::Real => Ok(TagFieldData::Real(
            input.parse().map_err(|_| bad("expected f32"))?,
        )),
        TagFieldType::RealSlider => Ok(TagFieldData::RealSlider(
            input.parse().map_err(|_| bad("expected f32"))?,
        )),
        TagFieldType::RealFraction => Ok(TagFieldData::RealFraction(
            input.parse().map_err(|_| bad("expected f32"))?,
        )),

        TagFieldType::CharEnum => Ok(TagFieldData::CharEnum {
            value: narrow(parse_enum_value(field, input)?, "char enum")?,
            name: None,
        }),
        TagFieldType::ShortEnum => Ok(TagFieldData::ShortEnum {
            value: narrow(parse_enum_value(field, input)?, "short enum")?,
            name: None,
        }),
        TagFieldType::LongEnum => Ok(TagFieldData::LongEnum {
            value: parse_enum_value(field, input)?,
            name: None,
        }),

        TagFieldType::ByteFlags => Ok(TagFieldData::ByteFlags {
            value: narrow(parse_int_mask(input)?, "8-bit flags")?,
            names: Vec::new(),
        }),
        TagFieldType::WordFlags => Ok(TagFieldData::WordFlags {
            value: narrow(parse_int_mask(input)?, "16-bit flags")?,
            names: Vec::new(),
        }),
        TagFieldType::LongFlags => Ok(TagFieldData::LongFlags {
            value: long_mask(parse_int_mask(input)?)?,
            names: Vec::new(),
        }),

        TagFieldType::ByteBlockFlags => {
            Ok(TagFieldData::ByteBlockFlags(narrow(parse_int_mask(input)?, "8-bit flags")?))
        }
        TagFieldType::WordBlockFlags => {
            Ok(TagFieldData::WordBlockFlags(narrow(parse_int_mask(input)?, "16-bit flags")?))
        }
        TagFieldType::LongBlockFlags => {
            Ok(TagFieldData::LongBlockFlags(long_mask(parse_int_mask(input)?)?))
        }

        TagFieldType::CharBlockIndex => {
            Ok(TagFieldData::CharBlockIndex(narrow(parse_block_index(input)?, "char block index")?))
        }
        TagFieldType::CustomCharBlockIndex => Ok(TagFieldData::CustomCharBlockIndex(narrow(
            parse_block_index(input)?,
            "char block index",
        )?)),
        TagFieldType::ShortBlockIndex => Ok(TagFieldData::ShortBlockIndex(narrow(
            parse_block_index(input)?,
            "short block index",
        )?)),
        TagFieldType::CustomShortBlockIndex => Ok(TagFieldData::CustomShortBlockIndex(narrow(
            parse_block_index(input)?,
            "short block index",
        )?)),
        TagFieldType::LongBlockIndex => Ok(TagFieldData::LongBlockIndex(parse_block_index(input)?)),
        TagFieldType::CustomLongBlockIndex => Ok(TagFieldData::CustomLongBlockIndex(parse_block_index(input)?)),

        TagFieldType::String => Ok(TagFieldData::String(input.to_string())),
        TagFieldType::LongString => Ok(TagFieldData::LongString(input.to_string())),

        TagFieldType::StringId => Ok(TagFieldData::StringId(StringIdData { string: input.to_string() })),
        TagFieldType::OldStringId => Ok(TagFieldData::OldStringId(StringIdData { string: input.to_string() })),

        TagFieldType::TagReference => Ok(TagFieldData::TagReference(parse_tag_reference(ctx, input)?)),

        TagFieldType::Data => Err(bad("parsing 'data' fields from a string is not supported")),

        TagFieldType::Struct
        | TagFieldType::Block
        | TagFieldType::Array
        | TagFieldType::PageableResource => Err(ParseError::Set(TagSetError::NotAssignable)),

        TagFieldType::ApiInterop => Ok(TagFieldData::ApiInterop(parse_api_interop(input)?)),

        TagFieldType::VertexBuffer => {
            Err(bad("parsing vertex_buffer fields is not supported"))
        }

        ty => Err(bad(format!(
            "parsing field type {:?} from a string is not supported",
            ty,
        ))),
    }
}

/// Fit a parsed number into a field's storage, refusing one that does not
/// fit rather than truncating it to some other value.
fn narrow<T: TryFrom<N>, N: Copy + fmt::Display>(n: N, what: &str) -> Result<T, ParseError> {
    T::try_from(n).map_err(|_| bad(format!("{n} does not fit a {what}")))
}

/// A 32-bit mask, typed either as its bit pattern (`0xFFFFFFFF`) or as the
/// signed value it is stored as (`-1`).
fn long_mask(n: i64) -> Result<i32, ParseError> {
    u32::try_from(n)
        .map(|bits| bits as i32)
        .or_else(|_| i32::try_from(n))
        .map_err(|_| bad(format!("{n} does not fit 32-bit flags")))
}

fn parse_enum_value(field: &TagField<'_>, input: &str) -> Result<i32, ParseError> {
    if let Ok(n) = input.parse::<i64>() {
        return narrow(n, "long enum");
    }
    // Option names carry markup, so the engine decides which option a name
    // means. Ignoring case is the shell's own convenience, taken only when
    // it is unambiguous.
    if let Some(index) = field.option_index(input) {
        return narrow(index, "long enum");
    }
    if let Some(TagOptions::Enum { names, .. }) = field.options() {
        let mut matching = names.iter().enumerate().filter(|(_, name)| {
            name.eq_ignore_ascii_case(input)
                || blam_tags::option_display_name(name).eq_ignore_ascii_case(input)
        });
        if let (Some((i, _)), None) = (matching.next(), matching.next()) {
            return narrow(i, "long enum");
        }
    }
    Err(bad(format!("enum option '{}' not found", input)))
}

fn parse_int_mask(s: &str) -> Result<i64, ParseError> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        i64::from_str_radix(hex, 16).map_err(|_| bad("expected hex integer"))
    } else {
        s.parse::<i64>().map_err(|_| bad("expected integer"))
    }
}

fn parse_block_index(s: &str) -> Result<i32, ParseError> {
    if s.eq_ignore_ascii_case("none") {
        return Ok(-1);
    }
    s.parse().map_err(|_| bad("expected a 32-bit integer or 'none'"))
}

/// Parse an api_interop payload.
///
/// - `reset` / `none` → BCS's canonical reset pattern
///   (`{ 0, UINT_MAX, 0 }`). The usual way to scrub runtime handles
///   out of a tag before committing it.
/// - `0xDESCRIPTOR,0xADDRESS,0xDEFINITION_ADDRESS` → verbatim triple
///   (each field a 32-bit integer, decimal or `0x` hex).
fn parse_api_interop(s: &str) -> Result<ApiInteropData, ParseError> {
    let trimmed = s.trim();
    if trimmed.eq_ignore_ascii_case("reset") || trimmed.eq_ignore_ascii_case("none") {
        return Ok(ApiInteropData::reset());
    }

    let parts: Vec<&str> = trimmed.split(',').map(str::trim).collect();
    if parts.len() != 3 {
        return Err(bad(
            "api_interop format: 'reset', or 'descriptor,address,definition_address' (each u32, decimal or 0x…)",
        ));
    }
    let one = |p: &str| -> Result<u32, ParseError> {
        let (radix, body) = match p.strip_prefix("0x").or_else(|| p.strip_prefix("0X")) {
            Some(hex) => (16, hex),
            None => (10, p),
        };
        u32::from_str_radix(body, radix)
            .map_err(|_| bad("expected u32 (decimal or 0x hex)"))
    };
    let descriptor = one(parts[0])?;
    let address = one(parts[1])?;
    let definition_address = one(parts[2])?;

    let mut raw = Vec::with_capacity(12);
    raw.extend_from_slice(&descriptor.to_le_bytes());
    raw.extend_from_slice(&address.to_le_bytes());
    raw.extend_from_slice(&definition_address.to_le_bytes());
    Ok(ApiInteropData { raw, endian: blam_tags::Endian::Le })
}

fn parse_tag_reference(ctx: &CliContext, s: &str) -> Result<TagReferenceData, ParseError> {
    if s.eq_ignore_ascii_case("none") || s.is_empty() {
        return Ok(TagReferenceData { group_tag_and_name: None });
    }

    // Preferred form: `<path>.<group_name>` — e.g.
    // `objects\characters\elite\elite.biped`. Split on the *last* `.`
    // so paths with literal `.` characters still work, then resolve
    // the trailing identifier to a group tag via the loaded TagIndex.
    if let Some((path, name)) = s.rsplit_once('.')
        && let Some(group_tag) = ctx.tag_index.group_tag_for(name) {
            return Ok(TagReferenceData { group_tag_and_name: Some((group_tag, tag_path(path))) });
        }

    // Legacy form: `<group_tag>:<path>`. Kept as a fallback for
    // scripts that still use the wire-style group-tag-prefixed form.
    if let Some((group_str, path)) = s.split_once(':') {
        let group_tag = parse_group_tag(group_str)
            .ok_or_else(|| bad("group tag must be 1..=4 ASCII chars"))?;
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

    #[test]
    fn a_long_mask_takes_its_bit_pattern_or_its_signed_value() {
        assert_eq!(long_mask(0xFFFF_FFFF).unwrap(), -1);
        assert_eq!(long_mask(-1).unwrap(), -1);
        assert!(long_mask(0x1_0000_0000).is_err());
    }

    #[test]
    fn a_typed_tag_path_is_stored_with_backslashes() {
        assert_eq!(tag_path("objects/characters/elite/elite"), "objects\\characters\\elite\\elite");
        assert_eq!(tag_path("objects\\weapons\\rifle"), "objects\\weapons\\rifle");
    }
}
