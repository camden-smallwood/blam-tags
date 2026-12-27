//! Reading a tag's fields where the tag's own methods (`TagStruct`'s
//! `elements`, `has_flag`, `reference`, …) do not reach: an object's inherited
//! block and its other fields, several fields of one name, and function-slot
//! options.

use blam_tags::{TagFieldData, TagFile, TagStruct};

/// The function slot an `A out` to `D out` option names (a Halo CE change
/// color's `A` to `D`, a Halo 2 one's `primary` to `quaternary`), 0 to 3:
/// none for `none`, for a number its list does not name, and for no field.
pub fn function_slot(
    field: Option<blam_tags::TagField<'_>>,
) -> Option<usize> {
    let Some(blam_tags::TagOptions::Enum { names, current }) = field?.options() else {
        return None;
    };
    let held = names.get(usize::try_from(current?).ok()?)?;
    match blam_tags::option_display_name(held).as_ref() {
        "A out" | "A" | "primary" | "alpha" => Some(0),
        "B out" | "B" | "secondary" | "beta" => Some(1),
        "C out" | "C" | "tertiary" | "gamma" => Some(2),
        "D out" | "D" | "quaternary" | "delta" => Some(3),
        _ => None,
    }
}

/// [`function_slot`] of `holder`'s field `name`.
pub fn function_slot_of(
    holder: TagStruct<'_>,
    name: &str,
) -> Option<usize> {
    function_slot(holder.field(name))
}

/// Whether `option` is set in any of `holder`'s fields named `name`: a
/// struct can hold more than one (a shader's own `flags` beside its
/// kind's), whose options don't repeat.
pub fn has_flag_in_any(
    holder: TagStruct<'_>,
    name: &str,
    option: &str,
) -> bool {
    holder
        .fields()
        .filter(|field| field.clean_name() == name)
        .any(|field| field.flag(option).is_some_and(|flag| flag.is_set()))
}

/// Whether the option after `option` in `holder`'s `name` flags is set: for
/// an option whose own name another shares, found by the one before it.
pub fn has_flag_after(
    holder: TagStruct<'_>,
    name: &str,
    option: &str,
) -> bool {
    let Some(field) = holder.field(name) else {
        return false;
    };
    let Some(bit) = field.flag(option).map(|flag| flag.bit() as usize + 1) else {
        return false;
    };
    match field.options() {
        Some(blam_tags::TagOptions::Flags(options)) => {
            options.get(bit).is_some_and(|flag| flag.is_set)
        }
        _ => false,
    }
}

/// The struct of an object tag holding a block, down its inherited structs.
pub fn object_block<'a>(
    object: &'a TagFile,
    block: &str,
) -> Option<TagStruct<'a>> {
    let mut holder = object.root();
    loop {
        if holder.field(block).is_some() {
            return Some(holder);
        }
        holder = holder.fields_all().find_map(|field| field.as_struct())?;
    }
}

/// A scale field that stores 0 for "unset": a 0 (or a value that is not
/// finite) can only mean 1, as at runtime it would collapse every texel to one.
pub fn scale_or_one(value: Option<f32>) -> f32 {
    value.filter(|v| v.is_finite() && *v != 0.0).unwrap_or(1.0)
}

/// The text of the first field of `tag_struct` named `expected` that has one: a
/// string id's name, or a string. A struct can hold an old and a new field of
/// one name.
pub fn read_named_string_exact(
    tag_struct: &TagStruct<'_>,
    expected: &str,
) -> Option<String> {
    for field in tag_struct.fields() {
        let name = field.name();
        if field_name_matches(name, expected) {
            match field.value()? {
                TagFieldData::StringId(id) | TagFieldData::OldStringId(id)
                    if !id.string.is_empty() =>
                {
                    return Some(id.string);
                }
                TagFieldData::String(value) | TagFieldData::LongString(value)
                    if !value.is_empty() =>
                {
                    return Some(value);
                }
                _ => {}
            }
        }
    }
    None
}

/// The `n`th field of `holder` named `name`, matched as every lookup here
/// is, by clean name, so markup in the definitions doesn't hide it.
pub fn nth_field<'a>(
    holder: TagStruct<'a>,
    name: &str,
    n: usize,
) -> Option<blam_tags::TagField<'a>> {
    holder
        .fields()
        .filter(|field| field_name_matches(field.name(), name))
        .nth(n)
}

fn field_name_matches(actual: &str, expected: &str) -> bool {
    actual.eq_ignore_ascii_case(expected)
        || blam_tags::clean_field_name(actual).eq_ignore_ascii_case(expected)
}

/// Where a child group's opening parent struct leaves the object's fields.
pub const OBJECT_PARENTS: [&str; 4] = ["unit/object", "item/object", "device/object", "object"];

/// An object tag's `object` struct, wherever its group's opening parent
/// struct leaves it ([`OBJECT_PARENTS`]); none for a tag that is no object.
pub fn object_struct(tag: &TagFile) -> Option<blam_tags::TagStruct<'_>> {
    let root = tag.root();
    OBJECT_PARENTS.iter().find_map(|parent| root.descend(parent))
}

/// The variant an object starts in, when it names one (its `default model
/// variant`).
pub fn object_default_variant(tag: &TagFile) -> Option<String> {
    let root = tag.root();
    OBJECT_PARENTS.iter().find_map(|parent| {
        let field = root.field_path(&format!("{parent}/default model variant"))?;
        match field.value()? {
            blam_tags::TagFieldData::StringId(id) | blam_tags::TagFieldData::OldStringId(id) if !id.string.is_empty() => {
                Some(id.string)
            }
            _ => None,
        }
    })
}

/// An object tag's own reference (Halo CE's `model`, `animation graph`,
/// `collision model`, …; a `.model` after that). A child group opens with its parent's struct, so
/// the object fields sit under `unit/object`, `item/object`, `device/object`
/// or, for a direct child, `object`.
pub fn object_reference(tag: &TagFile, field: &str) -> Option<String> {
    let root = tag.root();
    OBJECT_PARENTS
        .iter()
        .find_map(|parent| blam_tags::paths::tag_ref_path(&root, &format!("{parent}/{field}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_field_name_matches_by_its_clean_name_not_its_markup_text() {
        assert!(field_name_matches("Diffuse Map", "diffuse map"));
        assert!(field_name_matches("diffuse map*", "diffuse map"));
        assert!(field_name_matches("diffuse map#the base colour", "diffuse map"));
        // The description after `#` is markup, not part of the name.
        assert!(!field_name_matches("diffuse map#the base colour", "diffuse map the base colour"));
    }
}
