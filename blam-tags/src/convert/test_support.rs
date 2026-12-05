//! Test scaffolding for conversion tests, shared with Baboon's conversion
//! worker tests through the `test-support` feature so neither keeps a copy.
//! Not part of the library's API.

use super::{clean_field_key, is_enum_type, is_flags_type, is_real_scalar, is_string_id_type, real_field_value};
use crate::{StringIdData, TagFieldData, TagFieldType, TagFile, TagOptions, TagReferenceData};

/// The first root field of a wanted type: its ordinal, its type and, for
/// an enum or flags field, an option name to set (an enum's second option
/// when it has one, a flags field's first).
#[derive(Clone)]
pub struct LeafSeed {
    pub ordinal: usize,
    pub field_type: TagFieldType,
    pub option: Option<String>,
}

/// The first direct root field whose type `wanted` accepts.
///
/// # Panics
/// When the root has none.
pub fn first_direct_leaf(tag: &TagFile, wanted: impl Fn(TagFieldType) -> bool) -> LeafSeed {
    tag.root()
        .fields()
        .enumerate()
        .find_map(|(ordinal, field)| {
            wanted(field.field_type()).then(|| {
                let option = match field.options() {
                    Some(TagOptions::Enum { names, .. }) => {
                        names.get(1).or(names.first()).map(|s| (*s).to_owned())
                    }
                    Some(TagOptions::Flags(options)) => {
                        options.first().map(|option| option.name.to_owned())
                    }
                    None => None,
                };
                LeafSeed {
                    ordinal,
                    field_type: field.field_type(),
                    option,
                }
            })
        })
        .expect("expected direct field type")
}

/// Seed a weapon tag with one of each leaf kind (a reference to
/// `reference_group`, a real, an enum, a flags field, a string id) and one
/// magazine, so a conversion has a value of every kind to carry.
///
/// # Panics
/// When the tag is not a weapon (no field of a kind, no `magazines` block).
pub fn seed_weapon_fields(tag: &mut TagFile, reference_group: u32) {
    let reference =
        first_direct_leaf(tag, |field_type| field_type == TagFieldType::TagReference);
    tag.root_mut()
        .field_at_mut(reference.ordinal)
        .unwrap()
        .set(TagFieldData::TagReference(TagReferenceData {
            group_tag_and_name: Some((
                reference_group,
                "objects\\test\\icon".to_owned(),
            )),
        }))
        .unwrap();

    let real = first_direct_leaf(tag, is_real_scalar);
    tag.root_mut()
        .field_at_mut(real.ordinal)
        .unwrap()
        .set(real_field_value(real.field_type, 0.625))
        .unwrap();

    let enumeration = first_direct_leaf(tag, is_enum_type);
    let enum_name = enumeration.option.unwrap();
    let enum_value = match enumeration.field_type {
        TagFieldType::CharEnum => TagFieldData::CharEnum {
            value: 1,
            name: Some(enum_name),
        },
        TagFieldType::ShortEnum => TagFieldData::ShortEnum {
            value: 1,
            name: Some(enum_name),
        },
        TagFieldType::LongEnum => TagFieldData::LongEnum {
            value: 1,
            name: Some(enum_name),
        },
        _ => unreachable!(),
    };
    tag.root_mut()
        .field_at_mut(enumeration.ordinal)
        .unwrap()
        .set(enum_value)
        .unwrap();

    let flags = first_direct_leaf(tag, is_flags_type);
    let flag_name = flags.option.unwrap();
    let flag_value = match flags.field_type {
        TagFieldType::ByteFlags => TagFieldData::ByteFlags {
            value: 1,
            names: vec![(0, flag_name)],
        },
        TagFieldType::WordFlags => TagFieldData::WordFlags {
            value: 1,
            names: vec![(0, flag_name)],
        },
        TagFieldType::LongFlags => TagFieldData::LongFlags {
            value: 1,
            names: vec![(0, flag_name)],
        },
        _ => unreachable!(),
    };
    tag.root_mut()
        .field_at_mut(flags.ordinal)
        .unwrap()
        .set(flag_value)
        .unwrap();

    let string_id = first_direct_leaf(tag, is_string_id_type);
    let string_value = if string_id.field_type == TagFieldType::StringId {
        TagFieldData::StringId(StringIdData {
            string: "converted-label".to_owned(),
        })
    } else {
        TagFieldData::OldStringId(StringIdData {
            string: "converted-label".to_owned(),
        })
    };
    tag.root_mut()
        .field_at_mut(string_id.ordinal)
        .unwrap()
        .set(string_value)
        .unwrap();

    let magazines = tag
        .root()
        .fields()
        .enumerate()
        .find(|(_, field)| {
            field.field_type() == TagFieldType::Block
                && clean_field_key(field.name()) == "magazines"
        })
        .map(|(ordinal, _)| ordinal)
        .expect("weapon has magazines block");
    let mut root = tag.root_mut();
    let mut field = root.field_at_mut(magazines).unwrap();
    let mut block = field.as_block_mut().unwrap();
    block.add_element();
}
