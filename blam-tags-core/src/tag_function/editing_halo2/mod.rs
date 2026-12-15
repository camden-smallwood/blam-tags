//! Writing a Halo 2 function into a tag. Halo 2 stores a `mapping_function` as
//! a byte block (one `Value` element per byte), or, at the struct's older
//! version, as fields; an editor hands the function's bytes and this writes
//! them in whichever shape the tag holds.

#[cfg(any(test, feature = "test-kits"))]
pub mod test_support;

use crate::tag_files::tag_group_editing::{
    FieldInputParser, TagEditError, add_block_element, clear_block, set_field_from_input,
};
use crate::tag_function::H2Function;
use crate::{TagFieldData, TagFieldType, TagFile, TagStruct};

/// Replace the Halo 2 function at `block_path` with `data`, which must be a
/// Halo 2 function: a byte block of the same length is written in place, any
/// other rebuilt; a struct at the older `mapping_function` version gets its
/// fields; and a `…/function/data` path whose block is not a field of its own
/// is found through its wrapper. Bytes are written through `parser`, as
/// typing them would write them.
pub fn replace_halo2_function_byte_block(
    tag: &mut TagFile,
    block_path: &str,
    data: &[u8],
    parser: &dyn FieldInputParser,
) -> Result<(), TagEditError> {
    // A Halo 2 byte-block holds the H2 encoding and nothing else.
    if H2Function::parse(data).is_err() {
        return Err(TagEditError::InvalidFunctionData);
    }
    let current_len = tag
        .root()
        .field_path(block_path)
        .and_then(|field| field.as_block())
        .map(|block| block.len());
    let Some(current_len) = current_len else {
        if let Some(result) = replace_halo2_legacy_function_fields(tag, block_path, data) {
            return result;
        }
        return replace_halo2_wrapped_function_byte_block(tag, block_path, data)
            .ok_or_else(|| TagEditError::FunctionByteBlockNotFound { path: block_path.to_owned() })?;
    };
    if current_len == data.len() && current_len > 0 {
        for (index, byte) in data.iter().copied().enumerate() {
            let value = (byte as i8).to_string();
            set_field_from_input(tag, &format!("{block_path}[{index}]/Value"), &value, parser)?;
        }
        return Ok(());
    }
    clear_block(tag, block_path)?;
    for (index, byte) in data.iter().copied().enumerate() {
        add_block_element(tag, block_path)?;
        let value = (byte as i8).to_string();
        set_field_from_input(tag, &format!("{block_path}[{index}]/Value"), &value, parser)?;
    }
    Ok(())
}

/// The fields of a Halo 2 `mapping_function` stored at its older version,
/// in byte-block order: what [`halo2_legacy_function_bytes`] reads and
/// [`replace_halo2_legacy_function_fields`] writes.
const HALO2_LEGACY_COLOR_SLOTS: [&str; 4] = ["Color 0", "Color 1", "Color 2", "Color 3"];

/// A Halo 2 function stored at the older `mapping_function` version (many
/// shipped particles): its type, flags and the two function bytes as their
/// own fields, the header's union in the four colour slots, and the graph
/// data in a Values block. These are the byte block's bytes, laid out as
/// fields, so they read back as the same function. `None` for any other
/// struct.
pub fn halo2_legacy_function_bytes(tag_struct: TagStruct<'_>) -> Option<Vec<u8>> {
    // Drawn every frame: most structs fail on the first lookup, and a legacy one is
    // read in one pass over its fields rather than a lookup each.
    let function_type = tag_struct.read_int_any("Function Type")?;
    let (mut ints, mut colors, mut values) = ([None; 3], [None; 4], None);
    for field in tag_struct.fields_all() {
        match field.name() {
            "Flags" => ints[0] = legacy_function_byte(field.value()),
            "Function 1" => ints[1] = legacy_function_byte(field.value()),
            "Function 2" => ints[2] = legacy_function_byte(field.value()),
            "Values" => values = field.as_block(),
            name => {
                if let Some(slot) = HALO2_LEGACY_COLOR_SLOTS.iter().position(|slot| *slot == name)
                    && let Some(TagFieldData::RgbColor(color)) = field.value()
                    && let Some(colour) = colors.get_mut(slot)
                {
                    *colour = Some(color.0);
                }
            }
        }
    }
    let values = values?;
    let mut bytes = Vec::with_capacity(crate::tag_function::h2::HEADER_SIZE + values.len() * 4);
    bytes.push(function_type as u8);
    for int in ints {
        bytes.push(int?);
    }
    for color in colors {
        bytes.extend(color?.to_le_bytes());
    }
    for element in values.iter() {
        let Some(TagFieldData::Real(value)) = element.field("Value")?.value() else {
            return None;
        };
        bytes.extend(value.to_le_bytes());
    }
    Some(bytes)
}

/// One byte of an older `mapping_function`'s header, from its `char_integer`
/// (function bytes) or `byte_flags` (flags) field.
fn legacy_function_byte(value: Option<TagFieldData>) -> Option<u8> {
    match value? {
        TagFieldData::CharInteger(value) => Some(value as u8),
        TagFieldData::ByteFlags { value, .. } => Some(value),
        _ => None,
    }
}

/// Write a Halo 2 function's bytes into the older `mapping_function` fields
/// at `struct_path`, as [`halo2_legacy_function_bytes`] reads them. `None`
/// when `struct_path` is not such a struct.
fn replace_halo2_legacy_function_fields(
    tag: &mut TagFile,
    struct_path: &str,
    data: &[u8],
) -> Option<Result<(), TagEditError>> {
    let is_legacy = tag
        .root()
        .field_path(struct_path)
        .and_then(|field| field.as_struct())
        .is_some_and(|mapping| mapping.field("Function Type").is_some() && mapping.field("Values").is_some());
    if !is_legacy {
        return None;
    }
    Some(write_halo2_legacy_function_fields(tag, struct_path, data))
}

fn write_halo2_legacy_function_fields(tag: &mut TagFile, struct_path: &str, data: &[u8]) -> Result<(), TagEditError> {
    const HEADER: usize = crate::tag_function::h2::HEADER_SIZE;
    let Some((header, values)) = data.split_at_checked(HEADER) else {
        return Err(TagEditError::InvalidFunctionData);
    };
    let Ok(&[function_type, flags_byte, function_1, function_2, ref colors @ ..]) = <&[u8; HEADER]>::try_from(header) else {
        return Err(TagEditError::InvalidFunctionData);
    };
    if !values.len().is_multiple_of(4) {
        return Err(TagEditError::InvalidFunctionData);
    }
    let set = |tag: &mut TagFile, name: &str, value: TagFieldData| -> Result<(), TagEditError> {
        let path = format!("{struct_path}/{name}");
        let mut root = tag.root_mut();
        let Some(mut field) = root.field_path_mut(&path) else {
            return Err(TagEditError::FieldNotFound { path });
        };
        field.set(value).map_err(|error| TagEditError::SetAt { path, error })
    };
    set(tag, "Function Type", TagFieldData::CharInteger(function_type as i8))?;
    let flags = tag.root().field_path(&format!("{struct_path}/Flags")).and_then(|field| field.value());
    let Some(TagFieldData::ByteFlags { names, .. }) = flags else {
        return Err(TagEditError::FieldNotFound { path: format!("{struct_path}/Flags") });
    };
    set(tag, "Flags", TagFieldData::ByteFlags { value: flags_byte, names })?;
    set(tag, "Function 1", TagFieldData::CharInteger(function_1 as i8))?;
    set(tag, "Function 2", TagFieldData::CharInteger(function_2 as i8))?;
    for (slot, bytes) in HALO2_LEGACY_COLOR_SLOTS.into_iter().zip(colors.as_chunks::<4>().0) {
        let packed = u32::from_le_bytes(*bytes);
        set(tag, slot, TagFieldData::RgbColor(crate::math::RgbColor(packed)))?;
    }
    let values_path = format!("{struct_path}/Values");
    let values = values.as_chunks::<4>().0;
    let current = tag
        .root()
        .field_path(&values_path)
        .and_then(|field| field.as_block())
        .map_or(0, |block| block.len());
    if current != values.len() {
        clear_block(tag, &values_path)?;
        for _ in values {
            add_block_element(tag, &values_path)?;
        }
    }
    for (index, bytes) in values.iter().enumerate() {
        set(tag, &format!("Values[{index}]/Value"), TagFieldData::Real(f32::from_le_bytes(*bytes)))?;
    }
    Ok(())
}

fn replace_halo2_wrapped_function_byte_block(
    tag: &mut TagFile,
    block_path: &str,
    data: &[u8],
) -> Option<Result<(), TagEditError>> {
    let wrapper_path = block_path.strip_suffix("/function/data")?;
    let mut root = tag.root_mut();
    let mut wrapper_field = root.field_path_mut(wrapper_path)?;
    let mut wrapper = wrapper_field.as_struct_mut()?;
    let mut result = None;
    wrapper.for_each_field_mut(|mut field| {
        if result.is_some() || field.as_ref().name() != "function" || field.as_ref().field_type() != TagFieldType::Struct
        {
            return;
        }

        let Some(mut mapping) = field.as_struct_mut() else {
            return;
        };
        let Some(mut data_field) = mapping.field_mut("data") else {
            return;
        };
        let Some(mut block) = data_field.as_block_mut() else {
            return;
        };
        block.clear();
        for byte in data.iter().copied() {
            let index = block.add_element();
            let Some(mut element) = block.element_mut(index) else {
                result = Some(Err(TagEditError::FunctionByteElementMissing));
                return;
            };
            let Some(mut value_field) = element.field_mut("Value") else {
                result = Some(Err(TagEditError::FunctionByteElementWithoutValue));
                return;
            };
            if let Err(error) = value_field.set(TagFieldData::CharInteger(byte as i8)) {
                result = Some(Err(TagEditError::Set(error)));
                return;
            }
        }
        result = Some(Ok(()));
    });
    result
}

#[cfg(test)]
mod tests {
    use super::test_support::{
        assert_h2_write_atomic_verifies, h2_shader_with_animation, halo2_function_bytes,
        seed_halo2_function_byte_block, seed_halo2_raw_function_byte_block,
    };
    use super::*;
    use crate::tag_files::tag_group_editing::test_parser;

    fn h2_constant(value: f32) -> Vec<u8> {
        H2Function::new_constant(value).to_bytes()
    }

    fn replace(tag: &mut TagFile, block_path: &str, data: &[u8]) -> Result<(), TagEditError> {
        replace_halo2_function_byte_block(tag, block_path, data, &test_parser)
    }

    #[test]
    fn halo2_function_byte_block_rejects_invalid_mapping_function_before_clear() {
        let (mut tag, block_path) = h2_shader_with_animation(0);
        let original = h2_constant(0.25);
        seed_halo2_function_byte_block(&mut tag, &block_path, &original);

        assert!(replace(&mut tag, &block_path, &[1, 2, 3]).is_err());

        assert_eq!(halo2_function_bytes(&tag, &block_path).unwrap(), original);
    }

    #[test]
    fn halo2_function_byte_block_same_length_edit_writes_in_place() {
        let (mut tag, block_path) = h2_shader_with_animation(6);
        seed_halo2_function_byte_block(&mut tag, &block_path, &h2_constant(0.25));
        let edited = h2_constant(0.75);

        replace(&mut tag, &block_path, &edited).unwrap();

        assert_eq!(halo2_function_bytes(&tag, &block_path).unwrap(), edited);
        assert_h2_write_atomic_verifies(&tag, "h2_function_same_len");
    }

    #[test]
    fn damage_effect_vibration_byte_block_same_length_edit_preserves_36_bytes() {
        let (mut tag, block_path) = h2_shader_with_animation(0);
        let mut original = vec![0; 36];
        original[0] = 2;
        original[1] = 0;
        original[2] = 1;
        original[20..24].copy_from_slice(&0.8f32.to_le_bytes());
        original[24..28].copy_from_slice(&0.4f32.to_le_bytes());
        original[32..36].copy_from_slice(&1.0f32.to_le_bytes());
        seed_halo2_raw_function_byte_block(&mut tag, &block_path, &original);
        let mut edited = original.clone();
        edited[2] = 2;
        edited[20..24].copy_from_slice(&1.0f32.to_le_bytes());
        edited[24..28].copy_from_slice(&0.7f32.to_le_bytes());

        replace(&mut tag, &block_path, &edited).unwrap();

        let written = halo2_function_bytes(&tag, &block_path).unwrap();
        assert_eq!(written.len(), 36);
        assert_eq!(written, edited);
        assert_eq!(&written[32..36], &original[32..36]);
    }

    #[test]
    fn halo2_function_byte_block_existing_length_change_rebuilds_block() {
        let (mut tag, block_path) = h2_shader_with_animation(0);
        seed_halo2_function_byte_block(&mut tag, &block_path, &h2_constant(0.25));
        let mut linear_key = vec![0u8; 32];
        linear_key[0] = 5;
        linear_key[4..8].copy_from_slice(&0.0f32.to_le_bytes());
        linear_key[8..12].copy_from_slice(&1.0f32.to_le_bytes());
        for &(x, y) in &[(0.0_f32, 0.0_f32), (0.25, 1.0), (0.75, 1.0), (1.0, 0.0)] {
            linear_key.extend_from_slice(&x.to_le_bytes());
            linear_key.extend_from_slice(&y.to_le_bytes());
        }
        for _ in 0..12 {
            linear_key.extend_from_slice(&0.0_f32.to_le_bytes());
        }

        replace(&mut tag, &block_path, &linear_key).unwrap();

        assert_eq!(halo2_function_bytes(&tag, &block_path).unwrap(), linear_key);
        assert_h2_write_atomic_verifies(&tag, "h2_function_resize");
    }

    #[test]
    fn halo2_function_byte_block_empty_creation_rebuilds_block() {
        let (mut tag, block_path) = h2_shader_with_animation(0);
        let bytes = h2_constant(0.25);

        replace(&mut tag, &block_path, &bytes).unwrap();

        assert_eq!(halo2_function_bytes(&tag, &block_path).unwrap(), bytes);
        assert_h2_write_atomic_verifies(&tag, "h2_function_empty_create");
    }
}
