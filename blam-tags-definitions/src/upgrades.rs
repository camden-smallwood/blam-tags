//! Hand-ported Halo 2 struct-version upgrades.
//!
//! Halo 2's tool converts a struct saved at an old version with a proc
//! written for that version (`fix_old_tag_block_element` calls the old field
//! set's proc; see `docs/object-simulator-research/definitions/h2-struct-versions.md`).
//! A function here named `<current type in snake case>_v<n>`, taking the old
//! version's type, the field path and the decode context, replaces the
//! derived upgrade for that version; the build script finds it by name.

use crate::math::function_definitions::{MappingFunction, MappingFunctionV0};
use crate::runtime::TagData;
use crate::runtime::DecodeContext;
use crate::sound::sound_definitions::{
    SoundDefinitionLanguagePermutationInfoBlockStruct as LanguagePermutationInfo,
    SoundDefinitionLanguagePermutationInfoBlockStructV0 as LanguagePermutationInfoV0,
    SoundDefinitionLanguagePermutationInfoBlockStructV1 as LanguagePermutationInfoV1, SoundPermutationRawInfoBlockOldStruct as RawInfoOld,
    SoundPermutationRawInfoBlockStruct as RawInfo,
};

/// `g_constant_count_by_function_type` (H2 MCC tool 0xDD58AC): the constants
/// each of a function's two curves takes, by function type.
const CONSTANT_COUNT_BY_FUNCTION_TYPE: [u8; 11] = [0, 1, 2, 4, 6, 20, 32, 12, 4, 3, 12];

/// A mapping function saved as `s_function_definition_v1` (32 bytes: type,
/// flags, two function bytes, four colors, a block of reals) becomes the
/// current `c_function_definition`'s byte blob (`function_definitions.cpp`,
/// H2 MCC tool `sub_80E840`):
///
/// - the blob is sized for the type, `20 + 8 × constants` bytes
///   (`set_function_type`, `sub_811120`), its first byte the type;
/// - byte 1 takes the old flags' low four bits, bytes 2 and 3 the two function
///   bytes, bytes 4–19 the four colors;
/// - the constants are the old values, as many as the blob holds.
///
/// Tool asserts the old values fill the blob; a shorter list is zero-padded
/// here and reported.
// Generated decode code hands every upgrade its old value by value.
#[allow(clippy::needless_pass_by_value)]
pub fn mapping_function_v0(old: MappingFunctionV0, path: &str, cx: &mut DecodeContext) -> MappingFunction {
    let function_type = old.function_type as u8;
    let Some(&constants) = CONSTANT_COUNT_BY_FUNCTION_TYPE.get(function_type as usize) else {
        cx.report_upgrade(true, format!("{path}: v0 function type {function_type} is out of range"));
        return MappingFunction::default();
    };
    let size = 20 + 8 * constants as usize;
    let mut blob = Vec::with_capacity(size);
    blob.push(function_type);
    blob.push(old.flags as u8 & 0x0F);
    blob.push(old.function_1 as u8);
    blob.push(old.function_2 as u8);
    for color in [old.color_0, old.color_1, old.color_2, old.color_3] {
        blob.extend_from_slice(&color.0.to_le_bytes());
    }
    let wanted = 2 * constants as usize;
    if old.values.len() < wanted {
        cx.report_upgrade(false, format!("{path}: v0 has {} values for {wanted} constants; the rest are zero", old.values.len()));
    }
    for i in 0..wanted {
        let value = old.values.get(i).map(|v| v.value).unwrap_or(0.0);
        blob.extend_from_slice(&value.to_le_bytes());
    }
    debug_assert_eq!(blob.len(), size);
    MappingFunction { data: TagData(blob) }
}

/// The samples' decoded size, for the field the current raw info adds after
/// its chunk block (H2 MCC tool `sub_6A8790`, `sound_definitions.cpp`):
/// uncompressed and WMA keep the stored size; Xbox ADPCM decodes each
/// 36-byte block to 64 16-bit samples; tool asserts on anything else.
fn decoded_size(compression: Option<&str>, size: usize, path: &str, cx: &mut DecodeContext) -> i32 {
    match compression {
        Some("none (big endian)" | "none (little endian)" | "wma") => size as i32,
        Some("xbox adpcm") => {
            if !size.is_multiple_of(36) {
                cx.report_upgrade(false, format!("{path}: xbox adpcm samples of {size} bytes aren't whole 36-byte blocks"));
            }
            ((size / 36) << 7) as i32
        }
        other => {
            cx.report_upgrade(true, format!("{path}: no decoded size for {other:?} compression"));
            0
        }
    }
}

/// `s_sound_permutation_raw_info_old` (80 bytes) → the current raw info
/// (96 bytes), H2 MCC tool `sub_6A8F70`: every field carried over, an empty
/// chunk block, and the decoded sample size.
fn raw_info(old: RawInfoOld, path: &str, cx: &mut DecodeContext) -> RawInfo {
    let decoded = decoded_size(old.compression.name(), old.unnamed.0.len(), path, cx);
    RawInfo {
        skip_fraction_name: old.skip_fraction_name,
        unnamed: old.unnamed,
        unnamed_2: old.unnamed_2,
        unnamed_3: old.unnamed_3,
        unnamed_4: old.unnamed_4,
        compression: old.compression,
        language: old.language,
        unnamed_5: Vec::new(),
        unnamed_6: decoded,
    }
}

/// v0, where the language permutation info *was* the raw info (H2 MCC tool
/// `sub_6A4B70`): a block of one converted element.
pub fn sound_definition_language_permutation_info_block_struct_v0(
    old: LanguagePermutationInfoV0,
    path: &str,
    cx: &mut DecodeContext,
) -> LanguagePermutationInfo {
    let old = RawInfoOld {
        skip_fraction_name: old.skip_fraction_name,
        unnamed: old.unnamed,
        unnamed_2: old.unnamed_2,
        unnamed_3: old.unnamed_3,
        unnamed_4: old.unnamed_4,
        compression: old.compression,
        language: old.language,
    };
    LanguagePermutationInfo { raw_info_block_v3: vec![raw_info(old, path, cx)] }
}

/// v1's `raw info block` of old raw infos → `raw info block v3`, element by
/// element (H2 MCC tool `sub_6A4CE0`).
pub fn sound_definition_language_permutation_info_block_struct_v1(
    old: LanguagePermutationInfoV1,
    path: &str,
    cx: &mut DecodeContext,
) -> LanguagePermutationInfo {
    let raw_info_block_v3 = old.raw_info_block.into_iter().map(|r| raw_info(r, path, cx)).collect();
    LanguagePermutationInfo { raw_info_block_v3 }
}
