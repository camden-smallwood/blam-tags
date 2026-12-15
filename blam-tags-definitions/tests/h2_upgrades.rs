//! Halo 2's ported struct-version upgrades, checked against the kit.
//!
//! `mapping_function` v0 → current: the blob size the port gives a type,
//! `20 + 8 × constants`, must be the size of every blob the kit's tags already
//! hold at the current version (a wrong constant table fails here), and every
//! v0 function must carry the values its type needs (tool asserts it).
//! Needs `BLAM_TEST_H2EK` (kit root).

use std::path::{Path, PathBuf};

use blam_tags_core::TagStruct;
use blam_tags_core::tag_files::tag_files_dx9::read_classic_tag_file;
use blam_tags_core::game::GameId;
use blam_tags_core::tag_files::tag_group_layout::TagLayout;
use blam_tags_definitions::math::function_definitions::MappingFunctionV0;
use blam_tags_definitions::runtime::{DecodeContext, Path as FieldPath, TagStructDecode};

const CONSTANTS: [u8; 11] = [0, 1, 2, 4, 6, 20, 32, 12, 4, 3, 12];

fn walk(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
            let p = entry.path();
            if p.is_dir() { stack.push(p) } else { out.push(p) }
        }
    }
    out.sort();
    out
}

fn visit<'a>(s: TagStruct<'a>, f: &mut dyn FnMut(TagStruct<'a>)) {
    f(s);
    for field in s.fields() {
        if let Some(x) = field.as_struct() {
            visit(x, f);
        }
        if let Some(b) = field.as_block() {
            for i in 0..b.len() {
                if let Some(e) = b.element(i) {
                    visit(e, f);
                }
            }
        }
        if let Some(a) = field.as_array() {
            for i in 0..a.len() {
                if let Some(e) = a.element(i) {
                    visit(e, f);
                }
            }
        }
    }
}

#[test]
fn mapping_function_v0_matches_the_kits_current_blobs() {
    let Some(kit) = std::env::var_os("BLAM_TEST_H2EK").map(PathBuf::from) else {
        eprintln!("skipped: no BLAM_TEST_H2EK");
        return;
    };
    let defs = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../definitions/halo2_mcc");
    let (mut current, mut current_wrong, mut old, mut old_short) = (0, Vec::new(), 0, Vec::new());
    for path in walk(&kit.join("tags")) {
        let Some(group) = path.extension().and_then(|e| e.to_str()) else { continue };
        let Ok(layout) = TagLayout::from_json(defs.join(format!("{group}.json"))) else { continue };
        let Some(tag) = std::fs::read(&path).ok().and_then(|b| read_classic_tag_file(&b, layout).ok()) else { continue };
        visit(tag.root(), &mut |s| match s.name() {
            "mapping_function_2" => {
                let Some(data) = s.field("data").and_then(|f| f.as_block()) else { return };
                if data.is_empty() {
                    return;
                }
                current += 1;
                let first = data.element(0).and_then(|e| e.fields().next()).and_then(|f| f.value());
                let ty = match first {
                    Some(blam_tags_core::tag_files::tag_fields::TagFieldData::CharInteger(v)) => v as u8,
                    Some(blam_tags_core::tag_files::tag_fields::TagFieldData::ByteInteger(v)) => v,
                    _ => return,
                };
                let expected = CONSTANTS.get(ty as usize).map(|c| 20 + 8 * *c as usize);
                if expected != Some(data.len()) {
                    current_wrong.push(format!("{}: type {ty}, {} bytes, expected {expected:?}", path.display(), data.len()));
                }
            }
            name if name.starts_with("mapping_function__v0") => {
                old += 1;
                let mut cx = DecodeContext::new(GameId::Halo2);
                let v0 = MappingFunctionV0::decode_struct(s, &FieldPath::ROOT, &mut cx);
                let need = CONSTANTS.get(v0.function_type as u8 as usize).map(|c| 2 * *c as usize).unwrap_or(usize::MAX);
                if v0.values.len() < need {
                    old_short.push(format!("{}: type {}, {} values for {need}", path.display(), v0.function_type, v0.values.len()));
                }
            }
            _ => {}
        });
    }
    eprintln!("{current} current-version functions, {} with another size; {old} v0 functions, {} short of values", current_wrong.len(), old_short.len());
    for w in current_wrong.iter().chain(&old_short).take(10) {
        eprintln!("  {w}");
    }
    assert!(current > 0 && old > 0, "the kit should hold both versions");
    assert!(current_wrong.is_empty() && old_short.is_empty());
}

/// The decoded-size rule the raw-info port uses (H2 MCC tool `sub_6A8790`).
fn decoded_size(compression: Option<&str>, size: usize) -> Option<i32> {
    match compression {
        Some("none (big endian)" | "none (little endian)" | "wma") => Some(size as i32),
        Some("xbox adpcm") => Some(((size / 36) << 7) as i32),
        _ => None,
    }
}

#[test]
fn sound_permutation_info_upgrades_match_the_kit() {
    use blam_tags_definitions::sound::sound_definitions::{SoundDefinitionLanguagePermutationInfoBlockStruct, SoundPermutationRawInfoBlockStruct};
    let Some(kit) = std::env::var_os("BLAM_TEST_H2EK").map(PathBuf::from) else {
        eprintln!("skipped: no BLAM_TEST_H2EK");
        return;
    };
    let defs = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../definitions/halo2_mcc");
    let layout = TagLayout::from_json(defs.join("sound.json")).unwrap();
    let (mut current, mut wrong, mut upgraded, mut failed) = (0, Vec::new(), 0, Vec::new());
    // Opus is MCC's re-encode: its size comes from the encoder, and tool's rule
    // asserts on it, so it is counted, not compared.
    let mut opus = 0;
    for path in walk(&kit.join("tags")).into_iter().filter(|p| p.extension().is_some_and(|e| e == "sound")) {
        let Some(tag) = std::fs::read(&path).ok().and_then(|b| read_classic_tag_file(&b, layout.clone()).ok()) else { continue };
        visit(tag.root(), &mut |s| {
            let name = s.name();
            if name == "sound_permutation_raw_info_block_struct" {
                let mut cx = DecodeContext::new(GameId::Halo2);
                let r = SoundPermutationRawInfoBlockStruct::decode_struct(s, &FieldPath::ROOT, &mut cx);
                if r.compression.name() == Some("opus") {
                    opus += 1;
                    return;
                }
                current += 1;
                if decoded_size(r.compression.name(), r.unnamed.0.len()) != Some(r.unnamed_6) {
                    wrong.push(format!("{}: {:?} {} bytes, stored {}", path.display(), r.compression.name(), r.unnamed.0.len(), r.unnamed_6));
                }
            } else if name.starts_with("sound_definition_language_permutation_info_block_struct__v") {
                let mut cx = DecodeContext::new(GameId::Halo2);
                let info = SoundDefinitionLanguagePermutationInfoBlockStruct::decode_struct(s, &FieldPath::ROOT, &mut cx);
                upgraded += 1;
                if !cx.report.upgrade_failures.is_empty() || info.raw_info_block_v3.is_empty() {
                    failed.push(format!("{}: {name} {:?}", path.display(), cx.report.upgrade_failures));
                }
            }
        });
    }
    eprintln!("{current} current raw infos (and {opus} opus), {} with another decoded size; {upgraded} old language permutation infos upgraded, {} failed", wrong.len(), failed.len());
    for w in wrong.iter().chain(&failed).take(10) {
        eprintln!("  {w}");
    }
    assert!(current > 0 && upgraded > 0);
    assert!(wrong.is_empty() && failed.is_empty());
}
