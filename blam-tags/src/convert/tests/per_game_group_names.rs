use crate::convert::{GameTagIndex, NativeTemplateIndex, read_tag_for_conversion, reparse_intermediate};
use crate::TagLayout;
use std::path::{Path, PathBuf};

const COLL: u32 = u32::from_be_bytes(*b"coll");

/// The crate's definitions, found from the manifest rather than the
/// working directory.
fn definitions_root() -> &'static Path {
    static ROOT: std::sync::LazyLock<PathBuf> = std::sync::LazyLock::new(crate::convert::locate_definitions_root);
    &ROOT
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir()
        .join(format!("blam-tags-per-game-group-names-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A Halo CE `coll` tag with nothing in it: the 64-byte classic header
/// (big-endian `blam` engine word) and a zeroed root element, which reads
/// as every block empty and every reference null.
fn empty_ce_collision() -> Vec<u8> {
    let definition = definitions_root().join("haloce_mcc/model_collision_geometry.json");
    let layout = TagLayout::from_json(&definition).expect("CE collision layout");
    let root_block = layout.header.tag_group_block_index as usize;
    let root_struct = layout.block_layouts[root_block].struct_index as usize;
    let size = layout.struct_layouts[root_struct].size;
    let mut bytes = vec![0u8; 64 + size];
    bytes[36..40].copy_from_slice(b"coll");
    bytes[56..58].copy_from_slice(&1u16.to_be_bytes());
    bytes[40..44].copy_from_slice(&0xFFFF_FFFFu32.to_be_bytes());
    bytes[60..64].copy_from_slice(b"blam");
    bytes
}

/// The Halo 3 name for `coll` has no Halo CE definition; CE's own does.
#[test]
fn the_cross_game_name_is_not_a_halo_ce_definition() {
    assert_eq!(crate::paths::group_tag_to_extension(COLL), Some("collision_model"));
    assert!(!definitions_root().join("haloce_mcc/collision_model.json").exists());
    let index = GameTagIndex::load(definitions_root(), "haloce_mcc").unwrap();
    assert_eq!(index.by_tag.get(&COLL).map(String::as_str), Some("model_collision_geometry"));
}

#[test]
fn a_halo_ce_collision_tag_reads_through_its_own_definition() {
    let dir = scratch("read");
    let path = dir.join("empty.model_collision_geometry");
    std::fs::write(&path, empty_ce_collision()).unwrap();
    let read = read_tag_for_conversion(&path, Some("haloce_mcc"), Some(definitions_root()), COLL);
    let _ = std::fs::remove_dir_all(&dir);
    let tag = read.expect("CE coll reads");
    assert_eq!(tag.group().tag, COLL);
    assert!(tag.root().field("materials").is_some());
}

#[test]
fn a_halo_ce_collision_intermediate_reparses_through_its_own_definition() {
    let tag = reparse_intermediate(&empty_ce_collision(), "haloce_mcc", definitions_root())
        .expect("CE coll reparses");
    assert_eq!(tag.group().tag, COLL);
}

/// A group the game does not have is an error naming it, not a guess.
#[test]
fn a_group_the_game_lacks_is_refused() {
    let mut bytes = empty_ce_collision();
    bytes[36..40].copy_from_slice(b"zzzz");
    let error = reparse_intermediate(&bytes, "haloce_mcc", definitions_root()).unwrap_err();
    assert!(error.contains("zzzz"), "{error}");
}

#[test]
fn halo_ce_kit_templates_are_indexed_by_their_own_extension() {
    let dir = scratch("templates");
    std::fs::write(dir.join("a.model_collision_geometry"), []).unwrap();
    std::fs::write(dir.join("b.collision_model"), []).unwrap();
    let groups = GameTagIndex::load(definitions_root(), "haloce_mcc").unwrap();
    let index = NativeTemplateIndex::build(&dir, &groups);
    let _ = std::fs::remove_dir_all(&dir);
    let found: Vec<String> = index
        .by_group
        .get(&COLL)
        .map(|paths| {
            paths.iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect()
        })
        .unwrap_or_default();
    assert_eq!(found, ["a.model_collision_geometry"]);
}
