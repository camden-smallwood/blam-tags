//! Opt-in regression for the Halo 2 versioned inline-struct write path.
//!
//! When a fresh tagged struct (e.g. a shader animation property's
//! `mapping_function`) is created and the tag is written, the encoder must
//! stamp the struct's on-disk version header. Without it the reader defaults
//! to version 0 and resolves the wrong FieldSet variant — so the struct (and
//! often the whole tag) corrupts on the next open. See
//! `classic::synthesize_h2_struct_header`.
//!
//! Needs the Halo 2 kit: set `BLAM_TEST_H2EK` to its root.

mod common;

use blam_tags::tag_files::tag_files_dx9::read_classic_tag_file;
use blam_tags::tag_files::tag_group_layout::TagLayout;

/// The Halo 2 kit's tags, from `BLAM_TEST_H2EK` (the kit root).
fn tags() -> Option<std::path::PathBuf> {
    common::kit("BLAM_TEST_H2EK").map(|kit| kit.tags())
}

fn layout(group: &str) -> Option<TagLayout> {
    TagLayout::from_json(common::definitions("halo2_mcc").join(format!("{group}.json"))).ok()
}

/// `None` only when the kit is not configured; a named tag missing from the
/// kit, or failing to read, fails the test instead of skipping it.
fn load_h2(rel: &str, group: &str) -> Option<blam_tags::tag_files::single_tag_file::TagFile> {
    common::kit_classic_tag("BLAM_TEST_H2EK", "halo2_mcc", group, rel)
}

fn reread(tag: &blam_tags::tag_files::single_tag_file::TagFile, group: &str) -> blam_tags::tag_files::single_tag_file::TagFile {
    let bytes = tag.write_to_bytes().expect("serialize classic tag");
    read_classic_tag_file(&bytes, layout(group).expect("layout")).expect("reread classic tag")
}

/// Adding an animation property creates a fresh nested `function`
/// (`mapping_function`) struct. That struct must survive a write→reread as
/// the base variant (carrying its `data` byte block), not collapse to
/// `mapping_function__v0`.
#[test]
fn fresh_h2_function_struct_keeps_version_on_roundtrip() {
    let Some(mut tag) = load_h2("incompetent/shaders/concrete_10x10_plain.shader", "shader") else {
        eprintln!("skip: halo2_mcc concrete_10x10_plain.shader not present");
        return;
    };

    // Create a new parameter, then an animation property inside it (this is
    // what spawns the fresh `function` struct).
    let param_index = {
        let mut root = tag.root_mut();
        let mut field = root
            .field_path_mut("parameters")
            .expect("parameters field resolves");
        let mut params = field.as_block_mut().expect("parameters is a block");
        params.add_element()
    };
    // The new element's own index, whatever the shader already held.
    let anim_index = {
        let mut root = tag.root_mut();
        let mut field = root
            .field_path_mut(&format!("parameters[{param_index}]/animation properties"))
            .expect("animation properties field resolves");
        let mut anim = field.as_block_mut().expect("animation properties is a block");
        anim.add_element()
    };
    let function_data = format!("parameters[{param_index}]/animation properties[{anim_index}]/function/data");

    // In memory the fresh function is the base `mapping_function` (a `data`
    // byte block). Confirm that, then confirm it survives the round-trip.
    let in_mem_has_data = tag
        .root()
        .field_path(&function_data)
        .and_then(|f| f.as_block())
        .is_some();
    assert!(in_mem_has_data, "fresh function must expose a `data` byte block in memory");

    let rt = reread(&tag, "shader");
    let data = rt
        .root()
        .field_path(&function_data)
        .and_then(|f| f.as_block());
    assert!(
        data.is_some(),
        "after write+reread the function struct must still resolve as the base \
         `mapping_function` variant with a `data` byte block — a missing version \
         header would collapse it to `mapping_function__v0` and corrupt the tag",
    );
}

/// Guard against the inverse regression: writing unmodified real H2 shaders
/// must stay byte-exact (existing struct headers preserved verbatim,
/// headerless version-0 structs stay headerless — no spurious headers added).
#[test]
fn real_h2_shaders_roundtrip_byte_exact() {
    let Some(tags) = tags() else { return };
    let dir = tags.join("incompetent/shaders");
    let entries = std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("the kit has no {}: {e}", dir.display()));
    let mut checked = 0;
    // Parsed once; the classic reader consumes a layout, so each file gets a copy.
    let shader = layout("shader").expect("the shader layout");
    for entry in entries.flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) != Some("shader") {
            continue;
        }
        let orig = std::fs::read(&p).unwrap();
        // A shader that does not parse is a failure of this round trip,
        // not something to step over.
        let tag = read_classic_tag_file(&orig, shader.clone())
            .unwrap_or_else(|e| panic!("decode {}: {e}", p.display()));
        let out = tag.write_to_bytes().unwrap();
        assert_eq!(orig, out, "round-trip not byte-exact: {}", p.display());
        checked += 1;
    }
    assert!(checked > 0, "no shaders under {}: this proves nothing", dir.display());
    eprintln!("byte-exact round-trip verified for {checked} H2 shaders");
}
