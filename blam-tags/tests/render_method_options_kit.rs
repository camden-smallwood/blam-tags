//! Every `render_method_option` the Halo 3 kit ships decodes through
//! `RenderMethodOption::from_tag`.
//!
//! `source extern` resolves by the option name embedded in the tag, and the
//! reader used to panic on a name it had no variant for. That made three of
//! the kit's own option tags unreadable, and in an editor an unreadable option
//! tag is a dead process rather than a message. The tags that used to panic
//! are named, so the suite fails if the kit it runs on lacks them.

mod common;

use blam_tags::render_method::RenderMethodOption;

#[test]
fn every_shipped_h3_shader_option_decodes() {
    let Some(kit) = common::kit("BLAM_TEST_H3EK") else { return };
    const PREVIOUSLY_PANICKING: [&str; 3] = [
        "albedo_two_change_color_anim",
        "albedo_two_change_color_chameleon",
        "illum_detail_world_space_four_cc",
    ];

    let mut decoded = 0usize;
    let mut failed: Vec<String> = Vec::new();
    let mut covered: Vec<String> = Vec::new();
    for path in common::walk(&kit.tags().join("shaders"), "render_method_option") {
        let stem = path.file_stem().map(|stem| stem.to_string_lossy().into_owned()).unwrap_or_default();
        // A tag that will not read or parse is reported, not skipped: a
        // corrupt option is as much a failure as one that will not decode.
        let bytes = match std::fs::read(&path) {
            Ok(bytes) => bytes,
            Err(error) => {
                failed.push(format!("{stem} (read: {error})"));
                continue;
            }
        };
        let tag = match blam_tags::TagFile::read_from_bytes(&bytes) {
            Ok(tag) => tag,
            Err(error) => {
                failed.push(format!("{stem} (parse: {error})"));
                continue;
            }
        };
        // Caught rather than propagated: a panic here is exactly the defect,
        // and one failing tag should report itself instead of ending the test.
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            RenderMethodOption::from_tag(&tag).is_ok()
        }));
        match outcome {
            Ok(true) => decoded += 1,
            Ok(false) => failed.push(format!("{stem} (error)")),
            Err(_) => failed.push(format!("{stem} (panic)")),
        }
        if PREVIOUSLY_PANICKING.contains(&stem.as_str()) {
            covered.push(stem);
        }
    }

    assert!(decoded > 100, "only {decoded} option tag(s) decoded; kit incomplete?");
    assert!(failed.is_empty(), "{} option tag(s) failed: {failed:?}", failed.len());
    assert_eq!(
        covered.len(),
        PREVIOUSLY_PANICKING.len(),
        "the tags this suite exists for are missing from the kit: found {covered:?}"
    );
}
