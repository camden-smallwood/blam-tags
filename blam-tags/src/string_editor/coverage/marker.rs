//! Marker name fields, from the installed-kit audit: each case is a saved
//! tag, a field path in it, and a marker its menu must offer.

use std::path::Path;

use super::{add, game_definitions, new_tag, KitSource};
use crate::game::GameId;
use crate::string_editor::{Context, StringEditors, TagSource};

#[derive(serde::Deserialize)]
struct Case {
    engine: String,
    group: String,
    r#struct: String,
    field: String,
    tag: String,
    #[serde(rename = "field_path")]
    path: String,
    value: String,
}

fn cases() -> Vec<Case> {
    serde_json::from_str(include_str!("marker_lookup_cases.json")).unwrap()
}

#[test]
fn audited_marker_fields_resolve_markers_in_saved_kits() {
    let cases = cases();
    let mut exercised = 0;
    for game in [GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo2Amp] {
        let Some(source) = KitSource::new(game) else { continue };
        let engine = game.as_str();
        let editors = StringEditors::load(game_definitions(game)).unwrap();
        let mut count = 0;
        for case in cases.iter().filter(|case| case.engine == engine) {
            let group = source.group_tag(&case.group);
            let tag_path = Path::new(&case.tag).with_extension("").to_string_lossy().into_owned();
            let tag = source.tag(group, &tag_path).unwrap_or_else(|| panic!("{engine}: {}", case.tag));
            assert_eq!(
                editors.editor_at(tag.root(), &case.path),
                Some("marker_names"),
                "{engine}: {} {} ({}/{})",
                case.tag,
                case.path,
                case.r#struct,
                case.field
            );
            let menu = editors.menu("marker_names", &Context { tag: &tag, tag_path: &tag_path, field_path: &case.path }, &source);
            assert!(
                menu.picks().iter().any(|value| value.eq_ignore_ascii_case(&case.value)),
                "{engine}: {} {} should offer {:?}, note={:?}",
                case.tag,
                case.path,
                case.value,
                menu.note
            );
            assert!(menu.accepts(""));
            assert!(menu.accepts("runtime_or_custom_marker"), "marker menus remain suggestions");
            count += 1;
        }
        eprintln!("{engine}: {count} saved marker field contexts checked");
        exercised += count;
    }
    eprintln!("{exercised} saved marker field contexts checked in total");
}

/// Halo 4's matching fields have no installed kit yet: exercise its layouts
/// with the Reach and Halo 2 Anniversary paths, adding the block elements
/// they index.
#[test]
fn halo4_marker_candidates_have_working_picker_annotations() {
    let editors = StringEditors::load(game_definitions(GameId::Halo4)).unwrap();
    for case in cases().iter().filter(|case| matches!(case.engine.as_str(), "halo2amp_mcc" | "haloreach_mcc") && case.group != "equipment") {
        let mut tag = new_tag(GameId::Halo4, &case.group);
        let mut segments: Vec<String> = Vec::new();
        for segment in case.path.split('/') {
            // Ordinals precede block indices: keep the index, drop the `#N`.
            let name = segment.split(['#', '[']).next().unwrap();
            let index = segment.find('[').map(|start| &segment[start..]);
            let clean = format!("{name}{}", index.unwrap_or(""));
            if let Some((block, rest)) = clean.split_once('[') {
                let index: usize = rest.trim_end_matches(']').parse().unwrap();
                let block_path = segments.iter().cloned().chain([block.to_owned()]).collect::<Vec<_>>().join("/");
                while tag.root().field_path(&block_path).unwrap().as_block().unwrap().len() <= index {
                    add(&mut tag, &block_path);
                }
            }
            segments.push(clean);
        }
        let path = segments.join("/");
        assert_eq!(editors.editor_at(tag.root(), &path), Some("marker_names"), "H4 {path}");
    }
}
