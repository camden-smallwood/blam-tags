//! A gbxmodel keeps its markers on its permutations, and a JMS built from one
//! has to carry them or `tool` rebuilds a model with no grips or hands.
//!
//! Needs the kit: set `BLAM_TEST_HCEEK` to its root.

mod common;

use blam_tags::jms::JmsFile;

#[test]
fn a_gbxmodel_jms_keeps_its_markers_in_the_jms_convention() {
    let Some(tag) =
        common::kit_classic_tag("BLAM_TEST_HCEEK", "haloce_mcc", "gbxmodel", "characters/cyborg/cyborg.gbxmodel")
    else {
        return;
    };
    let jms = JmsFile::from_gbxmodel(&tag).unwrap();

    let names: Vec<_> = jms.markers.iter().map(|marker| marker.name.as_str()).collect();
    assert!(names.contains(&"left hand"), "{names:?}");
    assert!(names.contains(&"right hand"), "{names:?}");

    // The tag's own value, to tell the convention from a copy.
    let root = tag.root();
    let regions = root.field("regions").and_then(|field| field.as_block()).unwrap();
    let stored = regions
        .iter()
        .flat_map(|region| {
            let permutations = region.field("permutations").and_then(|f| f.as_block()).unwrap();
            permutations
                .iter()
                .flat_map(|permutation| {
                    let block = permutation.field("markers").and_then(|f| f.as_block()).unwrap();
                    block.iter().collect::<Vec<_>>()
                })
                .collect::<Vec<_>>()
        })
        .find(|marker| marker.read_string("name").as_deref() == Some("left hand"))
        .unwrap();
    let stored = stored.read_quat("rotation");
    let marker = jms.markers.iter().find(|marker| marker.name == "left hand").unwrap();
    assert_eq!(marker.rotation, stored.conjugate());
    assert_ne!(marker.rotation, stored);

    // `tool` takes the 8200 value as is, so that one is what the tag stores.
    let mut text = Vec::new();
    jms.write(&mut text, 8200).unwrap();
    let text = String::from_utf8(text).unwrap();
    let lines: Vec<_> = text.lines().collect();
    let at = lines.iter().position(|line| *line == "left hand").unwrap();
    let written: Vec<f32> =
        lines[at + 3].split_whitespace().map(|value| value.parse().unwrap()).collect();
    let want = stored.to_array();
    assert!(written.iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-5), "{written:?} vs {want:?}");
}
