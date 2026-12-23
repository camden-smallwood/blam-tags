//! Pins of each front end's spelling. `baboon` and `shell` are the options
//! each one passes; the strings are what Baboon's `core/format.rs` and the
//! shell's `format.rs` printed before they moved here, so a change shows up as
//! a failed pin rather than as drift between the two.

use super::*;
use crate::math::{Bounds, RealEulerAngles2d, RealEulerAngles3d, RealPoint3d};

fn baboon() -> FormatOptions {
    FormatOptions { hex: false, angle_unit: AngleUnit::Degrees, unset_reference: "" }
}

fn shell() -> FormatOptions {
    FormatOptions::default()
}

fn index() -> TagNameIndex {
    TagNameIndex::from_meta_json(&serde_json::json!({"tag_index": {"bitm": "bitmap", "bipd": "biped"}})).unwrap()
}

fn both(value: &TagFieldData) -> (String, String) {
    let index = index();
    (format_value(&index, value, baboon()), format_value(&index, value, shell()))
}

fn reference(group: [u8; 4], path: &str) -> TagFieldData {
    TagFieldData::TagReference(TagReferenceData {
        group_tag_and_name: Some((u32::from_be_bytes(group), path.to_owned())),
    })
}

/// The values both front ends spell alike.
#[test]
fn shared_spellings_are_the_same_under_both_options() {
    let same = [
        (TagFieldData::String("abc".into()), "\"abc\""),
        (TagFieldData::StringId(StringIdData { string: "idle".into() }), "\"idle\""),
        (TagFieldData::StringId(StringIdData { string: String::new() }), "NONE"),
        (reference(*b"bitm", "a\\b"), "a\\b.bitmap"),
        (reference(*b"zzzz", "a\\b"), "zzzz:a\\b"),
        (TagFieldData::Data(vec![0; 3]), "data [3 bytes]"),
        (TagFieldData::ShortInteger(-2), "-2"),
        (TagFieldData::QwordInteger(7), "7"),
        (TagFieldData::ShortEnum { value: 2, name: Some("two".into()) }, "2 (two)"),
        (TagFieldData::LongEnum { value: 9, name: None }, "9"),
        (TagFieldData::WordFlags { value: 5, names: vec![(0, "a".into()), (2, "c".into())] }, "0x0005 [a, c]"),
        (TagFieldData::ByteFlags { value: 0, names: vec![] }, "0x00 (none set)"),
        (TagFieldData::LongBlockFlags(u32::MAX), "0xFFFFFFFF"),
        (TagFieldData::ShortBlockIndex(-1), "NONE"),
        (TagFieldData::CustomCharBlockIndex(3), "3"),
        (TagFieldData::Real(0.5), "0.5"),
        (TagFieldData::RealPoint3d(RealPoint3d { x: 1.0, y: 2.0, z: 3.0 }), "x=1, y=2, z=3"),
        (TagFieldData::ShortIntegerBounds(Bounds { lower: 1, upper: 4 }), "1..4"),
        (TagFieldData::RealBounds(Bounds { lower: 0.25, upper: 1.0 }), "0.25..1"),
        (TagFieldData::Tag(u32::from_be_bytes(*b"bipd")), "bipd"),
        (TagFieldData::Custom(vec![0; 2]), "custom [2 bytes]"),
    ];
    for (value, expected) in same {
        let (b, s) = both(&value);
        assert_eq!((b.as_str(), s.as_str()), (expected, expected), "{value:?}");
    }
}

/// Where the two disagree: the angle unit and the unset reference.
#[test]
fn the_options_carry_the_known_differences() {
    let angle = std::f32::consts::FRAC_PI_6;
    assert_eq!(both(&TagFieldData::Angle(angle)), ("30.00 deg (0.5236 rad)".into(), "0.5236 rad (30.00 deg)".into()));
    let (b, s) = both(&TagFieldData::RealEulerAngles2d(RealEulerAngles2d { yaw: std::f32::consts::PI, pitch: 0.0 }));
    assert_eq!(b, "yaw=180, pitch=0");
    assert_eq!(s, format!("yaw={}, pitch=0", std::f32::consts::PI));
    let (b, _) = both(&TagFieldData::RealEulerAngles3d(RealEulerAngles3d { yaw: 0.0, pitch: 0.0, roll: std::f32::consts::PI }));
    assert_eq!(b, "yaw=0, pitch=0, roll=180");
    let (b, s) = both(&TagFieldData::AngleBounds(Bounds { lower: 0.0, upper: std::f32::consts::PI }));
    assert_eq!(b, "0..180");
    assert_eq!(s, format!("0..{}", std::f32::consts::PI));

    let null = TagFieldData::TagReference(TagReferenceData { group_tag_and_name: None });
    assert_eq!(both(&null), (String::new(), "NONE".into()));
    // A classic unset reference keeps its group; a NUL-only path is unset too.
    assert_eq!(both(&reference(*b"effe", "")), (String::new(), "NONE".into()));
    assert_eq!(both(&reference(*b"bitm", "\0")), (String::new(), "NONE".into()));
}

/// Hex shows the stored bits at the type's width; `tag` values round-trip.
#[test]
fn hex_and_tag_values() {
    let hex = FormatOptions { hex: true, ..shell() };
    let index = index();
    assert_eq!(format_value(&index, &TagFieldData::CharInteger(-1), hex), "0xFF");
    assert_eq!(format_value(&index, &TagFieldData::LongInteger(-2), hex), "0xFFFFFFFE");
    assert_eq!(format_value(&index, &TagFieldData::WordInteger(0x1F), hex), "0x001F");
    assert_eq!(format_value(&index, &TagFieldData::Int64Integer(1), hex), "0x0000000000000001");
    assert_eq!(format_value(&index, &TagFieldData::Tag(u32::MAX), shell()), "NONE");
    assert_eq!(format_value(&index, &TagFieldData::Tag(0), shell()), "");
    assert_eq!(format_value(&index, &TagFieldData::Tag(0x0102_0304), shell()), "0x01020304");
}

#[test]
fn references_in_json_are_spelled_as_in_text_and_unset_is_null() {
    let index = index();
    assert_eq!(value_to_json(&index, &reference(*b"bitm", "a\\b")), serde_json::json!("a\\b.bitmap"));
    assert_eq!(value_to_json(&index, &reference(*b"effe", "")), Value::Null);
}

/// The first game to name a group keeps it; Halo 5 only fills gaps.
#[test]
fn halo5_only_fills_gaps_in_the_shared_index() {
    let root = crate::test_kits::TempDir::new("blam-tags-text-index");
    let meta = |game: &str, json: &str| {
        std::fs::create_dir_all(root.join(game)).unwrap();
        std::fs::write(root.join(game).join("_meta.json"), json).unwrap();
    };
    meta("zz_game", r#"{"tag_index":{"weat":"later_weather_system","bipd":"biped"}}"#);
    meta(HALO5_DEFINITIONS, r#"{"tag_index":{"weat":"weapon_attachment","wpfz":"only_in_halo5"}}"#);
    meta("aa_game", r#"{"tag_index":{"weat":"weather_system"}}"#);
    let index = TagNameIndex::load_from_definitions(&root);
    let halo5 = TagNameIndex::load_game_folder(&root, HALO5_DEFINITIONS).unwrap();

    let weat = u32::from_be_bytes(*b"weat");
    assert_eq!(index.name_for(weat), Some("weather_system"));
    assert_eq!(index.group_tag_for("later_weather_system"), Some(weat));
    assert_eq!(index.group_tag_for("only_in_halo5"), Some(u32::from_be_bytes(*b"wpfz")));
    assert_eq!(halo5.name_for(weat), Some("weapon_attachment"));
    assert_eq!(index.group_label(u32::from_be_bytes(*b"bipd")), "bipd (biped)");
    assert_eq!(index.group_label(u32::from_be_bytes(*b"none")), "none");
}

#[test]
fn a_meta_without_a_tag_index_is_refused() {
    assert!(matches!(
        TagNameIndex::from_meta_json(&serde_json::json!({})),
        Err(MetaError::MissingTagIndex { .. })
    ));
}

#[test]
fn loading_only_the_tag_index_preserves_json_object_order_and_skips_unusable_entries() {
    let root = crate::test_kits::TempDir::new("blam-tags-text-meta");
    let meta = root.join("_meta.json");
    let json = r#"{
        "tag_index": {"gone": "replaced"},
        "extra": [null, false, -1, 2, 0.5, {"tag_index": {"nope": "nested"}}],
        "tag_index": {
            "weat": "overwritten", "rm": "short spelling", "rm  ": "with spaces",
            "bipd": "same name", "weat": "same name", "bitm": {"name":"bitmap"}, "invalid": "bad key"
        }
    }"#;
    std::fs::write(&meta, json).unwrap();
    let loaded = TagNameIndex::load_meta(&meta).unwrap();
    let full = TagNameIndex::from_meta_json(&serde_json::from_str(json).unwrap()).unwrap();
    assert_eq!(loaded.name_for_group_tag, full.name_for_group_tag);
    assert_eq!(loaded.group_tag_for_name, full.group_tag_for_name);
    assert_eq!(loaded.name_for(u32::from_be_bytes(*b"rm  ")), Some("with spaces"));
    // A repeated raw key replaces its value without moving within the map.
    assert_eq!(loaded.group_tag_for("same name"), Some(u32::from_be_bytes(*b"bipd")));
    assert_eq!(loaded.name_for(u32::from_be_bytes(*b"bitm")), None);
    assert_eq!(loaded.group_tag_for("replaced"), None);
}

#[test]
fn loading_metadata_distinguishes_missing_index_and_invalid_json() {
    let root = crate::test_kits::TempDir::new("blam-tags-text-invalid-meta");
    let meta = root.join("_meta.json");
    assert!(matches!(TagNameIndex::load_meta(&meta), Err(MetaError::Read { path, .. }) if path == meta));

    for json in ["null", r#"[{"tag_index":{}}]"#, r#"{"tag_index":{},"tag_index":null}"#] {
        std::fs::write(&meta, json).unwrap();
        assert!(matches!(TagNameIndex::load_meta(&meta), Err(MetaError::MissingTagIndex { path: Some(path) }) if path == meta));
    }
    for json in [
        r#"{"tag_index":{},"extra":[1,]}"#,
        r#"{"tag_index":{},"extra":"\uD800"}"#,
        r#"{"tag_index":{},"extra":1e999}"#,
        r#"{"tag_index":{}} false"#,
    ] {
        std::fs::write(&meta, json).unwrap();
        assert!(matches!(TagNameIndex::load_meta(&meta), Err(MetaError::Parse { path, .. }) if path == meta));
    }
}
