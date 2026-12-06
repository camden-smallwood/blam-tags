/// The public catalog is the one the converter loads: it parses as the
/// converter's own type, and carries the reviewed groups a caller would
/// otherwise have to find in a file.
#[test]
fn the_public_catalog_is_the_converters() {
    let text = crate::convert::conversion_mapping_catalog();
    let catalog = crate::convert::ConversionMappingCatalog::load().expect("the embedded catalog loads");
    let value: serde_json::Value = serde_json::from_str(text).expect("JSON");
    assert_eq!(value["version"], 1);
    let covered = value["covered_groups"].as_array().expect("covered_groups");
    assert!(!covered.is_empty());
    assert_eq!(covered.len(), catalog.covered_groups.len());
}

/// A tool reading the catalog's reviewed drops gets the converter's answer:
/// the same reason for a covered path and everything beneath it, none for a
/// sibling or another pair, and a draft the converter would refuse is
/// refused.
#[test]
fn accepted_drops_answer_as_the_converter_does() {
    let catalog = crate::convert::ConversionMappingCatalog::load().expect("the embedded catalog loads");
    let drops = crate::convert::AcceptedDrops::parse(crate::convert::conversion_mapping_catalog())
        .expect("the embedded catalog's drops parse");
    let ask = |path: &str, source: &str, target: &str| {
        let ours = drops.reason("model_animation_graph", source, target, path);
        let converter = catalog.accepted_drop_reason("model_animation_graph", source, target, path);
        assert_eq!(ours, converter, "{path} {source}->{target}");
        ours
    };
    assert!(ask("definitions/skeleton nodes/node joint flags", "haloreach_mcc", "haloce_evolved").is_some());
    assert!(
        ask("definitions/animations[3]/shared animation data[0]/facial wrinkle events[0]/wrinkle name", "haloreach_mcc", "haloce_evolved")
            .is_some(),
        "a rule covers everything beneath its path"
    );
    assert!(ask("definitions/skeleton nodes/name", "haloreach_mcc", "haloce_evolved").is_none(), "a sibling is not covered");
    assert!(
        ask("definitions/skeleton nodes/node joint flags", "haloce_evolved", "haloreach_mcc").is_none(),
        "a rule covers only the direction it names"
    );
    // The reference_drops section answers too.
    assert_eq!(
        drops.reason("model", "halo3_mcc", "haloreach_mcc", "lod_render_model"),
        catalog.accepted_drop_reason("model", "halo3_mcc", "haloreach_mcc", "lod_render_model"),
    );
    assert!(drops.reason("model", "halo3_mcc", "haloreach_mcc", "lod_render_model").is_some());

    let draft = r#"{"accepted_field_drops": [{"group": "model_animation_graph", "source_games": ["not_a_game"],
        "target_games": ["haloce_evolved"], "source_path": "definitions", "reason": "x"}]}"#;
    assert!(crate::convert::AcceptedDrops::parse(draft).is_err(), "a game that is not a profile is refused");
    let draft = r#"{"accepted_field_drops": [{"group": "model_animation_graph", "source_games": ["haloreach_mcc"],
        "target_games": ["haloce_evolved"], "source_path": "definitions", "reason": " "}]}"#;
    assert!(crate::convert::AcceptedDrops::parse(draft).is_err(), "an empty reason is refused");
}
