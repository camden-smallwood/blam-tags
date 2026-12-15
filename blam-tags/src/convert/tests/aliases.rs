//! Tests of schema field aliases: former names, markers and struct keys.

use super::*;

/// A `{former name}` alias spelled with underscores pairs with the field
/// it renames, looked up the way the matcher looks it up.
#[test]
fn an_underscored_former_name_pairs_with_its_rename() {
    let schema = serde_json::json!({
        "structs": {
            "camera_fx": {
                "guid": "00000000000000000000000000000000",
                "fields": [{ "name": "bloom_highlight{bloom_point}", "type": "struct" }],
            },
        },
    });
    let mut aliases = SchemaFieldAliases::default();
    aliases.absorb(&schema);
    let (highlight, point) = (clean_field_key("bloom_highlight"), clean_field_key("bloom_point"));
    assert!(aliases.matches([0; 16], "camera_fx", &highlight, &point));
    assert!(aliases.matches([0; 16], "camera_fx", &point, &highlight));
}

/// A read-only or hidden marker after a `:units` annotation still marks
/// the field, as it does in the engine's own parse of the name.
#[test]
fn a_marker_after_the_units_still_marks_the_field() {
    let schema = serde_json::json!({
        "structs": {
            "physics": {
                "guid": "00000000000000000000000000000000",
                "fields": [
                    { "name": "mass:kg*!", "type": "real" },
                    { "name": "field of view:degrees*", "type": "real" },
                ],
            },
        },
    });
    let mut aliases = SchemaFieldAliases::default();
    aliases.absorb(&schema);
    let key = schema_struct_key([0; 16], "physics");
    assert!(aliases.is_editor_owned(&key, &clean_field_key("mass")));
    assert!(aliases.is_engine_managed(&key, &clean_field_key("mass")));
    assert!(aliases.is_editor_owned(&key, &clean_field_key("field of view")));
    assert!(!aliases.is_engine_managed(&key, &clean_field_key("field of view")));
}

/// The fast path in `clean_field_key` must agree with the full round trip
/// for every field name any schema declares.
#[test]
fn clean_field_key_is_the_round_trip_for_every_schema_name() {
    // The definitions are in the repository, so a missing folder is a
    // broken checkout, not a reason to pass with nothing checked.
    let root = locate_definitions_root();
    let games = std::fs::read_dir(&root)
        .unwrap_or_else(|error| panic!("read {}: {error}", root.display()));
    let mut checked = 0;
    for game in games.flatten().filter(|g| g.path().is_dir()) {
        for definition in walk_files(&game.path())
            .into_iter()
            .filter(|p| p.extension().is_some_and(|e| e == "json"))
            .filter(|p| !p.file_name().unwrap().to_string_lossy().starts_with('_'))
        {
            let Ok(layout) = crate::tag_files::tag_group_layout::TagLayout::from_json(&definition) else { continue };
            for field in &layout.fields {
                let name = layout.get_string(field.name_offset).unwrap_or("");
                assert_eq!(clean_field_key(name), clean_field_key_round_trip(name), "{name:?}");
                checked += 1;
            }
        }
    }
    for name in ["", "  ", "a ", "Foo Bar", "x}", "ambient color:[0,255]", "a/b", "t#1", "p[2]"] {
        assert_eq!(clean_field_key(name), clean_field_key_round_trip(name), "{name:?}");
    }
    eprintln!("{checked} schema field names checked");
}

/// A struct key is the GUID, or the lowercased name when the GUID is the
/// all-zero one every classic struct carries.
#[test]
fn a_struct_key_is_the_guid_or_the_classic_name() {
    let guid = [0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF, 0, 0x10, 0xFF, 0x0A, 0xA0, 0x5C, 0xC5, 0x99];
    assert_eq!(schema_struct_key(guid, "ignored"), StructKey::Guid(guid));
    assert_eq!(schema_struct_key([0; 16], "Weapon_Block"), StructKey::Name("weapon_block".to_owned()));
}

#[test]
fn schema_alias_table_maps_renamed_render_model_coefficient() {
    let definitions = locate_definitions_root();
    let aliases =
        SchemaFieldAliases::load(&definitions.join("haloreach_mcc/render_model.json")).unwrap();
    let guid = parse_schema_guid("411d27e578471259100c498a81d58751").unwrap();
    assert!(aliases.matches(guid, "default_lightprobe", "spherical harmonic", "coefficient"));
}

/// A classic game's aliases must not leak between its structs.
///
/// Every struct in `haloce_mcc` and `halo2_mcc` carries an all-zero GUID, so
/// a GUID-keyed table collapses the whole group into one bucket and starts
/// answering "yes, those two field names are aliases" for arbitrary pairs
/// from unrelated structs. Keying falls back to the struct's own name — a
/// JSON object key, unique within the group — precisely for these profiles.
#[test]
fn a_zero_guid_struct_is_keyed_by_name_so_classic_aliases_do_not_collide() {
    let zero = [0u8; 16];
    let real = parse_schema_guid("411d27e578471259100c498a81d58751").unwrap();
    // Two different zero-GUID structs get two different keys...
    assert_ne!(
        schema_struct_key(zero, "weapon_block_struct"),
        schema_struct_key(zero, "unit_block_struct")
    );
    // ...while a real GUID keys on itself, so a rename still shares an entry.
    assert_eq!(
        schema_struct_key(real, "weapon_group"),
        schema_struct_key(real, "weapon_block_struct")
    );

    // And on a real classic schema, an alias found in one struct must not
    // answer for a field name that lives in another.
    // First on a schema small enough to state the refusal outright.
    let schema = serde_json::json!({
        "structs": {
            "weapon_block_struct": {
                "guid": "00000000000000000000000000000000",
                "fields": [{ "name": "magazine{clip}", "type": "block" }],
            },
            "unit_block_struct": {
                "guid": "00000000000000000000000000000000",
                "fields": [{ "name": "magazine", "type": "block" }],
            },
        },
    });
    let mut synthetic = SchemaFieldAliases::default();
    synthetic.absorb(&schema);
    assert!(synthetic.matches(zero, "weapon_block_struct", "magazine", "clip"));
    assert!(
        !synthetic.matches(zero, "unit_block_struct", "magazine", "clip"),
        "an alias declared in one zero-GUID struct answered for another"
    );

    let definitions = locate_definitions_root();
    let path = definitions.join("halo2_mcc/weapon.json");
    if !path.is_file() {
        eprintln!("skipping: no halo2_mcc definitions");
        return;
    }
    let aliases = SchemaFieldAliases::load(&path).unwrap();
    let buckets = aliases.by_struct.len();
    assert!(
        buckets > 1,
        "a zero-GUID classic group collapsed into {buckets} alias bucket(s)"
    );
}

/// Run a real Halo 3 biped into Reach tracing one field, so the
/// matcher prints why `root offset max scale` finds no home.
///
/// Every precondition for the `{former name}` alias was verified separately and
/// all of them hold, so the remaining possibilities are about the matcher's
/// context rather than the table: a candidate already consumed, a struct pair
/// that is never visited, or a struct identity that differs from the one the
/// alias table was keyed with.
#[test]
#[ignore = "diagnostic; needs the editing kits"]
fn report_why_the_ground_fitting_alias_does_not_fire() {
    let (Some(h3), Some(reach)) = (
        kit_tags("BLAM_TEST_H3EK"),
        kit_tags("BLAM_TEST_HREK"),
    ) else {
        eprintln!("skipping: needs H3EK and HREK");
        return;
    };
    let definitions = locate_definitions_root();
    let source_index = GameTagIndex::load(&definitions, "halo3_mcc").unwrap();
    let target_index = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let Some(&group_tag) =
        chain_sweep::extension_to_group_tag(&source_index).get("biped")
    else {
        return;
    };
    let templates = NativeTemplateIndex::build(&reach, &target_index);
    // The same picker the numeric sweep uses, so the two diagnostics are
    // talking about the same tag. Reading "a" biped instead of "the" biped is
    // exactly how a fix can look proven while the ranking disagrees.
    let sampled = chain_sweep::first_tag_by_extension(&h3);
    let candidates = sampled
        .get("biped")
        .cloned()
        .into_iter()
        .chain(tags_with_extension(&h3, "biped").into_iter().take(4))
        .collect::<Vec<_>>();
    for path in &candidates {
        let Ok(source) = read_tag_for_conversion(
            path,
            Some("halo3_mcc"),
            Some(definitions.as_path()),
            group_tag,
        ) else {
            continue;
        };
        let Some(fitting) = struct_at_path(source.root(), "ground fitting data") else {
            eprintln!("-- {} has no ground fitting data", path.display());
            continue;
        };
        eprintln!("== {}", path.display());
        eprintln!(
            "   source struct {:?} guid {}",
            fitting.definition().name(),
            fitting
                .definition()
                .guid()
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>()
        );
        for field in fitting.fields() {
            if !field.name().is_empty() {
                eprintln!("      source field {:?}", field.name());
            }
        }
        match analyze(
            &source,
            "halo3_mcc",
            "haloreach_mcc",
            &definitions,
            Some(&templates),
            &ConversionOptions {
                trace_field: Some("root offset max scale".to_owned()),
                ..ConversionOptions::default()
            },
        ) {
            Ok(draft) => {
                for issue in &draft.report.issues {
                    if issue.path == "trace"
                        || issue.path.contains("ground fitting")
                        || issue.path.contains("root offset")
                    {
                        eprintln!("   issue at {:?}: {}", issue.path, issue.message);
                    }
                }
                if let Some(fitting) = struct_at_path(draft.tag.root(), "ground fitting data") {
                    for field in fitting.fields() {
                        if !field.name().is_empty() {
                            eprintln!("      target field {:?}", field.name());
                        }
                    }
                } else {
                    eprintln!("   converted tag has no ground fitting data struct");
                }
            }
            Err(error) => eprintln!("   refused: {error}"),
        }
        return;
    }
    eprintln!("no H3 biped with a ground fitting data struct was found");
}

/// The schema's own `{former name}` marker resolves a rename.
///
/// Reach declares `root offset max scale idle{root offset max scale}` in
/// `biped_ground_fitting_data_struct`, and Halo 3 declares `root offset max
/// scale` in the struct with the *same* GUID — so the schema states the rename
/// outright and no reviewed rule should be needed. Hundreds of fields carry such
/// a marker, so this pins the mechanism rather than the one field.
#[test]
fn a_schema_former_name_marker_resolves_a_renamed_field() {
    let definitions = locate_definitions_root();
    let reach = definitions.join("haloreach_mcc").join("biped.json");
    if !reach.is_file() {
        eprintln!("skipping: no haloreach_mcc biped schema");
        return;
    }
    let aliases = SchemaFieldAliases::load(&reach).expect("reach biped schema loads");
    let guid = parse_schema_guid("3849958ee7443781036a85bab008781b")
        .expect("the ground-fitting struct guid");
    assert!(
        aliases.matches(
            guid,
            "biped_ground_fitting_data_struct",
            "root offset max scale idle",
            "root offset max scale",
        ),
        "the `{{root offset max scale}}` former-name marker did not register"
    );
    // And the reverse lookup, which is the direction the matcher uses when the
    // *source* schema is the one carrying the marker.
    assert!(aliases.matches(
        guid,
        "biped_ground_fitting_data_struct",
        "root offset max scale",
        "root offset max scale idle",
    ));
}
