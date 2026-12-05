//! Tests of whole conversions through the entry points: the indices, byte order, classic round trips and the field trace.

use super::*;

/// A game's tag index is parsed once and shared while its `_meta.json`
/// is unchanged.
#[test]
fn a_game_tag_index_is_loaded_once_per_meta_file() {
    let root = locate_definitions_root();
    GameTagIndex::load_cached(&root, "halo3_mcc").expect("Halo 3 tag index");
    let first = GameTagIndex::load_cached(&root, "halo3_mcc").expect("Halo 3 tag index");
    let second = GameTagIndex::load_cached(&root, "halo3_mcc").expect("Halo 3 tag index");
    assert!(std::sync::Arc::ptr_eq(&first, &second), "the second load re-parsed _meta.json");
    assert_eq!(first.by_tag.len(), GameTagIndex::load(&root, "halo3_mcc").unwrap().by_tag.len());
}

/// The byte-swap passes follow the source's byte order, not whether the
/// pair is one profile: a big-endian tag bound for another engine still
/// carries big-endian curves.
#[test]
fn a_big_endian_source_has_its_blobs_swapped_whatever_the_target() {
    let mut tag = TagFile::new(locate_definitions_root().join("haloreach_mcc/render_model.json"))
        .expect("Reach render_model schema");
    assert!(!source_blobs_need_swapping(&tag), "a little-endian source is already in order");
    tag.endian = Endian::Be;
    assert!(source_blobs_need_swapping(&tag));
}

#[test]
fn halo3_weapon_converts_to_odst_and_reopens() {
    let root = locate_definitions_root();
    let mut source = TagFile::new(root.join("halo3_mcc/weapon.json")).unwrap();
    seed_weapon_fields(&mut source);

    let draft = analyze_conversion(&source, "halo3_mcc", "halo3odst_mcc", &root, None).unwrap();
    assert!(draft.report.issues.iter().any(|issue| {
        issue.path == "target layout" && issue.message.contains("native editing-kit")
    }));
    assert_eq!(draft.tag.group().tag, u32::from_be_bytes(*b"weap"));
    assert_eq!(draft.tag.header.build_version, 1);
    assert_eq!(draft.tag.header.build_number, 1);
    assert_eq!(draft.tag.header.version, u32::MAX);
    assert!(draft.report.copied_exact() > 0);
    assert!(draft.report.converted_semantic() > 0);
    assert!(draft
        .tag
        .root()
        .fields()
        .filter_map(|field| field.value())
        .any(|value| matches!(value, TagFieldData::TagReference(reference) if reference.group_tag_and_name.as_ref().is_some_and(|(group, path)| *group == u32::from_be_bytes(*b"effe") && path == "objects\\test\\icon"))));
    assert_eq!(
        draft
            .tag
            .root()
            .field("magazines")
            .and_then(|field| field.as_block())
            .map(|block| block.len()),
        Some(1)
    );

    let mut path = std::env::temp_dir();
    path.push(format!(
        "baboon_conversion_weapon_{}_{}.weapon",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    draft.tag.write_atomic(&path).unwrap();
    let reopened = TagFile::read(&path).unwrap();
    assert_eq!(reopened.group().tag, u32::from_be_bytes(*b"weap"));
    let _ = fs::remove_file(path);
}

#[test]
fn halo3_weapon_analyzes_for_every_supported_later_profile() {
    let root = locate_definitions_root();
    let source = TagFile::new(root.join("halo3_mcc/weapon.json")).unwrap();
    for target in ["haloreach_mcc", "halo4_mcc", "halo2amp_mcc"] {
        let draft = analyze_conversion(&source, "halo3_mcc", target, &root, None)
            .unwrap_or_else(|error| panic!("{target}: {error}"));
        assert_eq!(draft.tag.group().tag, u32::from_be_bytes(*b"weap"));
        assert_eq!(draft.tag.header.build_version, 1);
        assert_eq!(
            draft.tag.header.build_number,
            if target == "haloreach_mcc" || target == "halo4_mcc" || target == "halo2amp_mcc" {
                2
            } else {
                1
            }
        );
        assert_eq!(draft.tag.header.version, u32::MAX);
        draft.tag.write_to_bytes().unwrap();
    }
}

/// Does a kit tag's embedded layout agree with the dumped schema about a
/// struct's GUID and name?
///
/// `SchemaFieldAliases` is keyed by `schema_struct_key(guid, name)`, built from
/// the JSON, but looked up with the GUID and name off the *runtime* struct. If a
/// kit's own layout disagrees, every `{former name}` alias in that struct is
/// unreachable — which would explain why Reach's
/// `root offset max scale idle{root offset max scale}` never pairs with Halo 3's
/// `root offset max scale` despite the table being provably correct.
#[test]
#[ignore = "diagnostic; needs the editing kits"]
fn report_runtime_versus_schema_struct_identity() {
    let Some(reach) = kit_tags("BLAM_TEST_HREK", "HREK") else {
        eprintln!("skipping: no HREK");
        return;
    };
    let definitions = locate_definitions_root();
    let index = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let Some(&group_tag) = chain_sweep::extension_to_group_tag(&index).get("biped")
    else {
        return;
    };
    let schema: Value = serde_json::from_slice(
        &fs::read(definitions.join("haloreach_mcc").join("biped.json")).unwrap(),
    )
    .unwrap();
    let declared = schema
        .get("structs")
        .and_then(Value::as_object)
        .map(|structs| {
            structs
                .iter()
                .filter_map(|(name, value)| {
                    Some((
                        name.to_ascii_lowercase(),
                        value.get("guid").and_then(Value::as_str)?.to_owned(),
                    ))
                })
                .collect::<HashMap<_, _>>()
        })
        .unwrap_or_default();
    for path in tags_with_extension(&reach, "biped").iter().take(3) {
        let Ok(tag) = read_tag_for_conversion(
            path,
            Some("haloreach_mcc"),
            Some(definitions.as_path()),
            group_tag,
        ) else {
            continue;
        };
        eprintln!("== {}", path.file_name().unwrap().to_string_lossy());
        let mut mismatches = 0usize;
        let mut checked = 0usize;
        compare_struct_identity(tag.root(), &declared, &mut checked, &mut mismatches);
        // What the kit's own layout calls the fields in the struct at issue.
        if let Some(fitting) = struct_at_path(tag.root(), "ground fitting data") {
            eprintln!(
                "   runtime `ground fitting data` struct = {:?} guid {}",
                fitting.definition().name(),
                fitting
                    .definition()
                    .guid()
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>()
            );
            for field in fitting.fields() {
                if !field.name().is_empty() {
                    eprintln!("      field {:?}", field.name());
                }
            }
        } else {
            eprintln!("   this biped has no `ground fitting data` struct at the root");
        }
        eprintln!("   {checked} structs checked, {mismatches} disagreed with the schema");
        break;
    }
}

fn compare_struct_identity(
    value: TagStruct<'_>,
    declared: &HashMap<String, String>,
    checked: &mut usize,
    mismatches: &mut usize,
) {
    let definition = value.definition();
    let name = definition.name().to_ascii_lowercase();
    let runtime = definition
        .guid()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    if let Some(schema_guid) = declared.get(&name) {
        *checked += 1;
        if !schema_guid.eq_ignore_ascii_case(&runtime) {
            *mismatches += 1;
            eprintln!("   MISMATCH {name}: runtime {runtime} vs schema {schema_guid}");
        }
    } else if name.contains("ground_fitting") || name.contains("ground fitting") {
        eprintln!("   runtime struct {name:?} is not named in the schema at all");
    }
    for field in value.fields() {
        if let Some(child) = field.as_struct() {
            compare_struct_identity(child, declared, checked, mismatches);
        }
        if let Some(block) = field.as_block() {
            for element in block.iter().take(1) {
                compare_struct_identity(element, declared, checked, mismatches);
            }
        }
        if let Some(array) = field.as_array() {
            for element in array.iter().take(1) {
                compare_struct_identity(element, declared, checked, mismatches);
            }
        }
    }
}

/// Every Halo CE -> Halo 2 conversion the kits can produce must survive the
/// classic encoder's own decode-verify.
///
/// This is the regression guard for the empty-path tag reference: a reference
/// converted to `Some((group, ""))` used to be written as `group + NUL` with
/// an inline length of 0, and the decoder reads length 0 as "no path" and
/// consumes nothing — so each one shifted the rest of the body by a byte and
/// the next block header was read off by one. It took out `sky` (1 stray
/// byte), `weapon` (2) and `scenario`, and it is exactly the class of damage
/// that makes a written tag fail to open in the target game's tools while
/// still looking plausible.
#[test]
fn every_classic_conversion_the_kits_can_make_survives_write_verification() {
    let (Some(h1), Some(h2)) = (
        kit_tags("BLAM_TEST_HCEEK", "HCEEK"),
        kit_tags("BLAM_TEST_H2EK", "H2EK"),
    ) else {
        eprintln!("skipping: needs HCEEK and H2EK");
        return;
    };
    let definitions = locate_definitions_root();
    let source_index = GameTagIndex::load(&definitions, "haloce_mcc").unwrap();
    let by_ext = chain_sweep::extension_to_group_tag(&source_index);
    let scratch = scratch("classic_verify");
    let mut written = 0usize;
    let mut failures = Vec::new();
    for group in ["sky", "weapon", "scenario", "projectile", "camera_track", "biped"] {
        let (Some(&group_tag), Some(path)) = (
            by_ext.get(group),
            tags_with_extension(&h1, group).into_iter().next(),
        ) else {
            continue;
        };
        let Ok(source) = read_tag_for_conversion(
            &path,
            Some("haloce_mcc"),
            Some(definitions.as_path()),
            group_tag,
        ) else {
            continue;
        };
        // A refusal is a failure of the conversion under test, not a
        // sample to pass over: each group has one sample, so skipping it
        // would let all but one group refuse unnoticed.
        let draft = match analyze_conversion(
            &source,
            "haloce_mcc",
            "halo2_mcc",
            &definitions,
            Some(h2.as_path()),
        ) {
            Ok(draft) => draft,
            Err(error) => {
                failures.push(format!("{group}: refused: {error}"));
                continue;
            }
        };
        let output = scratch.join(format!("{group}.{}", draft.target_extension));
        if let Some(parent) = output.parent() {
            let _ = fs::create_dir_all(parent);
        }
        // `write_atomic` decode-verifies a classic container before it
        // commits, so this is the same check the real save path performs.
        match draft.tag.write_atomic(&output) {
            Ok(()) => written += 1,
            Err(error) => failures.push(format!("{group}: {error}")),
        }
        let _ = fs::remove_file(&output);
    }
    let _ = fs::remove_dir_all(&scratch);
    assert!(written > 0, "no Halo CE tag converted; are the kits installed?");
    assert!(failures.is_empty(), "classic conversions refused or failed verification: {failures:#?}");
}

/// Walk a converted classic tag's root fields and predict where each
/// trailing payload lands, so a reported block offset can be attributed to a
/// field.
///
/// The decoder reports which block ran off the end and at what body offset.
/// That is only actionable next to the offsets the *model* implies: the field
/// whose predicted end disagrees with the reported header position is the one
/// whose encoded length is wrong.
#[test]
#[ignore = "diagnostic; needs the editing kits"]
fn report_predicted_classic_trailing_offsets() {
    let (Some(h1), Some(h2)) = (
        kit_tags("BLAM_TEST_HCEEK", "HCEEK"),
        kit_tags("BLAM_TEST_H2EK", "H2EK"),
    ) else {
        eprintln!("skipping: needs HCEEK and H2EK");
        return;
    };
    let definitions = locate_definitions_root();
    let source_index = GameTagIndex::load(&definitions, "haloce_mcc").unwrap();
    let by_ext = chain_sweep::extension_to_group_tag(&source_index);
    for group in ["sky", "weapon"] {
        let (Some(&group_tag), Some(path)) = (
            by_ext.get(group),
            tags_with_extension(&h1, group).into_iter().next(),
        ) else {
            continue;
        };
        let Ok(source) = read_tag_for_conversion(
            &path,
            Some("haloce_mcc"),
            Some(definitions.as_path()),
            group_tag,
        ) else {
            continue;
        };
        let Ok(draft) = analyze_conversion(
            &source,
            "haloce_mcc",
            "halo2_mcc",
            &definitions,
            Some(h2.as_path()),
        ) else {
            eprintln!("== {group}: refused");
            continue;
        };
        let root = draft.tag.root();
        eprintln!("== {group} root fixed size {}", root.definition().size());
        let mut at = root.definition().size();
        for field in root.fields() {
            let key = clean_field_key(field.name());
            let before = at;
            let note = match field.field_type() {
                TagFieldType::TagReference => match field.value() {
                    Some(TagFieldData::TagReference(reference)) => {
                        match &reference.group_tag_and_name {
                            Some((_, name)) => {
                                at += name.len() + 1;
                                format!("ref {name:?} -> {} trailing", name.len() + 1)
                            }
                            None => "ref null -> 0 trailing".to_owned(),
                        }
                    }
                    _ => "ref (unreadable)".to_owned(),
                },
                TagFieldType::Data => {
                    let len = field.as_data().map(<[u8]>::len).unwrap_or(0);
                    at += len;
                    format!("data -> {len} trailing")
                }
                TagFieldType::Block => {
                    let Some(block) = field.as_block() else {
                        continue;
                    };
                    let count = block.len();
                    if count == 0 {
                        "block empty -> 0 trailing".to_owned()
                    } else {
                        let size = block.definition().struct_definition().size();
                        at += 16 + count * size;
                        format!("block {count} x {size} -> {} trailing", 16 + count * size)
                    }
                }
                _ => continue,
            };
            eprintln!("   at {before:>6}  {key:34} {note}");
        }
        eprintln!("   predicted end of root trailing: {at}");
    }
}

/// Which stage breaks a classic tag's byte layout: reading, resetting, or
/// converting.
///
/// Three Halo CE -> Halo 2 conversions fail write verification with the block
/// header read 1-2 bytes early, i.e. the encoder emitted too few bytes
/// somewhere before it. Read-then-write is supposed to be byte-exact, so this
/// narrows the desync to a stage rather than guessing at a field.
#[test]
#[ignore = "diagnostic; needs the editing kits"]
fn report_which_stage_desyncs_a_classic_tag() {
    let Some(h2) = kit_tags("BLAM_TEST_H2EK", "H2EK") else {
        eprintln!("skipping: no H2EK");
        return;
    };
    let definitions = locate_definitions_root();
    let index = GameTagIndex::load(&definitions, "halo2_mcc").unwrap();
    let by_ext = chain_sweep::extension_to_group_tag(&index);
    let scratch_dir = crate::test_kits::TempDir::new("baboon-desync");
    for group in ["weapon", "sky", "scenario"] {
        let Some(&group_tag) = by_ext.get(group) else {
            continue;
        };
        let Some(path) = tags_with_extension(&h2, group).into_iter().next() else {
            eprintln!("   {group:10} no kit tag");
            continue;
        };
        let Ok(tag) = read_tag_for_conversion(
            &path,
            Some("halo2_mcc"),
            Some(definitions.as_path()),
            group_tag,
        ) else {
            eprintln!("   {group:10} unreadable");
            continue;
        };
        let original = std::fs::read(&path).unwrap_or_default();
        let rewritten = tag.write_to_bytes();
        let round_trip = match &rewritten {
            Ok(bytes) if *bytes == original => "byte-exact".to_owned(),
            Ok(bytes) => format!("differs ({} vs {} bytes)", bytes.len(), original.len()),
            Err(error) => format!("encode failed: {error}"),
        };

        // Now reset only, no conversion, and see whether the result still
        // decodes. If it does not, the desync is in the reset rather than in
        // any field mapping.
        let mut reset = read_tag_for_conversion(
            &path,
            Some("halo2_mcc"),
            Some(definitions.as_path()),
            group_tag,
        )
        .expect("re-read");
        let aliases =
            SchemaFieldAliases::load(&definitions.join("halo2_mcc").join(format!("{group}.json")))
                .unwrap_or_default();
        let reset_state = match reset_tag_to_defaults(&mut reset, Some(&aliases)) {
            Err(error) => format!("reset refused: {error}"),
            // `write_atomic` decode-verifies a classic container before it
            // commits, so writing to a scratch path is the real check.
            Ok(()) => {
                let scratch = scratch_dir.join(format!("desync.{group}"));
                match reset.write_atomic(&scratch) {
                    Ok(()) => "decodes".to_owned(),
                    Err(error) => format!("DESYNC: {error}"),
                }
            }
        };
        eprintln!("   {group:10} round-trip {round_trip}; after reset {reset_state}");
    }
}

/// A byte-order upgrade refuses a schema-built start whatever the options
/// ask for: preferring the definitions must not get around the refusal.
#[test]
fn preferring_the_definitions_does_not_lift_the_byte_order_refusal() {
    let definitions = locate_definitions_root();
    let mut source = TagFile::new(definitions.join("haloreach_mcc").join("light.json"))
        .expect("a Reach light from the schema");
    source.endian = Endian::Be;
    for prefer_definitions in [false, true] {
        let options = ConversionOptions { prefer_definitions, ..ConversionOptions::default() };
        let refusal = analyze(&source, "haloreach_mcc", "haloreach_mcc", &definitions, None, &options)
            .err()
            .unwrap_or_else(|| panic!("converted with prefer_definitions = {prefer_definitions}"));
        assert!(refusal.contains("ships no light to start from"), "{refusal}");
    }
}

/// A traced field's matcher candidates land on the report, not on stderr.
#[test]
fn a_traced_field_is_reported_at_the_trace_path() {
    let definitions = locate_definitions_root();
    let source = TagFile::new(definitions.join("halo3_mcc").join("light.json"))
        .expect("a Halo 3 light from the schema");
    let plain = analyze(&source, "halo3_mcc", "haloreach_mcc", &definitions, None, &ConversionOptions::default())
        .expect("the light converts");
    assert!(plain.report.issues.iter().all(|issue| issue.path != "trace"));
    let key = source
        .root()
        .fields()
        .map(|field| clean_field_key(field.name()))
        .find(|key| !key.is_empty())
        .expect("a named field");
    let options = ConversionOptions { trace_field: Some(key.clone()), ..ConversionOptions::default() };
    let traced = analyze(&source, "halo3_mcc", "haloreach_mcc", &definitions, None, &options)
        .expect("the light converts");
    let trace: Vec<&ConversionIssue> =
        traced.report.issues.iter().filter(|issue| issue.path == "trace").collect();
    assert!(trace.first().is_some_and(|issue| issue.message.contains(&format!("{key:?}"))), "{key}");
    assert_eq!(traced.tag.write_to_bytes().map(|b| b.len()).ok(), plain.tag.write_to_bytes().map(|b| b.len()).ok());
}
