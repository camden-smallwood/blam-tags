//! Tests of value translation: enums, flags and flag families, integers, reals and angles.

use super::*;

/// A set bit the source schema has no name for is reported even when
/// other set bits are named, not only when none are.
#[test]
fn an_unnamed_flag_bit_beside_named_ones_is_found() {
    let names = vec![(0, "a".to_owned()), (2, "c".to_owned())];
    assert_eq!(unnamed_flag_bits(0b10_0000_0101, &names), vec![9]);
    assert!(unnamed_flag_bits(0b101, &names).is_empty());
    assert_eq!(unnamed_flag_bits(0b11, &[]), vec![0, 1]);
}

/// An enum option goes to its own name before one that reads the same
/// without its dashes: a model region's sort order `1` used to become
/// `-1` between Reach, Halo 4 and H2A, which put it in front.
#[test]
fn an_enum_option_goes_to_its_own_name_before_its_negative() {
    let definitions = locate_definitions_root();
    let model: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(definitions.join("haloreach_mcc/model.json")).unwrap())
            .unwrap();
    let names: Vec<&str> = model["enums_flags"]["region_sort_enum"]["options"]
        .as_array()
        .unwrap()
        .iter()
        .map(|name| name.as_str().unwrap())
        .collect();
    let index = |source: &str| enum_option_index(&names, source, |_| false).map(|(index, _)| names[index]);
    assert_eq!(index("1"), Some("1"));
    assert_eq!(index("-1"), Some("-1"));
    assert_eq!(index("4"), Some("4"));
    assert_eq!(index("5 (farthest)"), Some("5 (farthest)"));
    // The loose match and the catalog still apply when nothing is exact.
    assert_eq!(index("no_sorting"), Some("no sorting"));
    assert_eq!(enum_option_index(&names, "somewhere", |name| name == "0 (same as model)"), Some((6, true)));
}

/// A reviewed catalog rule beats a loose hit on an earlier option's
/// `{alias}`: Reach's `sRGB (gamma 2.2)` goes to Halo 3's `sRGB`, as the
/// catalog says, not to the `xRGB` option that once carried that name.
#[test]
fn a_catalog_rule_beats_a_loose_alias_on_an_earlier_option() {
    let names = ["linear", "xRGB (gamma about 2.0){SRGB (gamma 2.2)}", "gamma 2.0", "sRGB"];
    assert_eq!(
        enum_option_index(&names, "sRGB (gamma 2.2)", |name| name == "sRGB"),
        Some((3, true))
    );
    // With no rule the alias still answers.
    assert_eq!(enum_option_index(&names, "sRGB (gamma 2.2)", |_| false), Some((1, false)));
}

/// The set bits of a style's `Behaviors1` to `Behaviors7`, by name.
fn style_behaviors(tag: &TagFile) -> Vec<String> {
    (1..=7)
        .filter_map(|index| tag.root().field(&format!("Behaviors{index}")))
        .flat_map(|field| match field.value() {
            Some(TagFieldData::LongFlags { names, .. }) => {
                names.into_iter().map(|(_, name)| name).collect()
            }
            _ => Vec::new(),
        })
        .collect()
}

/// Set a style's behaviours by name, in whichever numbered field holds each.
fn set_style_behaviors(tag: &mut TagFile, wanted: &[&str]) {
    for index in 1..=7 {
        let name = format!("Behaviors{index}");
        let bits = match tag.root().field(&name).and_then(|field| field.options()) {
            Some(TagOptions::Flags(options)) => options
                .iter()
                .filter(|option| wanted.contains(&option.name))
                .fold(0u32, |bits, option| bits | (1 << option.bit)),
            _ => continue,
        };
        tag.root_mut()
            .field_mut(&name)
            .unwrap()
            .set(TagFieldData::LongFlags { value: bits as i32, names: Vec::new() })
            .unwrap();
    }
}

/// A heading bit reads the same as the bit it heads once dashes and case
/// are gone, so the exact name is tried first: ODST's `engage` used to land
/// on Halo 3's `------ENGAGE------`, leaving the AI unable to engage.
#[test]
fn a_flag_bit_goes_to_its_own_name_before_a_heading_that_reads_the_same() {
    assert!(option_names_match("------ENGAGE------", "engage"), "the loose match can't tell them apart");
    assert!(!names_match("------ENGAGE------", "engage", NameTier::Stored));
    assert!(names_match(" Engage*# comment", "engage", NameTier::Stored));
    // The tiered search refuses the heading for the real bit.
    let names = ["------ENGAGE------", "engage"];
    assert_eq!(find_option(names, "Engage", STRICT_OPTION_TIERS), Some((1, NameTier::Stored)));
    assert_eq!(numbered_stem("behaviors7"), Some("behaviors"));
    assert_eq!(numbered_stem("behaviors"), None);
    assert_eq!(numbered_stem("7"), None);

    let definitions = locate_definitions_root();
    let mut source = TagFile::new(definitions.join("halo3odst_mcc/style.json")).unwrap();
    let wanted = ["engage", "search", "retreat", "alert", "idle", "------ENGAGE------"];
    set_style_behaviors(&mut source, &wanted[..5]);
    let draft = analyze(&source, "halo3odst_mcc", "halo3_mcc", &definitions, None, &ConversionOptions::default())
        .unwrap();
    let landed = style_behaviors(&draft.tag);
    for name in &wanted[..5] {
        assert!(landed.iter().any(|landed| landed == name), "{name} didn't come across: {landed:?}");
    }
    assert!(
        !landed.iter().any(|landed| landed.starts_with('-')),
        "no heading was set in the source, so none is in the target: {landed:?}"
    );
}

/// ODST adds behaviours part way through a style's numbered lists, so the
/// rest move along, some into the next field: `go_to` and `activity` are in
/// ODST's `Behaviors7` but Halo 3's `Behaviors6`. The numbered fields are
/// one list, so they still find their bits, and only the ODST-only ones
/// are left behind.
#[test]
fn a_flag_bit_that_moved_to_the_next_numbered_field_still_comes_across() {
    let definitions = locate_definitions_root();
    let mut source = TagFile::new(definitions.join("halo3odst_mcc/style.json")).unwrap();
    set_style_behaviors(&mut source, &["go_to", "activity", "cure_isolation", "engineer_control"]);
    let draft = analyze(&source, "halo3odst_mcc", "halo3_mcc", &definitions, None, &ConversionOptions::default())
        .unwrap();
    let landed = style_behaviors(&draft.tag);
    assert_eq!(landed, ["go_to", "activity", "cure_isolation"]);
    let lost: Vec<&str> = draft
        .report
        .issues
        .iter()
        .filter(|issue| issue.kind == ConversionIssueKind::Unsupported)
        .map(|issue| issue.message.as_str())
        .collect();
    assert_eq!(lost, ["Target flags have no \"engineer_control\" bit"], "only the ODST-only one");
}

/// The Engineer's real style into Halo 3, against H3EK's own style layout:
/// every behaviour Halo 3 has comes across under its own name, and only
/// ODST's additions are left behind.
///
/// Self-skips without the kits.
#[test]
fn the_engineers_style_keeps_its_behaviours_in_halo_3() {
    let (Some(odst), Some(h3)) = (
        kit_tags("BLAM_TEST_ODSTEK", "H3ODSTEK"),
        kit_tags("BLAM_TEST_H3EK", "H3EK"),
    ) else {
        eprintln!("skipping: needs H3ODSTEK and H3EK");
        return;
    };
    let definitions = locate_definitions_root();
    let group_tag = u32::from_be_bytes(*b"styl");
    let path = odst.join("objects/characters/engineer/ai/engineer_freeform.style");
    let source = read_tag_for_conversion(&path, Some("halo3odst_mcc"), Some(&definitions), group_tag).unwrap();
    let groups = GameTagIndex::load(&definitions, "halo3_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&h3, &groups);
    let draft = analyze(
        &source,
        "halo3odst_mcc",
        "halo3_mcc",
        &definitions,
        Some(&templates),
        &ConversionOptions::default(),
    )
    .unwrap();
    let had = style_behaviors(&source);
    let landed = style_behaviors(&draft.tag);
    let odst_only = [
        "fight_positioning",
        "kungfu_cover",
        "inspect",
        "------ENGINEER------",
        "engineer_control",
        "engineer_control@free",
        "boost_allies",
    ];
    for name in had.iter().filter(|name| !odst_only.contains(&name.as_str())) {
        assert!(landed.contains(name), "{name} didn't come across: {landed:?}");
    }
    assert_eq!(landed.len(), had.iter().filter(|name| !odst_only.contains(&name.as_str())).count());
}

/// ODST's style tags on disk carry an older layout than the definitions,
/// with `Behaviors1` to `Behaviors6` only. Halo 3's `Behaviors7` has no
/// source field to pair with, but it is part of the family, so the
/// crewman's `cure_isolation` still lands in it.
///
/// Self-skips without the kits.
#[test]
fn a_six_field_style_fills_halo_3s_seventh_behaviors_field() {
    let (Some(odst), Some(h3)) = (
        kit_tags("BLAM_TEST_ODSTEK", "H3ODSTEK"),
        kit_tags("BLAM_TEST_H3EK", "H3EK"),
    ) else {
        eprintln!("skipping: needs H3ODSTEK and H3EK");
        return;
    };
    let definitions = locate_definitions_root();
    let path = odst.join("objects/characters/marine/ai/crewman.style");
    let (source, draft) = convert_kit_style(&path, &h3, &definitions);
    assert!(source.root().field("Behaviors7").is_none(), "the crewman's style on disk stops at Behaviors6");
    assert!(style_behaviors(&source).iter().any(|name| name == "cure_isolation"));
    let seventh: Vec<String> = match draft.tag.root().field("Behaviors7").and_then(|field| field.value()) {
        Some(TagFieldData::LongFlags { names, .. }) => names.into_iter().map(|(_, name)| name).collect(),
        other => panic!("Halo 3's style has a Behaviors7 long flags field: {other:?}"),
    };
    assert!(seventh.iter().any(|name| name == "cure_isolation"), "Behaviors7 holds {seventh:?}");
}

/// Every ODST style in the kit into Halo 3: each behaviour Halo 3 has
/// lands under its own name, and nothing else is set.
///
/// Self-skips without the kits.
#[test]
fn every_odst_style_keeps_the_behaviours_halo_3_has() {
    let (Some(odst), Some(h3)) = (
        kit_tags("BLAM_TEST_ODSTEK", "H3ODSTEK"),
        kit_tags("BLAM_TEST_H3EK", "H3EK"),
    ) else {
        eprintln!("skipping: needs H3ODSTEK and H3EK");
        return;
    };
    let definitions = locate_definitions_root();
    let mut styles = Vec::new();
    let mut folders = vec![odst];
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(&folder).unwrap().flatten() {
            let path = entry.path();
            if path.is_dir() {
                folders.push(path);
            } else if path.extension().is_some_and(|extension| extension.eq_ignore_ascii_case("style"))
                && !is_generated_output(&path)
            {
                styles.push(path);
            }
        }
    }
    styles.sort();
    assert!(!styles.is_empty(), "the ODST kit has style tags");
    let mut wrong = Vec::new();
    for path in &styles {
        let (source, draft) = convert_kit_style(path, &h3, &definitions);
        let offered: Vec<String> = (1..=7)
            .filter_map(|index| draft.tag.root().field(&format!("Behaviors{index}")))
            .flat_map(|field| match field.options() {
                Some(TagOptions::Flags(options)) => {
                    options.iter().map(|option| option.name.to_owned()).collect()
                }
                _ => Vec::new(),
            })
            .collect();
        let mut expected: Vec<String> =
            style_behaviors(&source).into_iter().filter(|name| offered.contains(name)).collect();
        let mut landed = style_behaviors(&draft.tag);
        expected.sort();
        landed.sort();
        if expected != landed {
            let missing: Vec<&String> = expected.iter().filter(|name| !landed.contains(name)).collect();
            let extra: Vec<&String> = landed.iter().filter(|name| !expected.contains(name)).collect();
            wrong.push(format!("{}: missing {missing:?}, extra {extra:?}", path.display()));
        }
    }
    assert!(wrong.is_empty(), "{} of {} styles:\n{}", wrong.len(), styles.len(), wrong.join("\n"));
}

/// Read a kit's ODST style and convert it to Halo 3 against H3EK's own
/// style layout.
fn convert_kit_style(path: &Path, h3: &Path, definitions: &Path) -> (TagFile, TagConversionDraft) {
    let group_tag = u32::from_be_bytes(*b"styl");
    let source = read_tag_for_conversion(path, Some("halo3odst_mcc"), Some(definitions), group_tag).unwrap();
    let groups = GameTagIndex::load(definitions, "halo3_mcc").unwrap();
    let templates = NativeTemplateIndex::build(h3, &groups);
    let draft = analyze(
        &source,
        "halo3odst_mcc",
        "halo3_mcc",
        definitions,
        Some(&templates),
        &ConversionOptions::default(),
    )
    .unwrap();
    (source, draft)
}

#[test]
fn integer_conversion_rejects_overflow() {
    assert!(integer_field_value(TagFieldType::ByteInteger, 256).is_none());
    assert!(integer_field_value(TagFieldType::CharInteger, -129).is_none());
    assert!(matches!(
        integer_field_value(TagFieldType::WordInteger, 65_535),
        Some(TagFieldData::WordInteger(65_535))
    ));
}

#[test]
fn default_values_are_not_reported_as_meaningful() {
    assert!(!value_is_meaningful(TagFieldData::Real(0.0)));
    assert!(!value_is_meaningful(TagFieldData::TagReference(
        TagReferenceData {
            group_tag_and_name: None,
        }
    )));
    // A classic null reference: a group (CE's is -1) and no path.
    assert!(!value_is_meaningful(TagFieldData::TagReference(
        TagReferenceData {
            group_tag_and_name: Some((u32::MAX, String::new())),
        }
    )));
    assert!(value_is_meaningful(TagFieldData::TagReference(
        TagReferenceData {
            group_tag_and_name: Some((u32::from_be_bytes(*b"bipd"), r"objects\a".to_owned())),
        }
    )));
    assert!(!value_is_meaningful(TagFieldData::Data(Vec::new())));
    assert!(!value_is_meaningful(TagFieldData::ShortBlockIndex(-1)));
    assert!(!value_is_meaningful(TagFieldData::CustomCharBlockIndex(-1)));
    assert!(value_is_meaningful(TagFieldData::LongBlockIndex(0)));
}

/// A signedness rename carries the bits, not the arithmetic.
///
/// `-1` is the format's "no index" sentinel and appears everywhere. Halo
/// Reach declares an animation graph's IK `chain index` signed and Campaign
/// Evolved declares it unsigned; both store 0xFF. Range-checking the
/// mathematical value instead reported 2,124 losses on one character graph,
/// none of them real.
#[test]
fn a_signedness_rename_carries_the_bits() {
    use TagFieldType as T;
    // One byte, signed to unsigned and back.
    assert_eq!(reinterpret_same_width_integer(T::CharInteger, T::ByteInteger, -1), 255);
    assert_eq!(reinterpret_same_width_integer(T::ByteInteger, T::CharInteger, 255), -1);
    assert_eq!(reinterpret_same_width_integer(T::CharInteger, T::ByteInteger, 7), 7);
    // Wider pairs behave the same way.
    assert_eq!(reinterpret_same_width_integer(T::ShortInteger, T::WordInteger, -1), 65535);
    assert_eq!(reinterpret_same_width_integer(T::LongInteger, T::DwordInteger, -1), 4294967295);
    assert_eq!(reinterpret_same_width_integer(T::DwordInteger, T::LongInteger, 4294967295), -1);

    // Same signedness is left alone.
    assert_eq!(reinterpret_same_width_integer(T::CharInteger, T::CharInteger, -1), -1);
    // And so is a real width change, where the range check is the point.
    assert_eq!(reinterpret_same_width_integer(T::LongInteger, T::ByteInteger, -1), -1);
    assert_eq!(reinterpret_same_width_integer(T::CharInteger, T::LongInteger, -1), -1);
}

/// A non-finite source number never reaches the target tag.
///
/// A NaN in a written tag is exactly what makes the destination game's tools
/// refuse to open it, so the converter refuses the value and keeps the
/// target's default.
///
/// **This used to be anchored to a real Halo 2 projectile** whose
/// `material responses[0]/angular noise` read as NaN. It is not any more, and
/// the reason is worth recording: that NaN was never in the tag. Halo 2's
/// legacy-string engines store an `old_string_id` inline, so every field after
/// a name was being read 28 bytes early, and the "NaN" was the middle of some
/// neighbouring value. `adjust_layout_for_engine` fixed the read, and a scan
/// of 445 Halo 2 tags across six groups now finds **no** non-finite number
/// anywhere.
///
/// So the sample is synthetic now, which is the better test regardless: it
/// exercises the guard rather than the corpus, needs no kit, and cannot be
/// invalidated by a kit-reading fix the way the last one was.
#[test]
fn a_nan_in_the_source_does_not_reach_the_converted_tag() {
    let definitions = locate_definitions_root();
    let mut source = TagFile::new(definitions.join("halo3_mcc/weapon.json")).unwrap();
    let leaf = first_direct_leaf(&source, is_real_scalar);
    source
        .root_mut()
        .field_at_mut(leaf.ordinal)
        .unwrap()
        .set(real_field_value(leaf.field_type, f32::NAN))
        .unwrap();
    // The premise, asserted rather than assumed: a NaN really is in there to
    // be caught.
    let mut before = Vec::new();
    collect_numbers(source.root(), &mut before);
    assert!(
        before.iter().any(|(_, value, _)| !value.is_finite()),
        "the synthetic source should carry a NaN"
    );

    let draft = analyze(
        &source,
        "halo3_mcc",
        "haloreach_mcc",
        &definitions,
        None,
        &ConversionOptions::default(),
    )
    .expect("halo3 -> reach weapon converts");
    let mut after = Vec::new();
    collect_numbers(draft.tag.root(), &mut after);
    let carried: Vec<&str> = after
        .iter()
        .filter(|(_, value, _)| !value.is_finite())
        .map(|(path, _, _)| path.as_str())
        .collect();
    assert!(
        carried.is_empty(),
        "non-finite numbers reached the converted tag at {carried:?}"
    );
    // Refused, not silently defaulted: a value dropped without a word is the
    // failure mode this whole check exists to avoid.
    assert!(
        draft
            .report
            .issues
            .iter()
            .any(|issue| issue.message.contains("not a finite number")),
        "the refusal should be reported"
    );
}

/// Does any struct in the group declare `left` and `right` as one field under a
/// `{former name}` marker?
///
/// The matcher scopes this by struct identity, correctly. The numeric diff is
/// keyed by field name and has no struct to scope with, so it asks the question
/// group-wide; the value-equality test at the call site is what keeps that from
/// being loose.
fn declares_alias(aliases: &SchemaFieldAliases, left: &str, right: &str) -> bool {
    aliases
        .by_struct
        .values()
        .any(|fields| fields.get(left).is_some_and(|set| set.contains(right)))
}

/// Report every unambiguously-named number whose value changed across a
/// conversion.
///
/// The user found "a lot of the number values are not coming over correctly"
/// in Halo 2 -> Halo 3 output. This measures it rather than reasoning about
/// it, and prints both sides so a wild *source* number (which would mean the
/// read is misaligned, not the conversion) is distinguishable from a wild
/// target one.
#[test]
#[ignore = "diagnostic; needs the editing kits"]
fn report_numbers_that_change_across_a_conversion() {
    let definitions = locate_definitions_root();
    // Every adjacent pair, over the groups a user is most likely to carry
    // forward. Ranked output at the end, so the worst offenders are the ones
    // to fix next rather than whichever happened to be measured first.
    const GROUPS: &[&str] = &[
        "biped",
        "vehicle",
        "weapon",
        "projectile",
        "equipment",
        "scenery",
        "crate",
        "effect",
        "particle",
        "light",
        "damage_effect",
        "material_effects",
        "sound_looping",
        "physics_model",
        "model",
        "device_machine",
        "device_control",
        "lens_flare",
        "decal_system",
        "contrail_system",
        "character",
        "creature",
        "giant",
        "cinematic",
        "globals",
    ];
    let mut ranked: Vec<(usize, String)> = Vec::new();
    // Narrowing filters, because closing the ranked list means re-running this
    // one leg and one group at a time and the full sweep is six legs x 25
    // groups of kit walking. `BLAM_TEST_ONLY_PAIR` matches the source profile,
    // `BLAM_TEST_ONLY_GROUP` the group name.
    let only_pair = std::env::var("BLAM_TEST_ONLY_PAIR").ok();
    let only_group = std::env::var("BLAM_TEST_ONLY_GROUP").ok();
    // Deciding whether a group's losses are genuine engine changes means reading
    // every one of them, and the default cap hid two thirds of the biggest
    // entries. `BLAM_TEST_LOST_LIMIT=0` prints them all.
    let lost_limit = std::env::var("BLAM_TEST_LOST_LIMIT")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .map_or(8, |value| if value == 0 { usize::MAX } else { value });
    for (source_kit, source_game, target_kit, target_game) in chain_sweep::CHAIN {
        if only_pair.as_deref().is_some_and(|want| want != *source_game) {
            continue;
        }
        let (Some(source_tags), Some(target_tags)) = (
            kit_tags(&format!("BLAM_TEST_{source_kit}"), source_kit),
            kit_tags(&format!("BLAM_TEST_{target_kit}"), target_kit),
        ) else {
            eprintln!("skipping {source_game} -> {target_game}: kit missing");
            continue;
        };
        let source_index = GameTagIndex::load(&definitions, source_game).unwrap();
        let target_index = GameTagIndex::load(&definitions, target_game).unwrap();
        let by_ext = chain_sweep::extension_to_group_tag(&source_index);
        let found = chain_sweep::first_tag_by_extension(&source_tags);
        let templates = NativeTemplateIndex::build(&target_tags, &target_index);
        eprintln!("== {source_game} -> {target_game}");
        for group in GROUPS {
            if only_group.as_deref().is_some_and(|want| want != *group) {
                continue;
            }
            if !source_index.by_name.contains_key(*group)
                || !target_index.by_name.contains_key(*group)
            {
                continue;
            }
            let (Some(&group_tag), Some(path)) = (by_ext.get(*group), found.get(*group)) else {
                continue;
            };
            let Ok(source) = read_tag_for_conversion(
                path,
                Some(source_game),
                Some(definitions.as_path()),
                group_tag,
            ) else {
                eprintln!("   {group:24} source unreadable");
                continue;
            };
            let draft = match analyze(
                &source,
                source_game,
                target_game,
                &definitions,
                Some(&templates),
                &ConversionOptions::default(),
            ) {
                Ok(draft) => draft,
                Err(error) => {
                    eprintln!("   {group:24} refused: {error}");
                    continue;
                }
            };
            let mut before = Vec::new();
            collect_numbers(source.root(), &mut before);
            let mut after = Vec::new();
            collect_numbers(draft.tag.root(), &mut after);
            // A companion tag is part of the conversion's output, not something
            // outside it: H3's `player responses` become separate Reach tags, so
            // measuring `draft.tag` alone reported nine `damage_effect` numbers
            // as vanished with no issue raised — the signature of a silent loss,
            // which is exactly what this diagnostic exists to catch. Counted in
            // its own bucket so a value that left the tag is still visible as
            // having moved rather than being folded into "comparable".
            let mut companion_numbers = Vec::new();
            for companion in &draft.companion_tags {
                collect_numbers(companion.tag.root(), &mut companion_numbers);
            }
            let source_total = before.len();
            let target_total = after.len();
            let after_all = after.clone();
            // A NaN or infinity written into a target tag is a crash risk in the
            // target game's own tools, and the source kits demonstrably contain
            // them, so check that a conversion never carries one across a field
            // that *did* match. NaN compares unequal to itself, so the changed/
            // comparable test above cannot see this.
            let bad_in = before
                .iter()
                .filter(|(_, value, _)| !value.is_finite())
                .map(|(path, _, _)| path.clone())
                .collect::<Vec<_>>();
            let bad_in = if bad_in.is_empty() {
                String::from("none")
            } else {
                bad_in.join(", ")
            };
            let bad_out = after_all
                .iter()
                .filter(|(_, value, _)| !value.is_finite())
                .map(|(path, _, _)| path.clone())
                .collect::<Vec<_>>();
            if !bad_out.is_empty() {
                eprintln!(
                    "   {:24} NON-FINITE in source: {bad_in}\n   {:24} NON-FINITE in output: {}",
                    "",
                    "",
                    bad_out.join(", ")
                );
            }
            let before = unique_numbers(&before);
            let after = unique_numbers(&after);
            let mut shared = 0usize;
            let mut changed: Vec<String> = Vec::new();
            let mut missing: Vec<String> = Vec::new();
            let mut moved = 0usize;
            let mut unset = 0usize;
            let mut renamed = 0usize;
            let mut to_companion = 0usize;
            let mut renamed_lines: Vec<String> = Vec::new();
            // The schema's own `{former name}` markers, for the rename bucket
            // below. Loaded per group because that is the file that declares
            // them, and `load` walks the `parent_tag` chain for inherited ones.
            let target_aliases =
                SchemaFieldAliases::load(&definitions.join(target_game).join(format!(
                    "{group}.json"
                )))
                .ok();
            for (key, (from, from_kind)) in &before {
                let Some((to, to_kind)) = after.get(key) else {
                    if *from != 0.0 {
                        // A reshape moves a value to a different path under the
                        // same field name — Halo 2's flat `maximum forward
                        // speed` becomes `physics types/type-human_plane[0]/
                        // maximum forward speed`. That is a success, not a
                        // loss, so match on trailing name plus value before
                        // calling anything lost.
                        let name = key.rsplit('/').next().unwrap_or(key);
                        let landed = after_all.iter().any(|(path, value, _)| {
                            path.rsplit('/').next().unwrap_or(path) == name
                                && (value - from).abs()
                                    <= f64::from(f32::EPSILON) * from.abs().max(1.0)
                        });
                        // A `{former name}` rename is neither the same name nor
                        // the same path, so the trailing-name test above cannot
                        // see it: Reach renamed Halo 3's `root offset max scale`
                        // to `root offset max scale idle` and the value carries
                        // intact. Requiring the value to be *present* under the
                        // aliased name keeps this a verification rather than a
                        // restatement of the converter's own decision.
                        let renamed_to = target_aliases.as_ref().and_then(|aliases| {
                            after_all
                                .iter()
                                .find(|(path, value, _)| {
                                    (value - from).abs()
                                        <= f64::from(f32::EPSILON) * from.abs().max(1.0)
                                        && declares_alias(
                                            aliases,
                                            path.rsplit('/').next().unwrap_or(path),
                                            name,
                                        )
                                })
                                .map(|(path, _, _)| path.clone())
                        });
                        let companioned = companion_numbers.iter().any(|(path, value, _)| {
                            path.rsplit('/').next().unwrap_or(path) == name
                                && (value - from).abs()
                                    <= f64::from(f32::EPSILON) * from.abs().max(1.0)
                        });
                        if landed {
                            moved += 1;
                        } else if companioned {
                            to_companion += 1;
                        } else if let Some(to) = renamed_to {
                            renamed += 1;
                            renamed_lines.push(format!("{key} = {from} -> {to}"));
                        } else if !from.is_finite()
                            || from.abs() < f64::from(f32::MIN_POSITIVE)
                        {
                            // NaN, an infinity, or a subnormal float is not a
                            // number an author typed. Halo 2 stamps its unused
                            // `object` collision-damage slots with fixed junk
                            // patterns — the same bits appear in unrelated tags
                            // — and counting those as lost data put `projectile`
                            // and `crate` on the ranking on nothing at all.
                            unset += 1;
                        } else if *from == -1.0 && *from_kind == "integer" {
                            // -1 is Halo's universal "none" for an index or
                            // option slot, so a dropped one is an unset field
                            // rather than authored data. Counted apart because
                            // otherwise it dominates: all 36 of one Reach
                            // decal_system's apparent losses were -1 option
                            // indices, which put it third in the ranking on
                            // nothing at all.
                            unset += 1;
                        } else {
                            missing.push(format!("{key} = {from} ({from_kind})"));
                        }
                    }
                    continue;
                };
                shared += 1;
                if (from - to).abs() > f64::from(f32::EPSILON) * from.abs().max(1.0) {
                    // A field present under the same name on both sides that
                    // ends up holding a different number is either a genuine
                    // mistranslation or a refusal whose template default happens
                    // to differ — opposite verdicts. Say which, because only the
                    // first is a bug and the second is already reported.
                    let reported = draft
                        .report
                        .issues
                        .iter()
                        .any(|issue| issue.path == *key || issue.path.ends_with(key.as_str()));
                    changed.push(format!(
                        "{key}: {from} ({from_kind}) -> {to} ({to_kind}) [{}]",
                        if reported { "reported" } else { "SILENT" }
                    ));
                }
            }
            eprintln!(
                "   {group:24} {source_total} numbers in -> {target_total} out; \
                 {shared} comparable, {} changed, {moved} moved, {renamed} renamed, \
                 {to_companion} to companions, {unset} unset, {} lost",
                changed.len(),
                missing.len(),
            );
            if draft.report.truncated() > 0 || draft.report.unsupported_source() > 0 {
                eprintln!(
                    "   {:24} report: {} truncated, {} unsupported",
                    "",
                    draft.report.truncated(),
                    draft.report.unsupported_source()
                );
            }
            let (curves, carried) = curves_carried(source.root(), draft.tag.root());
            if curves > 0 {
                eprintln!("   {:24} curves {carried}/{curves} carried", "");
                let mut reasons: HashMap<String, usize> = HashMap::new();
                for issue in &draft.report.issues {
                    if issue.message.contains("function") || issue.path.contains("mapping") {
                        *reasons.entry(issue.message.clone()).or_default() += 1;
                    }
                }
                let mut reasons: Vec<_> = reasons.into_iter().collect();
                reasons.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
                for (message, count) in reasons.iter().take(3) {
                    eprintln!("   {:24}   x{count} {message}", "");
                }
            }
            changed.sort();
            for line in changed.iter().take(8) {
                eprintln!("      CHANGED {line}");
            }
            if changed.len() > 8 {
                eprintln!("      ... and {} more changed", changed.len() - 8);
            }
            renamed_lines.sort();
            for line in renamed_lines.iter().take(8) {
                eprintln!("      RENAMED {line}");
            }
            missing.sort();
            for line in missing.iter().take(lost_limit) {
                eprintln!("      LOST    {line}");
            }
            if missing.len() > lost_limit {
                eprintln!("      ... and {} more lost", missing.len() - lost_limit);
            }
            if !missing.is_empty() || !changed.is_empty() {
                ranked.push((
                    missing.len() + changed.len(),
                    format!(
                        "{source_game} -> {target_game} {group}: {} lost, {} changed",
                        missing.len(),
                        changed.len()
                    ),
                ));
            }
        }
    }
    ranked.sort_by_key(|(count, _)| std::cmp::Reverse(*count));
    eprintln!("
== worst numeric losses, most to least");
    for (_, line) in ranked.iter().take(30) {
        eprintln!("   {line}");
    }
}

/// The radians-to-degrees rescale, proved on a tag the kit authored.
///
/// `grenade angle:degrees` is typed `angle` in ODST — radians on the wire —
/// and `real` in Reach, which stores the degrees its name promises. Before
/// this was handled, a 30-degree ODST angle arrived in Reach as 0.5236
/// degrees. The unit test pins the decision; this pins the number, on a real
/// biped, through the real conversion, which is the only place the two halves
/// meet.
#[test]
fn a_real_odst_grenade_angle_arrives_in_reach_as_degrees() {
    let Some(odst) = kit_tags("BLAM_TEST_ODSTEK", "H3ODSTEK") else {
        eprintln!("skipping: no ODST kit (set BLAM_TEST_ODSTEK to the kit root, the folder holding `tags`)");
        return;
    };
    let Some(reach) = kit_tags("BLAM_TEST_HREK", "HREK") else {
        eprintln!("skipping: no HREK kit (set BLAM_TEST_HREK to the kit root, the folder holding `tags`)");
        return;
    };
    let definitions = locate_definitions_root();

    // Find a biped that actually authored the field; a zero proves nothing.
    let mut chosen = None;
    for path in tags_with_extension(&odst, "biped") {
        let Ok(tag) = TagFile::read(&path) else { continue };
        let Some((radians, field_type)) = find_real_by_key(tag.root(), "grenade angle") else {
            continue;
        };
        if field_type == TagFieldType::Angle && radians.abs() > 1e-4 {
            chosen = Some((path, tag, radians));
            break;
        }
    }
    let Some((path, source, radians)) = chosen else {
        eprintln!("skipping: no ODST biped authored a non-zero `grenade angle`");
        return;
    };

    let draft = analyze_conversion(
        &source,
        "halo3odst_mcc",
        "haloreach_mcc",
        &definitions,
        Some(reach.as_path()),
    )
    .unwrap_or_else(|error| panic!("{}: {error}", path.display()));

    let (landed, landed_type) = find_real_by_key(draft.tag.root(), "grenade angle")
        .expect("Reach declares `grenade angle`");
    assert_eq!(
        landed_type,
        TagFieldType::Real,
        "Reach types this field `real`; the fixture assumption changed"
    );
    let expected = radians.to_degrees();
    assert!(
        (landed - expected).abs() < 1e-3,
        "{}: {radians} radians should land as {expected} degrees, got {landed}",
        path.display()
    );
    // And the bug this guards against: the raw bits copied across.
    assert!(
        (landed - radians).abs() > 1e-3,
        "{}: the value crossed unchanged, so the rescale did not run",
        path.display()
    );
}

/// An `angle` and a `real` holding the same quantity are not the same bits.
///
/// `angle` stores radians and is authored in degrees — pinned by
/// `angle_fields_are_edited_in_degrees_and_stored_in_radians`. Six fields in
/// the shipped definitions change between `angle` and `real` across a pair,
/// so copying the float straight across is wrong by 180/pi. Where both names
/// carry the same `:units` the factor is provable and applied; where neither
/// does, the converter must say so rather than guess.
#[test]
fn an_angle_that_becomes_a_real_is_rescaled_only_when_the_schema_proves_it() {
    use TagFieldType as T;

    let deg = Some("degrees");

    // `unit`'s `grenade angle:degrees` is `angle` in ODST and `real` in
    // Reach/H4/H2A/CE. Both schemas say degrees, so only storage differs.
    assert_eq!(
        real_scalar_unit_change(T::Angle, deg, T::Real, deg),
        RealUnitChange::RadiansToDegrees
    );
    assert_eq!(
        real_scalar_unit_change(T::Real, deg, T::Angle, deg),
        RealUnitChange::DegreesToRadians
    );

    // `vehicle`'s `fixed gun pitch` is `real` in H3/ODST and `angle` in
    // Reach+, with no unit on either side — and the shipped tags store the
    // same number on both (0.25 vs 0.24993114), so the bits move.
    assert_eq!(real_scalar_unit_change(T::Real, None, T::Angle, None), RealUnitChange::Copy);
    // A unit on one side only, or two different units, proves nothing, so
    // the pre-existing behaviour stands rather than a guessed rescale.
    assert_eq!(real_scalar_unit_change(T::Angle, deg, T::Real, None), RealUnitChange::Copy);
    assert_eq!(
        real_scalar_unit_change(T::Angle, deg, T::Real, Some("world units")),
        RealUnitChange::Copy
    );

    // Neither side an angle, or both: the bits move untouched, unit or not.
    assert_eq!(
        real_scalar_unit_change(T::Real, None, T::RealFraction, None),
        RealUnitChange::Copy
    );
    assert_eq!(
        real_scalar_unit_change(T::Angle, deg, T::Angle, None),
        RealUnitChange::Copy
    );

    // The annotation is read off the schema name, where it still exists.
    // The `#help` tail must not be mistaken for a unit.
    assert_eq!(field_unit_annotation("grenade angle:degrees"), Some("degrees".to_owned()));
    assert_eq!(field_unit_annotation("delay:secs#how long to wait"), Some("secs".to_owned()));
    assert_eq!(field_unit_annotation("ratio#a:b comparison"), None);
    assert_eq!(field_unit_annotation("plain name"), None);
    // And a tag's own layout has already lost it, which is why the schema is
    // consulted rather than the field the converter is holding.
    assert_eq!(field_unit_annotation("grenade angle"), None);
    assert_eq!(field_unit_annotation("mass:kg*!"), Some("kg".to_owned()));
    assert_eq!(field_unit_annotation("field of view:degrees*"), Some("degrees".to_owned()));
}
