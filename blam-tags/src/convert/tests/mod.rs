use super::*;

mod chain_sweep;
mod group_alias;
mod per_game_group_names;
mod embedded_catalog;
mod compiled_shader_groups;
mod schema_markup_scope;

/// A tag out of an Xbox 360 monolithic build, converted into the PC kit of the
/// same engine.
///
/// This is the pair `conversion_pair_supported` refuses on purpose everywhere
/// else: a profile to itself. It is legal here only because the source is
/// big-endian, which is the one case where "Reach to Reach" is real work. See
/// `analyze_conversion_inner`.
mod x360;

/// A routed conversion's loss counters cover every hop, matching the
/// issues it carries, while the tallies of what arrived stay the last
/// hop's own.
#[test]
fn a_routes_loss_counters_include_its_earlier_hops() {
    let earlier = TagConversionReport {
        copied_exact: 10,
        transferred_resources: 2,
        defaulted_target: 1,
        unsupported_source: 2,
        truncated: 3,
        dropped_references: 4,
        ..TagConversionReport::default()
    };
    let mut last = TagConversionReport {
        copied_exact: 7,
        transferred_resources: 2,
        dropped_references: 1,
        ..TagConversionReport::default()
    };
    last.absorb_losses(&earlier);
    assert_eq!(
        (last.defaulted_target, last.unsupported_source, last.truncated, last.dropped_references),
        (1, 2, 3, 5)
    );
    assert_eq!((last.copied_exact, last.transferred_resources), (7, 2));
}

/// A set bit the source schema has no name for is reported even when
/// other set bits are named, not only when none are.
#[test]
fn an_unnamed_flag_bit_beside_named_ones_is_found() {
    let names = vec![(0, "a".to_owned()), (2, "c".to_owned())];
    assert_eq!(unnamed_flag_bits(0b10_0000_0101, &names), vec![9]);
    assert!(unnamed_flag_bits(0b101, &names).is_empty());
    assert_eq!(unnamed_flag_bits(0b11, &[]), vec![0, 1]);
}

/// One element's reported loss does not explain the same field's loss in
/// another element; an issue on the whole block, or the same element, does.
#[test]
fn an_issue_explains_a_lost_reference_only_in_its_own_element() {
    let lost = reference_issue_path("attachments[5]/type");
    assert!(!issue_explains(&reference_issue_path("attachments[0]/type"), &lost));
    assert!(issue_explains(&reference_issue_path("attachments[5]/type"), &lost));
    assert!(issue_explains(&reference_issue_path("Attachments"), &lost));
}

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

/// `normalize_option_name` against the chain it replaced, for every option
/// name and field name any schema declares.
#[test]
fn normalize_option_name_matches_the_replace_chain() {
    fn chain(name: &str) -> String {
        name.split('#')
            .next()
            .unwrap_or(name)
            .replace(['*', '!', '^'], "")
            .replace(['_', '-'], " ")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_ascii_lowercase()
    }
    let mut names: Vec<String> = [
        "", " ", "a", " A_b--c ", "x#y", "#", "*!^", "a*b", "a * b", "Tab\there", "é_Ü", "a\u{3000}b", "_a_",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    // The definitions are an in-repo submodule: a missing folder is a broken
    // checkout, and skipping it would leave only the handful of literals above.
    let root = locate_definitions_root();
    let games = std::fs::read_dir(&root)
        .unwrap_or_else(|e| panic!("no definitions at {}: {e}", root.display()));
    for game in games.flatten().filter(|g| g.path().is_dir()) {
        for definition in walk_files(&game.path())
            .into_iter()
            .filter(|p| p.extension().is_some_and(|e| e == "json"))
            .filter(|p| !p.file_name().unwrap().to_string_lossy().starts_with('_'))
        {
            let Ok(layout) = crate::layout::TagLayout::from_json(&definition) else { continue };
            for &offset in &layout.string_offsets {
                names.push(layout.get_string(offset).unwrap_or("").to_owned());
            }
            for field in &layout.fields {
                names.push(layout.get_string(field.name_offset).unwrap_or("").to_owned());
            }
        }
    }
    for name in &names {
        assert_eq!(normalize_option_name(name), chain(name), "{name:?}");
    }
    eprintln!("{} names checked", names.len());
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
            let Ok(layout) = crate::layout::TagLayout::from_json(&definition) else { continue };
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

/// How many of the kit's particles the conversion sweep covers. The layout
/// is schema-derived and so identical for every one of them; the corpus is
/// there for the *values* — a tag whose references do not survive, or one
/// the walk trips over. Bounded because the point is reached long before
/// Reach's 1,160th particle.
const SWEPT_PARTICLES: usize = 256;

/// Where a scratch kit for a test lives. Named by process and clock so
/// parallel test threads cannot collide.
fn scratch(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "blam_convert_{label}_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ))
}

/// A Reach particle converts into Halo 4 with its render method described,
/// from the definitions alone.
///
/// The generated-layout path is the one under test, so the template index is
/// deliberately withheld: with a kit template the layout comes from a
/// game-authored tag and the schema import never runs. Without one it does,
/// and until the template fold it produced a `shader_particle_struct_definition`
/// of 52 bytes — no `definition`, no `options`, no `parameters`, no
/// `postprocess` — which is the tag Bonobo refused to open.
///
/// References are asserted alongside the struct because the two failed
/// together: the render method's `definition` and `reference` are tag
/// references *inside* the bytes the old importer charged to a `tmpl`
/// custom, so a hole meant a particle that named nothing. No shipped Halo 4
/// particle has zero references.
///
/// Ignored by default — it needs loose Halo Reach tags.
///
/// Run with:
///   BLAM_TEST_HREK=~/Halo/haloreach_mcc cargo test a_reach_particle_converts -- --ignored
#[test]
#[ignore = "requires the Halo Reach editing kit; set BLAM_TEST_HREK to its root"]
fn a_reach_particle_converts_into_halo_4_with_its_render_method_described() {
    let Some(tags) = kit_tags("BLAM_TEST_HREK", "HREK") else { return };
    let root = tags.display();
    let mut particles: Vec<PathBuf> = walk_files(&tags)
        .into_iter()
        .filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("particle")))
        .collect();
    particles.sort();
    particles.truncate(SWEPT_PARTICLES);
    assert!(!particles.is_empty(), "no particles under {root}");

    let mut converted = 0usize;
    for path in &particles {
        let Ok(source) = crate::TagFile::read(path) else { continue };
        let mut source_references = Vec::new();
        collect_reference_values(source.root(), "", &mut source_references);

        let draft = analyze_conversion_with_templates(
            &source,
            "haloreach_mcc",
            "halo4_mcc",
            &locate_definitions_root(),
            None,
        )
        .unwrap_or_else(|e| panic!("convert {}: {e}", path.display()));
        // No template index was offered, so the generated path is what is
        // under test; that holds by construction and needs no assertion.

        let definitions = draft.tag.definitions();
        let shader = definitions
            .root_struct()
            .fields()
            .find(|field| field.name() == "actual shader?")
            .and_then(|field| field.as_struct())
            .unwrap_or_else(|| panic!("{}: no `actual shader?` struct", path.display()));
        assert_eq!(shader.name(), "shader_particle_struct_definition");
        assert_eq!(shader.size(), 152, "{}: the render method's base is missing", path.display());
        let names: Vec<String> = shader.fields().map(|f| f.name().to_owned()).collect();
        for expected in ["definition", "options", "parameters", "postprocess"] {
            assert!(
                names.iter().any(|n| n == expected),
                "{}: no {expected:?} in {names:?}",
                path.display()
            );
        }

        if !source_references.is_empty() {
            let mut references = Vec::new();
            collect_reference_values(draft.tag.root(), "", &mut references);
            assert!(
                !references.is_empty(),
                "{}: names nothing after conversion; {} references went in",
                path.display(),
                source_references.len()
            );
        }
        converted += 1;
    }
    assert!(converted > 0, "nothing converted");
    eprintln!("converted {converted} of {} Reach particles", particles.len());
}

/// Routes are shortest first, walk the chain, and never double back.
#[test]
fn routes_walk_the_generation_chain_shortest_first() {
    let routes = conversion_routes("halo2_mcc", "haloreach_mcc");
    assert_eq!(
        routes[0],
        vec!["halo2_mcc", "haloreach_mcc"],
        "the direct pair is always tried first, so a working conversion never detours"
    );
    assert_eq!(
        routes[1],
        vec!["halo2_mcc", "halo3_mcc", "haloreach_mcc"],
        "one intermediate before two"
    );
    // Every route is a walk along the chain in travel order, and stays
    // between the endpoints.
    let index = |game: &str| CONVERSION_CHAIN.iter().position(|e| *e == game).unwrap();
    for route in &routes {
        let positions: Vec<usize> = route.iter().map(|game| index(game)).collect();
        assert!(
            positions.windows(2).all(|pair| pair[0] < pair[1]),
            "{route:?} doubles back"
        );
        assert!(
            positions.iter().all(|p| *p >= index("halo2_mcc") && *p <= index("haloreach_mcc")),
            "{route:?} leaves the span between its endpoints"
        );
    }

    // Backwards routes travel backwards.
    let down = conversion_routes("halo4_mcc", "halo2_mcc");
    assert_eq!(down[0], vec!["halo4_mcc", "halo2_mcc"]);
    assert!(
        down.iter().any(|route| route
            == &vec![
                "halo4_mcc".to_owned(),
                "haloreach_mcc".to_owned(),
                "halo3_mcc".to_owned(),
                "halo2_mcc".to_owned()
            ]),
        "{down:?}"
    );

    // Adjacent profiles have nothing to route through.
    assert_eq!(
        conversion_routes("halo3_mcc", "halo3odst_mcc"),
        vec![vec!["halo3_mcc", "halo3odst_mcc"]]
    );

    // Campaign Evolved has exactly one partner and is never a waypoint.
    assert_eq!(
        conversion_routes(CAMPAIGN_EVOLVED_GAME, CAMPAIGN_EVOLVED_PARENT),
        vec![vec![CAMPAIGN_EVOLVED_GAME, CAMPAIGN_EVOLVED_PARENT]]
    );
    assert!(
        conversion_routes("halo3_mcc", CAMPAIGN_EVOLVED_GAME).is_empty(),
        "Halo 3 must not reach Campaign Evolved by way of Reach"
    );
    assert!(
        conversion_routes("haloce_mcc", "halo2amp_mcc")
            .iter()
            .all(|route| !route.iter().any(|game| game == CAMPAIGN_EVOLVED_GAME))
    );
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

/// A rule reverses only when it is the one rule for that name: Halo 4's
/// `material` stands for every Reach shader family, so going back it names
/// none of them, while a one-to-one rename still reverses.
#[test]
fn a_many_to_one_group_alias_does_not_reverse() {
    let catalog = ConversionMappingCatalog::load().unwrap();
    assert_eq!(catalog.group_alias("shader_water", "haloreach_mcc", "halo4_mcc"), Some("material"));
    assert_eq!(catalog.group_alias("material", "halo4_mcc", "haloreach_mcc"), None);
    assert_eq!(catalog.group_alias("tracer_system", "halo4_mcc", "haloreach_mcc"), Some("contrail_system"));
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
    assert_ne!(exact_option_name("------ENGAGE------"), exact_option_name("engage"));
    assert_eq!(exact_option_name(" Engage*# comment"), exact_option_name("engage"));
    assert_eq!(numbered_stem("behaviors7"), Some("behaviors"));
    assert_eq!(numbered_stem("behaviors"), None);
    assert_eq!(numbered_stem("7"), None);

    let definitions = locate_definitions_root();
    let mut source = TagFile::new(definitions.join("halo3odst_mcc/style.json")).unwrap();
    let wanted = ["engage", "search", "retreat", "alert", "idle", "------ENGAGE------"];
    set_style_behaviors(&mut source, &wanted[..5]);
    let draft = analyze_conversion_with_templates(&source, "halo3odst_mcc", "halo3_mcc", &definitions, None)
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
    let draft = analyze_conversion_with_templates(&source, "halo3odst_mcc", "halo3_mcc", &definitions, None)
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
    let draft = analyze_conversion_with_templates(
        &source,
        "halo3odst_mcc",
        "halo3_mcc",
        &definitions,
        Some(&templates),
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
    let draft = analyze_conversion_with_templates(
        &source,
        "halo3odst_mcc",
        "halo3_mcc",
        definitions,
        Some(&templates),
    )
    .unwrap();
    (source, draft)
}

/// A bitmap Halo 2 cannot hand to Reach directly arrives by way of Halo 3.
///
/// This is the case the routing exists for, and it is a real refusal rather
/// than a contrived one: pixel data carried straight from Halo 2 crashed the
/// Reach mod tools, so the catalog refuses the pair by name. (Reach still
/// declares `pixels offset`, as Halo 3 does; the refusal rests on that crash,
/// not on a missing field.) Halo 3 to Reach works, so the tag gets there in
/// two hops.
#[test]
fn a_halo_2_bitmap_reaches_reach_through_halo_3() {
    let definitions = locate_definitions_root();
    let source = TagFile::new(definitions.join("halo2_mcc/bitmap.json")).unwrap();

    let direct = analyze_conversion_with_templates(
        &source,
        "halo2_mcc",
        "haloreach_mcc",
        &definitions,
        None,
    );
    let Err(refusal) = direct else {
        panic!("the direct pair should be refused by the catalog");
    };
    assert!(
        refusal.to_ascii_lowercase().contains("halo 3")
            || refusal.to_ascii_lowercase().contains("halo3"),
        "the refusal should already name the way round: {refusal}"
    );

    let routed = analyze_conversion_routed(
        &source,
        "halo2_mcc",
        "haloreach_mcc",
        &definitions,
        &(),
    )
    .expect("routing through Halo 3 carries it");
    assert_eq!(
        routed.route,
        vec!["halo2_mcc", "halo3_mcc", "haloreach_mcc"],
        "and it records how it got there"
    );
    assert_eq!(routed.target_extension, "bitmap");
    // The tag that comes out is a real Reach tag: it writes, and it reopens.
    let bytes = routed.tag.write_to_bytes().unwrap();
    let reopened = TagFile::read_from_bytes(&bytes).unwrap();
    assert_eq!(reopened.header.group_tag, u32::from_be_bytes(*b"bitm"));
}

/// The same route, with a real Halo 2 bitmap and real kit templates.
///
/// The schema-built version above proves the routing *machinery*; this proves
/// the thing the user asked for. It needs real tags because a `TagFile::new`
/// Halo 2 bitmap is an MCC container wearing Halo 2's schema, not a classic
/// container — so it never exercises the classic read path, and it carries no
/// pixels, which are the whole reason this pair is refused.
///
/// Self-skips without the kits.
#[test]
fn a_real_halo_2_bitmap_carries_its_pixels_to_reach_through_halo_3() {
    let (Some(h2), Some(h3), Some(reach)) = (
        kit_tags("BLAM_TEST_H2EK", "H2EK"),
        kit_tags("BLAM_TEST_H3EK", "H3EK"),
        kit_tags("BLAM_TEST_HREK", "HREK"),
    ) else {
        eprintln!("skipping: needs H2EK, H3EK and HREK");
        return;
    };
    let definitions = locate_definitions_root();
    let group_tag = u32::from_be_bytes(*b"bitm");

    // A bitmap with pixels in it, so "did the payload survive?" is a question
    // with an answer. Bounded scan: the first few stock bitmaps will do.
    let source = tags_with_extension(&h2, "bitmap")
        .into_iter()
        .take(40)
        .find_map(|path| {
            let tag =
                read_tag_for_conversion(&path, Some("halo2_mcc"), Some(&definitions), group_tag)
                    .ok()?;
            (blob_bytes(&tag) > 0).then_some((path, tag))
        });
    let Some((source_path, source)) = source else {
        eprintln!("skipping: no H2EK bitmap with pixel data in the first 40");
        return;
    };
    let source_pixels = blob_bytes(&source);

    let mut templates: HashMap<String, NativeTemplateIndex> = HashMap::new();
    for (game, root) in [("halo3_mcc", &h3), ("haloreach_mcc", &reach)] {
        let groups = GameTagIndex::load(&definitions, game).unwrap();
        templates.insert(game.to_owned(), NativeTemplateIndex::build(root, &groups));
    }

    let draft = analyze_conversion_routed(
        &source,
        "halo2_mcc",
        "haloreach_mcc",
        &definitions,
        &templates,
    )
    .unwrap_or_else(|error| panic!("{}: {error}", source_path.display()));

    assert_eq!(draft.route, vec!["halo2_mcc", "halo3_mcc", "haloreach_mcc"]);
    // The point of the detour: the pixels are still there at the far end.
    let landed = blob_bytes(&draft.tag);
    assert!(
        landed > 0,
        "{}: {source_pixels} bytes of pixel data went in and none came out",
        source_path.display()
    );
    // And the result is a tag Reach's tools can open at all.
    let bytes = draft.tag.write_to_bytes().unwrap();
    let reopened = TagFile::read_from_bytes(&bytes).unwrap();
    assert_eq!(reopened.header.group_tag, group_tag);
    // Attribute any change in payload size to the hop that caused it, rather
    // than reporting a number with no owner. The Halo 2 to Halo 3 blob carry
    // is reviewed; a change appearing only at the second hop would not be.
    let midpoint = analyze_conversion_with_templates(
        &source,
        "halo2_mcc",
        "halo3_mcc",
        &definitions,
        templates.templates_for("halo3_mcc"),
    )
    .map(|hop| blob_bytes(&hop.tag))
    .unwrap_or(0);
    eprintln!(
        "{} : {source_pixels} -> {midpoint} (halo3) -> {landed} (reach) bytes of pixel data",
        source_path.display()
    );
    assert_eq!(
        midpoint, landed,
        "the Halo 3 to Reach hop changed the payload size; only the classic blob carry into Halo 3 is reviewed for that"
    );
}

/// A Halo 2 scenario converts, and arrives with no compiled scripts but with
/// its script *source* intact.
///
/// This is the case the user hit: the conversion refused outright because the
/// string table is a `data` blob Halo 3 declares under a different data
/// definition, and a blob that cannot cross fails the whole tag rather than
/// being written empty. The blob genuinely cannot cross, but refusing the
/// scenario over it was the wrong answer — and carrying it would have been a
/// worse one, because the syntax datums that index it renumber between
/// engines.
///
/// Three things are asserted together on purpose. Emptied scripts without the
/// source surviving would be data loss; emptied strings with the datums still
/// present would be datums indexing nothing; and either without the warning
/// would be a silent change to what the scenario does.
///
/// Self-skips without the kits.
#[test]
fn a_halo_2_scenario_converts_without_its_compiled_scripts() {
    let (Some(h2), Some(h3)) = (
        kit_tags("BLAM_TEST_H2EK", "H2EK"),
        kit_tags("BLAM_TEST_H3EK", "H3EK"),
    ) else {
        eprintln!("skipping: needs H2EK and H3EK");
        return;
    };
    let definitions = locate_definitions_root();
    let group_tag = u32::from_be_bytes(*b"scnr");
    let block_len = |tag: &TagFile, name: &str| -> usize {
        tag.root()
            .fields()
            .find(|field| clean_field_key(field.name()) == name)
            .and_then(|field| field.as_block())
            .map(|block| block.len())
            .unwrap_or(0)
    };

    // A scenario that actually has scripts *and* their source, so every
    // assertion below has something to bite on.
    let picked = tags_with_extension(&h2, "scenario")
        .into_iter()
        .take(40)
        .find_map(|path| {
            let tag =
                read_tag_for_conversion(&path, Some("halo2_mcc"), Some(&definitions), group_tag)
                    .ok()?;
            let datums = block_len(&tag, "hs syntax datums");
            let sources = block_len(&tag, "source files");
            (datums > 0 && sources > 0).then_some((path, tag, datums, sources))
        });
    let Some((path, source, source_datums, source_files)) = picked else {
        eprintln!("skipping: no H2EK scenario with both compiled scripts and .hsc source");
        return;
    };

    let groups = GameTagIndex::load(&definitions, "halo3_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&h3, &groups);
    let draft = analyze_conversion_with_templates(
        &source,
        "halo2_mcc",
        "halo3_mcc",
        &definitions,
        Some(&templates),
    )
    .unwrap_or_else(|error| panic!("{}: {error}", path.display()));

    // Nothing compiled came across, and nothing came across half.
    for field in ["hs syntax datums", "scripts", "globals"] {
        assert_eq!(
            block_len(&draft.tag, field),
            0,
            "{}: {field} still carries Halo 2 bytecode",
            path.display()
        );
    }
    let strings = draft
        .tag
        .root()
        .fields()
        .find(|field| clean_field_key(field.name()) == "script string data")
        .and_then(|field| field.value())
        .and_then(|value| match value {
            TagFieldData::Data(bytes) => Some(bytes.len()),
            _ => None,
        })
        .unwrap_or(0);
    assert_eq!(strings, 0, "{}: the string table survived", path.display());

    // The source text did come across — that is what makes the scripts
    // recoverable rather than lost.
    assert_eq!(
        block_len(&draft.tag, "source files"),
        source_files,
        "{}: the .hsc source did not carry",
        path.display()
    );

    // And it says so, naming the source as the way back.
    let warning = draft
        .report
        .issues
        .iter()
        .find(|issue| issue.message.contains("Compiled scripts were cleared"))
        .unwrap_or_else(|| panic!("{}: no warning raised", path.display()));
    assert_eq!(warning.kind, ConversionIssueKind::Warning);
    assert!(warning.message.contains(".hsc"), "{}", warning.message);

    // The result is a Halo 3 tag that writes and reopens.
    let bytes = draft.tag.write_to_bytes().unwrap();
    let reopened = TagFile::read_from_bytes(&bytes).unwrap();
    assert_eq!(reopened.header.group_tag, group_tag);
    eprintln!(
        "{}: {source_datums} datums dropped, {source_files} source file(s) kept",
        path.display()
    );
}

/// A Halo CE scenario reaches Halo 2, editor blob and all.
///
/// The same failure shape as the reported one, on a different blob: Sapien's
/// `editor scenario data` is declared under a different data definition in
/// every profile, so the opaque copy path refused the whole scenario over a
/// scratch buffer. Reviewed as a drop rather than aliased, because one game's
/// editor state means nothing to another's.
///
/// Self-skips without the kits.
#[test]
fn a_halo_ce_scenario_reaches_halo_2_despite_its_editor_blob() {
    let (Some(h1), Some(h2)) = (
        kit_tags("BLAM_TEST_HCEEK", "HCEEK"),
        kit_tags("BLAM_TEST_H2EK", "H2EK"),
    ) else {
        eprintln!("skipping: needs HCEEK and H2EK");
        return;
    };
    let definitions = locate_definitions_root();
    let group_tag = u32::from_be_bytes(*b"scnr");
    // A scenario that actually carries the blob, so the drop is exercised
    // rather than trivially satisfied by an empty field.
    let picked = tags_with_extension(&h1, "scenario")
        .into_iter()
        .take(30)
        .find_map(|path| {
            let tag =
                read_tag_for_conversion(&path, Some("haloce_mcc"), Some(&definitions), group_tag)
                    .ok()?;
            let filled = tag.root().fields().any(|field| {
                clean_field_key(field.name()) == "editor scenario data"
                    && matches!(field.value(), Some(TagFieldData::Data(bytes)) if !bytes.is_empty())
            });
            filled.then_some((path, tag))
        });
    let Some((path, source)) = picked else {
        eprintln!("skipping: no HCEEK scenario carries editor scenario data");
        return;
    };

    let groups = GameTagIndex::load(&definitions, "halo2_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&h2, &groups);
    let draft = analyze_conversion_with_templates(
        &source,
        "haloce_mcc",
        "halo2_mcc",
        &definitions,
        Some(&templates),
    )
    .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
    // A classic target has to come from a kit tag; if that stopped working
    // this would silently fall back and the assertion says so.
    assert!(
        draft.native_layout_template.is_some(),
        "{}: a Halo 2 target needs a kit-authored template",
        path.display()
    );
    assert!(draft.tag.classic_engine().is_some(), "{}", path.display());
}

/// Runs `body` against a context with nothing loaded but the catalog:
/// enough for passes that read only the group, the games and the report.
pub(super) fn with_bare_context(
    group: &str,
    source_game: &str,
    target_game: &str,
    body: impl FnOnce(&mut ConversionContext<'_>),
) {
    let catalog = ConversionMappingCatalog::load().expect("the shipped catalog");
    with_bare_context_and_catalog(group, source_game, target_game, catalog, body);
}

/// [`with_bare_context`] with a catalog of the test's own, such as the
/// shipped one with a rule taken out.
fn with_bare_context_and_catalog(
    group: &str,
    source_game: &str,
    target_game: &str,
    catalog: &ConversionMappingCatalog,
    body: impl FnOnce(&mut ConversionContext<'_>),
) {
    let groups = GameTagIndex::default();
    let aliases = SchemaFieldAliases::default();
    let root = locate_definitions_root();
    let mut context = ConversionContext {
        source_groups: &groups,
        target_groups: &groups,
        source_field_aliases: &aliases,
        target_field_aliases: &aliases,
        mapping_catalog: catalog,
        definitions_root: &root,
        native_templates: None,
        source_game,
        target_game,
        group_name: group,
        report: TagConversionReport::default(),
        companion_tags: Vec::new(),
        fatal_error: None,
        root_matches: 0,
        wire_identical: HashMap::new(),
        match_plans: HashMap::new(),
        payloads_left_behind: Vec::new(),
        resources_left_behind: Vec::new(),
    };
    body(&mut context);
}

/// A same-game conversion leaves the scripts alone.
///
/// The whole justification is that function tables renumber *between*
/// engines, so a rule that fired within one would be destroying data for no
/// reason. A byte-order upgrade is a same-game pair that does reach this
/// pass, so the guard in it is what protects the scripts.
#[test]
fn scripts_are_only_stripped_when_the_engine_changes() {
    let scenario_with_a_script = || {
        let mut tag = TagFile::new(locate_definitions_root().join("halo3_mcc/scenario.json"))
            .expect("Halo 3 scenario schema");
        {
            let mut root = tag.root_mut();
            let mut field = root.field_mut("scripts").expect("scripts");
            field.as_block_mut().expect("a block").add_element();
        }
        tag
    };
    let scripts = |tag: &TagFile| {
        tag.root().field("scripts").and_then(|field| field.as_block()).map_or(0, |block| block.len())
    };

    let mut same = scenario_with_a_script();
    with_bare_context("scenario", "halo3_mcc", "halo3_mcc", |context| {
        strip_cross_engine_scripts(&mut same, context);
    });
    assert_eq!(scripts(&same), 1, "a same-game pass stripped the scenario's own scripts");

    let mut crossing = scenario_with_a_script();
    with_bare_context("scenario", "halo3_mcc", "haloreach_mcc", |context| {
        strip_cross_engine_scripts(&mut crossing, context);
    });
    assert_eq!(scripts(&crossing), 0, "an engine change keeps compiled scripts it cannot run");
}

/// The audited-loss refusal can be overruled, and says what it cost.
///
/// The case the user hit: a Halo 3 light loses `percent spherical` going to
/// Reach, which is a real loss and not a reason the tag is worthless. The
/// default still refuses, because an unattended run has nobody to ask; asked
/// to accept, it converts and records exactly what went.
///
/// Self-skips without the kits — a schema-built light has no authored values
/// to lose, so only a real one exercises this.
#[test]
fn an_audited_loss_refuses_by_default_and_converts_when_accepted() {
    let (Some(h3), Some(reach)) = (
        kit_tags("BLAM_TEST_H3EK", "H3EK"),
        kit_tags("BLAM_TEST_HREK", "HREK"),
    ) else {
        eprintln!("skipping: needs H3EK and HREK");
        return;
    };
    let definitions = locate_definitions_root();
    let group_tag = u32::from_be_bytes(*b"ligh");
    let groups = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&reach, &groups);

    // A light the default policy actually refuses. Bounded, but wide enough
    // to actually reach one: measured across 400 H3EK lights, 69 are refused
    // and the first sits at index 95 — a scan of 60 found none and skipped,
    // which is the failure mode a bound this arbitrary invites.
    let refused = tags_with_extension(&h3, "light")
        .into_iter()
        .take(200)
        .find_map(|path| {
            let tag =
                read_tag_for_conversion(&path, Some("halo3_mcc"), Some(&definitions), group_tag)
                    .ok()?;
            analyze_conversion_with_templates(
                &tag,
                "halo3_mcc",
                "haloreach_mcc",
                &definitions,
                Some(&templates),
            )
            .err()
            .map(|error| (path, tag, error))
        });
    let Some((path, source, refusal)) = refused else {
        eprintln!("skipping: no H3EK light in the first 200 is refused for audited loss");
        return;
    };
    // Only the audited-loss refusal depends on the policy; the resource and
    // unreviewed-payload refusals also say "was not written".
    assert!(
        refusal.contains("conversion would lose"),
        "{}: refused for some other reason: {refusal}",
        path.display()
    );

    let draft = analyze_conversion_with_policy(
        &source,
        "halo3_mcc",
        "haloreach_mcc",
        &definitions,
        Some(&templates),
        LossPolicy::Accept,
    )
    .unwrap_or_else(|error| panic!("{}: {error}", path.display()));

    // Allowed through, and the cost is on the record in both forms: a list
    // the caller can show, and prose a reader will see.
    assert!(
        !draft.report.fail_closed_losses.is_empty(),
        "{}: accepted without recording what was lost",
        path.display()
    );
    assert!(
        draft
            .report
            .issues
            .iter()
            .any(|issue| issue.message.contains("audited field(s) lost")),
        "{}: no warning on the report",
        path.display()
    );
    // Prose a reader sees: no run of spaces left by a lost line break.
    assert!(
        draft
            .report
            .issues
            .iter()
            .filter(|issue| issue.message.contains("audited field(s) lost"))
            .all(|issue| !issue.message.contains("  ")),
        "{}: the accepted-loss warning has a run of spaces",
        path.display()
    );
    // And it is a tag, not a husk.
    let bytes = draft.tag.write_to_bytes().unwrap();
    assert_eq!(
        TagFile::read_from_bytes(&bytes).unwrap().header.group_tag,
        group_tag
    );
    eprintln!(
        "{}: accepted losing {:?}",
        path.display(),
        draft.report.fail_closed_losses
    );
}

/// Every value in a tag as `path = value`, in field order. Two tags with
/// the same list hold the same data, whatever layout GUID each build gave
/// them, which is what a byte comparison of two drafts cannot see past.
fn every_value(tag: &TagFile) -> Vec<String> {
    fn walk(value: &TagStruct<'_>, path: &str, out: &mut Vec<String>) {
        for field in value.fields() {
            let here = format!("{path}/{}#{}", field.name(), field.ordinal());
            if let Some(block) = field.as_block() {
                out.push(format!("{here}: {} element(s)", block.len()));
                for index in 0..block.len() {
                    if let Some(element) = block.element(index) {
                        walk(&element, &format!("{here}[{index}]"), out);
                    }
                }
            } else if let Some(array) = field.as_array() {
                for index in 0..array.len() {
                    if let Some(element) = array.element(index) {
                        walk(&element, &format!("{here}<{index}>"), out);
                    }
                }
            } else if let Some(nested) = field.as_struct() {
                walk(&nested, &here, out);
            } else {
                out.push(format!("{here} = {:?}", field.value()));
            }
        }
    }
    let mut out = Vec::new();
    walk(&tag.root(), "", &mut out);
    out
}

/// Accepting a loss changes nothing for a conversion that had none.
///
/// A Halo 3 light going to Reach is in the audited, fail-closed scope, so
/// the policy is really consulted; a fresh one has nothing to lose, so
/// both policies convert it, and the two drafts must be the same tag with
/// the same report.
#[test]
fn accepting_loss_does_not_change_a_clean_conversion() {
    let definitions = locate_definitions_root();
    let source = TagFile::new(definitions.join("halo3_mcc/light.json")).unwrap();
    let draft = |policy| {
        analyze_conversion_with_policy(
            &source,
            "halo3_mcc",
            "haloreach_mcc",
            &definitions,
            None,
            policy,
        )
        .unwrap_or_else(|error| panic!("{policy:?} refused a clean light: {error}"))
    };
    let (closed, accepted) = (draft(LossPolicy::FailClosed), draft(LossPolicy::Accept));
    assert!(accepted.report.fail_closed_losses.is_empty(), "Accept invented a loss that was not there");
    assert_eq!(every_value(&closed.tag), every_value(&accepted.tag));
    assert_eq!(format!("{:?}", closed.report.issues), format!("{:?}", accepted.report.issues));
}

/// A direct conversion is left exactly as it was — no route, no detour.
#[test]
fn a_direct_conversion_is_not_routed() {
    let definitions = locate_definitions_root();
    let source = TagFile::new(definitions.join("halo3_mcc/weapon.json")).unwrap();
    let draft = analyze_conversion_routed(
        &source,
        "halo3_mcc",
        "haloreach_mcc",
        &definitions,
        &(),
    )
    .unwrap();
    assert!(
        draft.route.is_empty(),
        "a pair that works directly must not report a route: {:?}",
        draft.route
    );
}

/// A big-endian tag into its own profile goes through the routed entry
/// point the same way it goes through the direct one, instead of being
/// told to choose a different profile.
/// A seeded material parameter takes its type from the source's own
/// `parameter type` by name, not from which value fields its block
/// declares: every render-method parameter has a `real` field, so the old
/// inference typed an int or bool input as real.
#[test]
fn a_seeded_parameter_keeps_the_type_its_source_declared() {
    let with_type = |name: &str| {
        vec![
            ("parameter type".to_owned(), TagFieldData::LongEnum { value: 3, name: Some(name.to_owned()) }),
            ("real".to_owned(), TagFieldData::Real(0.0)),
            ("int/bool".to_owned(), TagFieldData::Real(0.0)),
        ]
    };
    assert_eq!(inferred_parameter_type(&with_type("int")).as_deref(), Some("int"));
    assert_eq!(inferred_parameter_type(&with_type("bool")).as_deref(), Some("bool"));
    assert_eq!(inferred_parameter_type(&with_type("argb color")).as_deref(), Some("color"));
    // With no declared type, the values are all there is to go on.
    let untyped = vec![("real".to_owned(), TagFieldData::Real(0.0))];
    assert_eq!(inferred_parameter_type(&untyped).as_deref(), Some("real"));
}

/// An option is written by its name, resolved against the field's own
/// list, so `int` lands on whatever index the target profile gives it.
#[test]
fn a_parameter_type_is_written_by_option_name() {
    let mut tag = TagFile::new(locate_definitions_root().join("halo4_mcc/material.json"))
        .expect("Halo 4 material schema");
    let mut root = tag.root_mut();
    let mut field = root.field_mut("material parameters").expect("material parameters");
    let mut block = field.as_block_mut().expect("a block");
    let index = block.add_element();
    let mut element = block.element_mut(index).expect("the new element");
    set_named_enum_option(&mut element, "parameter type", "color");
    let options = element.as_ref().field("parameter type").and_then(|field| field.options());
    let Some(TagOptions::Enum { names, current }) = options else { panic!("parameter type is an enum") };
    let current = current.expect("a stored option") as usize;
    assert_eq!(names[current], "color");
    // A name the field does not have leaves it alone.
    set_named_enum_option(&mut element, "parameter type", "no such kind");
    let unchanged = element.as_ref().field("parameter type").and_then(|field| field.options());
    assert!(matches!(unchanged, Some(TagOptions::Enum { current: Some(value), .. }) if value as usize == current));
}

/// A field rule filed under `contrail_system` still pairs Halo 4's
/// `tracers` with Reach's `contrails` when the conversion runs the other
/// way, from `tracer_system`.
#[test]
fn a_field_alias_reads_back_through_a_renamed_group() {
    let catalog = ConversionMappingCatalog::load().expect("the shipped catalog");
    let request = |group, source_game, target_game, source_name, target_name| FieldMappingRequest {
        group,
        source_game,
        target_game,
        source_guid: [0; 16],
        target_guid: [0; 16],
        source_name,
        target_name,
    };
    assert!(catalog.field_names_match(&request(
        "contrail_system",
        "haloreach_mcc",
        "halo4_mcc",
        "contrails",
        "tracers"
    )));
    assert!(catalog.field_names_match(&request(
        "tracer_system",
        "halo4_mcc",
        "haloreach_mcc",
        "tracers",
        "contrails"
    )));
    assert!(!catalog.field_names_match(&request(
        "tracer_system",
        "halo4_mcc",
        "haloreach_mcc",
        "tracers",
        "tracer name"
    )));
}

/// Material seeding keys the source's render parameters by the target's
/// block names, so a Reach contrail's parameters are found under Halo 4's
/// `/tracers[i]`, and the rename reads back the other way.
#[test]
fn a_renamed_block_is_spelled_the_targets_way() {
    let catalog = ConversionMappingCatalog::load().expect("the shipped catalog");
    assert_eq!(
        catalog.renamed_field("contrail_system", "haloreach_mcc", "halo4_mcc", "contrails"),
        Some("tracers")
    );
    assert_eq!(
        catalog.renamed_field("tracer_system", "halo4_mcc", "haloreach_mcc", "tracers"),
        Some("contrails")
    );
    assert_eq!(catalog.renamed_field("contrail_system", "haloreach_mcc", "halo4_mcc", "decals"), None);
}

/// A flat Halo 2 vehicle's `flags` already go to Halo 3's root `flags`, so
/// they must not also be converted into the ghost physics block's one-bit
/// `flags`, where every vehicle bit reads as lost.
#[test]
fn a_flat_halo_2_vehicles_flags_stay_out_of_its_physics_block() {
    let definitions = locate_definitions_root();
    let mut source = TagFile::new_classic(
        definitions.join("halo2_mcc/vehicle.json"),
        crate::classic::ClassicEngine::Halo2V4,
    )
    .expect("a new Halo 2 vehicle");
    {
        let mut root = source.root_mut();
        let mut kind = root.field_mut("type").expect("type");
        let Some(TagOptions::Enum { names, .. }) = kind.as_ref().options() else {
            panic!("type is an enum");
        };
        let scout = names.iter().position(|name| *name == "alien scout").expect("an alien scout option");
        kind.set(TagFieldData::ShortEnum { value: scout as i16, name: None }).expect("set type");
        let mut flags = root.field_mut("flags").expect("flags");
        let mut value = flags.as_ref().value().expect("a flags value");
        assert!(value.set_flag_bit(0, true), "flags is a flags field");
        flags.set(value).expect("set flags");
    }
    let draft = analyze_conversion(&source, "halo2_mcc", "halo3_mcc", &definitions, None)
        .expect("a Halo 2 vehicle converts to Halo 3");
    let stray: Vec<_> = draft
        .report
        .issues
        .iter()
        .filter(|issue| issue.path.starts_with("physics types/") && issue.path.ends_with("/flags"))
        .map(|issue| format!("{}: {}", issue.path, issue.message))
        .collect();
    assert!(stray.is_empty(), "{stray:?}");
}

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

/// A struct key is the GUID as lowercase hex, or the name when the GUID
/// is the all-zero one every classic struct carries.
#[test]
fn a_struct_key_is_the_guid_in_lowercase_hex() {
    let guid = [0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF, 0, 0x10, 0xFF, 0x0A, 0xA0, 0x5C, 0xC5, 0x99];
    assert_eq!(schema_struct_key(guid, "ignored"), "0123456789abcdef0010ff0aa05cc599");
    assert_eq!(schema_struct_key([0; 16], "Weapon_Block"), "name:weapon_block");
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
fn a_byte_order_upgrade_is_not_refused_by_the_routed_entry_point() {
    let definitions = locate_definitions_root();
    let mut source = TagFile::new(definitions.join("halo3_mcc/weapon.json")).unwrap();
    source.endian = Endian::Be;
    let direct = analyze_conversion(&source, "halo3_mcc", "halo3_mcc", &definitions, None);
    let routed = analyze_conversion_routed(&source, "halo3_mcc", "halo3_mcc", &definitions, &());
    if let Err(error) = &routed {
        assert_ne!(error, &unsupported_pair_message("halo3_mcc", "halo3_mcc"));
    }
    assert_eq!(direct.is_ok(), routed.is_ok(), "{:?}", routed.err());
}

/// A pair with no route at all is refused with what to do instead,
/// before any route is tried.
#[test]
fn a_pair_with_no_route_says_what_to_do_instead() {
    let definitions = locate_definitions_root();
    let source = TagFile::new(definitions.join("halo3_mcc/weapon.json")).unwrap();
    // Campaign Evolved pairs only with Reach, so this has no route at all.
    let Err(error) = analyze_conversion_routed(
        &source,
        "halo3_mcc",
        CAMPAIGN_EVOLVED_GAME,
        &definitions,
        &(),
    ) else {
        panic!("Halo 3 cannot reach Campaign Evolved");
    };
    // The whole sentence, not just the parent's name: every Campaign
    // Evolved refusal names Reach in its preamble, so only the tail tells
    // whether the second hop points at the target.
    assert_eq!(error, unsupported_pair_message("halo3_mcc", CAMPAIGN_EVOLVED_GAME));
    assert!(error.ends_with("then to Campaign Evolved."), "{error}");
}

/// The header peek agrees with a full parse, and refuses what is not a tag.
///
/// This is the primitive the template search sifts thousands of candidates
/// with, so a peek that disagreed with the parse would pick a different
/// template than the checks below it would accept — a silent divergence
/// rather than a failure.
#[test]
fn a_peeked_header_says_what_a_parsed_one_does() {
    let root = scratch("peek");
    fs::create_dir_all(&root).unwrap();
    let path = root.join("sample.weapon");
    let mut tag =
        TagFile::new(locate_definitions_root().join("halo3_mcc/weapon.json")).unwrap();
    tag.header.build_version = 1;
    tag.header.build_number = 2;
    tag.header.version = 7;
    tag.write_atomic(&path).unwrap();

    let (peeked, endian) = TagFileHeader::peek(&path).expect("a written tag peeks");
    let parsed = TagFile::read(&path).unwrap();
    assert_eq!(endian, parsed.endian);
    assert_eq!(peeked.group_tag, parsed.header.group_tag);
    assert_eq!(peeked.version, parsed.header.version);
    assert_eq!(peeked.build_version, parsed.header.build_version);
    assert_eq!(peeked.build_number, parsed.header.build_number);
    assert_eq!(peeked.group_tag, u32::from_be_bytes(*b"weap"));

    // Not a tag at all, and too short to be one: both are ordinary things to
    // meet when walking a kit, and neither may panic.
    fs::write(root.join("notes.txt"), b"this is not a tag file at all ok").unwrap();
    assert!(TagFileHeader::peek(root.join("notes.txt")).is_err());
    fs::write(root.join("stub.weapon"), b"short").unwrap();
    assert!(TagFileHeader::peek(root.join("stub.weapon")).is_err());
    assert!(TagFileHeader::peek(root.join("absent.weapon")).is_err());

    fs::remove_dir_all(root).unwrap();
}

/// The template search gives up after a bounded number of candidates.
///
/// Both halves matter. Finding one inside the bound is the ordinary case and
/// proves the search still works; not finding one past the bound is the
/// deliberate limit, and without a test it would be indistinguishable from
/// the search being broken. What it buys: proving a group has *no* usable
/// template used to mean opening every tag in it, and Halo Reach ships
/// 10,675 bitmaps, 6.4 GB, and reading a header out of each one to decide.
#[test]
fn the_native_template_search_stops_after_a_bounded_number_of_candidates() {
    let definitions = locate_definitions_root();
    let root = scratch("scan_limit");
    let tags = root.join("tags/objects");
    fs::create_dir_all(&tags).unwrap();

    // Accepted: a tag stamped like the kit's own. `version == u32::MAX` is
    // part of that stamp and not a disqualification — every shipped Reach
    // bitmap and sound carries it, and rejecting it once meant neither group
    // could ever find a template.
    let mut accept =
        TagFile::new(definitions.join("haloreach_mcc/particle.json")).unwrap();
    apply_editing_kit_mcc_header(&mut accept, "haloreach_mcc").unwrap();

    // Sorted order is what the search walks, so zero-padded names put the
    // acceptable tag at an exact, chosen index.
    let place = |index: usize, tag: &TagFile| {
        tag.write_atomic(tags.join(format!("tag_{index:05}.particle")))
            .unwrap();
    };
    // Rejected: bytes that carry the extension and are not a tag. The
    // header sift throws these out without opening them, which is the same
    // path a real unusable candidate takes.
    let place_reject = |index: usize| {
        fs::write(tags.join(format!("tag_{index:05}.particle")), b"not a tag").unwrap();
    };
    let past_the_bound = NATIVE_TEMPLATE_SCAN_LIMIT + 20;
    for index in 0..past_the_bound {
        place_reject(index);
    }
    place(past_the_bound, &accept);

    let groups = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let source = TagFile::new(definitions.join("halo3_mcc/particle.json")).unwrap();
    let analyze = |tags_root: &Path| {
        let templates = NativeTemplateIndex::build(tags_root, &groups);
        analyze_conversion_with_templates(
            &source,
            "halo3_mcc",
            "haloreach_mcc",
            &definitions,
            Some(&templates),
        )
        .map(|draft| draft.native_layout_template)
    };

    assert!(
        analyze(&root.join("tags")).is_ok_and(|template| template.is_none()),
        "an acceptable tag {past_the_bound} deep is past the bound and must not be found"
    );

    // Move it inside the bound and the same search finds it, so the miss
    // above is the bound rather than the search failing outright.
    place(1, &accept);
    assert!(
        analyze(&root.join("tags")).is_ok_and(|template| template.is_some()),
        "an acceptable tag at index 1 is well inside the bound"
    );

    fs::remove_dir_all(root).unwrap();
}

#[derive(Clone)]
struct LeafSeed {
    ordinal: usize,
    field_type: TagFieldType,
    option: Option<String>,
}

fn first_direct_leaf(tag: &TagFile, wanted: impl Fn(TagFieldType) -> bool) -> LeafSeed {
    tag.root()
        .fields()
        .enumerate()
        .find_map(|(ordinal, field)| {
            wanted(field.field_type()).then(|| {
                let option = match field.options() {
                    Some(TagOptions::Enum { names, .. }) => {
                        names.get(1).or(names.first()).map(|s| (*s).to_owned())
                    }
                    Some(TagOptions::Flags(options)) => {
                        options.first().map(|option| option.name.to_owned())
                    }
                    None => None,
                };
                LeafSeed {
                    ordinal,
                    field_type: field.field_type(),
                    option,
                }
            })
        })
        .expect("expected direct field type")
}

fn seed_weapon_fields(tag: &mut TagFile) {
    let reference =
        first_direct_leaf(tag, |field_type| field_type == TagFieldType::TagReference);
    tag.root_mut()
        .field_at_mut(reference.ordinal)
        .unwrap()
        .set(TagFieldData::TagReference(TagReferenceData {
            group_tag_and_name: Some((
                u32::from_be_bytes(*b"effe"),
                "objects\\test\\icon".to_owned(),
            )),
        }))
        .unwrap();

    let real = first_direct_leaf(tag, is_real_scalar);
    tag.root_mut()
        .field_at_mut(real.ordinal)
        .unwrap()
        .set(real_field_value(real.field_type, 0.625))
        .unwrap();

    let enumeration = first_direct_leaf(tag, is_enum_type);
    let enum_name = enumeration.option.unwrap();
    let enum_value = match enumeration.field_type {
        TagFieldType::CharEnum => TagFieldData::CharEnum {
            value: 1,
            name: Some(enum_name),
        },
        TagFieldType::ShortEnum => TagFieldData::ShortEnum {
            value: 1,
            name: Some(enum_name),
        },
        TagFieldType::LongEnum => TagFieldData::LongEnum {
            value: 1,
            name: Some(enum_name),
        },
        _ => unreachable!(),
    };
    tag.root_mut()
        .field_at_mut(enumeration.ordinal)
        .unwrap()
        .set(enum_value)
        .unwrap();

    let flags = first_direct_leaf(tag, is_flags_type);
    let flag_name = flags.option.unwrap();
    let flag_value = match flags.field_type {
        TagFieldType::ByteFlags => TagFieldData::ByteFlags {
            value: 1,
            names: vec![(0, flag_name)],
        },
        TagFieldType::WordFlags => TagFieldData::WordFlags {
            value: 1,
            names: vec![(0, flag_name)],
        },
        TagFieldType::LongFlags => TagFieldData::LongFlags {
            value: 1,
            names: vec![(0, flag_name)],
        },
        _ => unreachable!(),
    };
    tag.root_mut()
        .field_at_mut(flags.ordinal)
        .unwrap()
        .set(flag_value)
        .unwrap();

    let string_id = first_direct_leaf(tag, is_string_id_type);
    let string_value = if string_id.field_type == TagFieldType::StringId {
        TagFieldData::StringId(StringIdData {
            string: "converted-label".to_owned(),
        })
    } else {
        TagFieldData::OldStringId(StringIdData {
            string: "converted-label".to_owned(),
        })
    };
    tag.root_mut()
        .field_at_mut(string_id.ordinal)
        .unwrap()
        .set(string_value)
        .unwrap();

    let magazines = tag
        .root()
        .fields()
        .enumerate()
        .find(|(_, field)| {
            field.field_type() == TagFieldType::Block
                && clean_field_key(field.name()) == "magazines"
        })
        .map(|(ordinal, _)| ordinal)
        .expect("weapon has magazines block");
    let mut root = tag.root_mut();
    let mut field = root.field_at_mut(magazines).unwrap();
    let mut block = field.as_block_mut().unwrap();
    block.add_element();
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
    assert!(draft.report.copied_exact > 0);
    assert!(draft.report.converted_semantic > 0);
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
fn compute_shader_group_fourcc_remaps_for_reach() {
    let root = locate_definitions_root();
    let source = GameTagIndex::load(&root, "halo3_mcc").unwrap();
    let target = GameTagIndex::load(&root, "haloreach_mcc").unwrap();
    let name = source.by_tag.get(&u32::from_be_bytes(*b"cmpu")).unwrap();
    // Through the converter's own resolution, not a lookup beside it, so a
    // resolution keyed by four-CC rather than by name would fail here.
    let catalog = ConversionMappingCatalog::load().expect("the shipped catalog");
    let resolved = resolve_target_group(name, &target, catalog, "halo3_mcc", "haloreach_mcc");
    assert_eq!(resolved.map(|(tag, _)| tag), Some(u32::from_be_bytes(*b"cmps")));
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

#[test]
fn editing_kit_header_defaults_match_profile_generations() {
    let root = locate_definitions_root();
    for (game, build_number) in [
        ("halo3_mcc", 1),
        ("halo3odst_mcc", 1),
        ("haloreach_mcc", 2),
        ("halo4_mcc", 2),
        ("halo2amp_mcc", 2),
    ] {
        let mut tag = TagFile::new(root.join(game).join("globals.json")).unwrap();
        apply_editing_kit_mcc_header(&mut tag, game).unwrap();
        let bytes = tag.write_to_bytes().unwrap();
        assert_eq!(i32::from_le_bytes(bytes[36..40].try_into().unwrap()), 1);
        assert_eq!(
            i32::from_le_bytes(bytes[40..44].try_into().unwrap()),
            build_number
        );
        assert_eq!(
            u32::from_le_bytes(bytes[44..48].try_into().unwrap()),
            u32::MAX
        );
    }
}

#[test]
fn missing_target_group_is_rejected() {
    let root = locate_definitions_root();
    let source = TagFile::new(root.join("halo3_mcc/gui_button_key_definition.json")).unwrap();
    let error = analyze_conversion(&source, "halo3_mcc", "haloreach_mcc", &root, None)
        .err()
        .expect("group should be absent");
    assert!(error.contains("has no gui_button_key_definition tag group"));
}

// `fingerprint_changes_with_source_edits` stayed in the editor with
// `tag_fingerprint`: hashing a tag to notice a stale preview is a UI staleness
// concern, not something conversion decides, and it is the only reason the
// converter ever pulled in a hashing crate.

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
fn enum_and_flag_option_aliases_match_semantically() {
    assert!(option_names_match(
        "particle correlation 1{particle random 1}",
        "particle correlation 1"
    ));
    assert!(option_names_match(
        "resolved manually{resolved in postprocess|required by game}",
        "required by game"
    ));
    assert!(!option_names_match(
        "particle correlation 1",
        "particle correlation 2"
    ));
    assert!(option_names_match(" ", " "));
    assert!(option_names_match(
        "spew#fires its primary action barrel whenever the trigger is down",
        "spew"
    ));
    assert!(field_names_match(
        "coefficient*!",
        "spherical harmonic{coefficient}*!"
    ));
    assert!(!field_names_match("acceleration", "deceleration"));
}

#[test]
fn a_field_alias_struct_guid_is_parsed_once_at_load_and_a_bad_one_refused() {
    let rule = |guid: &str| {
        serde_json::from_value::<FieldAliasRule>(serde_json::json!({
            "group": "render_model",
            "source_struct_guid": guid,
            "source": "a",
            "target": "b",
        }))
    };
    let parsed = rule("411d27e578471259100c498a81d58751").unwrap();
    assert_eq!(parsed.source_struct_guid, parse_schema_guid("411d27e578471259100c498a81d58751"));
    assert_eq!(parsed.target_struct_guid, None, "an absent GUID matches any struct");
    assert!(rule("not hex").is_err());
}

#[test]
fn mapping_catalog_is_scoped_and_reversible() {
    let catalog = ConversionMappingCatalog::load().unwrap();
    let coefficient_guid = parse_schema_guid("411d27e578471259100c498a81d58751").unwrap();
    assert!(catalog.field_names_match(&FieldMappingRequest {
        group: "render_model",
        source_game: "halo3_mcc",
        target_game: "haloreach_mcc",
        source_guid: coefficient_guid,
        target_guid: coefficient_guid,
        source_name: "coefficient",
        target_name: "spherical harmonic",
    }));
    assert!(catalog.field_names_match(&FieldMappingRequest {
        group: "render_model",
        source_game: "haloreach_mcc",
        target_game: "halo3_mcc",
        source_guid: coefficient_guid,
        target_guid: coefficient_guid,
        source_name: "spherical harmonic",
        target_name: "coefficient",
    }));
    assert!(catalog.option_names_match(
        "particle",
        "main flags",
        "halo3_mcc",
        "haloreach_mcc",
        "dies in media",
        "dies in water"
    ));
    assert!(catalog.option_names_match(
        "particle",
        "main flags",
        "haloreach_mcc",
        "halo3_mcc",
        "dies in water",
        "dies in media"
    ));
    assert!(catalog.option_names_match(
        "effect",
        "systems[0]/emitters[0]/movement/flags",
        "halo3_mcc",
        "halo4_mcc",
        "collide with media",
        "collide with water"
    ));
    assert!(catalog.option_names_match(
        "bitmap",
        "bitmap curve",
        "halo3_mcc",
        "haloreach_mcc",
        "sRGB",
        "sRGB (gamma 2.2)"
    ));
    assert!(catalog.option_names_match(
        "weapon",
        "secondary flags",
        "halo3_mcc",
        "halo2amp_mcc",
        "magnitizes only when zoomed",
        "magnetizes only when zoomed"
    ));
    assert!(!catalog.option_names_match(
        "weapon",
        "main flags",
        "halo3_mcc",
        "haloreach_mcc",
        "dies in media",
        "dies in water"
    ));
}

#[test]
fn mapping_catalog_covers_complete_common_tag_base() {
    let root = locate_definitions_root();
    let catalog = ConversionMappingCatalog::load().unwrap();
    let indexes = CONVERSION_GAMES
        .iter()
        .map(|game| GameTagIndex::load(&root, game).unwrap())
        .collect::<Vec<_>>();
    let common_groups = indexes[0]
        .by_name
        .keys()
        .filter(|group| {
            indexes[1..]
                .iter()
                .all(|index| index.by_name.contains_key(*group))
        })
        .cloned()
        .collect::<HashSet<_>>();
    let covered_groups = catalog
        .covered_groups
        .iter()
        .map(|group| group.to_ascii_lowercase())
        .collect::<HashSet<_>>();

    assert_eq!(
        common_groups.len(),
        125,
        "common tag-base denominator changed"
    );
    assert!(
        covered_groups.is_subset(&common_groups),
        "covered groups must exist in every supported profile: {:?}",
        covered_groups
            .difference(&common_groups)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        covered_groups, common_groups,
        "the mapping catalog must cover the complete common tag base"
    );
}

#[test]
fn every_covered_group_pair_is_compatible_or_explicitly_rejected() {
    let root = locate_definitions_root();
    let catalog = ConversionMappingCatalog::load().unwrap();
    let mut failures = Vec::new();
    for group in &catalog.covered_groups {
        for source_game in CONVERSION_GAMES {
            let source = match std::panic::catch_unwind(|| {
                TagFile::new(root.join(source_game).join(format!("{group}.json")))
            }) {
                Ok(Ok(source)) => source,
                Ok(Err(error)) => {
                    failures.push(format!("{source_game}/{group}: {error}"));
                    continue;
                }
                Err(_) => {
                    failures.push(format!(
                        "{source_game}/{group}: schema construction panicked"
                    ));
                    continue;
                }
            };
            for target_game in CONVERSION_GAMES {
                if source_game == target_game {
                    continue;
                }
                // This sweep runs with no kits on purpose, so a target whose
                // schema cannot start a conversion has nothing to test here.
                // Its own path is covered by the template tests below.
                if target_needs_kit_template(&root, target_game, group) {
                    continue;
                }
                let analysis = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    analyze_conversion(&source, source_game, target_game, &root, None)
                }));
                if analysis.is_err() {
                    failures.push(format!(
                        "{group}: {source_game} -> {target_game}: conversion panicked"
                    ));
                } else if let Ok(Err(error)) = analysis
                    && catalog
                        .incompatibility_reason(group, source_game, target_game)
                        .is_none()
                    {
                        failures
                            .push(format!("{group}: {source_game} -> {target_game}: {error}"));
                    }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn every_available_tag_group_pair_is_compatible_or_explicitly_rejected() {
    let root = locate_definitions_root();
    let catalog = ConversionMappingCatalog::load().unwrap();
    let indexes = CONVERSION_GAMES
        .iter()
        .map(|game| GameTagIndex::load(&root, game).unwrap())
        .collect::<Vec<_>>();
    let mut all_groups = indexes
        .iter()
        .flat_map(|index| index.by_name.keys().cloned())
        .collect::<HashSet<_>>()
        .into_iter()
        .collect::<Vec<_>>();
    all_groups.sort();
    assert_eq!(all_groups.len(), 340, "supported tag-group union changed");

    let mut failures = Vec::new();
    for group in &all_groups {
        for (source_index, source_game) in CONVERSION_GAMES.iter().enumerate() {
            if !indexes[source_index].by_name.contains_key(group) {
                continue;
            }
            if catalog.unusable_schema_reason(group, source_game).is_some() {
                continue;
            }
            // Resolve the schema by its real (cased) filename via `by_tag`.
            // `group` is a lowercased `by_name` key, so `{group}.json` only
            // matches the file on case-insensitive filesystems (macOS/Windows)
            // — a few schema files are mixed-case (e.g.
            // `GameEngineFirefightVariantTag.json`) and would be missed on
            // Linux. The runtime loader uses the `by_tag` casing, so match it.
            let index = &indexes[source_index];
            let name = index
                .by_tag
                .get(&index.by_name[group])
                .map_or(group.as_str(), String::as_str);
            let source = TagFile::new(root.join(source_game).join(format!("{name}.json")))
                .unwrap_or_else(|error| panic!("{source_game}/{name}: {error}"));
            for (target_index, target_game) in CONVERSION_GAMES.iter().enumerate() {
                if source_game == target_game
                    || !indexes[target_index].by_name.contains_key(group)
                {
                    continue;
                }
                // Kitless sweep: a target whose schema cannot start a
                // conversion is covered by the template tests instead.
                if target_needs_kit_template(&root, target_game, group) {
                    continue;
                }
                if catalog.unusable_schema_reason(group, target_game).is_some() {
                    continue;
                }
                if let Err(error) =
                    analyze_conversion(&source, source_game, target_game, &root, None)
                    && catalog
                        .incompatibility_reason(group, source_game, target_game)
                        .is_none()
                    {
                        failures
                            .push(format!("{group}: {source_game} -> {target_game}: {error}"));
                    }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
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

#[test]
fn light_values_reparent_into_halo4_midnight_parameters() {
    let definitions = locate_definitions_root();
    let mut source = TagFile::new(definitions.join("halo3_mcc/light.json")).unwrap();
    let ordinal = source
        .root()
        .fields()
        .enumerate()
        .find(|(_, field)| clean_field_key(field.name()) == "destroy light after")
        .map(|(ordinal, _)| ordinal)
        .unwrap();
    source
        .root_mut()
        .field_at_mut(ordinal)
        .unwrap()
        .set(TagFieldData::Real(7.5))
        .unwrap();

    let draft =
        analyze_conversion(&source, "halo3_mcc", "halo4_mcc", &definitions, None).unwrap();
    let midnight = draft
        .tag
        .root()
        .fields()
        .find(|field| clean_field_key(field.name()) == "midnight_light_parameters")
        .and_then(|field| field.as_struct())
        .unwrap();
    assert!(matches!(
        midnight
            .fields()
            .find(|field| clean_field_key(field.name()) == "destroy light after")
            .and_then(|field| field.value()),
        Some(TagFieldData::Real(value)) if value == 7.5
    ));
}

#[test]
fn halo3_reverb_values_reparent_into_reach_settings() {
    let definitions = locate_definitions_root();
    let mut source =
        TagFile::new(definitions.join("halo3_mcc/sound_environment.json")).unwrap();
    let ordinal = source
        .root()
        .fields()
        .enumerate()
        .find(|(_, field)| clean_field_key(field.name()) == "room intensity")
        .map(|(ordinal, _)| ordinal)
        .unwrap();
    source
        .root_mut()
        .field_at_mut(ordinal)
        .unwrap()
        .set(TagFieldData::Real(-4.25))
        .unwrap();

    let draft =
        analyze_conversion(&source, "halo3_mcc", "haloreach_mcc", &definitions, None).unwrap();
    let reverb = draft
        .tag
        .root()
        .fields()
        .find(|field| clean_field_key(field.name()) == "reverb settings")
        .and_then(|field| field.as_struct())
        .unwrap();
    assert!(reverb.fields().any(|field| {
        clean_field_key(field.name()) == "room intensity"
            && matches!(field.value(), Some(TagFieldData::Real(value)) if value == -4.25)
    }));
}

#[test]
fn a_group_the_definitions_cannot_build_uses_a_native_layout_template() {
    let definitions = locate_definitions_root();
    {
        let group = "particle";
        let tags_root = std::env::temp_dir().join(format!(
            "baboon_{group}_template_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&tags_root).unwrap();

        let mut template = TagFile::new(
            definitions
                .join("haloreach_mcc")
                .join(format!("{group}.json")),
        )
        .unwrap();
        apply_editing_kit_mcc_header(&mut template, "haloreach_mcc").unwrap();
        template.header.version = 42;
        template
            .write_atomic(tags_root.join(format!("template.{group}")))
            .unwrap();

        let source =
            TagFile::new(definitions.join("halo3_mcc").join(format!("{group}.json"))).unwrap();
        let draft = analyze_conversion(
            &source,
            "halo3_mcc",
            "haloreach_mcc",
            &definitions,
            Some(&tags_root),
        )
        .unwrap();
        assert!(draft.native_layout_template.is_some());
        assert!(draft.report.issues.iter().any(|issue| {
            issue.path == "target layout"
                && issue.message.contains(&format!("native {group} layout"))
        }));
        let output = tags_root.join(format!("converted.{group}"));
        draft.tag.write_atomic(&output).unwrap();
        assert_eq!(
            TagFile::read(output).unwrap().group().tag,
            source.group().tag
        );
        let _ = fs::remove_dir_all(tags_root);
    }
}

#[test]
fn editor_order_annotations_do_not_alias_unrelated_fields() {
    assert!(field_names_match(
        "animations*|ABCDCC",
        "animations*|ABCDCC"
    ));
    assert!(!field_names_match(
        "animations*|ABCDCC",
        "sound references|ABCDCC!*#Legacy field"
    ));
}

#[test]
fn reach_animation_entries_default_unmapped_shared_reference_to_none() {
    let definitions = locate_definitions_root();
    let mut source =
        TagFile::new(definitions.join("halo3_mcc/model_animation_graph.json")).unwrap();
    let definitions_ordinal = source
        .root()
        .fields()
        .enumerate()
        .find(|(_, field)| clean_field_key(field.name()) == "definitions")
        .map(|(ordinal, _)| ordinal)
        .unwrap();
    let mut root = source.root_mut();
    let mut definitions_field = root.field_at_mut(definitions_ordinal).unwrap();
    let mut definitions_struct = definitions_field.as_struct_mut().unwrap();
    let animations_ordinal = definitions_struct
        .as_ref()
        .fields()
        .enumerate()
        .find(|(_, field)| clean_field_key(field.name()).starts_with("animations"))
        .map(|(ordinal, _)| ordinal)
        .unwrap();
    let mut animations_field = definitions_struct.field_at_mut(animations_ordinal).unwrap();
    let mut animations = animations_field.as_block_mut().unwrap();
    let animation_index = animations.add_element();
    let mut animation = animations.element_mut(animation_index).unwrap();
    let node_count_ordinal = animation
        .as_ref()
        .fields()
        .enumerate()
        .find(|(_, field)| clean_field_key(field.name()).starts_with("node count"))
        .map(|(ordinal, _)| ordinal)
        .unwrap();
    animation
        .field_at_mut(node_count_ordinal)
        .unwrap()
        .set(TagFieldData::CharInteger(7))
        .unwrap();
    assert_eq!(
        struct_at_path(source.root(), "definitions")
            .unwrap()
            .fields()
            .find(|field| clean_field_key(field.name()).starts_with("animations"))
            .and_then(|field| field.as_block())
            .map(|block| block.len()),
        Some(1)
    );

    let draft =
        analyze_conversion(&source, "halo3_mcc", "haloreach_mcc", &definitions, None).unwrap();
    let target_definitions = struct_at_path(draft.tag.root(), "definitions").unwrap();
    let target_animations = target_definitions
        .fields()
        .find(|field| clean_field_key(field.name()).starts_with("animations"))
        .and_then(|field| field.as_block())
        .unwrap();
    assert_eq!(
        target_animations.len(),
        1,
        "animation block was not transferred"
    );
    let animation = target_animations.element(0).unwrap();
    let shared_reference = animation
        .fields()
        .find(|field| clean_field_key(field.name()).starts_with("shared animation reference"))
        .and_then(|field| field.as_struct())
        .unwrap();
    assert!(matches!(
        shared_reference
            .fields()
            .find(|field| clean_field_key(field.name()).starts_with("graph reference"))
            .and_then(|field| field.value()),
        Some(TagFieldData::TagReference(TagReferenceData {
            group_tag_and_name: None
        }))
    ));
    assert!(matches!(
        shared_reference
            .fields()
            .find(|field| clean_field_key(field.name()).starts_with("shared animation index"))
            .and_then(|field| field.value()),
        Some(TagFieldData::ShortBlockIndex(-1))
    ));
    let shared_data = animation
        .fields()
        .find(|field| clean_field_key(field.name()).starts_with("shared animation data"))
        .and_then(|field| field.as_block())
        .unwrap();
    assert_eq!(shared_data.len(), 1);
    assert!(matches!(
        shared_data
            .element(0)
            .and_then(|payload| {
                payload
                    .fields()
                    .find(|field| clean_field_key(field.name()).starts_with("node count"))
            })
            .and_then(|field| field.value()),
        Some(TagFieldData::CharInteger(7))
    ));
    assert_eq!(
        target_definitions
            .fields()
            .find(|field| clean_field_key(field.name()).starts_with("sound references"))
            .and_then(|field| field.as_block())
            .map(|block| block.len()),
        Some(0),
        "animation payload must not be routed through editor annotation aliases"
    );
}

#[test]
fn particle_template_is_cleared_before_conversion() {
    let definitions = locate_definitions_root();
    let unique = format!(
        "baboon_particle_template_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let tags_root = std::env::temp_dir().join(unique);
    fs::create_dir_all(&tags_root).unwrap();

    let mut template = TagFile::new(definitions.join("haloreach_mcc/particle.json")).unwrap();
    apply_editing_kit_mcc_header(&mut template, "haloreach_mcc").unwrap();
    template.header.version = 42;
    let low_res = template
        .root()
        .fields()
        .enumerate()
        .find(|(_, field)| clean_field_key(field.name()) == "low res switch distance")
        .map(|(ordinal, _)| ordinal)
        .unwrap();
    template
        .root_mut()
        .field_at_mut(low_res)
        .unwrap()
        .set(TagFieldData::Real(123.0))
        .unwrap();
    template
        .add_import_info(definitions.join("haloreach_mcc/tag_import_information.json"))
        .unwrap();
    template
        .add_asset_depot_storage(definitions.join("haloreach_mcc/asset_depot_storage.json"))
        .unwrap();
    template
        .write_atomic(tags_root.join("template.particle"))
        .unwrap();

    let mut source = TagFile::new(definitions.join("halo3_mcc/particle.json")).unwrap();
    let main_flags = source
        .root()
        .fields()
        .enumerate()
        .find(|(_, field)| clean_field_key(field.name()) == "main flags")
        .and_then(|(ordinal, field)| match field.options() {
            Some(TagOptions::Flags(options)) => options
                .iter()
                .find(|option| option.name == "dies in media")
                .map(|option| (ordinal, option.bit, option.name.to_owned())),
            _ => None,
        })
        .unwrap();
    source
        .root_mut()
        .field_at_mut(main_flags.0)
        .unwrap()
        .set(TagFieldData::LongFlags {
            value: (1u32 << main_flags.1) as i32,
            names: vec![(main_flags.1, main_flags.2)],
        })
        .unwrap();
    let billboard = source
        .root()
        .fields()
        .enumerate()
        .find(|(_, field)| clean_field_key(field.name()) == "particle billboard style")
        .map(|(ordinal, _)| ordinal)
        .unwrap();
    source
        .root_mut()
        .field_at_mut(billboard)
        .unwrap()
        .set(TagFieldData::ShortEnum {
            value: 6,
            name: Some("local vertical".to_owned()),
        })
        .unwrap();
    let attachments = source
        .root()
        .fields()
        .enumerate()
        .find(|(_, field)| clean_field_key(field.name()) == "attachments")
        .map(|(ordinal, _)| ordinal)
        .unwrap();
    let mut root = source.root_mut();
    let mut attachments_field = root.field_at_mut(attachments).unwrap();
    let mut attachments_block = attachments_field.as_block_mut().unwrap();
    let attachment_index = attachments_block.add_element();
    let mut attachment = attachments_block.element_mut(attachment_index).unwrap();
    let type_ordinal = attachment
        .as_ref()
        .fields()
        .enumerate()
        .find(|(_, field)| clean_field_key(field.name()) == "type")
        .map(|(ordinal, _)| ordinal)
        .unwrap();
    attachment
        .field_at_mut(type_ordinal)
        .unwrap()
        .set(TagFieldData::TagReference(TagReferenceData {
            group_tag_and_name: Some((
                u32::from_be_bytes(*b"effe"),
                "effects\\particles\\spark_attachment".to_owned(),
            )),
        }))
        .unwrap();
    let draft = analyze_conversion(
        &source,
        "halo3_mcc",
        "haloreach_mcc",
        &definitions,
        Some(&tags_root),
    )
    .unwrap();
    assert!(draft.report.issues.iter().any(|issue| {
        issue.path == "target layout" && issue.message.contains("native particle layout")
    }));
    assert!(draft.report.mapped_aliases > 0);
    assert!(draft.tag.root().fields().any(|field| {
        clean_field_key(field.name()) == "main flags"
            && matches!(field.value(), Some(TagFieldData::LongFlags { names, .. }) if names.iter().any(|(_, name)| name == "dies in water"))
    }));
    assert!(draft.tag.root().fields().any(|field| {
        clean_field_key(field.name()) == "particle billboard style"
            && matches!(field.value(), Some(TagFieldData::ShortEnum { name: Some(name), .. }) if name == "local vertical")
    }));
    let target_attachments = draft
        .tag
        .root()
        .fields()
        .find(|field| clean_field_key(field.name()) == "attachments")
        .and_then(|field| field.as_block())
        .unwrap();
    assert_eq!(target_attachments.len(), 1);
    assert!(target_attachments.element(0).unwrap().fields().any(|field| {
        clean_field_key(field.name()) == "type"
            && matches!(field.value(), Some(TagFieldData::TagReference(reference)) if reference.group_tag_and_name == Some((u32::from_be_bytes(*b"effe"), "effects\\particles\\spark_attachment".to_owned())))
    }));
    assert!(draft.tag.root().fields().any(|field| {
        clean_field_key(field.name()) == "low res switch distance"
            && matches!(field.value(), Some(TagFieldData::Real(value)) if value == 0.0)
    }));
    assert!(draft.tag.import_info().is_none());
    assert!(draft.tag.asset_depot_storage().is_none());

    fs::remove_dir_all(tags_root).unwrap();
}

#[test]
fn particle_downport_rejects_unmatched_material_reference() {
    let definitions = locate_definitions_root();
    let unique = format!(
        "baboon_particle_downport_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let tags_root = std::env::temp_dir().join(unique);
    fs::create_dir_all(&tags_root).unwrap();
    let mut template = TagFile::new(definitions.join("halo3_mcc/particle.json")).unwrap();
    apply_editing_kit_mcc_header(&mut template, "halo3_mcc").unwrap();
    template.header.version = 42;
    template
        .write_atomic(tags_root.join("template.particle"))
        .unwrap();

    let mut source = TagFile::new(definitions.join("halo4_mcc/particle.json")).unwrap();
    let material_ordinal = source
        .root()
        .fields()
        .enumerate()
        .find(|(_, field)| clean_field_key(field.name()) == "actual material?")
        .map(|(ordinal, _)| ordinal)
        .unwrap();
    let mut root = source.root_mut();
    let mut material_field = root.field_at_mut(material_ordinal).unwrap();
    let mut material = material_field.as_struct_mut().unwrap();
    let shader_ordinal = material
        .as_ref()
        .fields()
        .enumerate()
        .find(|(_, field)| clean_field_key(field.name()) == "material shader")
        .map(|(ordinal, _)| ordinal)
        .unwrap();
    material
        .field_at_mut(shader_ordinal)
        .unwrap()
        .set(TagFieldData::TagReference(TagReferenceData {
            group_tag_and_name: Some((
                u32::from_be_bytes(*b"mats"),
                "materials\\particles\\energy".to_owned(),
            )),
        }))
        .unwrap();

    let draft = analyze_conversion(
        &source,
        "halo4_mcc",
        "halo3_mcc",
        &definitions,
        Some(&tags_root),
    )
    .expect("a down-port reports what it cannot carry rather than refusing");

    // Halo 3 has no `material` group at all, so no implementation could
    // preserve this reference. What matters is that it is named precisely,
    // so the author can rebuild that part with the older render-method
    // system — which is exactly what `docs/tag-conversion-mappings.md`
    // promises a down-port report will do.
    assert!(draft.report.dropped_references > 0);
    assert!(
        draft
            .report
            .issues
            .iter()
            .any(|issue| issue.message.contains("materials\\particles\\energy")),
        "the report has to name the material that needs recreating: {:?}",
        draft.report.issues.iter().map(|i| &i.message).collect::<Vec<_>>(),
    );

    // The other half of that promise: nothing was forced into an unrelated
    // older field to make the reference appear to survive.
    let mut carried = Vec::new();
    collect_reference_values(draft.tag.root(), "", &mut carried);
    assert!(
        !carried
            .iter()
            .any(|value| value.tag_path.contains("particles\\energy")),
        "the material must not be re-pointed at some unrelated Halo 3 field",
    );

    fs::remove_dir_all(tags_root).unwrap();
}

#[test]
fn target_default_count_excludes_layout_and_runtime_storage() {
    assert!(!is_reportable_target_default(TagFieldType::Custom));
    assert!(!is_reportable_target_default(TagFieldType::Pad));
    assert!(!is_reportable_target_default(
        TagFieldType::PageableResource
    ));
    assert!(is_reportable_target_default(TagFieldType::Real));
    assert!(is_reportable_target_default(TagFieldType::Block));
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

#[test]
fn reference_fidelity_rejects_missing_non_empty_reference() {
    let definitions = locate_definitions_root();
    let source_groups = GameTagIndex::load(&definitions, "halo3_mcc").unwrap();
    let target_groups = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let mut source = TagFile::new(definitions.join("halo3_mcc/weapon.json")).unwrap();
    seed_weapon_fields(&mut source);
    let target = TagFile::new(definitions.join("haloreach_mcc/weapon.json")).unwrap();
    let catalog = ConversionMappingCatalog::load().unwrap();
    let mut report = TagConversionReport::default();
    let error = validate_reference_fidelity(
        ReferenceSide { tag: &source, game: "halo3_mcc", groups: &source_groups },
        ReferenceSide { tag: &target, game: "haloreach_mcc", groups: &target_groups },
        "weapon",
        catalog,
        &mut report,
    )
    .unwrap_err();
    assert!(error.contains("objects\\test\\icon"));
}

fn set_struct_reference(
    structure: &mut TagStructMut<'_>,
    key: &str,
    group_tag: u32,
    path: &str,
) {
    let ordinal = field_ordinal_by_key(structure.as_ref(), key).unwrap();
    structure
        .field_at_mut(ordinal)
        .unwrap()
        .set(TagFieldData::TagReference(TagReferenceData {
            group_tag_and_name: Some((group_tag, path.to_owned())),
        }))
        .unwrap();
}

#[test]
fn halo3_melee_hit_references_map_to_unique_reach_block_entries() {
    let definitions = locate_definitions_root();
    let mut source = TagFile::new(definitions.join("halo3_mcc/weapon.json")).unwrap();
    let melee_ordinal = field_ordinal_by_key(source.root(), "melee damage parameters").unwrap();
    let mut root = source.root_mut();
    let mut melee_field = root.field_at_mut(melee_ordinal).unwrap();
    let mut melee = melee_field.as_struct_mut().unwrap();
    let damage_group = u32::from_be_bytes(*b"jpt!");
    for (prefix, damage) in [
        ("1st hit", "objects\\weapons\\damage_effects\\strike_melee"),
        ("2nd hit", "objects\\weapons\\damage_effects\\strike_melee"),
        ("3rd hit", "objects\\weapons\\damage_effects\\smash_melee"),
    ] {
        set_struct_reference(
            &mut melee,
            &format!("{prefix} melee damage"),
            damage_group,
            damage,
        );
        set_struct_reference(
            &mut melee,
            &format!("{prefix} melee response"),
            damage_group,
            "globals\\trigger_melee",
        );
    }

    let draft =
        analyze_conversion(&source, "halo3_mcc", "haloreach_mcc", &definitions, None).unwrap();
    let melee_block = draft
        .tag
        .root()
        .fields()
        .find(|field| clean_field_key(field.name()) == "melee damage parameters")
        .and_then(|field| field.as_block())
        .unwrap();
    assert_eq!(melee_block.len(), 2);
    let mut references = Vec::new();
    collect_reference_values(draft.tag.root(), "", &mut references);
    for path in [
        "objects\\weapons\\damage_effects\\strike_melee",
        "globals\\trigger_melee",
        "objects\\weapons\\damage_effects\\smash_melee",
    ] {
        assert!(
            references
                .iter()
                .any(|reference| reference.tag_path == path)
        );
    }
}

#[test]
fn halo3_effect_looping_sound_maps_into_reach_block() {
    let definitions = locate_definitions_root();
    let mut source = TagFile::new(definitions.join("halo3_mcc/effect.json")).unwrap();
    let mut root = source.root_mut();
    set_struct_reference(
        &mut root,
        "looping sound",
        u32::from_be_bytes(*b"lsnd"),
        "sound\\visual_fx\\fire_large\\fire_large",
    );
    for (key, value) in [("location", 3), ("bind scale to event", 2)] {
        let ordinal = field_ordinal_by_key(root.as_ref(), key).unwrap();
        root.field_at_mut(ordinal)
            .unwrap()
            .set(TagFieldData::CharBlockIndex(value))
            .unwrap();
    }

    let draft =
        analyze_conversion(&source, "halo3_mcc", "haloreach_mcc", &definitions, None).unwrap();
    let looping = field_by_key(draft.tag.root(), "looping sounds")
        .and_then(|field| field.as_block())
        .unwrap();
    assert_eq!(looping.len(), 1);
    let element = looping.element(0).unwrap();
    assert!(matches!(
        field_by_key(element, "looping sound").and_then(|field| field.value()),
        Some(TagFieldData::TagReference(TagReferenceData {
            group_tag_and_name: Some((group, ref path)),
        })) if group == u32::from_be_bytes(*b"lsnd")
            && path == "sound\\visual_fx\\fire_large\\fire_large"
    ));
    assert!(matches!(
        field_by_key(element, "location").and_then(|field| field.value()),
        Some(TagFieldData::ShortBlockIndex(3))
    ));
    assert!(matches!(
        field_by_key(element, "bind scale to event").and_then(|field| field.value()),
        Some(TagFieldData::ShortBlockIndex(2))
    ));
}

#[test]
fn halo3_lens_flare_occlusion_enum_maps_to_reach_scale() {
    let definitions = locate_definitions_root();
    let mut source = TagFile::new(definitions.join("halo3_mcc/lens_flare.json")).unwrap();
    let mut root = source.root_mut();
    let ordinal = field_ordinal_by_key(root.as_ref(), "occlusion inner radius scale").unwrap();
    root.field_at_mut(ordinal)
        .unwrap()
        .set(TagFieldData::ShortEnum {
            value: 3,
            name: Some("1/8".to_owned()),
        })
        .unwrap();

    let draft =
        analyze_conversion(&source, "halo3_mcc", "haloreach_mcc", &definitions, None).unwrap();
    assert!(matches!(
        field_by_key(draft.tag.root(), "occlusion inner radius scale")
            .and_then(|field| field.value()),
        Some(TagFieldData::Real(value)) if value == 0.125
    ));
}

#[test]
fn runtime_sensitive_groups_fail_instead_of_dropping_authored_fields() {
    let definitions = locate_definitions_root();
    let mut source = TagFile::new(definitions.join("halo3_mcc/light.json")).unwrap();
    let mut root = source.root_mut();
    let ordinal = field_ordinal_by_key(root.as_ref(), "percent spherical").unwrap();
    root.field_at_mut(ordinal)
        .unwrap()
        .set(TagFieldData::Real(0.75))
        .unwrap();

    let error = analyze_conversion(&source, "halo3_mcc", "haloreach_mcc", &definitions, None)
        .err()
        .unwrap();
    assert!(error.contains("light conversion would lose 1 meaningful"));
    assert!(error.contains("percent spherical"));
}

#[test]
fn halo3_player_response_generates_reach_companion_tags() {
    let definitions = locate_definitions_root();
    let mut source = TagFile::new(definitions.join("halo3_mcc/damage_effect.json")).unwrap();
    let responses_ordinal = field_ordinal_by_key(source.root(), "player responses").unwrap();
    let mut root = source.root_mut();
    let mut responses_field = root.field_at_mut(responses_ordinal).unwrap();
    let mut responses = responses_field.as_block_mut().unwrap();
    let response_index = responses.add_element();
    let response = responses.element_mut(response_index).unwrap();
    crate::api::default_new_element_fields(response);
    let mut response = responses.element_mut(response_index).unwrap();
    let response_type = field_ordinal_by_key(response.as_ref(), "response type").unwrap();
    response
        .field_at_mut(response_type)
        .unwrap()
        .set(TagFieldData::ShortEnum {
            value: 1,
            name: Some("unshielded".to_owned()),
        })
        .unwrap();
    let rumble_ordinal = field_ordinal_by_key(response.as_ref(), "rumble").unwrap();
    let mut rumble_field = response.field_at_mut(rumble_ordinal).unwrap();
    let mut rumble = rumble_field.as_struct_mut().unwrap();
    let low_ordinal = field_ordinal_by_key(rumble.as_ref(), "low frequency rumble").unwrap();
    let mut low_field = rumble.field_at_mut(low_ordinal).unwrap();
    let mut low = low_field.as_struct_mut().unwrap();
    let duration = field_ordinal_by_key(low.as_ref(), "duration").unwrap();
    low.field_at_mut(duration)
        .unwrap()
        .set(TagFieldData::Real(0.4))
        .unwrap();

    let mut draft =
        analyze_conversion(&source, "halo3_mcc", "haloreach_mcc", &definitions, None).unwrap();
    assert_eq!(draft.companion_tags.len(), 2);
    assert!(
        draft
            .companion_tags
            .iter()
            .any(|companion| companion.group_name == "damage_response_definition")
    );
    assert!(
        draft
            .companion_tags
            .iter()
            .any(|companion| companion.group_name == "rumble")
    );

    let tags_root = std::env::temp_dir().join(format!(
        "baboon_response_companions_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(tags_root.join("objects/test")).unwrap();
    let output = tags_root.join("objects/test/impact.damage_effect");
    let companion_outputs = prepare_companion_outputs(
        &mut draft,
        &output,
        &tags_root,
        &definitions.join("haloreach_mcc/tag_dependency_list.json"),
    )
    .unwrap();
    assert_eq!(companion_outputs.len(), 2);
    assert!(companion_outputs.iter().any(|path| {
        path.file_name()
            .is_some_and(|name| name == "impact__damage_response.damage_response_definition")
    }));
    let (_, response_path) = reference_by_key(draft.tag.root(), "damage response").unwrap();
    assert_eq!(response_path, "objects\\test\\impact__damage_response");
    fs::remove_dir_all(tags_root).unwrap();
}

#[test]
fn native_reach_contrail_fixed_arrays_open_without_panicking() {
    let Some(reach) = kit_tags("BLAM_TEST_HREK", "HREK") else { return };
    let path = &reach.join("cinematics/020lb_halsey/fx/010/mac_projectile.contrail_system");
    if !path.is_file() {
        return;
    }
    let result = std::panic::catch_unwind(|| TagFile::read(path));
    assert!(result.is_ok(), "native Reach contrail read panicked");
    assert!(
        result.unwrap().is_ok(),
        "native Reach contrail is unreadable"
    );
}

/// A conversion starts from the layout revision the definition declares.
///
/// A kit ships one group at several layout revisions — every tag embeds the
/// `blay` it was authored against — and the template index is sorted by
/// path, so "first acceptable" means "whichever sorts first". On one H4EK
/// that is everything under `2011\`; a kit without that folder, or holding a
/// tag sorting before it (including one a previous import wrote), starts
/// from a different layout. That is how the same editor converting the same
/// tag produced a file that opened on one machine and not another.
///
/// The declared revision is the right one to hold out for because it is the
/// schema the conversion maps fields *with*. Measured on one Reach effect
/// into Halo 4: the 96-byte revision carried 1,758 values, the 104-byte one
/// — which is what `halo4_mcc/effect.json` declares — carried 2,084.
///
/// Self-skips without the kits.
#[test]
fn a_conversion_starts_from_the_layout_revision_the_definition_declares() {
    let (Some(reach), Some(h4)) = (
        kit_tags("BLAM_TEST_HREK", "HREK"),
        kit_tags("BLAM_TEST_H4EK", "H4EK"),
    ) else {
        eprintln!("skipping: needs HREK and H4EK");
        return;
    };
    let definitions = locate_definitions_root();
    let groups = GameTagIndex::load(&definitions, "halo4_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&h4, &groups);
    // Counts the groups where the kit actually offered a wrong revision to
    // reject. Without one of those the assertions below hold vacuously.
    let mut discriminated = 0usize;

    // `particle` only. Every other fx group now builds from Halo 4's own
    // definitions and never consults the kit, so there is no revision to
    // choose between - which is the point of the change, not a gap here.
    for (group, fourcc) in [("particle", "prt3")] {
        let group_tag = crate::parse_group_tag(fourcc).expect("a group tag");
        let schema = definitions.join("halo4_mcc").join(format!("{group}.json"));
        let declared =
            declared_root_size(&schema)
                .unwrap_or_else(|| panic!("halo4_mcc declares a root size for {group}"));
        let offered: HashSet<usize> = templates
            .by_group
            .get(&group_tag)
            .into_iter()
            .flatten()
            .take(NATIVE_TEMPLATE_SCAN_LIMIT)
            .filter_map(|path| TagFile::read(path).ok())
            .filter(|tag| accepts_native_header(&tag.header, "halo4_mcc"))
            .map(|tag| tag.root().definition().size())
            .collect();
        if offered.is_empty() {
            eprintln!("skipping {group}: H4EK offers no acceptable template");
            continue;
        }
        if offered.len() > 1 {
            discriminated += 1;
        }

        let Some(source_path) = tags_with_extension(&reach, group).into_iter().find(|path| {
            read_tag_for_conversion(path, Some("haloreach_mcc"), Some(&definitions), group_tag)
                .is_ok()
        }) else {
            eprintln!("skipping {group}: HREK ships none");
            continue;
        };
        let source = read_tag_for_conversion(
            &source_path,
            Some("haloreach_mcc"),
            Some(&definitions),
            group_tag,
        )
        .unwrap();
        let draft = analyze_conversion_with_templates(
            &source,
            "haloreach_mcc",
            "halo4_mcc",
            &definitions,
            Some(&templates),
        )
        .unwrap_or_else(|error| panic!("{}: {error}", source_path.display()));
        let picked = draft
            .native_layout_template
            .unwrap_or_else(|| panic!("{group}: no native template was used"));
        let size = TagFile::read(&picked).unwrap().root().definition().size();
        assert_eq!(
            size,
            declared,
            "{group}: started from {} (root {size}) when the definition declares {declared}; \
             the kit offered {offered:?}",
            picked.display()
        );
    }
    if discriminated == 0 {
        eprintln!("skipping: no group offered more than one revision to choose between");
    }
}

/// A template of the wrong revision still beats no template.
///
/// Holding out for the declared revision must not turn "started from an
/// older kit tag" into "built the layout from the schema" — that fallback is
/// a layout no kit ever authored, and it is the one the editor labels
/// unverified.
///
/// Self-skips without the kits.
#[test]
fn a_kit_with_only_the_wrong_revision_still_supplies_a_template() {
    let (Some(reach), Some(h4)) = (
        kit_tags("BLAM_TEST_HREK", "HREK"),
        kit_tags("BLAM_TEST_H4EK", "H4EK"),
    ) else {
        eprintln!("skipping: needs HREK and H4EK");
        return;
    };
    let definitions = locate_definitions_root();
    let groups = GameTagIndex::load(&definitions, "halo4_mcc").unwrap();
    let group_tag = crate::parse_group_tag("prt3").expect("prt3 is a group tag");
    let declared = declared_root_size(&definitions.join("halo4_mcc/particle.json")).unwrap();

    let Some(wrong) = tags_with_extension(&h4, "particle").into_iter().find(|path| {
        TagFile::read(path).is_ok_and(|tag| {
            accepts_native_header(&tag.header, "halo4_mcc")
                && tag.root().definition().size() != declared
        })
    }) else {
        eprintln!("skipping: H4EK ships only the declared revision");
        return;
    };

    // A kit holding exactly one effect, of the wrong revision.
    let scratch = std::env::temp_dir().join(format!(
        "blam_wrong_revision_particle_{}_{}",
        std::process::id(),
        group_tag
    ));
    let _ = fs::remove_dir_all(&scratch);
    fs::create_dir_all(&scratch).unwrap();
    fs::copy(&wrong, scratch.join(wrong.file_name().unwrap())).unwrap();
    let templates = NativeTemplateIndex::build(&scratch, &groups);

    let source_path = tags_with_extension(&reach, "particle")
        .into_iter()
        .find(|path| {
            read_tag_for_conversion(path, Some("haloreach_mcc"), Some(&definitions), group_tag)
                .is_ok()
        })
        .expect("HREK ships a particle");
    let source = read_tag_for_conversion(
        &source_path,
        Some("haloreach_mcc"),
        Some(&definitions),
        group_tag,
    )
    .unwrap();
    let draft = analyze_conversion_with_templates(
        &source,
        "haloreach_mcc",
        "halo4_mcc",
        &definitions,
        Some(&templates),
    )
    .unwrap_or_else(|error| panic!("{}: {error}", source_path.display()));
    assert!(
        draft.native_layout_template.is_some(),
        "the only template on offer was rejected for its revision"
    );
    let _ = fs::remove_dir_all(scratch);
}

#[test]
fn h3_contrail_uses_native_reach_layout_when_kits_are_available() {
    let (Some(h3), Some(reach)) = (kit_tags("BLAM_TEST_H3EK", "H3EK"), kit_tags("BLAM_TEST_HREK", "HREK"))
    else {
        return;
    };
    let source_path = &h3.join("fx/cinematics/010la_jungle_intro/01/hatch.contrail_system");
    let target_root = reach.as_path();
    if !source_path.is_file() {
        return;
    }
    let definitions = locate_definitions_root();
    let source = TagFile::read(source_path).unwrap();
    let draft = analyze_conversion(
        &source,
        "halo3_mcc",
        "haloreach_mcc",
        &definitions,
        Some(target_root),
    )
    .unwrap();
    assert!(draft.native_layout_template.is_some());
    let bytes = draft.tag.write_to_bytes().unwrap();
    TagFile::read_from_bytes(&bytes).unwrap();
}

/// Campaign Evolved pairs only with Halo Reach, and says so rather than
/// quietly offering a conversion nobody reviewed.
#[test]
fn campaign_evolved_converts_only_with_reach() {
    assert!(conversion_pair_supported("haloreach_mcc", CAMPAIGN_EVOLVED_GAME));
    assert!(conversion_pair_supported(CAMPAIGN_EVOLVED_GAME, "haloreach_mcc"));
    for other in ["halo3_mcc", "halo3odst_mcc", "halo4_mcc", "halo2amp_mcc"] {
        assert!(
            !conversion_pair_supported(other, CAMPAIGN_EVOLVED_GAME),
            "{other} must not convert straight into Campaign Evolved",
        );
        assert!(!conversion_pair_supported(CAMPAIGN_EVOLVED_GAME, other));
    }
    assert!(!conversion_pair_supported(CAMPAIGN_EVOLVED_GAME, CAMPAIGN_EVOLVED_GAME));

    // The refusal has to say what to do instead, or it is a dead end.
    let message = unsupported_pair_message("halo3_mcc", CAMPAIGN_EVOLVED_GAME);
    assert!(message.contains("haloreach_mcc"), "{message}");
    // The second hop ends at the target, not back at the source.
    assert!(message.ends_with("then to Campaign Evolved."), "{message}");
    let message = unsupported_pair_message(CAMPAIGN_EVOLVED_GAME, "halo3_mcc");
    assert!(message.ends_with("then to halo3_mcc."), "{message}");

    // The five MCC profiles are untouched.
    assert!(conversion_pair_supported("halo3_mcc", "haloreach_mcc"));
    assert!(conversion_pair_supported("halo4_mcc", "halo2amp_mcc"));
}

/// A Halo Reach animation graph converts into Campaign Evolved.
///
/// This is the whole point of the exercise, and it used to fail twice over:
/// Campaign Evolved was not a conversion target at all, and the safety
/// check refused any tag carrying a pageable resource — which every
/// animation graph does, because its payload *is* one.
///
/// Built from the schemas rather than from a kit, so it runs on CI. That
/// means null resources; the engine's `resource_copy_tests` cover a
/// populated one crossing byte-for-byte, and the fixture test below covers
/// a real file when HREK is installed.
#[test]
fn a_reach_animation_graph_converts_into_campaign_evolved() {
    let definitions = locate_definitions_root();
    let source = TagFile::new(
        definitions.join("haloreach_mcc/model_animation_graph.json"),
    )
    .expect("build a Reach animation graph from its schema");

    let draft = analyze_conversion(
        &source,
        "haloreach_mcc",
        CAMPAIGN_EVOLVED_GAME,
        &definitions,
        None,
    )
    .expect("a Reach animation graph must convert into Campaign Evolved");

    // The target's layout won, not the source's — that is the safety
    // argument, and the four structs that changed size are where it shows.
    let root = draft.tag.root();
    let pool = root
        .field_path("definitions/animations")
        .and_then(|field| field.as_block())
        .expect("the converted graph declares an animation pool")
        .definition()
        .struct_definition();
    let shared = pool
        .fields()
        .find(|field| field.name() == "shared animation data")
        .and_then(|field| field.as_block())
        .expect("each pool entry holds shared animation data")
        .struct_definition();
    assert_eq!(shared.name(), "shared_model_animation_block");
    assert_eq!(
        shared.size(),
        200,
        "Campaign Evolved's 200-byte element, not Reach's 212-byte one",
    );

    // The stamp belongs to the destination.
    assert_eq!(
        (
            draft.tag.header.build_version,
            draft.tag.header.build_number,
            draft.tag.header.version,
        ),
        CAMPAIGN_EVOLVED_GENERATION,
    );

    // And it round-trips.
    let bytes = draft.tag.write_to_bytes().expect("serialize the converted graph");
    TagFile::read_from_bytes(&bytes).expect("read the converted graph back");
}

/// The reviewed drops are what let the graph through, so an unreviewed loss
/// must still stop it. Removing one from the catalog has to bring the
/// refusal back — otherwise the fail-closed rule has quietly stopped
/// guarding anything.
#[test]
fn an_uncatalogued_animation_graph_loss_still_refuses() {
    let catalog = ConversionMappingCatalog::load().unwrap();
    // The paths the converter actually reports, indices and all.
    for field in [
        "definitions/skeleton nodes[0]/node joint flags",
        "definitions/skeleton nodes[7]/additional flags",
        "definitions/animations[0]/shared animation data[0]/facial wrinkle events[0]/region",
    ] {
        assert!(
            catalog
                .accepted_drop_reason(
                    "model_animation_graph",
                    "haloreach_mcc",
                    CAMPAIGN_EVOLVED_GAME,
                    field,
                )
                .is_some(),
            "{field} must be a reviewed drop, or every Reach graph refuses",
        );
    }
    // A field nobody reviewed is not accepted just because it is in the
    // same group.
    assert!(
        catalog
            .accepted_drop_reason(
                "model_animation_graph",
                "haloreach_mcc",
                CAMPAIGN_EVOLVED_GAME,
                "definitions/some field nobody reviewed",
            )
            .is_none(),
    );

    // And through the refusal itself: a reviewed loss lets the graph
    // through, and the same loss with its rule taken out refuses it.
    let reviewed = "definitions/skeleton nodes[0]/node joint flags";
    let verdict = |catalog: &ConversionMappingCatalog| {
        let mut verdict = None;
        with_bare_context_and_catalog(
            "model_animation_graph",
            "haloreach_mcc",
            CAMPAIGN_EVOLVED_GAME,
            catalog,
            |context| {
                context.report.issues.push(ConversionIssue {
                    kind: ConversionIssueKind::Unsupported,
                    path: reviewed.to_owned(),
                    message: "no field for it".to_owned(),
                });
                verdict = Some(validate_critical_runtime_safety(context, LossPolicy::FailClosed));
            },
        );
        verdict.expect("the body ran")
    };
    assert_eq!(verdict(catalog), Ok(Vec::new()), "the reviewed drop lets the graph through");
    let mut without = ConversionMappingCatalog::parse().unwrap();
    without.accepted_field_drops.retain(|rule| {
        !(rule.group == "model_animation_graph"
            && rule.source_path == "definitions/skeleton nodes/node joint flags")
    });
    let Err(refusal) = verdict(&without) else {
        panic!("removing the reviewed drop must bring the refusal back");
    };
    assert!(refusal.contains("would lose"), "{refusal}");
}

/// A rule that drops a container drops what is inside it.
///
/// Campaign Evolved has no `facial wrinkle events` block, so it has none of
/// the fields within one either — but the converter reports those children
/// individually, one per element. 85 of HREK's cinematic head graphs
/// refused on `.../facial wrinkle events[0]/wrinkle name` while the rule
/// named the block itself.
#[test]
fn a_dropped_container_covers_the_fields_inside_it() {
    let catalog = ConversionMappingCatalog::load().unwrap();
    let reason = |path: &str| {
        catalog.accepted_drop_reason(
            "model_animation_graph",
            "haloreach_mcc",
            CAMPAIGN_EVOLVED_GAME,
            path,
        )
    };

    // The block itself, and the children the converter actually reports.
    for path in [
        "definitions/animations[0]/shared animation data[0]/facial wrinkle events",
        "definitions/animations[0]/shared animation data[0]/facial wrinkle events[0]/wrinkle name",
        "definitions/animations[12]/shared animation data[0]/facial wrinkle events[3]/region",
    ] {
        assert!(reason(path).is_some(), "`{path}` should be covered");
    }

    // Ancestry, not string prefix: a differently-named sibling is not
    // covered just because it starts the same way.
    assert!(reason("definitions/animations[0]/shared animation data[0]/facial wrinkle eventsX").is_none());
    // And an unrelated field in the same struct is still a real loss.
    assert!(reason("definitions/animations[0]/shared animation data[0]/some other field").is_none());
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

/// What Halo 2 actually stores in a version-0 `mapping_function`.
///
/// H2's `mapping_function` is versioned: v0 spells a curve out as explicit
/// fields (`Function Type`, `Flags`, four colours, a `Values` block of reals)
/// while v1 holds the serialized blob. Halo 3 has only the blob, so a v0 curve
/// has to be *synthesized* rather than copied — and whether that is safe
/// depends on whether the flat `Values` list can be turned into the right
/// per-type compact structure. Measures the distribution before anything is
/// written, because a plausible-but-wrong curve silently changes how a
/// particle looks and is worse than an unset one.
#[test]
#[ignore = "diagnostic; needs the editing kits"]
fn report_halo2_v0_mapping_function_shapes() {
    let Some(h2) = kit_tags("BLAM_TEST_H2EK", "H2EK") else {
        eprintln!("skipping: no H2EK");
        return;
    };
    let definitions = locate_definitions_root();
    let index = GameTagIndex::load(&definitions, "halo2_mcc").unwrap();
    let by_ext = chain_sweep::extension_to_group_tag(&index);
    // `(function type, value count)` -> how many mappings look like that.
    let mut shapes: HashMap<(i128, usize), usize> = HashMap::new();
    let mut blobs = 0usize;
    let mut explicit = 0usize;
    for group in ["particle", "effect", "contrail", "light_volume", "decal"] {
        let Some(&group_tag) = by_ext.get(group) else {
            continue;
        };
        for path in tags_with_extension(&h2, group).iter().take(300) {
            let Ok(tag) = read_tag_for_conversion(
                path,
                Some("halo2_mcc"),
                Some(definitions.as_path()),
                group_tag,
            ) else {
                continue;
            };
            walk_v0_mappings(tag.root(), &mut shapes, &mut blobs, &mut explicit);
        }
    }
    eprintln!("blob-form mappings: {blobs}; explicit v0 mappings: {explicit}");
    let mut shapes: Vec<_> = shapes.into_iter().collect();
    shapes.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
    for ((function_type, values), count) in shapes.iter().take(20) {
        let name = match function_type {
            0 => "Identity",
            1 => "Constant",
            2 => "Transition",
            3 => "Periodic",
            4 => "Linear",
            5 => "LinearKey",
            6 => "MultiLinearKey",
            7 => "Spline",
            8 => "MultiSpline",
            9 => "Exponent",
            10 => "Spline2",
            _ => "?",
        };
        eprintln!("   type {function_type} ({name:14}) with {values:2} values: x{count}");
    }
}

fn walk_v0_mappings(
    value: TagStruct<'_>,
    shapes: &mut HashMap<(i128, usize), usize>,
    blobs: &mut usize,
    explicit: &mut usize,
) {
    // A v0 mapping is recognisable by having `function type` as a field at all;
    // the blob form has only `data`.
    // Require *both* halves of the v0 shape. Matching on `function type` alone
    // picked up unrelated fields of that name elsewhere in the tag and
    // reported impossible types like 40 and 24.
    if let Some(function_type) = field_by_key(value, "function type")
        .and_then(|field| field.value())
        .and_then(|v| v.integer())
        && let Some(values) = field_by_key(value, "values").and_then(|field| field.as_block())
    {
        *explicit += 1;
        *shapes.entry((function_type, values.len())).or_default() += 1;
    }
    for field in value.fields() {
        if field.is_function_data() {
            *blobs += 1;
        }
        if clean_field_key(field.name()) == "data"
            && let Some(block) = field.as_block()
            && block.definition().struct_definition().size() == 1
        {
            *blobs += 1;
            continue;
        }
        if let Some(child) = field.as_struct() {
            walk_v0_mappings(child, shapes, blobs, explicit);
        }
        if let Some(block) = field.as_block() {
            for element in block.iter() {
                walk_v0_mappings(element, shapes, blobs, explicit);
            }
        }
        if let Some(array) = field.as_array() {
            for element in array.iter() {
                walk_v0_mappings(element, shapes, blobs, explicit);
            }
        }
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

/// Run a real Halo 3 biped into Reach with `BLAM_DEBUG_FIELD` set, so the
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
        kit_tags("BLAM_TEST_H3EK", "H3EK"),
        kit_tags("BLAM_TEST_HREK", "HREK"),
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
        match analyze_conversion_with_templates(
            &source,
            "halo3_mcc",
            "haloreach_mcc",
            &definitions,
            Some(&templates),
        ) {
            Ok(draft) => {
                for issue in &draft.report.issues {
                    if issue.path.contains("ground fitting") || issue.path.contains("root offset")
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

    let draft = analyze_conversion_with_templates(
        &source,
        "halo3_mcc",
        "haloreach_mcc",
        &definitions,
        None,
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

/// A short Reach render method is padded to what Halo 4's rmdf requires.
///
/// Reported as `smoke_fiery_large.particle` converting but not opening in
/// Halo 4's mod tools. A render method's `options` block holds one entry per
/// category of the `render_method_definition` it points at, so its length is
/// dictated by the destination, not by the source. Reach tolerates a short
/// one — 30 of 400 shipped Reach particles carry 9 where their own rmdf
/// declares 10 — and Halo 4 does not: all 900 shipped Halo 4 particles carry
/// exactly 10. A faithful copy of one of those 30 is therefore a tag Halo 4
/// cannot open.
///
/// The premise is asserted, not assumed: the source must be short. A kit
/// that ships no short particle gets one made from a full particle with its
/// last option dropped, so the test never passes on a tag that needed no
/// padding.
///
/// Self-skips without the kits.
#[test]
fn a_short_reach_render_method_is_padded_for_halo_4() {
    let (Some(reach), Some(h4)) = (
        kit_tags("BLAM_TEST_HREK", "HREK"),
        kit_tags("BLAM_TEST_H4EK", "H4EK"),
    ) else {
        eprintln!("skipping: needs HREK and H4EK");
        return;
    };
    let definitions = locate_definitions_root();
    let group_tag = u32::from_be_bytes(*b"prt3");
    let options_of = |tag: &TagFile| -> Option<usize> {
        tag.root()
            .fields()
            .find_map(|field| field.as_struct().filter(|v| is_render_method_struct(*v)))
            .and_then(|value| {
                value
                    .fields()
                    .find(|field| clean_field_key(field.name()) == "options")
                    .and_then(|field| field.as_block())
                    .map(|block| block.len())
            })
    };

    let groups = GameTagIndex::load(&definitions, "halo4_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&h4, &groups);
    // What Halo 4 requires, taken from its own shipped tags rather than
    // hard-coded: the number is a property of the kit's rmdf.
    let required = tags_with_extension(&h4, "particle")
        .into_iter()
        .take(20)
        .find_map(|path| TagFile::read(&path).ok().and_then(|tag| options_of(&tag)));
    let Some(required) = required else {
        eprintln!("skipping: no readable H4EK particle");
        return;
    };

    let short = tags_with_extension(&reach, "particle")
        .into_iter()
        .take(400)
        .find_map(|path| {
            let tag =
                read_tag_for_conversion(&path, Some("haloreach_mcc"), Some(&definitions), group_tag)
                    .ok()?;
            options_of(&tag)
                .filter(|count| *count < required)
                .map(|count| (path, tag, count))
        });
    // A kit that ships no short particle (one HREK install carries 10 in
    // all 1,160) is not a reason to skip: drop the last option from a full
    // one, which is the shape the report was about, so the padding is
    // still exercised.
    let (path, source, source_options) = short.unwrap_or_else(|| {
        let path = tags_with_extension(&reach, "particle")
            .into_iter()
            .next()
            .expect("HREK has a particle");
        let mut tag =
            read_tag_for_conversion(&path, Some("haloreach_mcc"), Some(&definitions), group_tag)
                .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        let (method_name, options_name) = {
            let root = tag.root();
            let method = root
                .fields()
                .find(|field| field.as_struct().is_some_and(is_render_method_struct))
                .expect("a Reach particle holds a render method");
            let options = method
                .as_struct()
                .and_then(|value| value.fields().find(|field| clean_field_key(field.name()) == "options"))
                .expect("a render method has options");
            (method.name().to_owned(), options.name().to_owned())
        };
        {
            let mut root = tag.root_mut();
            let mut method_field = root.field_mut(&method_name).expect("render method field");
            let mut method = method_field.as_struct_mut().expect("render method struct");
            let mut options_field = method.field_mut(&options_name).expect("options field");
            let mut options = options_field.as_block_mut().expect("options block");
            assert_eq!(options.len(), required, "the premise: a full particle to shorten");
            options.delete_element(required - 1).expect("drop the last option");
        }
        let count = options_of(&tag).expect("options after the cut");
        (path, tag, count)
    });
    assert!(source_options < required, "the source must be short of {required}");

    let draft = analyze_conversion_with_templates(
        &source,
        "haloreach_mcc",
        "halo4_mcc",
        &definitions,
        Some(&templates),
    )
    .unwrap_or_else(|error| panic!("{}: {error}", path.display()));

    assert_eq!(
        options_of(&draft.tag),
        Some(required),
        "{}: {source_options} options in, and Halo 4 needs {required}",
        path.display()
    );
    // Padding silently would hide that the source had no opinion about those
    // slots, which is the thing an author needs to know.
    assert!(
        draft
            .report
            .issues
            .iter()
            .any(|issue| issue.message.contains("render-method options")),
        "{}: the padding should be reported",
        path.display()
    );
    // And a source that was already the right length is left alone.
    let full = tags_with_extension(&reach, "particle")
        .into_iter()
        .take(400)
        .find_map(|path| {
            let tag =
                read_tag_for_conversion(&path, Some("haloreach_mcc"), Some(&definitions), group_tag)
                    .ok()?;
            options_of(&tag).filter(|count| *count == required).map(|_| tag)
        });
    if let Some(full) = full {
        let draft = analyze_conversion_with_templates(
            &full,
            "haloreach_mcc",
            "halo4_mcc",
            &definitions,
            Some(&templates),
        )
        .unwrap();
        assert_eq!(options_of(&draft.tag), Some(required));
        assert!(
            !draft
                .report
                .issues
                .iter()
                .any(|issue| issue.message.contains("render-method options")),
            "a full-length source needs no padding and should not be reported as padded"
        );
    }
    eprintln!(
        "{}: {source_options} -> {required} render-method options",
        path.display()
    );
}

/// A particle converted into Halo 4 arrives with a material to draw with.
///
/// Halo 4 puts a `material` beside the render method and Reach has no such
/// thing, so the reference lands null. That opens — 7 of 900 shipped Halo 4
/// particles are the same — but the particle has no material, so the default
/// is a starting point the author can redirect, and it is reported as one.
///
/// Also checks the pieces that make the default *safe*: it is only applied
/// where the conversion left nothing, and it names a tag the kit ships.
///
/// Self-skips without the kits.
#[test]
fn a_particle_converted_into_halo_4_gets_a_default_material() {
    let (Some(reach), Some(h4)) = (
        kit_tags("BLAM_TEST_HREK", "HREK"),
        kit_tags("BLAM_TEST_H4EK", "H4EK"),
    ) else {
        eprintln!("skipping: needs HREK and H4EK");
        return;
    };
    let definitions = locate_definitions_root();
    let group_tag = u32::from_be_bytes(*b"prt3");
    let material_shader = |tag: &TagFile| -> Option<(u32, String)> {
        tag.root()
            .fields()
            .find_map(|field| field.as_struct().filter(|v| is_material_struct(*v)))
            .and_then(|value| {
                value
                    .fields()
                    .find(|inner| clean_field_key(inner.name()) == "material shader")
                    .and_then(|inner| match inner.value() {
                        Some(TagFieldData::TagReference(reference)) => {
                            reference.group_tag_and_name
                        }
                        _ => None,
                    })
            })
    };

    let Some(source_path) = tags_with_extension(&reach, "particle").into_iter().next() else {
        eprintln!("skipping: HREK ships no particle");
        return;
    };
    // An installed-but-empty kit is a real state - a user clearing theirs to
    // test an empty-kit import - and it is not this test's subject.
    if !h4
        .join("shaders/material_shaders/fx/particle_base.material_shader")
        .is_file()
    {
        eprintln!("skipping: H4EK ships no material shaders");
        return;
    }
    let source =
        read_tag_for_conversion(&source_path, Some("haloreach_mcc"), Some(&definitions), group_tag)
            .unwrap();
    // The premise: Reach has nothing of the sort to carry.
    assert!(
        material_shader(&source).is_none(),
        "{}: Reach is not expected to declare a material",
        source_path.display()
    );

    let groups = GameTagIndex::load(&definitions, "halo4_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&h4, &groups);
    let draft = analyze_conversion_with_templates(
        &source,
        "haloreach_mcc",
        "halo4_mcc",
        &definitions,
        Some(&templates),
    )
    .unwrap_or_else(|error| panic!("{}: {error}", source_path.display()));

    let (group, path) = material_shader(&draft.tag)
        .unwrap_or_else(|| panic!("{}: no material shader", source_path.display()));
    assert_eq!(format_group_tag(group), "mats");
    assert_eq!(path, r"shaders\material_shaders\fx\particle_base");
    // A default that names a tag the kit does not ship is worse than none.
    // Checked against the path the converter wrote, not the one the skip
    // guard above already proved exists.
    let written = h4.join(format!("{}.material_shader", path.replace('\\', "/")));
    assert!(written.is_file(), "the default names a tag H4EK does not ship: {}", written.display());
    assert!(
        draft
            .report
            .issues
            .iter()
            .any(|issue| issue.message.contains("particle_base")),
        "the default should be reported as a starting point"
    );

    // Untouched where the source already answered: converting a Halo 4
    // particle to H2A must keep its own material rather than overwrite it.
    let Some(h4_source) = tags_with_extension(&h4, "particle").into_iter().find_map(|path| {
        let tag = TagFile::read(&path).ok()?;
        let (_, name) = material_shader(&tag)?;
        (!name.is_empty() && !name.contains("particle_base")).then_some((path, tag, name))
    }) else {
        eprintln!("note: no H4EK particle with a non-default material to check against");
        return;
    };
    let (h4_path, h4_tag, original) = h4_source;
    if let Some(h2a) = kit_tags("BLAM_TEST_H2AMPEK", "H2AMPEK") {
        let groups = GameTagIndex::load(&definitions, "halo2amp_mcc").unwrap();
        let templates = NativeTemplateIndex::build(&h2a, &groups);
        let draft = analyze_conversion_with_templates(
            &h4_tag,
            "halo4_mcc",
            "halo2amp_mcc",
            &definitions,
            Some(&templates),
        )
        .unwrap_or_else(|error| panic!("{}: {error}", h4_path.display()));
        assert_eq!(
            material_shader(&draft.tag).map(|(_, name)| name),
            Some(original),
            "{}: a source that supplied a material must keep it",
            h4_path.display()
        );
    }
}

/// Naming a converted file agrees with what the converter produces.
///
/// A caller that has to name the output *before* converting — a folder run
/// planning where every tag lands, so it can spot two sources colliding on
/// one destination — cannot ask the draft. It gets the same answer here, and
/// this pins the three shapes that answer differs in:
/// a plain same-name group, a rename the target does not declare, and a
/// rename the target *does* still declare and never uses.
#[test]
fn the_group_a_converted_tag_lands_in_is_answerable_before_converting() {
    let definitions = locate_definitions_root();
    let landing = |group: &str, source: &str, target: &str| {
        converted_group(group, source, target, &definitions)
            .unwrap()
            .map(|(_, name)| name)
    };

    // Unchanged classes stay put, which is most of every folder.
    assert_eq!(
        landing("weapon", "halo3_mcc", "haloreach_mcc").as_deref(),
        Some("weapon")
    );
    // Renamed, and Halo 4 does not declare the old name — resolving by
    // canonical name refuses this outright.
    assert_eq!(
        landing("contrail_system", "haloreach_mcc", "halo4_mcc").as_deref(),
        Some("tracer_system")
    );
    // Renamed, and Halo 4 *does* declare the old name. This is the quiet one:
    // canonical name resolution succeeds and gives an answer that contradicts
    // the tag the converter builds.
    assert_eq!(
        landing("shader", "haloreach_mcc", "halo4_mcc").as_deref(),
        Some("material")
    );
    // Two renames, one per generation, so the answer only exists along the
    // route the converter would take.
    assert_eq!(
        landing("contrail", "halo2_mcc", "halo4_mcc").as_deref(),
        Some("tracer_system")
    );
    // A class the target genuinely does not have stays unanswered rather than
    // being routed into something that merely sounds close.
    assert_eq!(landing("bitmap", "haloreach_mcc", "haloce_evolved"), None);
}

/// The material gets the inputs the render method came with.
///
/// Halo 4 keeps two parameter blocks side by side and fills both in shipped
/// content — 3,429 of H4EK's 3,916 particles populate the material one — but
/// only the material block feeds the material shader the tag draws with. A
/// conversion used to fill the render method's block faithfully and leave
/// the material's empty, so a ported particle named `particle_base` and gave
/// it nothing: the texture sat in the deprecated half while the half that
/// draws fell back to the shader's defaults.
///
/// Asserts the texture specifically, not just a count, because carrying the
/// scalars and dropping the bitmap would look like success and render
/// nothing.
///
/// Self-skips without the kits.
#[test]
fn a_ported_particle_gives_its_material_the_texture_it_came_with() {
    let (Some(reach), Some(h4)) = (
        kit_tags("BLAM_TEST_HREK", "HREK"),
        kit_tags("BLAM_TEST_H4EK", "H4EK"),
    ) else {
        eprintln!("skipping: needs HREK and H4EK");
        return;
    };
    let definitions = locate_definitions_root();
    let group_tag = crate::parse_group_tag("prt3").expect("prt3 is a group tag");
    let groups = GameTagIndex::load(&definitions, "halo4_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&h4, &groups);

    // The bitmap a parameter block carries, keyed by parameter name.
    let bitmaps = |tag: &TagFile, slot: &str, block: &str| -> HashMap<String, String> {
        tag.root()
            .fields()
            .find(|field| clean_field_key(field.name()) == slot)
            .and_then(|field| field.as_struct())
            .map(|value| parameter_elements(value, block))
            .unwrap_or_default()
            .into_iter()
            .filter_map(|(name, fields)| {
                fields.into_iter().find_map(|(key, data)| match data {
                    TagFieldData::TagReference(reference) if key == "bitmap" => reference
                        .group_tag_and_name
                        .map(|(_, path)| (name.clone(), path)),
                    _ => None,
                })
            })
            .filter(|(_, path)| !path.is_empty())
            .collect()
    };

    let mut checked = 0usize;
    // Samples whose premise held but which the converter refused. A
    // refusal is the code under test failing, so it is kept, not skipped.
    let mut refused = Vec::new();
    for path in tags_with_extension(&reach, "particle").into_iter().take(60) {
        let Ok(source) =
            read_tag_for_conversion(&path, Some("haloreach_mcc"), Some(&definitions), group_tag)
        else {
            continue;
        };
        // The premise: the source names a base map on the render method.
        let Some(texture) = bitmaps(&source, "actual shader?", "parameters")
            .into_iter()
            .find(|(name, _)| squashed_parameter_name(name) == "basemap")
            .map(|(_, path)| path)
        else {
            continue;
        };
        let draft = match analyze_conversion_with_templates(
            &source,
            "haloreach_mcc",
            "halo4_mcc",
            &definitions,
            Some(&templates),
        ) {
            Ok(draft) => draft,
            Err(error) => {
                refused.push(format!("{}: {error}", path.display()));
                continue;
            }
        };
        let material = bitmaps(&draft.tag, "actual material?", "material parameters");
        assert_eq!(
            material.get("basemap").map(String::as_str),
            Some(texture.as_str()),
            "{}: the material should draw with the source's own base map; it has {material:?}",
            path.display()
        );
        checked += 1;
        break;
    }
    assert!(
        checked > 0 || refused.is_empty(),
        "every sampled particle that names a base map was refused: {refused:#?}"
    );
    if checked == 0 {
        eprintln!("skipping: no HREK particle in the sample names a base map");
    }
}

/// With no kit to lean on, a buildable target still converts.
///
/// The empty-kit case, which is what this fallback exists for: no template
/// index at all, and the tag is built from the target's own definitions and
/// filled from the source. Preferring this even when a kit *is* available is
/// the intended end state and is behind `BLAM_BUILD_FROM_DEFINITIONS` until
/// it is proven against Halo 4's own tools.
///
/// Self-skips without the source kit.
#[test]
fn with_no_kit_a_buildable_target_still_converts() {
    let Some(reach) = kit_tags("BLAM_TEST_HREK", "HREK") else {
        eprintln!("skipping: needs HREK");
        return;
    };
    let definitions = locate_definitions_root();
    let mut checked = 0usize;

    for (group, fourcc) in [
        ("effect", "effe"),
        ("weapon", "weap"),
        ("decal_system", "decs"),
        ("biped", "bipd"),
    ] {
        let Some(group_tag) = crate::parse_group_tag(fourcc) else {
            continue;
        };
        let Some(path) = tags_with_extension(&reach, group).into_iter().find(|path| {
            read_tag_for_conversion(path, Some("haloreach_mcc"), Some(&definitions), group_tag)
                .is_ok()
        }) else {
            eprintln!("skipping {group}: HREK ships none");
            continue;
        };
        let source = read_tag_for_conversion(
            &path,
            Some("haloreach_mcc"),
            Some(&definitions),
            group_tag,
        )
        .unwrap();
        let Ok(draft) = analyze_conversion_with_templates(
            &source,
            "haloreach_mcc",
            "halo4_mcc",
            &definitions,
            None,
        ) else {
            eprintln!("skipping {group}: did not convert");
            continue;
        };
        // No kit was offered, so nothing could have been started from.
        // And the schema's own root size, not whichever revision a kit tag had.
        let declared =
            declared_root_size(&definitions.join("halo4_mcc").join(format!("{group}.json")))
                .expect("a declared root size");
        assert_eq!(
            draft.tag.root().definition().size(),
            declared,
            "{group}: built to a different revision than the definitions declare"
        );
        checked += 1;
    }
    assert!(checked > 0, "no group was actually checked");
}

/// A conversion with no target kit at all still gives the material its texture.
///
/// This is the case a user actually hit: an empty Halo 4 editing kit, so no
/// kit tag to seed from and nothing to read a material shader's inputs out
/// of, and the material arrived with no inputs. The reviewed table in
/// [`DEFAULT_MATERIAL_PARAMETERS`] answers for the materials this converter
/// assigns itself, and the parameter's type is inferred from the value rather
/// than read from the kit.
///
/// Deliberately passes `None` for the templates: needing only the *source*
/// kit is the point of the test.
#[test]
fn a_conversion_with_no_target_kit_still_seeds_the_material() {
    let Some(reach) = kit_tags("BLAM_TEST_HREK", "HREK") else {
        eprintln!("skipping: needs HREK");
        return;
    };
    let definitions = locate_definitions_root();
    let group_tag = crate::parse_group_tag("prt3").expect("prt3 is a group tag");

    let bitmaps = |tag: &TagFile, slot: &str, block: &str| -> HashMap<String, String> {
        tag.root()
            .fields()
            .find(|field| clean_field_key(field.name()) == slot)
            .and_then(|field| field.as_struct())
            .map(|value| parameter_elements(value, block))
            .unwrap_or_default()
            .into_iter()
            .filter_map(|(name, fields)| {
                fields.into_iter().find_map(|(key, data)| match data {
                    TagFieldData::TagReference(reference) if key == "bitmap" => reference
                        .group_tag_and_name
                        .map(|(_, path)| (name.clone(), path)),
                    _ => None,
                })
            })
            .filter(|(_, path)| !path.is_empty())
            .collect()
    };

    let mut checked = 0usize;
    for path in tags_with_extension(&reach, "particle").into_iter().take(60) {
        let Ok(source) =
            read_tag_for_conversion(&path, Some("haloreach_mcc"), Some(&definitions), group_tag)
        else {
            continue;
        };
        let Some(texture) = bitmaps(&source, "actual shader?", "parameters")
            .into_iter()
            .find(|(name, _)| squashed_parameter_name(name) == "basemap")
            .map(|(_, path)| path)
        else {
            continue;
        };
        let Ok(draft) = analyze_conversion_with_templates(
            &source,
            "haloreach_mcc",
            "halo4_mcc",
            &definitions,
            None,
        ) else {
            continue;
        };
        // The no-kit path: with no template index there is no template.
        let material = bitmaps(&draft.tag, "actual material?", "material parameters");
        assert_eq!(
            material.get("basemap").map(String::as_str),
            Some(texture.as_str()),
            "{}: with no kit the material still has to carry the source's base map; \
             it has {material:?}",
            path.display()
        );
        checked += 1;
        break;
    }
    if checked == 0 {
        eprintln!("skipping: no HREK particle in the sample names a base map");
    }
}

/// No converted fx tag reaches Halo 4 with a material and no material shader.
///
/// A converted Reach `decal_system` read fine in the mod tools and **crashed
/// the game** the moment the decal was triggered: `#0 is not a valid
/// material_postprocess_block index in [#0, #0)`. Nothing in the schema
/// indexes that block — it is the renderer building a material's postprocess
/// from its material shader and finding none, because `decal_system` had no
/// entry in [`DEFAULT_MATERIALS`] and Reach has no material to carry over.
///
/// Checks every group in the table plus the texture, since a decal whose
/// material draws with the shader's placeholder is only half-ported. Halo 4's
/// own `impact.decal_system` is the ported Reach decal of that name and is
/// what this is measured against: `decals\base`, and the source's `base_map`
/// bitmap arriving as `color_map`.
///
/// Self-skips without the kits.
#[test]
fn a_converted_fx_tag_never_arrives_with_a_material_and_no_shader() {
    let (Some(reach), Some(h4)) = (
        kit_tags("BLAM_TEST_HREK", "HREK"),
        kit_tags("BLAM_TEST_H4EK", "H4EK"),
    ) else {
        eprintln!("skipping: needs HREK and H4EK");
        return;
    };
    let definitions = locate_definitions_root();
    let groups = GameTagIndex::load(&definitions, "halo4_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&h4, &groups);

    // Every material in the tag, as (shader path, parameter names).
    fn materials(value: TagStruct<'_>, out: &mut Vec<(String, Vec<String>)>) {
        if is_material_struct(value) {
            let shader = value
                .fields()
                .find(|field| clean_field_key(field.name()) == "material shader")
                .and_then(|field| match field.value() {
                    Some(TagFieldData::TagReference(reference)) => {
                        reference.group_tag_and_name.map(|(_, path)| path)
                    }
                    _ => None,
                })
                .unwrap_or_default();
            let names = parameter_elements(value, "material parameters")
                .into_iter()
                .map(|(name, _)| name)
                .collect();
            out.push((shader, names));
        }
        for field in value.fields() {
            if let Some(child) = field.as_struct() {
                materials(child, out);
            }
            if let Some(block) = field.as_block() {
                for index in 0..block.len() {
                    if let Some(element) = block.element(index) {
                        materials(element, out);
                    }
                }
            }
        }
    }

    for (group, fourcc) in [
        ("decal_system", "decs"),
        ("particle", "prt3"),
        ("light_volume_system", "ltvl"),
    ] {
        let Some(group_tag) = crate::parse_group_tag(fourcc) else {
            continue;
        };
        let mut checked = 0usize;
        // A refusal is the conversion under test failing: kept, so a
        // converter that refuses the whole group fails here rather than
        // printing a skip.
        let mut refused = Vec::new();
        for path in tags_with_extension(&reach, group).into_iter().take(40) {
            let Ok(source) = read_tag_for_conversion(
                &path,
                Some("haloreach_mcc"),
                Some(&definitions),
                group_tag,
            ) else {
                continue;
            };
            let draft = match analyze_conversion_with_templates(
                &source,
                "haloreach_mcc",
                "halo4_mcc",
                &definitions,
                Some(&templates),
            ) {
                Ok(draft) => draft,
                Err(error) => {
                    refused.push(format!("{}: {error}", path.display()));
                    continue;
                }
            };
            let mut found = Vec::new();
            materials(draft.tag.root(), &mut found);
            if found.is_empty() {
                continue;
            }
            for (shader, names) in &found {
                assert!(
                    !shader.is_empty(),
                    "{group} {}: a material arrived with no material shader, which crashes \
                     Halo 4 when the effect plays",
                    path.display()
                );
                // A decal's texture has to reach the material as well: the
                // target revision has no render method to fall back on.
                if group == "decal_system" {
                    assert!(
                        names.iter().any(|name| name == "color_map"),
                        "{}: the decal's material has {names:?}, so it draws with \
                         {shader}'s placeholder instead of the source's own bitmap",
                        path.display()
                    );
                }
            }
            checked += 1;
            break;
        }
        assert!(
            checked > 0 || refused.is_empty(),
            "no sampled {group} converted with a material, and these were refused: {refused:#?}"
        );
        if checked == 0 {
            eprintln!("skipping {group}: no HREK {group} in the sample carries a material");
        }
    }
}

/// A material the source already parameterised is left alone.
///
/// Seeding fills a blank. A Halo 4 tag converted to H2A arrives with its
/// material parameters intact, and re-seeding them from the render method
/// would overwrite an author's work with a guess.
///
/// Self-skips without the kits.
#[test]
fn seeding_does_not_touch_a_material_that_already_has_parameters() {
    let (Some(h4), Some(h2a)) = (
        kit_tags("BLAM_TEST_H4EK", "H4EK"),
        kit_tags("BLAM_TEST_H2AMPEK", "H2AMPEK"),
    ) else {
        eprintln!("skipping: needs H4EK and H2AMPEK");
        return;
    };
    let definitions = locate_definitions_root();
    let group_tag = crate::parse_group_tag("prt3").expect("prt3 is a group tag");
    let groups = GameTagIndex::load(&definitions, "halo2amp_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&h2a, &groups);

    let names = |tag: &TagFile| -> Vec<String> {
        tag.root()
            .fields()
            .find(|field| clean_field_key(field.name()) == "actual material?")
            .and_then(|field| field.as_struct())
            .map(|value| parameter_elements(value, "material parameters"))
            .unwrap_or_default()
            .into_iter()
            .map(|(name, _)| name)
            .collect()
    };

    let mut checked = 0usize;
    for path in tags_with_extension(&h4, "particle").into_iter().take(200) {
        let Ok(source) =
            read_tag_for_conversion(&path, Some("halo4_mcc"), Some(&definitions), group_tag)
        else {
            continue;
        };
        let before = names(&source);
        if before.is_empty() {
            continue;
        }
        let Ok(draft) = analyze_conversion_with_templates(
            &source,
            "halo4_mcc",
            "halo2amp_mcc",
            &definitions,
            Some(&templates),
        ) else {
            continue;
        };
        assert_eq!(
            names(&draft.tag),
            before,
            "{}: an already-parameterised material was rewritten",
            path.display()
        );
        checked += 1;
        break;
    }
    if checked == 0 {
        eprintln!("skipping: no H4EK particle in the sample carries material parameters");
    }
}

/// A Reach contrail_system arrives in Halo 4 as a tracer_system.
///
/// Halo 4 renamed the class. The catalog used to say it *removed* it, which
/// is why this converted to nothing; measurement says otherwise. H3EK ships
/// 67 contrail_systems and HREK 88 with no tracer_system between them, H4EK
/// ships 253 tracer_systems and none of the other, and the entry structs
/// share 21 of the contrail's 37 fields by name and type.
///
/// Asserts the substance moved, not just that a file came out: the entries
/// are all present, and one of the shared profile fields really carries.
///
/// Self-skips without the kits.
#[test]
fn a_reach_contrail_system_becomes_a_halo_4_tracer_system() {
    let (Some(reach), Some(h4)) = (
        kit_tags("BLAM_TEST_HREK", "HREK"),
        kit_tags("BLAM_TEST_H4EK", "H4EK"),
    ) else {
        eprintln!("skipping: needs HREK and H4EK");
        return;
    };
    let definitions = locate_definitions_root();
    let group_tag = u32::from_be_bytes(*b"cntl");
    let entries = |tag: &TagFile, name: &str| -> usize {
        tag.root()
            .fields()
            .find(|field| clean_field_key(field.name()) == name)
            .and_then(|field| field.as_block())
            .map(|block| block.len())
            .unwrap_or(0)
    };

    let picked = tags_with_extension(&reach, "contrail_system")
        .into_iter()
        .take(40)
        .find_map(|path| {
            let tag = read_tag_for_conversion(
                &path,
                Some("haloreach_mcc"),
                Some(&definitions),
                group_tag,
            )
            .ok()?;
            (entries(&tag, "contrails") > 0).then_some((path, tag))
        });
    let Some((path, source)) = picked else {
        eprintln!("skipping: no HREK contrail_system with entries");
        return;
    };
    let source_entries = entries(&source, "contrails");

    let groups = GameTagIndex::load(&definitions, "halo4_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&h4, &groups);
    let draft = analyze_conversion_with_templates(
        &source,
        "haloreach_mcc",
        "halo4_mcc",
        &definitions,
        Some(&templates),
    )
    .unwrap_or_else(|error| panic!("{}: {error}", path.display()));

    assert_eq!(draft.target_group_name, "tracer_system");
    assert_eq!(draft.target_extension, "tracer_system");
    // The block is renamed, so every entry has to arrive under the new name
    // or the tag is an empty shell that still counts as a conversion.
    assert_eq!(
        entries(&draft.tag, "tracers"),
        source_entries,
        "{}: {source_entries} contrail(s) in",
        path.display()
    );
    // Halo 4 tracers have no render method, only a material, and none of the
    // 316 shipped entries leaves it null — so a converted one must not.
    let materials: Vec<String> = draft
        .tag
        .root()
        .fields()
        .find(|field| clean_field_key(field.name()) == "tracers")
        .and_then(|field| field.as_block())
        .map(|block| {
            (0..block.len())
                .filter_map(|index| block.element(index))
                .filter_map(|element| {
                    element
                        .fields()
                        .find(|f| clean_field_key(f.name()) == "actual material?")
                        .and_then(|f| f.as_struct())
                })
                .filter_map(|material| {
                    material
                        .fields()
                        .find(|f| clean_field_key(f.name()) == "material shader")
                        .and_then(|f| match f.value() {
                            Some(TagFieldData::TagReference(reference)) => {
                                reference.group_tag_and_name.map(|(_, name)| name)
                            }
                            _ => None,
                        })
                })
                .collect()
        })
        .unwrap_or_default();
    assert_eq!(materials.len(), source_entries, "{}", path.display());
    assert!(
        materials.iter().all(|name| !name.is_empty()),
        "{}: a tracer with no material has nothing to draw with",
        path.display()
    );
    // The result writes and reopens as a Halo 4 tag.
    let bytes = draft.tag.write_to_bytes().unwrap();
    let reopened = TagFile::read_from_bytes(&bytes).unwrap();
    assert_eq!(
        format_group_tag(reopened.header.group_tag),
        "trac",
        "{}",
        path.display()
    );
    eprintln!(
        "{}: {source_entries} contrail(s) -> {} tracer(s)",
        path.display(),
        entries(&draft.tag, "tracers")
    );
}

/// A converted Reach particle keeps a render-method definition even when the
/// source cannot supply one.
///
/// A Reach particle with an empty `rmdf` reference crashes the mod tools, and
/// nothing in the Reach schema protects that field: the whole render method
/// lives in a `tmpl` hole, so no fx schema declares `definition` and neither the
/// `*` nor the `!` annotation applies. It survives because a kit-authored
/// template supplies it and the reset now leaves a render method's own
/// definition alone.
///
/// The source's reference is deliberately cleared first. Halo 3 usually carries
/// the same `shaders\particle` value, which would make this pass whether or not
/// the fallback works — so the test removes it and checks the template still
/// fills the gap.
#[test]
fn a_converted_reach_particle_keeps_a_render_method_definition() {
    let (Some(h3), Some(reach)) = (
        kit_tags("BLAM_TEST_H3EK", "H3EK"),
        kit_tags("BLAM_TEST_HREK", "HREK"),
    ) else {
        eprintln!("skipping: needs H3EK and HREK");
        return;
    };
    let definitions = locate_definitions_root();
    let source_index = GameTagIndex::load(&definitions, "halo3_mcc").unwrap();
    let target_index = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let Some(&group_tag) =
        chain_sweep::extension_to_group_tag(&source_index).get("particle")
    else {
        eprintln!("skipping: halo3_mcc declares no particle");
        return;
    };
    let templates = NativeTemplateIndex::build(&reach, &target_index);
    let found = chain_sweep::first_tag_by_extension(&h3);
    let Some(path) = found.get("particle") else {
        eprintln!("skipping: H3EK ships no .particle");
        return;
    };
    let Ok(mut source) = read_tag_for_conversion(
        path,
        Some("halo3_mcc"),
        Some(definitions.as_path()),
        group_tag,
    ) else {
        eprintln!("skipping: {} is unreadable", path.display());
        return;
    };

    // Clear the source's own render-method definition, so only the template
    // can account for a value in the output.
    let mut cleared = false;
    let located = struct_at_path(source.root(), "actual shader?").and_then(|shader| {
        let definition = shader.fields().position(|field| {
            field.field_type() == TagFieldType::TagReference
                && clean_field_key(field.name()) == "definition"
        })?;
        let outer = field_ordinal_by_key(source.root(), "actual shader?")?;
        is_render_method_struct(shader).then_some((outer, definition))
    });
    if let Some((outer, definition)) = located
        && let Some(mut outer_field) = source.root_mut().field_at_mut(outer)
        && let Some(mut shader) = outer_field.as_struct_mut()
        && let Some(mut field) = shader.field_at_mut(definition)
    {
        field
            .set(TagFieldData::TagReference(TagReferenceData {
                group_tag_and_name: None,
            }))
            .unwrap();
        cleared = true;
    }
    assert!(
        cleared,
        "could not clear the source definition; the sample changed and this test no longer proves the fallback"
    );

    let draft = analyze_conversion_with_templates(
        &source,
        "halo3_mcc",
        "haloreach_mcc",
        &definitions,
        Some(&templates),
    )
    .expect("halo3 -> reach particle converts");
    let shader = struct_at_path(draft.tag.root(), "actual shader?")
        .expect("the converted particle has an `actual shader?` struct");
    let definition = shader
        .fields()
        .find(|field| clean_field_key(field.name()) == "definition")
        .and_then(|field| match field.value() {
            Some(TagFieldData::TagReference(reference)) => reference.group_tag_and_name,
            _ => None,
        });
    let (group, name) = definition
        .expect("the converted particle kept a render-method definition reference");
    assert_eq!(format_group_tag(group), "rmdf");
    assert!(!name.is_empty(), "the render-method reference points at nothing");
}

/// What does a converted Reach particle actually hold where the render method
/// should be?
///
/// A shipped Reach particle expands the render method inline inside
/// `actual shader?` with a `definition` reference to a render_method_definition
/// tag, and a particle without one crashes the mod tools. Halo 3 cannot supply
/// that value. Print the native template and the converted output side by side
/// rather than trusting an earlier note about which fields survive.
#[test]
#[ignore = "diagnostic; needs the editing kits"]
fn report_the_converted_reach_particle_render_method() {
    let (Some(h3), Some(reach)) = (
        kit_tags("BLAM_TEST_H3EK", "H3EK"),
        kit_tags("BLAM_TEST_HREK", "HREK"),
    ) else {
        eprintln!("skipping: needs H3EK and HREK");
        return;
    };
    let definitions = locate_definitions_root();
    let source_index = GameTagIndex::load(&definitions, "halo3_mcc").unwrap();
    let target_index = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let Some(&group_tag) =
        chain_sweep::extension_to_group_tag(&source_index).get("particle")
    else {
        return;
    };
    let templates = NativeTemplateIndex::build(&reach, &target_index);
    let dump = |label: &str, value: TagStruct<'_>| {
        eprintln!("-- {label}");
        for field in value.fields() {
            if field.name().is_empty() {
                eprintln!("      (unnamed {:?})", field.field_type());
                continue;
            }
            let extra = match field.value() {
                Some(TagFieldData::TagReference(reference)) => match reference.group_tag_and_name {
                    Some((group, name)) => format!(" -> {} {name:?}", format_group_tag(group)),
                    None => " -> (empty)".to_owned(),
                },
                _ => String::new(),
            };
            eprintln!("      {:?} {:?}{extra}", field.name(), field.field_type());
        }
    };
    let native = chain_sweep::first_tag_by_extension(&reach);
    if let Some(path) = native.get("particle")
        && let Ok(tag) = TagFile::read(path)
    {
        eprintln!("== native HREK {}", path.display());
        if let Some(shader) = struct_at_path(tag.root(), "actual shader?") {
            dump("native actual shader?", shader);
        } else {
            eprintln!("   no `actual shader?` struct at the root");
            for field in tag.root().fields() {
                if field.as_struct().is_some() {
                    eprintln!("      root struct field {:?}", field.name());
                }
            }
        }
    }
    let found = chain_sweep::first_tag_by_extension(&h3);
    let Some(path) = found.get("particle") else { return };
    let Ok(source) = crate::convert::read_tag_for_conversion(
        path,
        Some("halo3_mcc"),
        Some(definitions.as_path()),
        group_tag,
    ) else {
        return;
    };
    eprintln!("== converted from {}", path.display());
    match analyze_conversion_with_templates(
        &source,
        "halo3_mcc",
        "haloreach_mcc",
        &definitions,
        Some(&templates),
    ) {
        Ok(draft) => {
            eprintln!("   template: {:?}", draft.native_layout_template);
            if let Some(shader) = struct_at_path(draft.tag.root(), "actual shader?") {
                dump("converted actual shader?", shader);
            } else {
                eprintln!("   converted tag has no `actual shader?` struct");
            }
        }
        Err(error) => eprintln!("   refused: {error}"),
    }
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

/// A Halo 2 bitmap's pixels reach Halo 3, so the chain onward to Reach carries
/// an image instead of empty metadata.
///
/// The pixels are a `data` blob in both, under the same field name, but the
/// data *definitions* differ — Halo 2's `bitmap_pixel_data` against Halo 3's
/// `bitmap_group_pixel_data_def` — so the derived "same payload kind" rule
/// cannot see it and a reviewed `payload_aliases` entry declares the rename.
/// That entry named Halo 2's pre-tool.exe dump (`processed_pixel_data_data`)
/// until 586765c renamed it, and this test is what caught the drift.
/// Asserts the bytes arrive whole and that the per-bitmap offsets indexing them
/// come too, since a blob with no offsets is the version that crashed the tools.
#[test]
fn a_halo2_bitmaps_pixels_arrive_in_halo3() {
    let Some(h2) = kit_tags("BLAM_TEST_H2EK", "H2EK") else {
        eprintln!("skipping: needs H2EK");
        return;
    };
    let definitions = locate_definitions_root();
    let index = GameTagIndex::load(&definitions, "halo2_mcc").unwrap();
    let Some(&group_tag) = chain_sweep::extension_to_group_tag(&index).get("bitmap")
    else {
        return;
    };
    let mut checked = 0usize;
    for path in tags_with_extension(&h2, "bitmap").iter().take(80) {
        let Ok(source) = read_tag_for_conversion(
            path,
            Some("halo2_mcc"),
            Some(definitions.as_path()),
            group_tag,
        ) else {
            continue;
        };
        let Some(pixels) = field_by_key(source.root(), "processed pixel data")
            .and_then(|field| field.as_data())
            .map(<[u8]>::to_vec)
        else {
            continue;
        };
        let entries = field_by_key(source.root(), "bitmaps")
            .and_then(|field| field.as_block())
            .map(|block| block.len())
            .unwrap_or(0);
        if pixels.len() < 1024 || entries < 2 {
            continue;
        }
        // Generated layout on purpose: scanning H3EK for a native template
        // walks 97k files and costs two minutes, and the payload carry does not
        // depend on the template. The template path is exercised by the
        // adjacent-pair sweep.
        let draft = match analyze_conversion(
            &source,
            "halo2_mcc",
            "halo3_mcc",
            &definitions,
            None,
        ) {
            Ok(draft) => draft,
            Err(error) => panic!("{} refused: {error}", path.display()),
        };
        let landed = field_by_key(draft.tag.root(), "processed pixel data")
            .and_then(|field| field.as_data())
            .map(<[u8]>::to_vec)
            .unwrap_or_default();
        assert_eq!(
            landed,
            pixels,
            "{} lost or altered its pixels ({} bytes in, {} out)",
            path.display(),
            pixels.len(),
            landed.len()
        );
        let offsets_of = |tag: &TagFile| -> Vec<i128> {
            field_by_key(tag.root(), "bitmaps")
                .and_then(|field| field.as_block())
                .map(|block| {
                    block
                        .iter()
                        .filter_map(|element| {
                            field_by_key(element, "pixels offset")?.value().and_then(|v| v.integer())
                        })
                        .collect()
                })
                .unwrap_or_default()
        };
        let offsets = offsets_of(&draft.tag);
        // The blob arrives byte for byte, so each image's offset into it
        // must arrive unchanged too: zeroed, reordered or scrambled offsets
        // would index the wrong pixels.
        assert_eq!(offsets, offsets_of(&source), "{} changed its pixel offsets", path.display());
        assert!(
            offsets.iter().any(|offset| *offset != 0),
            "{} carried {entries} bitmaps and {} bytes of pixels, but every \
             `pixels offset` is 0 — the blob has nothing indexing it, which is \
             the shape that crashed the mod tools",
            path.display(),
            pixels.len()
        );
        checked += 1;
        break;
    }
    assert_eq!(checked, 1, "no multi-entry Halo 2 bitmap with pixel data was converted");
}

/// What a native Halo 3 bitmap actually keeps in its pageable resource, and how
/// that compares with the Halo 2 blob that would have to become one.
///
/// Carrying classic pixels into Halo 3 onward means *authoring* a
/// `bitmap_texture_interop_resource`, and `copy_resource_from` can only copy an
/// existing one. Whether that is a small job or a large one depends on what the
/// resource holds: if the exploded payload is the pixel bytes behind a short
/// header, it is tractable; if it is a paged structure with its own tables, it
/// is not. Measures rather than guesses, because a wrong resource is exactly
/// what crashed the Reach mod tools.
#[test]
#[ignore = "diagnostic; needs the editing kits"]
fn report_native_bitmap_resource_shape() {
    let definitions = locate_definitions_root();
    for (kit, game) in [("H3EK", "halo3_mcc"), ("HREK", "haloreach_mcc")] {
        let Some(tags) = kit_tags(&format!("BLAM_TEST_{kit}"), kit) else {
            continue;
        };
        let index = GameTagIndex::load(&definitions, game).unwrap();
        let Some(&group_tag) = chain_sweep::extension_to_group_tag(&index).get("bitmap")
        else {
            continue;
        };
        let mut shown = 0usize;
        for path in tags_with_extension(&tags, "bitmap").iter().take(400) {
            let Ok(tag) = read_tag_for_conversion(
                path,
                Some(game),
                Some(definitions.as_path()),
                group_tag,
            ) else {
                continue;
            };
            let mut lines = Vec::new();
            describe_resources(tag.root(), "", &mut lines);
            if lines.is_empty() {
                continue;
            }
            eprintln!("== {game} {}", path.file_name().unwrap().to_string_lossy());
            for line in &lines {
                eprintln!("   {line}");
            }
            shown += 1;
            if shown == 2 {
                break;
            }
        }
        if shown == 0 {
            eprintln!("== {game}: no bitmap with a populated resource in the first 400");
        }
    }
}

fn describe_resources(value: TagStruct<'_>, prefix: &str, into: &mut Vec<String>) {
    for field in value.fields() {
        let key = clean_field_key(field.name());
        let path =
            if prefix.is_empty() { key } else { format!("{prefix}/{key}") };
        if field.field_type() == TagFieldType::PageableResource
            && let Some(resource) = field.as_resource()
        {
            let kind = format!("{:?}", resource.kind());
            let definition = resource.definition().struct_definition();
            into.push(format!(
                "{path}: kind {kind}, struct {} ({} bytes declared)",
                definition.name(),
                definition.size(),
            ));
        }
        if field.is_function_data() {
            continue;
        }
        if field.field_type() == TagFieldType::Data
            && let Some(bytes) = field.as_data()
            && !bytes.is_empty()
        {
            into.push(format!("{path}: data blob {} bytes", bytes.len()));
        }
        if let Some(child) = field.as_struct() {
            describe_resources(child, &path, into);
        }
        if let Some(block) = field.as_block() {
            for (index, element) in block.iter().enumerate().take(2) {
                describe_resources(element, &format!("{path}[{index}]"), into);
            }
        }
    }
}

/// A Reach `.shader` becomes a Halo 4 `.material`, carrying its parameters.
///
/// Halo 4 still declares a `shader` group but ships none — 0 `.shader` against
/// 7,140 `.material` in H4EK — so a shader-to-shader conversion produced a class
/// the game never loads. Three things had to line up, and each failed silently
/// on its own: the group alias has to outrank the same-name `shader` group, the
/// reparent has to lift Reach's `render_method` body onto the flat `material`
/// root, and the reparent must *not* apply in reverse.
#[test]
fn every_reach_shader_family_group_converts_into_a_halo4_material() {
    let (Some(reach), Some(h4)) = (
        kit_tags("BLAM_TEST_HREK", "HREK"),
        kit_tags("BLAM_TEST_H4EK", "H4EK"),
    ) else {
        eprintln!("skipping: needs HREK and H4EK");
        return;
    };
    let definitions = locate_definitions_root();
    let index = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let by_ext = chain_sweep::extension_to_group_tag(&index);
    // The whole family, not just `shader`: H4EK ships 0 of every one of these
    // against 7,140 `.material`, so each needed the same three rules.
    // Every member HREK actually ships. Enumerated from the kits, not guessed:
    // Reach declares 19 shader-family groups and H4EK/H2AMPEK ship zero of all
    // 19, so the whole family is vestigial there. The seven this list started
    // with missed five that ship real content, and the sweep caught them.
    const FAMILY: &[&str] = &[
        "shader",
        "shader_terrain",
        "shader_custom",
        "shader_water",
        "shader_halogram",
        "shader_foliage",
        "shader_decal",
        "shader_glass",
        "shader_screen",
        "shader_fur",
        "shader_fur_stencil",
        "shader_mux",
    ];
    let mut checked = 0usize;
    for group in FAMILY {
    let Some(&group_tag) = by_ext.get(*group) else {
        continue;
    };
    for path in tags_with_extension(&reach, group).iter().take(30) {
        let Ok(source) = read_tag_for_conversion(
            path,
            Some("haloreach_mcc"),
            Some(definitions.as_path()),
            group_tag,
        ) else {
            continue;
        };
        // A shader with authored parameters is the one that proves anything.
        let parameters = struct_at_path(source.root(), "render_method")
            .and_then(|render_method| field_by_key(render_method, "parameters"))
            .and_then(|field| field.as_block())
            .map(|block| block.len())
            .unwrap_or(0);
        if parameters == 0 {
            continue;
        }
        let draft = match analyze_conversion(
            &source,
            "haloreach_mcc",
            "halo4_mcc",
            &definitions,
            Some(h4.as_path()),
        ) {
            Ok(draft) => draft,
            Err(error) => panic!("{} refused: {error}", path.display()),
        };
        assert_eq!(
            draft.target_extension, "material",
            "{} must land as a material, not a shader Halo 4 never loads",
            path.display()
        );
        let landed = field_by_key(draft.tag.root(), "material parameters")
            .and_then(|field| field.as_block())
            .map(|block| block.len())
            .unwrap_or(0);
        assert_eq!(
            landed,
            parameters,
            "{} had {parameters} render-method parameters but {landed} arrived",
            path.display()
        );
        checked += 1;
        break;
    }
    }
    assert!(
        checked >= 6,
        "only {checked} of the shader family converted with parameters intact"
    );
}

/// A Halo 1 bitmap's pixels reach Halo 2 intact.
///
/// A Halo 1 bitmap's colour plate — the source image it was processed
/// from — reaches Halo 2 and decodes to the same image, and one without a
/// colour plate arrives without one.
///
/// When the matcher dropped the plate, the target kept the native layout
/// template's: a converted bitmap carried another tag's source image. Checked by
/// decoding with [`crate::bitmap::color_plate`] rather than by bytes alone,
/// so width, height and blob have to agree with each other on arrival.
#[test]
fn a_halo1_bitmaps_color_plate_arrives_in_halo2() {
    let (Some(h1), Some(h2)) = (
        kit_tags("BLAM_TEST_HCEEK", "HCEEK"),
        kit_tags("BLAM_TEST_H2EK", "H2EK"),
    ) else {
        eprintln!("skipping: needs HCEEK and H2EK");
        return;
    };
    let definitions = locate_definitions_root();
    let group_tag = u32::from_be_bytes(*b"bitm");
    let (mut with_plate, mut without_plate) = (0usize, 0usize);
    for path in tags_with_extension(&h1, "bitmap").iter().take(300) {
        let Ok(source) = read_tag_for_conversion(
            path,
            Some("haloce_mcc"),
            Some(definitions.as_path()),
            group_tag,
        ) else {
            continue;
        };
        let plate = crate::bitmap::color_plate(&source)
            .unwrap_or_else(|error| panic!("{}: source plate: {error}", path.display()));
        if plate.is_some() && with_plate >= 5 || plate.is_none() && without_plate >= 5 {
            continue;
        }
        let draft = match analyze_conversion(
            &source,
            "haloce_mcc",
            "halo2_mcc",
            &definitions,
            Some(h2.as_path()),
        ) {
            Ok(draft) => draft,
            Err(error) => panic!("{} refused: {error}", path.display()),
        };
        let landed = crate::bitmap::color_plate(&draft.tag)
            .unwrap_or_else(|error| panic!("{}: converted plate: {error}", path.display()));
        match plate {
            Some(plate) => {
                let landed = landed.unwrap_or_else(|| {
                    panic!("{}: its colour plate did not arrive", path.display())
                });
                assert_eq!(
                    (landed.width, landed.height),
                    (plate.width, plate.height),
                    "{}: plate size",
                    path.display()
                );
                assert!(landed.rgba == plate.rgba, "{}: plate pixels differ", path.display());
                // The rest of the bitmap's processing settings come with it.
                let fade = |tag: &TagFile, at: &str| match tag
                    .root()
                    .field_path(at)
                    .and_then(|field| field.value())
                {
                    Some(TagFieldData::Real(value) | TagFieldData::RealFraction(value)) => {
                        Some(value)
                    }
                    _ => None,
                };
                assert_eq!(
                    fade(&draft.tag, "detail fade factor"),
                    fade(&source, "detail fade factor"),
                    "{}: detail fade factor",
                    path.display()
                );
                assert!(
                    fade(&source, "detail fade factor").is_some(),
                    "{}: the source has no fade factor to compare",
                    path.display()
                );
                with_plate += 1;
            }
            None => {
                assert!(
                    landed.is_none(),
                    "{} has no colour plate but arrived with a {}x{} one — the \
                     layout template's",
                    path.display(),
                    landed.as_ref().map_or(0, |plate| plate.width),
                    landed.as_ref().map_or(0, |plate| plate.height),
                );
                without_plate += 1;
            }
        }
        if with_plate >= 5 && without_plate >= 5 {
            break;
        }
    }
    assert!(with_plate > 0, "no Halo 1 bitmap with a colour plate in the first 300");
    assert!(without_plate > 0, "no Halo 1 bitmap without a colour plate in the first 300");
}

/// Repeated field names pair in order.
///
/// Halo 1's `hud_globals` root carries its help-text, objective and other
/// colours as runs of the same fields — `default color`, `flashing color`,
/// … — and Halo 2's root repeats them in the same order. Each source field
/// must land in the same-numbered target field of its name: the objective
/// colours in the second run, not over the help-text colours in the first.
#[test]
fn repeated_field_names_pair_in_order() {
    let (Some(h1), Some(h2)) = (
        kit_tags("BLAM_TEST_HCEEK", "HCEEK"),
        kit_tags("BLAM_TEST_H2EK", "H2EK"),
    ) else {
        eprintln!("skipping: needs HCEEK and H2EK");
        return;
    };
    let definitions = locate_definitions_root();
    let group_tag = u32::from_be_bytes(*b"hudg");
    let path = tags_with_extension(&h1, "hud_globals")
        .into_iter()
        .next()
        .expect("the Halo 1 kit ships a hud_globals");
    let source = read_tag_for_conversion(
        &path,
        Some("haloce_mcc"),
        Some(definitions.as_path()),
        group_tag,
    )
    .unwrap();
    let draft = analyze_conversion(
        &source,
        "haloce_mcc",
        "halo2_mcc",
        &definitions,
        Some(h2.as_path()),
    )
    .unwrap_or_else(|error| panic!("{} refused: {error}", path.display()));
    let runs = |tag: &TagFile| -> Vec<String> {
        tag.root()
            .fields()
            .filter(|field| clean_field_key(field.name()) == "default color")
            .map(|field| format!("{:?}", field.value()))
            .collect()
    };
    let (from, to) = (runs(&source), runs(&draft.tag));
    assert!(
        from.iter().collect::<std::collections::BTreeSet<_>>().len() > 1,
        "{}: the runs need distinct colours to tell apart: {from:?}",
        path.display()
    );
    assert_eq!(to, from, "{}: each `default color` in its own run", path.display());
}

/// The user asked for this specifically: everything else in the geometry
/// family is better reimported, but pixel data carried forward avoids a
/// recompression pass. It was refused because the opaque-copy path required a
/// matching struct GUID and every classic struct's GUID is all-zero — so a
/// converted bitmap arrived with all its metadata and no image.
///
/// Asserts the bytes are carried whole, not merely non-empty, and that the
/// per-bitmap `pixels offset` into the shared blob survives. Without it every
/// entry points at offset 0 and shows the first image's pixels for the whole
/// group.
#[test]
fn a_halo1_bitmaps_pixels_arrive_in_halo2() {
    let (Some(h1), Some(h2)) = (
        kit_tags("BLAM_TEST_HCEEK", "HCEEK"),
        kit_tags("BLAM_TEST_H2EK", "H2EK"),
    ) else {
        eprintln!("skipping: needs HCEEK and H2EK");
        return;
    };
    let definitions = locate_definitions_root();
    let index = GameTagIndex::load(&definitions, "haloce_mcc").unwrap();
    let Some(&group_tag) =
        chain_sweep::extension_to_group_tag(&index).get("bitmap")
    else {
        return;
    };
    let mut checked = 0usize;
    for path in tags_with_extension(&h1, "bitmap").iter().take(60) {
        let Ok(source) = read_tag_for_conversion(
            path,
            Some("haloce_mcc"),
            Some(definitions.as_path()),
            group_tag,
        ) else {
            continue;
        };
        let Some(pixels) = field_by_key(source.root(), "processed pixel data")
            .and_then(|field| field.as_data())
            .map(<[u8]>::to_vec)
        else {
            continue;
        };
        // A multi-entry group is the one that proves the offset rename: with a
        // single bitmap the offset is 0 either way.
        let entries = field_by_key(source.root(), "bitmaps")
            .and_then(|field| field.as_block())
            .map(|block| block.len())
            .unwrap_or(0);
        if pixels.len() < 64 || entries < 2 {
            continue;
        }
        let draft = match analyze_conversion(
            &source,
            "haloce_mcc",
            "halo2_mcc",
            &definitions,
            Some(h2.as_path()),
        ) {
            Ok(draft) => draft,
            Err(error) => panic!("{} refused: {error}", path.display()),
        };
        let landed = field_by_key(draft.tag.root(), "processed pixel data")
            .and_then(|field| field.as_data())
            .map(<[u8]>::to_vec)
            .unwrap_or_default();
        assert_eq!(
            landed,
            pixels,
            "{} lost or altered its pixel data ({} bytes in, {} out)",
            path.display(),
            pixels.len(),
            landed.len()
        );
        // At least one entry past the first must carry a non-zero offset.
        let offsets: Vec<i128> = field_by_key(draft.tag.root(), "bitmaps")
            .and_then(|field| field.as_block())
            .map(|block| {
                block
                    .iter()
                    .filter_map(|element| {
                        field_by_key(element, "pixels offset")?.value().and_then(|v| v.integer())
                    })
                    .collect()
            })
            .unwrap_or_default();
        assert!(
            offsets.iter().any(|offset| *offset != 0),
            "{} carried {entries} bitmaps but every pixels offset is 0",
            path.display()
        );
        checked += 1;
        break;
    }
    assert_eq!(checked, 1, "no multi-entry Halo 1 bitmap with pixel data was converted");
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
    let scratch = std::env::temp_dir().join("baboon-classic-verify");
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
                let scratch = std::env::temp_dir().join(format!("baboon-desync.{group}"));
                match reset.write_atomic(&scratch) {
                    Ok(()) => "decodes".to_owned(),
                    Err(error) => format!("DESYNC: {error}"),
                }
            }
        };
        eprintln!("   {group:10} round-trip {round_trip}; after reset {reset_state}");
    }
}

/// A real Halo 2 vehicle's physics values land in Halo 3's per-type block.
///
/// Halo 2 keeps them flat on the root with a `type` enum; Halo 3 moved them
/// into `physics types/type-<name>`. Before the routing existed every one of
/// them was dropped, so a converted warthog or banshee had zero speed. This
/// pins the whole path on a kit-authored tag: the block gets chosen from the
/// enum, gains exactly one element, and carries the source's numbers.
#[test]
fn a_real_halo2_vehicles_speed_reaches_halo3s_physics_block() {
    let (Some(h2), Some(h3)) = (
        kit_tags("BLAM_TEST_H2EK", "H2EK"),
        kit_tags("BLAM_TEST_H3EK", "H3EK"),
    ) else {
        eprintln!("skipping: needs both H2EK and H3EK");
        return;
    };
    let definitions = locate_definitions_root();
    let source_index = GameTagIndex::load(&definitions, "halo2_mcc").unwrap();
    let group_tag = *chain_sweep::extension_to_group_tag(&source_index)
        .get("vehicle")
        .expect("halo2_mcc defines vehicle");

    // Any vehicle whose forward speed is authored will do; take the first so
    // the test does not depend on one tag surviving a kit update.
    let mut checked = 0usize;
    for path in tags_with_extension(&h2, "vehicle").iter().take(40) {
        let Ok(source) = read_tag_for_conversion(
            path,
            Some("halo2_mcc"),
            Some(definitions.as_path()),
            group_tag,
        ) else {
            continue;
        };
        let Some((speed, _)) = find_real_by_key(source.root(), "maximum forward speed") else {
            continue;
        };
        if speed == 0.0 {
            continue;
        }
        let Ok(draft) = analyze_conversion(
            &source,
            "halo2_mcc",
            "halo3_mcc",
            &definitions,
            Some(h3.as_path()),
        ) else {
            continue;
        };
        // The value must be reachable under `physics types`, not merely
        // present somewhere in the tag.
        let types = struct_at_path(draft.tag.root(), "physics types")
            .expect("halo3_mcc vehicle has a physics types struct");
        // Exactly one block holds anything, and it is the one the source's
        // `type` names: `alien scout` lands in `type-alien_scout`.
        let source_type = source
            .root()
            .field("type")
            .and_then(|field| match field.value() {
                Some(TagFieldData::CharEnum { name, .. } | TagFieldData::ShortEnum { name, .. } | TagFieldData::LongEnum { name, .. }) => name,
                _ => None,
            })
            .expect("a Halo 2 vehicle names its type");
        let wanted = format!("type-{}", source_type.trim().to_ascii_lowercase().replace(' ', "_"));
        let filled: Vec<(String, crate::TagBlock<'_>)> = types
            .fields()
            .filter_map(|field| Some((clean_field_key(field.name()), field.as_block()?)))
            .filter(|(_, block)| !block.is_empty())
            .collect();
        assert_eq!(filled.len(), 1, "{}: exactly one physics block is filled", path.display());
        let (filled_name, populated) = &filled[0];
        assert_eq!(filled_name, &wanted, "{}: the filled block is not the source's type", path.display());
        let populated = *populated;
        assert_eq!(populated.len(), 1, "only one physics block element is defined");
        let element = populated.iter().next().expect("the block has an element");
        // Not every type can hold a speed: Halo 3's `human_tank_block` and
        // `human_jeep_block` carry differentials and an engine struct instead,
        // so a Halo 2 tank's `maximum forward speed` has no destination and is
        // reported as unmatched rather than forced somewhere wrong. Keep
        // looking for a type that does have the field.
        let Some((landed, _)) = find_real_by_key(element, "maximum forward speed") else {
            continue;
        };
        assert_eq!(
            landed, speed,
            "{} forward speed changed on the way into Halo 3",
            path.display()
        );
        checked += 1;
        break;
    }
    assert_eq!(checked, 1, "no Halo 2 vehicle with an authored forward speed was converted");
}

/// Every byte of a function curve survives being written into a byte-block
/// element and read back, at the signed width Halo 2 uses as well as the
/// unsigned one. Bytes from 128 up used to fail the signed conversion and be
/// left at 0, silently corrupting every function converted to Halo 2.
#[test]
fn every_function_byte_survives_a_signed_byte_block() {
    for field_type in [TagFieldType::CharInteger, TagFieldType::ByteInteger, TagFieldType::ShortInteger] {
        for byte in 0..=u8::MAX {
            let value = function_byte_value(field_type, byte)
                .unwrap_or_else(|| panic!("{field_type:?} refused byte {byte}"));
            let back = u8::try_from(value.integer().expect("an integer") & 0xff).unwrap();
            assert_eq!(back, byte, "{field_type:?} turned byte {byte} into {back}");
        }
    }
}

/// The Halo 2 -> Halo 3 function header splice, and that it is reversible.
///
/// A Halo 2 curve is 28 bytes and a Halo 3 one is 32; the difference is the
/// `compact_size` word Halo 3 inserted at offset 28. Promoting has to leave
/// every other byte where it was, or the curve decodes as a different
/// function — which is exactly the corruption the parse gate exists to catch.
#[test]
fn a_legacy_function_curve_gains_the_compact_size_word_and_nothing_else() {
    // A constant function of 60.1 with a 1.0/1.0 exclusion range, laid out
    // the way a real Halo 2 emitter curve is.
    let mut legacy = vec![0u8; 28];
    legacy[0] = 1;
    legacy[1] = 1;
    legacy[4..8].copy_from_slice(&60.1f32.to_le_bytes());
    legacy[20..24].copy_from_slice(&1.0f32.to_le_bytes());
    legacy[24..28].copy_from_slice(&1.0f32.to_le_bytes());

    let modern = retarget_function_bytes(&legacy, false, true).expect("28 bytes promotes");
    assert_eq!(modern.len(), 32);
    assert_eq!(&modern[..28], &legacy[..], "the original bytes must not move");
    assert_eq!(
        u32::from_le_bytes(modern[28..32].try_into().unwrap()),
        0,
        "a header-only curve has no compact block"
    );
    // The engine's decoder is the arbiter, so the promoted form must satisfy it.
    assert!(crate::TagFunction::parse(&modern).is_ok());

    // And back again, losslessly.
    assert_eq!(
        retarget_function_bytes(&modern, true, false).expect("32 bytes demotes"),
        legacy
    );

    // Trailing compact data keeps its length in the spliced word.
    let mut with_compact = legacy.clone();
    with_compact.extend_from_slice(&[7u8; 8]);
    let promoted = retarget_function_bytes(&with_compact, false, true).expect("promotes");
    assert_eq!(promoted.len(), 40);
    assert_eq!(u32::from_le_bytes(promoted[28..32].try_into().unwrap()), 8);
    assert_eq!(&promoted[32..], &[7u8; 8]);

    // Too short to be a header at all is refused rather than padded.
    assert!(retarget_function_bytes(&[0u8; 20], false, true).is_none());
}

/// A constant curve demoted to Halo 2's spelling is 28 bytes, which the
/// blob decoder refuses as too short. The parse gate has to ask the
/// modern side, or every constant and identity curve converted into
/// Halo 2 is reported as unparseable and dropped.
#[test]
fn a_constant_curve_demoted_to_halo_2_passes_the_parse_gate() {
    let mut modern = vec![0u8; 32];
    modern[0] = 1;
    modern[1] = 1;
    modern[4..8].copy_from_slice(&60.1f32.to_le_bytes());
    modern[20..24].copy_from_slice(&1.0f32.to_le_bytes());
    modern[24..28].copy_from_slice(&1.0f32.to_le_bytes());
    assert!(crate::TagFunction::parse(&modern).is_ok());
    let demoted = retarget_function_bytes(&modern, true, false).expect("demotes");
    assert_eq!(demoted.len(), 28);
    assert!(function_curve_parses(&modern, &demoted, false));
    // Into a blob, the bytes just built are the ones that must decode.
    assert!(function_curve_parses(&demoted, &modern, true));
    assert!(!function_curve_parses(&modern, &[0u8; 8], true));
}

/// Total bytes across every `data` blob in a tag.
///
/// A bitmap's pixels live in one of these, so this is "is the image still
/// here?" reduced to a number that survives the field being renamed between
/// engines.
pub fn blob_bytes(tag: &TagFile) -> usize {
    fn walk(value: TagStruct<'_>, total: &mut usize) {
        for field in value.fields() {
            if let Some(TagFieldData::Data(bytes)) = field.value() { *total += bytes.len() }
            if let Some(nested) = field.as_struct() {
                walk(nested, total);
            }
            if let Some(block) = field.as_block() {
                for index in 0..block.len() {
                    if let Some(element) = block.element(index) {
                        walk(element, total);
                    }
                }
            }
        }
    }
    let mut total = 0;
    walk(tag.root(), &mut total);
    total
}

/// An editing kit's `tags` directory, from `env_var` naming the kit root.
/// `_kit` is the kit's name, kept so call sites read as they did when this
/// also searched Steam libraries for it; kits come from the environment
/// only now.
pub fn kit_tags(env_var: &str, _kit: &str) -> Option<PathBuf> {
    let Some(root) = std::env::var_os(env_var) else {
        eprintln!("skipped: no {env_var}");
        return None;
    };
    let tags = PathBuf::from(root).join("tags");
    assert!(tags.is_dir(), "{env_var} names no kit root with a tags folder: {}", tags.display());
    Some(tags)
}

/// Tags this harness wrote itself.
///
/// `baboon_converted` lives inside the kit's own `tags` tree and sorts early,
/// so an unfiltered alphabetical scan picks a *converted* tag as the "stock"
/// source and silently measures a double conversion. That is exactly what
/// happened: scanning H3EK for `.particle` returned
/// `baboon_converted/halo2_mcc/burst_large.particle`.
pub fn is_generated_output(path: &Path) -> bool {
    path.components()
        .any(|component| component.as_os_str().eq_ignore_ascii_case("baboon_converted"))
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

/// Every file with `extension` under `root`, sorted so a scan is repeatable.
pub fn tags_with_extension(root: &Path, extension: &str) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = walk_files(root)
        .into_iter()
        .filter(|path| path.extension().and_then(|e| e.to_str()) == Some(extension))
        .filter(|path| !is_generated_output(path))
        .collect();
    out.sort();
    out
}

/// Every scalar number under `value`, keyed by cleaned field name, as
/// `(rendered value, comparable number, type name)`.
///
/// Keyed by name rather than path on purpose. Source and target paths differ
/// wherever a struct was renamed or reparented, so a path-keyed diff reports
/// the whole tag as changed and tells us nothing. A name that occurs exactly
/// once on each side is unambiguous, and that subset is large enough to catch
/// a value landing in the wrong place.
fn collect_numbers(value: TagStruct<'_>, into: &mut Vec<(String, f64, &'static str)>) {
    collect_numbers_at(value, "", into);
}

/// Walk every number under `value`, keyed by an index-qualified path of
/// cleaned field names.
///
/// Struct *names* are deliberately not part of the key — only field names —
/// because a reparented or renamed struct changes the name chain without
/// changing where the value belongs. Block indices *are* part of it, since a
/// value landing in the wrong element is exactly the failure being hunted.
fn collect_numbers_at(
    value: TagStruct<'_>,
    prefix: &str,
    into: &mut Vec<(String, f64, &'static str)>,
) {
    for field in value.fields() {
        let key = clean_field_key(field.name());
        let path = if key.is_empty() {
            prefix.to_owned()
        } else if prefix.is_empty() {
            key.clone()
        } else {
            format!("{prefix}/{key}")
        };
        if let Some(data) = field.value() {
            let number = match &data {
                TagFieldData::Real(v) | TagFieldData::Angle(v) => Some((*v as f64, "real")),
                _ => data.integer().map(|v| (v as f64, "integer")),
            };
            if let Some((number, kind)) = number
                && !key.is_empty()
            {
                into.push((path.clone(), number, kind));
            }
        }
        if let Some(child) = field.as_struct() {
            collect_numbers_at(child, &path, into);
        }
        if let Some(block) = field.as_block() {
            // A curve held as a block of bytes is measured by `curves_carried`,
            // not here. Counting its bytes as numbers makes a perfect curve
            // transfer look like total loss, because the target holds the same
            // bytes in one opaque blob with no numeric fields at all.
            if key == "data" && block.definition().struct_definition().size() == 1 {
                continue;
            }
            for (index, element) in block.iter().enumerate() {
                collect_numbers_at(element, &format!("{path}[{index}]"), into);
            }
        }
        if let Some(array) = field.as_array() {
            for (index, element) in array.iter().enumerate() {
                collect_numbers_at(element, &format!("{path}[{index}]"), into);
            }
        }
    }
}

/// Total bytes of `mapping_function` curve under `value`, counting both
/// spellings: a `data` blob declared as function data, and a block of
/// one-byte elements named `data`.
///
/// Needed because [`collect_numbers`] cannot see across the two spellings —
/// Halo 2's curve is 1,180 individually-numbered bytes and Halo 3's is one
/// opaque blob, so a number-count diff reports a *perfect* curve transfer as
/// total loss. Counting bytes is the comparison that means something.
fn curve_blobs(value: TagStruct<'_>, into: &mut Vec<Vec<u8>>) {
    for field in value.fields() {
        if field.is_function_data()
            && let Some(bytes) = field.as_data()
            && !bytes.is_empty()
        {
            into.push(bytes.to_vec());
        }
        if let Some(child) = field.as_struct() {
            curve_blobs(child, into);
        }
        if let Some(block) = field.as_block() {
            if clean_field_key(field.name()) == "data"
                && block.definition().struct_definition().size() == 1
            {
                let mut bytes = Vec::with_capacity(block.len());
                for element in block.iter() {
                    let byte = element
                        .fields()
                        .find_map(|f| f.value())
                        .and_then(|v| v.integer())
                        .unwrap_or(0);
                    bytes.push(byte as u8);
                }
                if !bytes.is_empty() {
                    into.push(bytes);
                }
                continue;
            }
            for element in block.iter() {
                curve_blobs(element, into);
            }
        }
        if let Some(array) = field.as_array() {
            for element in array.iter() {
                curve_blobs(element, into);
            }
        }
    }
}

/// `(source curves, of those that arrived verbatim in the target)`.
///
/// A byte count alone cannot answer this: the engine seeds every empty
/// `function_definition_data` field with a 32-byte default curve, so a tag
/// that transferred nothing still reports plenty of curve bytes. Matching the
/// blobs is what distinguishes a carried curve from a default one.
fn curves_carried(source: TagStruct<'_>, target: TagStruct<'_>) -> (usize, usize) {
    let mut before = Vec::new();
    curve_blobs(source, &mut before);
    let mut after = Vec::new();
    curve_blobs(target, &mut after);
    // A curve that crossed a header-layout boundary is 4 bytes longer or
    // shorter than it started, so match against both spellings.
    let carried = before
        .iter()
        .filter(|bytes| {
            let promoted = retarget_function_bytes(bytes, false, true);
            let demoted = retarget_function_bytes(bytes, true, false);
            after.iter().any(|candidate| {
                candidate == *bytes
                    || Some(candidate.clone()) == promoted
                    || Some(candidate.clone()) == demoted
            })
        })
        .count();
    (before.len(), carried)
}

/// Names that occur exactly once in `numbers`, so a diff against them is
/// unambiguous.
fn unique_numbers(
    numbers: &[(String, f64, &'static str)],
) -> HashMap<String, (f64, &'static str)> {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for (key, _, _) in numbers {
        *counts.entry(key.as_str()).or_default() += 1;
    }
    numbers
        .iter()
        .filter(|(key, _, _)| counts.get(key.as_str()) == Some(&1))
        .map(|(key, number, kind)| (key.clone(), (*number, *kind)))
        .collect()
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
            let draft = match analyze_conversion_with_templates(
                &source,
                source_game,
                target_game,
                &definitions,
                Some(&templates),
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
            if draft.report.truncated > 0 || draft.report.unsupported_source > 0 {
                eprintln!(
                    "   {:24} report: {} truncated, {} unsupported",
                    "",
                    draft.report.truncated,
                    draft.report.unsupported_source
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

/// The first real-scalar field anywhere under `value` whose cleaned name is
/// `key`, as `(f32, TagFieldType)`.
fn find_real_by_key(value: TagStruct<'_>, key: &str) -> Option<(f32, TagFieldType)> {
    for field in value.fields() {
        if clean_field_key(field.name()) == key
            && is_real_scalar(field.field_type())
            && let Some(number) = field.value().as_ref().and_then(real_value)
        {
            return Some((number, field.field_type()));
        }
        if let Some(child) = field.as_struct()
            && let Some(found) = find_real_by_key(child, key)
        {
            return Some(found);
        }
        if let Some(block) = field.as_block() {
            for element in block.iter() {
                if let Some(found) = find_real_by_key(element, key) {
                    return Some(found);
                }
            }
        }
        if let Some(array) = field.as_array() {
            for element in array.iter() {
                if let Some(found) = find_real_by_key(element, key) {
                    return Some(found);
                }
            }
        }
    }
    None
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

/// Every reviewed drop has to resolve to a real field, by the same path the
/// converter will report it under.
///
/// This is the test the first attempt needed and did not have. The rules
/// were written with bare field names — `additional flags` — while the
/// converter reports `definitions/skeleton nodes[0]/additional flags`, so
/// nothing matched and every animation graph with a non-default node flag
/// refused. A real 167 MB Halo Reach graph found that; a schema walk finds
/// it in milliseconds, on CI, without a kit.
///
/// Element indices are stripped before comparison, which is what lets one
/// rule cover a field inside a block of 2,136 elements.
#[test]
fn every_accepted_drop_resolves_along_the_path_the_converter_reports() {
    let catalog = ConversionMappingCatalog::load().unwrap();
    let definitions = locate_definitions_root();
    assert!(
        !catalog.accepted_field_drops.is_empty(),
        "the animation graph rules should be here",
    );

    for rule in &catalog.accepted_field_drops {
        for game in &rule.source_games {
            let path = definitions.join(game).join(format!("{}.json", rule.group));
            // A misspelled group would otherwise skip every check below.
            assert!(path.is_file(), "{game} declares no {} group for this rule", rule.group);
            let tag = TagFile::new(&path)
                .unwrap_or_else(|error| panic!("build {game}/{}: {error}", rule.group));
            assert!(
                schema_path_resolves(tag.definitions().root_struct(), &rule.source_path),
                "{game}/{}: `{}` does not resolve; the converter would report a different path and this rule would never fire",
                rule.group,
                rule.source_path,
            );
        }
        // And it must genuinely be absent on the far side, or the rule is
        // hiding a conversion failure rather than recording a known loss.
        for game in &rule.target_games {
            let path = definitions.join(game).join(format!("{}.json", rule.group));
            if !path.is_file() {
                continue;
            }
            let tag = TagFile::new(&path).unwrap();
            assert!(
                !schema_path_resolves(tag.definitions().root_struct(), &rule.source_path),
                "{game}/{} does declare `{}`, so it is not a drop",
                rule.group,
                rule.source_path,
            );
        }
    }
}

/// An accepted *payload* drop must name a blob both sides really declare.
///
/// The mirror image of the check above, and the reason the two sections are
/// separate. If the target does not declare the field, the loss is an
/// ordinary field drop and belongs in `accepted_field_drops` where the
/// absence is verified; if it does, the blob is being dropped despite having
/// somewhere to go, and that is the claim this section makes. A rule in the
/// wrong list would be checked against the wrong invariant and pass.
#[test]
fn every_accepted_payload_drop_names_a_blob_both_sides_declare() {
    let catalog = ConversionMappingCatalog::load().unwrap();
    let definitions = locate_definitions_root();
    for rule in &catalog.accepted_payload_drops {
        for (role, games) in [
            ("source", &rule.source_games),
            ("target", &rule.target_games),
        ] {
            for game in games {
                let path = definitions.join(game).join(format!("{}.json", rule.group));
                if !path.is_file() {
                    // Only a target game may lack the group; a source game
                    // without it means the group is misspelled and the
                    // rule can never fire.
                    assert_ne!(role, "source", "{game} declares no {} group for this rule", rule.group);
                    continue;
                }
                let tag = TagFile::new(&path)
                    .unwrap_or_else(|error| panic!("build {game}/{}: {error}", rule.group));
                assert!(
                    schema_path_resolves(tag.definitions().root_struct(), &rule.source_path),
                    "{game}/{} ({role}) does not declare `{}` \u{2014} that is an ordinary \
                     field drop, so the rule belongs in accepted_field_drops where its \
                     absence gets checked",
                    rule.group,
                    rule.source_path,
                );
            }
        }
    }
}

/// A declared flattening must name a struct the source has and the target
/// does not, and every named field in it must have a home one level up on
/// the target. A rule for a struct the target also declares would be
/// hiding a plain match; a child with no home would be lifted nowhere.
#[test]
fn every_flattened_struct_lands_whole_on_the_target() {
    let catalog = ConversionMappingCatalog::load().unwrap();
    let definitions = locate_definitions_root();
    for rule in &catalog.flattened_structs {
        for source_game in &rule.source_games {
            let path = definitions.join(source_game).join(format!("{}.json", rule.group));
            let source = TagFile::new(&path)
                .unwrap_or_else(|error| panic!("build {source_game}/{}: {error}", rule.group));
            let source_root = source.definitions().root_struct();
            assert!(
                schema_path_resolves(source_root, &rule.source_path),
                "{source_game}/{}: `{}` does not resolve",
                rule.group,
                rule.source_path,
            );
            let children: Vec<String> = source
                .root()
                .field_path(&rule.source_path)
                .and_then(|field| field.as_struct())
                .expect("a flattened path names a struct")
                .fields()
                .map(|field| clean_field_key(field.name()))
                .filter(|key| !key.is_empty())
                .collect();
            let parent = rule.source_path.rsplit_once('/').map_or("", |(parent, _)| parent);
            for target_game in &rule.target_games {
                let path = definitions.join(target_game).join(format!("{}.json", rule.group));
                let target = TagFile::new(&path).unwrap();
                let target_root = target.definitions().root_struct();
                assert!(
                    !schema_path_resolves(target_root, &rule.source_path),
                    "{target_game}/{} declares `{}` itself, so it is not flattened",
                    rule.group,
                    rule.source_path,
                );
                for child in &children {
                    let home = if parent.is_empty() {
                        child.clone()
                    } else {
                        format!("{parent}/{child}")
                    };
                    assert!(
                        schema_path_resolves(target_root, &home),
                        "{target_game}/{} has no `{home}` for `{}/{child}`",
                        rule.group,
                        rule.source_path,
                    );
                }
            }
        }
    }
}

/// Walk a `/`-separated field path through a schema, descending containers.
fn schema_path_resolves(root: crate::TagStructDefinition<'_>, path: &str) -> bool {
    schema_path_field_type(root, path).is_some()
}

/// The type of the field `path` names in a schema, or `None` when it does
/// not resolve.
fn schema_path_field_type(root: crate::TagStructDefinition<'_>, path: &str) -> Option<TagFieldType> {
    let mut current = root;
    let segments: Vec<String> = crate::TagFieldPath::parse(path)
        .strip_node_indices()
        .to_string()
        .split('/')
        .filter(|segment| !segment.is_empty())
        .map(str::to_owned)
        .collect();
    let (last, parents) = segments.split_last()?;
    for segment in parents {
        let next = current.fields().find_map(|field| {
            (clean_field_key(field.name()) == clean_field_key(segment))
                .then(|| {
                    field
                        .as_struct()
                        .or_else(|| field.as_block().map(|b| b.struct_definition()))
                        .or_else(|| field.as_array().map(|a| a.struct_definition()))
                        .or_else(|| field.as_resource().map(|r| r.struct_definition()))
                })
                .flatten()
        })?;
        current = next;
    }
    current
        .fields()
        .find(|field| clean_field_key(field.name()) == clean_field_key(last))
        .map(|field| field.field_type())
}

/// A real Halo Reach animation graph, off disk, with its animation payload
/// in it. Self-skips without HREK, so a green run here proves less than it
/// looks — check for the skip line.
///
/// The schema-built test above cannot cover this: `TagFile::new` produces
/// null resources, and the entire question is whether a *populated* one
/// crosses.
#[test]
fn a_real_hrek_animation_graph_carries_its_payload_into_campaign_evolved() {
    let Some(reach) = kit_tags("BLAM_TEST_HREK", "HREK") else { return };
    let source_path = &reach.join(
        "cinematics/052lb_reflection/objects/052lb_reflection_030/elevator_1.model_animation_graph",
    );
    if !source_path.is_file() {
        eprintln!("skipping: {} is not in the HREK kit", source_path.display());
        return;
    }
    let definitions = locate_definitions_root();
    let source = TagFile::read(source_path).expect("read the HREK animation graph");

    let resources_in = count_non_null_resources(source.root());
    assert!(
        resources_in > 0,
        "this fixture must actually carry a payload, or the assertions below \
         are 0 == 0 and prove nothing",
    );
    let draft = analyze_conversion(
        &source,
        "haloreach_mcc",
        CAMPAIGN_EVOLVED_GAME,
        &definitions,
        None,
    )
    .unwrap_or_else(|error| panic!("a real Reach animation graph must convert: {error}"));

    assert_eq!(
        draft.report.transferred_resources, resources_in,
        "every pageable resource the source carried has to arrive; the payload \
         is most of what an animation graph is",
    );
    let bytes = draft.tag.write_to_bytes().expect("serialize the converted graph");
    let reopened = TagFile::read_from_bytes(&bytes).expect("read it back");
    assert_eq!(
        count_non_null_resources(reopened.root()),
        resources_in,
        "the resources survived the write",
    );
}

fn count_non_null_resources(structure: TagStruct<'_>) -> usize {
    structure
        .fields()
        .map(|field| {
            let here = field
                .as_resource()
                .is_some_and(|resource| !matches!(resource.kind(), TagResourceKind::Null))
                as usize;
            let nested = field.as_struct().map(count_non_null_resources).unwrap_or(0)
                + field
                    .as_block()
                    .map(|block| block.iter().map(count_non_null_resources).sum())
                    .unwrap_or(0)
                + field
                    .as_array()
                    .map(|array| array.iter().map(count_non_null_resources).sum())
                    .unwrap_or(0);
            here + nested
        })
        .sum()
}

#[test]
fn real_h3_animation_payload_is_rejected_instead_of_written_incomplete() {
    let (Some(h3), Some(reach)) = (kit_tags("BLAM_TEST_H3EK", "H3EK"), kit_tags("BLAM_TEST_HREK", "HREK"))
    else {
        eprintln!("skipping: needs H3EK and HREK");
        return;
    };
    let source_path = &h3.join("fx/null_object/null_up/null_up.model_animation_graph");
    let target_root = reach.as_path();
    if !source_path.is_file() {
        eprintln!("skipping: H3EK ships no {}", source_path.display());
        return;
    }
    let definitions = locate_definitions_root();
    let source = TagFile::read(source_path).unwrap();
    let error = analyze_conversion(
        &source,
        "halo3_mcc",
        "haloreach_mcc",
        &definitions,
        Some(target_root),
    )
    .err()
    .expect("unsafe animation graph must not produce a draft");
    assert!(
        error.contains("model_animation_graph conversion would lose"),
        "unexpected animation safety error: {error}"
    );
}

/// A reference drop is only ever asked about a tag reference, so a rule
/// naming any other kind of field can never fire; and the target must
/// really lack the field, or the rule hides a conversion failure. A
/// particle `shader` rule once passed every other check while being a
/// `custom` field that every target also declares.
#[test]
fn every_reference_drop_names_a_source_reference_the_target_lacks() {
    let catalog = ConversionMappingCatalog::load().unwrap();
    let definitions = locate_definitions_root();
    assert!(!catalog.reference_drops.is_empty());
    for rule in &catalog.reference_drops {
        for game in &rule.source_games {
            let path = definitions.join(game).join(format!("{}.json", rule.group));
            assert!(path.is_file(), "{game} declares no {} group for this rule", rule.group);
            let tag = TagFile::new(&path).unwrap();
            assert_eq!(
                schema_path_field_type(tag.definitions().root_struct(), &rule.source_path),
                Some(TagFieldType::TagReference),
                "{game}/{}: `{}` is not a tag reference, so this rule can never fire",
                rule.group,
                rule.source_path,
            );
        }
        for game in &rule.target_games {
            let path = definitions.join(game).join(format!("{}.json", rule.group));
            if !path.is_file() {
                continue;
            }
            let tag = TagFile::new(&path).unwrap();
            assert!(
                !schema_path_resolves(tag.definitions().root_struct(), &rule.source_path),
                "{game}/{} does declare `{}`, so it is not a drop",
                rule.group,
                rule.source_path,
            );
        }
    }
}

#[test]
fn catalogued_legacy_model_reference_drop_is_one_way() {
    let catalog = ConversionMappingCatalog::load().unwrap();
    {
        let (group, field) = ("model", "lod_render_model");
        assert!(
            catalog
                .reference_drop_reason(group, "halo3_mcc", "haloreach_mcc", field,)
                .is_some()
        );
        assert!(
            catalog
                .reference_drop_reason(group, "haloreach_mcc", "halo3_mcc", field,)
                .is_none()
        );
    }
}

// The folder-conversion worker test stayed in the editor alongside
// run_folder_conversion_job: walking a folder, deciding destinations and
// reporting progress to the UI thread is workflow, not conversion.
