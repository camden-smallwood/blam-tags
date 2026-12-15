//! Tests of the conversion-mapping catalog: its rules, their scopes, and the drops it accepts.

use super::*;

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
            let Ok(layout) = crate::tag_files::tag_group_layout::TagLayout::from_json(&definition) else { continue };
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

/// A one-element synthetic group, `flatten_probe`, whose root is `fields`
/// (each `(type, name)`, a struct naming `flash`), with a `flash` struct of
/// two reals, `duration` and `lost`. Written under `dir` as `file`.
fn flatten_probe_schema(dir: &Path, file: &str, guid: u32, fields: &[(&str, &str)]) -> TagFile {
    let mut root_fields: Vec<serde_json::Value> = fields
        .iter()
        .map(|&(kind, name)| match kind {
            "struct" => serde_json::json!({"type": "struct", "name": name, "definition": "flash"}),
            _ => serde_json::json!({"type": kind, "name": name}),
        })
        .collect();
    root_fields.push(serde_json::json!({"type": "terminator", "name": null}));
    let size = fields.iter().map(|&(kind, _)| if kind == "struct" { 8 } else { 4 }).sum::<usize>();
    let schema = serde_json::json!({
        "name": "flatten_probe",
        "tag": "flpr",
        "version": 1,
        "flags": 0,
        "block": "root_block",
        "blocks": {"root_block": {"max_count": 1, "max_count_string": "1", "struct": "root"}},
        "structs": {
            "root": {"guid": format!("{guid:032x}"), "size": size, "size_string": "", "flags": 0, "fields": root_fields},
            "flash": {
                "guid": format!("{:032x}", guid + 1),
                "size": 8,
                "size_string": "",
                "flags": 0,
                "fields": [
                    {"type": "real", "name": "duration"},
                    {"type": "real", "name": "lost"},
                    {"type": "terminator", "name": null}
                ]
            }
        },
    });
    let path = dir.join(format!("{file}.json"));
    std::fs::write(&path, serde_json::to_vec(&schema).unwrap()).unwrap();
    TagFile::new(&path).unwrap_or_else(|error| panic!("build {}: {error}", path.display()))
}

/// The flattening mechanism, driven through a synthetic pair because no
/// shipped pair needs a rule: a source `screen flash` struct the target keeps
/// one level up. With the rule declared, its `duration` lands in the target's
/// root `duration` and its `lost`, which has no home, is reported on its own;
/// without it, the struct is not opened and the target's `duration` keeps its
/// default.
#[test]
fn a_declared_flattened_struct_lifts_its_children_one_level_up() {
    let dir = scratch("flattened_struct");
    let mut source = flatten_probe_schema(&dir, "source", 0x10, &[("struct", "screen flash"), ("real", "scale")]);
    {
        let mut root = source.root_mut();
        root.field_path_mut("screen flash/duration").unwrap().set(TagFieldData::Real(2.5)).unwrap();
        root.field_path_mut("screen flash/lost").unwrap().set(TagFieldData::Real(7.0)).unwrap();
        root.field_path_mut("scale").unwrap().set(TagFieldData::Real(3.0)).unwrap();
    }
    let convert = |catalog: &ConversionMappingCatalog| {
        let mut target = flatten_probe_schema(&dir, "target", 0x20, &[("real", "duration"), ("real", "scale")]);
        let mut issues = Vec::new();
        with_bare_context_and_catalog("flatten_probe", "halo2_mcc", "halo3_mcc", catalog, |context| {
            convert_struct(source.root(), target.root_mut(), "", true, context);
            issues = context.report.issues.iter().map(|issue| issue.path.clone()).collect();
        });
        let root = target.root();
        (root.read_real("duration"), root.read_real("scale"), issues)
    };

    let mut declared = ConversionMappingCatalog::parse().unwrap();
    declared.flattened_structs.push(
        serde_json::from_value(serde_json::json!({
            "group": "flatten_probe",
            "source_games": ["halo2_mcc"],
            "target_games": ["halo3_mcc"],
            "source_path": "screen flash",
            "reason": "a synthetic pair for the mechanism's own test",
        }))
        .unwrap(),
    );
    let (duration, scale, issues) = convert(&declared);
    assert_eq!((duration, scale), (Some(2.5), Some(3.0)), "the child lands one level up");
    assert!(issues.iter().any(|path| path == "screen flash/lost"), "the homeless child is reported: {issues:?}");
    assert!(!issues.iter().any(|path| path == "screen flash/duration"), "the lifted child is not reported: {issues:?}");

    // An unmatched struct's dropped values are reported leaf by leaf, at
    // each child's own path (`record_unmatched_field_values`), so without
    // the rule both children are reported dropped and nothing is placed.
    let (duration, scale, issues) = convert(ConversionMappingCatalog::load().unwrap());
    assert_eq!((duration, scale), (Some(0.0), Some(3.0)), "without the rule nothing is lifted");
    for child in ["screen flash/duration", "screen flash/lost"] {
        assert!(issues.iter().any(|path| path == child), "an unopened struct's child {child} is reported dropped: {issues:?}");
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
