//! Tests of compiled-script stripping and the runtime safety checks.

use super::*;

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
        kit_tags("BLAM_TEST_H2EK"),
        kit_tags("BLAM_TEST_H3EK"),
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
    let draft = analyze(
        &source,
        "halo2_mcc",
        "halo3_mcc",
        &definitions,
        Some(&templates),
        &ConversionOptions::default(),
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
        kit_tags("BLAM_TEST_HCEEK"),
        kit_tags("BLAM_TEST_H2EK"),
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
    let draft = analyze(
        &source,
        "haloce_mcc",
        "halo2_mcc",
        &definitions,
        Some(&templates),
        &ConversionOptions::default(),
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

    let error = analyze_with_kit(&source, "halo3_mcc", "haloreach_mcc", &definitions, None)
        .err()
        .unwrap();
    assert!(error.contains("light conversion would lose 1 meaningful"));
    assert!(error.contains("percent spherical"));
}

/// An unhomed data blob refuses the tag unless the catalog reviewed its loss.
///
/// The contrail_system -> tracer_system rename reviewed Halo 4's dropped
/// emission rate, so its curve is reported rather than refused; a blob under
/// a field no rule names still refuses.
#[test]
fn a_reviewed_drop_exempts_its_data_blob_from_the_payload_refusal() {
    let verdict = |path: &str| {
        let mut verdict = None;
        with_bare_context("contrail_system", "haloreach_mcc", "halo4_mcc", |context| {
            context.payloads_left_behind.push(path.to_owned());
            verdict = Some(validate_critical_runtime_safety(context, LossPolicy::FailClosed));
        });
        verdict.expect("the body ran")
    };
    assert!(verdict("contrails[0]/emission rate/mapping/data").is_ok(), "a reviewed drop is not refused");
    let error = verdict("contrails[0]/profile intensity/mapping/data").expect_err("an unreviewed blob refuses");
    assert!(error.contains("profile intensity"), "{error}");
}

/// A render-method parameter left with no home refuses the tag unless the
/// catalog reviewed its loss.
///
/// Seeding records a parameter Halo 4's decal material does not declare at
/// its source element path; a reviewed drop covering that path (here the
/// whole render-method parameter block) lets the tag through, and the same
/// parameter with no rule refuses it, naming the parameter.
#[test]
fn a_reviewed_drop_exempts_an_undeclared_material_parameter() {
    const PARAMETER: &str = "decals[0]/actual shader?/parameters[1]";
    let verdict = |catalog: &ConversionMappingCatalog| {
        let mut verdict = None;
        with_bare_context_and_catalog("decal_system", "haloreach_mcc", "halo4_mcc", catalog, |context| {
            context.parameters_left_behind.push((PARAMETER.to_owned(), "palette".to_owned()));
            verdict = Some(validate_critical_runtime_safety(context, LossPolicy::FailClosed));
        });
        verdict.expect("the body ran")
    };
    let shipped = ConversionMappingCatalog::parse().expect("the shipped catalog");
    let error = verdict(&shipped).expect_err("an unreviewed parameter refuses");
    assert!(error.contains("palette at decals[0]/actual shader?/parameters[1]"), "{error}");

    let mut reviewed = ConversionMappingCatalog::parse().expect("the shipped catalog");
    reviewed.accepted_field_drops.push(
        serde_json::from_value(serde_json::json!({
            "group": "decal_system",
            "source_games": ["haloreach_mcc"],
            "target_games": ["halo4_mcc"],
            "source_path": "decals/actual shader?/parameters",
            "reason": "test",
        }))
        .expect("a drop rule"),
    );
    assert!(verdict(&reviewed).is_ok(), "a reviewed drop is not refused");
}
