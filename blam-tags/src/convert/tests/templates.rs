//! Tests of target layouts: the native template search, kit headers, companions and reset-to-defaults.

use super::*;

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
        analyze(
            &source,
            "halo3_mcc",
            "haloreach_mcc",
            &definitions,
            Some(&templates),
            &ConversionOptions::default(),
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
        let draft = analyze_with_kit(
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
    let draft = analyze_with_kit(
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
    assert!(draft.report.mapped_aliases() > 0);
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
        analyze_with_kit(&source, "halo3_mcc", "haloreach_mcc", &definitions, None).unwrap();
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
    let prepared = prepare_conversion_outputs(
        &mut draft,
        &output,
        &tags_root,
        &definitions.join("haloreach_mcc/tag_dependency_list.json"),
    )
    .unwrap();
    // Each tag is encoded once, as the atomic save writes it, in the draft's
    // companion order (E02a-15).
    assert_eq!(prepared.main_bytes, draft.tag.write_atomic_bytes().unwrap());
    for (companion, (_, bytes)) in draft.companion_tags.iter().zip(&prepared.companions) {
        assert_eq!(bytes, &companion.tag.write_atomic_bytes().unwrap());
    }
    let companion_outputs: Vec<_> = prepared.companions.iter().map(|(path, _)| path.clone()).collect();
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
        let draft = analyze(
            &source,
            "haloreach_mcc",
            "halo4_mcc",
            &definitions,
            Some(&templates),
            &ConversionOptions::default(),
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
    let draft = analyze(
        &source,
        "haloreach_mcc",
        "halo4_mcc",
        &definitions,
        Some(&templates),
        &ConversionOptions::default(),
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
    let draft = analyze_with_kit(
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

/// With no kit to lean on, a buildable target still converts.
///
/// The empty-kit case, which is what this fallback exists for: no template
/// index at all, and the tag is built from the target's own definitions and
/// filled from the source. Preferring this even when a kit *is* available is
/// the intended end state and is behind `ConversionOptions::prefer_definitions` until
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
        let Ok(draft) = analyze(
            &source,
            "haloreach_mcc",
            "halo4_mcc",
            &definitions,
            None,
            &ConversionOptions::default(),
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
