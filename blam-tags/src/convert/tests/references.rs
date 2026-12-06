//! Tests of reference fidelity.

use super::*;

/// One element's reported loss does not explain the same field's loss in
/// another element; an issue on the whole block, or the same element, does.
#[test]
fn an_issue_explains_a_lost_reference_only_in_its_own_element() {
    let lost = reference_issue_path("attachments[5]/type");
    assert!(!issue_explains(&reference_issue_path("attachments[0]/type"), &lost));
    assert!(issue_explains(&reference_issue_path("attachments[5]/type"), &lost));
    assert!(issue_explains(&reference_issue_path("Attachments"), &lost));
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
        analyze_with_kit(&source, "halo3_mcc", "haloreach_mcc", &definitions, None).unwrap();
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
fn particle_downport_rejects_unmatched_material_reference() {
    let definitions = locate_definitions_root();
    let tags_root = scratch("particle_downport");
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

    let draft = analyze_with_kit(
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
    assert!(draft.report.dropped_references() > 0);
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
        &[],
        &mut report,
    )
    .unwrap_err();
    assert!(error.contains("objects\\test\\icon"));
}

/// The check counts references per tag, not just whether the tag turns up
/// somewhere: a source naming one tag at two fields, converted to a target
/// that names it at only one, has lost one, and with no issue to explain it
/// that is refused. As a set the second field's loss passed, hidden by the
/// first; with both arriving it passes.
#[test]
fn reference_fidelity_counts_a_tag_named_at_two_fields() {
    let definitions = locate_definitions_root();
    let source_groups = GameTagIndex::load(&definitions, "halo3_mcc").unwrap();
    let target_groups = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let shared = || {
        TagFieldData::TagReference(TagReferenceData {
            group_tag_and_name: Some((u32::from_be_bytes(*b"effe"), "objects\\test\\shared".to_owned())),
        })
    };
    // Set the first `count` root-level tag references of `tag` to the shared tag.
    let seed = |tag: &mut TagFile, count: usize| {
        let ordinals: Vec<usize> = tag
            .root()
            .fields()
            .enumerate()
            .filter(|(_, field)| field.field_type() == TagFieldType::TagReference)
            .map(|(ordinal, _)| ordinal)
            .take(count)
            .collect();
        assert_eq!(ordinals.len(), count, "the weapon has {count} root-level references");
        for ordinal in ordinals {
            tag.root_mut().field_at_mut(ordinal).unwrap().set(shared()).unwrap();
        }
    };
    let mut source = TagFile::new(definitions.join("halo3_mcc/weapon.json")).unwrap();
    seed(&mut source, 2);
    let catalog = ConversionMappingCatalog::load().unwrap();
    let check_merged = |target: &TagFile, merged: &[String]| {
        let mut report = TagConversionReport::default();
        validate_reference_fidelity(
            ReferenceSide { tag: &source, game: "halo3_mcc", groups: &source_groups },
            ReferenceSide { tag: target, game: "haloreach_mcc", groups: &target_groups },
            "weapon",
            catalog,
            merged,
            &mut report,
        )
    };
    let check = |target: &TagFile| check_merged(target, &[]);

    let mut one = TagFile::new(definitions.join("haloreach_mcc/weapon.json")).unwrap();
    seed(&mut one, 1);
    let error = check(&one).expect_err("one of two references was lost");
    assert!(error.contains("objects\\test\\shared"), "{error}");
    assert!(error.contains("1 of these 2 did not arrive"), "{error}");
    // A reshape that folded the second field into the first says so, and the
    // one arrival then covers both; naming some other field covers nothing.
    let mut paths = Vec::new();
    collect_reference_values(source.root(), "", &mut paths);
    let second = paths[1].field_path.clone();
    check_merged(&one, &[second]).expect("the second field was folded into the first");
    check_merged(&one, &["melee damage parameters/2nd hit melee damage".to_owned()])
        .expect_err("a fold elsewhere does not explain this loss");

    let mut both = TagFile::new(definitions.join("haloreach_mcc/weapon.json")).unwrap();
    seed(&mut both, 2);
    check(&both).expect("both references arrived");
}
