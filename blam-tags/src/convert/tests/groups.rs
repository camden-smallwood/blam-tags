//! Tests of group resolution and struct pairing.

use super::*;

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
fn missing_target_group_is_rejected() {
    let root = locate_definitions_root();
    let source = TagFile::new(root.join("halo3_mcc/gui_button_key_definition.json")).unwrap();
    let error = analyze_with_kit(&source, "halo3_mcc", "haloreach_mcc", &root, None)
        .err()
        .expect("group should be absent");
    assert!(error.contains("has no gui_button_key_definition tag group"));
}

// `fingerprint_changes_with_source_edits` stayed in the editor with
// `tag_fingerprint`: hashing a tag to notice a stale preview is a UI staleness
// concern, not something conversion decides, and it is the only reason the
// converter ever pulled in a hashing crate.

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
        kit_tags("BLAM_TEST_HREK"),
        kit_tags("BLAM_TEST_H4EK"),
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

    let groups = GameTagIndex::load(&definitions, "halo4_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&h4, &groups);
    // The first contrail with entries whose conversion is not refused for a
    // parameter `tracer_base` does not declare (an `alpha_map` or `palette`
    // has no home in a Halo 4 tracer, and that refusal is the converter's
    // verdict, not the rename under test failing).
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
            if entries(&tag, "contrails") == 0 {
                return None;
            }
            let result =
                analyze(&tag, "haloreach_mcc", "halo4_mcc", &definitions, Some(&templates), &ConversionOptions::default());
            match result {
                Err(error) if refused_for_an_undeclared_material_parameter(&error) => None,
                result => Some((path, tag, result)),
            }
        });
    let Some((path, source, result)) = picked else {
        eprintln!("skipping: no HREK contrail_system with entries");
        return;
    };
    let source_entries = entries(&source, "contrails");
    let draft = result.unwrap_or_else(|error| panic!("{}: {error}", path.display()));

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
    // `profile secondary alpha` is Halo 4's `profile alpha2` (a catalog
    // rename), so its authored curve lands there rather than being lost; and
    // emission rate, a drop the catalog reviewed, is reported per field
    // instead of refusing the tag as an unhomed data blob would.
    let curve = |tag: &TagFile, block: &str, field: &str| -> Option<Vec<u8>> {
        let element = tag
            .root()
            .fields()
            .find(|f| clean_field_key(f.name()) == block)?
            .as_block()?
            .element(0)?;
        let property = element.fields().find(|f| clean_field_key(f.name()) == field)?.as_struct()?;
        let mapping = property.fields().find(|f| clean_field_key(f.name()) == "mapping")?.as_struct()?;
        let data = mapping.fields().find(|f| clean_field_key(f.name()) == "data")?;
        match data.value() {
            Some(TagFieldData::Data(bytes)) => Some(bytes),
            _ => None,
        }
    };
    assert_eq!(
        curve(&draft.tag, "tracers", "profile alpha2"),
        curve(&source, "contrails", "profile secondary alpha"),
        "{}: the secondary alpha curve carries into profile alpha2",
        path.display()
    );
    let reported = |name: &str| draft.report.issues.iter().any(|issue| issue.path.contains(name));
    // (Its input variable may still report a state Halo 4 lacks; the curve
    // itself is not lost.)
    assert!(!reported("profile secondary alpha/mapping"), "{}: a renamed field is not a loss", path.display());
    if curve(&source, "contrails", "emission rate").is_some_and(|bytes| !bytes.is_empty()) {
        assert!(reported("emission rate/mapping/data"), "{}: the reviewed drop is still reported", path.display());
    }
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
        kit_tags("BLAM_TEST_HCEEK"),
        kit_tags("BLAM_TEST_H2EK"),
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
    let draft = analyze_with_kit(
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
