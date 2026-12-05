use super::{analyze_with_kit, kit_tags};
use crate::convert::*;

/// A converted particle must carry the format version the kit writes.
///
/// Halo Reach's particle root has `version!`, which Halo 3 has no counterpart
/// for. Engine-managed fields were zeroed along with everything else when the
/// kit-authored template was cleared, so a converted particle claimed version
/// 0 — a value nothing ships (24 of 25 shipped HREK particles carry 2, one
/// carries 1) — and the Reach mod tools crashed on it.
///
/// The template is a tag the kit itself wrote, so for a field the source
/// cannot speak to, its answer is the best one available. Same reasoning
/// `apply_editing_kit_mcc_header` already records for the file header.
#[test]
fn a_particle_converted_into_reach_keeps_an_initialised_version() {
    let (Some(h3), Some(reach)) = (
        kit_tags("BLAM_TEST_H3EK"),
        kit_tags("BLAM_TEST_HREK"),
    ) else {
        eprintln!("skipping: needs H3EK and HREK");
        return;
    };
    let definitions = locate_definitions_root();
    let Some(path) = super::tags_with_extension(&h3, "particle").into_iter().next()
    else {
        eprintln!("skipping: H3EK ships no particle");
        return;
    };
    let source = TagFile::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let draft = analyze_with_kit(
        &source,
        "halo3_mcc",
        "haloreach_mcc",
        &definitions,
        Some(reach.as_path()),
    )
    .unwrap_or_else(|error| panic!("{}: {error}", path.display()));

    let version = draft
        .tag
        .root()
        .fields()
        .find(|field| clean_field_key(field.name()) == "version")
        .and_then(|field| field.value())
        .and_then(|value| match value {
            TagFieldData::CharInteger(value) => Some(value),
            _ => None,
        })
        .expect("Reach's particle root declares `version`");
    assert_ne!(
        version, 0,
        "{}: a converted particle claims version 0, which no shipped Reach particle uses and which crashes the mod tools",
        path.display()
    );

    // And the render method has to be there. A shipped Reach particle's
    // `actual shader?` points `definition*` at a render_method_definition
    // tag; Halo 3 keeps its render method inline under other names and
    // cannot supply that reference, so it comes from the kit template.
    // Without it the tag has no shader at all and the mod tools crash.
    let shader = draft
        .tag
        .root()
        .fields()
        .find(|field| clean_field_key(field.name()).starts_with("actual shader"))
        .and_then(|field| field.as_struct())
        .expect("Reach's particle root declares `actual shader?`");
    let definition = shader
        .fields()
        .find(|field| clean_field_key(field.name()) == "definition")
        .and_then(|field| field.value());
    assert!(
        matches!(
            definition,
            Some(TagFieldData::TagReference(ref reference))
                if reference.group_tag_and_name.is_some()
        ),
        "{}: the converted particle has no render-method definition ({definition:?})",
        path.display()
    );
}

/// A tag whose payload cannot cross must not be written at all.
///
/// All three of these were found by converting real Halo 2 tags and opening
/// the results in the target kit:
///
/// - `.shader` opened in Guerilla as "not a valid tag". Halo 2 authors a
///   shader as a template plus a parameter/postprocess table; Halo 3 replaced
///   the system with a render method, and the two roots share exactly one
///   field name out of 16 and 2. The converted tag carried a name and nothing
///   else.
/// - `.bitmap` came across with no image data, and the same bitmap **crashed**
///   the Reach mod tools, because metadata promising mipmaps with no pixels
///   behind them reads off the end.
///
/// The shader is still refused: nothing in a field-level mapping can rebuild a
/// render method from a template reference.
///
/// The bitmap is no longer refused *into Halo 3*, and this test now pins the
/// better guarantee. The original diagnosis — "opaque bytes only copy when both
/// struct GUIDs match, and every Halo 2 GUID is zero" — was the mechanism, but
/// the conclusion drawn from it was wrong: a native H3EK bitmap keeps its pixels
/// in the same `processed pixel data` blob (699,052 bytes in one), so the bytes
/// *can* cross once the payload-definition rename is declared. What must still
/// be refused is Halo 2 straight to Reach: that is the version that crashed the
/// Reach mod tools (Reach's `bitmap_data_block_def` does still declare
/// `pixels offset`, so the cause is not a missing field), and going through
/// Halo 3 is the route that works.
#[test]
fn a_halo_2_bitmap_or_shader_is_refused_rather_than_written_unusable() {
    let Some(h2) = kit_tags("BLAM_TEST_H2EK") else {
        eprintln!("skipping: needs H2EK (set BLAM_TEST_H2EK)");
        return;
    };
    let definitions = locate_definitions_root();
    for (group, fourcc, expected, targets) in [
        // Into Halo 3 a bitmap now carries its pixels, so only the direct hop
        // to Reach is refused.
        ("bitmap", "bitm", "explicitly incompatible", &["haloreach_mcc"][..]),
        ("shader", "shad", "explicitly incompatible", &["halo3_mcc", "haloreach_mcc"][..]),
    ] {
        let group_tag = crate::parse_group_tag(fourcc).expect("a group tag");
        // A bitmap with an empty `processed pixel data` has no payload to
        // lose, so it proves nothing — find one that actually carries bytes.
        let mut chosen = None;
        for candidate in super::tags_with_extension(&h2, group) {
            let Ok(tag) = read_tag_for_conversion(
                &candidate,
                Some("halo2_mcc"),
                Some(definitions.as_path()),
                group_tag,
            ) else {
                continue;
            };
            if group != "bitmap" || has_nonempty_data(tag.root()) {
                chosen = Some((candidate, tag));
                break;
            }
        }
        let Some((path, source)) = chosen else {
            eprintln!("skipping {group}: no H2EK {group} carries a payload");
            continue;
        };
        for target in targets {
            let error = analyze_with_kit(
                &source,
                "halo2_mcc",
                target,
                &definitions,
                None,
            )
            .err()
            .unwrap_or_else(|| {
                panic!(
                    "{}: halo2_mcc -> {target} {group} produced a draft; it would not load",
                    path.display()
                )
            });
            assert!(
                error.contains(expected),
                "{group} -> {target}: expected a {expected:?} refusal, got {error}"
            );
        }
    }
}

/// A renamed tag class is resolved, and then checked against what the
/// target field accepts.
///
/// Halo 2 calls the class `contrail`; Halo 3 renamed it to `contrail_system`.
/// An H2 projectile's attachment points at one, but Halo 3's attachment
/// `type` field allows only `ligh`, `effe`, `lsnd` and `lens`, so the
/// reference cannot land there and is reported as dropped. Found by
/// inspecting a converted `battle_rifle_bullet.projectile`.
#[test]
fn an_h2_attachment_contrail_is_reported_rather_than_written_where_halo_3_refuses_it() {
    let (Some(h2), Some(h3)) = (
        kit_tags("BLAM_TEST_H2EK"),
        kit_tags("BLAM_TEST_H3EK"),
    ) else {
        eprintln!("skipping: needs H2EK and H3EK (set BLAM_TEST_H2EK / BLAM_TEST_H3EK)");
        return;
    };
    let definitions = locate_definitions_root();
    let group_tag = crate::parse_group_tag("proj").expect("proj is a group tag");

    // Any H2 projectile whose attachment names a contrail will do.
    let mut checked = 0usize;
    for path in super::tags_with_extension(&h2, "projectile") {
        let Ok(source) = read_tag_for_conversion(
            &path,
            Some("halo2_mcc"),
            Some(definitions.as_path()),
            group_tag,
        ) else {
            continue;
        };
        let Some(expected) = attachment_reference(source.root()) else { continue };
        if expected.0 != crate::parse_group_tag("cont").unwrap() {
            continue;
        }
        let draft = analyze_with_kit(
            &source,
            "halo2_mcc",
            "halo3_mcc",
            &definitions,
            Some(h3.as_path()),
        )
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        // The class is renamed correctly, but Halo 3's attachment `type`
        // accepts only lights, effects, looping sounds and lens flares, so
        // the contrail_system reference has nowhere legal to go. It is
        // dropped and reported, never written into a field that cannot
        // hold it.
        assert_eq!(
            attachment_reference(draft.tag.root()),
            None,
            "{}: a contrail_system was written into a field that does not accept one",
            path.display()
        );
        assert!(
            draft.report.issues.iter().any(|issue| {
                issue.kind == ConversionIssueKind::Unsupported
                    && issue.message.contains("cntl")
                    && issue.message.contains(&expected.1)
            }),
            "{}: the dropped reference was not reported",
            path.display()
        );
        checked += 1;
        break;
    }
    if checked == 0 {
        eprintln!("skipping: no H2EK projectile attaches a contrail");
    }
}

/// The rename carries the references to the class, not just the class.
///
/// The companion to the Halo 2 case above, at the other rename: an HREK
/// effect points at a `.contrail_system`, and in Halo 4 that same tag is a
/// `tracer_system`. Renaming the tag and leaving every pointer to it behind
/// would be the worse half-measure of the two — the imported effect would
/// open and simply do nothing.
///
/// The path is asserted unchanged as well, because that is what makes the
/// reference find the renamed tag: only the class four-cc moves.
///
/// Self-skips without the kits.
#[test]
fn a_reach_reference_to_a_contrail_system_lands_on_halo_4s_tracer_system() {
    let (Some(reach), Some(h4)) = (
        kit_tags("BLAM_TEST_HREK"),
        kit_tags("BLAM_TEST_H4EK"),
    ) else {
        eprintln!("skipping: needs HREK and H4EK");
        return;
    };
    let definitions = locate_definitions_root();
    let contrail = crate::parse_group_tag("cntl").unwrap();
    let tracer = crate::parse_group_tag("trac").unwrap();
    let group_tag = crate::parse_group_tag("effe").unwrap();
    let references = |tag: &TagFile| {
        let mut found = Vec::new();
        collect_reference_values(tag.root(), "", &mut found);
        found
    };

    let groups = GameTagIndex::load(&definitions, "halo4_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&h4, &groups);
    let mut checked = 0usize;
    // A sample whose premise held but which the converter refused is the
    // conversion under test failing: kept, so a converter that refuses them
    // all fails here rather than skips.
    let mut refused = Vec::new();
    for path in super::tags_with_extension(&reach, "effect").into_iter().take(400) {
        let Ok(source) = read_tag_for_conversion(
            &path,
            Some("haloreach_mcc"),
            Some(definitions.as_path()),
            group_tag,
        ) else {
            continue;
        };
        let wanted: Vec<String> = references(&source)
            .into_iter()
            .filter(|reference| reference.group_tag == contrail)
            .map(|reference| reference.tag_path)
            .collect();
        if wanted.is_empty() {
            continue;
        }
        let draft = match analyze(
            &source,
            "haloreach_mcc",
            "halo4_mcc",
            &definitions,
            Some(&templates),
            &ConversionOptions::default(),
        ) {
            Ok(draft) => draft,
            Err(error) => {
                refused.push(format!("{}: {error}", path.display()));
                continue;
            }
        };
        let landed = references(&draft.tag);
        for tag_path in &wanted {
            assert!(
                landed.iter().any(|reference| {
                    reference.group_tag == tracer && reference.tag_path == *tag_path
                }),
                "{}: {tag_path} should be referenced as a tracer_system, got {:?}",
                path.display(),
                landed
                    .iter()
                    .filter(|reference| reference.tag_path == *tag_path)
                    .map(|reference| format_group_tag(reference.group_tag))
                    .collect::<Vec<_>>()
            );
        }
        checked += 1;
        break;
    }
    assert!(
        checked > 0 || refused.is_empty(),
        "every sampled effect that references a contrail_system was refused: {refused:#?}"
    );
    if checked == 0 {
        eprintln!("skipping: no HREK effect in the sample references a contrail_system");
    }
}

/// Whether any `data` field anywhere in the tag holds bytes.
fn has_nonempty_data(value: TagStruct<'_>) -> bool {
    for field in value.fields() {
        if field.field_type() == TagFieldType::Data
            && matches!(field.value(), Some(TagFieldData::Data(bytes)) if !bytes.is_empty())
        {
            return true;
        }
        if let Some(child) = field.as_struct()
            && has_nonempty_data(child)
        {
            return true;
        }
        if let Some(block) = field.as_block()
            && block.iter().any(has_nonempty_data)
        {
            return true;
        }
    }
    false
}

/// `object/attachments[0]/type`, if it is set.
fn attachment_reference(root: TagStruct<'_>) -> Option<(u32, String)> {
    let object = root
        .fields()
        .find(|field| clean_field_key(field.name()) == "object")
        .and_then(|field| field.as_struct())?;
    let block = object
        .fields()
        .find(|field| clean_field_key(field.name()) == "attachments")
        .and_then(|field| field.as_block())?;
    let element = block.iter().next()?;
    let field = element
        .fields()
        .find(|field| clean_field_key(field.name()) == "type")?;
    match field.value() {
        Some(TagFieldData::TagReference(reference)) => reference.group_tag_and_name,
        _ => None,
    }
}
