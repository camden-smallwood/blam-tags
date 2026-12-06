//! Tests of field conversion: target defaults, function curves and field-name annotations.

use super::*;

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
fn target_default_count_excludes_layout_and_runtime_storage() {
    assert!(!is_reportable_target_default(TagFieldType::Custom));
    assert!(!is_reportable_target_default(TagFieldType::Pad));
    assert!(!is_reportable_target_default(
        TagFieldType::PageableResource
    ));
    assert!(is_reportable_target_default(TagFieldType::Real));
    assert!(is_reportable_target_default(TagFieldType::Block));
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
    let Some(h2) = kit_tags("BLAM_TEST_H2EK") else {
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

/// A non-empty `data` blob with no target field to land in is a payload left
/// behind, as an unmatched resource is a resource left behind, so the payload
/// check refuses it rather than the conversion dropping it with only an
/// Unsupported line; an empty one has nothing to lose.
#[test]
fn an_unmatched_data_blob_is_a_payload_left_behind() {
    let schema = locate_definitions_root().join("halo3_mcc").join("hlsl_include.json");
    let mut tag = TagFile::new(&schema).expect("Halo 3 hlsl_include schema");
    with_bare_context("hlsl_include", "halo3_mcc", "haloreach_mcc", |context| {
        let empty = tag.root().field("include file").expect("include file");
        record_unmatched_field_values(empty, "include file", context);
        assert!(context.payloads_left_behind.is_empty(), "an empty blob is not lost");
    });
    tag.root_mut()
        .field_mut("include file")
        .expect("include file")
        .set(TagFieldData::Data(b"float4 x;".to_vec()))
        .expect("a blob");
    with_bare_context("hlsl_include", "halo3_mcc", "haloreach_mcc", |context| {
        let filled = tag.root().field("include file").expect("include file");
        record_unmatched_field_values(filled, "include file", context);
        assert_eq!(context.payloads_left_behind, ["include file"]);
        assert_eq!(context.report.unsupported_source(), 1);
    });
}

/// The identity curve a new tag's function starts as is not a payload left
/// behind when its function has no target field: a fresh Halo 3 `light` has
/// three, and Halo 4's light has nowhere for `color`. The same field holding an
/// authored curve still is.
#[test]
fn a_seeded_function_curve_with_no_target_field_is_not_a_payload_left_behind() {
    let schema = locate_definitions_root().join("halo3_mcc").join("light.json");
    let mut tag = TagFile::new(&schema).expect("Halo 3 light schema");
    let path = "color/Mapping/data";
    with_bare_context("light", "halo3_mcc", "halo4_mcc", |context| {
        let seeded = tag.root().field_path(path).expect("color curve");
        assert!(is_seeded_function_curve(seeded));
        record_unmatched_field_values(seeded, path, context);
        assert!(context.payloads_left_behind.is_empty(), "a seeded curve holds nothing authored");
    });
    let mut authored = crate::default_function_definition_bytes(crate::io::Endian::Le);
    authored[0] = 1; // a constant curve, not the identity seed
    tag.root_mut()
        .field_path_mut(path)
        .expect("color curve")
        .set(TagFieldData::Data(authored))
        .expect("a curve");
    with_bare_context("light", "halo3_mcc", "halo4_mcc", |context| {
        let filled = tag.root().field_path(path).expect("color curve");
        assert!(!is_seeded_function_curve(filled));
        record_unmatched_field_values(filled, path, context);
        assert_eq!(context.payloads_left_behind, [path]);
    });
}
