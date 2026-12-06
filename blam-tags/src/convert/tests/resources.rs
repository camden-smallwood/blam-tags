//! Tests of resources carried across: bitmap pixels and animation payloads.

use super::*;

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
        kit_tags("BLAM_TEST_H2EK"),
        kit_tags("BLAM_TEST_H3EK"),
        kit_tags("BLAM_TEST_HREK"),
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

    let draft = analyze_routed(
        &source,
        "halo2_mcc",
        "haloreach_mcc",
        &definitions,
        &templates,
        &ConversionOptions::default(),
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
    let midpoint = analyze(
        &source,
        "halo2_mcc",
        "halo3_mcc",
        &definitions,
        templates.templates_for("halo3_mcc"),
        &ConversionOptions::default(),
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

    let draft = analyze_with_kit(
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
    let Some(h2) = kit_tags("BLAM_TEST_H2EK") else {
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
        let draft = match analyze_with_kit(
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
        let Some(tags) = kit_tags(&format!("BLAM_TEST_{kit}")) else {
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
        kit_tags("BLAM_TEST_HCEEK"),
        kit_tags("BLAM_TEST_H2EK"),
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
        let draft = match analyze_with_kit(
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
        kit_tags("BLAM_TEST_HCEEK"),
        kit_tags("BLAM_TEST_H2EK"),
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
        // A multi-entry group is the one that proves the offsets survive: with
        // a single bitmap the offset is 0 either way.
        let entries = field_by_key(source.root(), "bitmaps")
            .and_then(|field| field.as_block())
            .map(|block| block.len())
            .unwrap_or(0);
        if pixels.len() < 64 || entries < 2 {
            continue;
        }
        let draft = match analyze_with_kit(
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
        // Every entry's offset must arrive as the source stored it, and at
        // least one past the first must be non-zero.
        let pixel_offsets = |tag: &TagFile| -> Vec<i128> {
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
        let offsets = pixel_offsets(&draft.tag);
        assert_eq!(
            offsets,
            pixel_offsets(&source),
            "{} changed its pixels offsets",
            path.display()
        );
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

/// A real Halo Reach animation graph, off disk, with its animation payload
/// in it. Self-skips without HREK, so a green run here proves less than it
/// looks — check for the skip line.
///
/// The schema-built test above cannot cover this: `TagFile::new` produces
/// null resources, and the entire question is whether a *populated* one
/// crosses.
#[test]
fn a_real_hrek_animation_graph_carries_its_payload_into_campaign_evolved() {
    let Some(reach) = kit_tags("BLAM_TEST_HREK") else { return };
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
    let draft = analyze_with_kit(
        &source,
        "haloreach_mcc",
        CAMPAIGN_EVOLVED_GAME,
        &definitions,
        None,
    )
    .unwrap_or_else(|error| panic!("a real Reach animation graph must convert: {error}"));

    assert_eq!(
        draft.report.transferred_resources(), resources_in,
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
    let (Some(h3), Some(reach)) = (kit_tags("BLAM_TEST_H3EK"), kit_tags("BLAM_TEST_HREK"))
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
    let error = analyze_with_kit(
        &source,
        "halo3_mcc",
        "haloreach_mcc",
        &definitions,
        Some(target_root),
    )
    .err()
    .expect("unsafe animation graph must not produce a draft");
    // Either refusal is the right one. The animation data blob Reach cannot
    // take is now caught by the payload check (E02-b-S8-06), which runs before
    // the fail-closed loss check and names the blob; the loss check still
    // answers when no blob is at stake.
    assert!(
        (error.contains("model_animation_graph carries") && error.contains("animation data"))
            || error.contains("model_animation_graph conversion would lose"),
        "unexpected animation safety error: {error}"
    );
}
