use super::*;

/// A forgiven resource leaves the lost list and the unsupported count, and
/// the count it returns is what a carrying pass adds to the transferred
/// total; a resource it did not match stays lost.
#[test]
fn forgiving_a_resource_returns_how_many_it_took_off_the_lost_list() {
    crate::convert::tests::with_bare_context("bitmap", "halo3_mcc", "halo3_mcc", |context| {
        for path in ["hardware textures[0]/texture", "sound/resource"] {
            context.resources_left_behind.push(path.to_owned());
            record_unsupported(context, path.to_owned(), "left behind".to_owned());
        }
        let forgiven = forgive_resources(
            context,
            |path| path.starts_with("hardware textures"),
            |_| "carried another way".to_owned(),
        );
        assert_eq!(forgiven, 1);
        assert_eq!(context.report.unsupported_source(), 1);
        assert_eq!(context.resources_left_behind, ["sound/resource"]);
        assert_eq!(forgive_resources(context, |_| false, |_| String::new()), 0);
    });
}

/// A primary-tier offset counts from the primary region, which hydration
/// places after the secondary one.
#[test]
fn the_primary_region_starts_after_the_secondary_one() {
    let payload = [1u8, 1, 1, 2, 2];
    assert_eq!(xsync_primary(&payload, 3), &[2, 2]);
    assert_eq!(xsync_primary(&payload, 0), &payload);
    assert!(xsync_primary(&payload, 9).is_empty());
}

/// A `PRT Info` blob that is not whole words cannot be swapped; it is
/// counted so the conversion says so, rather than left big-endian quietly.
#[test]
fn a_prt_info_blob_that_is_not_whole_words_is_counted_as_left_unswapped() {
    let schema = locate_definitions_root().join("haloreach_mcc").join("render_model.json");
    let mut tag = TagFile::new(&schema).expect("Reach render_model schema");
    let mut root = tag.root_mut();
    {
        let mut field = root.field_path_mut("render geometry/user data").expect("user data block");
        let mut block = field.as_block_mut().expect("a block");
        block.add_element();
        let mut element = block.element_mut(0).expect("the new element");
        {
            let mut header = element.field_mut("user data header").expect("header");
            let mut header = header.as_struct_mut().expect("header struct");
            header
                .field_mut("data type")
                .expect("data type")
                .set(TagFieldData::CharEnum { value: 0, name: None })
                .expect("PRT Info is option 0");
        }
        element
            .field_mut("user data")
            .expect("user data")
            .set(TagFieldData::Data(vec![1, 2, 3, 4, 5, 6]))
            .expect("a blob");
    }
    let mut counts = UserDataSwaps::default();
    swap_user_data_in(&mut root, &mut counts);
    assert_eq!((counts.swapped, counts.left_big_endian), (0, 1));
}

/// A compressed vertex type settles to its plain format by option name:
/// `rigid compressed` becomes `rigid`, wherever the profile puts either.
#[test]
fn a_compressed_vertex_type_settles_to_its_plain_format() {
    let schema = locate_definitions_root().join("haloreach_mcc").join("render_model.json");
    let mut tag = TagFile::new(&schema).expect("Reach render_model schema");
    let mut root = tag.root_mut();
    let mut field = root.field_path_mut("render geometry/meshes").expect("meshes");
    let mut meshes = field.as_block_mut().expect("a block");
    meshes.add_element();
    let mut mesh = meshes.element_mut(0).expect("the new mesh");
    let compressed = {
        let view = mesh.as_ref();
        let Some(TagOptions::Enum { names, .. }) = view.field("vertex type").and_then(|f| f.options()) else {
            panic!("vertex type is an enum");
        };
        names.iter().position(|name| *name == "rigid compressed").expect("a rigid compressed option")
    };
    mesh.field_mut("vertex type")
        .expect("vertex type")
        .set(TagFieldData::CharEnum { value: i8::try_from(compressed).unwrap(), name: None })
        .expect("set vertex type");
    settle_mesh(&mut mesh);
    assert!(mesh.as_ref().field("vertex type").is_some_and(|field| field.enum_is("rigid")));
}

/// A mesh's PRT coefficients are 32-bit floats carried as an opaque blob,
/// so a byte-order upgrade turns each word round, as it does `PRT Info`
/// user data; an empty blob (a mesh with no PRT) is left alone.
#[test]
fn mesh_pca_data_is_turned_round_word_by_word() {
    let schema = locate_definitions_root().join("haloreach_mcc").join("render_model.json");
    let mut tag = TagFile::new(&schema).expect("Reach render_model schema");
    let mut root = tag.root_mut();
    {
        let mut field = root
            .field_path_mut("render geometry/per_mesh_prt_data")
            .expect("per-mesh PRT block");
        let mut block = field.as_block_mut().expect("a block");
        block.add_element();
        block.add_element();
        let mut element = block.element_mut(0).expect("the new element");
        // 1.0 and 2.0, big-endian.
        element
            .field_mut("mesh pca data")
            .expect("mesh pca data")
            .set(TagFieldData::Data(vec![0x3F, 0x80, 0, 0, 0x40, 0, 0, 0]))
            .expect("a blob");
    }
    let mut counts = UserDataSwaps::default();
    swap_user_data_in(&mut root, &mut counts);
    assert_eq!((counts.swapped, counts.left_big_endian), (1, 0));
    let view = root.as_ref();
    let block = view
        .field_path("render geometry/per_mesh_prt_data")
        .and_then(|field| field.as_block())
        .expect("per-mesh PRT block");
    let bytes = block
        .element(0)
        .and_then(|element| element.field("mesh pca data"))
        .and_then(|field| field.as_data().map(<[u8]>::to_vec))
        .expect("the blob");
    assert_eq!(bytes, [0, 0, 0x80, 0x3F, 0, 0, 0, 0x40]);
}

#[test]
fn a_bsp_forgives_neither_its_structure_resource_nor_a_geometry_resource_here() {
    for kept in [
        "resource interface/tag_resources",
        "resource interface/cache_file_resources",
        "render geometry/api resource",
        "decorator instance buffer/api resource",
        "preplaced decal geometry/api resource",
    ] {
        assert!(!bsp_payload_lives_outside_the_tag(kept), "{kept} was forgiven");
    }
    assert!(bsp_payload_lives_outside_the_tag("some other payload/resource"));
}

#[test]
fn a_walk_path_and_a_written_one_compare_by_clean_key() {
    assert_eq!(clean_path_key("Render Geometry/API Resource"), "render geometry/api resource");
    assert_eq!(
        clean_path_key("tag resource groups[3]/tag_resource"),
        clean_path_key("tag resource groups/tag_resource")
    );
}

/// A Reach bitmap schema tag with one image described in `block`.
fn bitmap_with_image(block: &str, format: crate::bitmap::BitmapFormat) -> TagFile {
    let schema = locate_definitions_root().join("haloreach_mcc").join("bitmap.json");
    let mut tag = TagFile::new(&schema).expect("Reach bitmap schema");
    {
        let mut root = tag.root_mut();
        let mut field = root.field_mut(block).expect("image block");
        let mut images = field.as_block_mut().expect("a block");
        let at = images.add_element();
        let mut image = images.element_mut(at).expect("the new image");
        set_int_field(&mut image, "width", 4);
        set_int_field(&mut image, "height", 4);
        set_enum_option(&mut image, "format", format);
    }
    tag
}

/// A tag that carries only the 360 mirror is given its PC block from that
/// mirror, so the formats the pixel pass promotes from are the mirror's,
/// not the nothing an empty PC block holds. `dxt5a` is one the pass has to
/// promote, and with no format it would have been packed as the 360 stored it.
#[test]
fn a_mirror_only_bitmap_is_promoted_from_the_formats_its_mirror_describes() {
    use crate::bitmap::BitmapFormat;
    let source = bitmap_with_image("xenon bitmaps", BitmapFormat::Dxt5a);
    let schema = locate_definitions_root().join("haloreach_mcc").join("bitmap.json");
    let target = TagFile::new(&schema).expect("Reach bitmap schema");
    let formats = image_formats_after_describing(&source, &target);
    assert_eq!(formats, [Some(BitmapFormat::Dxt5a)]);
    assert_eq!(promote_unshipped_format(BitmapFormat::Dxt5a), BitmapFormat::A8r8g8b8);

    // Where the target has its own PC block, that block is believed.
    let target = bitmap_with_image("bitmaps", BitmapFormat::A8y8);
    assert_eq!(image_formats_after_describing(&source, &target), [Some(BitmapFormat::A8y8)]);
}

/// A blob that happens to look like a curve -- a transition type byte,
/// a zero compact size and enough trailing bytes -- in a field that does
/// not hold one must come through the curve swap untouched.
#[test]
fn a_pixel_blob_that_looks_like_a_curve_survives_the_curve_swap() {
    let schema = locate_definitions_root().join("haloreach_mcc").join("bitmap.json");
    let mut tag = TagFile::new(&schema).expect("Reach bitmap schema");
    let mut blob = vec![0x5Au8; 64];
    blob[0] = 2;
    blob[28..32].fill(0);
    {
        let mut root = tag.root_mut();
        let mut field = root.field_mut("processed pixel data").expect("pixel data field");
        field.set(TagFieldData::Data(blob.clone())).expect("set pixels");
    }
    let mut swapped = 0;
    swap_curves_in(&mut tag.root_mut(), &mut swapped);
    assert_eq!(swapped, 0);
    assert_eq!(
        tag.root().field("processed pixel data").and_then(|f| f.as_data()),
        Some(blob.as_slice())
    );
}
