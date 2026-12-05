//! Carrying an Xbox 360 build's bitmap pixels, with the image descriptions from its mirror.

use super::*;

/// Formats the destination engine ships none of, and what to write instead.
///
/// A 360 tag carries a PC mirror saying what a PC blob should hold, and for
/// the single-channel formats it asks for `y8`, `ay8` or `a8y8`. MCC's own
/// importer did not agree: across 2,500 shipped kit bitmaps there is not one
/// image in any of these, and the kit's copy of a build bitmap that asks for
/// `y8` is `a8r8g8b8` -- four times the bytes, same size, same mip count.
///
/// So the mirror is believed about everything except this. A format the
/// engine has never been handed is one it renders wrong rather than refusing,
/// which is what an artifact is.
///
/// `v8u8` is deliberately not here: the kit ships one, so it is supported,
/// and promoting a supported format would quadruple a texture for nothing.
pub(super) fn promote_unshipped_format(
    target: crate::bitmap::BitmapFormat,
) -> crate::bitmap::BitmapFormat {
    use crate::bitmap::BitmapFormat::*;
    match target {
        Y8 | Ay8 | A8y8 | L16 | Dxt5a | Dxt3a1111 => A8r8g8b8,
        other => other,
    }
}

/// Move an Xbox 360 bitmap's pixels into the shape a PC tag keeps them in.
///
/// The two builds disagree about where a bitmap's pixels live. A PC tag puts
/// every image in one top-level `processed pixel data` blob and has each
/// `bitmaps[i]` index into it. A 360 build leaves that blob empty and gives each
/// image its own pageable `hardware textures[i]/texture resource`, tiled into
/// Xenos 32x32 blocks with the bytes swapped inside each block. So the field
/// walk carries the metadata across correctly and the target lands with no
/// pixels at all.
///
/// [`crate::bitmap::Bitmap`] already reads either shape and hands back linear PC
/// bytes, so this is a re-lay-out rather than a decode: concatenate the images,
/// write the blob, and point each `bitmaps[i]` at its slice.
///
/// **The whole chain.** Every level and every layer comes across: the smaller
/// levels out of their packed layout (each 4KB-aligned, sub-16-pixel levels
/// sharing a tile), a cube map's six faces put back in D3D order from the one
/// Xenos stores them in, and an array's layers in the level-major order a kit
/// tag holds them. Each image is written with the mip count it actually
/// carries.
///
/// All or nothing: an image that will not decode leaves the pixel data
/// unwritten and the tag's resources on the lost list, so the tag is held back
/// rather than written with some images blank. (A tag with only the 360
/// mirror may already have had its `bitmaps` block described from it by
/// then; the refusal still stands.)
pub(in crate::convert) fn convert_x360_bitmap_pixels(
    source: &TagFile,
    target: &mut TagFile,
    context: &mut ConversionContext<'_>,
) {
    if source.header.group_tag != u32::from_be_bytes(*b"bitm") {
        return;
    }
    // The 360 shape, asked of the data rather than of the byte order: a PC tag
    // that happened to be big-endian would have nothing to move.
    let root = source.root();
    let has_pc_pixels = root
        .field_path("processed pixel data")
        .and_then(|f| f.as_data())
        .is_some_and(|data| !data.is_empty());
    let has_hardware_textures = root
        .field_path("hardware textures")
        .and_then(|f| f.as_block())
        .is_some_and(|block| !block.is_empty());
    // The second 360 shape: no per-image resources, the tiled pixels inline in
    // `xenon processed pixel data`. `Bitmap::new` reads that shape too, and a
    // tag in it has no resource to land on the lost list, so passing it by
    // would write the bitmap with no PC pixels and no word said.
    let has_xenon_pixels = root
        .field_path("xenon processed pixel data")
        .and_then(|f| f.as_data())
        .is_some_and(|data| !data.is_empty());
    if has_pc_pixels || !(has_hardware_textures || has_xenon_pixels) {
        return;
    }

    // A `tag_cache` keeps its resource payloads in an LRU of resident blocks,
    // not a complete store, so a build can hold a bitmap whose pixels were never
    // paged in. The resource is then still an unhydrated `tgxc` and there is
    // genuinely nothing in this build to carry. Worth saying in those words,
    // because it is the one failure here that no amount of work on this end
    // fixes.
    if x360_payloads_are_unhydrated(&root) {
        record_unsupported(
            context,
            "hardware textures".to_owned(),
            "The Xbox 360 build has no resident pixel data for this bitmap: its texture resources were never paged into the cache, so there is nothing to carry"
                .to_owned(),
        );
        return;
    }
    let bitmap = match crate::bitmap::Bitmap::new(source) {
        Ok(bitmap) => bitmap,
        Err(error) => {
            record_unsupported(
                context,
                "processed pixel data".to_owned(),
                format!("The Xbox 360 pixel data could not be read: {error}"),
            );
            return;
        }
    };

    // What the destination says each image is, read before anything is built:
    // a 360 tag carries both mirrors, and the PC one is the statement of what
    // a PC pixel blob should hold. A tag with the 360 mirror alone is given
    // that block from the mirror further down, so its formats are read as that
    // block will hold them; read from the still-empty block, every image would
    // skip the promotion below and land in whatever the 360 stored.
    let target_formats = image_formats_after_describing(source, target);

    // The whole blob is built before anything is written, so a failure part way
    // through cannot leave the tag describing pixels it does not have.
    let mut blob: Vec<u8> = Vec::new();
    let mut slices: Vec<(i32, i32)> = Vec::with_capacity(bitmap.len());
    let mut mip_counts: Vec<i64> = Vec::with_capacity(bitmap.len());
    // The format each image was actually packed as, where that is not the
    // one its own block asked for.
    let mut written_formats: Vec<Option<crate::bitmap::BitmapFormat>> =
        Vec::with_capacity(bitmap.len());
    for index in 0..bitmap.len() {
        let Some(image) = bitmap.image(index) else {
            record_unsupported(
                context,
                format!("bitmaps[{index}]"),
                "The Xbox 360 image is missing from the tag".to_owned(),
            );
            return;
        };
        let pixels = match image.pixel_bytes() {
            Ok(pixels) => pixels,
            Err(error) => {
                // Say how many surfaces were being assembled: a multi-layer
                // image has six or more of them and which one ran short is the
                // first thing anybody reading this will want.
                let detail = if image.layer_count() > 1 {
                    format!(
                        "The {}-layer Xbox 360 {} could not be detiled: {error}",
                        image.layer_count(),
                        image.type_name().unwrap_or_else(|| "image".to_owned())
                    )
                } else {
                    format!("The Xbox 360 image could not be detiled: {error}")
                };
                record_unsupported(context, format!("bitmaps[{index}]"), detail);
                return;
            }
        };
        // What the 360 actually stored, which is what has to be decoded.
        let source_format = image.format().ok();
        // The two mirrors can disagree about the format. Halo's `ctx1`,
        // `dxn_mono_alpha` and the `dxt3a`/`dxt5a` family are Xbox 360 block
        // formats that the PC build ships decoded, so the tag's own PC image
        // block asks for `v8u8`, `a8y8` or `y8` where the 360 stored blocks.
        // Believe it: it is the destination's own statement of what it holds,
        // and its `pixels size` is computed from it.
        // Through the format the mirror asked for, then on to whatever the
        // engine can actually sample.
        //
        // The middle step is not a detour. The mirror asking for `y8` says the
        // one channel is *luminance*; asking for `a8` would say it is alpha.
        // Going straight from a 360 block format to `a8r8g8b8` throws that away
        // and packs the channel wherever the source happened to keep it -- a
        // `dxt5a_alpha` block became `(0, 0, 0, alpha)` where the kit's own copy
        // of the same image is `(y, y, y, 255)`, which is a texture that renders
        // fully transparent.
        let asked = target_formats.get(index).copied().flatten();
        let mut chain: Vec<crate::bitmap::BitmapFormat> = Vec::new();
        if let Some(asked) = asked {
            if Some(asked) != source_format {
                chain.push(asked);
            }
            let promoted = promote_unshipped_format(asked);
            if promoted != asked {
                chain.push(promoted);
            }
        }
        // Borrowed until a step transcodes it, so an image that needs no
        // conversion is copied once, into the blob, rather than twice.
        let mut carried: std::borrow::Cow<'_, [u8]> = std::borrow::Cow::Borrowed(pixels);
        let mut carried_format = source_format;
        for step in &chain {
            let Some(from) = carried_format else {
                record_unsupported(
                    context,
                    format!("bitmaps[{index}]"),
                    "The Xbox 360 image's format could not be resolved".to_owned(),
                );
                return;
            };
            match crate::bitmap::encode::transcode_levels(
                from,
                *step,
                image.width(),
                image.height(),
                image.mipmap_levels(),
                image.layer_count(),
                image.subresource_order(),
                &carried,
                crate::bitmap::P8Palette::Halo2,
            ) {
                Ok(packed) => {
                    carried = std::borrow::Cow::Owned(packed);
                    carried_format = Some(*step);
                }
                Err(error) => {
                    record_unsupported(
                        context,
                        format!("bitmaps[{index}]"),
                        format!(
                            "The Xbox 360 image is {from:?} and the target asks for {step:?}, \
                             which could not be produced: {error}"
                        ),
                    );
                    return;
                }
            }
        }
        let pixels = carried;
        let target_format = chain.last().copied();

        // Levels beyond the base, which is what the field counts. Taken from
        // the image the detiler actually produced rather than from the source,
        // so the number and the bytes can never disagree.
        mip_counts.push(image.mipmap_levels().saturating_sub(1) as i64);
        written_formats.push(target_format.filter(|packed| {
            target_formats.get(index).copied().flatten() != Some(*packed)
        }));
        slices.push((blob.len() as i32, pixels.len() as i32));
        blob.extend_from_slice(&pixels);
    }
    if blob.is_empty() {
        return;
    }

    let images = slices.len();
    let mut target_root = target.root_mut();
    // A tag that described its images only in the 360 mirror has nowhere to
    // record what was just detiled, so give it the block a kit tag would have.
    let described = describe_images_from_mirror(source, &mut target_root);
    let Some(mut bitmaps_field) = target_root.field_mut("bitmaps") else {
        record_unsupported(
            context,
            "bitmaps".to_owned(),
            "The target has no bitmaps block to put the pixels behind".to_owned(),
        );
        return;
    };
    let Some(mut bitmaps) = bitmaps_field.as_block_mut() else {
        return;
    };
    if bitmaps.is_empty() && described == 0 {
        // Not a count disagreement: neither block describes any image.
        record_unsupported(
            context,
            "bitmaps".to_owned(),
            format!(
                "The target has no PC image description for the source's {images} image(s), and \
                 the source has no 360 mirror to build one from; the pixels were not written"
            ),
        );
        return;
    }
    if bitmaps.len() != images {
        let carried = bitmaps.len();
        record_unsupported(
            context,
            "bitmaps".to_owned(),
            format!(
                "The target carries {carried} image(s) but the source has {images}; the pixels \
                 were not written"
            ),
        );
        return;
    }
    for (index, (offset, size)) in slices.iter().enumerate() {
        let Some(mut elem) = bitmaps.element_mut(index) else {
            continue;
        };
        set_int_field(&mut elem, "pixels offset", i64::from(*offset));
        set_int_field(&mut elem, "pixels size", i64::from(*size));
        set_int_field(&mut elem, "mipmap count", mip_counts[index]);
        // The bytes were packed as whatever the format was promoted to, so the
        // image has to say that rather than what the 360's own PC mirror asked
        // for. Left disagreeing, the tag reads as a quarter of its own pixels.
        if let Some(promoted) = written_formats[index] {
            set_enum_option(&mut elem, "format", promoted);
        }
        set_int_field(&mut elem, "high res pixels offset offset", 0);
        set_int_field(&mut elem, "high res pixels size", 0);
        // Two handles the 360 build filled in at run time and a kit tag ships
        // zero: the D3D format the texture was created with, and where the tag
        // happened to be loaded. Carried across they describe a machine that is
        // not this one.
        set_int_field(&mut elem, "hardware format", 0);
        set_int_field(&mut elem, "runtime tag base address", 0);
    }

    if let Some(mut field) = target_root.field_mut("processed pixel data") {
        let _ = field.set(TagFieldData::Data(blob));
    }
    // The 360 mirrors describe storage that no longer exists. Left in place they
    // send a reader back to a resource this has just emptied.
    for name in [
        "hardware textures",
        "xenon bitmaps",
        "interleaved hardware textures",
    ] {
        if let Some(mut field) = target_root.field_mut(name)
            && let Some(mut block) = field.as_block_mut()
        {
            block.clear();
        }
    }
    if let Some(mut field) = target_root.field_mut("xenon processed pixel data") {
        let _ = field.set(TagFieldData::Data(Vec::new()));
    }
    // And the tag no longer reaches its pixels through an interop handle, which
    // is what this bit claims. A kit tag for the same texture has it clear.
    target_root.set_flags("Flags", &["using tag_interop and tag_resource"], false);

    // The pixels came across, detiled into the tag body, so each texture
    // resource counts as carried.
    let forgiven = forgive_resources(
        context,
        |path| path.starts_with("hardware textures"),
        |path| {
            format!(
                "The Xbox 360 texture resource was dropped; its pixels were detiled into \
                 processed pixel data instead ({path})"
            )
        },
    );
    context.report.tally_n(Tally::TransferredResource, forgiven);
}

/// Whether every one of this bitmap's texture resources is still an unhydrated
/// xsync stub.
///
/// A monolithic build's `cache_N` partitions are an LRU of resident resource
/// blocks, not a complete archive, so a tag can name a resource the build never
/// paged in. `MonolithicCache::read_tag` leaves those as `tgxc` rather than
/// inventing bytes for them, and this is how that shows up downstream.
pub(super) fn x360_payloads_are_unhydrated(root: &TagStruct<'_>) -> bool {
    let Some(block) = root.field_path("hardware textures").and_then(|f| f.as_block()) else {
        return false;
    };
    if block.is_empty() {
        return false;
    }
    (0..block.len())
        .filter_map(|index| block.element(index))
        .filter_map(|elem| elem.field("texture resource"))
        .filter_map(|field| field.as_resource())
        .all(|resource| matches!(resource.kind(), TagResourceKind::Xsync))
}

/// What the target's `bitmaps` block says each image is, once
/// [`describe_images_from_mirror`] has run: the block's own formats, or, where
/// it is empty, the 360 mirror's format values as the target's own enum names
/// them. That is what the copy by value writes, read without writing it, so a
/// conversion that fails later leaves the target untouched.
pub(super) fn image_formats_after_describing(
    source: &TagFile,
    target: &TagFile,
) -> Vec<Option<crate::bitmap::BitmapFormat>> {
    let root = target.root();
    let Some(images) = root.field_path("bitmaps").and_then(|field| field.as_block()) else {
        return Vec::new();
    };
    if !images.is_empty() {
        return images
            .iter()
            .map(|elem| {
                elem.read_enum_name("format")
                    .and_then(|name| crate::bitmap::BitmapFormat::from_schema_name(&name))
            })
            .collect();
    }
    let source_root = source.root();
    let Some(mirror) = source_root.field_path("xenon bitmaps").and_then(|field| field.as_block()) else {
        return Vec::new();
    };
    let format_field = images
        .definition()
        .struct_definition()
        .fields()
        .find(|field| crate::clean_field_name(field.name()) == "format");
    mirror
        .iter()
        .map(|elem| {
            let ordinal = usize::try_from(elem.read_int_any("format")?).ok()?;
            let name = format_field.as_ref()?.option_names().nth(ordinal)?;
            crate::bitmap::BitmapFormat::from_schema_name(name)
        })
        .collect()
}

/// Give a mirror-only bitmap the PC image block it never had.
///
/// A Reach tag describes each image twice: `bitmaps` for the PC build and
/// `xenon bitmaps` for the 360 one. Most of the 2011 build's bitmaps carry
/// both, and the pixel pass only has to fill in offsets. Around one in eight --
/// every lightmap among them -- carries the 360 mirror alone, and there is
/// nowhere to record the pixels it just detiled.
///
/// The two blocks share one struct definition, and a kit tag for the same
/// texture holds the mirror's own values almost verbatim: the same size, type,
/// format, curve and flags. What it does not keep is the three fields that
/// describe how the 360 stored the picture rather than what the picture is --
/// the tiled and pitch bits, the tile-size shorthand, and the hardware format
/// handle. Those are cleared, because after detiling they would be a lie.
///
/// Returns how many elements were written, so the caller can tell "the mirror
/// was missing too" apart from "nothing needed doing".
pub(super) fn describe_images_from_mirror(source: &TagFile, target: &mut TagStructMut<'_>) -> usize {
    let root = source.root();
    let Some(mirror) = root.field_path("xenon bitmaps").and_then(|f| f.as_block()) else {
        return 0;
    };
    if mirror.is_empty() {
        return 0;
    }
    let Some(mut field) = target.field_mut("bitmaps") else {
        return 0;
    };
    let Some(mut images) = field.as_block_mut() else {
        return 0;
    };
    if !images.is_empty() {
        return 0;
    }
    let mut written = 0usize;
    for index in 0..mirror.len() {
        let Some(source_image) = mirror.element(index) else {
            continue;
        };
        let at = images.add_element();
        let Some(mut target_image) = images.element_mut(at) else {
            continue;
        };
        copy_fields_by_name(&source_image, &mut target_image);
        target_image.set_flags(
            "more flags",
            &["xbox360 tiled texture", "xbox360 pitch (memory spacing)"],
            false,
        );
        set_int_field(&mut target_image, "four times log2 size", 0);
        set_int_field(&mut target_image, "hardware format", 0);
        written += 1;
    }
    written
}
