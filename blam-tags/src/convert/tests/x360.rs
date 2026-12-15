use super::kit_tags;
use crate::convert::*;
use super::x360_shared::*;
use crate::monolithic::MonolithicCache;

/// 2020-01-01 in Unix seconds. A kit tag modified before it is one the kit
/// shipped; a newer one may be this converter's own output.
const SHIPPED_BEFORE_SECS: u64 = 1_577_836_800;

fn read_cache_tag(cache: &MonolithicCache, group: [u8; 4], name: &str) -> Option<TagFile> {
    cache.read_tag_by_name(u32::from_be_bytes(group), name).ok()
}

/// The Reach kit's template index, built once per test: the build walks the
/// whole HREK, and its byte cache is what later conversions reuse.
fn reach_templates(reach: &Path, definitions: &Path) -> NativeTemplateIndex {
    let groups = GameTagIndex::load(definitions, "haloreach_mcc").expect("load the Reach group index");
    NativeTemplateIndex::build(reach, &groups)
}

fn convert_into_reach(
    source: &TagFile,
    templates: &NativeTemplateIndex,
    definitions: &Path,
) -> Result<TagConversionDraft, String> {
    analyze(
        source,
        "haloreach_mcc",
        "haloreach_mcc",
        definitions,
        Some(templates),
        &ConversionOptions::default(),
    )
}

/// The whole point: a big-endian source produces a little-endian tag that
/// survives a save and a reparse.
///
/// Reparsing matters more than the endian flag does. A tag whose header says
/// little-endian over a payload still in 360 byte order would pass a flag
/// check and open as nonsense, so this writes the bytes a save would produce
/// and reads them back.
#[test]
fn a_big_endian_cache_tag_converts_to_a_little_endian_reach_tag() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK"))
    else {
        eprintln!("skipping: needs BLAM_TEST_REACH_X360_CACHE and HREK");
        return;
    };
    let definitions = locate_definitions_root();
    let templates = reach_templates(&reach, &definitions);
    let mut converted = 0;
    let mut refusals = Vec::new();
    for entry in cache.iter_tags().filter(|entry| {
        entry.group_tag == u32::from_be_bytes(*b"weap") && !entry.name.is_empty()
    }) {
        let Some(source) = read_cache_tag(&cache, *b"weap", &entry.name) else {
            continue;
        };
        assert_eq!(source.endian, Endian::Be, "{} is not a 360 tag", entry.name);
        match convert_into_reach(&source, &templates, &definitions) {
            Ok(draft) => {
                assert_eq!(
                    draft.tag.endian,
                    Endian::Le,
                    "{} converted but stayed big-endian",
                    entry.name
                );
                let bytes = draft.tag.write_to_bytes().expect("serialize");
                let reread = TagFile::read_from_bytes(&bytes)
                    .unwrap_or_else(|e| panic!("{} did not reparse: {e}", entry.name));
                assert_eq!(reread.endian, Endian::Le);
                assert_eq!(reread.group().tag, u32::from_be_bytes(*b"weap"));
                converted += 1;
            }
            Err(error) => refusals.push(format!("{}: {error}", entry.name)),
        }
        if converted >= 8 {
            break;
        }
    }
    assert!(
        converted > 0,
        "no weapon converted out of the 360 cache; refusals: {refusals:#?}"
    );
}

/// A render model's geometry survives the move without an encoder.
///
/// The 360 keeps its vertex and index buffers in the pageable cache and
/// leaves the inline author-format blocks empty; `MonolithicCache::read_tag`
/// hydrates them on the way out, into exactly the blocks an MCC PC tag uses.
/// So the field walk carries the geometry and the GPU resource is dropped —
/// which is only correct if the vertices really did arrive.
#[test]
fn a_360_render_model_arrives_with_its_geometry_inline() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK"))
    else {
        eprintln!("skipping: needs BLAM_TEST_REACH_X360_CACHE and HREK");
        return;
    };
    let definitions = locate_definitions_root();
    let templates = reach_templates(&reach, &definitions);
    let mut checked = 0;
    for entry in cache.iter_tags().filter(|entry| {
        entry.group_tag == u32::from_be_bytes(*b"mode") && !entry.name.is_empty()
    }) {
        let Some(source) = read_cache_tag(&cache, *b"mode", &entry.name) else {
            continue;
        };
        // Only a model this build actually had resident says anything about
        // the conversion; a `tag_cache` is an LRU, not a complete archive.
        if crate::render_geometry::author_geometry_populated(&source) != Some(true) {
            continue;
        }
        let draft = convert_into_reach(&source, &templates, &definitions)
            .unwrap_or_else(|error| panic!("{} refused: {error}", entry.name));
        assert_eq!(
            crate::render_geometry::author_geometry_populated(&draft.tag),
            Some(true),
            "{} converted with no vertices",
            entry.name
        );
        assert_eq!(draft.tag.endian, Endian::Le);
        checked += 1;
        if checked >= 3 {
            break;
        }
    }
    assert!(checked > 0, "no resident render model in the cache to check");
}

/// A 360 bitmap lands with its pixels in the blob a PC tag reads from.
///
/// The metadata crosses on its own; the pixels do not, because they sit in
/// a per-image texture resource in Xenos tile order. What this proves is the
/// re-lay-out: one `processed pixel data` blob, each image pointed at its
/// own slice, and a mip count that matches the levels carried: the whole
/// chain of the source image comes across, so the count is its levels past
/// the base.
#[test]
fn a_360_bitmap_arrives_with_pc_shaped_pixels() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK"))
    else {
        eprintln!("skipping: needs BLAM_TEST_REACH_X360_CACHE and HREK");
        return;
    };
    let definitions = locate_definitions_root();
    let templates = reach_templates(&reach, &definitions);
    let mut checked = 0;
    for entry in cache.iter_tags().filter(|entry| {
        entry.group_tag == u32::from_be_bytes(*b"bitm") && !entry.name.is_empty()
    }) {
        let Some(source) = read_cache_tag(&cache, *b"bitm", &entry.name) else {
            continue;
        };
        let Ok(draft) = convert_into_reach(&source, &templates, &definitions) else {
            continue;
        };
        let Ok(bitmap) = crate::bitmap::Bitmap::new(&source) else {
            continue;
        };
        let root = draft.tag.root();
        let pixels = root
            .field_path("processed pixel data")
            .and_then(|field| field.as_data())
            .unwrap_or_default();
        assert!(!pixels.is_empty(), "{} converted with no pixels", entry.name);
        let images = root
            .field_path("bitmaps")
            .and_then(|field| field.as_block())
            .expect("a converted bitmap keeps its bitmaps block");
        let mut covered = 0usize;
        for index in 0..images.len() {
            let image = images.element(index).unwrap();
            let offset = image.read_int_any("pixels offset").unwrap_or(-1);
            let size = image.read_int_any("pixels size").unwrap_or(0);
            assert!(offset >= 0 && size > 0, "{} image {index} has no slice", entry.name);
            assert!(
                (offset + size) as usize <= pixels.len(),
                "{} image {index} points past the blob",
                entry.name
            );
            let carried = bitmap
                .image(index)
                .map(|source_image| i128::from(source_image.mipmap_levels().saturating_sub(1)));
            assert_eq!(
                image.read_int_any("mipmap count"),
                carried,
                "{} image {index} claims a mip count other than the levels it carries",
                entry.name
            );
            covered += size as usize;
        }
        assert_eq!(covered, pixels.len(), "{} left pixels unaccounted for", entry.name);
        // The 360 mirrors describe storage this tag no longer has.
        assert!(
            root.field_path("hardware textures")
                .and_then(|field| field.as_block())
                .is_none_or(|block| block.is_empty()),
            "{} kept its 360 texture resources",
            entry.name
        );
        checked += 1;
        if checked >= 3 {
            break;
        }
    }
    assert!(checked > 0, "no bitmap converted out of the 360 cache");
}

/// An animation graph's payload comes across, and the animations in it are
/// the ones the kit has.
///
/// Its payload *is* a pageable resource: a codec stream in 360 byte order,
/// kept as a flat control-data buffer rather than the inline members a loose
/// tag holds. Both have to change for the tag to be worth writing, and
/// neither shows up in a field count -- a graph full of metadata and no
/// animation reads as a success and plays nothing.
///
/// The check is the rest pose, against the kit's own copy of the same graph.
/// The animated tracks are not comparable: MCC re-encoded these on the way
/// to the PC and a July 2011 build has animations that were still being
/// worked on. A rest pose comes from the model and does not move, so a
/// difference there is this converter's.
#[test]
fn a_360_animation_graph_arrives_with_its_animations() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK"))
    else {
        eprintln!("skipping: needs BLAM_TEST_REACH_X360_CACHE and HREK");
        return;
    };
    let definitions = locate_definitions_root();
    let Ok(groups) = GameTagIndex::load(&definitions, "haloreach_mcc") else {
        eprintln!("skipping: no haloreach_mcc definitions");
        return;
    };
    let templates = NativeTemplateIndex::build(&reach, &groups);
    let cutoff =
        std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(SHIPPED_BEFORE_SECS);
    // Only a kit tag the kit shipped: an imported one is this converter's
    // own output and proves nothing.
    let shared: Vec<_> = cache
        .iter_tags()
        .filter(|entry| entry.group_tag == u32::from_be_bytes(*b"jmad"))
        .filter_map(|entry| {
            let path =
                crate::paths::resolve_tag_path(&reach, &entry.name, "model_animation_graph");
            std::fs::metadata(&path)
                .and_then(|meta| meta.modified())
                .map(|when| when < cutoff)
                .unwrap_or(false)
                .then_some((entry, path))
        })
        .collect();
    if shared.is_empty() {
        eprintln!("skipping: the kit and the build share no untouched animation graphs");
        return;
    }
    let step = (shared.len() / 25).max(1);
    let (mut converted, mut animations, mut matching) = (0usize, 0usize, 0usize);
    let mut refused = Vec::new();
    for (entry, path) in shared.iter().step_by(step).take(25) {
        let (Ok(source), Ok(kit)) = (cache.read_tag(entry), TagFile::read(path)) else {
            continue;
        };
        let draft = match analyze(
            &source,
            "haloreach_mcc",
            "haloreach_mcc",
            &definitions,
            Some(&templates),
            &ConversionOptions::default(),
        ) {
            Ok(draft) => draft,
            // A graph can still refuse for reasons of its own -- the two
            // profiles disagree about some animation flags -- and that is a
            // different test's business, unless every one of them does.
            Err(error) => {
                refused.push(format!("{}: {error}", entry.name));
                continue;
            }
        };
        converted += 1;
        let ours = inline_animation_clips(&draft.tag);
        let theirs = inline_animation_clips(&kit);
        assert_eq!(
            ours.len(),
            theirs.len(),
            "{}: converted to {} animation(s) where the kit has {}",
            entry.name,
            ours.len(),
            theirs.len(),
        );
        for (index, (mine, kits)) in ours.iter().zip(&theirs).enumerate() {
            animations += 1;
            let Some(mine) = mine.as_ref() else {
                // An animation the build described and kept no data for is
                // written empty and in place, so it has nothing to decode.
                // Ten of the build's 3,212 graphs have one; `ghost` is one
                // of them, and it used to take this test down.
                if empty_animation_member(&draft.tag, index) {
                    animations -= 1;
                    continue;
                }
                panic!("{} animation {index} would not decode after converting", entry.name);
            };
            // The kit's clip is the oracle: one it cannot decode says
            // nothing about the conversion, so it is not counted.
            let Some(kits) = kits else {
                animations -= 1;
                continue;
            };
            if rest_pose_distance(mine, kits).is_some_and(|distance| distance <= 0.05) {
                matching += 1;
            }
        }
    }
    assert!(converted > 0 || refused.is_empty(), "every sampled animation graph was refused: {refused:#?}");
    if converted == 0 {
        eprintln!("skipping: no shared animation graph converted");
        return;
    }
    assert!(animations > 0, "{converted} graph(s) converted but carried no animations");
    assert_eq!(
        matching, animations,
        "{matching} of {animations} animation(s) rest at the pose the kit has them at",
    );
}

/// Every animation in a tag that holds its resources inline, decoded.
fn inline_animation_clips(tag: &TagFile) -> Vec<Option<crate::animation::AnimationClip>> {
    let mut out = Vec::new();
    let Some(groups) = tag.root().field_path("tag resource groups").and_then(|f| f.as_block())
    else {
        return out;
    };
    for group in 0..groups.len() {
        let Some(members) = groups
            .element(group)
            .and_then(|entry| entry.field("tag_resource"))
            .and_then(|field| field.as_resource())
            .and_then(|resource| resource.as_struct())
            .and_then(|payload| payload.field("group_members").and_then(|f| f.as_block()))
        else {
            continue;
        };
        for index in 0..members.len() {
            let Some(member) = members.element(index) else { continue };
            let Some(blob) = member.field("animation_data").and_then(|f| f.as_data()) else {
                out.push(None);
                continue;
            };
            let mut sizes = Vec::new();
            if let Some(declared) = member.field_path("data sizes").and_then(|f| f.as_struct()) {
                for name in declared.field_names() {
                    sizes.push((name.to_owned(), declared.read_int_any(name).unwrap_or(0) as i64));
                }
            }
            let group = crate::animation::AnimationGroup::for_blob(
                blob,
                (!sizes.is_empty()).then_some(crate::animation::PackedDataSizes { fields: sizes }),
                member.read_int_any("frame count").unwrap_or(1) as i16,
                member.read_int_any("node count").unwrap_or(0) as i8,
                None,
            );
            out.push(group.decode().ok());
        }
    }
    out
}

/// How far apart two rest poses are: the mean of the angle between paired
/// rotations and the distance between paired translations.
///
/// `None` when the two do not hold the same tracks: a converted clip whose
/// static tracks did not come across has nothing to compare, which must not
/// read as agreement. Two clips that both have no rest pose agree.
fn rest_pose_distance(
    a: &crate::animation::AnimationClip,
    b: &crate::animation::AnimationClip,
) -> Option<f32> {
    let (a, b) = (&a.static_tracks, &b.static_tracks);
    let same_shape = a.rotations.len() == b.rotations.len()
        && a.translations.len() == b.translations.len()
        && a.rotations.iter().zip(&b.rotations).all(|(l, r)| l.len() == r.len())
        && a.translations.iter().zip(&b.translations).all(|(l, r)| l.len() == r.len());
    if !same_shape {
        return None;
    }
    let (mut total, mut count) = (0.0f32, 0usize);
    for (left, right) in a.rotations.iter().zip(&b.rotations) {
        for (left, right) in left.iter().zip(right) {
            // A quaternion and its negation are the same rotation.
            let dot =
                (left.i * right.i + left.j * right.j + left.k * right.k + left.w * right.w).abs();
            total += (1.0 - dot.min(1.0)) * 2.0;
            count += 1;
        }
    }
    for (left, right) in a.translations.iter().zip(&b.translations) {
        for (left, right) in left.iter().zip(right) {
            total += ((left.x - right.x).powi(2)
                + (left.y - right.y).powi(2)
                + (left.z - right.z).powi(2))
            .sqrt();
            count += 1;
        }
    }
    Some(if count == 0 { 0.0 } else { total / count as f32 })
}

/// A struct's GUID reads the same whichever byte order its tag is in.
///
/// A GUID is four 32-bit words, so a big-endian tag stores each of them the
/// other way round. Read as sixteen loose bytes it never equals the same
/// struct's GUID in a little-endian tag -- and that is the identity key the
/// converter uses to decide two structs are the same type, so every
/// big-endian struct was failing that test against its own PC counterpart
/// and falling back to matching on field names.
#[test]
fn a_big_endian_tag_reads_the_same_struct_guids_as_a_little_endian_one() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK"))
    else {
        eprintln!("skipping: needs BLAM_TEST_REACH_X360_CACHE and HREK");
        return;
    };
    let cutoff =
        std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(SHIPPED_BEFORE_SECS);
    let (mut compared, mut agreed) = (0usize, 0usize);
    let mut differing: Vec<String> = Vec::new();
    for entry in cache.iter_tags().step_by(701).take(80) {
        let Some(extension) = crate::paths::group_tag_to_extension(entry.group_tag) else {
            continue;
        };
        let path = crate::paths::resolve_tag_path(&reach, &entry.name, extension);
        // An imported tag is this converter's own output; only one the kit
        // shipped says anything about how a GUID should read.
        if std::fs::metadata(&path)
            .and_then(|meta| meta.modified())
            .map(|when| when >= cutoff)
            .unwrap_or(true)
        {
            continue;
        }
        let (Ok(build), Ok(kit)) = (cache.read_tag(entry), TagFile::read(&path)) else {
            continue;
        };
        compared += 1;
        let (ours, theirs) = (build.root().definition().guid(), kit.root().definition().guid());
        if ours == theirs {
            agreed += 1;
        } else if differing.len() < 5 {
            let hex = |guid: [u8; 16]| {
                guid.iter().map(|byte| format!("{byte:02x}")).collect::<String>()
            };
            differing.push(format!("{extension}: {} vs {}", hex(ours), hex(theirs)));
        }
    }
    if compared < 5 {
        eprintln!("skipping: only {compared} tag(s) are in both the build and an untouched kit");
        return;
    }
    assert_eq!(
        agreed, compared,
        "{} of {compared} root struct GUID(s) disagree between the two byte orders: {differing:?}",
        compared - agreed,
    );
}

/// A lighting resource carries nothing at its root, and converts anyway.
///
/// `scenario_structure_lighting_resource` declares one byte of padding on
/// both sides and keeps its substance elsewhere, so the field walk has
/// nothing to match and the guard against an incompatible root fired on a
/// tag that had already converted completely.
#[test]
fn a_360_lighting_resource_converts_though_its_root_is_empty() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK"))
    else {
        eprintln!("skipping: needs BLAM_TEST_REACH_X360_CACHE and HREK");
        return;
    };
    let definitions = locate_definitions_root();
    let Ok(groups) = GameTagIndex::load(&definitions, "haloreach_mcc") else {
        eprintln!("skipping: no haloreach_mcc definitions");
        return;
    };
    let templates = NativeTemplateIndex::build(&reach, &groups);
    let group = u32::from_be_bytes(*b"sslt");
    let mut converted = 0usize;
    for entry in cache.iter_tags().filter(|entry| entry.group_tag == group).take(8) {
        let Ok(source) = cache.read_tag(entry) else { continue };
        match analyze(
            &source,
            "haloreach_mcc",
            "haloreach_mcc",
            &definitions,
            Some(&templates),
            &ConversionOptions::default(),
        ) {
            Ok(_) => converted += 1,
            Err(why) => panic!("{} would not convert: {why}", entry.name),
        }
    }
    if converted == 0 {
        eprintln!("skipping: the build has no lighting resources");
    }
}

/// A converted 360 bitmap must reproduce the kit's own pixels for the tags
/// the two builds share.
///
/// The kit's 2010-dated tag for the same name is the oracle. Restricting
/// the comparison to images whose size, format, type and mip count all
/// match keeps re-authored art out of it; what is left is the pixel path,
/// and it either lands on the same bytes or it does not.
///
/// The bar is deliberately not 100%: a handful of textures genuinely were
/// redrawn between the July 2011 build and the shipped game, and both of
/// the bugs this guards against -- the resource's two buffers read with
/// each other's sizes, and cube faces stored in Xenos rather than D3D
/// order -- took the rate to a fifth of this.
#[test]
fn a_360_bitmap_arrives_with_the_kits_own_pixels() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK"))
    else {
        eprintln!("skipping: needs BLAM_TEST_REACH_X360_CACHE and an HREK");
        return;
    };
    let definitions = locate_definitions_root();
    let Ok(groups) = GameTagIndex::load(&definitions, "haloreach_mcc") else {
        eprintln!("skipping: no haloreach_mcc definitions");
        return;
    };
    let templates = NativeTemplateIndex::build(&reach, &groups);
    // Only tags the kit has not had written over by an import of its own:
    // one of those is this converter's output, not an oracle.
    let cutoff =
        std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(SHIPPED_BEFORE_SECS);
    let shared: Vec<_> = cache
        .iter_tags()
        .filter(|entry| entry.group_tag == u32::from_be_bytes(*b"bitm"))
        .filter_map(|entry| {
            let path = crate::paths::resolve_tag_path(&reach, &entry.name, "bitmap");
            std::fs::metadata(&path)
                .and_then(|meta| meta.modified())
                .map(|when| when < cutoff)
                .unwrap_or(false)
                .then_some((entry, path))
        })
        .collect();
    if shared.is_empty() {
        eprintln!("skipping: the kit and the build share no untouched bitmaps");
        return;
    }
    let describe = |tag: &TagFile| -> Vec<String> {
        tag.root()
            .field_path("bitmaps")
            .and_then(|field| field.as_block())
            .map(|block| {
                (0..block.len())
                    .filter_map(|index| block.element(index))
                    .map(|image| {
                        format!(
                            "{}x{}x{} {} {} mips={}",
                            image.read_int_any("width").unwrap_or(-1),
                            image.read_int_any("height").unwrap_or(-1),
                            image.read_int_any("depth").unwrap_or(-1),
                            image.read_enum_name("format").unwrap_or_default(),
                            image.read_enum_name("type").unwrap_or_default(),
                            image.read_int_any("mipmap count").unwrap_or(-1),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default()
    };
    let pixels = |tag: &TagFile| {
        tag.root()
            .field_path("processed pixel data")
            .and_then(|field| field.as_data())
            .map(<[u8]>::to_vec)
            .unwrap_or_default()
    };
    let step = (shared.len() / 200).max(1);
    let (mut comparable, mut exact) = (0usize, 0usize);
    let mut misses: Vec<String> = Vec::new();
    // A refusal is the conversion under test failing, not a bitmap that is
    // not comparable.
    let mut refused = Vec::new();
    for (entry, path) in shared.iter().step_by(step).take(200) {
        let (Ok(source), Ok(stock)) = (cache.read_tag(entry), TagFile::read(path)) else {
            continue;
        };
        let draft = match analyze(
            &source,
            "haloreach_mcc",
            "haloreach_mcc",
            &definitions,
            Some(&templates),
            &ConversionOptions::default(),
        ) {
            Ok(draft) => draft,
            Err(error) => {
                refused.push(format!("{}: {error}", entry.name));
                continue;
            }
        };
        if describe(&draft.tag) != describe(&stock) {
            continue;
        }
        let (ours, theirs) = (pixels(&draft.tag), pixels(&stock));
        if theirs.is_empty() {
            continue;
        }
        comparable += 1;
        assert_eq!(
            ours.len(),
            theirs.len(),
            "{}: {} byte(s) of pixels where the kit has {}",
            entry.name,
            ours.len(),
            theirs.len(),
        );
        if ours == theirs {
            exact += 1;
        } else if misses.len() < 5 {
            misses.push(entry.name.clone());
        }
    }
    assert!(comparable > 0 || refused.is_empty(), "every sampled bitmap was refused: {refused:#?}");
    if comparable < 20 {
        eprintln!("skipping: only {comparable} bitmap(s) were comparable");
        return;
    }
    // A regression floor, not a statement that the rest are right.
    //
    // Measured over the whole comparable set: 363 of 492 are exact, 15
    // differ by at most 16 in a channel -- decode rounding -- and 59 differ
    // by up to 255, which is not rounding and is not explained. Some of
    // that is a year of art between a July 2011 build and a 2010-dated kit
    // tag; how much is unknown, and until it is, a threshold above the
    // measured rate is only a test nobody can run.
    //
    // This test also spent months passing without running at all: with
    // `BLAM_TEST_HREK` set, `kit_tags` used to hand back the kit rather than
    // its `tags` directory, so every path missed and it skipped.
    assert!(
        exact * 100 >= comparable * 70,
        "only {exact} of {comparable} converted bitmap(s) match the kit's own pixels, \
         which is below the rate this last measured; e.g. {misses:?}"
    );
}

/// A model whose meshes are `skinned compressed` brings its geometry.
///
/// The format is a `rigid compressed` vertex with four bone indices and
/// four weights appended. Nothing decoded it, so hydration failed, so the
/// api resource was left behind, so the whole tag was refused -- and
/// because the cache reader throws hydration errors away, the refusal said
/// only that the two tags have different byte orders. Reach's vehicles and
/// bipeds use the format.
#[test]
fn a_360_model_with_compressed_skinning_arrives_with_its_meshes() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK"))
    else {
        eprintln!("skipping: needs BLAM_TEST_REACH_X360_CACHE and an HREK");
        return;
    };
    let definitions = locate_definitions_root();
    let Ok(groups) = GameTagIndex::load(&definitions, "haloreach_mcc") else {
        eprintln!("skipping: no haloreach_mcc definitions");
        return;
    };
    let templates = NativeTemplateIndex::build(&reach, &groups);
    let group = u32::from_be_bytes(*b"mode");
    let mut looked = 0usize;
    for entry in cache.iter_tags().filter(|entry| entry.group_tag == group) {
        if looked >= 1 {
            break;
        }
        if cache.resolve_cache_block(entry).is_none() {
            continue;
        }
        let Ok(source) = cache.read_tag(entry) else { continue };
        if !uses_compressed_skinning(&source) {
            continue;
        }
        looked += 1;
        // Hydration fills these in, and it is the step that used to give up
        // on this format.
        assert_eq!(
            crate::render_geometry::author_geometry_populated(&source),
            Some(true),
            "{} did not hydrate its geometry",
            entry.name,
        );
        if let Err(why) = analyze(
            &source,
            "haloreach_mcc",
            "haloreach_mcc",
            &definitions,
            Some(&templates),
            &ConversionOptions::default(),
        ) {
            panic!("{} would not convert: {why}", entry.name);
        }
    }
    if looked == 0 {
        eprintln!("skipping: no readable model uses compressed skinning");
    }
}

/// Whether any mesh in a tag names the `skinned compressed` vertex format.
fn uses_compressed_skinning(tag: &TagFile) -> bool {
    let mut pending = vec![tag.root()];
    while let Some(value) = pending.pop() {
        if let Some(meshes) = value.field("meshes").and_then(|f| f.as_block()) {
            for index in 0..meshes.len() {
                let named = meshes
                    .element(index)
                    .and_then(|mesh| mesh.read_enum_name("vertex type"));
                if named.as_deref() == Some("skinned compressed") {
                    return true;
                }
            }
        }
        for name in value.field_names() {
            if let Some(nested) = value.field(name).and_then(|f| f.as_struct()) {
                pending.push(nested);
            }
        }
    }
    false
}

/// A graph the build kept no data for keeps every member in its place.
///
/// The tag cache holds what was resident when the build was captured, not
/// an archive, so a member can arrive with its sizes filled in and nothing
/// where its stream should be. Ten graphs of the 3,212 in the build are
/// like that -- 37 members of 23,513.
///
/// Dropping such a member was tried on a live kit and is wrong: a member is
/// found by its position, so removing one moves every member after it and
/// Sapien halts with `#5 is not a valid model_animation_tag_resource_member
/// index in [#0, #4)`. So the converter empties it in place instead: the
/// indices hold, its sizes and frame count say it has nothing, and the
/// report says it is "present but empty". No member of the 1,429 in a
/// shipped kit graph looks like that, which is why it is reported rather
/// than passed over; refusing the graph instead would lose a vehicle over
/// two of its twenty-three animations.
#[test]
fn a_360_graph_missing_its_data_keeps_every_member_in_place() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK"))
    else {
        eprintln!("skipping: needs BLAM_TEST_REACH_X360_CACHE and an HREK");
        return;
    };
    let definitions = locate_definitions_root();
    let Ok(groups) = GameTagIndex::load(&definitions, "haloreach_mcc") else {
        eprintln!("skipping: no haloreach_mcc definitions");
        return;
    };
    let templates = NativeTemplateIndex::build(&reach, &groups);
    let group = u32::from_be_bytes(*b"jmad");
    let convert = |source: &TagFile| {
        analyze(
            source,
            "haloreach_mcc",
            "haloreach_mcc",
            &definitions,
            Some(&templates),
            &ConversionOptions::default(),
        )
    };

    let mut emptied = 0usize;
    let mut carried = 0usize;
    // The affected graphs are ten of 3,212, so they are looked up rather
    // than searched for -- scanning until one turns up is three minutes.
    let affected = ["reach_moah", "ghost", "cargo_truck"];
    for entry in cache.iter_tags().filter(|entry| entry.group_tag == group) {
        if emptied > 0 && carried > 0 {
            break;
        }
        let named = affected
            .iter()
            .any(|want| entry.name.ends_with(want));
        if !named && carried > 0 {
            continue;
        }
        if cache.resolve_tag_block(entry).is_none() {
            continue;
        }
        let Ok(source) = cache.read_tag(entry) else { continue };
        let declared = source_animation_members(&source);
        if declared == 0 {
            continue;
        }
        let missing = source_members_without_data(&source);
        match (missing > 0, convert(&source)) {
            // Missing data: the member stays where it is, emptied, and the
            // report says so. Every member the build described is still
            // there -- one removed moves all the rest, and a member is
            // found by its position.
            (true, Ok(draft)) => {
                let written = count_animation_members(&draft.tag);
                assert_eq!(
                    written, declared,
                    "{} came across with {written} member(s) where the build has {declared}; \
                     a member is indexed by its position, so losing one moves all the rest",
                    entry.name,
                );
                assert!(
                    draft
                        .report
                        .issues
                        .iter()
                        .any(|issue| issue.message.contains("present but empty")),
                    "{} emptied {missing} animation(s) without saying so",
                    entry.name,
                );
                emptied += 1;
            }
            (true, Err(why)) => panic!(
                "{} would not convert, though only {missing} of its animation(s) are \
                 missing data: {why}",
                entry.name,
            ),
            // Everything present: every member comes across, in its place.
            (false, Ok(draft)) => {
                if carried > 0 {
                    continue;
                }
                let written = count_animation_members(&draft.tag);
                assert_eq!(
                    written, declared,
                    "{} came across with {written} member(s) where the build has {declared}; \
                     a member is indexed by its position, so losing one moves all the rest",
                    entry.name,
                );
                carried += 1;
            }
            // A graph can be refused for reasons that have nothing to do
            // with its resource -- an audited field loss, most often -- and
            // those are somebody else's test.
            (false, Err(why)) => assert!(
                !why.contains("pageable resource"),
                "{} has all its animation data and still lost its resource: {why}",
                entry.name,
            ),
        }
    }
    if emptied == 0 {
        eprintln!("note: no readable graph in the build is missing animation data");
    }
    assert!(carried > 0, "no graph carried its animations at all");
}

/// Members whose sizes promise a stream the build did not keep.
fn source_members_without_data(tag: &TagFile) -> usize {
    let mut total = 0usize;
    let Some(groups) = tag
        .root()
        .field_path("tag resource groups")
        .and_then(|field| field.as_block())
    else {
        return 0;
    };
    for index in 0..groups.len() {
        let Some(resource) = groups
            .element(index)
            .and_then(|group| group.field("tag_resource"))
            .and_then(|field| field.as_resource())
        else {
            continue;
        };
        let Some(state) = resource.xsync_state() else { continue };
        let primary = resource.exploded_payload().unwrap_or(&[]);
        let Some(members) = crate::animation::resource::read_members(state, primary) else {
            continue;
        };
        for member in &members {
            let declared: i64 = member.data_sizes.iter().map(|size| *size as i64).sum();
            if member.animation_data.is_empty() && declared > 0 {
                total += 1;
            }
        }
    }
    total
}

/// How many members the build's own resource holds.
fn source_animation_members(tag: &TagFile) -> usize {
    let mut total = 0usize;
    let Some(groups) = tag
        .root()
        .field_path("tag resource groups")
        .and_then(|field| field.as_block())
    else {
        return 0;
    };
    for index in 0..groups.len() {
        let Some(resource) = groups
            .element(index)
            .and_then(|group| group.field("tag_resource"))
            .and_then(|field| field.as_resource())
        else {
            continue;
        };
        let Some(state) = resource.xsync_state() else { continue };
        let primary = resource.exploded_payload().unwrap_or(&[]);
        if let Some(members) = crate::animation::resource::read_members(state, primary) {
            total += members.len();
        }
    }
    total
}

/// Every `group_members` element a converted graph carries.
fn count_animation_members(tag: &TagFile) -> usize {
    let Some(groups) = tag
        .root()
        .field_path("tag resource groups")
        .and_then(|field| field.as_block())
    else {
        return 0;
    };
    let mut total = 0usize;
    for index in 0..groups.len() {
        let Some(list) = groups
            .element(index)
            .and_then(|group| group.field("tag_resource"))
            .and_then(|field| field.as_resource())
            .and_then(|resource| resource.as_struct())
            .and_then(|payload| {
                payload
                    .field("group_members")
                    .and_then(|field| field.as_block())
            })
        else {
            continue;
        };
        total += list.len();
    }
    total
}

/// Turning a Curve stream round leaves no byte behind.
///
/// Curve is swapped by walking rather than by a map: the ordinary decoder
/// runs over the big-endian stream and the words it read are the words to
/// turn round. That is only correct while the decoder reads everything the
/// engine reads, and it did not -- it stepped over two header words it had
/// no use for, in every stream in the build. They stayed big-endian, and
/// Sapien halted inside `curve_codec.cpp` the moment such an animation
/// played.
///
/// The decode tests cannot catch that, because the decoder is correct about
/// everything it looks at. The only question that catches it is this one:
/// which bytes did the walk never touch at all.
///
/// Runs of `0xFF` are excused -- they read the same either way, so leaving
/// one alone costs nothing, and the streams end with them.
#[test]
fn a_360_curve_stream_is_turned_round_whole() {
    let Some(cache) = reach_x360_cache() else {
        eprintln!("skipping: needs BLAM_TEST_REACH_X360_CACHE");
        return;
    };
    let group = u32::from_be_bytes(*b"jmad");
    let (mut streams, mut gappy) = (0usize, 0usize);
    let mut first: Option<String> = None;
    for entry in cache.iter_tags().filter(|entry| entry.group_tag == group) {
        // A sample: the answer is a property of the format, not of any one
        // graph, and reading the whole corpus is minutes.
        if streams >= 200 {
            break;
        }
        if cache.resolve_tag_block(entry).is_none() {
            continue;
        }
        let Ok(tag) = cache.read_tag(entry) else { continue };
        let Some(groups) = tag
            .root()
            .field_path("tag resource groups")
            .and_then(|field| field.as_block())
        else {
            continue;
        };
        for index in 0..groups.len() {
            let Some(resource) = groups
                .element(index)
                .and_then(|group| group.field("tag_resource"))
                .and_then(|field| field.as_resource())
            else {
                continue;
            };
            let Some(state) = resource.xsync_state() else { continue };
            let primary = resource.exploded_payload().unwrap_or(&[]);
            let Some(members) = crate::animation::resource::read_members(state, primary)
            else {
                continue;
            };
            for member in &members {
                let mut at = 0usize;
                for section in 0..2usize {
                    let size = member.data_sizes[section].max(0) as usize;
                    let start = at;
                    at += size;
                    let Some(stream) = member.animation_data.get(start..start + size) else {
                        continue;
                    };
                    let Some(codec) = stream
                        .first()
                        .and_then(|byte| crate::animation::codec::Codec::from_byte(*byte))
                    else {
                        continue;
                    };
                    let revised = codec == crate::animation::codec::Codec::RevisedCurve;
                    if !revised && codec != crate::animation::codec::Codec::Curve {
                        continue;
                    }
                    let frames = if section == 0 { 1 } else { member.frame_count.max(1) as u16 };
                    streams += 1;
                    // A curve stream the walker cannot get through is the
                    // walker failing, not a stream to leave out of the count.
                    let Some(words) = crate::animation::codec::curve_word_offsets(
                        stream, codec, frames, revised,
                    ) else {
                        gappy += 1;
                        first.get_or_insert_with(|| {
                            format!("{} group {index}: the walk did not get through", entry.name)
                        });
                        continue;
                    };
                    let mut painted = vec![false; size];
                    // The codec byte and the three node counts are single
                    // bytes and stay as they are.
                    for byte in painted.iter_mut().take(4) {
                        *byte = true;
                    }
                    for (offset, width) in &words {
                        let end = (*offset + *width as usize).min(size);
                        for flag in painted.iter_mut().take(end).skip(*offset) {
                            *flag = true;
                        }
                    }
                    let missed = (0..size)
                        .filter(|byte| !painted[*byte] && stream[*byte] != 0xFF)
                        .count();
                    if missed > 0 {
                        gappy += 1;
                        first.get_or_insert_with(|| {
                            format!("{} group {index}: {missed} byte(s)", entry.name)
                        });
                    }
                }
            }
        }
    }
    if streams == 0 {
        eprintln!("skipping: the build holds no readable curve streams");
        return;
    }
    assert_eq!(
        gappy,
        0,
        "{gappy} of {streams} curve stream(s) keep bytes the swap never turns round, \
         first at {}",
        first.unwrap_or_default(),
    );
}

/// A turned-round animation blob is the kit's own bytes.
///
/// The strongest check available, and the one that found four separate
/// faults nothing else could see. Decoding tests cannot: the decoder is
/// correct about everything it looks at, and every one of these was a field
/// it either never looked at or looked at through the wrong width.
///
///  * two header words the walk stepped over, so they were never swapped;
///  * a keyframe's `p2`, read twice because the walk backs up to make it the
///    next `p1` -- and swapped twice, which is not swapped at all;
///  * the two fields a node header calls unused, which are byte pairs;
///  * the tail of `uncompressed_data`, which is node indices, one byte each,
///    inside a section that was being swept as words.
///
/// HREK ships graphs the 2011 build also has. The kit tag must be dated
/// before 2020 or it is this converter's own output, which proves nothing --
/// `camera.model_animation_graph` is exactly that trap.
#[test]
fn a_360_animation_blob_matches_the_kits_own_bytes() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK"))
    else {
        eprintln!("skipping: needs BLAM_TEST_REACH_X360_CACHE and an HREK");
        return;
    };
    let group = u32::from_be_bytes(*b"jmad");
    let (mut compared, mut identical) = (0usize, 0usize);
    let mut first_bad: Option<String> = None;
    for entry in cache.iter_tags().filter(|entry| entry.group_tag == group) {
        if compared >= 60 {
            break;
        }
        if cache.resolve_tag_block(entry).is_none() {
            continue;
        }
        let twin = crate::paths::resolve_tag_path(&reach, &entry.name, "model_animation_graph");
        let Ok(meta) = std::fs::metadata(&twin) else { continue };
        let shipped = meta
            .modified()
            .ok()
            .and_then(|when| when.duration_since(std::time::UNIX_EPOCH).ok())
            .is_some_and(|age| age.as_secs() < SHIPPED_BEFORE_SECS);
        if !shipped {
            continue;
        }
        let (Ok(source), Ok(kit)) = (cache.read_tag(entry), TagFile::read(&twin)) else {
            continue;
        };
        let theirs = kit_animation_blobs(&kit);
        if theirs.is_empty() {
            continue;
        }
        for (key, (mut blob, sizes, frames)) in build_animation_blobs(&source) {
            let Some(yours) = theirs.get(&key) else { continue };
            if blob.len() != yours.len() {
                continue;
            }
            compared += 1;
            // The swap is what is under test: one that errors counts against
            // it rather than dropping the blob from the comparison.
            if let Err(error) = crate::animation::byte_order::swap_animation_blob(&mut blob, &sizes, frames) {
                first_bad.get_or_insert_with(|| format!("{} {key:?} did not swap: {error}", entry.name));
                continue;
            }
            if blob == *yours {
                identical += 1;
            } else {
                let at = blob
                    .iter()
                    .zip(yours.iter())
                    .position(|(a, b)| a != b)
                    .unwrap_or(0);
                first_bad.get_or_insert_with(|| {
                    format!("{} {key:?} differs from byte {at}", entry.name)
                });
            }
        }
    }
    if compared == 0 {
        eprintln!("skipping: the kit and the build share no untouched animation blobs");
        return;
    }
    assert_eq!(
        identical,
        compared,
        "{} of {compared} blob(s) are not the kit's own bytes; {}",
        compared - identical,
        first_bad.unwrap_or_default(),
    );
}

/// A blob, its section sizes and its frame count.
type SizedBlob = (Vec<u8>, [i32; 17], u16);

/// `(group, member)` -> the 360 blob, its section sizes and frame count.
fn build_animation_blobs(tag: &TagFile) -> Vec<((usize, usize), SizedBlob)> {
    let mut out = Vec::new();
    let Some(groups) = tag
        .root()
        .field_path("tag resource groups")
        .and_then(|field| field.as_block())
    else {
        return out;
    };
    for index in 0..groups.len() {
        let Some(resource) = groups
            .element(index)
            .and_then(|group| group.field("tag_resource"))
            .and_then(|field| field.as_resource())
        else {
            continue;
        };
        let Some(state) = resource.xsync_state() else { continue };
        let primary = resource.exploded_payload().unwrap_or(&[]);
        let Some(members) = crate::animation::resource::read_members(state, primary) else {
            continue;
        };
        for (member, held) in members.iter().enumerate() {
            out.push((
                (index, member),
                (
                    held.animation_data.clone(),
                    held.data_sizes,
                    held.frame_count.max(1) as u16,
                ),
            ));
        }
    }
    out
}

/// `(group, member)` -> the kit's inline blob.
fn kit_animation_blobs(tag: &TagFile) -> std::collections::BTreeMap<(usize, usize), Vec<u8>> {
    let mut out = std::collections::BTreeMap::new();
    let Some(groups) = tag
        .root()
        .field_path("tag resource groups")
        .and_then(|field| field.as_block())
    else {
        return out;
    };
    for index in 0..groups.len() {
        let Some(list) = groups
            .element(index)
            .and_then(|group| group.field("tag_resource"))
            .and_then(|field| field.as_resource())
            .and_then(|resource| resource.as_struct())
            .and_then(|payload| {
                payload
                    .field("group_members")
                    .and_then(|field| field.as_block())
            })
        else {
            continue;
        };
        for member in 0..list.len() {
            let Some(blob) = list
                .element(member)
                .and_then(|element| element.field("animation_data"))
                .and_then(|field| field.as_data())
            else {
                continue;
            };
            out.insert((index, member), blob.to_vec());
        }
    }
    out
}

/// Whether the nth inline animation member carries no stream at all.
fn empty_animation_member(tag: &TagFile, wanted: usize) -> bool {
    let Some(groups) = tag
        .root()
        .field_path("tag resource groups")
        .and_then(|field| field.as_block())
    else {
        return false;
    };
    let mut at = 0usize;
    for index in 0..groups.len() {
        let Some(list) = groups
            .element(index)
            .and_then(|group| group.field("tag_resource"))
            .and_then(|field| field.as_resource())
            .and_then(|resource| resource.as_struct())
            .and_then(|payload| {
                payload.field("group_members").and_then(|field| field.as_block())
            })
        else {
            continue;
        };
        for member in 0..list.len() {
            if at == wanted {
                return list
                    .element(member)
                    .and_then(|element| element.field("animation_data"))
                    .and_then(|field| field.as_data())
                    .is_none_or(|data| data.is_empty());
            }
            at += 1;
        }
    }
    false
}

/// A converted tag names no compiled buffer it did not bring.
///
/// Deliberately general. The first version of this test asked about one
/// field, `per_instance_lightmap_texcoords_vertex_buffer`, passed, and the
/// engine asserted on the very same index -- because a lightmap holds a
/// second list of buffer indices, `bsp per-vertex run-time data`, hanging
/// off its own block rather than off a geometry struct. Naming fields one at
/// a time is how that was missed twice, so this asks the question the engine
/// actually asks: is there any index into the compiled buffers left, when
/// the tag carries no compiled buffers at all.
///
/// A shipped `scenario_lightmap_bsp_data` answers no -- 20_sword_slayer has
/// 4,456 mesh buffer indices, every one of them zero, and both blocks empty.
#[test]
fn a_360_tag_names_no_buffer_it_did_not_bring() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK"))
    else {
        eprintln!("skipping: needs BLAM_TEST_REACH_X360_CACHE and an HREK");
        return;
    };
    let definitions = locate_definitions_root();
    let Ok(groups) = GameTagIndex::load(&definitions, "haloreach_mcc") else {
        eprintln!("skipping: no haloreach_mcc definitions");
        return;
    };
    let templates = NativeTemplateIndex::build(&reach, &groups);
    let group = u32::from_be_bytes(*b"Lbsp");
    // The build kept bytes for 150 of its 1,020 lightmaps; the rest cannot
    // be read at all, let alone converted. Take the first one that actually
    // carries dangling indices, so a pass that quietly stopped running fails
    // here rather than looking like a success.
    let mut checked = 0usize;
    for entry in cache.iter_tags().filter(|entry| entry.group_tag == group) {
        if checked >= 2 {
            break;
        }
        if cache.resolve_tag_block(entry).is_none() {
            continue;
        }
        let Ok(source) = cache.read_tag(entry) else { continue };
        let (before, high) = dangling_buffer_references(&source);
        if before == 0 {
            continue;
        }
        checked += 1;
        let draft = match analyze(
            &source,
            "haloreach_mcc",
            "haloreach_mcc",
            &definitions,
            Some(&templates),
            &ConversionOptions::default(),
        ) {
            Ok(draft) => draft,
            // The sample is a lightmap the build kept bytes for and that
            // carries dangling indices: a refusal is the pass failing, not
            // a reason to look elsewhere.
            Err(why) => panic!("{} would not convert: {why}", entry.name),
        };
        let (after, _) = dangling_buffer_references(&draft.tag);
        assert_eq!(
            after, 0,
            "{} kept {after} reference(s) into compiled buffers it does not carry \
             (the source had {before}, reaching #{high})",
            entry.name,
        );
    }
    if checked == 0 {
        eprintln!("skipping: no readable lightmap carried a buffer reference");
    }
}

/// Every surviving pointer into the compiled geometry buffers: how many, and
/// the highest index named.
///
/// Counts a mesh's own `vertex buffer index` entries only when they are
/// non-zero -- a settled mesh keeps the array and zeroes it, which is what a
/// kit's own tag looks like -- and counts every element of a block that
/// exists solely to name buffers, because a kit's own tag has none.
fn dangling_buffer_references(tag: &TagFile) -> (usize, i128) {
    fn walk(value: &TagStruct<'_>, found: &mut usize, high: &mut i128, depth: usize) {
        if depth > 24 {
            return;
        }
        for field in value.fields() {
            // Reach's stored names carry markup (`vertex buffer index*`),
            // so compare the clean key, not the raw name.
            let name = clean_field_key(field.name());
            if name == "vertex buffer index"
                && let Some(index) = field.value().and_then(|value| value.int_any())
                && index != 0
            {
                *found += 1;
                *high = (*high).max(index);
            }
            if let Some(block) = field.as_block() {
                if COMPILED_BUFFER_BLOCK_NAMES.contains(&name.as_str()) {
                    *found += block.len();
                }
                for index in 0..block.len() {
                    if let Some(element) = block.element(index) {
                        walk(&element, found, high, depth + 1);
                    }
                }
            } else if let Some(array) = field.as_array() {
                for index in 0..array.len() {
                    if let Some(element) = array.element(index) {
                        walk(&element, found, high, depth + 1);
                    }
                }
            } else if let Some(nested) = field.as_struct() {
                walk(&nested, found, high, depth + 1);
            } else if let Some(resource) = field.as_resource()
                && let Some(nested) = resource.as_struct()
            {
                walk(&nested, found, high, depth + 1);
            }
        }
    }
    let mut found = 0usize;
    let mut high = -1i128;
    walk(&tag.root(), &mut found, &mut high, 0);
    (found, high)
}

#[test]
fn a_marked_up_compiled_buffer_block_still_counts_as_a_dangling_reference() {
    let definitions = locate_definitions_root();
    let mut tag =
        TagFile::new(definitions.join("haloreach_mcc/scenario_lightmap_bsp_data.json")).unwrap();
    assert_eq!(dangling_buffer_references(&tag).0, 0, "a fresh tag names no buffer");
    // Stored as `per_instance_lightmap_texcoords_vertex_buffer*`.
    tag.root_mut()
        .field_path_mut("imported geometry/per_instance_lightmap_texcoords_vertex_buffer")
        .unwrap()
        .as_block_mut()
        .unwrap()
        .add_element();
    assert_eq!(dangling_buffer_references(&tag).0, 1);
}

/// Kept beside the converter's own table on purpose: if a block is added
/// there and not here, this test stops covering it. Entries are clean keys
/// ([`clean_field_key`]): lowercase, markup stripped.
const COMPILED_BUFFER_BLOCK_NAMES: [&str; 2] = [
    "per_instance_lightmap_texcoords_vertex_buffer",
    "bsp per-vertex run-time data",
];

/// A converted 360 BSP must describe itself as uncompiled.
///
/// The GPU buffers do not come across -- they are Xenos-shaped and this
/// engine cannot read them -- so the tag has to stop claiming they exist.
/// A kit's own BSPs are unanimous about how: `processed` clear, every
/// `index buffer index` -1, every vertex buffer slot 0, and no
/// `rigid compressed` in sight. Left as the 360 wrote them, the engine
/// looks for buffers that are not there.
#[test]
fn a_360_bsp_arrives_described_as_uncompiled() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK"))
    else {
        eprintln!("skipping: needs BLAM_TEST_REACH_X360_CACHE and an HREK");
        return;
    };
    let definitions = locate_definitions_root();
    let Ok(groups) = GameTagIndex::load(&definitions, "haloreach_mcc") else {
        eprintln!("skipping: no haloreach_mcc definitions");
        return;
    };
    let templates = NativeTemplateIndex::build(&reach, &groups);
    let group = u32::from_be_bytes(*b"sbsp");
    let Some(entry) = cache
        .iter_tags()
        .filter(|entry| entry.group_tag == group)
        .find(|entry| cache.read_tag(entry).is_ok())
    else {
        eprintln!("skipping: the build has no readable BSP");
        return;
    };
    let Ok(source) = cache.read_tag(entry) else { return };
    let draft = match analyze(
        &source,
        "haloreach_mcc",
        "haloreach_mcc",
        &definitions,
        Some(&templates),
        &ConversionOptions::default(),
    ) {
        Ok(draft) => draft,
        // The premise held (the build has a readable BSP), so a refusal is
        // the conversion under test failing.
        Err(why) => panic!("{} would not convert: {why}", entry.name),
    };
    let root = draft.tag.root();
    if let Some(TagFieldData::LongFlags { names, .. }) = root
        .field_path("render geometry/runtime flags")
        .and_then(|field| field.value())
    {
        assert!(
            !names.iter().any(|(_, name)| name == "processed"),
            "{}: the geometry still claims it has been processed",
            entry.name,
        );
    }
    let Some(meshes) = root
        .field_path("render geometry/meshes")
        .and_then(|field| field.as_block())
    else {
        eprintln!("skipping: {} has no meshes", entry.name);
        return;
    };
    assert!(!meshes.is_empty(), "{}: no meshes to check", entry.name);
    for index in 0..meshes.len() {
        let Some(mesh) = meshes.element(index) else { continue };
        assert_eq!(
            mesh.read_int_any("index buffer index"),
            Some(-1),
            "{} mesh {index}: still names an index buffer",
            entry.name,
        );
        let vertex_type = mesh.read_enum_name("vertex type").unwrap_or_default();
        assert!(
            !vertex_type.ends_with(" compressed"),
            "{} mesh {index}: vertex type is {vertex_type}, which only the 360 compiles",
            entry.name,
        );
        if let Some(slots) = mesh.field("vertex buffer indices").and_then(|f| f.as_array()) {
            for slot in 0..slots.len() {
                let Some(slot_elem) = slots.element(slot) else { continue };
                assert_eq!(
                    slot_elem.read_int_any("vertex buffer index"),
                    Some(0),
                    "{} mesh {index}: vertex buffer slot {slot} still names a buffer",
                    entry.name,
                );
            }
        }
    }
}

/// Every image assembles to exactly the byte count its own tag declares.
///
/// A 360 bitmap tag carries both mirrors: the `xenon bitmaps` block that
/// describes what the 360 stored, and the `bitmaps` block that describes
/// what a PC build would. The PC block's `pixels size` is therefore ground
/// truth for this conversion, written by the same tool chain that would have
/// built the PC tag, and it is not a number this code can talk itself into.
///
/// It also covers far more than a size. Landing on it means every mip level
/// was found at the right offset, every cube face and array layer was
/// walked, the packed tail of small mips was read out of its shared tile,
/// and a format the PC ships decoded was decoded rather than copied. Any one
/// of those going wrong moves the total.
#[test]
fn a_360_bitmap_assembles_to_the_size_its_tag_declares() {
    let Some(cache) = reach_x360_cache() else {
        eprintln!("skipping: needs BLAM_TEST_REACH_X360_CACHE");
        return;
    };
    let tag_group = u32::from_be_bytes(*b"bitm");
    let (mut checked, mut wrong) = (0, 0);
    let mut examples: Vec<String> = Vec::new();
    for entry in cache
        .iter_tags()
        .filter(|entry| entry.group_tag == tag_group && !entry.name.is_empty())
        .step_by(23)
        .take(800)
    {
        let Ok(source) = cache.read_tag_by_name(tag_group, &entry.name) else {
            continue;
        };
        let Ok(bitmap) = crate::bitmap::Bitmap::new(&source) else {
            continue;
        };
        let Some(pc_images) = source
            .root()
            .field_path("bitmaps")
            .and_then(|field| field.as_block())
        else {
            continue;
        };
        for index in 0..bitmap.len() {
            let (Some(image), Some(pc)) = (bitmap.image(index), pc_images.element(index))
            else {
                continue;
            };
            let Ok(raw) = image.pixel_bytes() else { continue };
            let declared = pc.read_int_any("pixels size").unwrap_or(0).max(0) as usize;
            if declared == 0 {
                continue;
            }
            let source_format = image.format().ok();
            let target_format = pc
                .read_enum_name("format")
                .and_then(|name| crate::bitmap::BitmapFormat::from_schema_name(&name));
            let built = match (source_format, target_format) {
                (Some(from), Some(to)) if from != to => {
                    match crate::bitmap::encode::transcode_levels(
                        from,
                        to,
                        crate::bitmap::encode::SurfaceDims::of(&image),
                        raw,
                        crate::bitmap::P8Palette::Halo2,
                    ) {
                        Ok(packed) => packed.len(),
                        // The transcode is under test too: a failure is a
                        // wrong image, not one with nothing to check.
                        Err(error) => {
                            checked += 1;
                            wrong += 1;
                            if examples.len() < 8 {
                                examples.push(format!("{}[{index}]: transcode failed: {error:?}", entry.name));
                            }
                            continue;
                        }
                    }
                }
                _ => raw.len(),
            };
            checked += 1;
            if built != declared {
                wrong += 1;
                if examples.len() < 8 {
                    examples.push(format!(
                        "{}[{index}] {}x{} {} {} mips={} layers={}: built {built}, tag says \
                         {declared}",
                        entry.name,
                        image.width(),
                        image.height(),
                        image.format_name().unwrap_or_default(),
                        image.type_name().unwrap_or_default(),
                        image.mipmap_levels(),
                        image.layer_count(),
                    ));
                }
            }
        }
    }
    assert!(checked > 100, "only {checked} images had anything to check");
    assert_eq!(wrong, 0, "{wrong} of {checked} images: {examples:#?}");
}

/// A sound arrives in the shape the destination's own sounds are in.
///
/// An Xbox 360 build keeps a sound's samples in the tag as an XMA stream.
/// MCC Reach does not: every one of its own sound tags carries
/// `sound data resource` null and names an FMOD bank instead. So the stream
/// is the one part of the tag that cannot move, and also the one part the
/// destination has no use for — the tag arrives complete otherwise and finds
/// its samples by name in the kit's banks, as a stock tag there does.
///
/// The conversion catalog refuses `sound` for every pair, which is right
/// across engines and wrong within one; this is the test that keeps the
/// carve-out honest.
#[test]
fn a_360_sound_arrives_with_its_audio_left_to_the_kit() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK"))
    else {
        eprintln!("skipping: needs BLAM_TEST_REACH_X360_CACHE and HREK");
        return;
    };
    let definitions = locate_definitions_root();
    let templates = reach_templates(&reach, &definitions);
    let mut checked = 0;
    for entry in cache
        .iter_tags()
        .filter(|entry| entry.group_tag == u32::from_be_bytes(*b"snd!") && !entry.name.is_empty())
        .step_by(997)
    {
        let Some(source) = read_cache_tag(&cache, *b"snd!", &entry.name) else {
            continue;
        };
        let draft = convert_into_reach(&source, &templates, &definitions)
            .unwrap_or_else(|error| panic!("{} refused: {error}", entry.name));
        assert_eq!(draft.tag.endian, Endian::Le);
        // Null, not carried: 360 audio under a Reach MCC header would be a
        // tag that looks playable and is not.
        let carried = draft
            .tag
            .root()
            .field_path("sound data resource")
            .and_then(|field| field.as_resource())
            .map(|resource| resource.kind());
        assert!(
            matches!(carried, None | Some(TagResourceKind::Null)),
            "{} kept its Xbox 360 audio stream",
            entry.name
        );
        checked += 1;
        if checked >= 4 {
            break;
        }
    }
    assert!(checked > 0, "no sound converted out of the 360 cache");
}

/// What fraction of every tag class in a 360 build converts, class by class.
///
/// The measure behind "translate everything that can be translated", kept in
/// the tree because the answer moves: a build has 200-odd classes and the
/// only honest way to know which ones still refuse is to try them all. Prints
/// a table of `class, tags in build, converted/sampled, first refusal`.
///
/// `#[ignore]` because it reads a 27 GB build and takes minutes. Run it with
/// `--ignored`, and `SURVEY_SAMPLE` to widen or narrow the per-class sample.
#[test]
#[ignore = "reads a whole Xbox 360 build; run with --ignored"]
fn every_class_in_a_360_build_reports_whether_it_converts() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK"))
    else {
        eprintln!("skipping: needs BLAM_TEST_REACH_X360_CACHE and HREK");
        return;
    };
    let definitions = locate_definitions_root();
    let groups = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&reach, &groups);

    let mut counts: HashMap<u32, usize> = HashMap::new();
    for entry in cache.iter_tags().filter(|entry| !entry.name.is_empty()) {
        *counts.entry(entry.group_tag).or_default() += 1;
    }
    let mut ordered: Vec<(u32, usize)> = counts.into_iter().collect();
    ordered.sort_by_key(|(_, count)| std::cmp::Reverse(*count));

    let sample: usize = std::env::var("SURVEY_SAMPLE")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(4);
    let (mut converted, mut attempted) = (0usize, 0usize);
    for (group, total) in ordered {
        let names: Vec<String> = cache
            .iter_tags()
            .filter(|entry| entry.group_tag == group && !entry.name.is_empty())
            .step_by((total / sample).max(1))
            .take(sample)
            .map(|entry| entry.name.clone())
            .collect();
        let (mut ok, mut refusal) = (0, String::new());
        for name in &names {
            let Ok(source) = cache.read_tag_by_name(group, name) else {
                if refusal.is_empty() {
                    refusal = "unreadable from the cache".to_owned();
                }
                continue;
            };
            match analyze(
                &source,
                "haloreach_mcc",
                "haloreach_mcc",
                &definitions,
                Some(&templates),
                &ConversionOptions::default(),
            ) {
                Ok(_) => ok += 1,
                Err(error) if refusal.is_empty() => {
                    refusal = error.replace('\n', " ").chars().take(160).collect();
                }
                Err(_) => {}
            }
        }
        converted += ok;
        attempted += names.len();
        eprintln!(
            "{}\t{total}\t{ok}/{}\t{refusal}",
            format_group_tag(group),
            names.len()
        );
    }
    eprintln!("--- {converted}/{attempted} sampled tags converted ---");
    assert!(attempted > 0);
}

/// The template a group picks is the best its kit has, not the first.
///
/// The root size is not enough to tell two revisions apart. HREK ships its
/// animation graphs at two: 259 whose animations have eleven fields and 136
/// whose animations have twelve, the twelfth being
/// `override blend out time`. Both agree about the root, so the picker took
/// whichever sorted first -- and a 2011 graph converted against the shorter
/// one lost that field on all 208 of its animations, along with a flag bit
/// and a block of velocity boundaries. 784 fields, and the conversion
/// refused rather than write them away.
///
/// The bar is *no worse than any other candidate*, not *perfect*. A kit's
/// own tags disagree with the dumped JSON about plenty of structs -- havok
/// shapes, debug info, several weapon and biped blocks -- and a template
/// that matched everything does not exist to be picked.
#[test]
fn a_chosen_template_is_the_closest_one_its_kit_has() {
    let Some(reach) = kit_tags("BLAM_TEST_HREK") else {
        eprintln!("skipping: needs HREK");
        return;
    };
    let definitions = locate_definitions_root();
    let Ok(groups) = GameTagIndex::load(&definitions, "haloreach_mcc") else {
        eprintln!("skipping: no haloreach_mcc definitions");
        return;
    };
    let templates = NativeTemplateIndex::build(&reach, &groups);
    let tag_group = u32::from_be_bytes(*b"jmad");
    let Some(name) = groups.by_tag.get(&tag_group).cloned() else { return };
    let schema = definitions.join("haloreach_mcc").join(format!("{name}.json"));
    let Ok(Some((chosen, path))) = find_native_target_template(
        &templates,
        tag_group,
        "haloreach_mcc",
        None,
        &definitions,
        &schema,
    ) else {
        eprintln!("skipping: the kit ships no animation graph");
        return;
    };
    let wanted = declared_struct_sizes(&schema);
    if wanted.is_empty() {
        eprintln!("skipping: no struct sizes in the schema");
        return;
    }
    let ours = template_disagreements(&template_struct_sizes(&chosen), &wanted);

    // Nothing the kit has does better. Every candidate, not the product's
    // first NATIVE_TEMPLATE_SCAN_LIMIT, so a better revision past the cap
    // is seen; and only ones the product would accept (the right header,
    // a clean reset, the declared root size), scored after the reset as
    // the product scores them, so a disagreement here is a real one.
    let Some(candidates) = templates.by_group.get(&tag_group) else { return };
    let wanted_root_size = declared_root_size(&schema);
    let mut best = ours;
    let mut better = None;
    for candidate in candidates {
        let Ok(mut tag) = TagFile::read(candidate) else { continue };
        if tag.group().tag != tag_group
            || tag.endian != Endian::Le
            || tag.classic_engine().is_some()
            || !accepts_native_header(&tag.header, "haloreach_mcc")
            || reset_tag_to_defaults(&mut tag, None).is_err()
            || wanted_root_size.is_some_and(|wanted| wanted != tag.root().definition().size())
        {
            continue;
        }
        let score = template_disagreements(&template_struct_sizes(&tag), &wanted);
        if score < best {
            best = score;
            better = Some(candidate.clone());
        }
    }
    assert!(
        better.is_none(),
        "picked {} with {ours} disagreement(s) when {} has {best}",
        path.display(),
        better.as_ref().map(|p| p.display().to_string()).unwrap_or_default(),
    );

    // And the concrete thing the elite needed: an animation that can hold
    // every field a 2011 one carries.
    // Asked of the layout, not of the data: a template is reset to defaults
    // before it is handed out, so its blocks are empty by the time anybody
    // sees it. What matters is what it can hold.
    let animation_fields: Vec<String> = chosen
        .definitions()
        .root_struct()
        .fields()
        .find(|field| crate::tag_files::tag_field_names::clean_field_name(field.name()) == "definitions")
        .and_then(|field| field.as_struct())
        .and_then(|definitions| {
            definitions.fields().find(|field| {
                crate::tag_files::tag_field_names::clean_field_name(field.name()) == "animations"
            })
        })
        .and_then(|field| field.as_block())
        .map(|block| {
            block
                .struct_definition()
                .fields()
                .map(|field| crate::tag_files::tag_field_names::clean_field_name(field.name()).into_owned())
                .collect()
        })
        .unwrap_or_default();
    if animation_fields.is_empty() {
        eprintln!("skipping: the chosen template declares no animations to look at");
        return;
    }
    assert!(
        animation_fields.iter().any(|name| name.contains("override blend out")),
        "the chosen animation graph template has no `override blend out time`, so a 2011 graph converted against it loses that field on every animation: {}",
        path.display(),
    );
}

/// The classes a kit ships in bulk find a template in it.
///
/// A conversion starts either from a tag the kit authored or from the
/// schema, and the two are not equivalent: a kit tag carries the layout the
/// kit's own tools expect, expansions and all, while a schema-built one
/// carries whatever the dumped JSON describes. The schema path is the
/// fallback for a group the kit does not ship.
///
/// Reach ships 9,286 bitmaps and 10,624 sounds and every one of them records
/// no source revision — `version` is `0xFFFFFFFF`, the same value
/// `apply_editing_kit_mcc_header` stamps on everything it writes. The
/// template search read that as a disqualification, so those two groups, the
/// whole shader pipeline and the render-method templates could never find a
/// template, and every one of them was built from a schema. That is 34,000
/// tags in a Reach build taking the fallback path, silently.
///
/// Named groups rather than a threshold: each is one the kit demonstrably
/// ships thousands of, so "no template" can only mean the search is wrong
/// again.
#[test]
fn the_classes_a_kit_ships_in_bulk_find_a_template() {
    let Some(reach) = kit_tags("BLAM_TEST_HREK") else {
        eprintln!("skipping: needs HREK");
        return;
    };
    let definitions = locate_definitions_root();
    let groups = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&reach, &groups);
    let mut starved = Vec::new();
    for group in [
        *b"bitm", *b"snd!", *b"pixl", *b"vtsh", *b"rmt2", *b"hlsl", *b"weap", *b"mode",
    ] {
        let tag_group = u32::from_be_bytes(group);
        let name = groups
            .by_tag
            .get(&tag_group)
            .cloned()
            .unwrap_or_else(|| String::from_utf8_lossy(&group).into_owned());
        let schema = definitions.join("haloreach_mcc").join(format!("{name}.json"));
        let found = find_native_target_template(
            &templates,
            tag_group,
            "haloreach_mcc",
            None,
            &definitions,
            &schema,
        );
        match found {
            Ok(Some(_)) => {}
            Ok(None) => starved.push(format!("{name}: no template in a kit that ships them")),
            Err(error) => starved.push(format!("{name}: {error}")),
        }
    }
    assert!(starved.is_empty(), "{starved:#?}");
}

/// The cache's name for a probe-list path: the list carries the
/// kit-relative path under [`PROBE_FOLDER`], which the cache never has.
fn probe_cache_name(path: &str) -> &str {
    path.get(..PROBE_FOLDER.len())
        .filter(|head| head.eq_ignore_ascii_case(PROBE_FOLDER))
        .and_then(|_| path[PROBE_FOLDER.len()..].strip_prefix('\\'))
        .unwrap_or(path)
}

#[test]
fn a_probe_list_path_is_looked_up_in_the_cache_without_the_probe_folder() {
    assert_eq!(probe_cache_name(r"zz_baboon_probe\objects\weapons\rifle"), r"objects\weapons\rifle");
    assert_eq!(probe_cache_name(r"objects\weapons\rifle"), r"objects\weapons\rifle");
    assert_eq!(probe_cache_name(r"zz_baboon_probe_other\x"), r"zz_baboon_probe_other\x");
}

/// Convert the tags a file names, into a folder, keeping their own paths.
///
/// The other half of Baboon's `tools/managedblam-probe`: that asks a kit whether it
/// will load a tag, and this produces the tags to ask about. Kept in the
/// tree because the pair is the only way to answer "does the kit accept
/// what we write", and reinventing the producer each time is how a
/// comparison ends up measuring two different builds.
///
/// `PROBE_LIST` names a file of `<tag path>|<extension>` lines, `PROBE_OUT`
/// the folder to write under.
#[test]
#[ignore = "produces tags for the ManagedBlam probe"]
fn convert_the_tags_a_probe_list_names() {
    let (Some(cache), Some(reach), Ok(list), Ok(out)) = (
        reach_x360_cache(),
        kit_tags("BLAM_TEST_HREK"),
        std::env::var("PROBE_LIST"),
        std::env::var("PROBE_OUT"),
    ) else {
        eprintln!("skipping: needs the cache, HREK, PROBE_LIST and PROBE_OUT");
        return;
    };
    let out = PathBuf::from(out);
    let definitions = locate_definitions_root();
    let groups = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&reach, &groups);
    let Ok(list_text) = std::fs::read_to_string(&list) else {
        eprintln!("skipping: PROBE_LIST {list} could not be read");
        return;
    };
    for line in list_text.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let Some((relative, extension)) = line.rsplit_once('|') else { continue };
        let Some(group) = groups.by_name.get(&extension.to_ascii_lowercase()) else {
            eprintln!("NOGROUP\t{line}");
            continue;
        };
        let name = relative.replace('/', "\\");
        // The list names the kit-relative path the probe loads, under the
        // probe folder; the cache knows the tag by its own name.
        let Ok(source) = cache.read_tag_by_name(*group, probe_cache_name(&name)) else {
            eprintln!("NOTINCACHE\t{line}");
            continue;
        };
        match analyze(
            &source,
            "haloreach_mcc",
            "haloreach_mcc",
            &definitions,
            Some(&templates),
            &ConversionOptions::default(),
        ) {
            Ok(draft) => {
                let path = crate::paths::resolve_tag_path(&out, &name, &draft.target_extension);
                if let Some(parent) = path.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                match draft.tag.write_atomic(&path) {
                    Ok(()) => eprintln!("WROTE\t{line}"),
                    Err(error) => eprintln!("WRITEFAIL\t{line}\t{error}"),
                }
            }
            Err(error) => eprintln!("REFUSED\t{line}\t{error}"),
        }
    }
}

#[test]
fn a_kit_diff_reports_what_either_side_has_alone() {
    let definitions = locate_definitions_root();
    let style = || TagFile::new(definitions.join("halo3_mcc/style.json")).unwrap();
    let (mut ours, theirs) = (style(), style());
    let mut same = Vec::new();
    diff_structs("", &ours.root(), &theirs.root(), &mut same, 0);
    assert!(same.is_empty(), "two fresh tags differ: {same:?}");

    ours.root_mut()
        .field_mut("Behaviors1")
        .unwrap()
        .set(TagFieldData::LongFlags { value: 1, names: Vec::new() })
        .unwrap();
    ours.root_mut().field_mut("Behavior list").unwrap().as_block_mut().unwrap().add_element();
    let mut differences = Vec::new();
    diff_structs("", &ours.root(), &theirs.root(), &mut differences, 0);
    assert!(differences.iter().any(|line| line.starts_with("Behaviors1: ")), "{differences:?}");
    assert!(differences.iter().any(|line| line.starts_with("Behavior list: 1 element(s) vs 0")), "{differences:?}");

    // Against a tag that has none of a style's fields, every field the
    // converted side has alone is named, not only the kit side's.
    let other = TagFile::new(definitions.join("halo3_mcc/camera_track.json")).unwrap();
    let mut one_sided = Vec::new();
    diff_structs("", &ours.root(), &other.root(), &mut one_sided, 0);
    assert!(one_sided.iter().any(|line| line == "Behaviors7: only in ours"), "{one_sided:?}");
    assert!(one_sided.iter().any(|line| line.ends_with(": only in the kit's")), "{one_sided:?}");
}

/// The codec bytes of a member's static and animated sections: byte 0
/// opens the static stream and the animated one starts where it ends
/// (see `AnimationGroup::animated_codec_byte`). An empty section has no
/// codec byte to read.
fn section_codecs(data: &[u8], sizes: &[i64]) -> Vec<u8> {
    let size = |section: usize| sizes.get(section).copied().unwrap_or(0).max(0) as usize;
    let mut codecs = Vec::new();
    if size(0) > 0
        && let Some(byte) = data.first()
    {
        codecs.push(*byte);
    }
    if size(1) > 0
        && let Some(byte) = data.get(size(0))
    {
        codecs.push(*byte);
    }
    codecs
}

/// Which animation codecs does each side actually use? Counted per
/// section, static and animated, not by a blob's first byte, which is
/// only ever the static stream's.
#[test]
#[ignore = "diagnostic"]
fn scratch_animation_codecs() {
    let mut kit_codecs: std::collections::BTreeMap<u8, usize> = Default::default();
    let mut build_codecs: std::collections::BTreeMap<u8, usize> = Default::default();
    if let Some(reach) = kit_tags("BLAM_TEST_HREK") {
        let cutoff =
            std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(SHIPPED_BEFORE_SECS);
        let mut seen = 0usize;
        for path in walk_files(&reach) {
            if path.extension().and_then(|e| e.to_str()) != Some("model_animation_graph") {
                continue;
            }
            if std::fs::metadata(&path).and_then(|m| m.modified()).map(|w| w >= cutoff).unwrap_or(true) {
                continue;
            }
            let Ok(tag) = TagFile::read(&path) else { continue };
            let Some(groups) = tag.root().field_path("tag resource groups").and_then(|f| f.as_block())
            else { continue };
            for g in 0..groups.len() {
                let Some(list) = groups
                    .element(g)
                    .and_then(|e| e.field("tag_resource"))
                    .and_then(|f| f.as_resource())
                    .and_then(|r| r.as_struct())
                    .and_then(|s| s.field("group_members").and_then(|f| f.as_block()))
                else { continue };
                for m in 0..list.len() {
                    let Some(element) = list.element(m) else { continue };
                    let Some(data) = element.field("animation_data").and_then(|f| f.as_data()) else {
                        continue;
                    };
                    // The first two `data sizes` entries: the static and
                    // animated sections, in that order.
                    let sizes: Vec<i64> = element
                        .field("data sizes")
                        .and_then(|f| f.as_struct())
                        .map(|sizes| {
                            sizes.fields().take(2).filter_map(|f| f.value()?.int_any()).map(|v| v as i64).collect()
                        })
                        .unwrap_or_default();
                    for codec in section_codecs(data, &sizes) {
                        *kit_codecs.entry(codec).or_default() += 1;
                    }
                }
            }
            seen += 1;
            if seen >= 300 { break }
        }
    }
    if let Some(cache) = reach_x360_cache() {
        let group = u32::from_be_bytes(*b"jmad");
        for entry in cache.iter_tags().filter(|e| e.group_tag == group).step_by(11).take(300) {
            let Ok(tag) = cache.read_tag(entry) else { continue };
            let Some(groups) = tag.root().field_path("tag resource groups").and_then(|f| f.as_block())
            else { continue };
            for g in 0..groups.len() {
                let Some(resource) = groups
                    .element(g)
                    .and_then(|e| e.field("tag_resource"))
                    .and_then(|f| f.as_resource())
                else { continue };
                let Some(state) = resource.xsync_state() else { continue };
                let primary = resource.exploded_payload().unwrap_or(&[]);
                let Some(members) = crate::animation::resource::read_members(state, primary)
                else { continue };
                for member in members {
                    let sizes: Vec<i64> = member.data_sizes.iter().take(2).map(|size| i64::from(*size)).collect();
                    for codec in section_codecs(&member.animation_data, &sizes) {
                        *build_codecs.entry(codec).or_default() += 1;
                    }
                }
            }
        }
    }
    let name = |b: u8| {
        crate::animation::codec::Codec::from_byte(b)
            .map(|c| format!("{c:?}"))
            .unwrap_or_else(|| "?".to_owned())
    };
    eprintln!("kit codec bytes:");
    for (b, n) in &kit_codecs { eprintln!("  {b:>3} {:<32} x{n}", name(*b)); }
    eprintln!("build codec bytes:");
    for (b, n) in &build_codecs { eprintln!("  {b:>3} {:<32} x{n}", name(*b)); }
}

/// Which fields a tag would lose, grouped by the field rather than the path.
#[test]
#[ignore = "diagnostic"]
fn scratch_lost_fields() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK"))
    else { return };
    let definitions = locate_definitions_root();
    let groups = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&reach, &groups);
    let group_name = std::env::var("LOST_GROUP").unwrap_or_else(|_| "jmad".to_owned());
    let want = std::env::var("LOST_NAME").unwrap_or_else(|_| "elite".to_owned());
    let mut gb = [b' '; 4];
    for (i, c) in group_name.bytes().take(4).enumerate() { gb[i] = c; }
    let Some(entry) = cache
        .iter_tags()
        .filter(|e| e.group_tag == u32::from_be_bytes(gb))
        .find(|e| e.name.contains(&want))
    else { eprintln!("no such tag"); return };
    let Ok(source) = cache.read_tag(entry) else { return };
    eprintln!("{}", entry.name);
    let draft = match analyze_conversion_inner(
        &source, "haloreach_mcc", "haloreach_mcc", &definitions, Some(&templates),
        &ConversionOptions { loss: LossPolicy::Accept, ..ConversionOptions::default() },
    ) {
        Ok(d) => d,
        Err(e) => { eprintln!("refused even with Accept: {e}"); return }
    };
    let mut by_field: std::collections::BTreeMap<String, (usize, String)> = Default::default();
    for issue in &draft.report.issues {
        let mut key = String::new();
        let mut skipping = false;
        for ch in issue.path.chars() {
            match ch {
                '[' => { skipping = true; key.push(ch); }
                ']' => { skipping = false; key.push(ch); }
                _ if skipping => {}
                _ => key.push(ch),
            }
        }
        let slot = by_field
            .entry(format!("{:?} {key}", issue.kind))
            .or_insert((0, issue.message.clone()));
        slot.0 += 1;
    }
    eprintln!("{} issue(s)", draft.report.issues.len());
    // The most frequent first, as the sibling harnesses print.
    let mut by_count: Vec<_> = by_field.iter().collect();
    by_count.sort_by_key(|(_, (count, _))| std::cmp::Reverse(*count));
    for (key, (count, sample)) in by_count.into_iter().take(20) {
        eprintln!("  x{count:<5} {key}\n         {}", sample.chars().take(150).collect::<String>());
    }
}

/// Every tag already sitting in a kit that still names a compiled buffer.
///
/// The converter is fixed, but tags imported before the fix are still on
/// disk and will still assert. This reads them where they lie -- no
/// conversion, so it is quick -- and says which ones need importing again.
#[test]
#[ignore = "diagnostic"]
fn scratch_sweep_for_dangling_buffers() {
    let Some(reach) = kit_tags("BLAM_TEST_HREK") else { return };
    let root = std::env::var("SWEEP_ROOT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|_| reach.clone());
    let newer_than = std::time::SystemTime::UNIX_EPOCH
        + std::time::Duration::from_secs(
            std::env::var("SWEEP_SINCE_EPOCH")
                .ok()
                .and_then(|raw| raw.parse().ok())
                .unwrap_or(0),
        );
    let mut files = walk_files(&root);
    // Tags only: a kit's `.tif`, `.wav` and `.jms` sources would each be
    // counted as an unreadable tag otherwise.
    let Ok(groups) = GameTagIndex::load(&locate_definitions_root(), "haloreach_mcc") else { return };
    files.retain(|path| {
        path.extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| groups.by_name.contains_key(&extension.to_ascii_lowercase()))
    });
    let mut looked = 0usize;
    let mut unreadable = 0usize;
    let mut bad: Vec<(String, usize, i128)> = Vec::new();
    for path in &files {
        let Ok(meta) = std::fs::metadata(path) else { continue };
        match meta.modified() {
            Ok(when) if when >= newer_than => {}
            _ => continue,
        }
        let Ok(tag) = TagFile::read(path) else {
            unreadable += 1;
            continue;
        };
        looked += 1;
        let (found, high) = dangling_buffer_references(&tag);
        if found > 0 {
            let shown = path
                .strip_prefix(&root)
                .unwrap_or(path)
                .to_string_lossy()
                .into_owned();
            bad.push((shown, found, high));
        }
    }
    bad.sort_by_key(|row| std::cmp::Reverse(row.1));
    eprintln!("looked at {looked} tag(s), {unreadable} unreadable, {} still dangling", bad.len());
    for (path, found, high) in bad.iter().take(60) {
        eprintln!("   {found:>7} ref(s) high #{high}  {path}");
    }
    if bad.len() > 60 {
        eprintln!("   ... and {} more not listed", bad.len() - 60);
    }
}

#[test]
fn a_geometry_naming_a_buffer_it_lacks_is_found_per_geometry() {
    let definitions = locate_definitions_root();
    let mut tag = TagFile::new(definitions.join("haloreach_mcc/render_model.json")).unwrap();
    tag.root_mut()
        .field_path_mut("render geometry/meshes")
        .unwrap()
        .as_block_mut()
        .unwrap()
        .add_element();
    let mut dangling = Vec::new();
    scan_geometry(&tag.root(), &mut dangling, 0);
    assert!(dangling.is_empty(), "a zeroed mesh is a settled one: {dangling:?}");

    tag.root_mut()
        .field_path_mut("render geometry/meshes[0]/vertex buffer indices[1]/vertex buffer index")
        .unwrap()
        .set(TagFieldData::ShortInteger(2))
        .unwrap();
    let mut dangling = Vec::new();
    scan_geometry(&tag.root(), &mut dangling, 0);
    assert_eq!(dangling, [(2, 0)]);
}

/// A converted lightmap must not name compiled buffers it does not carry.
#[test]
#[ignore = "diagnostic"]
fn scratch_lbsp_settled() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK"))
    else { return };
    let definitions = locate_definitions_root();
    let groups = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&reach, &groups);
    let want = std::env::var("LBSP_NAME").unwrap_or_default();
    for group_name in ["Lbsp", "sbsp"] {
        let mut gb = [b' '; 4];
        for (i, c) in group_name.bytes().take(4).enumerate() { gb[i] = c; }
        let group = u32::from_be_bytes(gb);
        let Some(entry) = cache
            .iter_tags()
            .filter(|e| e.group_tag == group)
            .find(|e| e.name == want)
        else { eprintln!("{group_name}: no {want}"); continue };
        let Ok(source) = cache.read_tag(entry) else {
            eprintln!("{group_name}: unreadable");
            continue;
        };
        let count = |tag: &TagFile| -> Vec<(String, usize, i128)> {
            let mut out = Vec::new();
            let mut pending = vec![(String::new(), tag.root())];
            while let Some((at, value)) = pending.pop() {
                if let Some(block) = value
                    .field("per_instance_lightmap_texcoords_vertex_buffer")
                    .and_then(|f| f.as_block())
                {
                    let mut high: i128 = -1;
                    for i in 0..block.len() {
                        if let Some(v) =
                            block.element(i).and_then(|e| e.read_int_any("vertex buffer index"))
                        {
                            high = high.max(v);
                        }
                    }
                    out.push((at.clone(), block.len(), high));
                }
                for name in value.field_names() {
                    let Some(field) = value.field(name) else { continue };
                    if let Some(nested) = field.as_struct() {
                        pending.push((format!("{at}/{name}"), nested));
                    }
                }
            }
            out
        };
        eprintln!("{group_name} {want}");
        eprintln!("   source:    {:?} dangling {:?}", count(&source), dangling_buffer_references(&source));
        match analyze(
            &source, "haloreach_mcc", "haloreach_mcc", &definitions, Some(&templates),
            &ConversionOptions::default(),
        ) {
            Ok(draft) => eprintln!("   converted: {:?} dangling {:?}", count(&draft.tag), dangling_buffer_references(&draft.tag)),
            Err(why) => eprintln!("   refused: {}", why.chars().take(120).collect::<String>()),
        }
    }
}

/// Which bytes of a Curve codec stream the swap actually turns round.
///
/// Curve is walked rather than mapped: the ordinary decoder runs over the
/// big-endian stream and the words it reads are the words to swap. That is
/// only correct if the decoder reads everything the engine reads. Anything
/// it steps over stays big-endian, and the engine finds it -- Sapien halts
/// inside `curve_codec.cpp` the moment such an animation plays.
///
/// So: run the recorder, paint the bytes it touched, and report the gaps.
#[test]
#[ignore = "diagnostic"]
fn scratch_curve_coverage() {
    let Some(cache) = reach_x360_cache() else { return };
    let limit: usize = std::env::var("LIMIT")
        .ok()
        .and_then(|raw| raw.parse().ok())
        .unwrap_or(80);
    let want = std::env::var("WHY_NAME").unwrap_or_default();
    let group = u32::from_be_bytes(*b"jmad");
    let (mut looked, mut streams, mut clean, mut gappy) = (0usize, 0usize, 0usize, 0usize);
    // Streams the walker gave up on: neither clean nor gappy, and said so.
    let mut unwalked = 0usize;
    // Each tag's path, counts, and its worst sections with their bytes.
    type Worst = (String, usize, usize, Vec<(usize, usize, Vec<u8>)>);
    let mut worst: Vec<Worst> = Vec::new();
    for entry in cache.iter_tags().filter(|entry| entry.group_tag == group) {
        if looked >= limit {
            break;
        }
        if !entry.name.contains(&want) {
            continue;
        }
        if cache.resolve_tag_block(entry).is_none() {
            continue;
        }
        let Ok(tag) = cache.read_tag(entry) else { continue };
        let Some(groups) = tag
            .root()
            .field_path("tag resource groups")
            .and_then(|field| field.as_block())
        else {
            continue;
        };
        looked += 1;
        for index in 0..groups.len() {
            let Some(resource) = groups
                .element(index)
                .and_then(|group| group.field("tag_resource"))
                .and_then(|field| field.as_resource())
            else {
                continue;
            };
            let Some(state) = resource.xsync_state() else { continue };
            let primary = resource.exploded_payload().unwrap_or(&[]);
            let Some(members) = crate::animation::resource::read_members(state, primary)
            else {
                continue;
            };
            for (member_index, member) in members.iter().enumerate() {
                // Sections laid end to end in the order `data sizes` gives.
                let mut at = 0usize;
                for section in 0..2usize {
                    let size = member.data_sizes[section].max(0) as usize;
                    let start = at;
                    at += size;
                    if size == 0 {
                        continue;
                    }
                    let Some(stream) = member.animation_data.get(start..start + size) else {
                        continue;
                    };
                    let Some(codec) =
                        stream.first().and_then(|byte| crate::animation::codec::Codec::from_byte(*byte))
                    else {
                        continue;
                    };
                    if !matches!(codec, crate::animation::codec::Codec::Curve | crate::animation::codec::Codec::RevisedCurve) {
                        continue;
                    }
                    streams += 1;
                    if streams == 1 {
                        eprintln!("      build curve head: {:?}", &stream[..size.min(48)]);
                        eprintln!(
                            "      bytes 28..32 as text: {:?}",
                            stream.get(28..32).map(|b| String::from_utf8_lossy(b).into_owned()),
                        );
                    }
                    let frames = if section == 0 {
                        1
                    } else {
                        (member.frame_count.max(1)) as u16
                    };
                    let Some(words) = crate::animation::codec::curve_word_offsets(
                        stream,
                        codec,
                        frames,
                        codec == crate::animation::codec::Codec::RevisedCurve,
                    ) else {
                        unwalked += 1;
                        continue;
                    };
                    let mut painted = vec![false; size];
                    for (offset, width) in &words {
                        let end = (*offset + *width as usize).min(size);
                        for flag in painted.iter_mut().take(end).skip(*offset) {
                            *flag = true;
                        }
                    }
                    // The first four bytes are the codec byte and node
                    // counts, which are single bytes and correctly untouched.
                    for byte in painted.iter_mut().take(4) {
                        *byte = true;
                    }
                    let mut gaps: Vec<(usize, usize)> = Vec::new();
                    let mut run: Option<usize> = None;
                    for (byte, hit) in painted.iter().enumerate() {
                        match (hit, run) {
                            (false, None) => run = Some(byte),
                            (true, Some(from)) => {
                                gaps.push((from, byte - from));
                                run = None;
                            }
                            _ => {}
                        }
                    }
                    if let Some(from) = run {
                        gaps.push((from, size - from));
                    }
                    // A run of one repeated byte (0xFF, or zero padding)
                    // reads the same either way, so an untouched one costs
                    // nothing. Only a gap that would actually change is a
                    // gap that matters.
                    gaps.retain(|(from, len)| {
                        stream[*from..*from + *len].windows(2).any(|pair| pair[0] != pair[1])
                    });
                    if gaps.is_empty() {
                        clean += 1;
                    } else {
                        gappy += 1;
                        if worst.len() < 8 {
                            let word = |at: usize| {
                                stream
                                    .get(at..at + 4)
                                    .map(|b| u32::from_be_bytes(b.try_into().unwrap()))
                                    .unwrap_or(0)
                            };
                            eprintln!(
                                "      header: nodes {}/{}/{}, words {} {} {} {} {} {}",
                                stream[1], stream[2], stream[3],
                                word(4), word(8), word(12), word(16), word(20), word(24),
                            );
                            worst.push((
                                format!("{} group {index} member {member_index}", entry.name),
                                size,
                                gaps.iter().map(|(_, len)| len).sum(),
                                gaps
                                    .into_iter()
                                    .take(6)
                                    .map(|(from, len)| {
                                        (from, len, stream[from..from + len].to_vec())
                                    })
                                    .collect(),
                            ));
                        }
                    }
                }
            }
        }
    }
    eprintln!(
        "{looked} graph(s): {streams} curve stream(s), {clean} fully covered, \
         {gappy} with bytes the swap never touches, {unwalked} the walker could not lay out"
    );
    for (who, size, missed, gaps) in &worst {
        eprintln!("   {who}: {missed} of {size} byte(s) missed at {gaps:?}");
    }
}

/// Compare a turned-round curve stream against the kit's own copy of it.
///
/// The only real check there is. Coverage says every byte was read; it
/// cannot say each was read at the width the engine reads it at, and a
/// value swapped as one word where the engine wants two is a stream that
/// decodes to plausible rubbish and halts `curve_codec.cpp` when played.
///
/// HREK ships graphs the 2011 build also has, some using the curve codec.
/// Byte-for-byte against those is the answer -- and the kit tag has to be
/// dated before 2020, or it is this converter's own output and proves
/// nothing.
#[test]
#[ignore = "diagnostic"]
fn scratch_curve_against_kit() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK"))
    else { return };
    let group = u32::from_be_bytes(*b"jmad");
    let mut compared = 0usize;
    let mut identical = 0usize;
    let mut shown = 0usize;
    let (mut length_mismatched, mut swap_failed) = (0usize, 0usize);
    for entry in cache.iter_tags().filter(|entry| entry.group_tag == group) {
        if compared >= 400 {
            break;
        }
        if cache.resolve_tag_block(entry).is_none() {
            continue;
        }
        let twin = crate::paths::resolve_tag_path(&reach, &entry.name, "model_animation_graph");
        let Ok(meta) = std::fs::metadata(&twin) else { continue };
        let shipped = meta
            .modified()
            .ok()
            .and_then(|when| when.duration_since(std::time::UNIX_EPOCH).ok())
            .is_some_and(|age| age.as_secs() < SHIPPED_BEFORE_SECS);
        if !shipped {
            continue;
        }
        let (Ok(source), Ok(kit)) = (cache.read_tag(entry), TagFile::read(&twin)) else {
            continue;
        };
        let ours = curve_streams_from_360(&source);
        let theirs = curve_streams_from_kit(&kit);
        if ours.is_empty() || theirs.is_empty() {
            continue;
        }
        for (member_key, mut mine) in ours {
            let Some(yours) = theirs.get(&member_key) else { continue };
            // A member the two disagree about the size of, or one the
            // swap refuses, is a failure to report, not a stream to skip:
            // skipped, a swap that failed everywhere would print 0 of 0.
            if mine.0.len() != yours.len() {
                length_mismatched += 1;
                continue;
            }
            let original = mine.0.clone();
            // Turn the whole blob round exactly as the converter does,
            // then compare it section by section.
            if crate::animation::byte_order::swap_animation_blob(
                &mut mine.0,
                &mine.1,
                mine.2,
            )
            .is_err()
            {
                swap_failed += 1;
                continue;
            }
            let mut at = 0usize;
            for (section, size) in mine.1.iter().enumerate() {
                let size = (*size).max(0) as usize;
                let start = at;
                at += size;
                let range = start..start + size;
                let (Some(bytes), Some(turned), Some(kits)) =
                    (original.get(range.clone()), mine.0.get(range.clone()), yours.get(range))
                else {
                    continue;
                };
                // Only the curve codecs: the other sections are someone
                // else's question, and counting them would inflate both
                // sides of the score.
                let Some(codec) = bytes
                    .first()
                    .and_then(|b| crate::animation::codec::Codec::from_byte(*b))
                else {
                    continue;
                };
                let revised = codec == crate::animation::codec::Codec::RevisedCurve;
                if !revised && codec != crate::animation::codec::Codec::Curve {
                    continue;
                }
                compared += 1;
                let key: CurveKey = (member_key.0, member_key.1, section);
                if turned == kits {
                    identical += 1;
                    continue;
                }
                if shown >= 4 {
                    continue;
                }
                shown += 1;
                let first = turned.iter().zip(kits).position(|(a, b)| a != b).unwrap_or(0);
                let differing = turned.iter().zip(kits).filter(|(a, b)| a != b).count();
                eprintln!(
                    "{} {key:?}: {size} byte(s), codec {codec:?}, {differing} differ, first at {first}",
                    entry.name,
                );
                // Which recorded read covers the first differing byte,
                // and at what width. A pair that should have been left
                // alone shows up as a width-2 read over bytes the kit
                // and the build agree about.
                let frames = if section == 0 { 1 } else { mine.2 };
                if let Some(words) =
                    crate::animation::codec::curve_word_offsets(bytes, codec, frames, revised)
                {
                    let covering: Vec<_> = words
                        .iter()
                        .filter(|(off, width)| *off <= first && first < off + *width as usize)
                        .collect();
                    eprintln!("   covered by {covering:?}");
                } else {
                    eprintln!("   the word walker could not lay this stream out");
                }
                let from = first.saturating_sub(8);
                let to = (first + 40).min(size);
                eprintln!("   ours  {:?}", &turned[from..to]);
                eprintln!("   kit   {:?}", &kits[from..to]);
            }
        }
    }
    eprintln!("{identical} of {compared} curve section(s) match the kit byte for byte");
    eprintln!(
        "{length_mismatched} member(s) sized differently from the kit's, \
         {swap_failed} the swap refused: neither is compared, both are failures"
    );
}

/// `(group, member, section)`: one curve section of one member.
type CurveKey = (usize, usize, usize);

/// `(group, member)`: one member's whole `animation_data`.
type MemberKey = (usize, usize);

fn curve_streams_from_360(
    tag: &TagFile,
) -> Vec<(MemberKey, SizedBlob)> {
    let mut out = Vec::new();
    let Some(groups) = tag
        .root()
        .field_path("tag resource groups")
        .and_then(|field| field.as_block())
    else {
        return out;
    };
    for index in 0..groups.len() {
        let Some(resource) = groups
            .element(index)
            .and_then(|group| group.field("tag_resource"))
            .and_then(|field| field.as_resource())
        else {
            continue;
        };
        let Some(state) = resource.xsync_state() else { continue };
        let primary = resource.exploded_payload().unwrap_or(&[]);
        let Some(members) = crate::animation::resource::read_members(state, primary) else {
            continue;
        };
        for (member_index, member) in members.iter().enumerate() {
            out.push((
                (index, member_index),
                (
                    member.animation_data.clone(),
                    member.data_sizes,
                    member.frame_count.max(1) as u16,
                ),
            ));
        }
    }
    out
}

fn curve_streams_from_kit(tag: &TagFile) -> std::collections::BTreeMap<MemberKey, Vec<u8>> {
    let mut out = std::collections::BTreeMap::new();
    let Some(groups) = tag
        .root()
        .field_path("tag resource groups")
        .and_then(|field| field.as_block())
    else {
        return out;
    };
    for index in 0..groups.len() {
        let Some(list) = groups
            .element(index)
            .and_then(|group| group.field("tag_resource"))
            .and_then(|field| field.as_resource())
            .and_then(|resource| resource.as_struct())
            .and_then(|payload| {
                payload
                    .field("group_members")
                    .and_then(|field| field.as_block())
            })
        else {
            continue;
        };
        for member in 0..list.len() {
            let Some(element) = list.element(member) else { continue };
            let Some(blob) = element
                .field("animation_data")
                .and_then(|field| field.as_data())
            else {
                continue;
            };
            out.insert((index, member), blob.to_vec());
        }
    }
    out
}
