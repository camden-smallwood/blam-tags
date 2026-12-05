//! Print-only probes against the Halo Reach July 2011 Xbox 360 tags build.
//!
//! These were `#[ignore]`d `scratch_*` tests in the converter's Xbox 360 suite
//! (`convert/tests/x360.rs`): each prints what it finds and asserts nothing
//! that matters. They run against a 27 GB build that cannot be committed, so
//! they live here, one subcommand per probe, using the crate's public API.
//!
//!   BLAM_TEST_REACH_X360_CACHE=<build> BLAM_TEST_HREK=<kit root> \
//!     cargo run -q --release -p blam-tags --example reach_x360_probe -- <probe>
//!
//! With no probe named it lists them. The kit-only probes read `BLAM_TEST_HREK`
//! alone.

use blam_tags::convert::*;
use blam_tags::monolithic::MonolithicCache;
use blam_tags::*;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[path = "../src/convert/tests/x360_shared.rs"]
mod x360_shared;
use x360_shared::*;

/// An editing kit's `tags` directory, from `env_var` naming the kit root.
/// `_kit` is the kit's name, kept so the probes read as they did as tests.
fn kit_tags(env_var: &str, _kit: &str) -> Option<PathBuf> {
    let Some(root) = std::env::var_os(env_var) else {
        eprintln!("skipped: no {env_var}");
        return None;
    };
    let tags = PathBuf::from(root).join("tags");
    assert!(tags.is_dir(), "{env_var} names no kit root with a tags folder: {}", tags.display());
    Some(tags)
}

/// The engine repo's `definitions` checkout.
fn locate_definitions_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("definitions")
}

/// The seventeen `data sizes` field names, in schema order.
const SECTION_NAMES: [&str; 17] = [
    "static_node_flags", "animated_node_flags", "movement_data", "pill_offset_data",
    "default_data", "uncompressed_data", "compressed_data", "blend_screen_data",
    "object_space_offset_data", "ik_chain_event_data", "ik_chain_control_data",
    "ik_chain_proxy_data", "ik_chain_pole_vector_data", "uncompressed_object_space_data",
    "fik_anchor_data", "uncompressed_object_space_node_flags", "compressed_event_curve",
];

fn swapped_clips(tag: &TagFile) -> Vec<Option<blam_tags::animation::AnimationClip>> {
    let mut out = Vec::new();
    let Some(groups) = tag.root().field_path("tag resource groups").and_then(|f| f.as_block())
    else { return out };
    for g in 0..groups.len() {
        let Some(resource) = groups
            .element(g)
            .and_then(|e| e.field("tag_resource"))
            .and_then(|f| f.as_resource())
        else { continue };
        let Some(state) = resource.xsync_state() else { continue };
        let primary = resource.exploded_payload().unwrap_or(&[]);
        let Some(members) = blam_tags::animation::resource::read_members(state, primary) else {
            continue;
        };
        for member in members {
            let mut blob = member.animation_data.clone();
            let frames = member.frame_count.max(1) as u16;
            if blam_tags::animation::byte_order::swap_animation_blob(
                &mut blob, &member.data_sizes, frames,
            ).is_err() {
                out.push(None);
                continue;
            }
            let sizes = blam_tags::animation::PackedDataSizes {
                fields: SECTION_NAMES
                    .iter()
                    .zip(member.data_sizes.iter())
                    .map(|(n, v)| ((*n).to_owned(), *v as i64))
                    .collect(),
            };
            let probe = blam_tags::animation::AnimationGroup::for_blob(
                &blob, Some(sizes), member.frame_count, member.node_count, None,
            );
            out.push(probe.decode().ok());
        }
    }
    out
}

fn kit_clips(tag: &TagFile) -> Vec<Option<blam_tags::animation::AnimationClip>> {
    let mut out = Vec::new();
    let Some(groups) = tag.root().field_path("tag resource groups").and_then(|f| f.as_block())
    else { return out };
    for g in 0..groups.len() {
        let Some(list) = groups
            .element(g)
            .and_then(|e| e.field("tag_resource"))
            .and_then(|f| f.as_resource())
            .and_then(|r| r.as_struct())
            .and_then(|s| s.field("group_members").and_then(|f| f.as_block()))
        else { continue };
        for m in 0..list.len() {
            let Some(member) = list.element(m) else { continue };
            let Some(blob) = member.field("animation_data").and_then(|f| f.as_data()) else {
                out.push(None);
                continue;
            };
            let mut fields = Vec::new();
            if let Some(sizes) = member.field_path("data sizes").and_then(|f| f.as_struct()) {
                for name in sizes.field_names() {
                    let value = sizes.read_int_any(name).unwrap_or(0) as i64;
                    fields.push((name.to_string(), value));
                }
            }
            let probe = blam_tags::animation::AnimationGroup::for_blob(
                blob,
                (!fields.is_empty()).then_some(blam_tags::animation::PackedDataSizes { fields }),
                member.read_int_any("frame count").unwrap_or(1) as i16,
                member.read_int_any("node count").unwrap_or(0) as i8,
                None,
            );
            out.push(probe.decode().ok());
        }
    }
    out
}

/// Mean distance between two clips' animated tracks (static ones under
/// `JMAD_STATIC`; see [`track_kind`]). Compares whichever nodes and frames
/// both carry -- the two encodings can disagree about how many keys they
/// need, never about where the bones end up.
///
/// `None` when there was nothing to compare: a side with no tracks, a node
/// count that differs, or no key in common. That must not read as
/// agreement.
fn track_distance(
    a: &blam_tags::animation::AnimationClip,
    b: &blam_tags::animation::AnimationClip,
) -> Option<f32> {
    let statics = std::env::var("JMAD_STATIC").is_ok();
    let (at, bt) = if statics {
        (&a.static_tracks, &b.static_tracks)
    } else {
        (a.animated_tracks.as_ref()?, b.animated_tracks.as_ref()?)
    };
    if at.rotations.len() != bt.rotations.len() || at.translations.len() != bt.translations.len() {
        return None;
    }
    let (mut total, mut count) = (0.0f32, 0usize);
    for (an, bn) in at.rotations.iter().zip(&bt.rotations) {
        for (af, bf) in an.iter().zip(bn) {
            // A quaternion and its negation are the same rotation.
            let dot = (af.i * bf.i + af.j * bf.j + af.k * bf.k + af.w * bf.w).abs();
            total += (1.0 - dot.min(1.0)) * 2.0;
            count += 1;
        }
    }
    for (an, bn) in at.translations.iter().zip(&bt.translations) {
        for (af, bf) in an.iter().zip(bn) {
            let d = ((af.x - bf.x).powi(2) + (af.y - bf.y).powi(2) + (af.z - bf.z).powi(2)).sqrt();
            total += d;
            count += 1;
        }
    }
    (count > 0).then(|| total / count as f32)
}

/// What [`track_distance`] compares in this run, for the harnesses' labels.
fn track_kind() -> &'static str {
    if std::env::var("JMAD_STATIC").is_ok() { "rest pose" } else { "animated tracks" }
}

fn collect_refs(
    value: &TagStruct<'_>,
    at: &str,
    out: &mut Vec<(String, String, bool)>,
    reach: &Path,
    depth: usize,
) {
    if depth > 8 { return }
    for name in value.field_names() {
        let here = if at.is_empty() { name.to_string() } else { format!("{at}/{name}") };
        let Some(field) = value.field(name) else { continue };
        if let Some((group, target)) = value.read_tag_ref_with_group(name) {
            if target.is_empty() { continue }
            let extension = blam_tags::paths::group_tag_to_extension(group).unwrap_or("");
            let file = blam_tags::paths::resolve_tag_path(reach, &target, extension);
            out.push((here, format!("{target}.{extension}"), file.is_file()));
            continue;
        }
        if let Some(block) = field.as_block() {
            for i in 0..block.len() {
                if let Some(e) = block.element(i) {
                    collect_refs(&e, &format!("{here}[{i}]"), out, reach, depth + 1);
                }
            }
            continue;
        }
        if let Some(nested) = field.as_struct() {
            collect_refs(&nested, &here, out, reach, depth + 1);
        }
    }
}

/// Whether a kit tag predates this converter (modified before 2020), so a
/// harness asking what *shipped* tags hold does not count the converter's
/// own output written into the kit.
fn shipped_kit_tag(path: &std::path::Path) -> bool {
    let cutoff = std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_577_836_800);
    std::fs::metadata(path)
        .and_then(|meta| meta.modified())
        .is_ok_and(|when| when < cutoff)
}

/// Collect every integer field whose name mentions a buffer, and the size of
/// every block whose name does, so an index and the thing it indexes can be
/// compared.
fn gather_buffer_indices(
    value: &TagStruct<'_>,
    tally: &mut std::collections::BTreeMap<String, (usize, i128)>,
    blocks: &mut std::collections::BTreeMap<String, usize>,
    depth: usize,
) {
    if depth > 24 { return }
    for name in value.field_names() {
        let Some(field) = value.field(name) else { continue };
        let lower = name.to_ascii_lowercase();
        if lower.contains("buffer")
            && let Some(found) = value.read_int_any(name) {
                let slot = tally.entry(name.to_string()).or_insert((0, i128::MIN));
                slot.0 += 1;
                slot.1 = slot.1.max(found);
            }
        if let Some(block) = field.as_block() {
            if lower.contains("buffer") {
                *blocks.entry(name.to_string()).or_insert(0) += block.len();
            }
            for index in 0..block.len() {
                if let Some(element) = block.element(index) {
                    gather_buffer_indices(&element, tally, blocks, depth + 1);
                }
            }
        } else if let Some(array) = field.as_array() {
            for index in 0..array.len() {
                if let Some(element) = array.element(index) {
                    gather_buffer_indices(&element, tally, blocks, depth + 1);
                }
            }
        } else if let Some(nested) = field.as_struct() {
            gather_buffer_indices(&nested, tally, blocks, depth + 1);
        } else if let Some(resource) = field.as_resource()
            && let Some(nested) = resource.as_struct() {
                gather_buffer_indices(&nested, tally, blocks, depth + 1);
            }
    }
}

fn walk_geometry(value: &TagStruct<'_>, at: &str, found: &mut usize, depth: usize) {
    if depth > 6 { return }
    let is_geometry = value.field("meshes").and_then(|f| f.as_block()).is_some()
        && value.field("runtime flags").is_some();
    if is_geometry {
        *found += 1;
        let meshes = value.field("meshes").and_then(|f| f.as_block());
        let count = meshes.as_ref().map(|b| b.len()).unwrap_or(0);
        let buffers = value
            .field_path("api resource")
            .and_then(|f| f.as_resource())
            .and_then(|r| r.as_struct())
            .and_then(|s| s.field("pc vertex buffers").and_then(|f| f.as_block()))
            .map(|b| b.len());
        let xenon = value
            .field_path("api resource")
            .and_then(|f| f.as_resource())
            .and_then(|r| r.as_struct())
            .and_then(|s| s.field("xenon vertex buffers").and_then(|f| f.as_block()))
            .map(|b| b.len());
        let mut worst: i128 = -1;
        let mut nonzero = 0usize;
        if let Some(block) = meshes.as_ref() {
            for i in 0..block.len() {
                let Some(mesh) = block.element(i) else { continue };
                if let Some(array) = mesh.field("vertex buffer indices").and_then(|f| f.as_array()) {
                    for k in 0..array.len() {
                        if let Some(v) = array.element(k).and_then(|e| e.read_int_any("vertex buffer index")) {
                            if v != 0 { nonzero += 1 }
                            worst = worst.max(v);
                        }
                    }
                }
            }
        }
        let per_instance = value
            .field("per_instance_lightmap_texcoords_vertex_buffer")
            .and_then(|f| f.as_block());
        let mut per_worst: i128 = -1;
        let mut per_count = 0usize;
        if let Some(block) = per_instance.as_ref() {
            per_count = block.len();
            for i in 0..block.len() {
                if let Some(v) =
                    block.element(i).and_then(|e| e.read_int_any("vertex buffer index"))
                {
                    per_worst = per_worst.max(v);
                }
            }
        }
        eprintln!(
            "   [{at}] {count} mesh(es); buffers pc {buffers:?} xenon {xenon:?}; mesh index high {worst} ({nonzero} non-zero); per-instance lightmap buffers {per_count} high {per_worst}"
        );
    }
    for name in value.field_names() {
        let here = if at.is_empty() { name.to_string() } else { format!("{at}/{name}") };
        let Some(field) = value.field(name) else { continue };
        if let Some(nested) = field.as_struct() {
            walk_geometry(&nested, &here, found, depth + 1);
        } else if let Some(block) = field.as_block() {
            for i in 0..block.len().min(4) {
                if let Some(e) = block.element(i) {
                    walk_geometry(&e, &format!("{here}[{i}]"), found, depth + 1);
                }
            }
        }
    }
}

/// What a bitmap says it is, from whichever image block it fills in.
fn bitmap_texture_type(tag: &TagFile) -> String {
    for block_name in ["xenon bitmaps", "bitmaps"] {
        let Some(block) = tag.root().field(block_name).and_then(|f| f.as_block()) else {
            continue;
        };
        if block.is_empty() {
            continue;
        }
        if let Some(kind) = block
            .element(0)
            .and_then(|image| image.read_enum_name("type"))
        {
            return kind;
        }
    }
    "unknown".to_owned()
}

/// What the first image of a bitmap says it is: format, size, mips.
fn bitmap_image_shape(tag: &TagFile) -> String {
    let Some(block) = tag.root().field("bitmaps").and_then(|f| f.as_block()) else {
        return "no bitmaps block".to_owned();
    };
    let Some(image) = block.element(0) else {
        return "empty bitmaps block".to_owned();
    };
    format!(
        "{}x{} {} mip {}",
        image.read_int_any("width").unwrap_or(-1),
        image.read_int_any("height").unwrap_or(-1),
        image.read_enum_name("format").unwrap_or_default(),
        image.read_int_any("mipmap count").unwrap_or(-1),
    )
}

/// The shared pixel blob a PC bitmap keeps every image in.
fn tag_pixel_bytes(tag: &TagFile) -> Vec<u8> {
    tag.root()
        .field("processed pixel data")
        .and_then(|field| field.as_data())
        .map(|data| data.to_vec())
        .unwrap_or_default()
}

fn report_geometry(label: &str, tag: &TagFile) {
    let root = tag.root();
    let info = root
        .field_path("render geometry/compression info")
        .and_then(|f| f.as_block());
    let count = info.as_ref().map(|b| b.len()).unwrap_or(0);
    eprintln!("{label}\tcompression info: {count} element(s)");
    if let Some(block) = info.as_ref()
        && let Some(elem) = block.element(0)
    {
        let p0 = elem.read_point3d("position bounds 0");
        let p1 = elem.read_point3d("position bounds 1");
        eprintln!(
            "{label}\t  bounds0 ({:.3}, {:.3}, {:.3})  bounds1 ({:.3}, {:.3}, {:.3})",
            p0.x, p0.y, p0.z, p1.x, p1.y, p1.z
        );
    }
    let Some(pmt) = root
        .field_path("render geometry/per mesh temporary")
        .and_then(|f| f.as_block())
    else {
        eprintln!("{label}\tno per mesh temporary");
        return;
    };
    let mut total = 0usize;
    let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for index in 0..pmt.len() {
        let Some(elem) = pmt.element(index) else { continue };
        let Some(rv) = elem.field("raw vertices").and_then(|f| f.as_block()) else { continue };
        for v in 0..rv.len() {
            let Some(vertex) = rv.element(v) else { continue };
            let p = vertex.read_point3d("position");
            for (axis, value) in [p.x, p.y, p.z].into_iter().enumerate() {
                lo[axis] = lo[axis].min(value);
                hi[axis] = hi[axis].max(value);
            }
            total += 1;
        }
    }
    eprintln!(
        "{label}\t  {total} raw vertices, x {:.3}..{:.3}  y {:.3}..{:.3}  z {:.3}..{:.3}",
        lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]
    );
}

fn top_block_counts(value: TagStruct<'_>, out: &mut Vec<(String, usize)>) {
    for field in value.fields() {
        if let Some(block) = field.as_block() {
            out.push((field.name().to_owned(), block.len()));
        } else if let Some(nested) = field.as_struct() {
            let base = field.name().to_owned();
            let mut inner = Vec::new();
            top_block_counts(nested, &mut inner);
            for (name, count) in inner {
                out.push((format!("{base}/{name}"), count));
            }
        }
    }
}

fn coverage(label: &str, tag: &TagFile) {
    for path in ["render geometry", "geometry"] {
        let Some(rg) = tag.root().field_path(path).and_then(|f| f.as_struct()) else { continue };
        let meshes = rg.field("meshes").and_then(|f| f.as_block()).map(|b| b.len()).unwrap_or(0);
        let Some(pmt) = rg.field("per mesh temporary").and_then(|f| f.as_block()) else {
            eprintln!("{label}\tmeshes={meshes}\tno per mesh temporary");
            continue;
        };
        let mut with = 0;
        for i in 0..pmt.len() {
            if pmt
                .element(i)
                .and_then(|e| e.field("raw vertices"))
                .and_then(|f| f.as_block())
                .is_some_and(|rv| !rv.is_empty())
            {
                with += 1;
            }
        }
        eprintln!(
            "{label}\tmeshes={meshes}\tper mesh temporary={}\twith vertices={with}",
            pmt.len()
        );
    }
}

/// A mesh's raw index list, from whichever of the 16-bit and 32-bit
/// blocks it fills, as the product's geometry readers take it.
fn raw_mesh_indices(mesh: TagStruct<'_>) -> Vec<u32> {
    let mut out = Vec::new();
    for name in ["raw indices", "raw indices32"] {
        let Some(block) = mesh.field(name).and_then(|f| f.as_block()) else { continue };
        for item in block.iter() {
            let value = item
                .field_names()
                .next()
                .and_then(|field| item.read_int_any(field))
                .unwrap_or(-1);
            out.push(value as u32);
        }
    }
    out
}

fn vertex_summary(label: &str, tag: &TagFile) {
    let Some(rg) = tag.root().field_path("render geometry").and_then(|f| f.as_struct()) else {
        return;
    };
    let has_resource = rg
        .field("api resource")
        .and_then(|f| f.as_resource())
        .map(|r| format!("{:?}", r.kind()))
        .unwrap_or_else(|| "none".to_owned());
    let Some(pmt) = rg.field("per mesh temporary").and_then(|f| f.as_block()) else { return };
    let (mut verts, mut idx, mut with) = (0usize, 0usize, 0usize);
    let mut first = String::new();
    for i in 0..pmt.len() {
        let Some(elem) = pmt.element(i) else { continue };
        let rv = elem.field("raw vertices").and_then(|f| f.as_block());
        let n = rv.as_ref().map(|b| b.len()).unwrap_or(0);
        let m = raw_mesh_indices(elem).len();
        if n > 0 {
            with += 1;
            if first.is_empty()
                && let Some(v) = rv.as_ref().and_then(|b| b.element(0))
            {
                let p = v.read_point3d("position");
                first = format!("first vertex ({:.3}, {:.3}, {:.3})", p.x, p.y, p.z);
            }
        }
        verts += n;
        idx += m;
    }
    eprintln!(
        "{label}\tapi resource={has_resource}\tmeshes with verts={with}/{}\tverts={verts}\tindices={idx}\t{first}",
        pmt.len()
    );
}

fn scratch_bsp_geometry() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK", "HREK"))
    else {
        return;
    };
    let definitions = locate_definitions_root();
    let groups = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&reach, &groups);
    let name = std::env::var("BSP_NAME")
        .unwrap_or_else(|_| r"levels\multi\archive\70_boneyard_v2\70_boneyard_v2_000".to_owned());
    let group = u32::from_be_bytes(*b"sbsp");
    let Ok(source) = cache.read_tag_by_name(group, &name) else {
        eprintln!("could not read {name}");
        return;
    };
    report_geometry("SOURCE", &source);
    match analyze(
        &source, "haloreach_mcc", "haloreach_mcc", &definitions, Some(&templates),
        &ConversionOptions::default(),
    ) {
        Ok(draft) => report_geometry("CONVERTED", &draft.tag),
        Err(e) => eprintln!("CONVERTED\trefused: {e}"),
    }
    // And a stock kit BSP, as the shape a correct one has.
    if let Some(path) = walk_files(&reach)
        .into_iter()
        .find(|p| p.extension().and_then(|e| e.to_str()) == Some("scenario_structure_bsp"))
        && let Ok(stock) = TagFile::read(&path)
    {
        report_geometry("STOCK", &stock);
    }
}

/// Diff a converted tag against the kit's own copy of the same tag.
/// HREK ships several levels the 2011 build also carries, so for those the
/// shipped tag is an exact statement of what the conversion should produce.
fn scratch_diff_against_kit() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK", "HREK"))
    else { return };
    let name = std::env::var("DIFF_NAME").unwrap_or_default();
    let ext = std::env::var("DIFF_EXT").unwrap_or_else(|_| "scenario_structure_bsp".to_owned());
    let group_tag = std::env::var("DIFF_GROUP").unwrap_or_else(|_| "sbsp".to_owned());
    let mut gb = [b' '; 4];
    for (i, c) in group_tag.bytes().take(4).enumerate() { gb[i] = c; }
    let source = match cache.read_tag_by_name(u32::from_be_bytes(gb), &name) {
        Ok(t) => t,
        Err(e) => { eprintln!("could not read source: {e}"); return; }
    };
    let kit_path = blam_tags::paths::resolve_tag_path(&reach, &name, &ext);
    let stock = match TagFile::read(&kit_path) {
        Ok(t) => t,
        Err(e) => { eprintln!("could not read {}: {e}", kit_path.display()); return; }
    };
    let definitions = locate_definitions_root();
    let groups = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&reach, &groups);
    let draft = match analyze(
        &source, "haloreach_mcc", "haloreach_mcc", &definitions, Some(&templates),
        &ConversionOptions::default(),
    ) {
        Ok(d) => d,
        Err(e) => { eprintln!("refused: {e}"); return; }
    };
    for (label, tag) in [("CONVERTED", &draft.tag), ("STOCK", &stock)] {
        let bytes = tag.write_to_bytes().map(|b| b.len()).unwrap_or(0);
        let res = tag
            .root()
            .field_path("render geometry/api resource")
            .and_then(|f| f.as_resource())
            .map(|r| format!("kind={:?}, xsync={}", r.kind(), r.xsync_state().is_some()))
            .unwrap_or_else(|| "none".to_owned());
        eprintln!("{label}	{bytes} bytes on disk	api resource: {res}");
    }
    if let (Ok(ours), Ok(theirs)) = (draft.tag.write_to_bytes(), stock.write_to_bytes()) {
        if ours == theirs {
            eprintln!("BYTES	identical ({} bytes)", ours.len());
        } else {
            // One blob a prefix of the other differs where the shorter ends.
            let shorter = ours.len().min(theirs.len());
            let first = ours
                .iter()
                .zip(theirs.iter())
                .position(|(a, b)| a != b)
                .unwrap_or(shorter);
            let differing = ours.iter().zip(theirs.iter()).filter(|(a, b)| a != b).count();
            eprintln!(
                "BYTES	{differing} of {shorter} shared bytes differ, first at {first}; lengths {} vs {}",
                ours.len(),
                theirs.len()
            );
        }
    }
    let mut differences = Vec::new();
    diff_structs("", &draft.tag.root(), &stock.root(), &mut differences, 0);
    let limit: usize = std::env::var("DIFF_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(80);
    eprintln!("{} difference(s) vs {}", differences.len(), kit_path.display());
    if std::env::var("DIFF_RAW").is_ok() {
        for line in differences.iter().take(limit) { eprintln!("  {line}"); }
        return;
    }
    // Collapse `foo[3]/bar` to `foo[]/bar` so one wrong field does not
    // present as ten thousand findings.
    let mut grouped: std::collections::BTreeMap<String, (usize, String)> = Default::default();
    for line in &differences {
        let (path, detail) = line.split_once(": ").unwrap_or((line.as_str(), ""));
        let mut key = String::with_capacity(path.len());
        let mut skipping = false;
        for ch in path.chars() {
            match ch {
                '[' | '<' => { skipping = true; key.push(ch); }
                ']' | '>' => { skipping = false; key.push(ch); }
                _ if skipping => {}
                _ => key.push(ch),
            }
        }
        let slot = grouped.entry(key).or_insert((0, detail.to_owned()));
        slot.0 += 1;
    }
    let mut rows: Vec<_> = grouped.into_iter().collect();
    rows.sort_by_key(|(_, (count, _))| std::cmp::Reverse(*count));
    for (path, (count, sample)) in rows.iter().take(limit) {
        let sample: String = sample.chars().take(150).collect();
        eprintln!("  x{count:<6} {path}
           {sample}");
    }
}

/// Which BSPs exist in both the build and an untouched kit, so a diff has
/// a genuine oracle rather than an earlier run of this same converter.
fn scratch_shared_bsp_names() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK", "HREK"))
    else { return };
    let ext = std::env::var("SHARED_EXT").unwrap_or_else(|_| "scenario_structure_bsp".to_owned());
    let group_name = std::env::var("SHARED_GROUP").unwrap_or_else(|_| "sbsp".to_owned());
    let mut gb = [b' '; 4];
    for (i, c) in group_name.bytes().take(4).enumerate() { gb[i] = c; }
    let group = u32::from_be_bytes(gb);
    let cutoff = std::time::SystemTime::UNIX_EPOCH
        + std::time::Duration::from_secs(1_577_836_800); // 2020-01-01
    for entry in cache.iter_tags().filter(|e| e.group_tag == group) {
        let relative = format!("{}.{ext}", entry.name);
        let path = blam_tags::paths::resolve_tag_path(&reach, &entry.name, &ext);
        let Ok(meta) = std::fs::metadata(&path) else { continue };
        let stock = meta.modified().map(|m| m < cutoff).unwrap_or(false);
        eprintln!("{}	{relative}", if stock { "STOCK  " } else { "touched" });
    }
}

/// What an untouched kit puts in the fields that describe compiled
/// geometry, so the converter can match it rather than guess.
fn scratch_kit_geometry_conventions() {
    let Some(reach) = kit_tags("BLAM_TEST_HREK", "HREK") else { return };
    let cutoff = std::time::SystemTime::UNIX_EPOCH
        + std::time::Duration::from_secs(1_577_836_800);
    let want: Vec<String> = std::env::var("CONV_EXT")
        .unwrap_or_else(|_| "scenario_structure_bsp,render_model".to_owned())
        .split(',').map(|s| s.to_owned()).collect();
    let mut vertex_types: std::collections::BTreeMap<String, usize> = Default::default();
    let mut index_buffer: std::collections::BTreeMap<i128, usize> = Default::default();
    let mut vertex_buffer: std::collections::BTreeMap<i128, usize> = Default::default();
    let mut analytical: std::collections::BTreeMap<i128, usize> = Default::default();
    let mut runtime: std::collections::BTreeMap<u64, usize> = Default::default();
    let mut pmt_flags: std::collections::BTreeMap<u64, usize> = Default::default();
    let mut seen = 0usize;
    let cap: usize = std::env::var("CONV_CAP").ok().and_then(|v| v.parse().ok()).unwrap_or(40);
    for path in walk_files(&reach) {
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_owned();
        if !want.contains(&ext) { continue; }
        if std::fs::metadata(&path).and_then(|m| m.modified()).map(|m| m >= cutoff).unwrap_or(true) {
            continue; // touched by an import; not an oracle
        }
        let Ok(tag) = TagFile::read(&path) else { continue };
        let root = tag.root();
        if let Some(TagFieldData::LongFlags { value, .. }) =
            root.field_path("render geometry/runtime flags").and_then(|f| f.value())
        {
            *runtime.entry(value as u64).or_default() += 1;
        }
        if let Some(meshes) = root.field_path("render geometry/meshes").and_then(|f| f.as_block()) {
            for i in 0..meshes.len() {
                let Some(m) = meshes.element(i) else { continue };
                *vertex_types.entry(m.read_enum_name("vertex type").unwrap_or_default()).or_default() += 1;
                if let Some(v) = m.read_int_any("index buffer index") {
                    *index_buffer.entry(v).or_default() += 1;
                }
                if let Some(vb) = m.field("vertex buffer indices").and_then(|f| f.as_array()) {
                    for k in 0..vb.len() {
                        if let Some(v) = vb.element(k).and_then(|e| e.read_int_any("vertex buffer index")) {
                            *vertex_buffer.entry(v * 100 + k as i128).or_default() += 1;
                        }
                    }
                }
                if let Some(sp) = m.field("subparts").and_then(|f| f.as_block()) {
                    for k in 0..sp.len() {
                        if let Some(v) = sp.element(k).and_then(|e| e.read_int_any("analytical light index")) {
                            *analytical.entry(v).or_default() += 1;
                        }
                    }
                }
            }
        }
        if let Some(pmt) = root.field_path("render geometry/per mesh temporary").and_then(|f| f.as_block()) {
            for i in 0..pmt.len() {
                if let Some(TagFieldData::LongFlags { value, .. }) =
                    pmt.element(i).and_then(|e| e.field("flags")).and_then(|f| f.value())
                {
                    *pmt_flags.entry(value as u64).or_default() += 1;
                }
            }
        }
        seen += 1;
        if seen >= cap { break; }
    }
    eprintln!("{seen} untouched tag(s) of {want:?}");
    eprintln!("vertex type:          {vertex_types:?}");
    eprintln!("index buffer index:   {:?}", index_buffer.iter().take(8).collect::<Vec<_>>());
    eprintln!("vertex buffer index (value,slot): {:?}",
        vertex_buffer.iter().map(|(k, n)| ((k - k.rem_euclid(100)) / 100, k.rem_euclid(100), n)).take(20).collect::<Vec<_>>());
    eprintln!("analytical light idx: {:?}", analytical.iter().take(8).collect::<Vec<_>>());
    eprintln!("rg runtime flags:     {runtime:?}");
    eprintln!("per mesh temp flags:  {pmt_flags:?}");
}

/// Every distinct reason a bitmap in the build refuses to convert, and how
/// many bitmaps hit each one.
fn scratch_bitmap_failures() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK", "HREK"))
    else { return };
    let definitions = locate_definitions_root();
    let groups = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&reach, &groups);
    let group = u32::from_be_bytes(*b"bitm");
    let filter = std::env::var("BITM_FILTER").unwrap_or_default();
    let cap: usize = std::env::var("BITM_CAP").ok().and_then(|v| v.parse().ok()).unwrap_or(400);
    let entries: Vec<_> = cache
        .iter_tags()
        .filter(|e| e.group_tag == group)
        .filter(|e| filter.is_empty() || e.name.contains(&filter))
        .collect();
    eprintln!("{} candidate bitmap(s)", entries.len());
    let step = (entries.len() / cap.max(1)).max(1);
    let (mut ok, mut bad) = (0usize, 0usize);
    let mut reasons: std::collections::BTreeMap<String, (usize, String)> = Default::default();
    for entry in entries.iter().step_by(step).take(cap) {
        let Ok(source) = cache.read_tag(entry) else { continue };
        match analyze(
            &source, "haloreach_mcc", "haloreach_mcc", &definitions, Some(&templates),
            &ConversionOptions::default(),
        ) {
            Ok(_) => ok += 1,
            Err(e) => {
                bad += 1;
                // Strip the tag-specific tail so like reasons group.
                let text = e;
                let key: String = text.chars().take(90).collect();
                let slot = reasons.entry(key).or_insert((0, entry.name.clone()));
                slot.0 += 1;
            }
        }
    }
    eprintln!("converted {ok}, refused {bad}");
    let mut rows: Vec<_> = reasons.into_iter().collect();
    rows.sort_by_key(|(_, (count, _))| std::cmp::Reverse(*count));
    for (reason, (count, sample)) in rows.iter().take(12) {
        eprintln!("  x{count:<5} {reason}
         e.g. {sample}");
    }
}

/// How many bitmaps in the build describe their images only in the 360
/// mirror, and what a kit tag puts in the PC block for the same picture.
fn scratch_bitmaps_block_missing() {
    let Some(cache) = reach_x360_cache() else { return };
    let group = u32::from_be_bytes(*b"bitm");
    let (mut both, mut mirror_only, mut pc_only, mut neither) = (0usize, 0usize, 0usize, 0usize);
    let mut examples: Vec<String> = Vec::new();
    for entry in cache.iter_tags().filter(|e| e.group_tag == group) {
        let Ok(tag) = cache.read_tag_bytes(entry).and_then(|b| TagFile::read_from_bytes(&b))
        else { continue };
        let root = tag.root();
        let count = |name: &str| {
            root.field_path(name).and_then(|f| f.as_block()).map(|b| b.len()).unwrap_or(0)
        };
        let (pc, xenon) = (count("bitmaps"), count("xenon bitmaps"));
        match (pc, xenon) {
            (0, 0) => neither += 1,
            (0, _) => {
                mirror_only += 1;
                if examples.len() < 5 { examples.push(entry.name.clone()); }
            }
            (_, 0) => pc_only += 1,
            _ => both += 1,
        }
    }
    eprintln!("both={both}  mirror only={mirror_only}  pc only={pc_only}  neither={neither}");
    for name in &examples { eprintln!("  e.g. {name}"); }

    // The 360 mirror for one of the same, field by field.
    let chosen = std::env::var("MIRROR_NAME").ok();
    let examples = match &chosen { Some(n) => vec![n.clone()], None => examples };
    if let Some(name) = examples.first()
        && let Some(entry) = cache.find_tag(group, name).or_else(|| {
            eprintln!("MIRROR_NAME {name} is not in the cache");
            None
        })
        && let Ok(tag) = cache
            .read_tag_bytes(entry)
            .and_then(|b| TagFile::read_from_bytes(&b))
    {
        let root = tag.root();
        eprintln!("MIRROR {name}");
        if let Some(elem) = root
            .field_path("xenon bitmaps")
            .and_then(|f| f.as_block())
            .and_then(|b| b.element(0))
        {
            for field in elem.field_names() {
                let value = elem.field(field).and_then(|f| f.value());
                let text = format!("{value:?}");
                eprintln!("    {field}: {}", text.chars().take(110).collect::<String>());
            }
        }
    }

    // And what the kit writes for one of these.
    let Some(reach) = kit_tags("BLAM_TEST_HREK", "HREK") else { return };
    let Ok(relative) = std::env::var("STOCK_BITMAP") else { return };
    let Ok(stock) = TagFile::read(reach.join(&relative)) else {
        eprintln!("could not read {relative}");
        return;
    };
    let root = stock.root();
    eprintln!("STOCK {relative}");
    eprintln!(
        "  processed pixel data: {} byte(s)",
        root.field_path("processed pixel data").and_then(|f| f.as_data()).map(<[u8]>::len).unwrap_or(0)
    );
    for name in ["bitmaps", "xenon bitmaps", "hardware textures"] {
        eprintln!(
            "  {name}: {}",
            root.field_path(name).and_then(|f| f.as_block()).map(|b| b.len()).unwrap_or(0)
        );
    }
    if let Some(elem) = root.field_path("bitmaps").and_then(|f| f.as_block()).and_then(|b| b.element(0)) {
        for name in elem.field_names() {
            let value = elem.field(name).and_then(|f| f.value());
            let text = format!("{value:?}");
            eprintln!("    {name}: {}", text.chars().take(110).collect::<String>());
        }
    }
}

/// Convert every tag of a group the build and an untouched kit both carry,
/// and report what the conversions disagree with the kit about.
///
/// The kit's own 2010-dated tag for the same name is the only oracle here
/// that cannot be a previous run of this converter, so keep the date test:
/// an import writes over the kit and turns the oracle into a mirror.
fn scratch_bulk_diff_against_kit() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK", "HREK"))
    else { return };
    let ext = std::env::var("SHARED_EXT").unwrap_or_else(|_| "bitmap".to_owned());
    let group_name = std::env::var("SHARED_GROUP").unwrap_or_else(|_| "bitm".to_owned());
    let cap: usize = std::env::var("SHARED_CAP").ok().and_then(|v| v.parse().ok()).unwrap_or(60);
    let mut gb = [b' '; 4];
    for (i, c) in group_name.bytes().take(4).enumerate() { gb[i] = c; }
    let group = u32::from_be_bytes(gb);
    let cutoff = std::time::SystemTime::UNIX_EPOCH
        + std::time::Duration::from_secs(1_577_836_800);
    let definitions = locate_definitions_root();
    let groups = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&reach, &groups);

    let shared: Vec<_> = cache
        .iter_tags()
        .filter(|e| e.group_tag == group)
        .filter_map(|e| {
            let path = blam_tags::paths::resolve_tag_path(&reach, &e.name, &ext);
            let stock = std::fs::metadata(&path)
                .and_then(|m| m.modified())
                .map(|m| m < cutoff)
                .unwrap_or(false);
            stock.then_some((e, path))
        })
        .collect();
    eprintln!("{} tag(s) the build and an untouched kit share", shared.len());
    let step = (shared.len() / cap.max(1)).max(1);

    let (mut identical, mut differing, mut refused, mut unreadable) = (0, 0, 0, 0);
    let mut uncompiled = 0;
    let mut fields: std::collections::BTreeMap<String, (usize, String)> = Default::default();
    let mut refusals: std::collections::BTreeMap<String, usize> = Default::default();
    for (entry, path) in shared.iter().step_by(step).take(cap) {
        let (Ok(source), Ok(stock)) = (cache.read_tag(entry), TagFile::read(path)) else {
            unreadable += 1;
            continue;
        };
        let draft = match analyze(
            &source, "haloreach_mcc", "haloreach_mcc", &definitions, Some(&templates),
            &ConversionOptions::default(),
        ) {
            Ok(d) => d,
            Err(e) => {
                refused += 1;
                *refusals.entry(e.chars().take(80).collect()).or_default() += 1;
                continue;
            }
        };
        // A kit ships plenty of bitmaps with no compiled pixels at all --
        // it recompiles them from the artist source. Comparing a converted
        // tag that does carry pixels against one of those says nothing
        // about the detiler, so count them apart rather than as failures.
        // Bitmaps only: a kit ships plenty with no compiled pixels at
        // all, and comparing one of those against a converted tag that does
        // carry pixels says nothing about the detiler.
        if group == u32::from_be_bytes(*b"bitm")
            && stock
                .root()
                .field_path("processed pixel data")
                .and_then(|f| f.as_data())
                .map(<[u8]>::len)
                .unwrap_or(0)
                == 0
        {
            uncompiled += 1;
            continue;
        }
        let mut differences = Vec::new();
        diff_structs("", &draft.tag.root(), &stock.root(), &mut differences, 0);
        if differences.is_empty() {
            identical += 1;
            continue;
        }
        differing += 1;
        for line in &differences {
            let (field, detail) = line.split_once(": ").unwrap_or((line.as_str(), ""));
            let mut key = String::with_capacity(field.len());
            let mut skipping = false;
            for ch in field.chars() {
                match ch {
                    '[' | '<' => { skipping = true; key.push(ch); }
                    ']' | '>' => { skipping = false; key.push(ch); }
                    _ if skipping => {}
                    _ => key.push(ch),
                }
            }
            let slot = fields
                .entry(key)
                .or_insert((0, format!("{detail}   [{}]", entry.name)));
            slot.0 += 1;
        }
    }
    eprintln!(
        "identical to the kit: {identical}   differing: {differing}   refused: {refused}   unreadable: {unreadable}   kit ships no pixels: {uncompiled}"
    );
    for (reason, count) in refusals.iter() {
        eprintln!("  refused x{count}: {reason}");
    }
    let mut rows: Vec<_> = fields.into_iter().collect();
    rows.sort_by_key(|(_, (count, _))| std::cmp::Reverse(*count));
    for (field, (count, sample)) in rows.iter().take(20) {
        eprintln!("  x{count:<6} {field}\n           {}", sample.chars().take(120).collect::<String>());
    }
}

/// Compare converted pixels against the kit's own, for the tags where the
/// two agree about what the picture is.
///
/// A build five months older than the shipped game has re-authored art in
/// it, so a byte difference on its own proves nothing. Restricting the
/// comparison to images whose size, format, type and mip count all match
/// removes that: what is left can only be the detiler.
fn scratch_pixel_fidelity() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK", "HREK"))
    else { return };
    let cap: usize = std::env::var("SHARED_CAP").ok().and_then(|v| v.parse().ok()).unwrap_or(200);
    let group = u32::from_be_bytes(*b"bitm");
    let cutoff = std::time::SystemTime::UNIX_EPOCH
        + std::time::Duration::from_secs(1_577_836_800);
    let definitions = locate_definitions_root();
    let groups = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&reach, &groups);
    let shared: Vec<_> = cache
        .iter_tags()
        .filter(|e| e.group_tag == group)
        .filter_map(|e| {
            let path = blam_tags::paths::resolve_tag_path(&reach, &e.name, "bitmap");
            std::fs::metadata(&path)
                .and_then(|m| m.modified())
                .map(|m| m < cutoff)
                .unwrap_or(false)
                .then_some((e, path))
        })
        .collect();
    let step = (shared.len() / cap.max(1)).max(1);
    let describe = |tag: &TagFile| -> Vec<String> {
        tag.root()
            .field_path("bitmaps")
            .and_then(|f| f.as_block())
            .map(|block| {
                (0..block.len())
                    .filter_map(|i| block.element(i))
                    .map(|e| {
                        format!(
                            "{}x{}x{} {} {} mips={}",
                            e.read_int_any("width").unwrap_or(-1),
                            e.read_int_any("height").unwrap_or(-1),
                            e.read_int_any("depth").unwrap_or(-1),
                            e.read_enum_name("format").unwrap_or_default(),
                            e.read_enum_name("type").unwrap_or_default(),
                            e.read_int_any("mipmap count").unwrap_or(-1),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default()
    };
    let (mut comparable, mut exact, mut same_size, mut wrong_size) = (0, 0, 0, 0);
    let mut examples: Vec<String> = Vec::new();
    let mut spread: Vec<f64> = Vec::new();
    let mut by_shape: std::collections::BTreeMap<String, (usize, usize)> = Default::default();
    let (mut within_base, mut after_base, mut unfiled) = (0usize, 0usize, 0usize);
    for (entry, path) in shared.iter().step_by(step).take(cap) {
        let (Ok(source), Ok(stock)) = (cache.read_tag(entry), TagFile::read(path)) else {
            continue;
        };
        let Ok(draft) = analyze(
            &source, "haloreach_mcc", "haloreach_mcc", &definitions, Some(&templates),
            &ConversionOptions::default(),
        ) else {
            continue;
        };
        if describe(&draft.tag) != describe(&stock) {
            continue;
        }
        let pixels = |tag: &TagFile| {
            tag.root()
                .field_path("processed pixel data")
                .and_then(|f| f.as_data())
                .map(<[u8]>::to_vec)
                .unwrap_or_default()
        };
        let (ours, theirs) = (pixels(&draft.tag), pixels(&stock));
        if theirs.is_empty() {
            continue;
        }
        comparable += 1;
        // What shape was it? Grouping the verdict by shape is what turns
        // "some differ" into "this kind differs".
        let shape = draft
            .tag
            .root()
            .field_path("bitmaps")
            .and_then(|f| f.as_block())
            .and_then(|b| b.element(0))
            .map(|e| {
                format!(
                    "{:<10} {:<10} mips={} layers={}",
                    e.read_enum_name("type").unwrap_or_default(),
                    e.read_enum_name("format").unwrap_or_default(),
                    e.read_int_any("mipmap count").unwrap_or(-1),
                    e.read_int_any("depth").unwrap_or(-1),
                )
            })
            .unwrap_or_default();
        let slot = by_shape.entry(shape).or_insert((0usize, 0usize));
        slot.1 += 1;
        if ours == theirs {
            exact += 1;
            slot.0 += 1;
        } else if ours.len() == theirs.len() {
            same_size += 1;
            // How far apart, not just how often. Art re-authored between
            // the two builds differs everywhere by a little; a detiler that
            // reads the wrong texels differs by a lot.
            let total: u64 = ours
                .iter()
                .zip(&theirs)
                .map(|(a, b)| a.abs_diff(*b) as u64)
                .sum();
            let mean = total as f64 / ours.len() as f64;
            let format = draft
                .tag
                .root()
                .field_path("bitmaps")
                .and_then(|f| f.as_block())
                .and_then(|b| b.element(0))
                .and_then(|e| e.read_enum_name("format"))
                .unwrap_or_default();
            spread.push(mean);
            // Where does it first go wrong, against the size of the base
            // level? A chain problem starts after the base; a detile
            // problem starts at nothing. The base is the image the
            // difference falls in, every face or slice of its top level:
            // a cube map stores all six faces of level 0 before level 1.
            // An array keeps each layer's whole chain together, and an
            // image of unknown format has no size, so neither is filed.
            let first = ours.iter().zip(&theirs).position(|(a, b)| a != b).unwrap_or(0);
            let region = blam_tags::bitmap::Bitmap::new(&draft.tag).ok().and_then(|bitmap| {
                let block = draft.tag.root().field_path("bitmaps").and_then(|f| f.as_block())?;
                let (index, offset) = (0..block.len())
                    .filter_map(|index| {
                        let offset = block.element(index)?.read_int_any("pixels offset")?;
                        Some((index, usize::try_from(offset).ok()?))
                    })
                    .filter(|(_, offset)| *offset <= first)
                    .max_by_key(|(_, offset)| *offset)?;
                let image = bitmap.image(index)?;
                if image.is_array() {
                    return None;
                }
                let format = image.format().ok()?;
                let surfaces = if image.is_cube() {
                    6
                } else if image.is_volume() {
                    image.depth() as usize
                } else {
                    1
                };
                let base = format.level_bytes(image.width(), image.height()) as usize * surfaces;
                Some((index, first - offset, base))
            });
            match region {
                Some((_, within, base)) if within < base => within_base += 1,
                Some(_) => after_base += 1,
                None => unfiled += 1,
            }
            let (image, base) = region.map_or((None, 0), |(index, _, base)| (Some(index), base));
            if examples.len() < 8 {
                let differing = ours.iter().zip(&theirs).filter(|(a, b)| a != b).count();
                examples.push(format!(
                    "  {format:<12} mean |delta| {mean:6.2}  first diff at {first}, image {image:?} base {base}, {differing}/{} differ: {}",
                    ours.len(),
                    entry.name
                ));
            }
        } else {
            wrong_size += 1;
            if examples.len() < 6 {
                examples.push(format!(
                    "  {} byte(s) vs {}: {}",
                    ours.len(),
                    theirs.len(),
                    entry.name
                ));
            }
        }
    }
    eprintln!(
        "comparable: {comparable}   byte-identical: {exact}   same size but different: {same_size}   wrong size: {wrong_size}"
    );
    if !spread.is_empty() {
        spread.sort_by(|a, b| a.partial_cmp(b).unwrap());
        eprintln!(
            "mean |delta| per byte -- min {:.2}  median {:.2}  max {:.2}",
            spread[0],
            spread[spread.len() / 2],
            spread[spread.len() - 1]
        );
    }
    for line in &examples {
        eprintln!("{line}");
    }
    eprintln!(
        "first difference within the base level: {within_base}   after it: {after_base}   \
         not filed (array or unknown format): {unfiled}"
    );
    eprintln!("identical / comparable, by shape:");
    let mut rows: Vec<_> = by_shape.into_iter().collect();
    rows.sort_by_key(|(_, (_, total))| std::cmp::Reverse(*total));
    for (shape, (good, total)) in rows.iter().take(16) {
        eprintln!("  {good:>4}/{total:<4}  {shape}");
    }
}

/// Is each mip level a smaller copy of the one above it?
///
/// A mip chain is made by filtering the level above, so box-downsampling
/// level N and comparing against level N+1 should come out close on any
/// correctly read chain. It needs no second copy of the art to compare to,
/// which is what makes it usable on a build the shipped game has moved on
/// from -- and running it on a kit tag first says what "close" is.
fn scratch_mip_chain_agrees() {
    let kit = kit_tags("BLAM_TEST_HREK", "HREK");
    let cache = reach_x360_cache();
    let mut sources: Vec<(String, TagFile)> = Vec::new();
    if let Some(kit) = &kit {
        for relative in std::env::var("KIT_BITMAPS").unwrap_or_default().split(';') {
            if relative.is_empty() { continue }
            if let Ok(tag) = TagFile::read(kit.join(relative)) {
                sources.push((format!("KIT   {relative}"), tag));
            }
        }
    }
    if let Some(cache) = &cache {
        for name in std::env::var("COHERENCE_NAMES").unwrap_or_default().split(';') {
            if name.is_empty() { continue }
            if let Some(entry) = cache.find_tag(u32::from_be_bytes(*b"bitm"), name)
                && let Ok(tag) = cache.read_tag(entry)
            {
                sources.push((format!("BUILD {name}"), tag));
            }
        }
    }
    for (label, tag) in &sources {
        let Ok(bitmap) = blam_tags::bitmap::Bitmap::new(tag) else { continue };
        let Some(image) = bitmap.image(0) else { continue };
        // `pixel_bytes` spans every face, layer and slice, and a cube map
        // stores six faces per level: walked as one chain, "level 1"
        // would be the next face of level 0.
        if image.is_cube() || image.is_array() || image.is_volume() {
            eprintln!("{label}: not a 2D image, skipped");
            continue;
        }
        let Ok(format) = image.format() else { continue };
        let Ok(pixels) = image.pixel_bytes() else { continue };
        let levels = image.mipmap_levels();
        if levels < 2 {
            eprintln!("{label}: single level");
            continue;
        }
        let (mut width, mut height, mut at) = (image.width(), image.height(), 0usize);
        let mut previous: Option<(Vec<u8>, u32, u32)> = None;
        let mut scores = Vec::new();
        for _ in 0..levels {
            let size = format.level_bytes(width, height) as usize;
            if at + size > pixels.len() { break }
            let Ok(rgba) = blam_tags::bitmap::decode::decode_to_rgba8(
                format, width, height, &pixels[at..at + size], blam_tags::bitmap::P8Palette::Halo2,
            ) else { break };
            if let Some((above, above_width, above_height)) = &previous
                && *above_width / 2 == width.max(1)
                && *above_height / 2 == height.max(1)
                && width >= 4
            {
                // Box-downsample the level above and see how far off it is.
                let mut total = 0u64;
                let mut count = 0u64;
                for y in 0..height as usize {
                    for x in 0..width as usize {
                        for channel in 0..3 {
                            let mut sum = 0u32;
                            for dy in 0..2usize {
                                for dx in 0..2usize {
                                    let sx = x * 2 + dx;
                                    let sy = y * 2 + dy;
                                    let index =
                                        (sy * *above_width as usize + sx) * 4 + channel;
                                    sum += above[index] as u32;
                                }
                            }
                            let expected = (sum / 4) as u8;
                            let got = rgba[(y * width as usize + x) * 4 + channel];
                            total += expected.abs_diff(got) as u64;
                            count += 1;
                        }
                    }
                }
                scores.push(total as f64 / count.max(1) as f64);
            }
            previous = Some((rgba, width, height));
            at += size;
            width = (width / 2).max(1);
            height = (height / 2).max(1);
        }
        let text: Vec<String> = scores.iter().map(|s| format!("{s:.1}")).collect();
        eprintln!("{label}\n  mip-to-mip mean |delta|: {}", text.join("  "));
    }
}

/// Where does each cube face's base level actually start?
///
/// Reads a face-sized window at every plausible offset in the resource,
/// puts it through the same de-tile and swap the working path uses, and
/// says which offsets reproduce the kit's faces. The answer is the stride,
/// measured rather than derived.
fn scratch_cube_face_stride() {
    use blam_tags::bitmap::xbox360::{EndianSwap, detile_blocks, next_multiple_of};
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK", "HREK"))
    else { return };
    let name = std::env::var("DIFF_NAME").unwrap_or_default();
    let Some(entry) = cache.find_tag(u32::from_be_bytes(*b"bitm"), &name) else { return };
    let Ok(source) = cache.read_tag(entry) else { return };
    let Ok(stock) = TagFile::read(blam_tags::paths::resolve_tag_path(&reach, &name, "bitmap"))
    else { return };
    let root = source.root();
    let Some(elem) = root
        .field_path("xenon bitmaps")
        .and_then(|f| f.as_block())
        .and_then(|b| b.element(0))
    else { return };
    let Some(resource) = root
        .field_path("hardware textures[0]/texture resource")
        .and_then(|f| f.as_resource())
    else { return };
    let payload = resource.exploded_payload().unwrap_or(&[]);
    let optional = resource
        .xsync_state()
        .map(|s| s.header.optional_location_size as usize)
        .unwrap_or(0)
        .min(payload.len());
    eprintln!(
        "{name}: payload {} byte(s), optional {optional}, more flags {:?}",
        payload.len(),
        elem.field("more flags").and_then(|f| f.value())
    );
    let width = elem.read_int_any("width").unwrap_or(0) as u32;
    let height = elem.read_int_any("height").unwrap_or(0) as u32;
    let format_name = elem.read_enum_name("format").unwrap_or_default();
    let Some(format) = blam_tags::bitmap::BitmapFormat::from_schema_name(&format_name) else { return };
    let Some((block_width, block_height, bytes_per_block)) = format.block_dims_and_size() else { return };
    let face = format.level_bytes(width, height) as usize;
    let stock_pixels = stock
        .root()
        .field_path("processed pixel data")
        .and_then(|f| f.as_data())
        .unwrap_or(&[]);
    // The tiled window is sized and cropped the way `level_data` reads a
    // level: the GPU pitch is aligned to 32 blocks and the window rounded
    // to a 4 KB page, so a face narrower than 32 blocks reads past an
    // unpadded window and could never match. (Untiled windows are tried
    // unpadded, as before.)
    let columns = width / block_width;
    let rows = height / block_height;
    let aligned_columns = next_multiple_of(width, 32 * block_width) / block_width;
    let aligned_rows = next_multiple_of(height, 32 * block_height) / block_height;
    let window = ((aligned_columns * aligned_rows * bytes_per_block) as usize).next_multiple_of(0x1000);
    let pitch = bytes_per_block as usize;
    let crop = |tiled: &[u8]| -> Vec<u8> {
        let detiled = detile_blocks(tiled, aligned_columns, aligned_rows, bytes_per_block);
        let mut out = Vec::with_capacity(face);
        for row in 0..rows as usize {
            let from = row * aligned_columns as usize * pitch;
            out.extend_from_slice(&detiled[from..from + columns as usize * pitch]);
        }
        out
    };
    // The kit's blob is level-major: the six base faces come first.
    for wanted in 0..6usize {
        let Some(want) = stock_pixels.get(wanted * face..(wanted + 1) * face) else {
            eprintln!("the kit bitmap holds no face {wanted} (not a cube map, or no pixels)");
            return;
        };
        let mut hits = Vec::new();
        let mut at = 0usize;
        while at + face <= payload.len() {
            for swap in [EndianSwap::None, EndianSwap::In16, EndianSwap::In32] {
                for detile in [true, false] {
                    let mut data = if detile {
                        // Short at the end of the payload: padded, as
                        // `level_data` pads a truncated buffer.
                        let mut window_bytes = vec![0u8; window];
                        let available = (payload.len() - at).min(window);
                        window_bytes[..available].copy_from_slice(&payload[at..at + available]);
                        crop(&window_bytes)
                    } else {
                        payload[at..at + face].to_vec()
                    };
                    swap.apply(&mut data);
                    if data == want {
                        hits.push(format!("{at} (detile={detile}, swap={swap:?})"));
                    }
                }
            }
            at += 4;
        }
        eprintln!("  kit face {wanted}: found at {}", if hits.is_empty() { "nowhere".to_owned() } else { hits.join(", ") });
    }
}

/// Why do most of the build's lightmap tags have no bytes?
fn scratch_lbsp_blocks() {
    let Some(cache) = reach_x360_cache() else { return };
    let group = u32::from_be_bytes(*b"Lbsp");
    let (mut with_tag, mut with_cache, mut neither, mut cache_only) = (0, 0, 0, 0);
    let mut examples: Vec<String> = Vec::new();
    for entry in cache.iter_tags().filter(|e| e.group_tag == group) {
        let tag_block = cache.resolve_tag_block(entry);
        let cache_block = cache.resolve_cache_block(entry);
        match (tag_block.is_some(), cache_block.is_some()) {
            (true, true) => { with_tag += 1; with_cache += 1; }
            (true, false) => with_tag += 1,
            (false, true) => {
                cache_only += 1;
                if examples.len() < 4 {
                    let size = cache_block.as_ref().map(|b| b.size).unwrap_or(0);
                    examples.push(format!("{} (cache block {size} byte(s))", entry.name));
                }
            }
            (false, false) => {
                neither += 1;
                if examples.len() < 8 { examples.push(format!("{} (nothing)", entry.name)); }
            }
        }
    }
    eprintln!(
        "Lbsp: {with_tag} have tag bytes ({with_cache} of those also cache bytes), \
         {cache_only} have only cache bytes, {neither} have neither"
    );
    for line in &examples { eprintln!("  {line}"); }
    // And the same question for the level the user named.
    for name in [r"levels\multi\archive\70_boneyard_v2\70_boneyard_v2_000",
                 r"levels\multi\70_boneyard\70_boneyard"] {
        let Some(entry) = cache.find_tag(group, name) else {
            eprintln!("{name}: not in the cache at all");
            continue;
        };
        eprintln!(
            "{name}: tag block {:?}, cache block {:?}",
            cache.resolve_tag_block(entry).map(|b| (b.file_index, b.offset, b.size)),
            cache.resolve_cache_block(entry).map(|b| (b.file_index, b.offset, b.size)),
        );
    }
}

/// Do the lightmap tags whose bytes are in the build actually convert?
fn scratch_lbsp_convert() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK", "HREK"))
    else { return };
    let definitions = locate_definitions_root();
    let groups = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&reach, &groups);
    let group = u32::from_be_bytes(*b"Lbsp");
    let (mut ok, mut refused, mut unreadable) = (0usize, 0usize, 0usize);
    let mut reasons: std::collections::BTreeMap<String, (usize, String)> = Default::default();
    let entries: Vec<_> = cache
        .iter_tags()
        .filter(|e| e.group_tag == group && cache.resolve_tag_block(e).is_some())
        .collect();
    eprintln!("{} Lbsp tag(s) with bytes", entries.len());
    let cap: usize = std::env::var("LBSP_CAP").ok().and_then(|v| v.parse().ok()).unwrap_or(20);
    for entry in entries.iter().take(cap) {
        let source = match cache.read_tag(entry) {
            Ok(t) => t,
            Err(e) => {
                unreadable += 1;
                let slot = reasons.entry(format!("unreadable: {e}").chars().take(90).collect())
                    .or_insert((0, entry.name.clone()));
                slot.0 += 1;
                continue;
            }
        };
        match analyze(
            &source, "haloreach_mcc", "haloreach_mcc", &definitions, Some(&templates),
            &ConversionOptions::default(),
        ) {
            Ok(_) => ok += 1,
            Err(e) => {
                refused += 1;
                let slot = reasons.entry(e.chars().take(90).collect())
                    .or_insert((0, entry.name.clone()));
                slot.0 += 1;
            }
        }
    }
    eprintln!("converted {ok}, refused {refused}, unreadable {unreadable}");
    for (why, (count, sample)) in reasons.iter() {
        eprintln!("  x{count} {why}
      e.g. {sample}");
    }
}

/// Every distinct reason a group's tags refuse to convert.
fn scratch_group_failures() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK", "HREK"))
    else { return };
    let definitions = locate_definitions_root();
    let groups = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&reach, &groups);
    let group_name = std::env::var("FAIL_GROUP").unwrap_or_else(|_| "sslt".to_owned());
    let mut gb = [b' '; 4];
    for (i, c) in group_name.bytes().take(4).enumerate() { gb[i] = c; }
    let group = u32::from_be_bytes(gb);
    let cap: usize = std::env::var("FAIL_CAP").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
    let entries: Vec<_> = cache.iter_tags().filter(|e| e.group_tag == group).collect();
    eprintln!("{} {group_name} tag(s) in the build", entries.len());
    let step = (entries.len() / cap.max(1)).max(1);
    let (mut ok, mut bad, mut unreadable) = (0usize, 0usize, 0usize);
    let mut reasons: std::collections::BTreeMap<String, (usize, String)> = Default::default();
    for entry in entries.iter().step_by(step).take(cap) {
        let source = match cache.read_tag(entry) {
            Ok(t) => t,
            Err(e) => {
                unreadable += 1;
                let slot = reasons.entry(format!("UNREADABLE {e}").chars().take(120).collect())
                    .or_insert((0, entry.name.clone()));
                slot.0 += 1;
                continue;
            }
        };
        match analyze(
            &source, "haloreach_mcc", "haloreach_mcc", &definitions, Some(&templates),
            &ConversionOptions::default(),
        ) {
            Ok(draft) => {
                ok += 1;
                for issue in draft.report.issues.iter().take(3) {
                    eprintln!("   note {:?} {} {}", issue.kind, issue.path, issue.message.chars().take(100).collect::<String>());
                }
            }
            Err(e) => {
                bad += 1;
                let slot = reasons.entry(e.chars().take(160).collect())
                    .or_insert((0, entry.name.clone()));
                slot.0 += 1;
            }
        }
    }
    eprintln!("converted {ok}, refused {bad}, unreadable {unreadable}");
    for (why, (count, sample)) in reasons.iter() {
        eprintln!("  x{count} {why}\n      e.g. {sample}");
    }
}

/// Which `data sizes` sections a 360 animation blob actually uses.
fn scratch_animation_sections() {
    let Some(cache) = reach_x360_cache() else { return };
    let names = [
        "static_codec", "animated_codec", "static_flags", "animated_flags",
        "movement", "pill_offset", "default_data", "uncompressed", "compressed",
        "blend_screen", "object_space_offset", "ik_chain_event", "ik_chain_control",
        "ik_chain_proxy", "ik_chain_pole", "uncompressed_object_space", "fik_anchor",
    ];
    let mut used = [0usize; 17];
    let mut codecs: std::collections::BTreeMap<(u8, u8), usize> = Default::default();
    let mut total = 0usize;
    let mut mismatched = 0usize;
    let group = u32::from_be_bytes(*b"jmad");
    for entry in cache.iter_tags().filter(|e| e.group_tag == group).step_by(7).take(450) {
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
            let Some(members) = blam_tags::animation::resource::read_members(state, primary)
            else { continue };
            for member in members {
                total += 1;
                let sum: i64 = member.data_sizes.iter().map(|v| *v as i64).sum();
                if sum != member.animation_data.len() as i64 {
                    mismatched += 1;
                }
                for (index, size) in member.data_sizes.iter().enumerate() {
                    if *size != 0 {
                        used[index] += 1;
                    }
                }
                // Gated like the animated codec: a clip with no static stream
                // has its animated codec at byte 0, and must read (255, X).
                let static_codec = member
                    .animation_data
                    .first()
                    .copied()
                    .filter(|_| member.data_sizes[0] > 0)
                    .unwrap_or(255);
                let animated_at = member.data_sizes[0].max(0) as usize;
                let animated_codec = member
                    .animation_data
                    .get(animated_at)
                    .copied()
                    .filter(|_| member.data_sizes[1] > 0)
                    .unwrap_or(255);
                *codecs.entry((static_codec, animated_codec)).or_default() += 1;
            }
        }
    }
    eprintln!("{total} member(s); {mismatched} whose sections do not sum to the blob");
    for (index, count) in used.iter().enumerate() {
        if *count > 0 {
            eprintln!("  {:<28} used by {count}", names[index]);
        }
    }
    eprintln!("(static codec, animated codec) pairs -- 255 means absent:");
    for ((s, a), n) in codecs.iter() {
        eprintln!("  ({s:>3}, {a:>3}) x{n}");
    }
}

/// Swap a 360 animation blob, then ask the ordinary decoder to read it.
fn scratch_animation_swap_check() {
    let Some(cache) = reach_x360_cache() else { return };
    let group = u32::from_be_bytes(*b"jmad");
    let cap: usize = std::env::var("JMAD_CAP").ok().and_then(|v| v.parse().ok()).unwrap_or(400);
    let (mut total, mut swapped, mut decoded) = (0usize, 0usize, 0usize);
    let mut refusals: std::collections::BTreeMap<String, usize> = Default::default();
    let mut statuses: std::collections::BTreeMap<String, usize> = Default::default();
    for entry in cache.iter_tags().filter(|e| e.group_tag == group).step_by(7).take(cap) {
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
            let Some(members) = blam_tags::animation::resource::read_members(state, primary)
            else { continue };
            for member in members {
                total += 1;
                let mut blob = member.animation_data.clone();
                let frames = member.frame_count.max(1) as u16;
                match blam_tags::animation::byte_order::swap_animation_blob(
                    &mut blob, &member.data_sizes, frames,
                ) {
                    Err(why) => {
                        *refusals.entry(why.to_string()).or_default() += 1;
                        continue;
                    }
                    Ok(()) => swapped += 1,
                }
                // Read it back the way a PC tag would be read.
                let sizes = blam_tags::animation::PackedDataSizes {
                    fields: SECTION_NAMES
                        .iter()
                        .zip(member.data_sizes.iter())
                        .map(|(n, v)| ((*n).to_owned(), *v as i64))
                        .collect(),
                };
                let probe = blam_tags::animation::AnimationGroup::for_blob(
                    &blob, Some(sizes), member.frame_count, member.node_count, None,
                );
                match probe.decode() {
                    Ok(clip) => {
                        decoded += 1;
                        let status = format!("{:?}", clip.animated_status);
                        *statuses.entry(status).or_default() += 1;
                    }
                    Err(e) => {
                        *statuses.entry(format!("decode failed: {e}").chars().take(70).collect())
                            .or_default() += 1;
                    }
                }
            }
        }
    }
    eprintln!("{total} member(s): {swapped} swapped, {decoded} decoded back");
    for (why, count) in refusals.iter() {
        eprintln!("  refused x{count}: {why}");
    }
    for (status, count) in statuses.iter() {
        eprintln!("  status  x{count}: {status}");
    }
}

/// Decode a swapped 360 animation and the kit's own copy of the same one,
/// and see whether they describe the same motion.
///
/// The kit re-encoded these when the game was ported -- a 360 keyframe or
/// curve stream comes out of MCC's tools uncompressed -- so the bytes never
/// match and only the decoded tracks can be compared. Which is the better
/// test anyway: it is the motion that has to survive, not the encoding.
fn scratch_animation_pose_compare() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK", "HREK"))
    else { return };
    let group = u32::from_be_bytes(*b"jmad");
    let cutoff =
        std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_577_836_800);
    let cap: usize = std::env::var("JMAD_CAP").ok().and_then(|v| v.parse().ok()).unwrap_or(60);
    let shared: Vec<_> = cache
        .iter_tags()
        .filter(|e| e.group_tag == group)
        .filter_map(|e| {
            let path = blam_tags::paths::resolve_tag_path(&reach, &e.name, "model_animation_graph");
            std::fs::metadata(&path)
                .and_then(|m| m.modified())
                .map(|w| w < cutoff)
                .unwrap_or(false)
                .then_some((e, path))
        })
        .collect();
    let step = (shared.len() / cap.max(1)).max(1);
    let (mut compared, mut agreed, mut uncompared) = (0usize, 0usize, 0usize);
    let mut worst: Vec<(f32, String)> = Vec::new();
    for (entry, path) in shared.iter().step_by(step).take(cap) {
        let (Ok(source), Ok(kit)) = (cache.read_tag(entry), TagFile::read(path)) else {
            continue;
        };
        let ours = swapped_clips(&source);
        let theirs = kit_clips(&kit);
        if ours.len() != theirs.len() {
            continue;
        }
        for (index, (mine, kits)) in ours.iter().zip(&theirs).enumerate() {
            let (Some(mine), Some(kits)) = (mine, kits) else { continue };
            let Some(delta) = track_distance(mine, kits) else {
                uncompared += 1;
                continue;
            };
            compared += 1;
            if delta <= 0.05 {
                agreed += 1;
            } else if worst.len() < 8 {
                worst.push((delta, format!("{} member {index}", entry.name)));
            }
        }
    }
    eprintln!(
        "{compared} animation(s) compared against the kit by {}: {agreed} agree; \
         {uncompared} had no tracks in common to compare",
        track_kind()
    );
    // A badly swapped blob can decode to NaN, which a partial order cannot sort.
    worst.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (delta, name) in worst.iter().take(8) {
        eprintln!("  off by {delta:.3}: {name}");
    }
}

/// Are the values in a swapped animation plausible, and were they not before?
///
/// Needs no second copy of the animation. A translation is a float in
/// metres, so read the wrong way round it comes out denormal or astronomical
/// almost every time. Measuring both readings of the same bytes is what
/// makes this a test rather than an observation: the wrong one should fail
/// it loudly.
///
/// Rotations are not scored: decoding normalizes every quaternion, so
/// both readings would come out unit length whichever is right.
fn scratch_animation_value_sanity() {
    let Some(cache) = reach_x360_cache() else { return };
    let group = u32::from_be_bytes(*b"jmad");
    let cap: usize = std::env::var("JMAD_CAP").ok().and_then(|v| v.parse().ok()).unwrap_or(300);
    let score = |clip: &blam_tags::animation::AnimationClip, out: &mut (usize, usize)| {
        for tracks in std::iter::once(&clip.static_tracks)
            .chain(clip.animated_tracks.as_ref())
        {
            for node in &tracks.translations {
                for value in node {
                    for component in [value.x, value.y, value.z] {
                        out.1 += 1;
                        // Metres. Halo levels are hundreds of units across
                        // and a bone offset is a fraction of one.
                        // Only the absurd counts against it: a bone offset
                        // of a millionth of a metre is ordinary, a
                        // denormal or an astronomical one is what a float
                        // read back to front looks like.
                        let plausible = component == 0.0
                            || (component.is_finite()
                                && component.abs() > 1.0e-30
                                && component.abs() < 1.0e4);
                        if plausible {
                            out.0 += 1;
                        }
                    }
                }
            }
        }
    };
    let mut swapped_score = (0usize, 0usize);
    let mut raw_score = (0usize, 0usize);
    for entry in cache.iter_tags().filter(|e| e.group_tag == group).step_by(11).take(cap) {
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
            let Some(members) = blam_tags::animation::resource::read_members(state, primary)
            else { continue };
            for member in members {
                let sizes = blam_tags::animation::PackedDataSizes {
                    fields: SECTION_NAMES
                        .iter()
                        .zip(member.data_sizes.iter())
                        .map(|(n, v)| ((*n).to_owned(), *v as i64))
                        .collect(),
                };
                // Swapped first: both readings are scored only for the
                // members the swap accepts, so the two percentages cover
                // the same bytes.
                let mut blob = member.animation_data.clone();
                if blam_tags::animation::byte_order::swap_animation_blob(
                    &mut blob,
                    &member.data_sizes,
                    member.frame_count.max(1) as u16,
                )
                .is_err()
                {
                    continue;
                }
                // As the 360 wrote them, which is the wrong way round here.
                let raw = blam_tags::animation::AnimationGroup::for_blob(
                    &member.animation_data,
                    Some(sizes.clone()),
                    member.frame_count,
                    member.node_count,
                    None,
                );
                if let Ok(clip) = raw.decode() {
                    score(&clip, &mut raw_score);
                }
                let turned = blam_tags::animation::AnimationGroup::for_blob(
                    &blob, Some(sizes), member.frame_count, member.node_count, None,
                );
                if let Ok(clip) = turned.decode() {
                    score(&clip, &mut swapped_score);
                }
            }
        }
    }
    let percent = |a: usize, b: usize| if b == 0 { 0.0 } else { a as f64 * 100.0 / b as f64 };
    eprintln!(
        "as the 360 wrote them: {:.1}% of {} translation value(s) plausible",
        percent(raw_score.0, raw_score.1), raw_score.1,
    );
    eprintln!(
        "turned round:          {:.1}% of {} translation value(s) plausible",
        percent(swapped_score.0, swapped_score.1), swapped_score.1,
    );
}

/// Convert an animation graph, write it, read it back, and compare its rest
/// poses against the kit's own copy of the same graph.
///
/// End to end rather than on the blobs alone: it is the written tag that has
/// to hold the animations, so this goes through the file.
fn scratch_jmad_round_trip() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK", "HREK"))
    else { return };
    let definitions = locate_definitions_root();
    let groups_index = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&reach, &groups_index);
    let group = u32::from_be_bytes(*b"jmad");
    let cutoff =
        std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_577_836_800);
    let cap: usize = std::env::var("JMAD_CAP").ok().and_then(|v| v.parse().ok()).unwrap_or(40);
    let shared: Vec<_> = cache
        .iter_tags()
        .filter(|e| e.group_tag == group)
        .filter_map(|e| {
            let path = blam_tags::paths::resolve_tag_path(&reach, &e.name, "model_animation_graph");
            std::fs::metadata(&path)
                .and_then(|m| m.modified())
                .map(|w| w < cutoff)
                .unwrap_or(false)
                .then_some((e, path))
        })
        .collect();
    let step = (shared.len() / cap.max(1)).max(1);
    let scratch = std::env::temp_dir().join("blam_jmad_round_trip");
    let _ = std::fs::create_dir_all(&scratch);
    let (mut tags, mut refused, mut animations, mut agreed, mut undecodable) =
        (0usize, 0usize, 0usize, 0usize, 0usize);
    let mut notes: Vec<String> = Vec::new();
    for (entry, path) in shared.iter().step_by(step).take(cap) {
        let (Ok(source), Ok(kit)) = (cache.read_tag(entry), TagFile::read(path)) else {
            continue;
        };
        let draft = match analyze(
            &source, "haloreach_mcc", "haloreach_mcc", &definitions, Some(&templates),
            &ConversionOptions::default(),
        ) {
            Ok(draft) => draft,
            Err(why) => {
                refused += 1;
                if notes.len() < 4 {
                    notes.push(format!("  refused: {} -- {why}", entry.name));
                }
                continue;
            }
        };
        let written = scratch.join("round_trip.model_animation_graph");
        if draft.tag.write_atomic(&written).is_err() {
            continue;
        }
        let Ok(reread) = TagFile::read(&written) else { continue };
        tags += 1;
        let ours = kit_clips(&reread);
        let theirs = kit_clips(&kit);
        if ours.len() != theirs.len() {
            if notes.len() < 8 {
                notes.push(format!(
                    "  {} animation(s) vs kit {}: {}", ours.len(), theirs.len(), entry.name
                ));
            }
            continue;
        }
        let mut tag_agreed = 0usize;
        let mut tag_total = 0usize;
        let mut misses: Vec<usize> = Vec::new();
        for (index, (mine, kits)) in ours.iter().zip(&theirs).enumerate() {
            animations += 1;
            tag_total += 1;
            let (Some(mine), Some(kits)) = (mine, kits) else {
                undecodable += 1;
                continue;
            };
            if track_distance(mine, kits).is_some_and(|distance| distance <= 0.05) {
                agreed += 1;
                tag_agreed += 1;
            } else {
                misses.push(index);
            }
        }
        if tag_agreed != tag_total && notes.len() < 10 {
            notes.push(format!(
                "  {tag_agreed}/{tag_total} {} match: {}
     indices {:?}",
                track_kind(),
                entry.name,
                &misses[..misses.len().min(40)],
            ));
        }
    }
    eprintln!(
        "{tags} graph(s) converted and read back ({refused} refused): {animations} animation(s), \
         {agreed} whose {} match the kit, {undecodable} that would not decode",
        track_kind()
    );
    for note in &notes {
        eprintln!("{note}");
    }
}

/// A work list for the ManagedBlam probe: a spread of every class, with
/// extra weight on the ones this round changed.
fn scratch_probe_list() {
    let Some(cache) = reach_x360_cache() else { return };
    let definitions = locate_definitions_root();
    let groups = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let mut by_group: std::collections::BTreeMap<u32, Vec<String>> = Default::default();
    for entry in cache.iter_tags() {
        if entry.name.is_empty() {
            continue;
        }
        by_group.entry(entry.group_tag).or_default().push(entry.name.clone());
    }
    let heavier = [*b"jmad", *b"sslt", *b"bitm", *b"sbsp", *b"mode"];
    let mut lines = Vec::new();
    for (group, names) in by_group.iter() {
        let Some(extension) = groups.by_tag.get(group) else { continue };
        let want = if heavier.contains(&group.to_be_bytes()) { 40 } else { 4 };
        let step = (names.len() / want.max(1)).max(1);
        for name in names.iter().step_by(step).take(want) {
            // Sorted last on purpose: a template is picked from the
            // kit by path order, and a folder of this converter's own
            // output near the front of the alphabet becomes the template
            // for the next run.
            lines.push(format!("{PROBE_FOLDER}\\{name}|{extension}"));
        }
    }
    let out = std::env::var("PROBE_LIST_OUT").unwrap_or_default();
    if out.is_empty() {
        eprintln!("{} line(s); set PROBE_LIST_OUT to write them", lines.len());
        return;
    }
    if let Err(error) = std::fs::write(&out, lines.join("\n")) {
        eprintln!("could not write PROBE_LIST_OUT {out}: {error}");
        return;
    }
    eprintln!("wrote {} line(s) to {out}", lines.len());
}

/// Do the kit's own animation graphs agree about what an animation has?
fn scratch_jmad_template_layouts() {
    let Some(reach) = kit_tags("BLAM_TEST_HREK", "HREK") else { return };
    let cutoff =
        std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_577_836_800);
    let mut shapes: std::collections::BTreeMap<String, (usize, String)> = Default::default();
    let mut seen = 0usize;
    for path in walk_files(&reach) {
        if path.extension().and_then(|e| e.to_str()) != Some("model_animation_graph") {
            continue;
        }
        if std::fs::metadata(&path).and_then(|m| m.modified()).map(|w| w >= cutoff).unwrap_or(true) {
            continue;
        }
        let Ok(tag) = TagFile::read(&path) else { continue };
        let root = tag.root();
        let Some(animations) = root
            .field_path("definitions/animations")
            .and_then(|f| f.as_block())
        else { continue };
        let names: Vec<String> = animations
            .element(0)
            .map(|e| e.field_names().map(str::to_owned).collect())
            .unwrap_or_default();
        let flags = animations
            .element(0)
            .and_then(|e| e.field("user flags"))
            .and_then(|f| f.options())
            .map(|o| match o {
                blam_tags::api::TagOptions::Flags(bits) => {
                    bits.iter().map(|b| b.name.to_owned()).collect::<Vec<_>>().join(",")
                }
                _ => String::new(),
            })
            .unwrap_or_default();
        let key = format!(
            "{} field(s), blend out {}, flags [{flags}]",
            names.len(),
            names.iter().any(|n| n.contains("override blend out")),
        );
        let slot = shapes.entry(key).or_insert((0, path.display().to_string()));
        slot.0 += 1;
        seen += 1;
        if seen >= 400 { break }
    }
    eprintln!("{seen} untouched animation graph(s)");
    for (shape, (count, sample)) in shapes.iter() {
        eprintln!("  x{count:<4} {}\n         e.g. {sample}", shape.chars().take(200).collect::<String>());
    }
}

/// Do the two builds agree about which animation is which?
fn scratch_jmad_checksums() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK", "HREK"))
    else { return };
    let want = std::env::var("JMAD_NAME").unwrap_or_else(|_| "characters".to_owned());
    let Some(entry) = cache
        .iter_tags()
        .filter(|e| e.group_tag == u32::from_be_bytes(*b"jmad"))
        .find(|e| e.name.contains(&want))
    else { return };
    let path = blam_tags::paths::resolve_tag_path(&reach, &entry.name, "model_animation_graph");
    let (Ok(source), Ok(kit)) = (cache.read_tag(entry), TagFile::read(&path)) else { return };
    let ours: Vec<(i32, i16, i8)> = {
        let mut out = Vec::new();
        if let Some(groups) = source.root().field_path("tag resource groups").and_then(|f| f.as_block()) {
            for g in 0..groups.len() {
                let Some(resource) = groups.element(g)
                    .and_then(|e| e.field("tag_resource")).and_then(|f| f.as_resource())
                else { continue };
                let Some(state) = resource.xsync_state() else { continue };
                let primary = resource.exploded_payload().unwrap_or(&[]);
                if let Some(members) = blam_tags::animation::resource::read_members(state, primary) {
                    for m in members {
                        out.push((m.animation_checksum, m.frame_count, m.node_count));
                    }
                }
            }
        }
        out
    };
    let theirs: Vec<(i32, i16, i8)> = {
        let mut out = Vec::new();
        if let Some(groups) = kit.root().field_path("tag resource groups").and_then(|f| f.as_block()) {
            for g in 0..groups.len() {
                let Some(list) = groups.element(g)
                    .and_then(|e| e.field("tag_resource")).and_then(|f| f.as_resource())
                    .and_then(|r| r.as_struct())
                    .and_then(|s| s.field("group_members").and_then(|f| f.as_block()))
                else { continue };
                for m in 0..list.len() {
                    let Some(member) = list.element(m) else { continue };
                    out.push((
                        member.read_int_any("animation_checksum").unwrap_or(0) as i32,
                        member.read_int_any("frame count").unwrap_or(0) as i16,
                        member.read_int_any("node count").unwrap_or(0) as i8,
                    ));
                }
            }
        }
        out
    };
    eprintln!("{}: {} member(s) vs kit {}", entry.name, ours.len(), theirs.len());
    let mut same_checksum = 0usize;
    let mut same_shape = 0usize;
    let mut differing: Vec<usize> = Vec::new();
    for (index, (a, b)) in ours.iter().zip(&theirs).enumerate() {
        if a.0 == b.0 { same_checksum += 1; }
        if a.1 == b.1 && a.2 == b.2 { same_shape += 1; } else { differing.push(index); }
    }
    eprintln!(
        "  same checksum: {same_checksum}; same frame and node count: {same_shape}"
    );
    eprintln!("  differing shape at {:?}", &differing[..differing.len().min(30)]);
}

/// Compare a converted BSP's raw indices and vertices against the kit's,
/// per mesh, with nothing truncating the comparison.
fn scratch_bsp_index_compare() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK", "HREK"))
    else { return };
    let definitions = locate_definitions_root();
    let groups = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&reach, &groups);
    let cutoff =
        std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_577_836_800);
    let cap: usize = std::env::var("BSP_CAP").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    let shared: Vec<_> = cache
        .iter_tags()
        .filter(|e| e.group_tag == u32::from_be_bytes(*b"sbsp"))
        .filter_map(|e| {
            let path = blam_tags::paths::resolve_tag_path(&reach, &e.name, "scenario_structure_bsp");
            std::fs::metadata(&path)
                .and_then(|m| m.modified())
                .map(|w| w < cutoff)
                .unwrap_or(false)
                .then_some((e, path))
        })
        .collect();
    let step = (shared.len() / cap.max(1)).max(1);
    for (entry, path) in shared.iter().step_by(step).take(cap) {
        let (Ok(source), Ok(kit)) = (cache.read_tag(entry), TagFile::read(path)) else {
            continue;
        };
        let Ok(draft) = analyze(
            &source, "haloreach_mcc", "haloreach_mcc", &definitions, Some(&templates),
            &ConversionOptions::default(),
        ) else { continue };
        // Each part's mesh and part index, its indices and its positions.
type Parts = Vec<(usize, usize, Vec<u32>, Vec<[f32; 3]>)>;
let read = |tag: &TagFile| -> Parts {
            let mut out = Vec::new();
            let Some(pmt) = tag
                .root()
                .field_path("render geometry/per mesh temporary")
                .and_then(|f| f.as_block())
            else { return out };
            for i in 0..pmt.len() {
                let Some(elem) = pmt.element(i) else { continue };
                let indices = raw_mesh_indices(elem);
                let mut vertices = Vec::new();
                if let Some(block) = elem.field("raw vertices").and_then(|f| f.as_block()) {
                    for k in 0..block.len() {
                        let Some(item) = block.element(k) else { continue };
                        let p = if std::env::var("BSP_COLOR").is_ok() {
                            item.read_point3d("vertex color")
                        } else {
                            item.read_point3d("position")
                        };
                        vertices.push([p.x, p.y, p.z]);
                    }
                }
                out.push((indices.len(), vertices.len(), indices, vertices));
            }
            out
        };
        let boxes = |tag: &TagFile| -> Vec<[f32; 6]> {
            let mut out = Vec::new();
            let Some(block) = tag.root()
                .field_path("render geometry/compression info")
                .and_then(|f| f.as_block())
            else { return out };
            for i in 0..block.len() {
                let Some(e) = block.element(i) else { continue };
                let a = e.read_point3d("position bounds 0");
                let b = e.read_point3d("position bounds 1");
                out.push([a.x, a.y, a.z, b.x, b.y, b.z]);
            }
            out
        };
        let (ob, kb) = (boxes(&draft.tag), boxes(&kit));
        let same_boxes = ob.iter().zip(&kb).filter(|(a, b)| a == b).count();
        eprintln!(
            "   compression info: {} vs kit {}, {same_boxes} identical",
            ob.len(), kb.len()
        );
        for i in 0..ob.len().min(3) {
            if ob.get(i) != kb.get(i) {
                eprintln!("     box {i} ours {:?}", ob.get(i));
                eprintln!("     box {i} kit  {:?}", kb.get(i));
            }
        }
        let ours = read(&draft.tag);
        let theirs = read(&kit);
        eprintln!("{} : {} mesh(es) vs kit {}", entry.name, ours.len(), theirs.len());
        let kinds: Vec<String> = draft.tag.root()
            .field_path("render geometry/meshes")
            .and_then(|f| f.as_block())
            .map(|b| (0..b.len())
                .map(|i| b.element(i)
                    .and_then(|m| m.read_enum_name("vertex type"))
                    .unwrap_or_default())
                .collect())
            .unwrap_or_default();
        let mut worst_by_kind: std::collections::BTreeMap<String, (usize, usize, f32)> =
            Default::default();
        let (mut same_counts, mut same_indices, mut same_vertices, mut compared) =
            (0usize, 0usize, 0usize, 0usize);
        let mut examples: Vec<String> = Vec::new();
        for (index, (mine, kits)) in ours.iter().zip(&theirs).enumerate() {
            compared += 1;
            if mine.0 == kits.0 && mine.1 == kits.1 {
                same_counts += 1;
            } else {
                if examples.len() < 4 {
                    examples.push(format!(
                        "   mesh {index}: {} indices/{} verts vs kit {}/{}",
                        mine.0, mine.1, kits.0, kits.1
                    ));
                }
                // A mesh whose counts differ has nothing to compare index
                // by index or vertex by vertex, however many examples
                // are already shown.
                continue;
            }
            if mine.2 == kits.2 { same_indices += 1 }
            else if examples.len() < 8 {
                let first = mine.2.iter().zip(&kits.2).position(|(a, b)| a != b);
                examples.push(format!(
                    "   mesh {index}: indices differ from {first:?} -- ours {:?} kit {:?}",
                    &mine.2[first.unwrap_or(0)..(first.unwrap_or(0) + 6).min(mine.2.len())],
                    &kits.2[first.unwrap_or(0)..(first.unwrap_or(0) + 6).min(kits.2.len())],
                ));
            }
            {
                let kind = kinds.get(index).cloned().unwrap_or_default();
                let slot = worst_by_kind.entry(kind).or_insert((0, 0, 0.0));
                slot.1 += 1;
                if mine.3 == kits.3 { slot.0 += 1 }
                for (a, b) in mine.3.iter().zip(&kits.3) {
                    let d = ((a[0]-b[0]).powi(2) + (a[1]-b[1]).powi(2) + (a[2]-b[2]).powi(2)).sqrt();
                    if d > slot.2 { slot.2 = d }
                }
            }
            if mine.3 == kits.3 { same_vertices += 1 }
            else if examples.len() < 12 {
                let mut worst = 0.0f32;
                let mut total = 0.0f32;
                let mut first = None;
                for (k, (a, b)) in mine.3.iter().zip(&kits.3).enumerate() {
                    let d = ((a[0]-b[0]).powi(2) + (a[1]-b[1]).powi(2) + (a[2]-b[2]).powi(2)).sqrt();
                    if d > 1.0e-4 && first.is_none() { first = Some(k) }
                    worst = worst.max(d);
                    total += d;
                }
                let vt = kits.3.len().max(1);
                examples.push(format!(
                    "   mesh {index}: {} vert(s), mean off {:.4}, worst {:.4}, first at {first:?}
      ours {:?}
      kit  {:?}",
                    mine.3.len(), total / vt as f32, worst,
                    &mine.3[first.unwrap_or(0)..(first.unwrap_or(0)+2).min(mine.3.len())],
                    &kits.3[first.unwrap_or(0)..(first.unwrap_or(0)+2).min(kits.3.len())],
                ));
            }
        }
        eprintln!(
            "   {compared} mesh(es): {same_counts} same counts, {same_indices} same indices, {same_vertices} same vertices"
        );
        if std::env::var("BSP_COLOR").is_ok() {
            let mut ours_seen: std::collections::BTreeMap<String, usize> = Default::default();
            let mut kit_seen: std::collections::BTreeMap<String, usize> = Default::default();
            for (mine, kits) in ours.iter().zip(&theirs) {
                for c in &mine.3 { *ours_seen.entry(format!("{:.2},{:.2},{:.2}", c[0], c[1], c[2])).or_default() += 1 }
                for c in &kits.3 { *kit_seen.entry(format!("{:.2},{:.2},{:.2}", c[0], c[1], c[2])).or_default() += 1 }
            }
            eprintln!("   ours colours: {:?}", ours_seen.iter().rev().take(4).collect::<Vec<_>>());
            eprintln!("   kit  colours: {:?}", kit_seen.iter().rev().take(4).collect::<Vec<_>>());
            // Is the kit white per mesh, and what marks those meshes?
            let meshes = kit.root().field_path("render geometry/meshes").and_then(|f| f.as_block());
            let mut tally: std::collections::BTreeMap<String, usize> = Default::default();
            for (i, kits) in theirs.iter().enumerate() {
                if kits.3.is_empty() { continue }
                let white = kits.3.iter().filter(|c| c[0] > 0.5).count();
                let shade = if white == kits.3.len() { "all white" }
                    else if white == 0 { "all black" } else { "mixed" };
                let mesh = meshes.as_ref().and_then(|b| b.element(i));
                let kind = mesh.as_ref().and_then(|m| m.read_enum_name("vertex type")).unwrap_or_default();
                let flags = mesh.as_ref()
                    .and_then(|m| m.field("mesh flags"))
                    .and_then(|f| f.value())
                    .map(|v| format!("{v:?}"))
                    .unwrap_or_default();
                let has_color = flags.contains("vertex color");
                *tally.entry(format!("{shade} | {kind} | mesh has vertex color={has_color}")).or_default() += 1;
            }
            for (k, n) in tally.iter() { eprintln!("     {n:>5}  {k}") }
        }
        for (kind, (same, total, worst)) in worst_by_kind.iter() {
            eprintln!("   {kind:<20} {same}/{total} exact, worst vertex off by {worst:.4}");
        }
        // Every collected example: count and index mismatches come first and
        // would otherwise hide the vertex diagnostics behind them.
        for line in &examples { eprintln!("{line}") }
    }
}

/// The tell-tale fields of a BSP already sitting in a kit.
fn scratch_inspect_kit_bsp() {
    let Some(reach) = kit_tags("BLAM_TEST_HREK", "HREK") else { return };
    for relative in std::env::var("INSPECT").unwrap_or_default().split(';') {
        if relative.is_empty() { continue }
        let path = reach.join(relative);
        let Ok(tag) = TagFile::read(&path) else { eprintln!("{relative}: unreadable"); continue };
        let root = tag.root();
        let flags = root.field_path("render geometry/runtime flags").and_then(|f| f.value());
        let meshes = root.field_path("render geometry/meshes").and_then(|f| f.as_block());
        let count = meshes.as_ref().map(|b| b.len()).unwrap_or(0);
        let mut types: std::collections::BTreeMap<String, usize> = Default::default();
        let mut ibi: std::collections::BTreeMap<i128, usize> = Default::default();
        let mut vbi: std::collections::BTreeMap<i128, usize> = Default::default();
        if let Some(block) = meshes.as_ref() {
            for i in 0..block.len() {
                let Some(m) = block.element(i) else { continue };
                *types.entry(m.read_enum_name("vertex type").unwrap_or_default()).or_default() += 1;
                if let Some(v) = m.read_int_any("index buffer index") { *ibi.entry(v).or_default() += 1 }
                if let Some(a) = m.field("vertex buffer indices").and_then(|f| f.as_array()) {
                    for k in 0..a.len() {
                        if let Some(v) = a.element(k).and_then(|e| e.read_int_any("vertex buffer index")) {
                            *vbi.entry(v).or_default() += 1;
                        }
                    }
                }
            }
        }
        let defs = root
            .field_path("resource interface/raw_resources[0]/raw_items/instanced geometries definitions")
            .and_then(|f| f.as_block())
            .map(|b| b.len())
            .unwrap_or(0);
        let use_items = root
            .field_path("resource interface/use resource items")
            .and_then(|f| f.value())
            .map(|v| format!("{v:?}"))
            .unwrap_or_default();
        let mut flagged = 0usize;
        let mut with_indices = 0usize;
        if let Some(pmt) = root.field_path("render geometry/per mesh temporary").and_then(|f| f.as_block()) {
            for i in 0..pmt.len() {
                let Some(e) = pmt.element(i) else { continue };
                let n = raw_mesh_indices(e).len();
                if n == 0 { continue }
                with_indices += 1;
                if e.field("flags").and_then(|f| f.value()).map(|v| format!("{v:?}").contains("indices are")).unwrap_or(false) {
                    flagged += 1;
                }
            }
        }
        eprintln!("{relative}");
        eprintln!("   header version {} | {count} mesh(es)", tag.header.version);
        eprintln!("   instanced geometry definitions: {defs}, use resource items {use_items}");
        eprintln!("   {flagged}/{with_indices} mesh(es) say how their indices read");
        eprintln!("   runtime flags {flags:?}");
        eprintln!("   vertex types {types:?}");
        eprintln!("   index buffer index {ibi:?}");
        eprintln!("   vertex buffer index {vbi:?}");
    }
}

/// What a BSP's resource interface holds, on each side.
fn scratch_bsp_resource_interface() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK", "HREK"))
    else { return };
    let definitions = locate_definitions_root();
    let groups = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&reach, &groups);
    let name = std::env::var("DIFF_NAME").unwrap_or_default();
    let Some(entry) = cache
        .iter_tags()
        .find(|e| e.group_tag == u32::from_be_bytes(*b"sbsp") && e.name == name)
    else { eprintln!("no such bsp"); return };
    let Ok(source) = cache.read_tag(entry) else { return };
    let kit_path = blam_tags::paths::resolve_tag_path(&reach, &name, "scenario_structure_bsp");
    let Ok(kit) = TagFile::read(&kit_path) else { eprintln!("no kit copy"); return };
    let Ok(draft) = analyze(
        &source, "haloreach_mcc", "haloreach_mcc", &definitions, Some(&templates),
        &ConversionOptions::default(),
    ) else { eprintln!("refused"); return };
    if let Some(resource) = source.root()
        .field_path("resource interface/tag_resources")
        .and_then(|f| f.as_resource())
        && let Some(state) = resource.xsync_state()
    {
        let control = state.apply_control_fixups();
        let at = blam_tags::monolithic::FixupAddress(state.header.root_address).offset() as usize;
        eprintln!("control {} byte(s), root at {at}", control.len());
        for k in 0..6 {
            let o = at + k * 12;
            if o + 12 <= control.len() {
                let raw = &control[o..o+12];
                let count = u32::from_be_bytes(raw[0..4].try_into().unwrap());
                let addr = u32::from_be_bytes(raw[4..8].try_into().unwrap());
                eprintln!(
                    "   +{:>3}: count {count} addr {addr:#010x} tier {:?} off {} | {}",
                    k * 12,
                    blam_tags::monolithic::FixupAddress(addr).tier(),
                    blam_tags::monolithic::FixupAddress(addr).offset(),
                    raw.iter().map(|b| format!("{b:02x}")).collect::<Vec<_>>().join(" "),
                );
            }
        }
    }
    for issue in &draft.report.issues {
        if issue.path.contains("resource interface") || issue.message.contains("structure resource") {
            eprintln!("ISSUE {:?} {} -- {}", issue.kind, issue.path, issue.message.chars().take(200).collect::<String>());
        }
    }
    let scratch = std::env::temp_dir().join("blam_bsp_round_trip");
    let _ = std::fs::create_dir_all(&scratch);
    let written = scratch.join("round_trip.scenario_structure_bsp");
    let reread = match draft.tag.write_atomic(&written) {
        Ok(()) => match TagFile::read(&written) {
            Ok(t) => {
                eprintln!(
                    "ROUND TRIP: {} byte(s) on disk",
                    std::fs::metadata(&written).map(|m| m.len()).unwrap_or(0)
                );
                Some(t)
            }
            Err(e) => { eprintln!("ROUND TRIP: re-read failed: {e}"); None }
        },
        Err(e) => { eprintln!("ROUND TRIP: write failed: {e}"); None }
    };
    for (label, tag) in [("SOURCE", &source), ("CONVERTED", &draft.tag), ("KIT", &kit)]
        .into_iter()
        .chain(reread.as_ref().map(|t| ("REREAD", t)))
    {
        let root = tag.root();
        let interface = root.field_path("resource interface");
        let raw = root
            .field_path("resource interface/raw_resources")
            .and_then(|f| f.as_block());
        eprintln!(
            "{label}: use resource items {:?}, raw_resources {:?}",
            root.field_path("resource interface/use resource items").and_then(|f| f.value()),
            raw.as_ref().map(|b| b.len()),
        );
        if let Some(field) = interface.as_ref().and_then(|f| f.as_struct()) {
            for n in field.field_names() {
                let f = field.field(n);
                let extra = f.as_ref().and_then(|f| f.as_block()).map(|b| b.len());
                let res = f.as_ref().and_then(|f| f.as_resource()).map(|r| {
                    let state = r.xsync_state();
                    format!(
                        "kind={:?} control={} primary={} root={:?}",
                        r.kind(),
                        state.as_ref().map(|s| s.control_data.len()).unwrap_or(0),
                        r.exploded_payload().map(<[u8]>::len).unwrap_or(0),
                        state.as_ref().map(|s| (
                            blam_tags::monolithic::FixupAddress(s.header.root_address).tier(),
                            blam_tags::monolithic::FixupAddress(s.header.root_address).offset(),
                        )),
                    )
                });
                eprintln!("    {n}: block {extra:?} resource {res:?}");
            }
        }
        if let Some(defs) = root
            .field_path("resource interface/raw_resources[0]/raw_items/instanced geometries definitions")
            .and_then(|f| f.as_block())
        {
            eprintln!("    instanced geometry definitions: {}", defs.len());
        }
        let instances = root
            .field_path("instanced geometry instances")
            .and_then(|f| f.as_block())
            .map(|b| b.len());
        eprintln!("    instanced geometry instances: {instances:?}");
        for path in [
            "render geometry/per_mesh_prt_data",
            "render geometry/per mesh temporary",
            "render geometry/water bounding box block",
        ] {
            eprintln!(
                "    {path}: {:?}",
                root.field_path(path).and_then(|f| f.as_block()).map(|b| b.len())
            );
        }
    }
}

/// Convert every BSP under a folder and report what each one lands as.
fn scratch_folder_bsps() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK", "HREK"))
    else { return };
    let definitions = locate_definitions_root();
    let groups = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&reach, &groups);
    let prefix = std::env::var("FOLDER").unwrap_or_default();
    for entry in cache
        .iter_tags()
        .filter(|e| e.group_tag == u32::from_be_bytes(*b"sbsp"))
        .filter(|e| e.name.starts_with(&prefix))
    {
        let Ok(source) = cache.read_tag(entry) else {
            eprintln!("{}: unreadable from the cache", entry.name);
            continue;
        };
        match analyze(
            &source, "haloreach_mcc", "haloreach_mcc", &definitions, Some(&templates),
            &ConversionOptions::default(),
        ) {
            Err(why) => {
                eprintln!("{}: REFUSED {}", entry.name, why.chars().take(140).collect::<String>());
                let root = source.root();
                let hydrated = blam_tags::render_geometry::author_geometry_populated(&source);
                let resource = root
                    .field_path("render geometry/api resource")
                    .and_then(|f| f.as_resource());
                eprintln!(
                    "      author geometry populated: {hydrated:?}; api resource {:?} xsync {:?} payload {}",
                    resource.as_ref().map(|r| r.kind()),
                    resource.as_ref().map(|r| r.xsync_state().is_some()),
                    resource.as_ref().and_then(|r| r.exploded_payload()).map(<[u8]>::len).unwrap_or(0),
                );
                let meshes = root.field_path("render geometry/meshes").and_then(|f| f.as_block()).map(|b| b.len()).unwrap_or(0);
                let verts: usize = root
                    .field_path("render geometry/per mesh temporary")
                    .and_then(|f| f.as_block())
                    .map(|b| (0..b.len()).filter_map(|i| b.element(i))
                        .filter_map(|e| e.field("raw vertices").and_then(|f| f.as_block()))
                        .map(|v| v.len()).sum())
                    .unwrap_or(0);
                eprintln!("      {meshes} mesh(es), {verts} raw vertex(es) after hydration");
            }
            Ok(draft) => {
                let root = draft.tag.root();
                let defs = root
                    .field_path("resource interface/raw_resources[0]/raw_items/instanced geometries definitions")
                    .and_then(|f| f.as_block())
                    .map(|b| b.len())
                    .unwrap_or(0);
                let use_items = root
                    .field_path("resource interface/use resource items")
                    .and_then(|f| f.value()).and_then(|v| match v { TagFieldData::LongInteger(n) => Some(n as i64), _ => None })
                    .unwrap_or(-1);
                let instances = root
                    .field_path("instanced geometry instances")
                    .and_then(|f| f.as_block())
                    .map(|b| b.len())
                    .unwrap_or(0);
                let meshes = root
                    .field_path("render geometry/meshes")
                    .and_then(|f| f.as_block())
                    .map(|b| b.len())
                    .unwrap_or(0);
                // Every mesh should say how its indices read.
                let mut unflagged = 0usize;
                if let Some(pmt) = root
                    .field_path("render geometry/per mesh temporary")
                    .and_then(|f| f.as_block())
                {
                    for i in 0..pmt.len() {
                        let flagged = pmt
                            .element(i)
                            .and_then(|e| e.field("flags"))
                            .and_then(|f| f.value())
                            .map(|v| format!("{v:?}").contains("indices are"))
                            .unwrap_or(false);
                        let empty = pmt.element(i).is_none_or(|e| raw_mesh_indices(e).is_empty());
                        if !flagged && !empty {
                            unflagged += 1;
                        }
                    }
                }
                let unsupported = draft
                    .report
                    .issues
                    .iter()
                    .filter(|i| matches!(i.kind, ConversionIssueKind::Unsupported))
                    .count();
                eprintln!(
                    "{}: ok -- {meshes} mesh(es), {defs} definition(s), {instances} instance(s), \
                     use resource items {use_items}, {unflagged} mesh(es) with unflagged indices, \
                     {unsupported} unsupported field(s)",
                    entry.name
                );
            }
        }
    }
}

/// The fields the engine checks before it agrees a BSP is loadable.
fn scratch_bsp_load_metadata() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK", "HREK"))
    else { return };
    let definitions = locate_definitions_root();
    let groups = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&reach, &groups);
    let name = std::env::var("DIFF_NAME").unwrap_or_default();
    let report = |label: &str, tag: &TagFile| {
        let root = tag.root();
        // The two manifest identifiers are structs on the root, not a block.
        let mut manifest = Vec::new();
        for which in ["build identifier", "parent build identifier"] {
            if let Some(e) = root.field_path(which).and_then(|f| f.as_struct()) {
                manifest.push(format!(
                    "{which}: build {:?} importer {:?}",
                    e.read_int_any("build_index"),
                    e.read_int_any("structure importer version"),
                ));
            }
        }
        let count = |path: &str| root.field_path(path).and_then(|f| f.as_block()).map(|b| b.len());
        eprintln!(
            "{label}: import info checksum {:?}, manifest {manifest:?}",
            root.read_int_any("import info checksum"),
        );
        for path in [
            "pathfinding data",
            "collision materials",
            "clusters",
            "cluster portals",
            "structure_physics/mopp code block",
            "instanced geometry instances",
            "leaves",
        ] {
            eprintln!("    {path}: {:?}", count(path));
        }
        // A bounds value, not a block.
        eprintln!(
            "    world bounds x: {:?}",
            root.field_path("world bounds x").and_then(|f| f.value())
        );
        if let Some(block) = root.field_path("render geometry/per_mesh_prt_data").and_then(|f| f.as_block()) {
            let mut empty = 0usize;
            let mut bytes = 0usize;
            let mut instances = 0usize;
            for i in 0..block.len() {
                let Some(e) = block.element(i) else { continue };
                let n = e.field("mesh pca data").and_then(|f| f.as_data()).map(<[u8]>::len).unwrap_or(0);
                if n == 0 { empty += 1 } else { bytes += n }
                instances += e.field("per instance prt data").and_then(|f| f.as_block()).map(|b| b.len()).unwrap_or(0);
            }
            eprintln!(
                "    per_mesh_prt_data: {} entry(s), {empty} with an empty pca blob, {bytes} byte(s) total, {instances} per-instance entry(s)",
                block.len()
            );
        }
        for path in ["structure_physics/mopp code block", "structure_physics/breakable surfaces mopp code block"] {
            if let Some(block) = root.field_path(path).and_then(|f| f.as_block())
                && let Some(e) = block.element(0)
            {
                // The bytes are one block down, one `char_integer` element each.
                let data = e.field("mopp data block").and_then(|f| f.as_block()).map(|b| b.len());
                eprintln!("    {path}[0] mopp data: {data:?} byte(s)");
            }
        }
    };
    let Some(entry) = cache
        .iter_tags()
        .find(|e| e.group_tag == u32::from_be_bytes(*b"sbsp") && e.name == name)
    else { eprintln!("no such bsp"); return };
    let Ok(source) = cache.read_tag(entry) else { return };
    report("SOURCE", &source);
    if let Ok(draft) = analyze(
        &source, "haloreach_mcc", "haloreach_mcc", &definitions, Some(&templates),
        &ConversionOptions::default(),
    ) {
        report("CONVERTED", &draft.tag);
    }
    let path = blam_tags::paths::resolve_tag_path(&reach, &name, "scenario_structure_bsp");
    if let Ok(kit) = TagFile::read(&path) {
        report("KIT", &kit);
    }
}

/// How many BSPs keep something in the cache-file resource we drop.
fn scratch_bsp_cache_file_resources() {
    let Some(cache) = reach_x360_cache() else { return };
    let (mut with_data, mut without, mut unreadable) = (0usize, 0usize, 0usize);
    let mut examples: Vec<String> = Vec::new();
    for entry in cache
        .iter_tags()
        .filter(|e| e.group_tag == u32::from_be_bytes(*b"sbsp"))
        .step_by(7)
        .take(120)
    {
        let Ok(tag) = cache.read_tag(entry) else { unreadable += 1; continue };
        let root = tag.root();
        let describe = |path: &str| -> Option<(usize, usize, u32)> {
            let resource = root.field_path(path).and_then(|f| f.as_resource())?;
            let state = resource.xsync_state()?;
            Some((
                state.control_data.len(),
                resource.exploded_payload().map(<[u8]>::len).unwrap_or(0),
                state.header.root_address,
            ))
        };
        match describe("resource interface/cache_file_resources") {
            Some((control, primary, root_address)) if control > 0 || primary > 0 => {
                with_data += 1;
                if examples.len() < 6 {
                    examples.push(format!(
                        "   {}: control {control}, primary {primary}, root {root_address:#010x}",
                        entry.name
                    ));
                }
            }
            _ => without += 1,
        }
    }
    eprintln!(
        "cache_file_resources: {with_data} BSP(s) carry data, {without} do not, {unreadable} unreadable"
    );
    for line in &examples { eprintln!("{line}") }
}

/// Every tag reference in a kit tag, and whether the file is there.
fn scratch_kit_references() {
    let Some(reach) = kit_tags("BLAM_TEST_HREK", "HREK") else { return };
    for relative in std::env::var("INSPECT").unwrap_or_default().split(';') {
        if relative.is_empty() { continue }
        let path = reach.join(relative);
        let Ok(tag) = TagFile::read(&path) else { eprintln!("{relative}: unreadable"); continue };
        eprintln!("{relative}");
        let mut missing = 0usize;
        let mut present = 0usize;
        let mut refs: Vec<(String, String, bool)> = Vec::new();
        collect_refs(&tag.root(), "", &mut refs, &reach, 0);
        for (path_in_tag, target, exists) in &refs {
            if *exists { present += 1 } else {
                missing += 1;
                if missing <= 8 { eprintln!("   MISSING {target}   (from {path_in_tag})"); }
            }
        }
        eprintln!("   {present} reference(s) resolve, {missing} do not");
    }
}

/// Which levels the build kept lightmap data for.
fn scratch_levels_with_lightmaps() {
    let Some(cache) = reach_x360_cache() else { return };
    let group = u32::from_be_bytes(*b"Lbsp");
    let mut ready: Vec<String> = Vec::new();
    for entry in cache.iter_tags().filter(|e| e.group_tag == group) {
        if cache.resolve_tag_block(entry).is_some() {
            ready.push(entry.name.clone());
        }
    }
    ready.sort();
    eprintln!("{} lightmap BSP data tag(s) the build actually holds", ready.len());
    // Group by level folder.
    let mut folders: std::collections::BTreeMap<String, usize> = Default::default();
    for name in &ready {
        let folder = name.rsplit_once('\\').map(|(f, _)| f.to_owned()).unwrap_or_default();
        *folders.entry(folder).or_default() += 1;
    }
    for (folder, count) in folders.iter() {
        eprintln!("  {count:>3}  {folder}");
    }
}

/// Every geometry struct in a kit tag: its meshes' buffer indices, and how
/// many buffers there are to index.
fn scratch_vertex_buffer_indices() {
    let Some(reach) = kit_tags("BLAM_TEST_HREK", "HREK") else { return };
    for relative in std::env::var("INSPECT").unwrap_or_default().split(';') {
        if relative.is_empty() { continue }
        let path = reach.join(relative);
        let Ok(tag) = TagFile::read(&path) else { eprintln!("{relative}: unreadable"); continue };
        eprintln!("{relative}");
        let mut found = 0usize;
        walk_geometry(&tag.root(), "", &mut found, 0);
    }
}

/// Every integer in a tag whose name mentions a buffer, however deep.
///
/// The targeted harness above asks about the two fields that were known to
/// hold buffer indices. This one assumes nothing: it walks the whole tag and
/// reports each distinct field name, how many of them there are, and the
/// largest value any of them holds. When the engine asserts on an index and
/// names no tag, this is what says which field it came out of.
fn scratch_every_buffer_index() {
    let Some(reach) = kit_tags("BLAM_TEST_HREK", "HREK") else { return };
    let needle: i128 = std::env::var("NEEDLE")
        .ok()
        .and_then(|raw| raw.parse().ok())
        .unwrap_or(-1);
    for relative in std::env::var("INSPECT").unwrap_or_default().split(';') {
        if relative.is_empty() { continue }
        let path = reach.join(relative);
        let Ok(tag) = TagFile::read(&path) else {
            eprintln!("{relative}: unreadable");
            continue;
        };
        let mut tally: std::collections::BTreeMap<String, (usize, i128)> = std::collections::BTreeMap::new();
        let mut blocks: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
        gather_buffer_indices(&tag.root(), &mut tally, &mut blocks, 0);
        eprintln!("{relative}");
        for (name, (count, high)) in &tally {
            let flag = if needle >= 0 && *high >= needle { "  <== reaches the needle" } else { "" };
            eprintln!("   {count:>7} x {name}  high {high}{flag}");
        }
        for (name, count) in &blocks {
            if *count > 0 {
                eprintln!("   block {name}: {count}");
            }
        }
    }
}

/// Kit tags whose meshes name a vertex buffer that is not there.
///
/// The engine asserts on this by index and does not say which tag, so the
/// only way to find it is to ask every tag the same question.
fn scratch_scan_vertex_buffer_indices() {
    let Some(reach) = kit_tags("BLAM_TEST_HREK", "HREK") else { return };
    let after = std::env::var("SCAN_AFTER")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(1_577_836_800);
    let cutoff = std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(after);
    let wanted: Vec<String> = std::env::var("SCAN_EXT")
        .unwrap_or_else(|_| "scenario_structure_bsp,scenario_lightmap_bsp_data,render_model".to_owned())
        .split(',')
        .map(str::to_owned)
        .collect();
    let (mut checked, mut flagged) = (0usize, 0usize);
    for path in walk_files(&reach) {
        let Some(extension) = path.extension().and_then(|e| e.to_str()) else { continue };
        if !wanted.iter().any(|w| w == extension) { continue }
        if std::fs::metadata(&path)
            .and_then(|m| m.modified())
            .map(|when| when < cutoff)
            .unwrap_or(true)
        {
            continue;
        }
        let Ok(tag) = TagFile::read(&path) else { continue };
        checked += 1;
        let mut dangling = Vec::new();
        scan_geometry(&tag.root(), &mut dangling, 0);
        if let Some((worst, buffers)) = dangling.first() {
            flagged += 1;
            if flagged <= 12 {
                eprintln!(
                    "  index {worst} but {buffers} buffer(s) ({} geometry struct(s) like it): {}",
                    dangling.len(),
                    path.strip_prefix(&reach).unwrap_or(&path).display()
                );
            }
        }
    }
    eprintln!("{checked} imported tag(s) checked, {flagged} name a buffer that is not there");
}

/// Every field that names a compiled buffer, ours beside the kit's.
fn scratch_compiled_buffer_fields() {
    let Some(reach) = kit_tags("BLAM_TEST_HREK", "HREK") else { return };
    for relative in std::env::var("INSPECT").unwrap_or_default().split(';') {
        if relative.is_empty() { continue }
        let Ok(tag) = TagFile::read(reach.join(relative)) else {
            eprintln!("{relative}: unreadable");
            continue;
        };
        let root = tag.root();
        let block_len = |path: &str| {
            root.field_path(path).and_then(|f| f.as_block()).map(|b| b.len())
        };
        // Decorator clusters, which name a compiled instance buffer.
        let mut decorator_high: i128 = -1;
        let mut decorator_count = 0usize;
        if let Some(block) = root.field_path("clusters").and_then(|f| f.as_block()) {
            for i in 0..block.len() {
                let Some(cluster) = block.element(i) else { continue };
                // The index lives on each of the cluster's decorator groups.
                let Some(groups) = cluster.field("decorator groups").and_then(|f| f.as_block()) else {
                    continue;
                };
                for group in groups.iter() {
                    if let Some(v) = group.read_int_any("decorator instance buffer index") {
                        decorator_count += 1;
                        decorator_high = decorator_high.max(v);
                    }
                }
            }
        }
        // The lightmap's per-vertex runtime buffer index.
        let mut pervertex_high: i128 = -1;
        let mut pervertex_count = 0usize;
        // In a `scenario_lightmap_bsp_data` tag; INSPECT may name one.
        for path in ["bsp per-vertex run-time data"] {
            if let Some(block) = root.field_path(path).and_then(|f| f.as_block()) {
                for i in 0..block.len() {
                    let Some(e) = block.element(i) else { continue };
                    if let Some(v) = e.read_int_any("vertex buffer index") {
                        pervertex_count += 1;
                        pervertex_high = pervertex_high.max(v);
                    }
                }
            }
        }
        eprintln!(
            "{relative}\n   clusters {:?}; decorator instance buffer index: {decorator_count} field(s), high {decorator_high}; per-vertex buffer index: {pervertex_count} field(s), high {pervertex_high}",
            block_len("clusters"),
        );
    }
}

/// How many of a kit's own animation graphs carry a resource group block,
/// and how many groups they carry.
///
/// The carry pass writes into the target's `tag resource groups`, and gives
/// up without a word when that block is not there. If some of a kit's graphs
/// have it and some do not, then which template got picked decides whether a
/// build's graph converts, and the template is picked on struct sizes that
/// know nothing about this.
fn scratch_kit_jmad_resource_blocks() {
    let Some(reach) = kit_tags("BLAM_TEST_HREK", "HREK") else { return };
    let mut with = 0usize;
    let mut without = 0usize;
    let mut counts: std::collections::BTreeMap<usize, usize> = Default::default();
    let mut examples: Vec<String> = Vec::new();
    let mut files = Vec::new();
    collect_files(&reach, &mut files);
    for path in &files {
        if path.extension().and_then(|e| e.to_str()) != Some("model_animation_graph")
            || !shipped_kit_tag(path)
        {
            continue;
        }
        let Ok(tag) = TagFile::read(path) else { continue };
        match tag.root().field_path("tag resource groups").and_then(|f| f.as_block()) {
            Some(block) => {
                with += 1;
                *counts.entry(block.len()).or_default() += 1;
            }
            None => {
                without += 1;
                if examples.len() < 5 {
                    examples.push(path.to_string_lossy().into_owned());
                }
            }
        }
    }
    eprintln!("kit graphs with the block: {with}, without: {without}");
    eprintln!("group counts seen: {counts:?}");
    for example in &examples {
        eprintln!("   without: {example}");
    }
}

/// Does a kit's own animation graph ever carry a member with no data?
///
/// The question decides what to do about an animation the build described
/// and did not keep the bytes for. If a shipped graph never holds an empty
/// member, writing one is inventing a shape the engine has never been given;
/// if it does, then an animation with nothing to play is a thing the format
/// already allows and the rest of the graph need not be thrown away with it.
fn scratch_kit_jmad_empty_members() {
    let Some(reach) = kit_tags("BLAM_TEST_HREK", "HREK") else { return };
    let limit: usize = std::env::var("LIMIT")
        .ok()
        .and_then(|raw| raw.parse().ok())
        .unwrap_or(400);
    let mut files = Vec::new();
    collect_files(&reach, &mut files);
    files.sort();
    let (mut looked, mut members, mut empty, mut zero_sizes) = (0usize, 0usize, 0usize, 0usize);
    let mut examples: Vec<String> = Vec::new();
    for path in &files {
        if looked >= limit { break }
        if path.extension().and_then(|e| e.to_str()) != Some("model_animation_graph")
            || !shipped_kit_tag(path)
        {
            continue;
        }
        // The big graphs are minutes each and answer the same question.
        if std::fs::metadata(path).map(|m| m.len()).unwrap_or(0) > 8_000_000 {
            continue;
        }
        let Ok(tag) = TagFile::read(path) else { continue };
        looked += 1;
        let Some(groups) = tag.root().field_path("tag resource groups").and_then(|f| f.as_block())
        else { continue };
        for g in 0..groups.len() {
            let Some(list) = groups
                .element(g)
                .and_then(|group| group.field("tag_resource"))
                .and_then(|f| f.as_resource())
                .and_then(|r| r.as_struct())
                .and_then(|s| s.field("group_members").and_then(|f| f.as_block()))
            else { continue };
            for m in 0..list.len() {
                let Some(member) = list.element(m) else { continue };
                members += 1;
                let blob = member
                    .field("animation_data")
                    .and_then(|f| f.as_data())
                    .map(|d| d.len())
                    .unwrap_or(0);
                let declared: i64 = member
                    .field("data sizes")
                    .and_then(|f| f.as_struct())
                    .map(|sizes| {
                        sizes
                            .field_names()
                            .filter_map(|name| sizes.read_int_any(name))
                            .map(|v| v as i64)
                            .sum()
                    })
                    .unwrap_or(0);
                if blob == 0 {
                    empty += 1;
                    if declared == 0 { zero_sizes += 1 }
                    if examples.len() < 6 {
                        examples.push(format!(
                            "{} group {g} member {m}: blob 0, declared {declared}",
                            path.file_name().unwrap_or_default().to_string_lossy(),
                        ));
                    }
                }
            }
        }
    }
    eprintln!(
        "{looked} kit graph(s), {members} member(s): {empty} with no blob, \
         {zero_sizes} of those declaring nothing either"
    );
    for example in &examples {
        eprintln!("   {example}");
    }
}

/// Convert one named tag of one group and say exactly what happened.
fn scratch_convert_one() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK", "HREK"))
    else { return };
    let definitions = locate_definitions_root();
    let index = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&reach, &index);
    let want = std::env::var("WHY_NAME").unwrap_or_default();
    let group_name = std::env::var("WHY_GROUP").unwrap_or_else(|_| "mode".to_owned());
    let mut gb = [b' '; 4];
    for (i, c) in group_name.bytes().take(4).enumerate() { gb[i] = c; }
    let group = u32::from_be_bytes(gb);
    for entry in cache.iter_tags().filter(|e| e.group_tag == group) {
        if !entry.name.contains(&want) { continue }
        let Ok(source) = cache.read_tag(entry) else {
            eprintln!("{}: unreadable", entry.name);
            continue;
        };
        eprintln!("{} [{group_name}]", entry.name);
        match analyze(
            &source, "haloreach_mcc", "haloreach_mcc", &definitions, Some(&templates),
            &ConversionOptions::default(),
        ) {
            Ok(draft) => {
                eprintln!(
                    "   converted; template {:?}",
                    draft.native_layout_template.as_ref().map(|p| p.display().to_string()),
                );
                for issue in &draft.report.issues {
                    eprintln!("   issue: {} -- {}", issue.path, issue.message);
                }
            }
            Err(why) => eprintln!("   refused: {why}"),
        }
    }
}

/// Why one tag's geometry did not hydrate.
///
/// `MonolithicCache::hydrate_resources` throws the error away -- deliberately,
/// because a tag with no geometry is not a failure -- so a mesh naming a
/// vertex format nobody has decoded looks exactly like a tag with no meshes.
/// This runs the same call and prints what it said.
fn scratch_why_no_geometry() {
    let Some(cache) = reach_x360_cache() else { return };
    let want = std::env::var("WHY_NAME").unwrap_or_default();
    let group_name = std::env::var("WHY_GROUP").unwrap_or_else(|_| "mode".to_owned());
    let mut gb = [b' '; 4];
    for (i, c) in group_name.bytes().take(4).enumerate() { gb[i] = c; }
    let group = u32::from_be_bytes(gb);
    for entry in cache.iter_tags().filter(|e| e.group_tag == group) {
        if !entry.name.contains(&want) { continue }
        let Ok(mut tag) = cache.read_tag(entry) else { continue };
        eprintln!("{}", entry.name);
        eprintln!(
            "   author geometry populated: {:?}",
            blam_tags::render_geometry::author_geometry_populated(&tag),
        );
        let Some(block) = cache.resolve_cache_block(entry) else {
            eprintln!("   no cache block");
            continue;
        };
        let Ok(bytes) = cache.read_cache_bytes(block) else {
            eprintln!("   cache bytes would not read");
            continue;
        };
        match blam_tags::render_geometry::hydrate(&mut tag, &bytes) {
            Ok(count) => eprintln!("   hydrate: {count} mesh(es)"),
            Err(why) => eprintln!("   hydrate failed: {why}"),
        }
    }
}

/// What stride each vertex declaration actually uses in the build.
///
/// The decoders assert a stride per format, and a format nobody has decoded
/// has to have its layout worked out from somewhere. The build says: every
/// buffer carries its own declaration and its own stride, so the pair can be
/// counted rather than guessed at, and a derivation that disagrees with the
/// count is wrong however plausible it reads.
fn scratch_vertex_strides() {
    let Some(cache) = reach_x360_cache() else { return };
    let limit: usize = std::env::var("LIMIT")
        .ok()
        .and_then(|raw| raw.parse().ok())
        .unwrap_or(300);
    let mut seen: std::collections::BTreeMap<(i128, i128), usize> = Default::default();
    // LIMIT applies per group, so the render models cannot use up the
    // sample before any BSP is read.
    let mut looked = 0usize;
    for group_name in ["mode", "sbsp"] {
        let mut looked_in_group = 0usize;
        let mut gb = [b' '; 4];
        for (i, c) in group_name.bytes().take(4).enumerate() { gb[i] = c; }
        let group = u32::from_be_bytes(gb);
        for entry in cache.iter_tags().filter(|e| e.group_tag == group) {
            if looked_in_group >= limit { break }
            if cache.resolve_cache_block(entry).is_none() { continue }
            let Ok(tag) = cache.read_tag(entry) else { continue };
            looked += 1;
            looked_in_group += 1;
            let mut pending = vec![tag.root()];
            while let Some(value) = pending.pop() {
                // Through the resource's own descriptors, as hydration
                // reads them: a `xenon vertex buffers` element holds only
                // an interop, so the schema fields have no declaration or
                // stride to read, and only `pc` buffers would be counted.
                let state = value
                    .field("api resource")
                    .and_then(|f| f.as_resource())
                    .and_then(|r| r.xsync_state());
                if let Some(state) = state
                    && let Some(resource) = blam_tags::render_geometry::RenderGeometryResource::parse(
                        &state.apply_control_fixups(),
                        blam_tags::monolithic::FixupAddress(state.header.root_address),
                    )
                {
                    for buffer in resource.xenon_vertex_buffers.iter().chain(&resource.pc_vertex_buffers) {
                        let key = (i128::from(buffer.declaration), i128::from(buffer.stride));
                        *seen.entry(key).or_default() += 1;
                    }
                }
                for name in value.field_names() {
                    if let Some(nested) = value.field(name).and_then(|f| f.as_struct()) {
                        pending.push(nested);
                    }
                }
            }
        }
    }
    eprintln!("{looked} tag(s)");
    for ((declaration, stride), count) in &seen {
        eprintln!("   declaration {declaration:>3}: stride {stride:>3}  x{count}");
    }
}

/// How many of the build's models use `skinned compressed`, and does the
/// decode hold up on its own terms: weights that add to one and unit
/// normals?
///
/// Two questions in one walk because they share the expensive part. The
/// first says how much the format was costing; the second checks the
/// layout, since a wrong stride decodes into plausible-looking rubbish
/// rather than failing. Kit twins of the same model are only counted, not
/// compared.
fn scratch_skinned_compressed_sweep() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK", "HREK"))
    else { return };
    let limit: usize = std::env::var("LIMIT")
        .ok().and_then(|raw| raw.parse().ok()).unwrap_or(400);
    let group = u32::from_be_bytes(*b"mode");
    let (mut looked, mut skinned_compressed, mut populated, mut twins) = (0, 0, 0, 0);
    let mut checked = 0usize;
    let mut worst_weight: f32 = 0.0;
    let mut worst_normal: f32 = 0.0;
    // `f32::max` drops a NaN and a `> 0.0` filter skips a zero or negative
    // sum, so the failures these checks exist for are counted here.
    let mut broken_weights = 0usize;
    let mut broken_normals = 0usize;
    for entry in cache.iter_tags().filter(|e| e.group_tag == group) {
        if looked >= limit { break }
        if cache.resolve_cache_block(entry).is_none() { continue }
        let Ok(tag) = cache.read_tag(entry) else { continue };
        looked += 1;
        let mut uses = false;
        let mut pending = vec![tag.root()];
        while let Some(value) = pending.pop() {
            if let Some(meshes) = value.field("meshes").and_then(|f| f.as_block()) {
                for m in 0..meshes.len() {
                    if meshes.element(m)
                        .and_then(|mesh| mesh.read_enum_name("vertex type"))
                        .as_deref() == Some("skinned compressed")
                    {
                        uses = true;
                    }
                }
            }
            for name in value.field_names() {
                if let Some(nested) = value.field(name).and_then(|f| f.as_struct()) {
                    pending.push(nested);
                }
            }
        }
        if !uses { continue }
        skinned_compressed += 1;
        if blam_tags::render_geometry::author_geometry_populated(&tag) == Some(true) {
            populated += 1;
        }
        // Weights have to add to one and normals have to be unit length.
        // Both fall apart immediately if the fields are read at the wrong
        // offsets, which is what a guessed stride gets wrong.
        let mut pending = vec![tag.root()];
        while let Some(value) = pending.pop() {
            // Only the meshes in the format under test: a model that uses
            // it for one mesh can hold rigid or other formats in the rest,
            // and those would mix into the worst errors. `per mesh
            // temporary` runs parallel to `meshes`.
            let meshes = value.field("meshes").and_then(|f| f.as_block());
            let temporary = value.field("per mesh temporary").and_then(|f| f.as_block());
            let skinned_lists: Vec<_> = match (meshes, temporary) {
                (Some(meshes), Some(temporary)) => (0..meshes.len().min(temporary.len()))
                    .filter(|&m| {
                        meshes
                            .element(m)
                            .and_then(|mesh| mesh.read_enum_name("vertex type"))
                            .as_deref()
                            == Some("skinned compressed")
                    })
                    .filter_map(|m| temporary.element(m)?.field("raw vertices")?.as_block())
                    .collect(),
                _ => Vec::new(),
            };
            for list in skinned_lists {
                for v in 0..list.len().min(500) {
                    let Some(vertex) = list.element(v) else { continue };
                    checked += 1;
                    // The weights of one vertex add to one. Read at the
                    // wrong offset they add to anything at all, which is
                    // what a guessed stride gets wrong and what nothing
                    // downstream would notice.
                    let mut weights = 0.0f32;
                    let weighted = vertex.field("node weights").and_then(|f| f.as_array()).is_some();
                    if let Some(array) =
                        vertex.field("node weights").and_then(|f| f.as_array())
                    {
                        for k in 0..array.len() {
                            let Some(element) = array.element(k) else { continue };
                            let names: Vec<String> =
                                element.field_names().map(str::to_owned).collect();
                            for name in &names {
                                if let Some(value) = element.read_real(name) {
                                    weights += value;
                                }
                            }
                        }
                    }
                    if weights.is_finite() && weights > 0.0 {
                        worst_weight = worst_weight.max((weights - 1.0).abs());
                    } else if weighted {
                        broken_weights += 1;
                    }
                    // And its normal is unit length, read the same way.
                    let normal = match vertex.field("normal").and_then(|f| f.value()) {
                        Some(TagFieldData::RealVector3d(n)) => Some((n.i, n.j, n.k)),
                        Some(TagFieldData::RealPoint3d(n)) => Some((n.x, n.y, n.z)),
                        _ => None,
                    };
                    if let Some((x, y, z)) = normal {
                        let length = (x * x + y * y + z * z).sqrt();
                        if length.is_finite() {
                            worst_normal = worst_normal.max((length - 1.0).abs());
                        } else {
                            broken_normals += 1;
                        }
                    }
                }
            }
            for name in value.field_names() {
                let Some(field) = value.field(name) else { continue };
                if let Some(nested) = field.as_struct() {
                    pending.push(nested);
                } else if let Some(block) = field.as_block() {
                    for i in 0..block.len() {
                        if let Some(element) = block.element(i) { pending.push(element) }
                    }
                }
            }
        }
        let twin = reach.join(format!("{}.render_model", entry.name.replace(char::from(92), "/")));
        if twin.is_file() { twins += 1 }
    }
    eprintln!(
        "{looked} model(s) read; {skinned_compressed} use skinned compressed, \
         {populated} of those now hydrate; {twins} have a kit twin"
    );
    eprintln!(
        "   {checked} vertex(es) checked: worst weight sum error {worst_weight:.4}, \
         worst normal length error {worst_normal:.4}; {broken_weights} weight sum(s) not \
         finite and positive, {broken_normals} normal(s) not finite"
    );
}

/// Which codecs a kit's own animation graphs actually use.
///
/// If a shipped graph ever uses Curve then the kit holds little-endian
/// curve streams, and a little-endian stream of a format is the only thing
/// that can settle what width each of its fields is. Without one, the
/// layout is only ever as good as the decoder's guesses, and a wrong guess
/// swaps a pair of bytes that should have been left alone.
fn scratch_kit_animation_codecs() {
    let Some(reach) = kit_tags("BLAM_TEST_HREK", "HREK") else { return };
    let limit: usize = std::env::var("LIMIT")
        .ok()
        .and_then(|raw| raw.parse().ok())
        .unwrap_or(600);
    let mut files = Vec::new();
    collect_files(&reach, &mut files);
    files.sort();
    let mut codecs: std::collections::BTreeMap<u8, usize> = Default::default();
    let mut curve_example: Option<(String, Vec<u8>)> = None;
    let mut looked = 0usize;
    for path in &files {
        if looked >= limit {
            break;
        }
        if path.extension().and_then(|e| e.to_str()) != Some("model_animation_graph") {
            continue;
        }
        let Ok(meta) = std::fs::metadata(path) else { continue };
        if meta.len() > 8_000_000 {
            continue;
        }
        // Shipped only. A tag dated today is this converter's own output,
        // and comparing against it proves nothing at all.
        let shipped = meta
            .modified()
            .ok()
            .and_then(|when| when.duration_since(std::time::UNIX_EPOCH).ok())
            .is_some_and(|age| age.as_secs() < 1_577_836_800);
        if !shipped {
            continue;
        }
        let Ok(tag) = TagFile::read(path) else { continue };
        looked += 1;
        let Some(groups) = tag
            .root()
            .field_path("tag resource groups")
            .and_then(|field| field.as_block())
        else {
            continue;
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
                // Sections laid end to end in the order `data sizes` gives;
                // the first two are the codec streams.
                let sizes: Vec<i64> = element
                    .field("data sizes")
                    .and_then(|field| field.as_struct())
                    .map(|sizes| {
                        sizes
                            .field_names()
                            .filter_map(|name| sizes.read_int_any(name))
                            .map(|value| value as i64)
                            .collect()
                    })
                    .unwrap_or_default();
                let mut at = 0usize;
                for section in 0..2usize {
                    let size = sizes.get(section).copied().unwrap_or(0).max(0) as usize;
                    let start = at;
                    at += size;
                    if size == 0 {
                        continue;
                    }
                    let Some(stream) = blob.get(start..start + size) else { continue };
                    let byte = stream[0];
                    *codecs.entry(byte).or_default() += 1;
                    if (byte == 9 || byte == 10) && curve_example.is_none() {
                        curve_example = Some((
                            format!(
                                "{} group {index} member {member}",
                                path.file_name().unwrap_or_default().to_string_lossy(),
                            ),
                            stream[..size.min(48)].to_vec(),
                        ));
                    }
                }
            }
        }
    }
    eprintln!("{looked} kit graph(s); codec byte -> stream count:");
    for (byte, count) in &codecs {
        eprintln!("   {byte:>3}: {count}");
    }
    if let Some((who, head)) = &curve_example {
        eprintln!("   a curve stream at {who}:");
        eprintln!("      {head:?}");
    } else {
        eprintln!("   none of the {looked} kit graph(s) sampled uses a curve codec");
    }
}

/// The shape of `uncompressed_data`, section 7, across the build.
///
/// It is not the flat word array it was being swapped as: it opens with
/// four single bytes and ends with a run of single bytes, and only the
/// middle is words. The question is where the middle stops, and one sample
/// cannot answer it -- so count the first `LIMIT` runs in cache order (400
/// by default, `LIMIT=0` for every one) and see whether the four opening
/// bytes predict the size.
fn scratch_uncompressed_data_shape() {
    let Some(cache) = reach_x360_cache() else { return };
    let group = u32::from_be_bytes(*b"jmad");
    let limit = std::env::var("LIMIT")
        .ok()
        .and_then(|raw| raw.parse::<usize>().ok())
        .map_or(400, |limit| if limit == 0 { usize::MAX } else { limit });
    let mut seen = 0usize;
    let mut fits_times_eight = 0usize;
    let mut rows: Vec<(usize, [u8; 4])> = Vec::new();
    for entry in cache.iter_tags().filter(|entry| entry.group_tag == group) {
        if seen >= limit {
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
            let Some(members) = blam_tags::animation::resource::read_members(state, primary)
            else {
                continue;
            };
            for member in &members {
                let mut at = 0usize;
                for section in 0..17usize {
                    let size = member.data_sizes[section].max(0) as usize;
                    let start = at;
                    at += size;
                    if section != 7 || size == 0 {
                        continue;
                    }
                    let Some(bytes) = member.animation_data.get(start..start + size) else {
                        continue;
                    };
                    if bytes.len() < 4 {
                        continue;
                    }
                    seen += 1;
                    let head = [bytes[0], bytes[1], bytes[2], bytes[3]];
                    // The guess from one sample: the section ends with
                    // `head[2] * 8` single bytes.
                    if 4 + (head[2] as usize) * 8 <= size {
                        fits_times_eight += 1;
                    }
                    if rows.len() < 14 {
                        rows.push((size, head));
                    }
                }
            }
        }
    }
    eprintln!("{seen} section-7 run(s) (the first in cache order, up to {limit}); {fits_times_eight} where 4 + head[2]*8 fits");
    for (size, head) in &rows {
        let tail = (head[2] as usize) * 8;
        eprintln!(
            "   size {size:>5}  head {head:?}  head[2]*8 = {tail}  middle would be {}",
            size.saturating_sub(4 + tail),
        );
    }
}

/// How many graphs in the build describe an animation and keep no data.
///
/// Decides what to do about them. Rare enough and refusing those graphs
/// costs almost nothing and is provably safe; common enough and refusing
/// throws away most of the corpus, and an emptied member -- a shape no
/// shipped kit graph has -- is the lesser risk.
fn scratch_animations_without_data() {
    let Some(cache) = reach_x360_cache() else { return };
    let group = u32::from_be_bytes(*b"jmad");
    let (mut graphs, mut affected, mut members, mut absent) = (0usize, 0usize, 0usize, 0usize);
    let mut names: Vec<String> = Vec::new();
    for entry in cache.iter_tags().filter(|entry| entry.group_tag == group) {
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
        graphs += 1;
        let mut hit = false;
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
            let Some(held) = blam_tags::animation::resource::read_members(state, primary) else {
                continue;
            };
            for member in &held {
                members += 1;
                let declared: i64 = member.data_sizes.iter().map(|s| *s as i64).sum();
                if member.animation_data.is_empty() && declared > 0 {
                    absent += 1;
                    hit = true;
                }
            }
        }
        if hit {
            affected += 1;
            if names.len() < 10 {
                names.push(entry.name.clone());
            }
        }
    }
    eprintln!(
        "{graphs} readable graph(s), {members} member(s): {affected} graph(s) and \
         {absent} member(s) have no data"
    );
    for name in &names {
        eprintln!("   {name}");
    }
}

/// Bitmaps by texture type: what converts, and what matches the kit.
///
/// The build-wide numbers are an average over a corpus that is nine parts
/// plain 2D texture, so a type that is wholly broken barely moves them.
/// Split by type instead: cube maps and arrays are their own shapes, with
/// their own face and layer ordering, and either could be failing while
/// every headline number looks healthy.
fn scratch_bitmap_types() {
    const NL: &str = "
     ";
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK", "HREK"))
    else { return };
    let definitions = locate_definitions_root();
    let Ok(groups) = GameTagIndex::load(&definitions, "haloreach_mcc") else { return };
    let templates = NativeTemplateIndex::build(&reach, &groups);
    let cutoff =
        std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_577_836_800);
    let limit: usize = std::env::var("LIMIT")
        .ok()
        .and_then(|raw| raw.parse().ok())
        .unwrap_or(600);

    // type -> (seen, converted, comparable, exact, every byte within 4)
    let mut tally: std::collections::BTreeMap<String, [usize; 5]> = Default::default();
    let mut refusals: std::collections::BTreeMap<String, Vec<String>> = Default::default();
    let mut deltas: std::collections::BTreeMap<&str, usize> = Default::default();
    let mut looked = 0usize;
    for entry in cache.iter_tags().filter(|e| e.group_tag == u32::from_be_bytes(*b"bitm")) {
        if looked >= limit {
            break;
        }
        if cache.resolve_tag_block(entry).is_none() {
            continue;
        }
        let Ok(source) = cache.read_tag(entry) else { continue };
        looked += 1;
        // The 360 mirror is where a converted tag's images are described
        // from, so it is the side that knows the type.
        let kind = bitmap_texture_type(&source);
        let slot = tally.entry(kind.clone()).or_insert([0; 5]);
        slot[0] += 1;
        let draft = match analyze(
            &source, "haloreach_mcc", "haloreach_mcc", &definitions, Some(&templates),
            &ConversionOptions::default(),
        ) {
            Ok(draft) => {
                slot[1] += 1;
                draft
            }
            Err(why) => {
                let list = refusals.entry(kind).or_default();
                if list.len() < 3 {
                    list.push(format!("{}: {}", entry.name, why.chars().take(150).collect::<String>()));
                }
                continue;
            }
        };
        // Against the kit's own copy, where there is an untouched one.
        let twin = reach.join(format!("{}.bitmap", entry.name.replace(char::from(92), "/")));
        let Ok(meta) = std::fs::metadata(&twin) else { continue };
        if meta.modified().map(|when| when >= cutoff).unwrap_or(true) {
            continue;
        }
        let Ok(stock) = TagFile::read(&twin) else { continue };
        let ours = tag_pixel_bytes(&draft.tag);
        let theirs = tag_pixel_bytes(&stock);
        if ours.is_empty() || theirs.is_empty() {
            continue;
        }
        let slot = tally.entry(kind.clone()).or_insert([0; 5]);
        slot[2] += 1;
        if ours == theirs {
            slot[3] += 1;
        } else {
            // A blob missing mips, faces or layers can match the other's
            // prefix exactly; a length mismatch is the worst kind of
            // difference, not "within 4".
            let worst = if ours.len() == theirs.len() {
                ours.iter().zip(theirs.iter()).map(|(a, b)| a.abs_diff(*b)).max().unwrap_or(0)
            } else {
                u8::MAX
            };
            *deltas.entry(match worst {
                0 => "0",
                1..=4 => "1-4",
                5..=16 => "5-16",
                17..=64 => "17-64",
                65..=200 => "65-200",
                _ => "201-255",
            })
            .or_insert(0usize) += 1;
            if worst <= 4 {
                slot[4] += 1;
            } else if refusals.entry(format!("{kind} (differs)")).or_default().len() < 3 {
                let at = ours
                    .iter()
                    .zip(theirs.iter())
                    .position(|(a, b)| a != b)
                    .unwrap_or(ours.len().min(theirs.len()));
                refusals.entry(format!("{kind} (differs)")).or_default().push(format!(
                    "{}: {:?}, {} of {} shared byte(s) differ (lengths {} vs {}), worst by {}, first at {}{}   ours {:?}{}   kit  {:?}",
                    entry.name,
                    bitmap_image_shape(&draft.tag),
                    ours.iter().zip(theirs.iter()).filter(|(a, b)| a != b).count(),
                    ours.len().min(theirs.len()),
                    ours.len(),
                    theirs.len(),
                    worst,
                    at,
                    NL,
                    &ours[at..(at + 16).min(ours.len())],
                    NL,
                    &theirs[at..(at + 16).min(theirs.len())],
                ));
            }
        }
    }
    eprintln!("{looked} bitmap(s) read");
    eprintln!("   type                     seen  converted  comparable  exact  within 4");
    for (kind, [seen, converted, comparable, exact, near]) in &tally {
        eprintln!(
            "   {kind:<22} {seen:>6} {converted:>10} {comparable:>11} {exact:>6} {near:>9}"
        );
    }
    eprintln!("   worst-delta buckets among the differing: {deltas:?}");
    for (kind, examples) in &refusals {
        eprintln!("   {kind}:");
        for example in examples {
            eprintln!("      {example}");
        }
    }
}

/// Which pixel formats each side actually uses.
///
/// A converted bitmap keeps whatever format the 360 stored, and the engine
/// has to be able to sample it. Where the kit ships none of a format, the
/// engine has never been asked to, and a tag that hands it one renders
/// wrong rather than refusing -- which is what an artifact is.
///
/// So: count the formats the kit ships against the formats the build has,
/// and the ones with a build column and no kit column are the ones that
/// need transcoding on the way over.
fn scratch_pixel_format_histogram() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK", "HREK"))
    else { return };
    let cutoff =
        std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_577_836_800);
    let limit: usize = std::env::var("LIMIT")
        .ok()
        .and_then(|raw| raw.parse().ok())
        .unwrap_or(3000);

    let mut kit: std::collections::BTreeMap<String, usize> = Default::default();
    let mut files = Vec::new();
    collect_files(&reach, &mut files);
    let mut looked = 0usize;
    for path in &files {
        if looked >= limit {
            break;
        }
        if path.extension().and_then(|e| e.to_str()) != Some("bitmap") {
            continue;
        }
        let Ok(meta) = std::fs::metadata(path) else { continue };
        if meta.modified().map(|when| when >= cutoff).unwrap_or(true) {
            continue;
        }
        let Ok(tag) = TagFile::read(path) else { continue };
        looked += 1;
        let Some(block) = tag.root().field("bitmaps").and_then(|f| f.as_block()) else {
            continue;
        };
        for index in 0..block.len() {
            if let Some(format) = block
                .element(index)
                .and_then(|image| image.read_enum_name("format"))
            {
                *kit.entry(format).or_default() += 1;
            }
        }
    }

    let definitions = locate_definitions_root();
    let Ok(groups) = GameTagIndex::load(&definitions, "haloreach_mcc") else { return };
    let templates = NativeTemplateIndex::build(&reach, &groups);
    let mut build: std::collections::BTreeMap<String, usize> = Default::default();
    let mut seen = 0usize;
    let mut refused = 0usize;
    for entry in cache.iter_tags().filter(|e| e.group_tag == u32::from_be_bytes(*b"bitm")) {
        if seen >= limit {
            break;
        }
        if cache.resolve_tag_block(entry).is_none() {
            continue;
        }
        let Ok(tag) = cache.read_tag(entry) else { continue };
        seen += 1;
        // What we would write, not what the build holds: several of
        // the 360 formats are already transcoded on the way, and the
        // question is which are not.
        let Ok(draft) = analyze(
            &tag, "haloreach_mcc", "haloreach_mcc", &definitions, Some(&templates),
            &ConversionOptions::default(),
        ) else {
            refused += 1;
            continue;
        };
        let Some(block) = draft.tag.root().field("bitmaps").and_then(|f| f.as_block())
        else { continue };
        for index in 0..block.len() {
            if let Some(format) = block
                .element(index)
                .and_then(|image| image.read_enum_name("format"))
            {
                *build.entry(format).or_default() += 1;
            }
        }
    }

    let mut names: std::collections::BTreeSet<&String> = Default::default();
    names.extend(kit.keys());
    names.extend(build.keys());
    eprintln!("{looked} shipped kit bitmap(s) sampled, {seen} build bitmap(s), {refused} of them refused");
    eprintln!("   format                    kit  converted");
    for name in names {
        let (k, b) = (
            kit.get(name).copied().unwrap_or(0),
            build.get(name).copied().unwrap_or(0),
        );
        let flag = if k == 0 && b > 0 { "  <== none in the kit sample" } else { "" };
        eprintln!("   {name:<22} {k:>7} {b:>9}{flag}");
    }
}

/// Every shader-family group: what converts, and what matches the kit.
///
/// "Artifacts from imported shaders" could be any of a dozen groups -- the
/// render methods themselves, the templates they point at, the compiled
/// pixel and vertex shaders, the global shader tables. Which one is wrong
/// is not guessable, so this asks all of them the same two questions:
/// does it convert, and is it the kit's own tag afterwards.
fn scratch_shader_survey() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK", "HREK"))
    else { return };
    let definitions = locate_definitions_root();
    let Ok(groups) = GameTagIndex::load(&definitions, "haloreach_mcc") else { return };
    let templates = NativeTemplateIndex::build(&reach, &groups);
    let cutoff =
        std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_577_836_800);
    let per_group: usize = std::env::var("PER_GROUP")
        .ok()
        .and_then(|raw| raw.parse().ok())
        .unwrap_or(12);

    // group -> (seen, converted, comparable, identical, worst field count)
    let mut tally: std::collections::BTreeMap<String, [usize; 5]> = Default::default();
    let mut notes: std::collections::BTreeMap<String, Vec<String>> = Default::default();
    let mut counted: std::collections::BTreeMap<String, usize> = Default::default();

    for entry in cache.iter_tags() {
        let Some(group_name) = groups.by_tag.get(&entry.group_tag) else { continue };
        // The render methods, what they point at, and what those compile to.
        // `_shaders` takes in the global tables, `global_cache_file_pixel_shaders` among them.
        let is_shader = group_name.starts_with("render_method")
            || group_name.starts_with("shader")
            || group_name.ends_with("_shader")
            || group_name.ends_with("_shaders");
        if !is_shader {
            continue;
        }
        if counted.get(group_name.as_str()).is_some_and(|seen| *seen >= per_group) {
            continue;
        }
        // Charged to the quota only once readable, so a group whose first
        // entries the build never paged in is still sampled.
        if cache.resolve_tag_block(entry).is_none() {
            continue;
        }
        let Ok(source) = cache.read_tag(entry) else { continue };
        *counted.entry(group_name.to_owned()).or_insert(0) += 1;
        let slot = tally.entry(group_name.to_owned()).or_insert([0; 5]);
        slot[0] += 1;
        let draft = match analyze(
            &source, "haloreach_mcc", "haloreach_mcc", &definitions, Some(&templates),
            &ConversionOptions::default(),
        ) {
            Ok(draft) => {
                slot[1] += 1;
                draft
            }
            Err(why) => {
                let list = notes.entry(format!("{group_name} refused")).or_default();
                if list.len() < 2 {
                    list.push(format!(
                        "{}: {}",
                        entry.name,
                        why.chars().take(160).collect::<String>(),
                    ));
                }
                continue;
            }
        };
        let twin = reach.join(format!(
            "{}.{group_name}",
            entry.name.replace(char::from(92), "/"),
        ));
        let Ok(meta) = std::fs::metadata(&twin) else { continue };
        if meta.modified().map(|when| when >= cutoff).unwrap_or(true) {
            continue;
        }
        let Ok(stock) = TagFile::read(&twin) else { continue };
        let slot = tally.entry(group_name.to_owned()).or_insert([0; 5]);
        slot[2] += 1;
        let mut differences = Vec::new();
        diff_structs("", &draft.tag.root(), &stock.root(), &mut differences, 0);
        if differences.is_empty() {
            slot[3] += 1;
        } else {
            slot[4] = slot[4].max(differences.len());
            let list = notes.entry(format!("{group_name} differs")).or_default();
            if list.len() < 3 {
                list.push(format!(
                    "{}: {} field(s), e.g. {}",
                    entry.name,
                    differences.len(),
                    differences
                        .iter()
                        .take(2)
                        .map(|d| d.chars().take(110).collect::<String>())
                        .collect::<Vec<_>>()
                        .join(" | "),
                ));
            }
        }
    }
    eprintln!("   group                          seen  converted  comparable  identical  worst");
    for (group, [seen, converted, comparable, identical, worst]) in &tally {
        eprintln!(
            "   {group:<28} {seen:>6} {converted:>10} {comparable:>11} {identical:>10} {worst:>6}"
        );
    }
    for (what, examples) in &notes {
        eprintln!("   {what}:");
        for example in examples {
            eprintln!("      {example}");
        }
    }
}

/// Why one animation graph's resources do not come across.
///
/// Prints both sides of the question the carry pass asks: how many resource
/// groups the source has and what each one holds, and how many the template
/// the target was built from has. The pass returns silently when those two
/// disagree in the wrong way, which reads as the generic "could not be
/// translated" refusal and says nothing about which side was short.
fn scratch_jmad_resource_shape() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK", "HREK"))
    else { return };
    let definitions = locate_definitions_root();
    let groups_index = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&reach, &groups_index);
    let want = std::env::var("WHY_NAME").unwrap_or_default();
    let group = u32::from_be_bytes(*b"jmad");
    for entry in cache.iter_tags().filter(|e| e.group_tag == group) {
        if !entry.name.contains(&want) { continue }
        let Ok(source) = cache.read_tag(entry) else {
            eprintln!("{}: unreadable", entry.name);
            continue;
        };
        eprintln!("{}", entry.name);
        let root = source.root();
        match root.field_path("tag resource groups").and_then(|f| f.as_block()) {
            None => eprintln!("   source has no 'tag resource groups' field"),
            Some(block) => {
                eprintln!("   source groups: {}", block.len());
                for i in 0..block.len() {
                    let resource = block
                        .element(i)
                        .and_then(|g| g.field("tag_resource"))
                        .and_then(|f| f.as_resource());
                    let Some(resource) = resource else {
                        eprintln!("      [{i}] no tag_resource field");
                        continue;
                    };
                    let state = resource.xsync_state();
                    let primary = resource.exploded_payload().unwrap_or(&[]);
                    let members = state.as_ref().and_then(|s| {
                        blam_tags::animation::resource::read_members(s, primary)
                    });
                    let detail = members.as_ref().map(|members| {
                        members
                            .iter()
                            .enumerate()
                            .map(|(m, member)| {
                                let declared: i64 =
                                    member.data_sizes.iter().map(|s| *s as i64).sum();
                                format!(
                                    "{m}:{}/{declared}{}",
                                    member.animation_data.len(),
                                    if declared > 0 && member.animation_data.is_empty() {
                                        " EMPTY"
                                    } else {
                                        ""
                                    },
                                )
                            })
                            .collect::<Vec<_>>()
                            .join(" ")
                    });
                    eprintln!(
                        "      [{i}] xsync {} primary {} bytes, members {:?}",
                        state.is_some(),
                        primary.len(),
                        members.as_ref().map(|m| m.len()),
                    );
                    if let Some(detail) = detail {
                        eprintln!("           blob/declared -> {detail}");
                    }
                }
            }
        }
        match analyze(
            &source, "haloreach_mcc", "haloreach_mcc", &definitions, Some(&templates),
            &ConversionOptions::default(),
        ) {
            Ok(draft) => {
                let target_groups = draft
                    .tag
                    .root()
                    .field_path("tag resource groups")
                    .and_then(|f| f.as_block())
                    .map(|b| b.len());
                eprintln!("   target groups: {target_groups:?}");
                eprintln!(
                    "   template: {:?}",
                    draft.native_layout_template.as_ref().map(|p| p.display().to_string()),
                );
                for issue in &draft.report.issues {
                    eprintln!("   issue: {} -- {}", issue.path, issue.message);
                }
            }
            Err(why) => eprintln!("   refused: {why}"),
        }
    }
}

/// Why one named tag will not read out of the build.
fn scratch_why_not_readable() {
    let Some(cache) = reach_x360_cache() else { return };
    let want = std::env::var("WHY_NAME").unwrap_or_default();
    let group_name = std::env::var("WHY_GROUP").unwrap_or_else(|_| "Lbsp".to_owned());
    let mut gb = [b' '; 4];
    for (i, c) in group_name.bytes().take(4).enumerate() { gb[i] = c; }
    let group = u32::from_be_bytes(gb);
    for entry in cache.iter_tags().filter(|e| e.group_tag == group) {
        if !entry.name.contains(&want) { continue }
        let tag_block = cache.resolve_tag_block(entry);
        let cache_block = cache.resolve_cache_block(entry);
        let verdict = match cache.read_tag(entry) {
            Ok(tag) => format!("reads, {} field(s) at the root", tag.root().fields().count()),
            Err(error) => format!("{error}"),
        };
        eprintln!(
            "{}\n   tag block {:?}, cache block {:?}\n   {verdict}",
            entry.name,
            tag_block.map(|b| (b.file_index, b.size)),
            cache_block.map(|b| (b.file_index, b.size)),
        );
    }
}

fn scratch_bsp_block_counts() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK", "HREK"))
    else {
        return;
    };
    let definitions = locate_definitions_root();
    let groups = GameTagIndex::load(&definitions, "haloreach_mcc").unwrap();
    let templates = NativeTemplateIndex::build(&reach, &groups);
    let name = r"levels\multi\archive\70_boneyard_v2\70_boneyard_v2_000";
    let Ok(source) = cache.read_tag_by_name(u32::from_be_bytes(*b"sbsp"), name) else { return };
    let Ok(draft) = analyze(
        &source, "haloreach_mcc", "haloreach_mcc", &definitions, Some(&templates),
        &ConversionOptions::default(),
    ) else {
        eprintln!("refused");
        return;
    };
    let mut before: Vec<(String, usize)> = Vec::new();
    let mut after: Vec<(String, usize)> = Vec::new();
    top_block_counts(source.root(), &mut before);
    top_block_counts(draft.tag.root(), &mut after);
    let after_map: HashMap<String, usize> = after.iter().cloned().collect();
    eprintln!("block\tsource\tconverted");
    for (name, count) in &before {
        let now = after_map.get(name).copied().unwrap_or(0);
        if *count != now {
            eprintln!("DIFF\t{name}\t{count}\t{now}");
        }
    }
    for (name, count) in &after {
        if !before.iter().any(|(n, _)| n == name) && *count > 0 {
            eprintln!("ONLY-IN-CONVERTED\t{name}\t{count}");
        }
    }
    eprintln!("(top-level blocks compared: {})", before.len());
}

fn scratch_mesh_coverage() {
    let (Some(cache), Some(reach)) = (reach_x360_cache(), kit_tags("BLAM_TEST_HREK", "HREK"))
    else {
        return;
    };
    {
        let (label, tag) = ("SOURCE-BSP", cache.read_tag_by_name(
            u32::from_be_bytes(*b"sbsp"),
            r"levels\multi\archive\70_boneyard_v2\70_boneyard_v2_000",
        ).ok());
        if let Some(tag) = tag {
            coverage(label, &tag);
        }
    }
    // A stock kit BSP and a stock render model, as the shape of "complete".
    for extension in ["scenario_structure_bsp", "render_model"] {
        if let Some(path) = walk_files(&reach)
            .into_iter()
            .filter(|p| p.extension().and_then(|e| e.to_str()) == Some(extension))
            .find(|p| !p.to_string_lossy().contains("cex_"))
            && let Ok(tag) = TagFile::read(&path)
        {
            coverage(&format!("STOCK-{extension}"), &tag);
        }
    }
    // And the source render model straight from the cache (not
    // converted), since models render too.
    if let Ok(model) = cache.read_tag_by_name(
        u32::from_be_bytes(*b"mode"),
        r"objects\characters\elite\elite",
    ) {
        coverage("SOURCE-MODEL", &model);
    }
}

fn scratch_hydration_effect() {
    let Some(cache) = reach_x360_cache() else { return };
    let name = r"levels\multi\archive\70_boneyard_v2\70_boneyard_v2_000";
    let group = u32::from_be_bytes(*b"sbsp");
    let Some(entry) = cache.find_tag(group, name) else { return };

    // Unhydrated: the tag exactly as the build wrote it.
    let Ok(bytes) = cache.read_tag_bytes(entry) else { return };
    let Ok(raw) = TagFile::read_from_bytes(&bytes) else { return };
    vertex_summary("UNHYDRATED", &raw);

    // Hydrated: what `read_tag` hands every consumer.
    let Ok(hydrated) = cache.read_tag(entry) else { return };
    vertex_summary("HYDRATED  ", &hydrated);
}

/// Every probe, by the subcommand that runs it.
const PROBES: &[(&str, fn())] = &[
    ("bsp_geometry", scratch_bsp_geometry),
    ("diff_against_kit", scratch_diff_against_kit),
    ("shared_bsp_names", scratch_shared_bsp_names),
    ("kit_geometry_conventions", scratch_kit_geometry_conventions),
    ("bitmap_failures", scratch_bitmap_failures),
    ("bitmaps_block_missing", scratch_bitmaps_block_missing),
    ("bulk_diff_against_kit", scratch_bulk_diff_against_kit),
    ("pixel_fidelity", scratch_pixel_fidelity),
    ("mip_chain_agrees", scratch_mip_chain_agrees),
    ("cube_face_stride", scratch_cube_face_stride),
    ("lbsp_blocks", scratch_lbsp_blocks),
    ("lbsp_convert", scratch_lbsp_convert),
    ("group_failures", scratch_group_failures),
    ("animation_sections", scratch_animation_sections),
    ("animation_swap_check", scratch_animation_swap_check),
    ("animation_pose_compare", scratch_animation_pose_compare),
    ("animation_value_sanity", scratch_animation_value_sanity),
    ("jmad_round_trip", scratch_jmad_round_trip),
    ("probe_list", scratch_probe_list),
    ("jmad_template_layouts", scratch_jmad_template_layouts),
    ("jmad_checksums", scratch_jmad_checksums),
    ("bsp_index_compare", scratch_bsp_index_compare),
    ("inspect_kit_bsp", scratch_inspect_kit_bsp),
    ("bsp_resource_interface", scratch_bsp_resource_interface),
    ("folder_bsps", scratch_folder_bsps),
    ("bsp_load_metadata", scratch_bsp_load_metadata),
    ("bsp_cache_file_resources", scratch_bsp_cache_file_resources),
    ("kit_references", scratch_kit_references),
    ("levels_with_lightmaps", scratch_levels_with_lightmaps),
    ("vertex_buffer_indices", scratch_vertex_buffer_indices),
    ("every_buffer_index", scratch_every_buffer_index),
    ("scan_vertex_buffer_indices", scratch_scan_vertex_buffer_indices),
    ("compiled_buffer_fields", scratch_compiled_buffer_fields),
    ("kit_jmad_resource_blocks", scratch_kit_jmad_resource_blocks),
    ("kit_jmad_empty_members", scratch_kit_jmad_empty_members),
    ("convert_one", scratch_convert_one),
    ("why_no_geometry", scratch_why_no_geometry),
    ("vertex_strides", scratch_vertex_strides),
    ("skinned_compressed_sweep", scratch_skinned_compressed_sweep),
    ("kit_animation_codecs", scratch_kit_animation_codecs),
    ("uncompressed_data_shape", scratch_uncompressed_data_shape),
    ("animations_without_data", scratch_animations_without_data),
    ("bitmap_types", scratch_bitmap_types),
    ("pixel_format_histogram", scratch_pixel_format_histogram),
    ("shader_survey", scratch_shader_survey),
    ("jmad_resource_shape", scratch_jmad_resource_shape),
    ("why_not_readable", scratch_why_not_readable),
    ("bsp_block_counts", scratch_bsp_block_counts),
    ("mesh_coverage", scratch_mesh_coverage),
    ("hydration_effect", scratch_hydration_effect),
];

fn main() {
    let wanted = std::env::args().nth(1);
    match wanted.as_deref().and_then(|name| PROBES.iter().find(|(probe, _)| *probe == name)) {
        Some((_, run)) => run(),
        None => {
            if let Some(name) = wanted {
                eprintln!("no probe named {name}");
            }
            eprintln!("usage: reach_x360_probe <probe>; probes:");
            for (name, _) in PROBES {
                eprintln!("  {name}");
            }
            std::process::exit(2);
        }
    }
}
