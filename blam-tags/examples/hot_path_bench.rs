//! Timings of the engine paths audit rows asked to measure before changing:
//! a benchmark in the `tag_memory_bench` shape, one mode per question. Each
//! prints the best of a few timed runs and the size of the input; nothing is
//! asserted about a time.
//!
//!   cargo run --release -p blam-tags --example hot_path_bench -- <mode> <path> [extra]
//!
//! | mode | path | question |
//! |---|---|---|
//! | `jms-render` | a `.jms`, or a kit root [definitions game, default `haloreach_mcc`] | `render_model_from_jms` on the largest source (E04b-27) |
//! | `bitmap-x360` | a monolithic 360 tags build (+ tag name), a bitmap tag, or a kit root | `Bitmap::new` against `image(0)` (E06-18) |
//! | `element-labels` | a `.scenario`, or an H3 kit root | `ElementLabels` over every element of a large scenario (E09-07) |
//! | `h5-patch` | an extracted Halo 5 tag [definitions dir] | Halo 5 parse and patch (E01b-20); needs `--features halo5` |
//!
//! A kit root picks the input itself: the largest source JMS among the
//! render models' import info (Reach's carry GR2, not JMS, so pass H3EK and
//! `halo3_mcc` there), the largest cube map among the kit's bitmaps,
//! the scenario with the most squads. A mode that finds nothing to measure
//! prints `skipped:` and exits non-zero, so a run that measured nothing cannot
//! pass for one that did.

#[path = "../tests/common/mod.rs"]
mod common;

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use blam_tags::tag_files::tag_groups::{TagBlock, TagStruct};
use blam_tags::element_label::ElementLabels;
use blam_tags::jms::JmsFile;
use blam_tags::render_import::{render_model_from_jms, RenderOptions};
use blam_tags::{Bitmap, TagFile};

/// Timed runs per operation; the fastest is reported, so a cold first run or
/// a scheduler hiccup does not count against the operation.
const RUNS: usize = 3;

fn best<T>(mut operation: impl FnMut() -> T) -> (Duration, T) {
    let mut fastest = Duration::MAX;
    let mut last = None;
    for _ in 0..RUNS {
        let start = Instant::now();
        let value = operation();
        fastest = fastest.min(start.elapsed());
        last = Some(value);
    }
    (fastest, last.expect("RUNS is not zero"))
}

fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

fn skip(why: &str) -> ! {
    println!("skipped: {why}");
    std::process::exit(1);
}

fn is_kit_root(path: &Path) -> bool {
    path.join("tags").is_dir()
}

/// The `limit` largest files under `root` ending in `.ext`, largest first.
fn largest_files(root: &Path, ext: &str, limit: usize) -> Vec<PathBuf> {
    let mut files: Vec<(u64, PathBuf)> = common::walk(root, ext)
        .into_iter()
        .map(|path| (std::fs::metadata(&path).map_or(0, |m| m.len()), path))
        .collect();
    files.sort_by_key(|file| std::cmp::Reverse(file.0));
    files.into_iter().take(limit).map(|(_, path)| path).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (Some(mode), Some(path)) = (args.first(), args.get(1)) else {
        eprintln!("usage: hot_path_bench <jms-render|bitmap-x360|element-labels|h5-patch> <path> [extra]");
        std::process::exit(2);
    };
    let path = PathBuf::from(path);
    let extra = args.get(2).map(String::as_str);
    match mode.as_str() {
        "jms-render" => jms_render(&path, extra.unwrap_or("haloreach_mcc")),
        "bitmap-x360" => bitmap_x360(&path, extra),
        "element-labels" => element_labels(&path),
        "h5-patch" => h5_patch(&path, extra),
        other => {
            eprintln!("no mode named {other}");
            std::process::exit(2);
        }
    }
}

// ---- jms-render (E04b-27) ------------------------------------------------

/// How many of the kit's largest render_model tags are searched for the
/// largest source JMS. A tag's file size follows its geometry, so the largest
/// source is among the largest tags.
const RENDER_MODEL_CANDIDATES: usize = 60;

fn jms_render(path: &Path, game: &str) {
    let (name, text) = if is_kit_root(path) {
        largest_source_jms(path).unwrap_or_else(|| skip("no render_model in the kit carries a source JMS"))
    } else {
        let text = std::fs::read_to_string(path).unwrap_or_else(|e| skip(&format!("{}: {e}", path.display())));
        (path.display().to_string(), text)
    };
    let schema = common::definitions(game).join("render_model.json");
    if !schema.is_file() {
        skip(&format!("no schema at {}", schema.display()));
    }
    let (parse, parsed) = best(|| JmsFile::parse(&text));
    let (jms, _) = parsed.unwrap_or_else(|e| skip(&format!("{name}: {e:?}")));
    // PRT is its own pass with its own cost; this measures the build.
    let opts = RenderOptions { prt_samples: None, ..RenderOptions::default() };
    let (build, built) = best(|| render_model_from_jms(&jms, &schema, &opts));
    let (_, report) = built.unwrap_or_else(|e| skip(&format!("{name}: {e:?}")));
    println!("| source | vertices | triangles | nodes | text MiB | parse ms | render_model_from_jms ms | welded vertices |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");
    println!(
        "| {name} | {} | {} | {} | {:.1} | {:.1} | {:.1} | {} |",
        jms.vertices.len(),
        jms.triangles.len(),
        jms.nodes.len(),
        text.len() as f64 / (1024.0 * 1024.0),
        ms(parse),
        ms(build),
        report.welded_vertices,
    );
}

/// The largest source JMS file (by triangles) among the kit's largest
/// render_model tags' import info, with the tag and file it came from. A
/// Reach model is imported from a folder of JMS files (one per permutation),
/// and `render_model_from_jms` builds from one, so each file is a candidate.
fn largest_source_jms(kit: &Path) -> Option<(String, String)> {
    let mut found: Option<(usize, String, String)> = None;
    let (mut read, mut with_info, mut sources) = (0usize, 0usize, 0usize);
    let mut extensions = std::collections::BTreeMap::<String, usize>::new();
    for tag_path in largest_files(&kit.join("tags"), "render_model", RENDER_MODEL_CANDIDATES) {
        let Ok(tag) = TagFile::read(&tag_path) else { continue };
        read += 1;
        let Some(info) = tag.import_info() else { continue };
        let Some(files) = blam_tags::tag_files::tag_import_definitions::files(&info) else { continue };
        with_info += 1;
        for file in &files {
            let extension = file.path.rsplit_once('.').map_or("", |(_, e)| e).to_ascii_lowercase();
            *extensions.entry(extension).or_default() += 1;
        }
        for file in files.iter().filter(|file| file.path.to_ascii_lowercase().ends_with(".jms")) {
            let Ok(bytes) = file.decompress() else { continue };
            let Ok(text) = String::from_utf8(bytes) else { continue };
            let Ok((parsed, _)) = JmsFile::parse(&text) else { continue };
            sources += 1;
            let triangles = parsed.triangles.len();
            if found.as_ref().is_none_or(|(most, ..)| triangles > *most) {
                let tag_name = tag_path.strip_prefix(kit).unwrap_or(&tag_path).display().to_string();
                found = Some((triangles, format!("{tag_name}: {}", file.path), text));
            }
        }
    }
    eprintln!("searched {read} render_model tags: {with_info} with import info, {sources} source JMS files parsed; import files by extension: {extensions:?}");
    found.map(|(_, name, text)| (name, text))
}

// ---- bitmap-x360 (E06-18) ------------------------------------------------

/// How many of the kit's largest bitmap tags are searched for a cube map.
const BITMAP_CANDIDATES: usize = 200;

fn bitmap_x360(path: &Path, tag_name: Option<&str>) {
    let (name, tag) = if path.join("blob_index.dat").is_file() {
        let Some(tag_name) = tag_name else { skip("a monolithic build needs a bitmap tag name") };
        let cache = blam_tags::monolithic::MonolithicCache::open(path)
            .unwrap_or_else(|e| skip(&format!("{}: {e}", path.display())));
        let tag = cache
            .read_tag_by_name(u32::from_be_bytes(*b"bitm"), tag_name)
            .unwrap_or_else(|e| skip(&format!("{tag_name}: {e}")));
        (tag_name.to_owned(), tag)
    } else if is_kit_root(path) {
        largest_cube_map(path).unwrap_or_else(|| skip("no cube map among the kit's largest bitmaps"))
    } else {
        let tag = TagFile::read(path).unwrap_or_else(|e| skip(&format!("{}: {e}", path.display())));
        (path.display().to_string(), tag)
    };
    let x360 = tag.root().field_path("xenon bitmaps").and_then(|f| f.as_block()).is_some_and(|b| !b.is_empty())
        && tag.root().field_path("processed pixel data").and_then(|f| f.as_data()).is_none_or(<[u8]>::is_empty);
    let (new, bitmap) = best(|| Bitmap::new(&tag));
    let bitmap = bitmap.unwrap_or_else(|e| skip(&format!("{name}: {e:?}")));
    let Some(first) = bitmap.image(0) else { skip(&format!("{name}: no images")) };
    // What a caller wanting the first image does after `Bitmap::new`: the
    // by-name metadata reads, then the pixels.
    let (image0, _) = best(|| {
        let image = bitmap.image(0).expect("image 0 exists");
        let bytes = image.pixel_bytes().map_or(0, <[u8]>::len);
        (image.width(), image.height(), image.format_name(), image.type_name(), image.mipmap_levels(), bytes)
    });
    // `cube_face_chains`-style reads: width, height and format per level per face.
    let levels = first.mipmap_levels().max(1);
    let faces = first.layer_count().max(1);
    let (lookups, _) = best(|| {
        let mut total = 0u64;
        for _ in 0..faces {
            for _ in 0..levels {
                total += u64::from(first.width()) + u64::from(first.height());
                total += first.format().map_or(0, |_| 1);
            }
        }
        total
    });
    println!("| bitmap | 360 surfaces | images | image 0 | Bitmap::new ms | image(0)+pixels ms | {faces}x{levels} face/level lookups us |");
    println!("|---|---|---:|---|---:|---:|---:|");
    println!(
        "| {name} | {} | {} | {}x{} {} {} mips={} layers={} | {:.3} | {:.3} | {:.1} |",
        if x360 { "yes" } else { "no (PC mirror)" },
        bitmap.len(),
        first.width(),
        first.height(),
        first.format_name().unwrap_or_default(),
        first.type_name().unwrap_or_default(),
        levels,
        faces,
        ms(new),
        ms(image0),
        lookups.as_secs_f64() * 1e6,
    );
    if !x360 {
        println!("note: {name} has no 360 surfaces; Bitmap::new took the PC path, which detiles nothing");
    }
}

/// The largest cube map (by image 0's pixel bytes) among the kit's largest
/// bitmap tags.
fn largest_cube_map(kit: &Path) -> Option<(String, TagFile)> {
    let mut found: Option<(usize, String, TagFile)> = None;
    for tag_path in largest_files(&kit.join("tags"), "bitmap", BITMAP_CANDIDATES) {
        let Ok(tag) = TagFile::read(&tag_path) else { continue };
        let bytes = {
            let Ok(bitmap) = Bitmap::new(&tag) else { continue };
            let Some(image) = bitmap.image(0) else { continue };
            if !image.is_cube() {
                continue;
            }
            image.pixel_bytes().map_or(0, <[u8]>::len)
        };
        if found.as_ref().is_none_or(|(most, ..)| bytes > *most) {
            let name = tag_path.strip_prefix(kit).unwrap_or(&tag_path).display().to_string();
            found = Some((bytes, name, tag));
        }
    }
    found.map(|(_, name, tag)| (name, tag))
}

// ---- element-labels (E09-07) ---------------------------------------------

fn element_labels(path: &Path) {
    let (name, tag) = if is_kit_root(path) {
        most_squads(path).unwrap_or_else(|| skip("no scenario in the kit has squads"))
    } else {
        let tag = TagFile::read(path).unwrap_or_else(|e| skip(&format!("{}: {e}", path.display())));
        (path.display().to_string(), tag)
    };
    let game_dir = common::definitions("halo3_mcc");
    let (load, labels) = best(|| ElementLabels::load(&game_dir));
    let labels = labels.unwrap_or_else(|e| skip(&format!("{}: {e}", game_dir.display())));
    let squads = squad_count(&tag);
    let (squad_time, squad_bytes) = best(|| {
        (0..squads as i64).map(|i| labels.label_tag(&tag, "squads", i).map_or(0, |l| l.len())).sum::<usize>()
    });
    let (all_time, (all_labels, all_bytes)) = best(|| {
        let mut ancestors = Vec::new();
        let mut counts = (0usize, 0usize);
        label_every_element(&labels, tag.root(), &mut ancestors, &mut counts);
        counts
    });
    let per_label_us = |time: Duration, count: usize| time.as_secs_f64() * 1e6 / count.max(1) as f64;
    println!("| scenario | squads | ElementLabels::load ms | squads ms | us/squad label | every element ms | labels | us/label |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|");
    println!(
        "| {name} | {squads} | {:.1} | {:.3} | {:.2} | {:.1} | {all_labels} | {:.2} |",
        ms(load),
        ms(squad_time),
        per_label_us(squad_time, squads),
        ms(all_time),
        per_label_us(all_time, all_labels),
    );
    println!("(label text bytes: squads {squad_bytes}, every element {all_bytes})");
}

fn squad_count(tag: &TagFile) -> usize {
    tag.root().field_path("squads").and_then(|f| f.as_block()).map_or(0, |b| b.len())
}

/// The kit's scenario with the most squads.
fn most_squads(kit: &Path) -> Option<(String, TagFile)> {
    let mut found: Option<(usize, String, TagFile)> = None;
    for tag_path in common::walk(&kit.join("tags"), "scenario") {
        let Ok(tag) = TagFile::read(&tag_path) else { continue };
        let squads = squad_count(&tag);
        if squads > 0 && found.as_ref().is_none_or(|(most, ..)| squads > *most) {
            let name = tag_path.strip_prefix(kit).unwrap_or(&tag_path).display().to_string();
            found = Some((squads, name, tag));
        }
    }
    found.map(|(_, name, tag)| (name, tag))
}

/// Label every element of every block under `node`, as an editor showing
/// every row would. `ancestors` holds the structs from the root down to the
/// block's owner, inline structs included, as [`ElementLabels::label`] takes
/// them.
fn label_every_element<'a>(
    labels: &ElementLabels,
    node: TagStruct<'a>,
    ancestors: &mut Vec<TagStruct<'a>>,
    counts: &mut (usize, usize),
) {
    ancestors.push(node);
    for field in node.fields() {
        if let Some(inner) = field.as_struct() {
            label_every_element(labels, inner, ancestors, counts);
        } else if let Some(block) = field.as_block() {
            label_block(labels, block, ancestors, counts);
        } else if let Some(array) = field.as_array() {
            for element in array.iter() {
                label_every_element(labels, element, ancestors, counts);
            }
        }
    }
    ancestors.pop();
}

fn label_block<'a>(
    labels: &ElementLabels,
    block: TagBlock<'a>,
    ancestors: &mut Vec<TagStruct<'a>>,
    counts: &mut (usize, usize),
) {
    for index in 0..block.len() {
        let label = labels.label(ancestors, block, index as i64);
        counts.0 += 1;
        counts.1 += label.len();
    }
    for element in block.iter() {
        label_every_element(labels, element, ancestors, counts);
    }
}

// ---- h5-patch (E01b-20) --------------------------------------------------

#[cfg(feature = "halo5")]
fn h5_patch(path: &Path, definitions: Option<&str>) {
    use blam_tags::tag_files::tag_group_layout::TagLayout;
    let bytes = std::fs::read(path).unwrap_or_else(|e| skip(&format!("no Halo 5 tag: {}: {e}", path.display())));
    if !blam_tags::tag_files::single_tag_file_halo5::looks_like_halo5(&bytes) {
        skip(&format!("{} is not a Halo 5 tag", path.display()));
    }
    let definitions = definitions.map_or_else(|| common::definitions("halo5_guardians"), PathBuf::from);
    let Some(extension) = path.extension().and_then(|e| e.to_str()) else { skip("the tag has no extension to name its group") };
    let schema = definitions.join(format!("{extension}.json"));
    let (layout, meta) = TagLayout::from_json_with_meta(&schema).unwrap_or_else(|e| skip(&format!("{}: {e}", schema.display())));
    let layout = std::sync::Arc::new(layout);
    let (parse, tag) = best(|| blam_tags::tag_files::single_tag_file_halo5::read_halo5_tag_file(&bytes, layout.clone(), meta.tag));
    let tag = tag.unwrap_or_else(|e| skip(&format!("{}: {e}", path.display())));
    let (patch, written) = best(|| tag.write_to_bytes());
    let same = written.is_ok_and(|w| w == bytes);
    println!("| tag | KiB | parse ms | patch (write_to_bytes) ms | writes the same bytes |");
    println!("|---|---:|---:|---:|---|");
    println!("| {} | {:.1} | {:.2} | {:.2} | {same} |", path.display(), bytes.len() as f64 / 1024.0, ms(parse), ms(patch));
}

#[cfg(not(feature = "halo5"))]
fn h5_patch(_path: &Path, _definitions: Option<&str>) {
    skip("built without the halo5 feature; run with --features halo5");
}
