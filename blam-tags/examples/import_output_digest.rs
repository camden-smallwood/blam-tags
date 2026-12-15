//! A digest of everything the H3EK importers and exporters write, so a change
//! to their maths can be shown to leave the output byte-identical, or to
//! change it only where it was meant to.
//!
//!   cargo run --release -p blam-tags --example import_output_digest -- digest <out.tsv> [render|sbsp|all]
//!   cargo run --release -p blam-tags --example import_output_digest -- diff <before.tsv> <after.tsv>
//!
//! `digest` reads the kit named by `BLAM_TEST_H3EK` (the kit root) and, for
//! every shipped tag, runs each stage and writes one line per stage:
//! `tag<TAB>stage<TAB>sha256<TAB>counts`.
//!
//! * `render_model` tags: `jms-export` (the tag as JMS 8213 text), `ass-export`
//!   (the tag as ASS 7 text), and `render-import:<file>` for each source JMS
//!   the tag's import info recorded, each written on its own into a fresh
//!   `render_model` and serialized.
//! * `scenario_structure_bsp` tags: `ass-export`, and `sbsp-import:<file>`
//!   for each source ASS the import info recorded (`sbsp-import-from-export`,
//!   from the exported scene, when it recorded none), written into a fresh
//!   structure BSP with materials resolved through the kit's shader
//!   collections, as tool resolves them.
//!
//! Built tags are hashed with their `blay` layout guids zeroed: every build
//! gets a fresh one, as tool's do, so it is the one part that differs from run
//! to run by design.
//!
//! A stage that refuses records `-` as its digest and the error as its counts,
//! so a refusal that changes is a difference too. `BLAM_DIGEST_LIMIT` caps the
//! tags per group (unset: all).
//!
//! `diff` prints every line whose digest or counts differ, and the lines only
//! one side has, then a summary; it exits 1 when anything differs. A
//! measurement, not a test: nothing about the output is asserted.

#[path = "../tests/common/mod.rs"]
mod common;

use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::Path;

use blam_tags::ass::{AssFile, AssObjectPayload};
use blam_tags::jms::JmsFile;
use blam_tags::render_import::{render_model_from_jms, RenderOptions};
use blam_tags::sbsp_import::{structure_bsp_from_ass_resolving, SbspOptions};
use blam_tags::shader_collections::ShaderCollections;
use blam_tags::TagFile;

/// The JMS version Halo 3's tool writes and reads.
const H3_JMS_VERSION: u16 = 8213;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("digest") if args.len() >= 2 => digest(Path::new(&args[1]), args.get(2).map_or("all", String::as_str)),
        Some("diff") if args.len() == 3 => diff(Path::new(&args[1]), Path::new(&args[2])),
        _ => {
            eprintln!("usage: import_output_digest digest <out.tsv> [render|sbsp|all]");
            eprintln!("       import_output_digest diff <before.tsv> <after.tsv>");
            std::process::exit(2);
        }
    }
}

/// One stage's output: its digest and counts, or why it refused.
fn line(tag: &str, stage: &str, result: Result<(Vec<u8>, String), String>) -> String {
    match result {
        Ok((bytes, counts)) => format!("{tag}\t{stage}\t{}\tbytes={} {counts}", sha256_hex(&bytes), bytes.len()),
        Err(error) => format!("{tag}\t{stage}\t-\terror: {}", error.replace(['\t', '\n'], " ")),
    }
}

fn ass_counts(ass: &AssFile) -> String {
    let (mut meshes, mut vertices, mut triangles) = (0usize, 0usize, 0usize);
    for object in &ass.objects {
        if let AssObjectPayload::Mesh { vertices: v, triangles: t } = &object.payload {
            meshes += 1;
            vertices += v.len();
            triangles += t.len();
        }
    }
    format!(
        "materials={} objects={} instances={} meshes={meshes} vertices={vertices} triangles={triangles}",
        ass.materials.len(),
        ass.objects.len(),
        ass.instances.len()
    )
}

fn ass_bytes(ass: &AssFile) -> Result<(Vec<u8>, String), String> {
    let mut bytes = Vec::new();
    ass.write(&mut bytes).map_err(|e| format!("ASS write: {e}"))?;
    Ok((bytes, ass_counts(ass)))
}

fn jms_bytes(jms: &JmsFile) -> Result<(Vec<u8>, String), String> {
    let mut bytes = Vec::new();
    jms.write(&mut bytes, H3_JMS_VERSION).map_err(|e| format!("JMS write: {e}"))?;
    Ok((
        bytes,
        format!(
            "nodes={} materials={} markers={} vertices={} triangles={}",
            jms.nodes.len(),
            jms.materials.len(),
            jms.markers.len(),
            jms.vertices.len(),
            jms.triangles.len()
        ),
    ))
}

/// A built tag's bytes, with every `blay` layout guid zeroed.
///
/// Each layout a tag is built with gets a fresh guid (`new_layout_guid` in
/// schema.rs: clock, process id and a counter), as tool's do, so two builds of
/// the same source differ in those 16 bytes and nowhere else. The guid sits
/// right after the `blay` chunk header (signature, version 2, size) and the
/// 4-byte root data size.
fn tag_bytes(tag: &TagFile) -> Result<Vec<u8>, String> {
    let mut bytes = tag.write_to_bytes().map_err(|e| format!("tag write: {e}"))?;
    let signatures = [*b"blay", *b"yalb"];
    let mut at = 0usize;
    while at + 32 <= bytes.len() {
        let is_blay = signatures.iter().any(|s| bytes[at..at + 4] == s[..]) && bytes[at + 4..at + 8] == 2u32.to_le_bytes();
        if is_blay {
            bytes[at + 16..at + 32].fill(0);
            at += 32;
        } else {
            at += 1;
        }
    }
    Ok(bytes)
}

/// The tag's path under `tags`, with `\` as tags name themselves.
fn tag_name(tags: &Path, path: &Path) -> String {
    path.strip_prefix(tags).unwrap_or(path).display().to_string().replace('/', "\\")
}

/// Every source file named `*.ext` a tag's import info carries, as its
/// recorded path and text, in the order the stream holds them. A file that
/// will not inflate or is not UTF-8 is returned as an error naming it.
fn sources(tag: &TagFile, ext: &str) -> Vec<(String, Result<String, String>)> {
    let suffix = format!(".{ext}");
    let Some(info) = tag.import_info() else { return Vec::new() };
    let Some(files) = blam_tags::tag_files::tag_import_definitions::files(&info) else { return Vec::new() };
    files
        .iter()
        .filter(|file| file.path.to_ascii_lowercase().ends_with(&suffix))
        .map(|file| {
            let text = file
                .decompress()
                .map_err(|e| format!("inflate: {e}"))
                .and_then(|bytes| String::from_utf8(bytes).map_err(|_| "not UTF-8".to_owned()));
            (file.path.replace('\t', " "), text)
        })
        .collect()
}

/// Every Halo 3 group whose parent is `rm  `, as its name and tag, read from
/// the definitions (the shader groups a structure material can name).
fn render_method_groups() -> Vec<(String, u32)> {
    let mut groups = Vec::new();
    for entry in std::fs::read_dir(common::definitions("halo3_mcc")).expect("halo3_mcc definitions").flatten() {
        let Ok(text) = std::fs::read_to_string(entry.path()) else { continue };
        let Ok(schema) = serde_json::from_str::<serde_json::Value>(&text) else { continue };
        if schema.get("parent_tag").and_then(|p| p.as_str()) != Some("rm  ") {
            continue;
        }
        let (Some(name), Some(tag)) = (schema["name"].as_str(), schema["tag"].as_str()) else { continue };
        let Ok(bytes) = <[u8; 4]>::try_from(tag.as_bytes()) else { continue };
        groups.push((name.to_owned(), u32::from_be_bytes(bytes)));
    }
    groups
}

fn digest(out: &Path, which: &str) {
    let Some(kit) = common::kit("BLAM_TEST_H3EK") else { std::process::exit(1) };
    let tags = kit.tags();
    let limit: usize = std::env::var("BLAM_DIGEST_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let mut file = std::fs::File::create(out).unwrap_or_else(|e| panic!("create {}: {e}", out.display()));
    let mut lines = 0usize;
    let mut emit = |text: String| {
        writeln!(file, "{text}").expect("write the digest");
        lines += 1;
    };

    if which == "all" || which == "render" {
        let schema = common::definitions("halo3_mcc").join("render_model.json");
        // The PRT solve gives the same tag for any thread count, so use them all.
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        let options = RenderOptions { prt_threads: threads, ..RenderOptions::default() };
        let paths = common::walk(&tags, "render_model");
        let started = std::time::Instant::now();
        for (n, path) in paths.iter().take(limit).enumerate() {
            let name = tag_name(&tags, path);
            let tag = match TagFile::read(path) {
                Ok(tag) => tag,
                Err(e) => {
                    emit(line(&name, "read", Err(e.to_string())));
                    continue;
                }
            };
            emit(line(&name, "jms-export", JmsFile::from_render_model(&tag).map_err(|e| e.to_string()).and_then(|j| jms_bytes(&j))));
            emit(line(&name, "ass-export", AssFile::from_render_model(&tag).map_err(|e| e.to_string()).and_then(|a| ass_bytes(&a))));
            // Every source JMS the tag recorded, each imported on its own:
            // a tag built from several files (one per permutation) gives one
            // stage per file.
            let jms_sources = sources(&tag, "jms");
            if jms_sources.is_empty() {
                emit(line(&name, "render-import", Err("no source JMS in the import info".to_owned())));
            }
            for (file, text) in jms_sources {
                let import = text.and_then(|text| JmsFile::parse(&text).map(|(jms, _)| jms).map_err(|e| format!("JMS parse: {e}"))).and_then(|jms| {
                    render_model_from_jms(&jms, &schema, &options).map_err(|e| e.to_string()).and_then(|(built, r)| {
                        Ok((
                            tag_bytes(&built)?,
                            format!(
                                "regions={} permutations={} meshes={} materials={} nodes={} markers={} welded_vertices={} welded_triangles={} indices={}",
                                r.regions, r.permutations, r.meshes, r.materials, r.nodes, r.markers, r.welded_vertices, r.welded_triangles, r.indices
                            ),
                        ))
                    })
                });
                emit(line(&name, &format!("render-import:{file}"), import));
            }
            if (n + 1) % 100 == 0 {
                eprintln!("render_model: {} of {} ({:.0} s)", n + 1, paths.len(), started.elapsed().as_secs_f64());
            }
        }
        eprintln!("render_model: {} tags in {:.0} s", paths.len().min(limit), started.elapsed().as_secs_f64());
        if paths.is_empty() {
            eprintln!("skipped: no render_model tags under {}", tags.display());
            std::process::exit(1);
        }
    }

    if which == "all" || which == "sbsp" {
        let schema = common::definitions("halo3_mcc").join("scenario_structure_bsp.json");
        let groups = render_method_groups();
        let groups: Vec<(&str, u32)> = groups.iter().map(|(name, tag)| (name.as_str(), *tag)).collect();
        let shaders = ShaderCollections::read(&tags, &groups);
        let paths = common::walk(&tags, "scenario_structure_bsp");
        let started = std::time::Instant::now();
        for path in paths.iter().take(limit) {
            let name = tag_name(&tags, path);
            let tag = match TagFile::read(path) {
                Ok(tag) => tag,
                Err(e) => {
                    emit(line(&name, "read", Err(e.to_string())));
                    continue;
                }
            };
            let exported = AssFile::from_scenario_structure_bsp(&tag).map_err(|e| e.to_string());
            emit(line(&name, "ass-export", exported.clone().and_then(|a| ass_bytes(&a))));
            // Every source ASS the tag recorded, each imported on its own; a
            // tag that recorded none is imported from its exported scene.
            let mut inputs: Vec<(String, Result<AssFile, String>)> = sources(&tag, "ass")
                .into_iter()
                .map(|(file, text)| {
                    let parsed = text.and_then(|text| {
                        blam_tags::ass_parse::parse(&text).map(|(ass, _)| ass).map_err(|e| format!("ASS parse: {e}"))
                    });
                    (format!("sbsp-import:{file}"), parsed)
                })
                .collect();
            if inputs.is_empty() {
                inputs.push(("sbsp-import-from-export".to_owned(), exported));
            }
            for (stage, source) in inputs {
                let import = source.and_then(|source| {
                    structure_bsp_from_ass_resolving(&source, &schema, SbspOptions::default(), &shaders)
                        .map_err(|e| e.to_string())
                        .and_then(|(built, r)| {
                            Ok((
                                tag_bytes(&built)?,
                                format!(
                                    "materials={} clusters={} vertices={} triangles={} portals={} weather={} collision_meshes={}",
                                    r.materials, r.clusters, r.vertices, r.triangles, r.portals, r.weather, r.collision_meshes
                                ),
                            ))
                        })
                });
                emit(line(&name, &stage, import));
            }
        }
        eprintln!("scenario_structure_bsp: {} tags in {:.0} s", paths.len().min(limit), started.elapsed().as_secs_f64());
        if paths.is_empty() {
            eprintln!("skipped: no scenario_structure_bsp tags under {}", tags.display());
            std::process::exit(1);
        }
    }
    drop(emit);
    eprintln!("{lines} lines written to {}", out.display());
}

fn read_digest(path: &Path) -> BTreeMap<(String, String), (String, String)> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut map = BTreeMap::new();
    for row in text.lines() {
        let mut columns = row.splitn(4, '\t');
        let (Some(tag), Some(stage), Some(sha), Some(counts)) = (columns.next(), columns.next(), columns.next(), columns.next()) else {
            continue;
        };
        map.insert((tag.to_owned(), stage.to_owned()), (sha.to_owned(), counts.to_owned()));
    }
    map
}

fn diff(before: &Path, after: &Path) {
    let (a, b) = (read_digest(before), read_digest(after));
    let mut differ: BTreeMap<String, usize> = BTreeMap::new();
    let (mut same, mut only_before, mut only_after) = (0usize, 0usize, 0usize);
    for (key, old) in &a {
        match b.get(key) {
            Some(new) if new == old => same += 1,
            Some(new) => {
                *differ.entry(key.1.split(':').next().unwrap_or_default().to_owned()).or_default() += 1;
                println!("DIFF\t{}\t{}\n  before {} {}\n  after  {} {}", key.0, key.1, old.0, old.1, new.0, new.1);
            }
            None => {
                only_before += 1;
                println!("ONLY-BEFORE\t{}\t{}", key.0, key.1);
            }
        }
    }
    for key in b.keys().filter(|key| !a.contains_key(*key)) {
        only_after += 1;
        println!("ONLY-AFTER\t{}\t{}", key.0, key.1);
    }
    let total: usize = differ.values().sum();
    println!("same={same} differ={total} only_before={only_before} only_after={only_after} by_stage={differ:?}");
    if total + only_before + only_after > 0 {
        std::process::exit(1);
    }
}

// --- SHA-256 (FIPS 180-4), so the digest needs no new dependency. ---

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
    0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
    0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn sha256_hex(data: &[u8]) -> String {
    let mut h: [u32; 8] =
        [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let mut message = data.to_vec();
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&((data.len() as u64) * 8).to_be_bytes());
    for chunk in message.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (slot, value) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *slot = slot.wrapping_add(value);
        }
    }
    h.iter().map(|word| format!("{word:08x}")).collect()
}
