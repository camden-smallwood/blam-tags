//! The object family (every group whose parent chain reaches `object`): each
//! kit tag decoded, written into a new tag of the target game, read back and
//! decoded again must give the same value — within each game (classic CE and
//! Halo 2 tags included) and across the ported pairs. Prints, per pair and
//! group, what the source had that the target can't hold.
//!
//! Kits from `BLAM_TEST_{HCEEK,H2EK,H3EK,ODSTEK,HREK,H4EK}` (kit roots).
//! `BLAM_FAMILY_LIMIT` caps the tags per group (default 25);
//! `BLAM_FAMILY_VERBOSE` lists each lost field.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use blam_tags_core::TagFile;
use blam_tags_core::tag_files::tag_files_dx9::{ClassicEngine, read_classic_tag_file};
use blam_tags_core::game::GameId;
use blam_tags_core::tag_files::tag_group_layout::TagLayout;

/// `(env, game, definitions folder, classic engine)`.
type Kit = (&'static str, GameId, &'static str, Option<ClassicEngine>);
const CE: Kit = ("BLAM_TEST_HCEEK", GameId::HaloCe, "haloce_mcc", Some(ClassicEngine::HaloCe));
const H2: Kit = ("BLAM_TEST_H2EK", GameId::Halo2, "halo2_mcc", Some(ClassicEngine::Halo2V4));
const H3: Kit = ("BLAM_TEST_H3EK", GameId::Halo3, "halo3_mcc", None);
const ODST: Kit = ("BLAM_TEST_ODSTEK", GameId::Halo3Odst, "halo3odst_mcc", None);
const REACH: Kit = ("BLAM_TEST_HREK", GameId::HaloReach, "haloreach_mcc", None);
const H4: Kit = ("BLAM_TEST_H4EK", GameId::Halo4, "halo4_mcc", None);

fn definitions(dir: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../definitions").join(dir)
}

/// The groups whose parent chain reaches `object`, from a game's definitions.
fn object_family(dir: &str) -> BTreeSet<String> {
    let defs = definitions(dir);
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(defs.join("_meta.json")).unwrap()).unwrap();
    let tag_index = meta["tag_index"].as_object().unwrap();
    let parent = |group: &str| -> Option<String> {
        let json: serde_json::Value = serde_json::from_slice(&std::fs::read(defs.join(format!("{group}.json"))).ok()?).ok()?;
        let p = json.get("parent_tag")?.as_str()?.to_owned();
        Some(tag_index.get(&p).and_then(|v| v.as_str()).map(str::to_owned).unwrap_or(p)).filter(|p| !p.is_empty())
    };
    let mut out = BTreeSet::new();
    for entry in std::fs::read_dir(&defs).unwrap().flatten() {
        let name = entry.file_name().to_string_lossy().trim_end_matches(".json").to_owned();
        if name.starts_with('_') {
            continue;
        }
        let mut at = Some(name.clone());
        for _ in 0..8 {
            match at {
                Some(ref g) if g == "object" => {
                    out.insert(name);
                    break;
                }
                Some(ref g) => at = parent(g),
                None => break,
            }
        }
    }
    out
}

fn walk(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
            let p = entry.path();
            if p.is_dir() { stack.push(p) } else { out.push(p) }
        }
    }
    out.sort();
    out
}

fn shape(path: &str) -> String {
    let mut out = String::new();
    let mut depth = 0;
    for c in path.chars() {
        match c {
            '[' => depth += 1,
            ']' => depth -= 1,
            _ if depth == 0 => out.push(c),
            _ => {}
        }
    }
    out
}

fn read(kit: Kit, group: &str, bytes: &[u8]) -> Option<TagFile> {
    match kit.3 {
        Some(_) => read_classic_tag_file(bytes, TagLayout::from_json(definitions(kit.2).join(format!("{group}.json"))).ok()?).ok(),
        None => TagFile::read_from_bytes(bytes).ok(),
    }
}

fn new_tag(kit: Kit, group: &str) -> Option<TagFile> {
    let path = definitions(kit.2).join(format!("{group}.json"));
    match kit.3 {
        Some(engine) => TagFile::new_classic(&path, engine).ok(),
        None => TagFile::new(&path).ok(),
    }
}

#[derive(Default)]
struct Tally {
    tags: usize,
    differ: Vec<String>,
    lost: BTreeMap<String, usize>,
    refused: BTreeMap<String, usize>,
}

/// Every object-family group `from` and `to` share, ported; failures as text.
fn port(from: Kit, to: Kit, limit: usize, verbose: bool) -> Vec<String> {
    let Some(root) = std::env::var_os(from.0).map(PathBuf::from) else { return Vec::new() };
    let groups: BTreeSet<String> = object_family(from.2).intersection(&object_family(to.2)).cloned().collect();
    let mut tallies: BTreeMap<String, Tally> = BTreeMap::new();
    let mut files: BTreeMap<String, Vec<PathBuf>> = BTreeMap::new();
    for path in walk(&root.join("tags")) {
        let Some(ext) = path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase) else { continue };
        if groups.contains(&ext) {
            let list = files.entry(ext).or_default();
            if list.len() < limit {
                list.push(path);
            }
        }
    }
    for (group, paths) in &files {
        let tally = tallies.entry(group.clone()).or_default();
        for path in paths {
            let Some(source) = std::fs::read(path).ok().and_then(|b| read(from, group, &b)) else { continue };
            let Some((value, decoded)) = blam_tags_definitions::decode_group_port(group, from.1, to.1, source.root()) else { continue };
            let Some(mut target) = new_tag(to, group) else {
                tally.differ.push(format!("{group}: no new {:?} tag", to.1));
                break;
            };
            let encoded = value.encode_root(target.root_mut(), to.1);
            let back = target.write_to_bytes().ok().and_then(|b| read(to, group, &b));
            let Some(back) = back else {
                tally.differ.push(format!("{}: didn't read back", path.display()));
                continue;
            };
            let (again, _) = blam_tags_definitions::decode_group(group, to.1, back.root()).unwrap();
            tally.tags += 1;
            let (a, b) = (format!("{value:?}"), format!("{again:?}"));
            if a != b {
                let at = a.bytes().zip(b.bytes()).position(|(x, y)| x != y).unwrap_or(a.len().min(b.len()));
                let start = a[..at].char_indices().rev().nth(60).map(|(i, _)| i).unwrap_or(0);
                let end = |s: &str| (at + 120).min(s.len());
                tally.differ.push(format!("{}\n      before: …{}\n      after:  …{}", path.display(), &a[start..end(&a)], &b[start.min(b.len())..end(&b)]));
            }
            for p in decoded.unbound.keys().chain(&encoded.unplaced) {
                *tally.lost.entry(shape(p)).or_default() += 1;
            }
            for p in encoded.refused.iter().chain(decoded.mismatched.keys()) {
                *tally.refused.entry(shape(p)).or_default() += 1;
            }
        }
    }
    let tags: usize = tallies.values().map(|t| t.tags).sum();
    let differ: usize = tallies.values().map(|t| t.differ.len()).sum();
    eprintln!("{:?} → {:?}: {tags} tags in {} groups, {differ} round trips differ", from.1, to.1, tallies.len());
    let mut failures = Vec::new();
    for (group, t) in &tallies {
        let refused: usize = t.refused.values().sum();
        eprintln!("  {group}: {} tags, {} differ, {} fields lost, {refused} values refused", t.tags, t.differ.len(), t.lost.len());
        if verbose {
            for (p, n) in &t.lost {
                eprintln!("      lost: {p} ×{n}");
            }
        }
        for (p, n) in &t.refused {
            eprintln!("      refused: {p} ×{n}");
        }
        failures.extend(t.differ.iter().take(2).map(|d| format!("{:?} → {:?} {group}: {d}", from.1, to.1)));
    }
    failures
}

#[test]
fn the_object_family_round_trips_and_ports() {
    let limit: usize = std::env::var("BLAM_FAMILY_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(25);
    let verbose = std::env::var_os("BLAM_FAMILY_VERBOSE").is_some();
    let mut failures = Vec::new();
    for (from, to) in [(CE, CE), (H2, H2), (H3, H3), (ODST, ODST), (REACH, REACH), (H4, H4), (H3, ODST), (H3, REACH), (REACH, H3), (REACH, H4), (H2, H3)] {
        failures.extend(port(from, to, limit, verbose));
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
