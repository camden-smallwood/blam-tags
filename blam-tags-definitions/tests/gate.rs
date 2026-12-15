//! The decode gate: every tag of every group in every kit decodes through its
//! group's generated type. Prints, per kit, how many tags decoded and every
//! group with a mismatched value, a failed Halo 2 upgrade or an unread tag;
//! fails on mismatched values (a generator bug).
//!
//! Kits from `BLAM_TEST_{HCEEK,H2EK,H3EK,ODSTEK,HREK,H4EK}` (kit roots).
//! `BLAM_GATE_PER_GROUP` caps the tags read per group (default 10); `BLAM_GATE_VERBOSE`
//! prints each finding.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use blam_tags_core::TagFile;
use blam_tags_core::tag_files::tag_files_dx9::read_classic_tag_file;
use blam_tags_core::game::GameId;
use blam_tags_core::tag_files::tag_group_layout::TagLayout;

/// `(env, game, definitions folder, classic)`: classic tags carry no layout,
/// so theirs comes from the definitions.
const KITS: [(&str, GameId, &str, bool); 6] = [
    ("BLAM_TEST_HCEEK", GameId::HaloCe, "haloce_mcc", true),
    ("BLAM_TEST_H2EK", GameId::Halo2, "halo2_mcc", true),
    ("BLAM_TEST_H3EK", GameId::Halo3, "halo3_mcc", false),
    ("BLAM_TEST_ODSTEK", GameId::Halo3Odst, "halo3odst_mcc", false),
    ("BLAM_TEST_HREK", GameId::HaloReach, "haloreach_mcc", false),
    ("BLAM_TEST_H4EK", GameId::Halo4, "halo4_mcc", false),
];

fn walk(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

fn is_mcc_tag(path: &Path) -> bool {
    use std::io::Read;
    let mut header = [0u8; 64];
    std::fs::File::open(path).and_then(|mut f| f.read_exact(&mut header)).is_ok() && matches!(&header[60..64], b"BLAM" | b"MALB")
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

#[derive(Default)]
struct GroupTally {
    tags: usize,
    unreadable: usize,
    mismatched: BTreeMap<String, usize>,
    retyped: BTreeMap<String, usize>,
    upgrade_failures: BTreeMap<String, usize>,
    upgrades: BTreeMap<String, usize>,
    unknown: BTreeMap<String, usize>,
    missing: usize,
    unbound: usize,
}

#[test]
fn every_kit_tag_decodes() {
    // Ten per group by default keeps a suite run to minutes; raise it for a full pass.
    let per_group: usize = std::env::var("BLAM_GATE_PER_GROUP").ok().and_then(|v| v.parse().ok()).unwrap_or(10);
    let verbose = std::env::var_os("BLAM_GATE_VERBOSE").is_some();
    let definitions = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../definitions");
    let mut failures = Vec::new();
    for (env, game, dir, classic) in KITS {
        let Some(root) = std::env::var_os(env).map(PathBuf::from) else {
            eprintln!("skipped: no {env}");
            continue;
        };
        let start = std::time::Instant::now();
        let mut groups: BTreeMap<String, GroupTally> = BTreeMap::new();
        let mut layouts: HashMap<String, Option<TagLayout>> = HashMap::new();
        let mut not_a_group = 0;
        for path in walk(&root.join("tags")) {
            let Some(group) = path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase) else { continue };
            // Only the game's groups: a kit also holds text files and the like.
            if !definitions.join(dir).join(format!("{group}.json")).exists() {
                not_a_group += 1;
                continue;
            }
            let tally = groups.entry(group.clone()).or_default();
            if tally.tags + tally.unreadable >= per_group {
                continue;
            }
            let tag = match classic {
                // A file sharing a group's extension that isn't a tag (Halo
                // 4's `.hsc` script sources next to its `hsc` group) lacks the
                // header's `BLAM` signature at bytes 60–63.
                false if !is_mcc_tag(&path) => {
                    not_a_group += 1;
                    if tally.tags + tally.unreadable == 0 {
                        groups.remove(&group);
                    }
                    continue;
                }
                false => TagFile::read(&path).ok(),
                true => {
                    let layout = layouts.entry(group.clone()).or_insert_with(|| TagLayout::from_json(definitions.join(dir).join(format!("{group}.json"))).ok());
                    match layout.clone() {
                        Some(l) => std::fs::read(&path).ok().and_then(|b| read_classic_tag_file(&b, l).ok()),
                        None => {
                            not_a_group += 1;
                            groups.remove(&group);
                            continue;
                        }
                    }
                }
            };
            let Some(tag) = tag else {
                tally.unreadable += 1;
                continue;
            };
            let Some((_, report)) = blam_tags_definitions::decode_group(&group, game, tag.root()) else {
                not_a_group += 1;
                groups.remove(&group);
                continue;
            };
            tally.tags += 1;
            for (p, n) in &report.mismatched {
                *tally.mismatched.entry(shape(p)).or_default() += n;
            }
            for (p, n) in &report.retyped {
                *tally.retyped.entry(shape(p)).or_default() += n;
            }
            for (p, n) in &report.upgrade_failures {
                *tally.upgrade_failures.entry(shape(p.split(':').next().unwrap_or(p))).or_default() += n;
            }
            for (p, n) in &report.upgrades {
                *tally.upgrades.entry(shape(p.split(':').next().unwrap_or(p))).or_default() += n;
            }
            for (p, n) in &report.unknown_options {
                *tally.unknown.entry(shape(p)).or_default() += n;
            }
            tally.missing += report.missing.values().sum::<usize>();
            tally.unbound += report.unbound.values().sum::<usize>();
        }
        let tags: usize = groups.values().map(|t| t.tags).sum();
        let unreadable: usize = groups.values().map(|t| t.unreadable).sum();
        let sum = |f: fn(&GroupTally) -> usize| groups.values().map(f).sum::<usize>();
        eprintln!(
            "{env}: {tags} tags in {} groups decoded ({unreadable} unreadable, {not_a_group} not a group) in {:?}; groups with mismatched values {}, retyped fields {}, failed upgrades {}, derived upgrades {}, unknown options {}",
            groups.len(),
            start.elapsed(),
            groups.values().filter(|t| !t.mismatched.is_empty()).count(),
            groups.values().filter(|t| !t.retyped.is_empty()).count(),
            groups.values().filter(|t| !t.upgrade_failures.is_empty()).count(),
            groups.values().filter(|t| !t.upgrades.is_empty()).count(),
            groups.values().filter(|t| !t.unknown.is_empty()).count(),
        );
        let _ = sum;
        for (name, t) in &groups {
            if t.mismatched.is_empty() && t.upgrade_failures.is_empty() && t.unreadable == 0 && !verbose {
                continue;
            }
            eprintln!("  {name}: {} tags, {} unreadable, {} mismatched, {} failed upgrades, {} derived upgrades, {} unknown options", t.tags, t.unreadable, t.mismatched.len(), t.upgrade_failures.len(), t.upgrades.len(), t.unknown.len());
            for (label, map) in [("mismatched", &t.mismatched), ("failed upgrade", &t.upgrade_failures)] {
                for (p, n) in map.iter().take(if verbose { usize::MAX } else { 4 }) {
                    eprintln!("    {label}: {p} ×{n}");
                }
            }
            if verbose {
                for (label, map) in [("retyped", &t.retyped), ("upgrade", &t.upgrades), ("unknown option", &t.unknown)] {
                    for (p, n) in map {
                        eprintln!("    {label}: {p} ×{n}");
                    }
                }
            }
        }
        // Unreadable tags are blam-tags' reader's to fix (four Halo 4 `hsc`
        // tags fail with a misaligned `tgst` chunk), so they are printed above,
        // not failed here: this gate is the definitions'.
        let mismatched: usize = groups.values().map(|t| t.mismatched.len()).sum();
        if mismatched > 0 {
            failures.push(format!("{env}: {mismatched} mismatched fields"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
