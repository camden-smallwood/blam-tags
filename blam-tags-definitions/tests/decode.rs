//! Every kit's weapon tags decode into the generated cross-game
//! `WeaponDefinition` with no value of the wrong kind, and the typed values
//! agree with the same fields read by name. Layout drift — fields a tag lacks
//! or carries beyond its game's definitions — is printed, not failed.
//!
//! Kits come from `BLAM_TEST_{HCEEK,H2EK,H3EK,ODSTEK,HREK,H4EK}` (kit roots;
//! H2A has no kit). `BLAM_DECODE_LIMIT` caps the tags per kit.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use blam_tags_core::TagFile;
use blam_tags_core::tag_files::tag_files_dx9::read_classic_tag_file;
use blam_tags_core::game::GameId;
use blam_tags_core::tag_files::tag_group_layout::TagLayout;
use blam_tags_definitions::items::weapon_definitions::WeaponDefinition;
use blam_tags_definitions::runtime::TagStructDecode;

/// `(env, game, definitions folder of a classic game)`.
const KITS: [(&str, GameId, Option<&str>); 6] = [
    ("BLAM_TEST_HCEEK", GameId::HaloCe, Some("haloce_mcc")),
    ("BLAM_TEST_H2EK", GameId::Halo2, Some("halo2_mcc")),
    ("BLAM_TEST_H3EK", GameId::Halo3, None),
    ("BLAM_TEST_ODSTEK", GameId::Halo3Odst, None),
    ("BLAM_TEST_HREK", GameId::HaloReach, None),
    ("BLAM_TEST_H4EK", GameId::Halo4, None),
];

fn walk(root: &Path, ext: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|e| e.eq_ignore_ascii_case(ext)) {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

fn read(path: &Path, classic: Option<&str>) -> Option<TagFile> {
    match classic {
        None => TagFile::read(path).ok(),
        Some(game) => {
            let defs = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../definitions").join(game);
            let layout = TagLayout::from_json(defs.join("weapon.json")).ok()?;
            read_classic_tag_file(&std::fs::read(path).ok()?, layout).ok()
        }
    }
}

/// A report path without element indices, so one line counts every element.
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

#[test]
fn every_kit_weapon_decodes_without_mismatches() {
    let limit: usize = std::env::var("BLAM_DECODE_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let mut failures = Vec::new();
    for (env, game, classic) in KITS {
        let Some(root) = std::env::var_os(env).map(PathBuf::from) else {
            eprintln!("skipped: no {env}");
            continue;
        };
        let tags = walk(&root.join("tags"), "weapon");
        let (mut decoded, mut unreadable) = (0, 0);
        let mut reports: BTreeMap<(&str, String), usize> = BTreeMap::new();
        let mut disagree = Vec::new();
        for path in tags.iter().take(limit) {
            let Some(tag) = read(path, classic) else {
                unreadable += 1;
                continue;
            };
            let (weapon, report) = WeaponDefinition::decode_root(tag.root(), game);
            decoded += 1;
            for (label, list) in [("missing", &report.missing), ("mismatched", &report.mismatched), ("unknown option", &report.unknown_options), ("unbound", &report.unbound)] {
                for (p, n) in list {
                    *reports.entry((label, shape(p))).or_default() += n;
                }
            }
            let magazines = tag.root().field("magazines").and_then(|f| f.as_block()).map(|b| b.len()).unwrap_or(0);
            if weapon.magazines.len() != magazines {
                disagree.push(format!("{}: magazines {} vs {magazines}", path.display(), weapon.magazines.len()));
            }
        }
        let count = |label: &str| reports.keys().filter(|(l, _)| *l == label).count();
        eprintln!(
            "{env}: {decoded} weapons decoded, {unreadable} unreadable; {} missing, {} unbound, {} unknown options, {} mismatched",
            count("missing"), count("unbound"), count("unknown option"), count("mismatched")
        );
        for ((label, p), n) in &reports {
            if (*label != "missing" && *label != "unbound") || std::env::var_os("BLAM_DECODE_VERBOSE").is_some() {
                eprintln!("  {label}: {p} ×{n}");
            }
        }
        if count("mismatched") > 0 || !disagree.is_empty() || unreadable > 0 {
            failures.push(format!("{env}: {} mismatched, {} disagree, {unreadable} unreadable", count("mismatched"), disagree.len()));
        }
        failures.extend(disagree.into_iter().take(5));
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
