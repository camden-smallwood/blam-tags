//! Decoding every kit's weapon tags into the generated cross-game
//! `WeaponDefinition`, and checking that the decoded values agree with the
//! same fields read by name through `TagStruct`. Layout drift — fields a tag
//! lacks or carries beyond the game's definitions — is printed, not failed.
//!
//! Kits come from `BLAM_TEST_{HCEEK,H2EK,H3EK,ODSTEK,HREK,H4EK,H2AMPEK}`
//! (kit roots). `BLAM_DECODE_LIMIT` caps the tags per kit (default all).

mod common;

use std::collections::BTreeMap;

use blam_tags::TagFile;
use blam_tags::classic::read_classic_tag_file;
use blam_tags::layout::TagLayout;
use blam_tags::definitions::decode_root;
use blam_tags::definitions::items::weapon_definitions::WeaponDefinition;
use blam_tags::game::GameId;

/// `(env, game, definitions folder of a classic game)`: classic tags carry no
/// layout, so theirs comes from the definitions.
const KITS: [(&str, GameId, Option<&str>); 7] = [
    ("BLAM_TEST_HCEEK", GameId::HaloCe, Some("haloce_mcc")),
    ("BLAM_TEST_H2EK", GameId::Halo2, Some("halo2_mcc")),
    ("BLAM_TEST_H3EK", GameId::Halo3, None),
    ("BLAM_TEST_ODSTEK", GameId::Halo3Odst, None),
    ("BLAM_TEST_HREK", GameId::HaloReach, None),
    ("BLAM_TEST_H4EK", GameId::Halo4, None),
    ("BLAM_TEST_H2AMPEK", GameId::Halo2Amp, None),
];

fn read(path: &std::path::Path, classic: Option<&str>) -> Option<TagFile> {
    match classic {
        None => TagFile::read(path).ok(),
        Some(game) => {
            let layout = TagLayout::from_json(common::definitions(game).join("weapon.json")).ok()?;
            read_classic_tag_file(&std::fs::read(path).ok()?, layout).ok()
        }
    }
}

/// Strip a report path's element indices, so one line counts every element.
fn shape(path: &str) -> String {
    let mut out = String::new();
    let mut skip = false;
    for c in path.chars() {
        match c {
            '[' => skip = true,
            ']' => skip = false,
            _ if !skip => out.push(c),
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
        let Some(kit) = common::kit(env) else { continue };
        let tags = common::walk(&kit.tags(), "weapon");
        let mut decoded = 0;
        let mut unreadable = 0;
        let mut missing: BTreeMap<String, usize> = BTreeMap::new();
        let mut mismatched: BTreeMap<String, usize> = BTreeMap::new();
        let mut unknown: BTreeMap<String, usize> = BTreeMap::new();
        let mut unbound: BTreeMap<String, usize> = BTreeMap::new();
        let mut disagree = Vec::new();
        for path in tags.iter().take(limit) {
            let Some(tag) = read(path, classic) else {
                unreadable += 1;
                continue;
            };
            let (weapon, report): (WeaponDefinition, _) = decode_root(tag.root(), game);
            decoded += 1;
            for p in &report.missing {
                *missing.entry(shape(p)).or_default() += 1;
            }
            for p in &report.mismatched {
                *mismatched.entry(shape(p)).or_default() += 1;
            }
            for p in &report.unbound {
                *unbound.entry(shape(p)).or_default() += 1;
            }
            for p in &report.unknown_options {
                *unknown.entry(shape(p)).or_default() += 1;
            }
            // The typed values agree with the by-name reads.
            let magazines = tag.root().field("magazines").and_then(|f| f.as_block()).map(|b| b.len()).unwrap_or(0);
            if weapon.magazines.len() != magazines {
                disagree.push(format!("{}: magazines {} vs {magazines}", path.display(), weapon.magazines.len()));
            }
        }
        eprintln!("{env}: {decoded} weapons decoded, {unreadable} unreadable");
        for (label, map) in [("missing", &missing), ("mismatched", &mismatched), ("unknown option", &unknown), ("unbound", &unbound)] {
            for (p, n) in map {
                eprintln!("  {label}: {p} ×{n}");
            }
        }
        // `missing` and `unbound` are layout drift (a tag saved before a
        // field was added, or still carrying one since removed), reported
        // rather than failed; a value of the wrong kind is a generator bug.
        if !mismatched.is_empty() || !disagree.is_empty() {
            failures.push(format!("{env}: {} missing, {} mismatched, {} disagree", missing.len(), mismatched.len(), disagree.len()));
        }
        failures.extend(disagree.into_iter().take(5));
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
