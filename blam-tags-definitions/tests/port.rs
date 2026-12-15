//! Porting weapons between games: a kit tag decoded as the target game (by
//! the target's names, old names and tool's conversions), written into a new
//! tag of the target's layout, read back and decoded again, must give the same
//! value. Same-game round trips check the encoder alone; cross-game ports also
//! print what the source had that the target can't hold.
//!
//! Kits from `BLAM_TEST_{H2EK,H3EK,HREK}` (kit roots). `BLAM_PORT_LIMIT` caps
//! the tags per pair.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use blam_tags_core::TagFile;
use blam_tags_core::tag_files::tag_files_dx9::read_classic_tag_file;
use blam_tags_core::game::GameId;
use blam_tags_core::tag_files::tag_group_layout::TagLayout;
use blam_tags_definitions::items::weapon_definitions::WeaponDefinition;
use blam_tags_definitions::runtime::{TagStructDecode, TagStructEncode};

fn definitions(dir: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../definitions").join(dir)
}

fn walk(root: &Path, ext: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|e| e == ext) {
                out.push(p);
            }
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

/// `(env, game, definitions folder, classic)`.
type Kit = (&'static str, GameId, &'static str, bool);
const H2: Kit = ("BLAM_TEST_H2EK", GameId::Halo2, "halo2_mcc", true);
const H3: Kit = ("BLAM_TEST_H3EK", GameId::Halo3, "halo3_mcc", false);
const REACH: Kit = ("BLAM_TEST_HREK", GameId::HaloReach, "haloreach_mcc", false);

fn read(kit: Kit, path: &Path) -> Option<TagFile> {
    if kit.3 {
        let layout = TagLayout::from_json(definitions(kit.2).join("weapon.json")).ok()?;
        read_classic_tag_file(&std::fs::read(path).ok()?, layout).ok()
    } else {
        TagFile::read(path).ok()
    }
}

/// Port every weapon of `from`'s kit to `to`; `(tags, round trips that differ)`.
fn port(from: Kit, to: Kit) -> Option<(usize, Vec<String>)> {
    assert!(!to.3, "writing classic targets isn't covered here");
    let root = PathBuf::from(std::env::var_os(from.0)?);
    let limit: usize = std::env::var("BLAM_PORT_LIMIT").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let mut lost: BTreeMap<String, usize> = BTreeMap::new();
    let mut refused: BTreeMap<String, usize> = BTreeMap::new();
    let mut missing: BTreeMap<String, usize> = BTreeMap::new();
    let mut differ = Vec::new();
    let mut tags = 0;
    for path in walk(&root.join("tags"), "weapon").into_iter().take(limit) {
        let Some(source) = read(from, &path) else { continue };
        let (weapon, decoded) = WeaponDefinition::decode_port(source.root(), from.1, to.1);
        let mut target = TagFile::new(definitions(to.2).join("weapon.json")).expect("new target tag");
        let encoded = weapon.encode_root(target.root_mut(), to.1);
        let bytes = target.write_to_bytes().expect("write");
        let back = TagFile::read_from_bytes(&bytes).expect("read back");
        let (again, _) = WeaponDefinition::decode_root(back.root(), to.1);
        tags += 1;
        let (a, b) = (format!("{weapon:?}"), format!("{again:?}"));
        if a != b {
            let at = a.bytes().zip(b.bytes()).position(|(x, y)| x != y).unwrap_or(a.len().min(b.len()));
            let start = a[..at].char_indices().rev().nth(60).map(|(i, _)| i).unwrap_or(0);
            let end = |s: &str| (at + 160).min(s.len());
            differ.push(format!("{}\n      before: …{}\n      after:  …{}", path.display(), &a[start..end(&a)], &b[start.min(b.len())..end(&b)]));
        }
        for (p, n) in &decoded.missing {
            *missing.entry(shape(p)).or_default() += n;
        }
        for p in decoded.unbound.keys().chain(&encoded.unplaced) {
            *lost.entry(shape(p)).or_default() += 1;
        }
        for p in encoded.refused.iter().chain(&encoded.unknown_options).chain(decoded.unknown_options.keys()).chain(decoded.retyped.keys()) {
            *refused.entry(shape(p)).or_default() += 1;
        }
    }
    eprintln!("{:?} → {:?}: {tags} weapons, {} round trips differ; {} source fields with no place, {} values refused", from.1, to.1, differ.len(), lost.len(), refused.len());
    if from.1 != to.1 {
        for (p, n) in lost.iter().take(40) {
            eprintln!("    no place: {p} ×{n}");
        }
    }
    for (p, n) in &refused {
        eprintln!("    refused: {p} ×{n}");
    }
    if std::env::var_os("BLAM_PORT_VERBOSE").is_some() {
        for (p, n) in &missing {
            eprintln!("    target lacks: {p} ×{n}");
        }
        for (p, n) in &lost {
            eprintln!("    lost: {p} ×{n}");
        }
    }
    Some((tags, differ))
}

#[test]
fn weapons_round_trip_and_port() {
    let mut failures = Vec::new();
    for (from, to) in [(H3, H3), (REACH, REACH), (H3, REACH), (REACH, H3), (H2, H3)] {
        if let Some((tags, differ)) = port(from, to) {
            assert!(tags > 0);
            failures.extend(differ.into_iter().take(3).map(|d| format!("{:?} → {:?}: {d}", from.1, to.1)));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
