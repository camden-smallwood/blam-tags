//! The tag cache reads a kit's object tags by path, gives their object
//! definition through the hierarchy, and follows their references: every
//! object's model, every weapon's first barrel's projectile.
//!
//! Kits from `BLAM_TEST_{HCEEK,H2EK,H3EK,ODSTEK,HREK,H4EK}` (kit roots).

use std::path::{Path, PathBuf};

use blam_sim::tag_files::TagCache;
use blam_tags::game::GameId;
use blam_tags_definitions::hierarchy::object_of;
use blam_tags_definitions::items::weapon_definitions::WeaponDefinition;

const KITS: [(&str, GameId); 6] = [
    ("BLAM_TEST_HCEEK", GameId::HaloCe),
    ("BLAM_TEST_H2EK", GameId::Halo2),
    ("BLAM_TEST_H3EK", GameId::Halo3),
    ("BLAM_TEST_ODSTEK", GameId::Halo3Odst),
    ("BLAM_TEST_HREK", GameId::HaloReach),
    ("BLAM_TEST_H4EK", GameId::Halo4),
];

fn walk(root: &Path, ext: &str, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(root).into_iter().flatten().flatten() {
        let p = entry.path();
        if p.is_dir() {
            walk(&p, ext, out);
        } else if p.extension().is_some_and(|e| e == ext) {
            out.push(p);
        }
    }
}

/// `objects\weapons\…\assault_rifle` for a file under `tags`.
fn tag_path(tags: &Path, file: &Path) -> String {
    let relative = file.strip_prefix(tags).unwrap().with_extension("");
    relative.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect::<Vec<_>>().join("\\")
}

#[test]
fn object_tags_load_and_follow_references() {
    let definitions = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../definitions");
    let mut failures = Vec::new();
    for (env, game) in KITS {
        let Some(root) = std::env::var_os(env).map(PathBuf::from) else {
            eprintln!("skipped: no {env}");
            continue;
        };
        let tags = root.join("tags");
        let mut cache = TagCache::new(game, &tags, &definitions).unwrap();
        let (mut loaded, mut models, mut models_missing, mut projectiles, mut projectile_failures) = (0, 0, 0, 0, Vec::new());
        for group in ["biped", "vehicle", "weapon"] {
            let mut files = Vec::new();
            walk(&tags, group, &mut files);
            files.sort();
            for file in files.iter().take(20) {
                let path = tag_path(&tags, file);
                let tag = match cache.load(group, &path) {
                    Ok(t) => t,
                    Err(e) => {
                        failures.push(format!("{env}: {e}"));
                        continue;
                    }
                };
                loaded += 1;
                let Some(object) = object_of(&*tag.value) else {
                    failures.push(format!("{env}: {group} {path}: no object definition"));
                    continue;
                };
                match cache.get(&object.model) {
                    Some(Ok(_)) => models += 1,
                    Some(Err(_)) => models_missing += 1,
                    None => {}
                }
                if let Some(weapon) = tag.get::<WeaponDefinition>() {
                    let projectile = weapon.barrels.as_ref().and_then(|b| b.first()).map(|b| b.projectile.clone());
                    // Halo CE keeps projectiles on its triggers.
                    let projectile = projectile.or_else(|| weapon.triggers.as_ref().and_then(|t| t.first()).map(|t| t.projectile.clone()));
                    if let Some(reference) = projectile {
                        match cache.get(&reference) {
                            Some(Ok(p)) => {
                                projectiles += 1;
                                if object_of(&*p.value).is_none() {
                                    projectile_failures.push(format!("{}: not an object", reference.path));
                                }
                            }
                            Some(Err(e)) => projectile_failures.push(e.to_string()),
                            None => {}
                        }
                    }
                }
            }
        }
        eprintln!("{env}: {loaded} objects loaded; {models} models followed ({models_missing} missing in the kit); {projectiles} projectiles followed, {} failed", projectile_failures.len());
        for f in projectile_failures.iter().take(3) {
            eprintln!("    {f}");
        }
        assert!(loaded > 0, "{env}: nothing loaded");
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
