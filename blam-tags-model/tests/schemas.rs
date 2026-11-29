//! Every MCC game's definitions load into a schema whose computed struct
//! sizes equal the declared ones and whose names all resolve.

use std::path::PathBuf;

use blam_tags_model::games::Game;
use blam_tags_model::schema::GameSchema;

fn definitions() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../definitions")
}

#[test]
fn every_game_loads_cleanly() {
    let mut problems = Vec::new();
    for game in Game::ALL {
        let start = std::time::Instant::now();
        let s = GameSchema::load(&definitions(), game).unwrap();
        let versioned = s.structs.iter().filter(|x| !x.versions.is_empty()).count();
        eprintln!(
            "{:10} {:4} groups {:5} structs {:5} blocks {:3} arrays {:4} lists {:3} datas {:2} resources {:2} interops, {versioned} versioned; {:?}",
            game.short(), s.groups.len(), s.structs.len(), s.blocks.len(), s.arrays.len(), s.lists.len(),
            s.datas.len(), s.resources.len(), s.interops.len(), start.elapsed()
        );
        for r in &s.report {
            eprintln!("    {r}");
        }
        problems.extend(s.report.iter().filter(|r| !r.contains("same guid")).map(|r| format!("{}: {r}", game.short())));
    }
    assert!(problems.is_empty(), "{problems:#?}");
}

#[test]
fn the_games_merge() {
    let schemas: Vec<GameSchema> = Game::ALL.iter().map(|&g| GameSchema::load(&definitions(), g).unwrap()).collect();
    let start = std::time::Instant::now();
    let merged = blam_tags_model::merge::Merged::build(&schemas);
    let elapsed = start.elapsed();
    let fields: usize = merged.structs.iter().map(|s| s.fields.len()).sum();
    let multi = merged.structs.iter().filter(|s| s.games().len() > 1).count();
    let renumbered: usize = merged.lists.iter().flat_map(|l| &l.members).filter(|m| !m.is_identity()).count();
    let members: usize = merged.lists.iter().map(|l| l.members.len()).sum();
    eprintln!(
        "{} super structs ({multi} in more than one game), {fields} fields, {} lists ({members} members, {renumbered} renumbered), {} groups; {elapsed:?}",
        merged.structs.len(), merged.lists.len(), merged.groups.len()
    );
    let kinds = merged.report.iter().filter(|r| r.starts_with("kind change")).count();
    eprintln!("{kinds} kind changes; e.g.");
    for r in merged.report.iter().filter(|r| r.contains("weapon:")).take(12) {
        eprintln!("  {r}");
    }
    let json = serde_json::to_vec(&(&schemas, &merged)).unwrap();
    eprintln!("model serialized: {} MB", json.len() / 1_000_000);
}

#[test]
fn renumbered_lists_sample() {
    let schemas: Vec<GameSchema> = Game::ALL.iter().map(|&g| GameSchema::load(&definitions(), g).unwrap()).collect();
    let merged = blam_tags_model::merge::Merged::build(&schemas);
    let schema = |g: Game| schemas.iter().find(|s| s.game == g).unwrap();
    let mut by_game = std::collections::BTreeMap::<&str, usize>::new();
    let mut shown = 0;
    for l in &merged.lists {
        let base = &l.members[0];
        for m in l.members.iter().filter(|m| !m.is_identity()) {
            *by_game.entry(m.game.short()).or_default() += 1;
            if m.game == Game::Halo3 && shown < 14 {
                shown += 1;
                let opts = |g: Game, id: u32| schema(g).lists[id as usize].raw.iter().take(6).cloned().collect::<Vec<_>>().join(" | ");
                eprintln!("{} {} map {:?}\n   base {} {}: {}\n   this: {}", m.game.short(), schema(m.game).lists[m.list as usize].name, &m.map[..m.map.len().min(12)],
                    base.game.short(), schema(base.game).lists[base.list as usize].name, opts(base.game, base.list), opts(m.game, m.list));
            }
        }
    }
    eprintln!("{by_game:?}");
}

#[test]
fn the_plan_covers_every_struct() {
    let schemas: Vec<GameSchema> = Game::ALL.iter().map(|&g| GameSchema::load(&definitions(), g).unwrap()).collect();
    let merged = blam_tags_model::merge::Merged::build(&schemas);
    let names: blam_tags_model::plan::BungieNames =
        serde_json::from_str(&std::fs::read_to_string(definitions().join("../blam-tags-definitions/names.json")).unwrap()).unwrap();
    let start = std::time::Instant::now();
    let plan = blam_tags_model::plan::build(&schemas, &merged, &names, &Default::default());
    let elapsed = start.elapsed();
    let fields: usize = plan.structs.iter().map(|s| s.fields.len()).sum();
    let opaque = plan.structs.iter().flat_map(|s| &s.fields).filter(|f| f.ty == blam_tags_model::plan::PlanType::Opaque).count();
    let modules: std::collections::BTreeSet<_> = plan.structs.iter().map(|s| s.module.join("/")).collect();
    let json = serde_json::to_vec(&plan).unwrap();
    eprintln!("{} types in {} modules, {fields} fields ({opaque} opaque), {} enums; {elapsed:?}; {} MB as JSON",
        plan.structs.len(), modules.len(), plan.lists.len(), json.len() / 1_000_000);
    let w = plan.structs.iter().find(|s| s.type_name == "WeaponDefinition").expect("WeaponDefinition");
    eprintln!("{} in {}: {} fields", w.type_name, w.module.join("/"), w.fields.len());
    for f in w.fields.iter().take(8) {
        eprintln!("  {}: {:?} {:?}", f.ident, f.ty, f.games.map(|g| g.describe()));
    }
}

#[test]
fn halo2_versions_derive() {
    let schemas: Vec<GameSchema> = Game::ALL.iter().map(|&g| GameSchema::load(&definitions(), g).unwrap()).collect();
    let merged = blam_tags_model::merge::Merged::build(&schemas);
    let plan = blam_tags_model::plan::build(&schemas, &merged, &Default::default(), &Default::default());
    let versions: Vec<_> = plan.structs.iter().flat_map(|s| s.versions.iter().map(move |v| (s, v))).collect();
    let empty = versions.iter().filter(|(_, v)| v.empty).count();
    let nothing = versions.iter().filter(|(_, v)| !v.empty && v.carried == 0).count();
    let lossless = versions.iter().filter(|(_, v)| !v.empty && v.carried > 0 && v.dropped.is_empty()).count();
    eprintln!("{} old versions: {empty} empty (struct added later), {lossless} carry everything by name, {} drop fields, {nothing} share nothing",
        versions.len(), versions.len() - empty - lossless - nothing);
    for (s, v) in &versions {
        if ["MappingFunction", "SoundReferences", "BitmapData", "AnimationPool", "SoundDefinition"].iter().any(|n| s.type_name.starts_with(n)) {
            eprintln!("  {} v{}: carried {}, dropped {:?}, added {}", s.type_name, v.number, v.carried, v.dropped, v.added.len());
        }
    }
}
