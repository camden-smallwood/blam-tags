//! Builds blam-tags' cross-game super types from every game's tag definitions.
//!
//! ```text
//! cargo run -p blam-tags-defgen -- sizes
//! cargo run -p blam-tags-defgen -- report <group> [<group>…]
//! ```
//!
//! `sizes` checks the field-size table against every struct's declared size
//! in every game. `report` merges each group across games (see [`merge`]),
//! names fields after Bungie's members (see [`align`]), and prints what it
//! merged, what it named and where games disagree. Code generation follows
//! once the merge is reviewed.
//!
//! Inputs: `definitions/` in this workspace; Ares' headers
//! (`$ARES_SOURCE`, default `~/Source/MonkeyNuts/Ares/source`) for Halo 3
//! names; reach-tool_faux's (`$FAUX_SOURCE`, default
//! `~/Source/reach-tool_faux/source`) for Reach names.

mod align;
mod definitions;
mod emit;
mod games;
mod headers;
mod merge;
mod names;
mod plan;
mod sizes;

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use definitions::Group;
use games::Game;
use headers::HeaderIndex;
use merge::{Merged, SuperKey};

fn main() {
    if let Err(e) = run() {
        eprintln!("blam-tags-defgen: {e}");
        std::process::exit(1);
    }
}

fn workspace() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).parent().expect("workspace root").to_path_buf()
}

fn source_root(var: &str, default: &str) -> PathBuf {
    std::env::var_os(var).map(PathBuf::from).unwrap_or_else(|| {
        let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_default();
        home.join(default)
    })
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let definitions = workspace().join("definitions");
    match args.first().map(String::as_str) {
        Some("sizes") => sizes_report(&definitions),
        Some("report") if args.len() > 1 => {
            let ares = HeaderIndex::load(&source_root("ARES_SOURCE", "Source/MonkeyNuts/Ares/source"));
            let faux = HeaderIndex::load(&source_root("FAUX_SOURCE", "Source/reach-tool_faux/source"));
            for group in &args[1..] {
                report(&definitions, group, &ares, &faux)?;
            }
            Ok(())
        }
        Some("emit") if args.len() > 2 => {
            let mode = match args[1].as_str() {
                "derive" => emit::Mode::Derive,
                "direct" => emit::Mode::Direct,
                other => return Err(format!("unknown mode {other}")),
            };
            let ares = HeaderIndex::load(&source_root("ARES_SOURCE", "Source/MonkeyNuts/Ares/source"));
            let faux = HeaderIndex::load(&source_root("FAUX_SOURCE", "Source/reach-tool_faux/source"));
            let mut groups = Vec::new();
            for game in Game::ALL {
                if let Some(g) = Group::load(&definitions, game, &args[2])? {
                    groups.push(g);
                }
            }
            let merged = Merged::build(&groups);
            let plan = plan::build(&plan::Inputs { groups: &groups, merged: &merged, ares: &ares, faux: &faux });
            let root = workspace().join("blam-tags/src/definitions");
            for file in emit::write(&plan, &root, mode)? {
                println!("{file}");
            }
            Ok(())
        }
        _ => Err("usage: blam-tags-defgen sizes | report <group>… | emit derive|direct <group>".to_owned()),
    }
}

fn sizes_report(definitions: &Path) -> Result<(), String> {
    for game in Game::ALL {
        let dir = definitions.join(game.dir());
        let mut ok = 0;
        let mut wrong = Vec::new();
        let mut files: Vec<_> = std::fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?.flatten().collect();
        files.sort_by_key(|e| e.path());
        for entry in files {
            let path = entry.path();
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else { continue };
            if stem.starts_with('_') || path.extension().is_none_or(|e| e != "json") {
                continue;
            }
            let Ok(Some(group)) = Group::load(definitions, game, stem) else { continue };
            let (n, w) = sizes::check_struct_sizes(&group);
            ok += n;
            wrong.extend(w.into_iter().map(|s| format!("{stem}/{s}")));
        }
        wrong.sort();
        wrong.dedup();
        println!("{:10} {ok} struct sizes match; {} differ{}", game.short(), wrong.len(), if wrong.is_empty() { String::new() } else { format!(": {}", wrong.join(", ")) });
    }
    Ok(())
}

/// Which header index names a game's structs: Ares is Halo 3's source, and the
/// only declarations there are for ODST and Halo 4 too; faux is Reach's.
fn index_for<'a>(game: Game, ares: &'a HeaderIndex, faux: &'a HeaderIndex) -> &'a HeaderIndex {
    if game == Game::HaloReach { faux } else { ares }
}

fn report(definitions: &Path, group_name: &str, ares: &HeaderIndex, faux: &HeaderIndex) -> Result<(), String> {
    let mut groups = Vec::new();
    for game in Game::ALL {
        if let Some(g) = Group::load(definitions, game, group_name)? {
            groups.push(g);
        }
    }
    let merged = Merged::build(&groups);
    // Member names per game, keyed by (game, struct, field index).
    let mut member_names: HashMap<(Game, String, usize), String> = HashMap::new();
    let mut c_names: HashMap<(Game, String), String> = HashMap::new();
    for group in &groups {
        let index = index_for(group.game, ares, faux);
        for s in group.structs.values() {
            let naming = align::name_struct(group, index, s);
            if let Some(c) = naming.c_struct {
                c_names.insert((group.game, s.name.clone()), c);
            }
            for (owner, i, name) in naming.names {
                member_names.entry((group.game, owner, i)).or_insert(name);
            }
        }
    }
    let priority = [Game::Halo3, Game::Halo3Odst, Game::HaloReach, Game::Halo4, Game::Halo2Amp, Game::Halo2, Game::Halo1];
    println!("== {group_name}: {} super structs from {} games", merged.structs.len(), groups.len());
    let (mut total, mut named, mut mixed) = (0, 0, 0);
    let mut sorted: Vec<_> = merged.structs.iter().collect();
    sorted.sort_by(|a, b| a.path.cmp(&b.path));
    for s in sorted {
        let c_name = priority.iter().find_map(|g| {
            let member = s.members.iter().find(|(mg, _)| mg == g)?;
            c_names.get(&(*g, member.1.clone()))
        });
        let type_name = c_name.map(|c| names::type_name(c)).unwrap_or_else(|| names::type_name(&s.members[0].1));
        let module = s.source_file.as_deref().map(|f| headers::header_for_source(f).with_extension("").display().to_string()).unwrap_or_else(|| "?".to_owned());
        let key = match &s.key {
            SuperKey::Guid(g) => format!("guid {}", &g[..8]),
            SuperKey::Path(game, _) => format!("{} only", game.short()),
        };
        let struct_named = s.fields.iter().filter(|f| {
            f.per_game.iter().any(|gf| member_names.contains_key(&(gf.game, gf.structure.clone(), gf.index)))
        }).count();
        total += s.fields.len();
        named += struct_named;
        println!(
            "{:42} {:28} {} [{}] {}/{} named  ({key}; {})",
            if s.path.is_empty() { "<root>" } else { &s.path },
            type_name,
            module,
            s.games().describe(),
            struct_named,
            s.fields.len(),
            s.members.iter().map(|(g, n)| format!("{}:{n}", g.short())).collect::<Vec<_>>().join(" ")
        );
        for f in &s.fields {
            if f.kinds().len() > 1 {
                mixed += 1;
                println!("    kinds differ  {:36} {}", f.key, f.per_game.iter().map(|g| format!("{}={}", g.game.short(), g.kind)).collect::<Vec<_>>().join(" "));
            }
        }
    }
    println!("== {group_name}: {named}/{total} super fields named after Bungie members; {mixed} with differing kinds");
    Ok(())
}
