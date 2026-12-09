//! Joining the games: super structs (one per struct lineage across games), their
//! fields, and super lists (one per option-list lineage).
//!
//! - **Structs** are keyed by guid from Halo 3 on. Halo CE and Halo 2 carry no
//!   guids, so a classic struct takes the key of the struct at the same field
//!   path from the same group's root in a later game; one with no counterpart
//!   keeps a key of its own.
//! - **Fields** join across games by base name, or by any `{old}` name either
//!   side declares (Halo 4's `system age{emitter age}` joins Halo 3's
//!   `emitter age`); the n-th repeat of a name is its own field.
//! - **Lists** join through the fields that use them, and their options by
//!   name and `{old}` names. See [`lists`].

pub mod lists;

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::games::{Game, GameMask};
use crate::markup::fold;
use crate::schema::{FieldType, GameSchema, StructId};

pub use lists::{SuperList, SuperOption};

/// What identifies a super struct.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SuperKey {
    Guid(String),
    /// A struct with no guid and no counterpart in a later game: the game and
    /// its struct index there.
    Local(Game, StructId),
}

/// One game's field in a super field.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GameFieldRef {
    pub game: Game,
    pub structure: StructId,
    pub field: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuperField {
    /// Folded base name of the first game's field, `#n` for the n-th repeat.
    pub key: String,
    pub games: GameMask,
    pub per_game: Vec<GameFieldRef>,
    /// The super struct a struct/block/array field holds.
    pub element: Option<usize>,
    /// The super list an enum/flags field uses.
    pub list: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuperStruct {
    pub key: SuperKey,
    /// Each game's struct.
    pub members: Vec<(Game, StructId)>,
    /// A path it is reached at, `group:field/field`, for reports.
    pub path: String,
    pub fields: Vec<SuperField>,
}

impl SuperStruct {
    pub fn games(&self) -> GameMask {
        let mut m = GameMask::default();
        for (g, _) in &self.members {
            m.insert(*g);
        }
        m
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Merged {
    pub structs: Vec<SuperStruct>,
    pub lists: Vec<SuperList>,
    /// Each group's root super struct, per game that has the group.
    pub groups: Vec<(String, Vec<(Game, usize)>)>,
    pub report: Vec<String>,
}

struct Builder<'a> {
    schemas: &'a [GameSchema],
    structs: Vec<SuperStruct>,
    index: HashMap<SuperKey, usize>,
    /// Per game: struct → super struct.
    placed: HashMap<(Game, StructId), usize>,
    /// Later games' path → key, for classic structs to find.
    by_path: HashMap<String, SuperKey>,
    /// Per super struct: name (base or old) → field index.
    aliases: Vec<HashMap<String, usize>>,
}

impl Builder<'_> {
    fn schema(&self, game: Game) -> &GameSchema {
        self.schemas.iter().find(|s| s.game == game).expect("schema")
    }

    fn key_for(&self, game: Game, s: StructId, path: &str) -> SuperKey {
        let st = &self.schema(game).structs[s as usize];
        if let Some(g) = &st.guid {
            return SuperKey::Guid(g.clone());
        }
        if game.is_classic() {
            if let Some(k) = self.by_path.get(path) {
                return k.clone();
            }
        }
        SuperKey::Local(game, s)
    }

    /// `hint`: the super struct the same super field already holds in
    /// another game. A struct whose key differs from it — Bungie gave Reach's
    /// melee damage parameters a new guid — still joins it: one field, one
    /// lineage.
    fn walk(&mut self, game: Game, s: StructId, path: String, hint: Option<usize>) -> usize {
        if let Some(&at) = self.placed.get(&(game, s)) {
            return at;
        }
        let key = self.key_for(game, s, &path);
        let lacks = |b: &Self, at: usize| !b.structs[at].members.iter().any(|(g, _)| *g == game);
        let at = match self.index.get(&key).copied() {
            Some(at) if lacks(self, at) => at,
            found => match hint {
                Some(h) if lacks(self, h) => {
                    if found.is_none() {
                        self.index.insert(key.clone(), h);
                    }
                    h
                }
                // Already holds another of this game's structs (a classic path
                // collision): this one stands alone.
                _ if found.is_some() => self.new_struct(SuperKey::Local(game, s), &path),
                _ => self.new_struct(key, &path),
            },
        };
        self.placed.insert((game, s), at);
        self.structs[at].members.push((game, s));
        if !game.is_classic() {
            self.by_path.entry(path.clone()).or_insert_with(|| self.structs[at].key.clone());
        }
        let fields = self.schema(game).structs[s as usize].fields.clone();
        let mut repeats: HashMap<String, u32> = HashMap::new();
        let mut last: Option<usize> = None;
        for (i, f) in fields.iter().enumerate() {
            if f.ty.is_editor_only() || f.ty.is_padding() {
                continue;
            }
            let base = fold(&f.name.base);
            let n = repeats.entry(base.clone()).or_insert(0);
            let key = if *n == 0 { base.clone() } else { format!("{base}#{n}") };
            *n += 1;
            let olds: Vec<String> = f.name.old_names.iter().filter_map(|o| o.name.as_deref()).map(fold).collect();
            let found = std::iter::once(&key).chain(olds.iter()).find_map(|k| self.aliases[at].get(k).copied());
            let pos = match found.filter(|&p| !self.structs[at].fields[p].games.contains(game)) {
                Some(p) => p,
                None => {
                    let insert = last.map(|l| l + 1).unwrap_or(self.structs[at].fields.len()).min(self.structs[at].fields.len());
                    self.structs[at].fields.insert(
                        insert,
                        SuperField { key: key.clone(), games: GameMask::default(), per_game: Vec::new(), element: None, list: None },
                    );
                    for v in self.aliases[at].values_mut() {
                        if *v >= insert {
                            *v += 1;
                        }
                    }
                    insert
                }
            };
            self.aliases[at].entry(key.clone()).or_insert(pos);
            for o in olds {
                self.aliases[at].entry(o).or_insert(pos);
            }
            let element = self.schema(game).element_struct(f).filter(|&e| e != u32::MAX);
            let hint = self.structs[at].fields[pos].element;
            let inner = element.map(|e| {
                let p = if path.ends_with(':') { format!("{path}{base}") } else { format!("{path}/{base}") };
                self.walk(game, e, p, hint)
            });
            let field = &mut self.structs[at].fields[pos];
            field.games.insert(game);
            field.per_game.push(GameFieldRef { game, structure: s, field: i as u32 });
            if field.element.is_none() {
                field.element = inner;
            }
            last = Some(pos);
        }
        at
    }

    fn new_struct(&mut self, key: SuperKey, path: &str) -> usize {
        self.structs.push(SuperStruct { key: key.clone(), members: Vec::new(), path: path.to_owned(), fields: Vec::new() });
        self.aliases.push(HashMap::new());
        let at = self.structs.len() - 1;
        self.index.entry(key).or_insert(at);
        at
    }
}

impl Merged {
    /// Merge every group of every game. Later games go first (Halo 3 to H2A),
    /// so the classic games can find their counterparts by path.
    pub fn build(schemas: &[GameSchema]) -> Merged {
        let mut b = Builder {
            schemas,
            structs: Vec::new(),
            index: HashMap::new(),
            placed: HashMap::new(),
            by_path: HashMap::new(),
            aliases: Vec::new(),
        };
        let mut order: Vec<Game> = schemas.iter().map(|s| s.game).collect();
        order.sort_by_key(|g| (g.is_classic(), *g));
        let mut groups: Vec<(String, Vec<(Game, usize)>)> = Vec::new();
        for game in order {
            let schema = b.schema(game);
            let roots: Vec<(String, StructId)> = schema.groups.iter().map(|g| (g.name.clone(), schema.root_struct(g))).collect();
            for (name, root) in roots {
                let at = b.walk(game, root, format!("{name}:"), None);
                match groups.iter_mut().find(|(n, _)| *n == name) {
                    Some((_, v)) => v.push((game, at)),
                    None => groups.push((name, vec![(game, at)])),
                }
            }
        }
        let mut merged = Merged { structs: b.structs, lists: Vec::new(), groups, report: Vec::new() };
        lists::build(&mut merged, schemas);
        merged.report_kind_changes(schemas);
        merged
    }

    /// Fields whose type class changes between games — the refactors a type
    /// needs a declared conversion for.
    fn report_kind_changes(&mut self, schemas: &[GameSchema]) {
        let class = |t: FieldType| -> &'static str {
            if t.is_real() {
                "real"
            } else if t.is_integer() {
                "integer"
            } else if t.is_enum() {
                "enum"
            } else if t.is_flags() {
                "flags"
            } else if t.is_block_index() {
                "block index"
            } else if t.is_string() {
                "string"
            } else {
                t.name()
            }
        };
        let mut lines = Vec::new();
        for s in &self.structs {
            for f in &s.fields {
                let mut classes: Vec<(&str, Game)> = f
                    .per_game
                    .iter()
                    .map(|r| {
                        let schema = schemas.iter().find(|x| x.game == r.game).unwrap();
                        (class(schema.structs[r.structure as usize].fields[r.field as usize].ty), r.game)
                    })
                    .collect();
                classes.sort();
                classes.dedup_by(|a, b| a.0 == b.0);
                if classes.len() > 1 {
                    let desc = classes.iter().map(|(c, g)| format!("{c} ({}…)", g.short())).collect::<Vec<_>>().join(" vs ");
                    let sep = if s.path.ends_with(':') { "" } else { "/" };
                    lines.push(format!("kind change {}{sep}{}: {desc}", s.path, f.key));
                }
            }
        }
        self.report.extend(lines);
    }
}

impl Merged {
    /// A key for each super struct that survives edits to the definitions:
    /// the guid, or `game:struct name` for a struct without one (with
    /// `@path` added where a game reuses the name).
    pub fn stable_keys(&self, schemas: &[GameSchema]) -> Vec<String> {
        let mut keys: Vec<String> = self
            .structs
            .iter()
            .map(|s| match &s.key {
                SuperKey::Guid(g) => g.clone(),
                SuperKey::Local(game, id) => {
                    let schema = schemas.iter().find(|x| x.game == *game).unwrap();
                    format!("{}:{}", game.short(), schema.structs[*id as usize].name)
                }
            })
            .collect();
        let mut count: HashMap<String, usize> = HashMap::new();
        for k in &keys {
            *count.entry(k.clone()).or_default() += 1;
        }
        for (k, s) in keys.iter_mut().zip(&self.structs) {
            if count[k.as_str()] > 1 {
                k.push('@');
                k.push_str(&s.path);
            }
        }
        keys
    }
}

/// The module a struct's types belong in, from the `.cpp` it was compiled in:
/// `…\source\items\weapon_definitions.cpp` → `items/weapon_definitions`
/// (Halo 4's `blofeld\` and Reach's `omaha\` roots dropped).
pub fn module_for_source(source_file: &str) -> Option<String> {
    let path = source_file.replace('\\', "/").to_ascii_lowercase();
    let after = path.rsplit_once("/source/")?.1;
    let after = after.strip_prefix("omaha/").or_else(|| after.strip_prefix("blofeld/")).unwrap_or(after);
    let stem = after.strip_suffix(".cpp").or_else(|| after.strip_suffix(".h")).unwrap_or(after);
    Some(stem.to_owned())
}
