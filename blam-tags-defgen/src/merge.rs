//! Merging one tag group's definitions across games into super structs.
//!
//! From Halo 3 on, a struct is identified across games by its guid (Bungie's
//! persistent identifier), whatever it is called: weapon is
//! `66fbc6ffc84e908860918db9de7c0afa` as H3's `weapon_group`, Reach's
//! `weapon_struct_definition` and H4's `weapon_block_struct`. Halo CE and
//! Halo 2's dumps carry no guids, so their structs join the super struct
//! reached by the same path of field names from the group's root (`barrels`,
//! `barrels/firing effects`); a classic struct at a path no later game has
//! becomes a super struct of its own.
//!
//! A super struct's fields are the union of its games' fields, matched by
//! folded display name (a name used twice in a struct is matched with its
//! occurrence, `name#1`).

use std::collections::HashMap;

use crate::align::is_layout_only;
use crate::definitions::{Field, Group, Struct};
use crate::games::{Game, GameMask};
use crate::names;

/// What identifies a super struct.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SuperKey {
    Guid(String),
    /// A struct only classic games have (or a later struct without a guid),
    /// by the first game that has it and its path from the root.
    Path(Game, String),
}

/// One game's field in a super field.
#[derive(Debug, Clone)]
pub struct GameField {
    pub game: Game,
    /// The game's struct this field belongs to.
    pub structure: String,
    pub index: usize,
    pub kind: String,
    pub display: String,
}

/// A field of a super struct.
#[derive(Debug, Clone)]
pub struct SuperField {
    /// The match key: folded display base, with `#n` for the n-th repeat.
    pub key: String,
    pub games: GameMask,
    pub per_game: Vec<GameField>,
    /// The super struct a struct/block/array field holds, when known.
    pub element: Option<SuperKey>,
}

impl SuperField {
    /// The field kinds the games disagree on, if they do.
    pub fn kinds(&self) -> Vec<&str> {
        let mut k: Vec<&str> = self.per_game.iter().map(|g| g.kind.as_str()).collect();
        k.sort();
        k.dedup();
        k
    }
}

/// One struct across games.
#[derive(Debug, Clone)]
pub struct SuperStruct {
    pub key: SuperKey,
    /// The path from the group root it was first reached at.
    pub path: String,
    /// Each game's struct name.
    pub members: Vec<(Game, String)>,
    pub source_file: Option<String>,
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

/// The merged group.
#[derive(Debug, Default)]
pub struct Merged {
    pub structs: Vec<SuperStruct>,
    index: HashMap<SuperKey, usize>,
    /// Path from the root → super struct, as the later games reached it.
    by_path: HashMap<String, SuperKey>,
}

fn step(field: &Field) -> String {
    names::fold(&names::parse(field.name.as_deref().unwrap_or("")).base)
}

impl Merged {
    pub fn get(&self, key: &SuperKey) -> Option<&SuperStruct> {
        self.index.get(key).map(|i| &self.structs[*i])
    }

    /// Merge every game's definition of a group. Later games go first so
    /// classic games find their paths.
    pub fn build(groups: &[Group]) -> Merged {
        let mut merged = Merged::default();
        let mut order: Vec<&Group> = groups.iter().collect();
        order.sort_by_key(|g| (g.game.is_classic(), g.game));
        for group in order {
            if let Some(root) = group.structs.get(&group.root) {
                merged.walk(group, root, String::new(), &mut Vec::new());
            }
        }
        merged
    }

    fn key_for(&self, group: &Group, s: &Struct, path: &str) -> SuperKey {
        if s.has_guid() {
            return SuperKey::Guid(s.guid.clone());
        }
        if group.game.is_classic() {
            if let Some(k) = self.by_path.get(path) {
                return k.clone();
            }
        }
        SuperKey::Path(group.game, path.to_owned())
    }

    fn walk(&mut self, group: &Group, s: &Struct, path: String, seen: &mut Vec<String>) -> SuperKey {
        let key = self.key_for(group, s, &path);
        if seen.contains(&s.name) {
            return key;
        }
        seen.push(s.name.clone());
        if !group.game.is_classic() {
            self.by_path.entry(path.clone()).or_insert_with(|| key.clone());
        }
        let at = match self.index.get(&key) {
            Some(i) => *i,
            None => {
                self.structs.push(SuperStruct {
                    key: key.clone(),
                    path: path.clone(),
                    members: Vec::new(),
                    source_file: None,
                    fields: Vec::new(),
                });
                self.index.insert(key.clone(), self.structs.len() - 1);
                self.structs.len() - 1
            }
        };
        if self.structs[at].members.iter().any(|(g, _)| *g == group.game) {
            seen.pop();
            return key;
        }
        self.structs[at].members.push((group.game, s.name.clone()));
        if self.structs[at].source_file.is_none() {
            self.structs[at].source_file = s.source_file.clone();
        }
        let mut repeats: HashMap<String, u32> = HashMap::new();
        let mut last_index: Option<usize> = None;
        for (index, field) in s.fields.iter().enumerate() {
            if is_layout_only(&field.kind) {
                continue;
            }
            let base = step(field);
            let n = repeats.entry(base.clone()).or_insert(0);
            let field_key = if *n == 0 { base.clone() } else { format!("{base}#{n}") };
            *n += 1;
            let element = group.element_struct(field).map(|inner| {
                let inner_path = if path.is_empty() { base.clone() } else { format!("{path}/{base}") };
                self.walk(group, inner, inner_path, seen)
            });
            let display = field.name.clone().unwrap_or_default();
            let game_field = GameField { game: group.game, structure: s.name.clone(), index, kind: field.kind.clone(), display };
            let fields = &mut self.structs[at].fields;
            let pos = match fields.iter().position(|f| f.key == field_key) {
                Some(p) => p,
                None => {
                    // A field this game adds goes after the field it follows here.
                    let insert = last_index.map(|l| l + 1).unwrap_or(fields.len()).min(fields.len());
                    fields.insert(insert, SuperField { key: field_key, games: GameMask::default(), per_game: Vec::new(), element: None });
                    insert
                }
            };
            let f = &mut fields[pos];
            f.games.insert(group.game);
            f.per_game.push(game_field);
            if f.element.is_none() {
                f.element = element;
            }
            last_index = Some(pos);
        }
        seen.pop();
        key
    }
}
