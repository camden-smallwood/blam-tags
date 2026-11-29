//! Reading one game's group definition from `definitions/<game>/<group>.json`.
//!
//! Each group file is self-contained: it holds the group's root block and
//! every struct, block, array and option list the root reaches, including the
//! parent groups' structs (`object`, `item`…) inlined as the root's first field.

use std::collections::HashMap;
use std::path::Path;

use serde_json::Value;

use crate::games::Game;

/// One field of a definition struct, as the JSON lists it.
#[derive(Debug, Clone)]
pub struct Field {
    /// The field type (`real`, `block`, `short_enum`…).
    pub kind: String,
    /// The display name with its markup (`ready time:seconds#…`), if any.
    pub name: Option<String>,
    /// The type's argument: a struct/block/array/option-list name, a pad
    /// size, or a tag reference's allowed groups.
    pub definition: Value,
}

impl Field {
    /// The name of the struct, block, array or option list this field
    /// points to, for the kinds that point to one.
    pub fn target(&self) -> Option<&str> {
        self.definition.as_str()
    }
}

/// A definition struct.
#[derive(Debug, Clone)]
pub struct Struct {
    pub name: String,
    /// Bungie's persistent identifier; all zeros in the classic dumps.
    pub guid: String,
    pub size: u32,
    /// `sizeof(…)` text when the tool declared it; names the runtime struct.
    pub size_string: Option<String>,
    /// The `.cpp` the definition was compiled in, when known (H3 onward).
    pub source_file: Option<String>,
    pub fields: Vec<Field>,
}

impl Struct {
    /// Whether the guid identifies the struct across games.
    pub fn has_guid(&self) -> bool {
        !self.guid.bytes().all(|b| b == b'0')
    }
}

/// A block: a list of elements of one struct.
#[derive(Debug, Clone)]
pub struct Block {
    pub structure: String,
    pub max_count: u32,
}

/// An array: a fixed number of elements of one struct.
#[derive(Debug, Clone)]
pub struct Array {
    pub structure: String,
    pub count: u32,
}

/// One game's definition of one tag group.
#[derive(Debug)]
pub struct Group {
    pub game: Game,
    pub name: String,
    /// The root struct's name.
    pub root: String,
    pub structs: HashMap<String, Struct>,
    pub blocks: HashMap<String, Block>,
    pub arrays: HashMap<String, Array>,
    /// Option lists of enums and flags, by name.
    pub options: HashMap<String, Vec<String>>,
}

impl Group {
    /// Read `definitions/<game>/<group>.json`, or `None` when the game has
    /// no such group.
    pub fn load(definitions: &Path, game: Game, group: &str) -> Result<Option<Group>, String> {
        let Some(mut loaded) = Self::load_file(definitions, game, group)? else { return Ok(None) };
        // A group file holds its own structs but not its parent groups'
        // (`biped` references `unit_block_struct` from `unit.json`): merge
        // the parent chain in.
        // `parent_tag` is a group name in some dumps and a group tag
        // (`obje`) in others; `_meta.json`'s `tag_index` maps tags to names.
        let tag_index = Self::tag_index(definitions, game);
        let mut parent = loaded.1.clone();
        let mut guard = 0;
        while let Some(name) = parent.filter(|p| !p.is_empty() && guard < 8) {
            guard += 1;
            let name = tag_index.get(&name).cloned().unwrap_or(name);
            let Some(up) = Self::load_file(definitions, game, &name)? else { break };
            for (k, v) in up.0.structs {
                loaded.0.structs.entry(k).or_insert(v);
            }
            for (k, v) in up.0.blocks {
                loaded.0.blocks.entry(k).or_insert(v);
            }
            for (k, v) in up.0.arrays {
                loaded.0.arrays.entry(k).or_insert(v);
            }
            for (k, v) in up.0.options {
                loaded.0.options.entry(k).or_insert(v);
            }
            parent = up.1;
        }
        Ok(Some(loaded.0))
    }

    /// Group tag → group name, from `definitions/<game>/_meta.json`.
    fn tag_index(definitions: &Path, game: Game) -> HashMap<String, String> {
        let path = definitions.join(game.dir()).join("_meta.json");
        let Ok(text) = std::fs::read_to_string(path) else { return HashMap::new() };
        let Ok(json) = serde_json::from_str::<Value>(&text) else { return HashMap::new() };
        json.get("tag_index")
            .and_then(Value::as_object)
            .map(|m| m.iter().filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_owned()))).collect())
            .unwrap_or_default()
    }

    /// One group file, with its parent group's name.
    fn load_file(definitions: &Path, game: Game, group: &str) -> Result<Option<(Group, Option<String>)>, String> {
        let path = definitions.join(game.dir()).join(format!("{group}.json"));
        if !path.exists() {
            return Ok(None);
        }
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let json: Value = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
        let str_of = |v: &Value, key: &str| v.get(key).and_then(Value::as_str).map(str::to_owned);
        let mut structs = HashMap::new();
        if let Some(map) = json.get("structs").and_then(Value::as_object) {
            for (name, s) in map {
                let fields = s
                    .get("fields")
                    .and_then(Value::as_array)
                    .map(|list| {
                        list.iter()
                            .map(|f| Field {
                                kind: str_of(f, "type").unwrap_or_default(),
                                name: str_of(f, "name"),
                                definition: f.get("definition").cloned().unwrap_or(Value::Null),
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                structs.insert(
                    name.clone(),
                    Struct {
                        name: name.clone(),
                        guid: str_of(s, "guid").unwrap_or_default(),
                        size: s.get("size").and_then(Value::as_u64).unwrap_or(0) as u32,
                        size_string: str_of(s, "size_string"),
                        source_file: str_of(s, "source_file"),
                        fields,
                    },
                );
            }
        }
        let mut blocks = HashMap::new();
        if let Some(map) = json.get("blocks").and_then(Value::as_object) {
            for (name, b) in map {
                blocks.insert(
                    name.clone(),
                    Block {
                        structure: str_of(b, "struct").unwrap_or_default(),
                        max_count: b.get("max_count").and_then(Value::as_u64).unwrap_or(0) as u32,
                    },
                );
            }
        }
        let mut arrays = HashMap::new();
        if let Some(map) = json.get("arrays").and_then(Value::as_object) {
            for (name, a) in map {
                let structure = str_of(a, "struct").or_else(|| str_of(a, "definition")).unwrap_or_default();
                arrays.insert(
                    name.clone(),
                    Array { structure, count: a.get("count").and_then(Value::as_u64).unwrap_or(0) as u32 },
                );
            }
        }
        let mut options = HashMap::new();
        if let Some(map) = json.get("enums_flags").and_then(Value::as_object) {
            for (name, e) in map {
                let list = e
                    .get("options")
                    .and_then(Value::as_array)
                    .map(|o| o.iter().filter_map(Value::as_str).map(str::to_owned).collect())
                    .unwrap_or_default();
                options.insert(name.clone(), list);
            }
        }
        let root_block = str_of(&json, "block").ok_or_else(|| format!("{}: no root block", path.display()))?;
        let root = blocks
            .get(&root_block)
            .map(|b| b.structure.clone())
            .ok_or_else(|| format!("{}: root block {root_block} undefined", path.display()))?;
        let parent = str_of(&json, "parent_tag");
        Ok(Some((Group { game, name: group.to_owned(), root, structs, blocks, arrays, options }, parent)))
    }

    /// The struct a struct, block or array field holds elements of.
    pub fn element_struct(&self, field: &Field) -> Option<&Struct> {
        let target = field.target()?;
        let name = match field.kind.as_str() {
            "struct" => target,
            "block" => self.blocks.get(target)?.structure.as_str(),
            "array" => self.arrays.get(target)?.structure.as_str(),
            _ => return None,
        };
        self.structs.get(name)
    }
}
