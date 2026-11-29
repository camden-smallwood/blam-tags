//! The Rust shape of the merged definitions: every super struct's type name,
//! module and fields, every super list's enum. Computed once by
//! `blam-tags-definitions`' build script and read by the macros, which only
//! turn it into tokens.
//!
//! - Types are named after Bungie's C struct (`names.json`), else after a
//!   game's struct name; modules after the `.cpp` the struct was compiled in
//!   (`items/weapon_definitions`), a struct with none taking the module of the
//!   struct that holds it.
//! - A field a type's games don't all have is an `Option`. A field whose type
//!   class changes between games (an enum in Halo CE, a string id later) becomes
//!   one field per class, the class most games use keeping the name.
//! - Enums and flags are plain Rust enums in definition order (the base game's;
//!   see [`crate::merge::lists`]) held as `TagEnum<E, i8|i16|i32>` and
//!   `TagFlags<E, u8|u16|u32|u64|u128>`, the engine's `c_enum` / `c_flags`.
//! - Each game binds a field by its own folded base name (`#n` for its n-th
//!   repeat) and its `{old}` names.

use std::collections::{BTreeMap, HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::games::{Game, GameMask};
use crate::markup::fold;
use crate::merge::{Merged, SuperField, module_for_source};
use crate::naming::{snake, type_name};
use crate::schema::{FieldDef, FieldType, GameSchema, StructId};

/// Bungie's names, as `names.json` holds them.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct BungieNames {
    #[serde(default)]
    pub structs: BTreeMap<String, BungieStruct>,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct BungieStruct {
    pub c_name: Option<String>,
    #[serde(default)]
    pub fields: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Plan {
    pub structs: Vec<PlanStruct>,
    pub lists: Vec<PlanList>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanStruct {
    /// The stable key (guid, or `game:struct`), as `#[tag_definition(key = …)]` names it.
    pub key: String,
    pub type_name: String,
    /// Module path segments under the definitions crate.
    pub module: Vec<String>,
    pub games: GameMask,
    pub doc: String,
    pub fields: Vec<PlanField>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanField {
    pub ident: String,
    pub ty: PlanType,
    /// Set when only some of the struct's games have the field.
    pub games: Option<GameMask>,
    pub doc: String,
    /// How each game finds the field in a tag.
    pub bindings: Vec<PlanBinding>,
}

/// The names a game's field goes by in a tag: its own folded base (with `#n`
/// for its n-th repeat) first, then its `{old}` names.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanBinding {
    pub games: GameMask,
    pub names: Vec<String>,
    /// For an enum or flags field: which member of the super list this game's
    /// field uses.
    pub list_member: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlanType {
    /// A Rust type the runtime decodes directly (`f32`, `i16`, `StringId`,
    /// `TagReference`, `math::RealPoint3d`…).
    Plain(String),
    /// An inline struct: the super struct.
    Struct(u32),
    /// A block or array (or a game's inline struct where others use a block).
    Vec(u32),
    Enum { list: u32, storage: String },
    Flags { list: u32, storage: String },
    /// A block index, typed by the super struct of its block when every game
    /// agrees on one.
    BlockIndex { target: Option<u32> },
    /// Not decoded yet (resources, interops, vertex buffers): kept as a
    /// placeholder so the field exists.
    Opaque,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanList {
    pub type_name: String,
    pub module: Vec<String>,
    pub flags: bool,
    pub variants: Vec<PlanVariant>,
    /// Per member (game list): folded option names and old names → variant,
    /// and each value (index or bit) → variant.
    pub members: Vec<PlanListMember>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanVariant {
    pub ident: String,
    pub name: String,
    pub games: GameMask,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanListMember {
    pub game: Game,
    pub names: Vec<(String, u32)>,
    pub values: Vec<u32>,
}

impl PlanList {
    /// The storage integer: wide enough for every variant (flags) or value (enums).
    pub fn flags_storage(&self) -> &'static str {
        match self.variants.len() {
            0..=8 => "u8",
            9..=16 => "u16",
            17..=32 => "u32",
            33..=64 => "u64",
            _ => "u128",
        }
    }
}

fn module_ident(segment: &str) -> String {
    let s: String = segment.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' }).collect();
    let s = if s.starts_with(|c: char| c.is_ascii_digit()) { format!("m{s}") } else { s };
    match s.as_str() {
        "self" | "super" | "crate" | "mod" | "type" | "impl" | "match" | "move" | "use" | "where" | "fn" | "struct" | "enum" => format!("{s}_"),
        _ => s,
    }
}

/// The order games lend display names and types in.
const PRIORITY: [Game; 7] = [Game::Halo3, Game::Halo3Odst, Game::HaloReach, Game::Halo4, Game::Halo2Amp, Game::Halo2, Game::Halo1];

fn class(ty: FieldType) -> &'static str {
    use FieldType as F;
    if ty.is_real() {
        "real"
    } else if ty.is_integer() {
        "integer"
    } else if ty.is_enum() {
        "enum"
    } else if ty.is_flags() {
        "flags"
    } else if ty.is_block_flags() {
        "block flags"
    } else if ty.is_block_index() {
        "block index"
    } else if matches!(ty, F::StringId | F::OldStringId) {
        "string id"
    } else if matches!(ty, F::String | F::LongString) {
        "string"
    } else if matches!(ty, F::Struct | F::Block | F::Array) {
        "aggregate"
    } else if matches!(ty, F::RealBounds | F::AngleBounds | F::FractionBounds) {
        "real bounds"
    } else {
        ty.name()
    }
}

fn plain_type(ty: FieldType) -> Option<&'static str> {
    use FieldType as F;
    Some(match ty {
        F::String | F::LongString => "::std::string::String",
        F::StringId | F::OldStringId => "crate::runtime::StringId",
        F::TagReference => "crate::runtime::TagReference",
        F::Data => "crate::runtime::TagData",
        F::Point2d => "::blam_tags::math::Point2d",
        F::Rectangle2d => "::blam_tags::math::Rectangle2d",
        F::RealPoint2d => "::blam_tags::math::RealPoint2d",
        F::RealPoint3d => "::blam_tags::math::RealPoint3d",
        F::RealVector2d => "::blam_tags::math::RealVector2d",
        F::RealVector3d => "::blam_tags::math::RealVector3d",
        F::RealQuaternion => "::blam_tags::math::RealQuaternion",
        F::RealEulerAngles2d => "::blam_tags::math::RealEulerAngles2d",
        F::RealEulerAngles3d => "::blam_tags::math::RealEulerAngles3d",
        F::RealPlane2d => "::blam_tags::math::RealPlane2d",
        F::RealPlane3d => "::blam_tags::math::RealPlane3d",
        F::RgbColor => "::blam_tags::math::RgbColor",
        F::ArgbColor => "::blam_tags::math::ArgbColor",
        F::RealRgbColor => "::blam_tags::math::RealRgbColor",
        F::RealArgbColor => "::blam_tags::math::RealArgbColor",
        F::RealHsvColor => "::blam_tags::math::RealHsvColor",
        F::RealAhsvColor => "::blam_tags::math::RealAhsvColor",
        F::ShortBounds => "::blam_tags::math::ShortBounds",
        F::RealBounds | F::AngleBounds | F::FractionBounds => "::blam_tags::math::RealBounds",
        F::Pointer | F::NonCacheRuntimeValue => "u32",
        _ => return None,
    })
}

fn integer_type(types: &[FieldType]) -> &'static str {
    use FieldType as F;
    let width = types
        .iter()
        .map(|t| match t {
            F::CharInteger | F::ByteInteger => 1,
            F::ShortInteger | F::WordInteger => 2,
            F::Int64Integer | F::QwordInteger => 8,
            _ => 4,
        })
        .max()
        .unwrap_or(4);
    let unsigned = types.iter().all(|t| matches!(t, F::ByteInteger | F::WordInteger | F::DwordInteger | F::QwordInteger | F::Tag));
    match (width, unsigned) {
        (1, true) => "u8",
        (1, false) => "i8",
        (2, true) => "u16",
        (2, false) => "i16",
        (8, true) => "u64",
        (8, false) => "i64",
        (_, true) => "u32",
        (_, false) => "i32",
    }
}

fn enum_storage(types: &[FieldType]) -> &'static str {
    let width = types
        .iter()
        .map(|t| match t {
            FieldType::CharEnum => 1,
            FieldType::ShortEnum => 2,
            _ => 4,
        })
        .max()
        .unwrap_or(2);
    match width {
        1 => "i8",
        2 => "i16",
        _ => "i32",
    }
}

fn camel(text: &str) -> String {
    type_name(&snake(text).trim_start_matches("r#").replace('-', "_"))
}

pub fn build(schemas: &[GameSchema], merged: &Merged, names: &BungieNames) -> Plan {
    let schema = |g: Game| schemas.iter().find(|s| s.game == g).expect("schema");
    let keys = merged.stable_keys(schemas);
    let mut super_of: HashMap<(Game, StructId), u32> = HashMap::new();
    for (i, s) in merged.structs.iter().enumerate() {
        for (g, id) in &s.members {
            super_of.insert((*g, *id), i as u32);
        }
    }

    // Modules: from a member's source file, else the holding struct's.
    let mut module: Vec<Option<String>> = merged
        .structs
        .iter()
        .map(|s| {
            PRIORITY.iter().find_map(|g| {
                let (_, id) = s.members.iter().find(|(mg, _)| mg == g)?;
                module_for_source(schema(*g).structs[*id as usize].source_file.as_deref()?)
            })
        })
        .collect();
    for (group, roots) in &merged.groups {
        let mut stack: Vec<usize> = roots.iter().map(|(_, r)| *r).collect();
        for &r in &stack {
            if module[r].is_none() {
                module[r] = Some(format!("classic/{group}"));
            }
        }
        let mut seen = HashSet::new();
        while let Some(s) = stack.pop() {
            if !seen.insert(s) {
                continue;
            }
            for f in &merged.structs[s].fields {
                if let Some(e) = f.element {
                    if module[e].is_none() {
                        module[e] = module[s].clone();
                    }
                    stack.push(e);
                }
            }
        }
    }
    let modules: Vec<Vec<String>> = module
        .iter()
        .map(|m| m.as_deref().unwrap_or("misc").split('/').filter(|x| !x.is_empty()).map(module_ident).collect())
        .collect();

    // Type names, unique per module.
    let mut used: HashSet<(Vec<String>, String)> = HashSet::new();
    let mut type_names = Vec::with_capacity(merged.structs.len());
    for (i, s) in merged.structs.iter().enumerate() {
        let c = names.structs.get(&keys[i]).and_then(|b| b.c_name.clone());
        let base = c.map(|c| type_name(&c)).unwrap_or_else(|| {
            let name = PRIORITY
                .iter()
                .find_map(|g| s.members.iter().find(|(mg, _)| mg == g).map(|(g, id)| schema(*g).structs[*id as usize].name.clone()))
                .unwrap_or_default();
            type_name(&name)
        });
        let base = if base.is_empty() || base.starts_with(|c: char| c.is_ascii_digit()) { format!("T{base}") } else { base };
        let mut name = base.clone();
        let mut n = 2;
        while !used.insert((modules[i].clone(), name.clone())) {
            name = format!("{base}{n}");
            n += 1;
        }
        type_names.push(name);
    }

    let mut lists: Vec<Option<PlanList>> = vec![None; merged.lists.len()];
    let mut structs = Vec::with_capacity(merged.structs.len());
    for (i, s) in merged.structs.iter().enumerate() {
        let all = s.games();
        let bungie = names.structs.get(&keys[i]);
        let mut used_idents: HashSet<String> = HashSet::new();
        let mut fields = Vec::new();
        for f in &s.fields {
            plan_field(schemas, merged, &super_of, &type_names, &modules, i, f, all, bungie, &mut used_idents, &mut fields, &mut lists);
        }
        let members = s
            .members
            .iter()
            .map(|(g, id)| format!("{} `{}`", g.short(), schema(*g).structs[*id as usize].name))
            .collect::<Vec<_>>()
            .join(", ");
        structs.push(PlanStruct {
            key: keys[i].clone(),
            type_name: type_names[i].clone(),
            module: modules[i].clone(),
            games: all,
            doc: format!("{members}."),
            fields,
        });
    }
    // Lists no field reached through a plain enum/flags type still get a type.
    let lists = lists
        .into_iter()
        .enumerate()
        .map(|(i, l)| l.unwrap_or_else(|| plan_list(schemas, merged, i, format!("List{i}"), vec!["misc".into()])))
        .collect();
    Plan { structs, lists }
}

#[allow(clippy::too_many_arguments)]
fn plan_field(
    schemas: &[GameSchema],
    merged: &Merged,
    super_of: &HashMap<(Game, StructId), u32>,
    type_names: &[String],
    modules: &[Vec<String>],
    owner: usize,
    f: &SuperField,
    all: GameMask,
    bungie: Option<&BungieStruct>,
    used: &mut HashSet<String>,
    out: &mut Vec<PlanField>,
    lists: &mut [Option<PlanList>],
) {
    let schema = |g: Game| schemas.iter().find(|s| s.game == g).expect("schema");
    let game_field = |r: &crate::merge::GameFieldRef| &schema(r.game).structs[r.structure as usize].fields[r.field as usize];
    // Split by class; the class most games use keeps the name.
    let mut by_class: BTreeMap<&'static str, Vec<&crate::merge::GameFieldRef>> = BTreeMap::new();
    for r in &f.per_game {
        by_class.entry(class(game_field(r).ty)).or_default().push(r);
    }
    let mut classes: Vec<_> = by_class.into_iter().collect();
    classes.sort_by_key(|(_, v)| std::cmp::Reverse(v.len()));
    for (n, (class, refs)) in classes.iter().enumerate() {
        let mut mask = GameMask::default();
        for r in refs {
            mask.insert(r.game);
        }
        let first = PRIORITY.iter().find_map(|g| refs.iter().find(|r| r.game == *g)).copied().unwrap_or(refs[0]);
        let display = &game_field(first).name;
        let from_bungie = bungie.and_then(|b| b.fields.get(&f.key)).map(|m| snake(m)).filter(|m| !used.contains(m));
        let mut ident = from_bungie.unwrap_or_else(|| snake(&display.base));
        if n > 0 {
            ident = format!("{}_{}", ident.trim_start_matches("r#"), mask.games().map(Game::short).collect::<Vec<_>>().join("_"));
        }
        if used.contains(&ident) {
            let base = ident.trim_start_matches("r#").to_owned();
            let mut k = 2;
            while used.contains(&ident) {
                ident = format!("{base}_{k}");
                k += 1;
            }
        }
        used.insert(ident.clone());
        let types: Vec<FieldType> = refs.iter().map(|r| game_field(r).ty).collect();
        let ty = match *class {
            "integer" => PlanType::Plain(integer_type(&types).to_owned()),
            "real" => PlanType::Plain("f32".to_owned()),
            "aggregate" => match f.element {
                Some(e) if types.iter().all(|t| *t == FieldType::Struct) => PlanType::Struct(e as u32),
                Some(e) => PlanType::Vec(e as u32),
                None => PlanType::Opaque,
            },
            "enum" | "flags" => match f.list {
                Some(l) => {
                    if lists[l].is_none() {
                        let name = format!("{}{}", type_names[owner], camel(&ident));
                        lists[l] = Some(plan_list(schemas, merged, l, name, modules[owner].clone()));
                    }
                    if *class == "flags" {
                        let storage = lists[l].as_ref().unwrap().flags_storage().to_owned();
                        PlanType::Flags { list: l as u32, storage }
                    } else {
                        PlanType::Enum { list: l as u32, storage: enum_storage(&types).to_owned() }
                    }
                }
                None => PlanType::Plain(integer_type(&types).to_owned()),
            },
            "block flags" => PlanType::Plain("u32".to_owned()),
            "block index" => {
                let mut targets = refs.iter().map(|r| {
                    let s = schema(r.game);
                    match &game_field(r).def {
                        FieldDef::IndexedBlock { block: Some(b), .. } => super_of.get(&(r.game, s.blocks[*b as usize].structure)).copied(),
                        _ => None,
                    }
                });
                let first = targets.next().flatten();
                let agree = first.is_some() && targets.all(|t| t == first);
                PlanType::BlockIndex { target: if agree { first } else { None } }
            }
            _ => match plain_type(game_field(first).ty) {
                Some(t) => PlanType::Plain(t.to_owned()),
                None => PlanType::Opaque,
            },
        };
        // Bindings: each game's own name with its repeat number, plus old names.
        let mut bindings: Vec<PlanBinding> = Vec::new();
        for r in refs {
            let s = &schema(r.game).structs[r.structure as usize];
            let field = &s.fields[r.field as usize];
            let base = fold(&field.name.base);
            let repeat = s.fields[..r.field as usize]
                .iter()
                .filter(|x| !x.ty.is_editor_only() && !x.ty.is_padding() && fold(&x.name.base) == base)
                .count();
            let mut names = vec![if repeat == 0 { base.clone() } else { format!("{base}#{repeat}") }];
            for o in &field.name.old_names {
                if o.scope.is_empty() {
                    if let Some(n) = &o.name {
                        names.push(fold(n));
                    }
                }
            }
            let list_member = match (&field.def, f.list) {
                (FieldDef::List(id), Some(l)) => merged.lists[l].members.iter().position(|m| m.game == r.game && m.list == *id).map(|p| p as u32),
                _ => None,
            };
            match bindings.iter_mut().find(|b| b.names == names && b.list_member == list_member) {
                Some(b) => b.games.insert(r.game),
                None => {
                    let mut games = GameMask::default();
                    games.insert(r.game);
                    bindings.push(PlanBinding { games, names, list_member });
                }
            }
        }
        let mut doc = display.base.clone();
        if let Some(u) = &display.units {
            doc.push_str(&format!(" ({u})"));
        }
        let kinds = refs.iter().map(|r| format!("{} {}", r.game.short(), game_field(r).ty.name())).collect::<Vec<_>>().join(", ");
        doc.push_str(&format!(". {kinds}."));
        if let Some(h) = &display.help {
            doc.push_str(&format!("\n\n{h}"));
        }
        out.push(PlanField { ident, ty, games: (mask != all).then_some(mask), doc, bindings });
    }
}

fn plan_list(schemas: &[GameSchema], merged: &Merged, l: usize, type_name: String, module: Vec<String>) -> PlanList {
    let schema = |g: Game| schemas.iter().find(|s| s.game == g).expect("schema");
    let list = &merged.lists[l];
    let mut used = HashSet::new();
    let variants = list
        .options
        .iter()
        .enumerate()
        .map(|(i, o)| {
            let mut ident = camel(&o.name);
            if ident.is_empty() || ident.starts_with(|c: char| c.is_ascii_digit()) {
                ident = format!("V{i}{ident}");
            }
            if matches!(ident.as_str(), "Self" | "Unrecognized") {
                ident.push('_');
            }
            while !used.insert(ident.clone()) {
                ident = format!("{ident}{i}");
            }
            PlanVariant { ident, name: o.name.clone(), games: o.games }
        })
        .collect();
    let members = list
        .members
        .iter()
        .map(|m| {
            let options = &schema(m.game).lists[m.list as usize].options;
            let mut names = Vec::new();
            for (value, o) in options.iter().enumerate() {
                let v = m.map[value];
                let key = fold(&o.base);
                if !key.is_empty() {
                    names.push((key, v));
                }
                for old in o.old_names.iter().filter_map(|x| x.name.as_deref()) {
                    names.push((fold(old), v));
                }
            }
            PlanListMember { game: m.game, names, values: m.map.clone() }
        })
        .collect();
    PlanList { type_name, module, flags: list.flags, variants, members }
}
