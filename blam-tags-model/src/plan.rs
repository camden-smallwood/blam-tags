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
use std::fmt::Write as _;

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
    /// Each tag group's root type, per game that has the group.
    pub groups: Vec<(String, Vec<(Game, u32)>)>,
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
    /// Halo 2: the struct's older versions, oldest first.
    pub versions: Vec<PlanVersion>,
}

/// How a Halo 2 tag saved at an old struct version becomes the current type.
/// Halo 2's tool converts each old version with a hand-written proc
/// (`tag_group_loading.cpp`, `fix_old_tag_block_element`); a ported copy is
/// used where one exists, else the path derived here from the definitions:
/// fields by name and `{old}` name, children upgraded through their own
/// versions first.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanVersion {
    pub number: u32,
    /// The old version's own type (`MappingFunctionV0`), a plan struct.
    pub old: u32,
    /// `crate::upgrades::<name>` when a ported proc exists.
    pub ported: Option<String>,
    /// Current fields the old version has.
    pub carried: u32,
    /// The old version's fields no current field takes.
    pub dropped: Vec<String>,
    /// Current fields the old version lacks (left zero).
    pub added: Vec<String>,
    /// The old version took no bytes: the struct didn't exist yet, and zero is
    /// the whole upgrade.
    pub empty: bool,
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
    /// The field's type in these games' definitions (`real`, `word_flags`): a
    /// tag storing it otherwise was saved by an older tool.
    pub types: Vec<String>,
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

/// A struct of exactly one one-byte integer: an element of a byte block.
fn is_byte_block(schema: &GameSchema, s: StructId) -> bool {
    let mut fields = schema.structs[s as usize].fields.iter().filter(|f| !f.ty.is_editor_only() && !f.ty.is_padding());
    matches!((fields.next(), fields.next()), (Some(f), None) if matches!(f.ty, FieldType::CharInteger | FieldType::ByteInteger))
}

fn plain_type(ty: FieldType) -> Option<&'static str> {
    use FieldType as F;
    Some(match ty {
        F::String | F::LongString => "::std::string::String",
        F::StringId | F::OldStringId => "crate::runtime::StringId",
        F::TagReference => "crate::runtime::TagReference",
        F::Data => "crate::runtime::TagData",
        F::Point2d => "::blam_tags_core::math::Point2d",
        F::Rectangle2d => "::blam_tags_core::math::Rectangle2d",
        F::RealPoint2d => "::blam_tags_core::math::RealPoint2d",
        F::RealPoint3d => "::blam_tags_core::math::RealPoint3d",
        F::RealVector2d => "::blam_tags_core::math::RealVector2d",
        F::RealVector3d => "::blam_tags_core::math::RealVector3d",
        F::RealQuaternion => "::blam_tags_core::math::RealQuaternion",
        F::RealEulerAngles2d => "::blam_tags_core::math::RealEulerAngles2d",
        F::RealEulerAngles3d => "::blam_tags_core::math::RealEulerAngles3d",
        F::RealPlane2d => "::blam_tags_core::math::RealPlane2d",
        F::RealPlane3d => "::blam_tags_core::math::RealPlane3d",
        F::RgbColor => "::blam_tags_core::math::RgbColor",
        F::ArgbColor => "::blam_tags_core::math::ArgbColor",
        F::RealRgbColor => "::blam_tags_core::math::RealRgbColor",
        F::RealArgbColor => "::blam_tags_core::math::RealArgbColor",
        F::RealHsvColor => "::blam_tags_core::math::RealHsvColor",
        F::RealAhsvColor => "::blam_tags_core::math::RealAhsvColor",
        F::ShortBounds => "::blam_tags_core::math::ShortBounds",
        F::RealBounds | F::AngleBounds | F::FractionBounds => "::blam_tags_core::math::RealBounds",
        _ => return None,
    })
}

/// A real field's unit, from each game's type and `:units`: an `angle` is
/// stored in radians; a `real` takes its markup's unit. Games without a unit
/// don't decide; games that disagree leave a plain `f32`.
fn unit_type<'a>(fields: impl Iterator<Item = (FieldType, Option<&'a str>)>) -> &'static str {
    let mut found: Option<&'static str> = None;
    for (ty, units) in fields {
        let units = units.map(|u| u.trim().trim_end_matches(['*', '!', '^']).trim().to_ascii_lowercase());
        let unit = match (ty, units.as_deref()) {
            (FieldType::Angle, Some("degrees per second")) => Some("crate::runtime::RadiansPerSecond"),
            (FieldType::Angle, _) => Some("crate::runtime::Radians"),
            (_, Some("seconds" | "second" | "s" | "secs" | "sec")) => Some("crate::runtime::Seconds"),
            (_, Some("world units" | "world unit" | "wu" | "wus")) => Some("crate::runtime::WorldUnits"),
            (_, Some("world units per second" | "wu/s" | "wu per second")) => Some("crate::runtime::WorldUnitsPerSecond"),
            (_, Some("world units per second squared" | "wu/s/s" | "wu/s^2")) => Some("crate::runtime::WorldUnitsPerSecondSquared"),
            (_, Some("wu/tick" | "world units per tick")) => Some("crate::runtime::WorldUnitsPerTick"),
            // A real in degrees isn't an angle: its own unit, so it can't merge
            // with a game that stores the field in radians.
            (_, Some("degrees")) => Some("degrees"),
            _ => None,
        };
        match (found, unit) {
            (_, None) => {}
            (None, Some(u)) => found = Some(u),
            (Some(a), Some(b)) if a == b => {}
            _ => return "f32",
        }
    }
    match found {
        Some(u) if u.starts_with("crate::") => u,
        _ => "f32",
    }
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

/// `ported`: the names of the hand-written upgrade functions
/// (`mapping_function_v0`) in the definitions crate's `src/upgrades`.
pub fn build(schemas: &[GameSchema], merged: &Merged, names: &BungieNames, ported: &HashSet<String>) -> Plan {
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
                        // `clone_from` cannot borrow two slots of `module` at once.
                        let parent = module[s].clone();
                        module[e] = parent;
                    }
                    stack.push(e);
                }
            }
        }
    }
    let mut modules: Vec<Vec<String>> = module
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
            versions: Vec::new(),
        });
    }
    plan_versions(schemas, merged, &super_of, &mut type_names, &mut modules, &mut structs, &mut lists, ported);
    // Lists no field reached through a plain enum/flags type still get a type.
    let lists = lists
        .into_iter()
        .enumerate()
        .map(|(i, l)| l.unwrap_or_else(|| plan_list(schemas, merged, i, format!("List{i}"), vec!["misc".into()])))
        .collect();
    let groups = merged.groups.iter().map(|(name, roots)| (name.clone(), roots.iter().map(|(g, r)| (*g, *r as u32)).collect())).collect();
    Plan { structs, lists, groups }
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
    // Split by class; the class most games use keeps the name. A block of
    // one-byte elements is Halo 2's way to hold a blob, so it is data (the
    // same bytes Halo 3 on keep in a `data` field).
    let class_of = |r: &crate::merge::GameFieldRef| -> &'static str {
        let field = game_field(r);
        let s = schema(r.game);
        if field.ty == FieldType::Block && s.element_struct(field).is_some_and(|e| is_byte_block(s, e)) {
            return "data";
        }
        class(field.ty)
    };
    let mut by_class: BTreeMap<&'static str, Vec<&crate::merge::GameFieldRef>> = BTreeMap::new();
    for r in &f.per_game {
        by_class.entry(class_of(r)).or_default().push(r);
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
            "real" => PlanType::Plain(unit_type(refs.iter().map(|r| game_field(r)).map(|f| (f.ty, f.name.units.as_deref()))).to_owned()),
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
                        // Wide enough for every game's field and for every
                        // variant of the merged list.
                        let count = lists[l].as_ref().unwrap().variants.len();
                        let storage = match (enum_storage(&types), count) {
                            (_, c) if c > 32767 => "i32",
                            ("i8", c) if c > 127 => "i16",
                            (s, _) => s,
                        };
                        PlanType::Enum { list: l as u32, storage: storage.to_owned() }
                    }
                }
                None => PlanType::Plain(integer_type(&types).to_owned()),
            },
            "block flags" => PlanType::Plain("u32".to_owned()),
            "data" => PlanType::Plain("crate::runtime::TagData".to_owned()),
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
            let mut names = vec![if repeat == 0 { base } else { format!("{base}#{repeat}") }];
            for o in &field.name.old_names {
                if o.scope.is_empty()
                    && let Some(n) = &o.name {
                        names.push(fold(n));
                    }
            }
            let list_member = match (&field.def, f.list) {
                (FieldDef::List(id), Some(l)) => merged.lists[l].members.iter().position(|m| m.game == r.game && m.list == *id).map(|p| p as u32),
                _ => None,
            };
            let ty = field.ty.name().to_owned();
            // One binding per name list, list member and type: the type
            // decides how a value is shaped for the game (`Vec::fit`).
            match bindings.iter_mut().find(|b| b.names == names && b.list_member == list_member && b.types == [ty.clone()]) {
                Some(b) => b.games.insert(r.game),
                None => {
                    let mut games = GameMask::default();
                    games.insert(r.game);
                    bindings.push(PlanBinding { games, names, types: vec![ty], list_member });
                }
            }
        }
        let mut doc = display.base.clone();
        if let Some(u) = &display.units {
            let _ = write!(doc, " ({u})");
        }
        let kinds = refs.iter().map(|r| format!("{} {}", r.game.short(), game_field(r).ty.name())).collect::<Vec<_>>().join(", ");
        let _ = write!(doc, ". {kinds}.");
        if let Some(h) = &display.help {
            let _ = write!(doc, "\n\n{h}");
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

/// Halo 2's old struct versions: a type each (`{Current}V{n}`, Halo 2's fields
/// for that version) and, on the current type, how each upgrades.
#[allow(clippy::too_many_arguments)]
fn plan_versions(
    schemas: &[GameSchema],
    merged: &Merged,
    super_of: &HashMap<(Game, StructId), u32>,
    type_names: &mut Vec<String>,
    modules: &mut Vec<Vec<String>>,
    structs: &mut Vec<PlanStruct>,
    lists: &mut [Option<PlanList>],
    ported: &HashSet<String>,
) {
    let Some(h2) = schemas.iter().find(|s| s.game == Game::Halo2) else { return };
    // Every old version whose current struct has a type gets a plan index.
    let mut old_index: HashMap<StructId, u32> = HashMap::new();
    let mut olds: Vec<(StructId, u32, u32)> = Vec::new(); // (old struct, current plan index, version)
    // One version number per current struct: where two group files define a
    // version differently, the first file's stands.
    let mut taken: HashSet<(u32, u32)> = HashSet::new();
    let mut names_used: HashSet<(Vec<String>, String)> = HashSet::new();
    for (i, name) in type_names.iter().enumerate() {
        names_used.insert((modules[i].clone(), name.clone()));
    }
    for (sid, st) in h2.structs.iter().enumerate() {
        let Some((base, number)) = st.version_of else { continue };
        let Some(&current) = super_of.get(&(Game::Halo2, base)) else { continue };
        if !taken.insert((current, number)) {
            continue;
        }
        let index = (type_names.len()) as u32;
        let base_name = format!("{}V{number}", type_names[current as usize]);
        let mut name = base_name.clone();
        let mut k = 2;
        while !names_used.insert((modules[current as usize].clone(), name.clone())) {
            name = format!("{base_name}_{k}");
            k += 1;
        }
        type_names.push(name);
        modules.push(modules[current as usize].clone());
        old_index.insert(sid as StructId, index);
        olds.push((sid as StructId, current, number));
    }
    // Structs only old versions reach (an old version's own blocks): a type
    // each too, in the module of the version that reaches them.
    let mut helpers: Vec<(StructId, u32)> = Vec::new(); // (struct, module source plan index)
    let mut queue: Vec<(StructId, u32)> = olds.iter().map(|&(sid, _, _)| (sid, old_index[&sid])).collect();
    while let Some((sid, from)) = queue.pop() {
        for f in &h2.structs[sid as usize].fields {
            let Some(e) = h2.element_struct(f).filter(|&e| e != u32::MAX) else { continue };
            if super_of.contains_key(&(Game::Halo2, e)) || old_index.contains_key(&e) {
                continue;
            }
            let index = type_names.len() as u32;
            let base_name = type_name(&h2.structs[e as usize].name);
            let module = modules[from as usize].clone();
            let mut name = base_name.clone();
            let mut k = 2;
            while !names_used.insert((module.clone(), name.clone())) {
                name = format!("{base_name}{k}");
                k += 1;
            }
            type_names.push(name);
            modules.push(module);
            old_index.insert(e, index);
            helpers.push((e, index));
            queue.push((e, index));
        }
    }
    let mut list_of: HashMap<u32, usize> = HashMap::new();
    for (i, l) in merged.lists.iter().enumerate() {
        for m in l.members.iter().filter(|m| m.game == Game::Halo2) {
            list_of.entry(m.list).or_insert(i);
        }
    }
    let mut h2_mask = GameMask::default();
    h2_mask.insert(Game::Halo2);
    let mut keys_seen: HashSet<String> = HashSet::new();
    for &(sid, current, number) in &olds {
        let st = &h2.structs[sid as usize];
        let supers = one_game_fields(h2, sid, super_of, &old_index, &list_of, h2_mask);
        let owner = old_index[&sid] as usize;
        let mut used = HashSet::new();
        let mut fields = Vec::new();
        for f in &supers {
            plan_field(schemas, merged, super_of, type_names, modules, owner, f, h2_mask, None, &mut used, &mut fields, lists);
        }
        let mut key = format!("halo2:{}", st.name);
        if !keys_seen.insert(key.clone()) {
            key = format!("{key}#{sid}");
        }
        structs.push(PlanStruct {
            key,
            type_name: type_names[owner].clone(),
            module: modules[owner].clone(),
            games: h2_mask,
            doc: format!("halo2 `{}`: version {number} of `{}`.", st.name, structs[current as usize].type_name),
            fields,
            versions: Vec::new(),
        });
        // The derivation: which current fields the old version supplies.
        let old_keys: HashSet<String> = supers.iter().map(|f| f.key.clone()).collect();
        let current_h2: Vec<(&str, &Vec<String>)> = structs[current as usize]
            .fields
            .iter()
            .filter_map(|f| {
                let b = f.bindings.iter().find(|b| b.games.contains(Game::Halo2))?;
                Some((f.ident.as_str(), &b.names))
            })
            .collect();
        let carried = current_h2.iter().filter(|(_, names)| names.iter().any(|n| old_keys.contains(n))).count() as u32;
        let added = current_h2.iter().filter(|(_, names)| !names.iter().any(|n| old_keys.contains(n))).map(|(i, _)| i.to_string()).collect();
        let taken: HashSet<&String> = current_h2.iter().flat_map(|(_, names)| names.iter()).collect();
        let dropped = supers.iter().filter(|f| !taken.contains(&f.key)).map(|f| f.key.clone()).collect();
        let function = format!("{}_v{number}", snake(&structs[current as usize].type_name.chars().fold(String::new(), |mut acc, c| {
            if c.is_ascii_uppercase() && !acc.is_empty() {
                acc.push(' ');
            }
            acc.push(c);
            acc
        })));
        let version = PlanVersion {
            number,
            old: owner as u32,
            ported: ported.contains(&function).then_some(function),
            carried,
            dropped,
            added,
            empty: st.size == 0,
        };
        let versions = &mut structs[current as usize].versions;
        versions.push(version);
        versions.sort_by_key(|v| v.number);
    }
    for (sid, index) in helpers {
        let st = &h2.structs[sid as usize];
        let supers = one_game_fields(h2, sid, super_of, &old_index, &list_of, h2_mask);
        let mut used = HashSet::new();
        let mut fields = Vec::new();
        for f in &supers {
            plan_field(schemas, merged, super_of, type_names, modules, index as usize, f, h2_mask, None, &mut used, &mut fields, lists);
        }
        let mut key = format!("halo2:{}", st.name);
        if !keys_seen.insert(key.clone()) {
            key = format!("{key}#{sid}");
        }
        // Helpers are pushed after every old version, in order: their plan
        // index is their position.
        debug_assert_eq!(structs.len() as u32, index);
        structs.push(PlanStruct {
            key,
            type_name: type_names[index as usize].clone(),
            module: modules[index as usize].clone(),
            games: h2_mask,
            doc: format!("halo2 `{}`, reached only from old struct versions.", st.name),
            fields,
            versions: Vec::new(),
        });
    }
}

/// A Halo 2 struct's fields as one-game super fields, for types only Halo 2's
/// old versions have.
fn one_game_fields(
    h2: &GameSchema,
    sid: StructId,
    super_of: &HashMap<(Game, StructId), u32>,
    old_index: &HashMap<StructId, u32>,
    list_of: &HashMap<u32, usize>,
    h2_mask: GameMask,
) -> Vec<SuperField> {
    let mut repeats: HashMap<String, u32> = HashMap::new();
    let mut out = Vec::new();
    for (i, f) in h2.structs[sid as usize].fields.iter().enumerate() {
        if f.ty.is_editor_only() || f.ty.is_padding() {
            continue;
        }
        let base = fold(&f.name.base);
        let n = repeats.entry(base.clone()).or_insert(0);
        let key = if *n == 0 { base } else { format!("{base}#{n}") };
        *n += 1;
        let element = h2.element_struct(f).and_then(|e| super_of.get(&(Game::Halo2, e)).or_else(|| old_index.get(&e))).map(|e| *e as usize);
        let list = match f.def {
            FieldDef::List(l) => list_of.get(&l).copied(),
            _ => None,
        };
        out.push(SuperField {
            key,
            games: h2_mask,
            per_game: vec![crate::merge::GameFieldRef { game: Game::Halo2, structure: sid, field: i as u32 }],
            element,
            list,
        });
    }
    out
}
