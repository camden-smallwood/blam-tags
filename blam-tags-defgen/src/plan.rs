//! From a merged group to the Rust it becomes: each super struct's type name
//! and module, each field's name and type, and the enums and flags the fields
//! need. [`crate::emit`] writes the result; the report prints it.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::align;
use crate::definitions::{Field, Group};
use crate::games::{Game, GameMask};
use crate::headers::{self, HeaderIndex};
use crate::merge::{GameField, Merged, SuperField, SuperKey, SuperStruct};
use crate::names;

/// The order games lend their names in: Halo 3 first (Ares is the naming
/// source), Reach (faux) next.
const NAME_PRIORITY: [Game; 7] = [Game::Halo3, Game::Halo3Odst, Game::HaloReach, Game::Halo4, Game::Halo2Amp, Game::Halo2, Game::Halo1];

/// A Rust type for a field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RustType {
    Plain(&'static str),
    Struct(SuperKey),
    Vec(SuperKey),
    Enum(String),
    Flags(String),
}

/// One emitted field.
#[derive(Debug, Clone)]
pub struct PlannedField {
    pub rust_name: String,
    pub ty: RustType,
    /// The games the field is decoded for, when not all of the struct's.
    pub games: Option<GameMask>,
    /// The default match key and per-game keys that differ from it.
    pub key: String,
    pub per_game_keys: Vec<(Game, String)>,
    /// Display name, units and per-game kinds, for the doc comment.
    pub doc: String,
    /// Whether Bungie's member name was found.
    pub bungie_named: bool,
}

/// An emitted enum: one variant per option name across the games.
#[derive(Debug, Clone)]
pub struct PlannedEnum {
    pub name: String,
    pub module: String,
    /// `(variant, folded option, games)`.
    pub variants: Vec<(String, String, GameMask)>,
    pub flags: bool,
}

/// One emitted struct.
#[derive(Debug, Clone)]
pub struct PlannedStruct {
    pub key: SuperKey,
    pub type_name: String,
    pub module: String,
    pub games: GameMask,
    pub doc: String,
    pub fields: Vec<PlannedField>,
}

#[derive(Debug, Default)]
pub struct Plan {
    pub structs: Vec<PlannedStruct>,
    pub enums: Vec<PlannedEnum>,
    pub root: Option<SuperKey>,
}

impl Plan {
    pub fn type_name(&self, key: &SuperKey) -> Option<&str> {
        self.structs.iter().find(|s| &s.key == key).map(|s| s.type_name.as_str())
    }

    pub fn module_of(&self, key: &SuperKey) -> Option<&str> {
        self.structs.iter().find(|s| &s.key == key).map(|s| s.module.as_str())
    }
}

/// The type class a field kind decodes as; fields whose games disagree on the
/// class get one field per class.
fn class(kind: &str) -> &'static str {
    match kind {
        "real" | "angle" | "real_fraction" | "real_slider" => "float",
        "char_integer" | "short_integer" | "long_integer" | "byte_integer" | "word_integer" | "dword_integer"
        | "int64_integer" | "qword_integer" | "tag" => "integer",
        "char_enum" | "short_enum" | "long_enum" => "enum",
        "byte_flags" | "word_flags" | "long_flags" => "flags",
        "char_block_index" | "short_block_index" | "long_block_index" | "custom_short_block_index"
        | "custom_long_block_index" => "index",
        "string_id" | "old_string_id" => "string_id",
        "string" | "long_string" => "string",
        "struct" | "block" | "array" => "aggregate",
        "data" => "data",
        other => match other {
            "real_bounds" | "angle_bounds" | "fraction_bounds" => "real_bounds",
            _ => "other",
        },
    }
}

fn integer_type(kinds: &[&str]) -> &'static str {
    let width = kinds
        .iter()
        .map(|k| match *k {
            "char_integer" | "byte_integer" => 1,
            "short_integer" | "word_integer" => 2,
            "int64_integer" | "qword_integer" => 8,
            _ => 4,
        })
        .max()
        .unwrap_or(4);
    let unsigned = kinds.iter().all(|k| matches!(*k, "byte_integer" | "word_integer" | "dword_integer" | "qword_integer" | "tag"));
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

fn plain_type(kind: &str) -> Option<&'static str> {
    Some(match kind {
        "real" | "angle" | "real_fraction" | "real_slider" => "f32",
        "string" | "long_string" => "String",
        "string_id" | "old_string_id" => "StringId",
        "tag_reference" => "TagReference",
        "data" => "Vec<u8>",
        "char_block_index" | "short_block_index" | "long_block_index" | "custom_short_block_index"
        | "custom_long_block_index" => "BlockIndex",
        "real_point_2d" => "math::RealPoint2d",
        "real_point_3d" => "math::RealPoint3d",
        "real_vector_2d" => "math::RealVector2d",
        "real_vector_3d" => "math::RealVector3d",
        "real_quaternion" => "math::RealQuaternion",
        "real_euler_angles_2d" => "math::RealEulerAngles2d",
        "real_euler_angles_3d" => "math::RealEulerAngles3d",
        "real_plane_2d" => "math::RealPlane2d",
        "real_plane_3d" => "math::RealPlane3d",
        "rgb_color" => "math::RgbColor",
        "argb_color" => "math::ArgbColor",
        "real_rgb_color" => "math::RealRgbColor",
        "real_argb_color" => "math::RealArgbColor",
        "real_hsv_color" => "math::RealHsvColor",
        "real_ahsv_color" => "math::RealAhsvColor",
        "short_bounds" => "math::ShortBounds",
        "real_bounds" | "angle_bounds" | "fraction_bounds" => "math::RealBounds",
        "point_2d" => "math::Point2d",
        "rectangle_2d" => "math::Rectangle2d",
        _ => return None,
    })
}

/// Everything the plan needs from the inputs.
pub struct Inputs<'a> {
    pub groups: &'a [Group],
    pub merged: &'a Merged,
    pub ares: &'a HeaderIndex,
    pub faux: &'a HeaderIndex,
}

fn index_for<'a>(game: Game, inputs: &'a Inputs) -> &'a HeaderIndex {
    if game == Game::HaloReach { inputs.faux } else { inputs.ares }
}

fn group_of<'a>(inputs: &'a Inputs, game: Game) -> Option<&'a Group> {
    inputs.groups.iter().find(|g| g.game == game)
}

fn field_of<'a>(inputs: &'a Inputs, gf: &GameField) -> Option<&'a Field> {
    group_of(inputs, gf.game)?.structs.get(&gf.structure)?.fields.get(gf.index)
}

pub fn build(inputs: &Inputs) -> Plan {
    let mut member_names: HashMap<(Game, String, usize), String> = HashMap::new();
    let mut c_names: HashMap<(Game, String), String> = HashMap::new();
    for group in inputs.groups {
        let index = index_for(group.game, inputs);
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
    let mut plan = Plan::default();
    let mut used_types: HashSet<String> = HashSet::new();
    let root_module = inputs.merged.structs.iter().find(|s| s.path.is_empty()).and_then(|s| module_of(s));
    let mut sorted: Vec<&SuperStruct> = inputs.merged.structs.iter().collect();
    sorted.sort_by(|a, b| a.path.cmp(&b.path));
    // Type names first, so fields can name the types they hold.
    let mut type_names: BTreeMap<SuperKey, (String, String)> = BTreeMap::new();
    for s in &sorted {
        let c_name = NAME_PRIORITY.iter().find_map(|g| {
            let member = s.members.iter().find(|(mg, _)| mg == g)?;
            c_names.get(&(*g, member.1.clone()))
        });
        let mut type_name = c_name.map(|c| names::type_name(c)).unwrap_or_else(|| names::type_name(&s.members[0].1));
        if let SuperKey::Path(game, _) = &s.key {
            if !used_types.contains(&type_name) && s.members.len() == 1 && game.is_classic() {
                // A classic-only struct keeps its own name.
            }
        }
        if used_types.contains(&type_name) {
            let suffix = match &s.key {
                SuperKey::Path(g, _) => names::type_name(g.short()),
                SuperKey::Guid(g) => g[..6].to_ascii_uppercase(),
            };
            type_name = format!("{type_name}{suffix}");
        }
        used_types.insert(type_name.clone());
        let module = module_of(s).or_else(|| root_module.clone()).unwrap_or_else(|| "misc".to_owned());
        type_names.insert(s.key.clone(), (type_name, module));
    }
    for s in &sorted {
        let (type_name, module) = type_names[&s.key].clone();
        let all = s.games();
        let mut fields = Vec::new();
        let mut used_fields: HashSet<String> = HashSet::new();
        for f in &s.fields {
            plan_field(inputs, &member_names, &type_names, &type_name, &module, s, f, all, &mut used_fields, &mut fields, &mut plan.enums);
        }
        let members = s.members.iter().map(|(g, n)| format!("{}: `{n}`", g.short())).collect::<Vec<_>>().join(", ");
        let key = match &s.key {
            SuperKey::Guid(g) => format!("guid `{g}`"),
            SuperKey::Path(g, p) => format!("{} only, at `{p}`", g.short()),
        };
        plan.structs.push(PlannedStruct {
            key: s.key.clone(),
            type_name,
            module,
            games: all,
            doc: format!("{members} ({key})."),
            fields,
        });
        if s.path.is_empty() {
            plan.root = Some(s.key.clone());
        }
    }
    plan
}

fn module_of(s: &SuperStruct) -> Option<String> {
    let file = s.source_file.as_deref()?;
    let header = headers::header_for_source(file);
    Some(header.with_extension("").to_string_lossy().replace('\\', "/"))
}

#[allow(clippy::too_many_arguments)]
fn plan_field(
    inputs: &Inputs,
    member_names: &HashMap<(Game, String, usize), String>,
    type_names: &BTreeMap<SuperKey, (String, String)>,
    owner_type: &str,
    module: &str,
    s: &SuperStruct,
    f: &SuperField,
    all: GameMask,
    used: &mut HashSet<String>,
    out: &mut Vec<PlannedField>,
    enums: &mut Vec<PlannedEnum>,
) {
    // Split the games by type class; the class most games use keeps the name.
    let mut by_class: BTreeMap<&'static str, Vec<&GameField>> = BTreeMap::new();
    for gf in &f.per_game {
        by_class.entry(class(&gf.kind)).or_default().push(gf);
    }
    let mut classes: Vec<(&'static str, Vec<&GameField>)> = by_class.into_iter().collect();
    classes.sort_by_key(|(_, v)| std::cmp::Reverse(v.len()));
    for (n, (class, games)) in classes.iter().enumerate() {
        let mut mask = GameMask::default();
        for gf in games {
            mask.insert(gf.game);
        }
        // Only Halo 3 (Ares) and Reach (faux) have their own declarations;
        // another game aligned to Halo 3's would name its new fields after
        // whatever Halo 3 member happens to sit there.
        let bungie = NAME_PRIORITY
            .iter()
            .filter(|g| matches!(g, Game::Halo3 | Game::HaloReach))
            .find_map(|g| {
                let gf = games.iter().find(|gf| gf.game == *g)?;
                member_names.get(&(gf.game, gf.structure.clone(), gf.index)).cloned()
            })
            .filter(|n| !used.contains(&names::snake(n)));
        let display = names::parse(&games[0].display);
        let mut rust_name = names::snake(bungie.as_deref().unwrap_or(&display.base));
        if n > 0 {
            rust_name = format!("{rust_name}_{}", mask.games().map(Game::short).collect::<Vec<_>>().join("_"));
        }
        if used.contains(&rust_name) {
            let base = rust_name.clone();
            let mut n = 2;
            while used.contains(&rust_name) {
                rust_name = format!("{}_{n}", base.trim_start_matches("r#"));
                n += 1;
            }
        }
        used.insert(rust_name.clone());
        let kinds: Vec<&str> = games.iter().map(|g| g.kind.as_str()).collect();
        let ty = match *class {
            "integer" => RustType::Plain(integer_type(&kinds)),
            "aggregate" => match f.element.clone() {
                Some(key) if type_names.contains_key(&key) => {
                    if kinds.iter().any(|k| *k != "struct") {
                        RustType::Vec(key)
                    } else {
                        RustType::Struct(key)
                    }
                }
                _ => RustType::Plain("Vec<u8>"),
            },
            "enum" | "flags" => {
                let enum_name = format!("{owner_type}{}", names::type_name(&rust_name.trim_start_matches("r#")));
                let mut variants: Vec<(String, String, GameMask)> = Vec::new();
                for gf in games {
                    let Some(field) = field_of(inputs, gf) else { continue };
                    let Some(list) = field.target().and_then(|t| group_of(inputs, gf.game)?.options.get(t)) else { continue };
                    for option in list {
                        let base = names::parse(option).base;
                        let folded = names::fold(&base);
                        if folded.is_empty() {
                            continue;
                        }
                        match variants.iter_mut().find(|v| v.1 == folded) {
                            Some(v) => v.2.insert(gf.game),
                            None => {
                                let mut m = GameMask::default();
                                m.insert(gf.game);
                                let mut variant = names::type_name(&names::snake(&base).trim_start_matches("r#").replace('-', "_"));
                                if variant.is_empty() || variant.starts_with(|c: char| c.is_ascii_digit()) {
                                    variant = format!("V{variant}");
                                }
                                while variants.iter().any(|v| v.0 == variant) {
                                    variant.push('_');
                                }
                                variants.push((variant, folded, m));
                            }
                        }
                    }
                }
                enums.push(PlannedEnum { name: enum_name.clone(), module: module.to_owned(), variants, flags: *class == "flags" });
                if *class == "flags" { RustType::Flags(enum_name) } else { RustType::Enum(enum_name) }
            }
            _ => RustType::Plain(plain_type(&games[0].kind).unwrap_or("Vec<u8>")),
        };
        // Per-game keys that differ from the first game's.
        let key = f.key.split('#').next().map(|_| f.key.clone()).unwrap_or_default();
        let per_game_keys = Vec::new();
        let doc = {
            let mut d = display.base.clone();
            if let Some(u) = &display.units {
                d.push_str(&format!(" ({u})"));
            }
            let kinds_doc = games.iter().map(|g| format!("{} {}", g.game.short(), g.kind)).collect::<Vec<_>>().join(", ");
            format!("{d}. {kinds_doc}.")
        };
        out.push(PlannedField {
            rust_name,
            ty,
            games: (mask != all).then_some(mask),
            key,
            per_game_keys,
            doc,
            bungie_named: bungie.is_some(),
        });
        let _ = s;
    }
}
