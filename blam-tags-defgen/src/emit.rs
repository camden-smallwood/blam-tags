//! Writing a [`Plan`] as Rust under `blam-tags/src/definitions/`, one file per
//! Bungie source file (`items/weapon_definitions.rs`), folders with `mod.rs`.
//!
//! Two modes, to compare: `derive` writes the types with `#[derive(TagStruct)]`
//! and `#[tag(…)]` attributes; `direct` writes the same decoding as plain
//! `impl` blocks, with no macro.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

use crate::games::{Game, GameMask};
use crate::merge::SuperKey;
use crate::plan::{Plan, PlannedEnum, PlannedField, PlannedStruct, RustType};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Derive,
    Direct,
}

const BEGIN: &str = "// @generated modules: begin (blam-tags-defgen)";
const END: &str = "// @generated modules: end";

fn module_ident(segment: &str) -> String {
    let s: String = segment.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' }).collect();
    if s.starts_with(|c: char| c.is_ascii_digit()) { format!("m{s}") } else { s }
}

fn module_path(module: &str) -> Vec<String> {
    module.split('/').filter(|s| !s.is_empty()).map(module_ident).collect()
}

fn game_variant(g: Game) -> &'static str {
    match g {
        Game::Halo1 => "HaloCe",
        Game::Halo2 => "Halo2",
        Game::Halo3 => "Halo3",
        Game::Halo3Odst => "Halo3Odst",
        Game::HaloReach => "HaloReach",
        Game::Halo4 => "Halo4",
        Game::Halo2Amp => "Halo2Amp",
    }
}

fn games_pattern(mask: GameMask) -> String {
    mask.games().map(|g| format!("GameId::{}", game_variant(g))).collect::<Vec<_>>().join(" | ")
}

struct Writer<'a> {
    plan: &'a Plan,
    mode: Mode,
}

impl Writer<'_> {
    fn type_path(&self, key: &SuperKey) -> String {
        let name = self.plan.type_name(key).unwrap_or("Unresolved");
        let module = self.plan.module_of(key).unwrap_or("misc");
        format!("crate::definitions::{}::{name}", module_path(module).join("::"))
    }

    fn field_type(&self, f: &PlannedField) -> String {
        let inner = match &f.ty {
            RustType::Plain(t) => (*t).to_owned(),
            RustType::Struct(k) => self.type_path(k),
            RustType::Vec(k) => format!("Vec<{}>", self.type_path(k)),
            RustType::Enum(n) | RustType::Flags(n) => n.clone(),
        };
        if f.games.is_some() { format!("Option<{inner}>") } else { inner }
    }

    fn write_struct(&self, out: &mut String, s: &PlannedStruct) {
        let _ = writeln!(out, "/// {}", s.doc);
        let _ = writeln!(out, "///\n/// Games: {}.", s.games.describe());
        match self.mode {
            Mode::Derive => {
                let _ = writeln!(out, "#[derive(Debug, Clone, Default, TagStruct)]");
            }
            Mode::Direct => {
                let _ = writeln!(out, "#[derive(Debug, Clone, Default)]");
            }
        }
        let _ = writeln!(out, "pub struct {} {{", s.type_name);
        for f in &s.fields {
            let _ = writeln!(out, "    /// {}", f.doc);
            if self.mode == Mode::Derive {
                let mut args = vec![format!("key = {:?}", f.key)];
                if let Some(m) = f.games {
                    args.push(format!("games = {:?}", m.describe()));
                }
                for (g, k) in &f.per_game_keys {
                    args.push(format!("{} = {k:?}", g.short()));
                }
                let _ = writeln!(out, "    #[tag({})]", args.join(", "));
            }
            let _ = writeln!(out, "    pub {}: {},", f.rust_name, self.field_type(f));
        }
        let _ = writeln!(out, "}}\n");
        if self.mode == Mode::Direct {
            let _ = writeln!(out, "impl TagStructDecode for {} {{", s.type_name);
            let _ = writeln!(out, "    fn decode_struct(s: TagStruct<'_>, path: &str, cx: &mut DecodeContext) -> Self {{");
            let _ = writeln!(out, "        let map = FieldMap::new(s);");
            let _ = writeln!(out, "        let value = Self {{");
            for f in &s.fields {
                let label = f.rust_name.trim_start_matches("r#");
                let call = format!("decode_field(&map, {:?}, &join_path(path, {label:?}), cx)", f.key);
                match f.games {
                    None => {
                        let _ = writeln!(out, "            {}: {call},", f.rust_name);
                    }
                    Some(m) => {
                        let _ = writeln!(out, "            {}: match cx.game {{ {} => Some({call}), _ => None }},", f.rust_name, games_pattern(m));
                    }
                }
            }
            let _ = writeln!(out, "        }};\n        map.finish(path, cx);\n        value\n    }}\n}}\n");
        }
    }

    fn write_enum(&self, out: &mut String, e: &PlannedEnum) {
        if e.flags {
            let _ = writeln!(out, "/// Flags; one `bool` per bit name across the games.");
            let _ = writeln!(out, "#[derive(Debug, Clone, Default, PartialEq, Eq{})]", if self.mode == Mode::Derive { ", TagFlags" } else { "" });
            let _ = writeln!(out, "pub struct {} {{", e.name);
            let mut used = BTreeSet::new();
            let mut idents = Vec::new();
            for (variant, folded, games) in &e.variants {
                let mut ident = crate::names::snake(&split_camel(variant));
                while !used.insert(ident.clone()) {
                    ident.push('_');
                }
                let _ = writeln!(out, "    /// {}.", games.describe());
                if self.mode == Mode::Derive {
                    let _ = writeln!(out, "    #[tag(option = {folded:?})]");
                }
                let _ = writeln!(out, "    pub {ident}: bool,");
                idents.push((ident, folded.clone()));
            }
            let _ = writeln!(out, "    /// Set bits no field above names.");
            if self.mode == Mode::Derive {
                let _ = writeln!(out, "    #[tag(unknown)]");
            }
            let _ = writeln!(out, "    pub unrecognized: Vec<String>,\n}}\n");
            if self.mode == Mode::Direct {
                let _ = writeln!(out, "impl TagDecode for {} {{", e.name);
                let _ = writeln!(out, "    fn decode(field: TagField<'_>, path: &str, cx: &mut DecodeContext) -> Self {{");
                let _ = writeln!(out, "        let mut out = Self::default();");
                let _ = writeln!(out, "        let Some(names) = flag_names(field) else {{ cx.report.mismatched.push(path.to_owned()); return out; }};");
                let _ = writeln!(out, "        for name in names {{");
                let _ = writeln!(out, "            match fold(&name).as_str() {{");
                for (ident, folded) in &idents {
                    let _ = writeln!(out, "                {folded:?} => out.{ident} = true,");
                }
                let _ = writeln!(out, "                _ => {{ cx.report.unknown_options.push(format!(\"{{path}}={{name}}\")); out.unrecognized.push(name); }}");
                let _ = writeln!(out, "            }}\n        }}\n        out\n    }}\n}}\n");
            }
            return;
        }
        let _ = writeln!(out, "#[derive(Debug, Clone, Copy, PartialEq, Eq{})]", if self.mode == Mode::Derive { ", TagEnum" } else { "" });
        let _ = writeln!(out, "pub enum {} {{", e.name);
        for (variant, folded, games) in &e.variants {
            let _ = writeln!(out, "    /// {}.", games.describe());
            if self.mode == Mode::Derive {
                let _ = writeln!(out, "    #[tag(option = {folded:?})]");
            }
            let _ = writeln!(out, "    {variant},");
        }
        if self.mode == Mode::Derive {
            let _ = writeln!(out, "    #[tag(unknown)]");
        }
        let _ = writeln!(out, "    /// An option no game above names.\n    Unrecognized,\n}}\n");
        if self.mode == Mode::Direct {
            let first = e.variants.first().map(|v| v.0.as_str()).unwrap_or("Unrecognized");
            let _ = writeln!(out, "impl Default for {} {{\n    fn default() -> Self {{ Self::{first} }}\n}}\n", e.name);
            let _ = writeln!(out, "impl TagDecode for {} {{", e.name);
            let _ = writeln!(out, "    fn decode(field: TagField<'_>, path: &str, cx: &mut DecodeContext) -> Self {{");
            let _ = writeln!(out, "        let Some(name) = option_name(field) else {{ cx.report.unknown_options.push(path.to_owned()); return Self::Unrecognized; }};");
            let _ = writeln!(out, "        match fold(&name).as_str() {{");
            for (variant, folded, _) in &e.variants {
                let _ = writeln!(out, "            {folded:?} => Self::{variant},");
            }
            let _ = writeln!(out, "            _ => {{ cx.report.unknown_options.push(format!(\"{{path}}={{name}}\")); Self::Unrecognized }}");
            let _ = writeln!(out, "        }}\n    }}\n}}\n");
        }
    }
}

/// `WeaponBarrel` → `weapon barrel`, for turning a variant into a field name.
fn split_camel(s: &str) -> String {
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if c.is_ascii_uppercase() && i > 0 {
            out.push(' ');
        }
        out.push(c);
    }
    out
}

/// Write every module of `plan` under `root` (`blam-tags/src/definitions`),
/// and the module declarations into `root/mod.rs` between the markers.
pub fn write(plan: &Plan, root: &Path, mode: Mode) -> Result<Vec<String>, String> {
    let writer = Writer { plan, mode };
    let mut files: BTreeMap<Vec<String>, String> = BTreeMap::new();
    let mut seen_enums = BTreeSet::new();
    for s in &plan.structs {
        let path = module_path(&s.module);
        let text = files.entry(path.clone()).or_default();
        writer.write_struct(text, s);
        for e in plan.enums.iter().filter(|e| e.module == s.module) {
            if seen_enums.insert(e.name.clone()) {
                writer.write_enum(text, e);
            }
        }
    }
    // Every folder declares its children.
    let mut children: BTreeMap<Vec<String>, BTreeSet<String>> = BTreeMap::new();
    for path in files.keys() {
        for i in 0..path.len() {
            children.entry(path[..i].to_vec()).or_default().insert(path[i].clone());
        }
    }
    let prelude = match mode {
        Mode::Derive => "use crate::definitions::{BlockIndex, StringId, TagReference, TagEnum, TagFlags, TagStruct};\n",
        Mode::Direct => "use crate::definitions::*;\nuse crate::game::GameId;\nuse crate::{TagField, TagStruct};\n",
    };
    let header = "// @generated by blam-tags-defgen; do not edit.\n#![allow(unused_imports, clippy::all)]\n\n";
    let mut written = Vec::new();
    for (path, body) in &files {
        let is_folder = children.contains_key(path);
        let file = if is_folder {
            root.join(path.join("/")).join("mod.rs")
        } else {
            root.join(format!("{}.rs", path.join("/")))
        };
        let mut text = format!("{header}{prelude}use crate::math;\n\n");
        if let Some(kids) = children.get(path) {
            for k in kids {
                let _ = writeln!(text, "pub mod {k};");
            }
            text.push('\n');
        }
        text.push_str(body);
        std::fs::create_dir_all(file.parent().unwrap()).map_err(|e| e.to_string())?;
        std::fs::write(&file, text).map_err(|e| format!("{}: {e}", file.display()))?;
        written.push(file.display().to_string());
    }
    // Folders with no types of their own.
    for (path, kids) in &children {
        if path.is_empty() || files.contains_key(path) {
            continue;
        }
        let file = root.join(path.join("/")).join("mod.rs");
        let mut text = String::from("// @generated by blam-tags-defgen; do not edit.\n\n");
        for k in kids {
            let _ = writeln!(text, "pub mod {k};");
        }
        std::fs::create_dir_all(file.parent().unwrap()).map_err(|e| e.to_string())?;
        std::fs::write(&file, text).map_err(|e| e.to_string())?;
        written.push(file.display().to_string());
    }
    // Top-level declarations.
    let mod_rs = root.join("mod.rs");
    let current = std::fs::read_to_string(&mod_rs).map_err(|e| e.to_string())?;
    let decls: String = children.get(&Vec::new()).into_iter().flatten().map(|k| format!("pub mod {k};\n")).collect();
    let block = format!("{BEGIN}\n{decls}{END}\n");
    let updated = match (current.find(BEGIN), current.find(END)) {
        (Some(b), Some(e)) => format!("{}{block}{}", &current[..b], &current[e + END.len() + 1..]),
        _ => format!("{current}\n{block}"),
    };
    std::fs::write(&mod_rs, updated).map_err(|e| e.to_string())?;
    Ok(written)
}
