//! Attribute macros for `blam-tags-definitions`. Each expands an item from the
//! plan the crate's build script wrote to `$OUT_DIR/plan.json`
//! (`blam_tags_model::plan`):
//!
//! ```ignore
//! #[tag_definition(key = "66fbc6ff…")]   // a super struct, by stable key
//! pub struct WeaponDefinition {}
//!
//! #[tag_flags(list = 898)]              // a super list
//! pub enum WeaponDefinitionFlags {}
//! ```
//!
//! The struct gets every field of every game that has it (an `Option` where
//! only some do) and a `TagStructDecode` impl binding each field by its names
//! in the decoding game; the enum gets its variants in definition order and a
//! `TagOptionList` impl with each game's names and values.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use blam_tags_model::games::{Game, GameMask};
use blam_tags_model::plan::{Plan, PlanField, PlanType};
use proc_macro::TokenStream;
use proc_macro2::{Span, TokenStream as Tokens};
use quote::{format_ident, quote};
use syn::spanned::Spanned;
use syn::{Ident, ItemEnum, ItemStruct, LitInt, LitStr, parse_macro_input};

struct Loaded {
    plan: Plan,
    by_key: HashMap<String, usize>,
}

/// The plan of the crate being compiled, read once per compiler process.
fn plan() -> Result<&'static Loaded, String> {
    static CACHE: OnceLock<Mutex<HashMap<PathBuf, &'static Loaded>>> = OnceLock::new();
    let dir = std::env::var_os("OUT_DIR").ok_or("no OUT_DIR: these macros run inside blam-tags-definitions")?;
    let path = PathBuf::from(dir).join("plan.json");
    let mut cache = CACHE.get_or_init(Default::default).lock().unwrap();
    if let Some(l) = cache.get(&path) {
        return Ok(l);
    }
    let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let plan: Plan = serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    let by_key = plan.structs.iter().enumerate().map(|(i, s)| (s.key.clone(), i)).collect();
    let loaded: &'static Loaded = Box::leak(Box::new(Loaded { plan, by_key }));
    cache.insert(path, loaded);
    Ok(loaded)
}

fn error(span: Span, message: impl std::fmt::Display) -> TokenStream {
    syn::Error::new(span, message.to_string()).into_compile_error().into()
}

fn ident(name: &str) -> Ident {
    match name.strip_prefix("r#") {
        Some(raw) => Ident::new_raw(raw, Span::call_site()),
        None => Ident::new(name, Span::call_site()),
    }
}

fn game_variant(g: Game) -> Ident {
    format_ident!(
        "{}",
        match g {
            Game::Halo1 => "HaloCe",
            Game::Halo2 => "Halo2",
            Game::Halo3 => "Halo3",
            Game::Halo3Odst => "Halo3Odst",
            Game::HaloReach => "HaloReach",
            Game::Halo4 => "Halo4",
            Game::Halo2Amp => "Halo2Amp",
        }
    )
}

fn games_pattern(mask: GameMask) -> Tokens {
    let games = mask.games().map(game_variant);
    quote! { #(::blam_tags_core::game::GameId::#games)|* }
}

fn type_path(module: &[String], name: &str) -> Tokens {
    let segments = module.iter().map(|m| ident(m));
    let name = ident(name);
    quote! { crate:: #(#segments::)* #name }
}

fn field_type(plan: &Plan, f: &PlanField) -> Result<Tokens, String> {
    let inner = match &f.ty {
        PlanType::Plain(t) => syn::parse_str::<syn::Type>(t).map(|t| quote! { #t }).map_err(|e| format!("{t}: {e}"))?,
        PlanType::Struct(s) => {
            let s = &plan.structs[*s as usize];
            type_path(&s.module, &s.type_name)
        }
        PlanType::Vec(s) => {
            let s = &plan.structs[*s as usize];
            let t = type_path(&s.module, &s.type_name);
            quote! { ::std::vec::Vec<#t> }
        }
        PlanType::Enum { list, storage } | PlanType::Flags { list, storage } => {
            let l = &plan.lists[*list as usize];
            let t = type_path(&l.module, &l.type_name);
            let storage = ident(storage);
            if matches!(f.ty, PlanType::Enum { .. }) { quote! { crate::runtime::TagEnum<#t, #storage> } } else { quote! { crate::runtime::TagFlags<#t, #storage> } }
        }
        PlanType::BlockIndex { target: Some(s) } => {
            let s = &plan.structs[*s as usize];
            let t = type_path(&s.module, &s.type_name);
            quote! { crate::runtime::TagBlockIndex<#t> }
        }
        PlanType::BlockIndex { target: None } => quote! { crate::runtime::TagBlockIndex<()> },
        PlanType::Opaque => quote! { crate::runtime::Opaque },
    };
    Ok(if f.games.is_some() { quote! { ::std::option::Option<#inner> } } else { inner })
}

/// `#[tag_definition(key = "…")]` on an empty struct: the super struct with
/// that key.
#[proc_macro_attribute]
pub fn tag_definition(attr: TokenStream, item: TokenStream) -> TokenStream {
    let mut key: Option<String> = None;
    let parser = syn::meta::parser(|meta| {
        if meta.path.is_ident("key") {
            key = Some(meta.value()?.parse::<LitStr>()?.value());
            Ok(())
        } else {
            Err(meta.error("expected `key = \"…\"`"))
        }
    });
    parse_macro_input!(attr with parser);
    let item = parse_macro_input!(item as ItemStruct);
    let Some(key) = key else { return error(item.ident.span(), "missing `key`") };
    if !item.fields.is_empty() {
        return error(item.ident.span(), "hand-declared fields aren't supported yet");
    }
    let loaded = match plan() {
        Ok(l) => l,
        Err(e) => return error(item.ident.span(), e),
    };
    let Some(&index) = loaded.by_key.get(&key) else { return error(item.ident.span(), format!("no struct with key {key:?}")) };
    let plan = &loaded.plan;
    let s = &plan.structs[index];
    let name = &item.ident;
    let vis = &item.vis;
    let doc = format!("{} Games: {}.", s.doc, s.games.describe());
    let mut fields = Vec::new();
    let mut inits = Vec::new();
    let mut encodes = Vec::new();
    // `#[tag(field = "ident", <game> = "name|name2")]` on the struct: that
    // game's names for the field, replacing or adding its binding (`.` binds the
    // enclosing struct, tool's `{.}`).
    let mut overrides: Vec<(String, Game, Vec<String>)> = Vec::new();
    // `#[tag(field = "x", unit = "PerTick")]`: the unit of a real field the
    // markup doesn't give one (runtime fields).
    let mut units: Vec<(String, String)> = Vec::new();
    let mut attrs: Vec<&syn::Attribute> = Vec::new();
    for attr in item.attrs.iter() {
        if !attr.path().is_ident("tag") {
            attrs.push(attr);
            continue;
        }
        let mut field: Option<String> = None;
        let mut unit: Option<String> = None;
        let mut per_game: Vec<(Game, Vec<String>)> = Vec::new();
        let result = attr.parse_nested_meta(|meta| {
            let key = meta.path.get_ident().map(|i| i.to_string()).unwrap_or_default();
            let value = meta.value()?.parse::<LitStr>()?.value();
            if key == "field" {
                field = Some(value);
                return Ok(());
            }
            if key == "unit" {
                const UNITS: [&str; 9] = ["Seconds", "PerSecond", "PerTick", "WorldUnits", "WorldUnitsPerSecond", "WorldUnitsPerSecondSquared", "WorldUnitsPerTick", "Radians", "RadiansPerSecond"];
                if !UNITS.contains(&value.as_str()) {
                    return Err(meta.error(format!("unknown unit `{value}`; one of {}", UNITS.join(", "))));
                }
                unit = Some(value);
                return Ok(());
            }
            match Game::ALL.iter().find(|g| g.short() == key) {
                Some(g) => {
                    // `name` or `name#n` (its n-th repeat), folded as the
                    // runtime keys fields; `.` as is.
                    let key = |n: &str| match n.split_once('#') {
                        _ if n == "." => n.to_owned(),
                        Some((base, repeat)) => format!("{}#{}", blam_tags_model::markup::fold(base), repeat.trim()),
                        None => blam_tags_model::markup::fold(n),
                    };
                    per_game.push((*g, value.split('|').map(key).collect()));
                    Ok(())
                }
                None => Err(meta.error(format!("expected `field` or a game (`halo2`, `halo3`…), not `{key}`"))),
            }
        });
        if let Err(e) = result {
            return e.into_compile_error().into();
        }
        let Some(field) = field else { return error(attr.span(), "missing `field = \"…\"`") };
        if !s.fields.iter().any(|f| f.ident.trim_start_matches("r#") == field) {
            return error(attr.span(), format!("`{}` has no field `{field}`", s.type_name));
        }
        for (g, names) in per_game {
            overrides.push((field.clone(), g, names));
        }
        if let Some(unit) = unit {
            let planned = s.fields.iter().find(|f| f.ident.trim_start_matches("r#") == field).map(|f| &f.ty);
            if !matches!(planned, Some(PlanType::Plain(t)) if t == "f32") {
                return error(attr.span(), format!("`{field}` isn't a plain real; its unit comes from the definitions"));
            }
            units.push((field.clone(), unit));
        }
    }
    for f in &s.fields {
        let ty = match units.iter().find(|(field, _)| *field == f.ident.trim_start_matches("r#")) {
            Some((_, unit)) => {
                let unit = ident(unit);
                if f.games.is_some() { quote! { ::std::option::Option<crate::runtime::#unit> } } else { quote! { crate::runtime::#unit } }
            }
            None => match field_type(plan, f) {
                Ok(t) => t,
                Err(e) => return error(name.span(), e),
            },
        };
        let id = ident(&f.ident);
        let doc = &f.doc;
        fields.push(quote! { #[doc = #doc] pub #id: #ty, });
        let label = f.ident.trim_start_matches("r#");
        // Per game: (names, types, list member).
        let mut bindings: Vec<(Game, Vec<String>, Vec<String>, u32)> = Vec::new();
        for b in &f.bindings {
            for g in b.games.games() {
                bindings.push((g, b.names.clone(), b.types.clone(), b.list_member.unwrap_or(0)));
            }
        }
        for (field, g, names) in overrides.iter().filter(|(field, _, _)| field == label) {
            let _ = field;
            match bindings.iter_mut().find(|b| b.0 == *g) {
                Some(b) => b.1.clone_from(names),
                None => {
                    let (types, member) = bindings.first().map(|b| (b.2.clone(), b.3)).unwrap_or_default();
                    bindings.push((*g, names.clone(), types, member));
                }
            }
        }
        let fallback = bindings.first().cloned();
        let names_arm = |b: &(Game, Vec<String>, Vec<String>, u32)| {
            let g = game_variant(b.0);
            let names = &b.1;
            quote! { ::blam_tags_core::game::GameId::#g => &[#(#names),*], }
        };
        let source_arms: Vec<Tokens> = bindings.iter().map(names_arm).collect();
        let game_arms: Vec<Tokens> = bindings.iter().map(names_arm).collect();
        let type_arms: Vec<Tokens> = bindings
            .iter()
            .map(|b| {
                let g = game_variant(b.0);
                let types = &b.2;
                let member = b.3;
                quote! { ::blam_tags_core::game::GameId::#g => (&[#(#types),*], #member), }
            })
            .collect();
        let (fallback_names, fallback_types, fallback_member) = match &fallback {
            Some(b) => (b.1.clone(), b.2.clone(), b.3),
            None => (Vec::new(), Vec::new(), 0),
        };
        // The games whose shape has the field: its own, and any an override adds.
        let mut present = f.games.unwrap_or(s.games);
        for (field, g, _) in &overrides {
            if field == label {
                present.insert(*g);
            }
        }
        let present_pattern = games_pattern(present);
        let decode = quote! {
            {
                let names: &'static [&'static str] = match cx.source {
                    #(#source_arms)*
                    _ => match cx.game { #(#game_arms)* _ => &[#(#fallback_names),*] },
                };
                let (types, member): (&'static [&'static str], u32) = match cx.game { #(#type_arms)* _ => (&[#(#fallback_types),*], #fallback_member) };
                crate::runtime::decode_field(map, names, types, member, #label, path, cx)
            }
        };
        let value = if f.games.is_some() {
            quote! { match cx.game { #present_pattern => ::std::option::Option::Some(#decode), _ => ::std::option::Option::None } }
        } else {
            decode
        };
        inits.push(quote! { #id: #value, });
        let encode_names: Vec<Tokens> = bindings.iter().map(names_arm).collect();
        let member_arms: Vec<Tokens> = bindings
            .iter()
            .map(|b| {
                let g = game_variant(b.0);
                let member = b.3;
                quote! { ::blam_tags_core::game::GameId::#g => #member, }
            })
            .collect();
        // Only what the target game's shape has: a field only some games have
        // is written for those (and any an override adds); every other field
        // belongs to every game its struct is reached in.
        let gate = if f.games.is_some() { quote! { ::std::matches!(cx.game, #present_pattern) } } else { quote! { true } };
        encodes.push(quote! {
            if #gate {
                let names: &'static [&'static str] = match cx.game { #(#encode_names)* _ => &[#(#fallback_names),*] };
                let member: u32 = match cx.game { #(#member_arms)* _ => #fallback_member };
                crate::runtime::encode_field(s, slots, names, member, &self.#id, #label, path, cx);
            }
        });
    }
    // Halo 2: a tag saved at an old version upgrades on the way in.
    let (upgrade, versioned) = if s.versions.is_empty() {
        (quote! {}, quote! {})
    } else {
        let mut arms = Vec::new();
        let mut variants = Vec::new();
        let mut decodes = Vec::new();
        for v in &s.versions {
            let old = &plan.structs[v.old as usize];
            let old_ty = type_path(&old.module, &old.type_name);
            let n = v.number;
            let variant = format_ident!("V{n}");
            variants.push(quote! { #variant(#old_ty), });
            decodes.push(quote! { ::std::option::Option::Some(#n) => Self::#variant(<#old_ty as crate::runtime::TagStructDecode>::decode_struct(s, path, cx)), });
            let arm = if let Some(f) = &v.ported {
                let f = ident(f);
                quote! { #n => { let old = <#old_ty as crate::runtime::TagStructDecode>::decode_struct(s, path, cx); return crate::upgrades::#f(old, &path.render(), cx); } }
            } else if v.empty {
                quote! { #n => {} }
            } else if v.carried == 0 {
                quote! { #n => {
                    cx.report_upgrade(true, ::std::format!("{}: v{} shares no field with the current version and has no ported upgrade", path.render(), #n));
                    return ::std::default::Default::default();
                } }
            } else {
                let dropped = if v.dropped.is_empty() { String::new() } else { format!(", dropped {}", v.dropped.join(" ")) };
                quote! { #n => cx.report_upgrade(false, ::std::format!("{}: v{} by name{}", path.render(), #n, #dropped)), }
            };
            arms.push(arm);
        }
        let versioned_name = format_ident!("{}Versioned", name);
        let doc = format!("A Halo 2 `{name}` exactly as saved: at its current version or one of its old ones.");
        (
            quote! {
                if ::std::matches!(cx.game, ::blam_tags_core::game::GameId::Halo2) {
                    if let ::std::option::Option::Some(version) = crate::runtime::struct_version(s.name()) {
                        match version { #(#arms)* _ => {} }
                    }
                }
            },
            quote! {
                #[doc = #doc]
                #[derive(::std::fmt::Debug, ::std::clone::Clone)]
                #vis enum #versioned_name { #(#variants)* Current(#name), }

                impl #versioned_name {
                    pub fn decode(s: ::blam_tags_core::TagStruct<'_>, path: &crate::runtime::Path<'_>, cx: &mut crate::runtime::DecodeContext) -> Self {
                        match crate::runtime::struct_version(s.name()) {
                            #(#decodes)*
                            _ => Self::Current(<#name as crate::runtime::TagStructDecode>::decode_struct(s, path, cx)),
                        }
                    }
                }
            },
        )
    };
    quote! {
        #(#attrs)*
        #[doc = #doc]
        #[derive(::std::fmt::Debug, ::std::clone::Clone, ::std::default::Default)]
        #vis struct #name { #(#fields)* }

        #versioned

        impl crate::runtime::TagStructDecode for #name {
            fn decode_struct(s: ::blam_tags_core::TagStruct<'_>, path: &crate::runtime::Path<'_>, cx: &mut crate::runtime::DecodeContext) -> Self {
                #upgrade
                let map = crate::runtime::FieldMap::new::<Self>(s, cx);
                let value = <Self as crate::runtime::TagStructDecode>::decode_fields(&map, path, cx);
                map.finish(path, cx);
                value
            }

            fn decode_fields(map: &crate::runtime::FieldMap<'_>, path: &crate::runtime::Path<'_>, cx: &mut crate::runtime::DecodeContext) -> Self {
                Self { #(#inits)* }
            }
        }

        impl crate::runtime::TagStructEncode for #name {
            fn encode_fields(&self, s: &mut ::blam_tags_core::TagStructMut<'_>, slots: &crate::runtime::FieldSlots, path: &str, cx: &mut crate::runtime::EncodeContext) {
                #(#encodes)*
            }
        }
    }
    .into()
}

fn list_item(attr: TokenStream, item: TokenStream) -> TokenStream {
    let mut list: Option<usize> = None;
    let parser = syn::meta::parser(|meta| {
        if meta.path.is_ident("list") {
            list = Some(meta.value()?.parse::<LitInt>()?.base10_parse()?);
            Ok(())
        } else {
            Err(meta.error("expected `list = N`"))
        }
    });
    parse_macro_input!(attr with parser);
    let item = parse_macro_input!(item as ItemEnum);
    let Some(list) = list else { return error(item.ident.span(), "missing `list`") };
    if !item.variants.is_empty() {
        return error(item.ident.span(), "hand-declared variants aren't supported yet");
    }
    let loaded = match plan() {
        Ok(l) => l,
        Err(e) => return error(item.ident.span(), e),
    };
    let Some(l) = loaded.plan.lists.get(list) else { return error(item.ident.span(), format!("no list {list}")) };
    let name = &item.ident;
    let vis = &item.vis;
    let attrs = &item.attrs;
    let idents: Vec<Ident> = l.variants.iter().map(|v| ident(&v.ident)).collect();
    let docs: Vec<String> = l.variants.iter().map(|v| format!("`{}` ({}).", v.name, v.games.describe())).collect();
    let names: Vec<&str> = l.variants.iter().map(|v| v.name.as_str()).collect();
    let member_names = l.members.iter().map(|m| {
        let pairs = m.names.iter().map(|(n, v)| quote! { (#n, #v) });
        quote! { &[#(#pairs),*] }
    });
    let member_values = l.members.iter().map(|m| {
        let values = &m.values;
        quote! { &[#(#values),*] }
    });
    let kind = if l.flags { "Flags: one variant per bit" } else { "An enum: one variant per option" };
    let games: std::collections::BTreeSet<&str> = l.members.iter().map(|m| m.game.short()).collect();
    let doc = format!("{kind}, in definition order. Games: {}.", games.into_iter().collect::<Vec<_>>().join(", "));
    let index = if idents.is_empty() { quote! { match self {} } } else { quote! { self as u32 } };
    quote! {
        #(#attrs)*
        #[doc = #doc]
        #[derive(::std::fmt::Debug, ::std::clone::Clone, ::std::marker::Copy, ::std::cmp::PartialEq, ::std::cmp::Eq, ::std::hash::Hash)]
        #vis enum #name { #(#[doc = #docs] #idents,)* }

        impl crate::runtime::TagOptionList for #name {
            const VARIANTS: &'static [Self] = &[#(Self::#idents),*];
            const NAMES: &'static [&'static str] = &[#(#names),*];
            const MEMBER_NAMES: &'static [&'static [(&'static str, u32)]] = &[#(#member_names),*];
            const MEMBER_VALUES: &'static [&'static [u32]] = &[#(#member_values),*];
            fn index(self) -> u32 { #index }
        }
    }
    .into()
}

/// `#[tag_enum(list = N)]` on an empty enum: super list `N`'s options.
#[proc_macro_attribute]
pub fn tag_enum(attr: TokenStream, item: TokenStream) -> TokenStream {
    list_item(attr, item)
}

/// `#[tag_flags(list = N)]` on an empty enum: super list `N`'s bits.
#[proc_macro_attribute]
pub fn tag_flags(attr: TokenStream, item: TokenStream) -> TokenStream {
    list_item(attr, item)
}
