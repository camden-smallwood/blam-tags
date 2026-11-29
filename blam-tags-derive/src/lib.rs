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
    quote! { #(::blam_tags::game::GameId::#games)|* }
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
    let attrs = &item.attrs;
    let doc = format!("{} Games: {}.", s.doc, s.games.describe());
    let mut fields = Vec::new();
    let mut inits = Vec::new();
    for f in &s.fields {
        let ty = match field_type(plan, f) {
            Ok(t) => t,
            Err(e) => return error(name.span(), e),
        };
        let id = ident(&f.ident);
        let doc = &f.doc;
        fields.push(quote! { #[doc = #doc] pub #id: #ty, });
        let label = f.ident.trim_start_matches("r#");
        let mut arms = Vec::new();
        for b in &f.bindings {
            let pattern = games_pattern(b.games);
            let names = &b.names;
            let member = b.list_member.unwrap_or(0);
            let call = quote! { crate::runtime::decode_field(&map, &[#(#names),*], #member, #label, path, cx) };
            let value = if f.games.is_some() { quote! { ::std::option::Option::Some(#call) } } else { call };
            arms.push(quote! { #pattern => #value, });
        }
        inits.push(quote! { #id: match cx.game { #(#arms)* _ => ::std::default::Default::default(), }, });
    }
    quote! {
        #(#attrs)*
        #[doc = #doc]
        #[derive(::std::fmt::Debug, ::std::clone::Clone, ::std::default::Default)]
        #vis struct #name { #(#fields)* }

        impl crate::runtime::TagStructDecode for #name {
            fn decode_struct(s: ::blam_tags::TagStruct<'_>, path: &str, cx: &mut crate::runtime::DecodeContext) -> Self {
                let map = crate::runtime::FieldMap::new(s);
                let value = Self { #(#inits)* };
                map.finish(path, cx);
                value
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
