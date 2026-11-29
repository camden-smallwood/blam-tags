//! Derive macros for blam-tags' compiled definitions
//! (`blam_tags::definitions`). Each binds a tag's values to a cross-game type
//! **by name**: a field by its folded display name, an enum or flags option by
//! its folded option name, with per-game names where a game renamed one.
//!
//! ```ignore
//! #[derive(Debug, Clone, Default, TagStruct)]
//! pub struct WeaponBarrelDefinition {
//!     #[tag(key = "roundspershot")]
//!     pub rounds_per_shot: i16,
//!     // Only in these games: `None` elsewhere.
//!     #[tag(key = "firstpersonoffset", games = "halo3+halo3odst+haloreach+halo4+halo2amp")]
//!     pub first_person_offset: Option<Vec<WeaponBarrelFirstPersonOffset>>,
//!     // Named differently in one game.
//!     #[tag(key = "barrelspinscale", halo1 = "spinscale")]
//!     pub barrel_spin_scale: f32,
//! }
//!
//! #[derive(Debug, Clone, Copy, PartialEq, Eq, TagEnum)]
//! pub enum BarrelPredictionType {
//!     #[tag(option = "none")]
//!     None,
//!     #[tag(option = "continuous")]
//!     Continuous,
//!     #[tag(unknown)]
//!     Unknown,
//! }
//!
//! #[derive(Debug, Clone, Default, TagFlags)]
//! pub struct WeaponDefinitionFlags {
//!     #[tag(option = "mustbereadied")]
//!     pub must_be_readied: bool,
//!     #[tag(unknown)]
//!     pub unknown: Vec<String>,
//! }
//! ```
//!
//! Game names in attributes: `halo1`, `halo2`, `halo3`, `halo3odst`,
//! `haloreach`, `halo4`, `halo2amp`.

use proc_macro::TokenStream;
use proc_macro2::TokenStream as Tokens;
use quote::quote;
use syn::{Data, DeriveInput, Fields, LitStr, parse_macro_input, spanned::Spanned};

const GAMES: [(&str, &str); 7] = [
    ("halo1", "HaloCe"),
    ("halo2", "Halo2"),
    ("halo3", "Halo3"),
    ("halo3odst", "Halo3Odst"),
    ("haloreach", "HaloReach"),
    ("halo4", "Halo4"),
    ("halo2amp", "Halo2Amp"),
];

fn game_variant(short: &str, span: proc_macro2::Span) -> syn::Result<syn::Ident> {
    GAMES
        .iter()
        .find(|(s, _)| *s == short)
        .map(|(_, v)| syn::Ident::new(v, span))
        .ok_or_else(|| syn::Error::new(span, format!("unknown game `{short}`")))
}

/// The parsed `#[tag(…)]` of a field or variant.
#[derive(Default)]
struct TagAttr {
    key: Option<String>,
    games: Option<Vec<String>>,
    per_game: Vec<(String, String)>,
    unknown: bool,
}

fn tag_attr(attrs: &[syn::Attribute]) -> syn::Result<TagAttr> {
    let mut out = TagAttr::default();
    for attr in attrs.iter().filter(|a| a.path().is_ident("tag")) {
        attr.parse_nested_meta(|meta| {
            let name = meta.path.get_ident().map(|i| i.to_string()).unwrap_or_default();
            match name.as_str() {
                "unknown" => out.unknown = true,
                "key" | "option" => out.key = Some(meta.value()?.parse::<LitStr>()?.value()),
                "games" => {
                    let list = meta.value()?.parse::<LitStr>()?.value();
                    out.games = Some(list.split('+').map(str::to_owned).collect());
                }
                other if GAMES.iter().any(|(g, _)| *g == other) => {
                    let key = meta.value()?.parse::<LitStr>()?.value();
                    out.per_game.push((other.to_owned(), key));
                }
                other => return Err(meta.error(format!("unknown `tag` argument `{other}`"))),
            }
            Ok(())
        })?;
    }
    Ok(out)
}

/// `match cx.game { Game::X => "alt", _ => "key" }` for a field's or
/// option's name in the decoding game.
fn key_for_game(attr: &TagAttr, default: &str, span: proc_macro2::Span) -> syn::Result<Tokens> {
    let mut arms = Vec::new();
    for (game, key) in &attr.per_game {
        let v = game_variant(game, span)?;
        arms.push(quote! { ::blam_tags::game::GameId::#v => #key, });
    }
    Ok(quote! { match cx.game { #(#arms)* _ => #default } })
}

fn games_pattern(games: &[String], span: proc_macro2::Span) -> syn::Result<Tokens> {
    let variants = games.iter().map(|g| game_variant(g, span)).collect::<syn::Result<Vec<_>>>()?;
    Ok(quote! { #(::blam_tags::game::GameId::#variants)|* })
}

/// Decode a struct field by field, each bound by name (see the crate docs).
#[proc_macro_derive(TagStruct, attributes(tag))]
pub fn derive_tag_struct(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    struct_impl(&input).unwrap_or_else(syn::Error::into_compile_error).into()
}

fn struct_impl(input: &DeriveInput) -> syn::Result<Tokens> {
    let name = &input.ident;
    let Data::Struct(data) = &input.data else {
        return Err(syn::Error::new(input.span(), "TagStruct is for structs"));
    };
    let Fields::Named(fields) = &data.fields else {
        return Err(syn::Error::new(input.span(), "TagStruct needs named fields"));
    };
    let mut inits = Vec::new();
    for field in &fields.named {
        let ident = field.ident.as_ref().expect("named");
        let attr = tag_attr(&field.attrs)?;
        let span = field.span();
        let default_key = attr.key.clone().unwrap_or_else(|| ident.to_string().replace('_', ""));
        let key = key_for_game(&attr, &default_key, span)?;
        let label = ident.to_string();
        let path = quote! { &if path.is_empty() { #label.to_owned() } else { format!("{}/{}", path, #label) } };
        let init = match &attr.games {
            None => quote! { ::blam_tags::definitions::decode_field(&map, #key, #path, cx) },
            Some(games) => {
                let pattern = games_pattern(games, span)?;
                quote! {
                    match cx.game {
                        #pattern => Some(::blam_tags::definitions::decode_field(&map, #key, #path, cx)),
                        _ => None,
                    }
                }
            }
        };
        inits.push(quote! { #ident: #init, });
    }
    Ok(quote! {
        impl ::blam_tags::definitions::TagStructDecode for #name {
            fn decode_struct(
                s: ::blam_tags::TagStruct<'_>,
                path: &str,
                cx: &mut ::blam_tags::definitions::DecodeContext,
            ) -> Self {
                let map = ::blam_tags::definitions::FieldMap::new(s);
                let value = Self { #(#inits)* };
                map.finish(path, cx);
                value
            }
        }
    })
}

/// Decode an enum field by its option name; an option no variant names
/// decodes as the `#[tag(unknown)]` variant and is reported.
#[proc_macro_derive(TagEnum, attributes(tag))]
pub fn derive_tag_enum(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    enum_impl(&input).unwrap_or_else(syn::Error::into_compile_error).into()
}

fn enum_impl(input: &DeriveInput) -> syn::Result<Tokens> {
    let name = &input.ident;
    let Data::Enum(data) = &input.data else {
        return Err(syn::Error::new(input.span(), "TagEnum is for enums"));
    };
    let mut arms = Vec::new();
    let mut unknown = None;
    let mut first = None;
    for variant in &data.variants {
        let attr = tag_attr(&variant.attrs)?;
        let ident = &variant.ident;
        if !matches!(variant.fields, Fields::Unit) {
            return Err(syn::Error::new(variant.span(), "TagEnum variants carry no data"));
        }
        if attr.unknown {
            unknown = Some(ident.clone());
            continue;
        }
        first.get_or_insert_with(|| ident.clone());
        let default_key = attr.key.clone().unwrap_or_else(|| ident.to_string().to_ascii_lowercase());
        let key = key_for_game(&attr, &default_key, variant.span())?;
        arms.push(quote! { if option == #key { return Self::#ident; } });
    }
    let unknown = unknown.ok_or_else(|| syn::Error::new(input.span(), "TagEnum needs a `#[tag(unknown)]` variant"))?;
    let first = first.unwrap_or_else(|| unknown.clone());
    Ok(quote! {
        impl ::core::default::Default for #name {
            fn default() -> Self { Self::#first }
        }
        impl ::blam_tags::definitions::TagDecode for #name {
            fn decode(
                field: ::blam_tags::TagField<'_>,
                path: &str,
                cx: &mut ::blam_tags::definitions::DecodeContext,
            ) -> Self {
                let Some(name) = ::blam_tags::definitions::option_name(field) else {
                    cx.report.unknown_options.push(path.to_owned());
                    return Self::#unknown;
                };
                let option = ::blam_tags::definitions::fold(&name);
                let option = option.as_str();
                #(#arms)*
                cx.report.unknown_options.push(format!("{}={}", path, name));
                Self::#unknown
            }
        }
    })
}

/// Decode a flags field into one `bool` per named bit; set bits no field
/// names go into the `#[tag(unknown)] Vec<String>` and are reported.
#[proc_macro_derive(TagFlags, attributes(tag))]
pub fn derive_tag_flags(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    flags_impl(&input).unwrap_or_else(syn::Error::into_compile_error).into()
}

fn flags_impl(input: &DeriveInput) -> syn::Result<Tokens> {
    let name = &input.ident;
    let Data::Struct(data) = &input.data else {
        return Err(syn::Error::new(input.span(), "TagFlags is for structs"));
    };
    let Fields::Named(fields) = &data.fields else {
        return Err(syn::Error::new(input.span(), "TagFlags needs named fields"));
    };
    let mut arms = Vec::new();
    let mut unknown = None;
    for field in &fields.named {
        let ident = field.ident.as_ref().expect("named");
        let attr = tag_attr(&field.attrs)?;
        if attr.unknown {
            unknown = Some(ident.clone());
            continue;
        }
        let default_key = attr.key.clone().unwrap_or_else(|| ident.to_string().replace('_', ""));
        let key = key_for_game(&attr, &default_key, field.span())?;
        arms.push(quote! { if bit == #key { out.#ident = true; continue; } });
    }
    let unknown = unknown.ok_or_else(|| syn::Error::new(input.span(), "TagFlags needs a `#[tag(unknown)] Vec<String>` field"))?;
    Ok(quote! {
        impl ::blam_tags::definitions::TagDecode for #name {
            fn decode(
                field: ::blam_tags::TagField<'_>,
                path: &str,
                cx: &mut ::blam_tags::definitions::DecodeContext,
            ) -> Self {
                let mut out = Self::default();
                let Some(names) = ::blam_tags::definitions::flag_names(field) else {
                    cx.report.mismatched.push(path.to_owned());
                    return out;
                };
                for name in names {
                    let folded = ::blam_tags::definitions::fold(&name);
                    let bit = folded.as_str();
                    #(#arms)*
                    cx.report.unknown_options.push(format!("{}={}", path, name));
                    out.#unknown.push(name);
                }
                out
            }
        }
    })
}
