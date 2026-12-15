//! Typed tag definitions for every MCC game, generated at build time from the
//! definitions JSON (see `build.rs` and `blam_tags_model::plan`).
//!
//! One type per struct lineage across the games, named after Bungie's C struct
//! without its prefixes and placed after the source file it was compiled in:
//! `items::weapon_definitions::WeaponDefinition` decodes a weapon tag from
//! Halo CE through Halo 2 Anniversary. A field only some games have is an
//! `Option`; enums and flags are `TagEnum<E, S>` / `TagFlags<E, S>` over one
//! enum per option list, in definition order.
//!
//! ```ignore
//! use blam_tags_definitions::runtime::TagStructDecode;
//! let (weapon, report) = WeaponDefinition::decode_root(tag.root(), GameId::Halo3);
//! ```

pub mod new_procs;
pub mod postprocess;
pub mod runtime;
pub mod upgrades;

include!(concat!(env!("OUT_DIR"), "/definitions.rs"));
