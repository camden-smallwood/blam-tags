//! Every MCC game's tag definitions read into one model: each game's
//! [`schema::GameSchema`] with sizes and offsets, and the merge that joins
//! them across games into super structs and enums (later steps).
//!
//! The definitions JSON is the source. This crate reads it; it doesn't
//! generate code. `blam-tags-definitions`' build script and `blam-tags-derive`'s
//! macros do, from what this returns.

pub mod games;
pub mod merge;
pub mod naming;
pub mod plan;
pub mod markup;
pub mod schema;
