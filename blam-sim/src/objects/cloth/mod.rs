//! Cloth and Halo CE flags, pinned to posed world markers.

pub mod rules;
mod wind;
mod links;
mod read;
mod sim;
mod geometry;
mod cloth_rules_halo2;
mod cloth_rules_halo3;
mod cloth_rules_reach;

pub use geometry::{ClothSheet, ClothVertex};
pub use links::ClothLink;
pub use read::{CeFlagShape, ClothDefinition};
pub use sim::ClothWorld;
