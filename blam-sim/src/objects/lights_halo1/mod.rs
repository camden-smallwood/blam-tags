//! Halo CE's lights: the `light` tag and how one shines
//! ([`light`], [`dynamic_light`]), the two an object takes ([`point`]), and
//! the lens flares of a level ([`level_flare`], [`sun_glow`]).

pub mod dynamic_light;
pub mod level_flare;
pub mod light;
pub mod point;
pub mod sun_glow;

#[cfg(test)]
mod placement_tests;
#[cfg(test)]
pub(crate) mod tests;
