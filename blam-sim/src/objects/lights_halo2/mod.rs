//! Halo 2's lights: the `light` tag and how one shines ([`light`]), where it
//! reaches ([`place`]), and the arithmetic of a lens flare ([`flares`]). The
//! shape is Halo CE's, in [`lights_halo1`](crate::objects::lights_halo1), but
//! the sums are not: brightness and color animate, and a light may be a frustum
//! that throws a picture.

pub mod flares;
pub mod light;
pub use light::*;
pub mod place;
