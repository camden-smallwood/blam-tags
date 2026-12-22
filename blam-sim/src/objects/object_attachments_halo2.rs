//! What every dynamic light of Halo 2 is drawn with, whatever hangs it up: the
//! map of its falloff. The light itself is
//! [`H2LightDefinition`](crate::objects::lights_halo2::light::H2LightDefinition).

/// The light's falloff texture (`LIGHT falloff`, texture extern 9:
/// `rasterizer_set_texture_extern` M `0x917510` binds `globals.rasterizer
/// data.distance attenuation` for every light).
pub const HALO2_DISTANCE_ATTENUATION: &str = "rasterizer\\distance_attenuation";
