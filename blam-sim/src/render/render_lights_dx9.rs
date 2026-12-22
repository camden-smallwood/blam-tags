//! The dx9 passes' default lights, and the object light they read.

use crate::render::render_globals_dx9::DEFAULT_DIRECT_VECTOR;

/// The sphere lights `render_lights` falls back on with nothing else lighting
/// the scene: a warm key and a cool fill.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Dx9Light {
    pub position: [f32; 3],
    pub color: [f32; 3],
    pub specular: [f32; 3],
    pub radius: f32,
}

impl Dx9Light {
    /// The vertex stage takes this coefficient with a minus sign, then centers
    /// the texture coordinate at 0.5 (Halo 2 Sapien `0xAA5B40`).
    pub fn falloff_scale(&self) -> f32 {
        if self.radius.is_finite() && self.radius > 0.0 { 0.5 / self.radius } else { 0.0 }
    }
}

pub const DEFAULT_LIGHTS: [Dx9Light; 2] = [
    Dx9Light {
        position: [2000.0, 2000.0, 2000.0],
        color: [0.9, 0.9, 0.8],
        specular: [0.9, 0.9, 0.8],
        radius: 40000.0,
    },
    Dx9Light {
        position: [-2000.0, -2000.0, 500.0],
        color: [0.2, 0.2, 0.3],
        specular: [0.2, 0.2, 0.3],
        radius: 40000.0,
    },
];

/// Stands in for the direct light on the object path, where a shadow leaves
/// the pass only its ambient, indirect and reflected light.
pub const SHADOWED_LIGHT: Dx9Light = Dx9Light {
    position: [0.0; 3],
    color: [0.0; 3],
    specular: [0.0; 3],
    radius: 1.0,
};

/// Which way `light` lies from the origin.
pub fn light_direction(light: &Dx9Light) -> [f32; 3] {
    let [x, y, z] = light.position;
    let length = (x * x + y * y + z * z).sqrt();
    [x / length, y / length, z / length]
}

/// Which way the object path's direct light lies from a surface. A pass
/// lights by the negated vector.
pub fn object_light_direction() -> [f32; 3] {
    let [x, y, z, _] = DEFAULT_DIRECT_VECTOR;
    let length = (x * x + y * y + z * z).sqrt();
    [-x / length, -y / length, -z / length]
}

/// Enough to clear a surface of its own shadow, as a share of the depth range.
pub const SHADOW_BIAS: f32 = 0.004;
