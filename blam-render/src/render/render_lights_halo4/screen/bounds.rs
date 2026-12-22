//! What a screen light can reach. Both shaders, `gobo_specular` and
//! `pointphysicallycorrect`, return 0 from the reach on and, for a spot, outside
//! the outer cone, so nothing past this volume needs to be drawn.

use std::f32::consts::PI;

use blam_sim::objects::object_lights_halo4::H4LitLight;

use crate::render::render_lights_screen::LightVolume;

/// The widest whole cone a spot is held to (`0x140C5C150`): a little less than a
/// half turn, so that it stays a cone.
const WIDEST: f32 = 3.136_0;

/// `None`: the light reaches nothing, or it is a spot that points nowhere. A
/// physically correct light ends at `sqrt(max |c| / pi)` (`0x14131EE10`), an
/// artistic one at its attenuation end.
pub fn light_volume(lit: &H4LitLight) -> Option<LightVolume> {
    let reach = if lit.physical { (lit.color.iter().fold(0.0f32, |most, c| most.max(c.abs())) / PI).sqrt() } else { lit.end };
    if !lit.spot {
        return LightVolume::sphere(lit.position, reach);
    }
    match LightVolume::cone(lit.position, lit.forward, reach, lit.outer.min(WIDEST))? {
        cone @ LightVolume::Cone { .. } => Some(cone),
        // Without a direction the cone's falloff is 0 everywhere.
        LightVolume::Sphere { .. } => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lit(spot: bool, physical: bool, forward: [f32; 3]) -> H4LitLight {
        H4LitLight {
            physical,
            spot,
            specular: 0.0,
            diffuse: 1.0,
            position: [1.0, 2.0, 3.0],
            forward,
            up: [0.0, 0.0, 1.0],
            color: [PI * 4.0, -PI * 9.0, 0.0],
            start: 1.0,
            end: 5.0,
            outer: 3.2,
            inner: 1.0,
            gobo: None,
        }
    }

    #[test]
    fn the_volume_ends_where_the_shader_does() {
        let along = [1.0, 0.0, 0.0];
        assert_eq!(light_volume(&lit(false, false, along)), LightVolume::sphere([1.0, 2.0, 3.0], 5.0));
        let Some(LightVolume::Sphere { reach, .. }) = light_volume(&lit(false, true, along)) else { panic!("a point is a sphere") };
        assert!((reach - 3.0).abs() < 1e-5, "the largest channel, whatever its sign: {reach}");
        let Some(LightVolume::Cone { half_angle, .. }) = light_volume(&lit(true, false, along)) else { panic!("a spot is a cone") };
        assert!((half_angle - WIDEST / 2.0).abs() < 1e-6);
        assert_eq!(light_volume(&lit(true, false, [0.0; 3])), None);
        assert_eq!(light_volume(&H4LitLight { color: [0.0; 3], ..lit(false, true, along) }), None, "black reaches nothing");
    }
}
