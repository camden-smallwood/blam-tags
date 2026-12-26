//! The entry point of solid particles, and what a view gives the
//! particles of every game from Halo 3 on.

use blam_sim::render::render_view::View;

use crate::render_methods::render_method_submit::EntryName;

/// The entry point that solid particles draw by.
pub const SOLID_PARTICLE_ENTRY: EntryName = EntryName("fx_solid_particles");

/// The ten lighting constants of `c_geometry_sampler::m_default_lightprobe_sample`,
/// used when no placed probe is available.
pub(crate) fn default_probe_lighting() -> [[f32; 4]; 10] {
    use blam_sim::geometry::geometry_sampling::{DEFAULT_LIGHTPROBE, Sh9Light};
    use blam_sim::geometry::lightprobe_definitions::Sh9Rgb;
    let probe = Sh9Light { sh: Sh9Rgb(DEFAULT_LIGHTPROBE), ..Sh9Light::default() };
    blam_sim::render::render_objects_static_lighting::ravi_constants(&probe, 1.0)
}

/// What a lit particle on an object page takes from the studio light, as the
/// object does (`engine_rows` `lit_by`): the default probe turned about the
/// vertical to come from `toward`, and nothing with the light off. `None`
/// (the Default light) keeps the default probe.
pub(crate) fn studio_particle_lighting(toward: Option<[f32; 3]>) -> Option<[[f32; 4]; 10]> {
    use blam_sim::geometry::geometry_sampling::Sh9Light;
    use blam_sim::geometry::lightprobe_definitions::Sh9Rgb;
    use blam_sim::render::render_objects_static_lighting::{probe_heading, ravi_constants, turned_probe};
    let [x, y, z] = toward?;
    if [x, y, z] == [0.0; 3] {
        return Some([[0.0; 4]; 10]);
    }
    let probe = Sh9Light { sh: Sh9Rgb(turned_probe(y.atan2(x) - probe_heading())), ..Sh9Light::default() };
    Some(ravi_constants(&probe, 1.0))
}

/// Reach's particle fog as one draw reads it (`compute_scattering` in
/// `shared\atmosphere.fx`, the vertex shader's): the fog table's
/// `s_atmosphere_precomputed_LUT_constants` (`lut_data[0..4]`), the fog light
/// (`s_fog_light_constants`, `fog_data0..2`), and `v_exposure.x`, which the
/// in-scatter is added at. The table is the level's fog table target, which
/// the particle material binds where it is given one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReachParticleFog {
    pub lut: [[f32; 4]; 4],
    pub light: [[f32; 4]; 3],
    pub exposure: f32,
}

/// `_render_method_extern_screen_constants` for `view` (Ares
/// `render_method_submit.cpp`, the extern's case): `1 / width`,
/// `1 / height`, and `height / (2 tan(fov_y / 2))`, the pixels one unit
/// spans one unit ahead.
///
/// Measuring the span through the camera rather than a single matrix
/// coefficient also works for an orbit or orthographic camera.
pub fn screen_constants(view: &View) -> [f32; 3] {
    let [width, height] = view.size.map(|n| n.max(1) as f32);
    [1.0 / width, 1.0 / height, height * unit_span(view) * 0.5]
}

/// How much of the frame's height, in normalized device units, one world
/// unit up the view spans one unit ahead of the eye (0 where either point has
/// no place on the screen). The standard projection's `P₁₁`, measured through
/// the view's own matrix, so it holds for the object view too (whose depth sits
/// in eye y, where `P₁₁` is 0 for a centered shot).
fn unit_span(view: &View) -> f32 {
    let frame = blam_sim::render::render_view::view_frame_of(view);
    let ahead: [f32; 3] = std::array::from_fn(|k| frame.eye[k] + frame.forward[k]);
    let low = view.clip(ahead);
    let high = view.clip(std::array::from_fn(|k| ahead[k] + frame.up[k]));
    if low[3].abs() <= f32::EPSILON || high[3].abs() <= f32::EPSILON {
        return 0.0;
    }
    (high[1] / high[3] - low[1] / low[3]).abs()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lit_particles_on_an_object_page_turn_with_the_studio_light() {
        use blam_sim::render::render_objects_static_lighting::probe_heading;
        assert_eq!(studio_particle_lighting(None), None, "the Default light keeps the default probe");
        assert_eq!(studio_particle_lighting(Some([0.0; 3])), Some([[0.0; 4]; 10]), "no light, as the object");
        let from = |angle: f32| studio_particle_lighting(Some([angle.cos(), angle.sin(), 0.5])).expect("a light");
        let default = default_probe_lighting();
        let heading = probe_heading();
        for (row, want) in from(heading).iter().zip(&default) {
            for (got, want) in row.iter().zip(want) {
                assert!((got - want).abs() < 1e-4, "toward the probe's own heading it is the default probe");
            }
        }
        let side = from(heading + std::f32::consts::FRAC_PI_2);
        assert_ne!(side, default);
    }
}
