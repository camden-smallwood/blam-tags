//! Halo 2's flare patches and reflection records. Level and object views use
//! the same sprite arithmetic and the same outer and inner depth counts.

use blam_sim::effects::lens_flares::{FlareInput, LensFlareDefinition};
use blam_sim::render::render_view::View;

use crate::rasterizer::rasterizer_occlusion_queries::FlarePatch;
use crate::render::render_quad_batches::flare_patches;

/// The outer and inner patches are counted separately. A sun tests both at
/// the far plane (MCC `0x92DCD0`).
pub(crate) fn patches(definition: &LensFlareDefinition, input: &FlareInput, view: &View) -> [Option<FlarePatch>; 2] {
    flare_patches(definition, input, view).map(|patch| {
        patch.map(|patch| if definition.flags.sun { patch.on_far_plane() } else { patch })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::camera::camera_rules::CameraRules;
    use blam_sim::effects::lens_flares::{FlareRules, OcclusionSize};
    use blam_sim::render::render_view::{look_along, reversed_projection};

    #[test]
    fn a_sun_counts_different_outer_and_inner_squares_on_the_far_plane() {
        let rules = CameraRules::HALO2;
        let forward = [1.0, 0.0, 0.0];
        let up = [0.0, 0.0, 1.0];
        let view = View {
            view: look_along([0.0; 3], forward, up),
            projection: reversed_projection(1.0, 1.0, rules.near, rules.far),
            forward,
            size: [200, 200],
            ..View::default()
        };
        let input = FlareInput { position: [20.0, 0.0, 0.0], forward, up, color: [1.0; 3], scale: 1.0, age: 0.0, light_scale: 1.0 };
        let mut definition = LensFlareDefinition::bare(&FlareRules::HALO2, Vec::new());
        definition.flags.sun = true;
        definition.occlusion.size = OcclusionSize::Radius(4.0);
        definition.occlusion.inner_scale = 0.5;
        let [Some(outer), Some(inner)] = patches(&definition, &input, &view) else { panic!("two patches") };
        assert!(outer.corners.into_iter().chain(inner.corners).all(|corner| corner[2] == 0.0));
        let outer_half = outer.half_sides(view.size).expect("outer patch is in front of the camera");
        let inner_half = inner.half_sides(view.size).expect("inner patch is in front of the camera");
        for (outer, inner) in outer_half.into_iter().zip(inner_half) {
            assert!(outer > 0.0 && (outer - inner * 2.0).abs() < 1e-4);
        }
    }
}
