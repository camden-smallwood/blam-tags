//! Projection of the square a lens flare tests against the picture's depth.

use blam_sim::effects::lens_flares::{FlareInput, FlareMath, LensFlareDefinition, OcclusionSize};
use blam_sim::render::render_view::{View, view_frame_of};

use crate::rasterizer::rasterizer_occlusion_queries::FlarePatch;

pub(super) fn patches(lens: &LensFlareDefinition, input: &FlareInput, view: &View) -> [Option<FlarePatch>; 2] {
    match lens.rules.math {
        FlareMath::Halo1 => return super::render_lens_flares_halo1::patches(lens, input, view),
        FlareMath::Halo2 => return super::render_lens_flares_halo2::patches(lens, input, view),
        // Tested against no picture.
        FlareMath::Speartest => return [None, None],
        FlareMath::Later => {}
    }
    let frame = view_frame_of(view);
    let rule = lens.rules.occlusion_box;
    let reflection = match lens.occlusion.size {
        OcclusionSize::Reflection(index) => index.and_then(|index| lens.reflections.get(usize::from(index))).or_else(|| lens.reflections.last()),
        OcclusionSize::Radius(_) => None,
    };
    let aspect = if rule.keeps_aspect { reflection.map_or([1.0; 2], |reflection| reflection.aspect) } else { [1.0; 2] };
    let rotation = if rule.always_turned || lens.flags.rotate_occlusion_box {
        blam_sim::effects::lens_flares::corona_rotation(lens, input.position, input.forward, &frame)
    } else {
        0.0
    };
    lens.patches(input, view).map(|square| square.map(|square| {
        let axes = lens.rules.quad.axes(aspect.map(|stretch| stretch * square.radius), rotation);
        let world = |x: f32, y: f32| std::array::from_fn(|axis| {
            square.center[axis]
                + frame.right[axis] * (axes[0][0] * x + axes[1][0] * y)
                + frame.up[axis] * (axes[0][1] * x + axes[1][1] * y)
        });
        FlarePatch::from_world(view, [world(-1.0, -1.0), world(-1.0, 1.0), world(1.0, 1.0), world(1.0, -1.0)])
    }))
}
