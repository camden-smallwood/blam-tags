//! What Halo 4 and Halo 2 Anniversary do differently from Reach when an
//! object fades ([`ReachModelLod`]): the hand-over from the model to its
//! imposter, and the shadow.
//!
//! Both alphas are drawn as a stencil stipple of 16 levels, not blended
//! (`rasterizer_stipple_set_fade_byte`, X 0x82A7D800, tag_test 0x140909740),
//! the imposter's as the complement of the model's.

use crate::objects::object_distances::{HandOver, ReachModelLod, fade_ramp};

/// `compute_lod_and_alpha` (X 0x839D7378, tag_test 0x140657DB0; Sapien
/// 0x140ADE5F0, Halo 2 Anniversary 0x140ADCCB0): alphas of the model and of
/// its imposter at `distance`, a dead unit's already lengthened, under the
/// throttle's `object fade modifier` `scale`.
///
/// Up to `begin` the model gives way to the imposter in the last two units
/// before the imposter's distance, one exactly as much as the other gains.
/// From `begin` to `disappear` whichever is left fades.
pub(super) fn alphas(lod: &ReachModelLod, distance: f32, scale: f32) -> [f32; 2] {
    let range = lod.disappear - lod.begin;
    let whole = distance <= lod.begin * scale;
    let left = if whole { 1.0 } else { fade_ramp(distance, lod.disappear, range / lod.disappear, range, scale) };
    match lod.hand_over() {
        HandOver::Nothing => [left, 0.0],
        HandOver::Everything => [0.0, left],
        HandOver::From(imposter) if whole => {
            let model = fade_ramp(distance, imposter, 1.0, 2.0, scale);
            [model, 1.0 - model]
        }
        HandOver::From(_) => [0.0, left],
    }
}

/// The shadow's alpha (Sapien 0x140ADE9D8 to 0x140ADEA9F): whole to `fade`, the
/// model's `shadow fade distance`, and gone one and a quarter of that farther,
/// three units at least. `distance` has the scale of the shadow budget in it.
pub(super) fn shadow_alpha(fade: f32, distance: f32) -> f32 {
    (1.0 - (distance - fade) / (1.25 * fade).max(3.0)).clamp(0.0, 1.0)
}

/// The shadow's alpha under the object's own fade (Sapien 0x140ADEA7A to
/// 0x140ADEA96, before the byte is cut at 0x140ADEA9F): no more than the
/// model's and the imposter's alphas together, unless both are 0, which leave
/// it as it is. The camouflage and the effects come after
/// ([`CasterCamo`](crate::render::render_lightmap_shadows::CasterCamo)).
/// Halo 2 Anniversary does the same in the same order (H2A Sapien
/// 0x140ADCCB0: the cap at 0x140ADD13A..0x140ADD156, the byte at
/// 0x140ADD15A..0x140ADD164, before the camouflage at 0x140ADE15D).
pub(crate) fn shadow_under_fade(shadow: f32, [model, imposter]: [f32; 2]) -> f32 {
    let seen = imposter + model;
    if seen == 0.0 || shadow < seen { shadow } else { seen }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::objects::object_distances::tests::unset;
    use crate::objects::object_distances::{ImposterPolicy, LodRule};

    /// A model of radius 0.5 that sets nothing: 40 and 50, its imposter from
    /// 12.5 on.
    fn lod(policy: ImposterPolicy, imposter_model: bool) -> ReachModelLod {
        ReachModelLod { policy, imposter_model, ..unset(LodRule::Halo4) }.postprocess(0.5)
    }

    /// The distances are filled as Reach's are, but for the shadow's: it is
    /// never farther than where the object begins to fade.
    #[test]
    fn the_load_step_caps_the_shadow() {
        let own = lod(ImposterPolicy::Default, true);
        assert_eq!((own.begin, own.disappear, own.imposter_render, own.instance_disappear), (40.0, 50.0, 12.5, 25.0));
        assert_eq!(own.shadow_fade, 40.0);
        let shadow = |shadow_fade: f32| ReachModelLod { shadow_fade, ..unset(LodRule::Halo4) }.postprocess(0.5).shadow_fade;
        assert_eq!((shadow(99.0), shadow(12.0)), (40.0, 12.0));
    }

    #[test]
    fn the_model_gives_way_to_its_imposter() {
        let own = lod(ImposterPolicy::Default, true);
        assert_eq!(alphas(&own, 5.0, 1.0), [1.0, 0.0]);
        assert_eq!(alphas(&own, 20.0, 1.0), [0.0, 1.0]);
        let [model, imposter] = alphas(&own, 11.5, 1.0);
        assert!((model - 0.5).abs() < 1e-3 && (model + imposter - 1.0).abs() < 1e-6, "{model} {imposter}");
        assert!((alphas(&own, 45.0, 1.0)[1] - 0.5).abs() < 1e-3, "from 40 to 50 the imposter fades");
        assert_eq!(alphas(&own, 50.0, 1.0), [0.0, 0.0]);
        assert_eq!(alphas(&own, 45.0, 2.0), [0.0, 1.0], "the throttle's modifier moves it all out");

        let plain = lod(ImposterPolicy::Default, false);
        assert_eq!(alphas(&plain, 20.0, 1.0), [1.0, 0.0]);
        assert!((alphas(&plain, 45.0, 1.0)[0] - 0.5).abs() < 1e-3);
    }

    /// `never` leaves the model alone to fade where the imposter would have,
    /// `always` the imposter.
    #[test]
    fn a_policy_leaves_one_of_the_two() {
        let (never, always) = (lod(ImposterPolicy::Never, true), lod(ImposterPolicy::Always, true));
        for distance in [5.0, 11.5, 20.0, 40.0, 45.0] {
            let [model, _] = alphas(&lod(ImposterPolicy::Default, false), distance, 1.0);
            assert_eq!(alphas(&never, distance, 1.0), [model, 0.0]);
            assert_eq!(alphas(&always, distance, 1.0), [0.0, model]);
        }
    }

    /// The model's and the imposter's alphas together cap the shadow; none at
    /// all caps nothing.
    #[test]
    fn the_objects_fade_caps_its_shadow() {
        assert_eq!(shadow_under_fade(1.0, [0.3, 0.7]), 1.0, "a hand-over is whole");
        assert_eq!(shadow_under_fade(0.8, [0.5, 0.0]), 0.5);
        assert_eq!(shadow_under_fade(0.4, [0.0, 0.5]), 0.4);
        assert_eq!(shadow_under_fade(0.6, [0.0, 0.0]), 0.6, "nothing seen leaves it");
    }

    #[test]
    fn a_shadow_fades_past_its_distance() {
        assert_eq!([12.0, 19.5, 27.0].map(|distance| shadow_alpha(12.0, distance)), [1.0, 0.5, 0.0]);
        assert_eq!([1.0, 2.5, 4.0].map(|distance| shadow_alpha(1.0, distance)), [1.0, 0.5, 0.0], "three units at least");
    }
}
