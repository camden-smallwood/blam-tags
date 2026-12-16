//! Reach's object fade: the model's distances as `model_postprocess_lod`
//! leaves them and the LOD-distance rule (M haloreach.dll), beside Halo 3's
//! ([`render_objects`](super::render_objects)).

use super::render_objects::ObjectFade;
use blam_tags::math::real_math::BoundingSphere;

/// A Reach model's `(begin fade distance, disappear distance)` as
/// `model_postprocess_lod` (X `0x831EA968`) leaves them, `radius` the
/// model's runtime bounding radius (`model_postprocess_bounding_sphere`: half
/// the diagonal of the render model's compression bounds): with only one
/// set, disappear = 1.2·begin or begin = 0.8·disappear; with neither,
/// disappear = max(100·radius, 25) and begin = 0.8 of it (2 and 2.5 without
/// a radius); then disappear = max(disappear, begin, 1e-4).
pub fn reach_model_lod_postprocess(begin: f32, disappear: f32, radius: f32) -> (f32, f32) {
    const SET: f32 = 0.000_1;
    let (mut b, mut d) = (begin, disappear);
    match (b > SET, d > SET) {
        (true, true) => {}
        (true, false) => d = 1.2 * b,
        (false, true) => b = 0.8 * d,
        (false, false) => {
            if radius >= SET {
                d = (100.0 * radius).max(25.0);
                b = 0.8 * d;
            } else {
                (b, d) = (2.0, 2.5);
            }
        }
    }
    (b, d.max(b).max(SET))
}

/// MCC Reach's `object fade modifier`: the throttle's (1 in
/// `globals\defaults\default.performance_throttles`) times 0.5, 1 or 3 for
/// video setting 0, 1 or 2, clamped to [0.1, 8] (`sub_18003AEF8`, M
/// haloreach.dll, field +20); `sub_18024B84C` reads it unclamped.
pub fn reach_object_fade_modifier(tag: f32, setting: u8) -> f32 {
    let scale = match setting {
        0 => 0.5,
        2 => 3.0,
        _ => 1.0,
    };
    (scale * tag).clamp(0.1, 8.0)
}

/// The modifier Reach objects draw at: the tag's 1 at MCC's default video
/// setting 2 (`sub_1800062C4` writes `0x02020202`).
pub const REACH_OBJECT_FADE_MODIFIER: f32 = 3.0;

/// A Reach object's fade (`sub_18024B84C`, M haloreach.dll, from the object
/// visibility `sub_18024A588`): with `D = (bias + disappear)·m` and `B =
/// (bias + begin)·m` (bias the throttle's `object imposter cutoff offset`,
/// 0 in the tags), alpha = `clamp((d − D) / w, 0, 1)` with `w = B − D` when
/// below −1e-4, else −1e-4 (a cut at `D`); `d` the object's LOD distance,
/// `max(0, |centre − eye| − radius)` times the collection's LOD
/// (`sub_18024B2F4` → `sub_18014E9E0`), `sphere` the root object's. This
/// matches the game (`ida_q_reach.md` §4).
///
/// Not modelled (`sub_18024B84C`'s other outputs, `ida_q_reach.md` §4;
/// their inputs are render-info bytes and a policy whose sources were not
/// traced, so they stay out): with `ramp(d, D, a, b, g) = clamp((D·g − d) /
/// (min(b, D·g·a) + 1e-4), 0, 1)` (`sub_18014EA48`) and the throttle's `g0`
/// instance, `g1` object, `g2` detail fade modifiers and `g3` imposter
/// cutoff offset —
/// - the distance boost `d' = d · clamp(3·byte6/255, 1, 1.5)` under
///   render-info byte 4 bit 5 (the model alpha above takes `d'`);
/// - the imposter hand-over (`policy` not never): always, `imp = α·v22`;
///   else `t = ramp(d', imposter render, 1, 1.5, g1)`, `imp = (1 − t)·α·v22`
///   and the model alpha 0 when `t ≤ 0`, `v22 = min(1.25 − 1.25·byte8/255,
///   1)`;
/// - the instance groups' `min(α, ramp(d, instance disappear, 0.7, 4, g0))`;
/// - the midrange and close detail `ramp(d', midrange|close, 0.5, 1, g2)·α`;
/// - the shadow fade `clamp((S − d) / max(0.15·S, 1.5), 0, 1)` with `S =
///   shadow fade · (0.3 under bit 5)`, 1 when `sub_1800D4F4C()` is nonzero,
///   times `1 − clamp(5·byte8/255, 0, 1)`.
///
/// Reach has no discrete model LOD; `model_postprocess_lod` is a tag-build
/// step not in haloreach.dll ([`reach_model_lod_postprocess`], X360 cite).
pub fn reach_object_fade(begin: f32, disappear: f32, m: f32, sphere: &BoundingSphere) -> ObjectFade {
    let (b, d) = (begin * m, disappear * m);
    ObjectFade::Reach { center: sphere.center, radius: sphere.radius, begin: b.min(d - 0.000_1), disappear: d }
}
