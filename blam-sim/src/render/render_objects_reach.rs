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
/// (`sub_18024B2F4` → `sub_18014E9E0`), `sphere` the root object's.
pub fn reach_object_fade(begin: f32, disappear: f32, m: f32, sphere: &BoundingSphere) -> ObjectFade {
    let (b, d) = (begin * m, disappear * m);
    ObjectFade::Reach { center: sphere.center, radius: sphere.radius, begin: b.min(d - 0.000_1), disappear: d }
}
