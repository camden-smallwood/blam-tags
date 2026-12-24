//! Reach's chocolate mountain (haloreach.dll `0x1802A2148`, Sapien
//! `0x140B326C0`): five values per object type (a minimum luminance, a
//! contrast clamp, bounce to ambient and a bounce scale) applied on the
//! object draw's dual vMF; Halo 3's and ODST's base is
//! [`chocolate_mountain_definitions`](super::chocolate_mountain_definitions).

use crate::render::chocolate_mountain_definitions::MountainData;
use blam_tags::math::color_math::luma_601;

/// The `chocolate_mountain_new` group's load step (Sapien `0x140B32550`): the
/// distant contrast becomes what it differs from the near one by, so that the
/// draw's `near + t x distant` ends at the stored value. A distant contrast of
/// 0 or less is the near one, and without a near one there is none.
pub fn chocolate_mountain_postprocess(stored: MountainData) -> MountainData {
    let near = stored.max_contrast;
    let distant = if stored.max_contrast_distant > 0.0 { stored.max_contrast_distant } else { near };
    MountainData { max_contrast_distant: if near > 0.000_1 { distant - near } else { 0.0 }, ..stored }
}

/// What Reach's object draw makes of its record under the chocolate
/// mountain: the dual vMF (fill moved), the bounce color, and the scale
/// the vMF colors and bounce take.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReachMountainLight {
    pub dual_vmf: [[f32; 4]; 4],
    pub bounce: [f32; 3],
    pub scale: f32,
}

/// Reach's per-type adjustment (haloreach.dll `0x1802A2148`), on the
/// object draw's copy of its record (`dual_vmf` with `[0].w = 1` and
/// `[2].w` the analytical light's share, as the pass reads it), `analytical`
/// the record's analytical light color, `bounce` its bounce color,
/// `distance` the object's LOD distance and `render_exposure` the view's.
/// `data` is past [`chocolate_mountain_postprocess`]:
///
/// 1. `t = clamp(d/22 − 3/22, 0, 1)`, contrast `c = max contrast + t · max
///    contrast distant`; `min /= E` when above 0.
/// 2. bounce to ambient above 1e-4: fill (`[3].rgb`) += it × bounce; then
///    bounce ×= bounce scale.
/// 3. `c` above 1e-4 (`0x18027F58C`): `v = (lum(A)·[2].w + [1].w·D) /
///    max(1e-4, lum([3]) + (1 − [1].w)·D)`, `D = lum([1])` (Rec. 601);
///    above `c`, `k = (1 − c/v)/c` and fill += `k·[1].rgb + k·[2].w·A`.
/// 4. min above 1e-4 (`0x18027F4D0`): `L = ((fill + [1].rgb + [2].w·A) /
///    2π)·(0.3, 0.59, 0.11)`, scale `max(min / max(L, 1e-4), 1)`; else 1.
pub fn reach_mountain(data: MountainData, distance: f32, render_exposure: f32, dual_vmf: [[f32; 4]; 4], analytical: [f32; 3], bounce: [f32; 3]) -> ReachMountainLight {
    let mut v = dual_vmf;
    let t = (distance * 0.045_454_547 - 0.136_363_64).clamp(0.0, 1.0);
    let contrast = t * data.max_contrast_distant + data.max_contrast;
    let mut min = data.min_luminance;
    if min > 0.0 && render_exposure > 0.0 {
        min /= render_exposure;
    }
    if data.bounce_to_ambient > 0.000_1 {
        for c in 0..3 {
            v[3][c] += data.bounce_to_ambient * bounce[c];
        }
    }
    let bounce = bounce.map(|b| b * data.bounce_scale);
    let vis = v[2][3];
    if contrast > 0.000_1 {
        let dominant = [v[1][0], v[1][1], v[1][2]];
        let d = luma_601(dominant);
        let ratio = (luma_601(analytical) * vis + v[1][3] * d) / (luma_601([v[3][0], v[3][1], v[3][2]]) + (1.0 - v[1][3]) * d).max(0.000_1);
        if ratio > contrast {
            let k = (1.0 - contrast / ratio) / contrast;
            for c in 0..3 {
                v[3][c] += k * dominant[c] + k * vis * analytical[c];
            }
        }
    }
    let mut scale = 1.0;
    if min > 0.000_1 {
        let sum: [f32; 3] = std::array::from_fn(|c| (v[3][c] + v[1][c] + vis * analytical[c]) * 0.159_154_94);
        let l = sum[0] * 0.3 + sum[1] * 0.59 + sum[2] * 0.11;
        scale = (min / l.max(0.000_1)).max(1.0);
    }
    ReachMountainLight { dual_vmf: v, bounce, scale }
}

/// The dual vMF a Reach pass reads after the scale (`0x180292274`): the two
/// lobes' colors (`[1].rgb`, `[3].rgb`) × `scale`, directions and w kept.
#[allow(clippy::needless_range_loop, reason = "the index reads parallel arrays")]
pub fn reach_scaled_vmf(v: [[f32; 4]; 4], scale: f32) -> [[f32; 4]; 4] {
    let mut out = v;
    for lobe in [1, 3] {
        for c in 0..3 {
            out[lobe][c] *= scale;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reach: forge_halo's scenery entry (−1, 0, 0, 0.5, 0.1) moves half the
    /// bounce into the fill and keeps a tenth of it, with no scale; the
    /// defaults with no tag (bounce to ambient 2) move twice the bounce.
    #[test]
    fn reach_moves_the_bounce_into_the_fill() {
        let mut v = [[0.0; 4]; 4];
        v[1] = [1.0, 1.0, 1.0, 0.5];
        v[3] = [0.1, 0.1, 0.1, 0.0];
        let scenery = MountainData { min_luminance: -1.0, max_contrast: 0.0, max_contrast_distant: 0.0, bounce_to_ambient: 0.5, bounce_scale: 0.1 };
        let out = reach_mountain(scenery, 10.0, 1.0, v, [0.0; 3], [2.0, 2.0, 2.0]);
        assert_eq!(out.scale, 1.0);
        assert!((out.dual_vmf[3][0] - 1.1).abs() < 1e-6 && (out.bounce[0] - 0.2).abs() < 1e-6, "{out:?}");
        let none = reach_mountain(MountainData::REACH_NONE, 10.0, 1.0, v, [0.0; 3], [2.0, 2.0, 2.0]);
        assert!((none.dual_vmf[3][0] - 4.1).abs() < 1e-6 && none.bounce[0] == 2.0, "{none:?}");
        // The minimum: a dark record raised to min / E over its luminance.
        let dark = [[0.0, 0.0, 1.0, 1.0], [0.01, 0.01, 0.01, 0.5], [0.0, 0.0, 1.0, 0.0], [0.01, 0.01, 0.01, 0.0]];
        let biped = MountainData { min_luminance: 0.4, max_contrast: 0.0, max_contrast_distant: 0.0, bounce_to_ambient: 0.0, bounce_scale: 1.0 };
        let raised = reach_mountain(biped, 0.0, 2.0, dark, [0.0; 3], [0.0; 3]);
        let l = 0.02 / (2.0 * std::f32::consts::PI);
        assert!((raised.scale - 0.2 / l).abs() / raised.scale < 1e-4, "{raised:?}");
        // The contrast clamp: a strong dominant lobe over a weak fill moves
        // light into the fill until the ratio is the contrast.
        let contrasty = [[0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 1.0, 0.0], [0.1, 0.1, 0.1, 0.0]];
        let stored = MountainData { min_luminance: -1.0, max_contrast: 2.0, max_contrast_distant: 1.0, bounce_to_ambient: 0.0, bounce_scale: 1.0 };
        let clamp = chocolate_mountain_postprocess(stored);
        let near = reach_mountain(clamp, 0.0, 1.0, contrasty, [0.0; 3], [0.0; 3]);
        // v = 1 / 0.1 = 10 > 2: k = (1 − 0.2)/2 = 0.4; fill 0.1 + 0.4.
        assert!((near.dual_vmf[3][0] - 0.5).abs() < 1e-5, "{near:?}");
        let far = reach_mountain(clamp, 25.0, 1.0, contrasty, [0.0; 3], [0.0; 3]);
        // At 25 the contrast is the distant one: c = 1, k = (1 − 0.1)/1.
        assert!((far.dual_vmf[3][0] - 1.0).abs() < 1e-5, "{far:?}");
        assert_eq!(reach_scaled_vmf(contrasty, 2.0)[1], [2.0, 2.0, 2.0, 1.0]);
        assert_eq!(reach_scaled_vmf(contrasty, 2.0)[0], contrasty[0], "directions are not scaled");
    }

    #[test]
    fn the_distant_contrast_is_kept_as_a_difference() {
        let distant = |near: f32, distant: f32| {
            let stored = MountainData { max_contrast: near, max_contrast_distant: distant, ..MountainData::REACH_NONE };
            chocolate_mountain_postprocess(stored).max_contrast_distant
        };
        assert_eq!(distant(2.0, 1.0), -1.0);
        assert_eq!(distant(2.0, 0.0), 0.0, "no distant contrast is the near one");
        assert_eq!(distant(0.0, 1.0), 0.0, "no near contrast, no clamp at all");
    }

    /// forge_halo names `levels\shared\post_fx\forge_halo`, which stores types
    /// 0–3 as (0.4, 1.7, 1, 2, 1), scenery (6) as (0, 0, 0, 0.5, 0.1) and the
    /// other far types as (−1, 0, 0, 0.5, 0.1). The load step (Sapien
    /// `0x140B32550`, the tag's `version` already 1) keeps the distant
    /// contrast as its difference from the near one, 1 − 1.7, and 0 without a
    /// near one. Control: condemned names none.
    #[test]
    fn reach_forge_halo_reads_its_per_type_mountain() {
        use crate::objects::object_placement::ObjectType;
        use crate::render::chocolate_mountain_definitions::ChocolateMountain;
        use blam_tags::game::GameId;
        let Some(kit) = crate::tag_files::test_kits::kit(GameId::HaloReach) else { return };
        let tags = kit.tags();
        let named = |scenario: &str| {
            let skim = tags.skim(("scenario", scenario)).unwrap_or_else(|error| panic!("{scenario}: {error}"));
            skim.root().reference("chocalate mountain").filter(|reference| !reference.name.is_empty()).map(|reference| (reference.group, reference.name.to_owned()))
        };
        let (group, path) = named(r"levels\multi\forge_halo\forge_halo").expect("forge_halo names a chocolate mountain");
        assert!(path.eq_ignore_ascii_case(r"levels\shared\post_fx\forge_halo"), "{path}");
        let mountain = tags.runtime::<ChocolateMountain>(blam_tags::TagReferenceAt { group, name: &path }, &()).unwrap_or_else(|error| panic!("{error}"));
        let near = MountainData { min_luminance: 0.4, max_contrast: 1.7, max_contrast_distant: 1.0 - 1.7, bounce_to_ambient: 2.0, bounce_scale: 1.0 };
        let scenery = MountainData { min_luminance: 0.0, max_contrast: 0.0, max_contrast_distant: 0.0, bounce_to_ambient: 0.5, bounce_scale: 0.1 };
        let far = MountainData { min_luminance: -1.0, ..scenery };
        assert_eq!(mountain.per_type.len(), 14);
        assert_eq!(mountain.for_type(GameId::HaloReach, ObjectType::Biped), Some(near));
        assert_eq!(mountain.for_type(GameId::HaloReach, ObjectType::Equipment), Some(near));
        assert_eq!(mountain.for_type(GameId::HaloReach, ObjectType::Scenery), Some(scenery));
        assert_eq!(mountain.for_type(GameId::HaloReach, ObjectType::EffectScenery), Some(far));
        assert_eq!(named(r"levels\dlc\condemned\condemned"), None, "control: condemned names none");
    }
}
