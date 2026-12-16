//! Point lights, baked to the register rows the shader passes read.

use crate::tag_files::tag_loader::TagLoader;
use crate::objects::lights_halo1::level_flare::read_ce_flare;
use crate::objects::lights_halo1::light::CeLight;
use crate::objects::lights_halo1::UNSET;
use crate::objects::lights_halo1::argb;
use crate::objects::lights_halo1::dot;
use crate::objects::lights_halo1::has_flag;
use crate::objects::lights_halo1::RgbInterpolation;
use blam_tags::math::color_math::rgb_brightness_halo1;
use std::sync::Arc;

pub use crate::render::render_globals_dx9::CE_POINT_LIGHT_ROWS;

/// `lights_prepare_for_object_dynamic` (MCC tag_test `0x7FADA0`) for one
/// object: two lights within `reach` of their radius, scored by
/// `find_point_lights_for_object_in_cluster` (`0x7F94E0`).
///
/// A light scores `real_rgb_color_brightness(colour) × (1 − d²/r²)`, the
/// falloff unclamped (a light between `r` and `r + reach` scores below zero
/// but still competes). The game never sorts: lights fill the two slots in
/// the order they are found, and once both are full a light replaces the
/// first lowest-scored slot only when it scores strictly higher, so an
/// earlier light keeps its slot on a tie. The rows come out in slot order,
/// not strongest first. `lights` is in discovery order.
pub fn point_light_rows(
    lights: &[CeLight],
    object: u8,
    center: [f32; 3],
    reach: f32,
    state: impl Fn(u8) -> ([f32; 4], [[f32; 3]; 4]),
    bones: Option<&[[f32; 4]]>,
) -> [[f32; 4]; CE_POINT_LIGHT_ROWS] {
    let mut slots: Vec<([[f32; 4]; 3], f32)> = Vec::with_capacity(2);
    for light in lights {
        if light.spares_owner && light.object == object {
            continue;
        }
        let (outputs, colors) = state(light.object);
        let Some((rows, radius)) = light.point_rows(&outputs, &colors, bones) else {
            continue;
        };
        let offset: [f32; 3] = std::array::from_fn(|axis| rows[0][axis] - center[axis]);
        let distance = dot(offset, offset).sqrt();
        if distance >= radius + reach {
            continue;
        }
        let score = rgb_brightness_halo1([rows[2][0], rows[2][1], rows[2][2]]) * (1.0 - distance * distance / (radius * radius));
        keep_light(&mut slots, rows, score);
    }
    let mut out = [[0.0; 4]; CE_POINT_LIGHT_ROWS];
    for (index, (rows, _)) in slots.iter().enumerate() {
        out[index * 3..index * 3 + 3].copy_from_slice(rows);
    }
    out
}

/// The game's two-slot keep (`0x7F94E0`): append while a slot is free, else
/// replace the first lowest-scored slot when `score` is strictly greater.
pub(crate) fn keep_light<T>(slots: &mut Vec<(T, f32)>, light: T, score: f32) {
    if slots.len() < 2 {
        slots.push((light, score));
        return;
    }
    let lowest = if slots[1].1 < slots[0].1 { 1 } else { 0 };
    if score > slots[lowest].1 {
        slots[lowest] = (light, score);
    }
}

/// What tool's light postprocess makes of a pair of `falloff` and `cutoff`
/// angles: their cosines, or none for a light that shines all ways.
pub fn baked_cone(falloff: f32, cutoff: f32) -> Option<[f32; 2]> {
    use std::f32::consts::PI;
    let (falloff, cutoff) = if cutoff < UNSET {
        (PI, PI)
    } else {
        (falloff.min(PI), cutoff.min(PI))
    };
    let falloff = if falloff > cutoff { 0.0 } else { falloff };
    (falloff < PI).then(|| [falloff.cos(), cutoff.cos()])
}

/// The same for color bounds with nothing in them, which turn white. Only the
/// color channels count; alpha stays.
pub fn baked_colors(mut lower: [f32; 4], mut upper: [f32; 4]) -> ([f32; 4], [f32; 4]) {
    if lower[..3]
        .iter()
        .chain(&upper[..3])
        .all(|channel| *channel < UNSET)
    {
        lower[..3].fill(1.0);
        upper[..3].fill(1.0);
    }
    (lower, upper)
}

/// A `light` tag as tool's postprocess leaves it, placed nowhere yet.
pub fn read_light_tag(reader: &TagLoader, path: &str) -> Option<CeLight> {
    let light = reader.load(path, "light", *b"ligh").ok()?;
    let root = light.root();
    let flare_path = root
        .read_tag_ref_path("lens flare")
        .filter(|flare| !flare.is_empty());
    let flare = flare_path
        .and_then(|flare| read_ce_flare(reader, &flare).ok())
        .map(Arc::new);
    // Tags on disk lack what tool's postprocess gives them for the game.
    let modifier = root.read_real_bounds("radius modifier");
    let radius_bounds = if modifier.lower < UNSET && modifier.upper < UNSET {
        [1.0, 1.0]
    } else {
        [modifier.lower, modifier.upper]
    };
    let radius = root
        .read_real("radius")
        .filter(|radius| *radius != 0.0)
        .unwrap_or(1.0);
    let angle = |name: &str| root.read_real(name).unwrap_or(0.0);
    let (lower, upper) = baked_colors(
        argb(root, "color lower bound"),
        argb(root, "color upper bound"),
    );
    Some(CeLight {
        object: 0,
        node: 0,
        position: [0.0; 3],
        forward: [1.0, 0.0, 0.0],
        marker_scale: 1.0,
        primary: None,
        change_color: None,
        lower,
        upper,
        interpolation: RgbInterpolation {
            hsv: has_flag(root, "interpolation flags", "blend in hsv"),
            long_way: has_flag(root, "interpolation flags", "...more colors"),
        },
        dynamic: has_flag(root, "flags", "dynamic"),
        spares_owner: has_flag(root, "flags", "don't light own object"),
        radius,
        radius_bounds,
        cone: baked_cone(angle("falloff angle"), angle("cutoff angle")),
        flare,
        fixed: None,
        held: crate::objects::lights_halo1::HeldLightColor::default(),
    })
}

#[cfg(test)]
mod tests {
    use super::keep_light;

    fn kept(scores: &[f32]) -> Vec<usize> {
        let mut slots = Vec::new();
        for (index, &score) in scores.iter().enumerate() {
            keep_light(&mut slots, index, score);
        }
        slots.into_iter().map(|(index, _)| index).collect()
    }

    #[test]
    fn slots_keep_discovery_order_not_strength() {
        // the stronger second light stays in slot 1
        assert_eq!(kept(&[0.2, 0.9]), vec![0, 1]);
    }

    #[test]
    fn a_stronger_light_replaces_the_first_lowest_slot() {
        assert_eq!(kept(&[0.5, 0.3, 0.4]), vec![0, 2]);
        assert_eq!(kept(&[0.3, 0.3, 0.4]), vec![2, 1]);
    }

    #[test]
    fn a_tie_keeps_the_earlier_light() {
        assert_eq!(kept(&[0.5, 0.3, 0.3]), vec![0, 1]);
    }

    #[test]
    fn a_negative_score_still_competes() {
        assert_eq!(kept(&[-0.2]), vec![0]);
        assert_eq!(kept(&[-0.2, -0.5, -0.1]), vec![0, 2]);
    }
}
