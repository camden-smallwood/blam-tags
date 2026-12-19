//! Halo 4's volumetric light shafts: the sun or fog light they stream from
//! and the explicit 209 constants (`c_screen_postprocess::RenderLightShaftBuffer`
//! M `0x1408BD370`, decompiled for package W1c; 1-h4 §5.6). The blended
//! shaft values are [`Halo4FogExtrasBlend::shaft`] (`patchy_fog_halo4`).
//!
//! # The rule
//!
//! Skipped when the throttle's flag 0x40 is set or the blended shaft weight
//! (+364, 1 after the tag load wherever any setting has a shaft) is at most
//! 1e−4. The source: with no fog light weight (+80 ≤ 0), the camera BSP's
//! baked sun (`sub_1408BCC80`: the `Lbsp` flag 0x200; else the first active
//! BSP with one): direction `−Lbsp +36`, colour `shaft tint × Lbsp +48`;
//! otherwise the blended fog light's direction (+240), colour the shaft tint,
//! times `+252 / +264` when +264 is above 0. Those lanes are normalized
//! separately by the atmosphere blend; the shaft pass doesn't reapply
//! either weight. Then: squared direction length and absolute luminance at
//! least 1e−4, the decay non-zero, the direction normalised, `eye + direction`
//! in front of the camera and `facing = direction · forward > 0`.
//!
//! - extract (entry 0, accumulation → surface 47 at ½): `ps_scale.x` and
//!   `vs_near_mask_depth` the projected depth of a point `minimum caster
//!   distance` ahead (cbuffer `0x410000`); then explicit 159 entry 3
//!   (`downsample_block_bloom_2x2`'s "simple downsample that outputs
//!   intensity in alpha") 47 → 48 at ¼;
//! - expand (entry 1, 48 → 49 at ¼): `ps_screen_sun_pos` = the sun's screen
//!   position over the window, `maximum screen distance`, `sample density`;
//!   `ps_screen_sun_col` = `facing · colour`, the decay; `ps_screen_maximum_range`
//!   = `(n, min(n, 64))` with `n = ceil(ln(1/256) / ln(decay))`, or
//!   `(64, 64)` for a decay within 1e-4 of 1 or above.
//!
//! Surface 49 is then added into the bloom: `postprocess_bloom_buffer` (M
//! `0x1408BF920`) runs explicit 10 entry 1 (`add_three_ps`: `+ ps_scale.a ·
//! shafts`, `ps_scale.a` = 1) in place of entry 0 for the small add.

use crate::sky_atm::patchy_fog_halo4::{Halo4FogExtrasBlend, Halo4LightShaft};
use blam_tags::math::color_math::rgb_luminance_halo4;

/// Where the shafts stream from this view.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo4LightShaftSource {
    /// Unit, toward the light.
    pub direction: [f32; 3],
    pub colour: [f32; 3],
}

/// The source (module doc): `suns` are the active BSPs' baked suns
/// (direction, intensity), the camera BSP's first. `None` when the shafts
/// do not run: no shaft weight, no source, a zero colour or decay.
pub fn halo4_light_shaft_source(blend: &Halo4FogExtrasBlend, suns: &[([f32; 3], [f32; 3])]) -> Option<Halo4LightShaftSource> {
    let shaft = &blend.shaft;
    if shaft.intensity.partial_cmp(&1e-4) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    let (direction, colour) = if blend.fog_light_weight <= 0.0 {
        let (dir, intensity) = suns.first()?;
        ([-dir[0], -dir[1], -dir[2]], std::array::from_fn(|k| shaft.tint[k] * intensity[k]))
    } else if blend.fog_light_sun_weight > 0.0 {
        let w = blend.fog_light_sun_weight;
        (blend.fog_light_direction, std::array::from_fn(|k| blend.fog_light_colour[k] / w * shaft.tint[k]))
    } else {
        (blend.fog_light_direction, shaft.tint)
    };
    // H4 Sapien 0x140C493E0 → 0x1404FB090, H2AMP 0x140C47A10
    // → 0x1404F9220: the absolute value follows the weighted sum.
    let squared = direction[0] * direction[0] + direction[1] * direction[1] + direction[2] * direction[2];
    if !(squared >= 1e-4 && rgb_luminance_halo4(colour).abs() >= 1e-4 && shaft.decay.abs() >= 1e-4) {
        return None;
    }
    let d = squared.sqrt();
    Some(Halo4LightShaftSource { direction: direction.map(|c| c / d), colour })
}

/// The expand's three registers and the extract's mask distance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo4LightShaftConstants {
    pub screen_sun_pos: [f32; 4],
    pub screen_sun_col: [f32; 4],
    pub screen_maximum_range: [f32; 4],
    /// The extract masks pixels nearer than this (world units).
    pub minimum_caster_distance: f32,
}

/// `ps_screen_maximum_range`'s count for `decay`.
pub fn ray_samples(decay: f32) -> [f32; 2] {
    // Both lanes receive 64 in MCC: H2AMP Sapien 0x140C47E4C/53,
    // H2AMP tag test 0x1408BAB4C/53, H4 Sapien 0x140C4981C/23,
    // and H4 tag test 0x1408BD9EC/F3.
    if (decay - 1.0).abs() < 1e-4 || decay >= 1.0 {
        return [64.0, 64.0];
    }
    let n = ((1.0f32 / 256.0).ln() / decay.ln()).ceil();
    [n, n.min(64.0)]
}

/// The constants for a view looking along `forward` whose `eye + direction`
/// lands at screen position `sun_uv` (window-relative, origin top left;
/// `None` when it is behind the camera). `None` when the light is behind.
pub fn halo4_light_shaft_constants(source: &Halo4LightShaftSource, shaft: &Halo4LightShaft, forward: [f32; 3], sun_uv: Option<[f32; 2]>) -> Option<Halo4LightShaftConstants> {
    let uv = sun_uv?;
    let facing = source.direction[0] * forward[0] + source.direction[1] * forward[1] + source.direction[2] * forward[2];
    if facing.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return None;
    }
    let [n, clamped] = ray_samples(shaft.decay);
    Some(Halo4LightShaftConstants {
        screen_sun_pos: [uv[0], uv[1], shaft.maximum_screen_distance, shaft.sample_density],
        screen_sun_col: [facing * source.colour[0], facing * source.colour[1], facing * source.colour[2], shaft.decay],
        screen_maximum_range: [n, clamped, 0.0, 0.0],
        minimum_caster_distance: shaft.minimum_caster_distance,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blend(fog_light: bool) -> Halo4FogExtrasBlend {
        Halo4FogExtrasBlend {
            shaft: Halo4LightShaft { tint: [1.0, 0.5, 0.25], intensity: 1.0, decay: 0.5, maximum_screen_distance: 100.0, sample_density: 2.0, minimum_caster_distance: 100.0 },
            fog_light_weight: if fog_light { 1.0 } else { 0.0 },
            fog_light_direction: [0.0, 0.0, 0.5],
            ..Halo4FogExtrasBlend::default()
        }
    }

    #[test]
    fn shaft_admission_uses_absolute_luminance_and_squared_direction_length() {
        let mut fog = blend(true);
        let accepts = |fog: &Halo4FogExtrasBlend| halo4_light_shaft_source(fog, &[]).is_some();
        fog.shaft.tint = [0.0, 0.0, 0.001];
        assert!(!accepts(&fog), "blue above the vector-length threshold but below the luminance threshold");
        fog.shaft.tint = [0.0, -0.001, 0.0];
        assert!(accepts(&fog));
        fog.shaft.tint = [0.71516, -0.212671, 0.0];
        assert!(!accepts(&fog), "opposing channels cancel before absolute value");
        fog.shaft.tint = [1.0; 3];
        fog.fog_light_direction = [0.00999, 0.0, 0.0];
        assert!(!accepts(&fog));
        fog.fog_light_direction = [0.01, 0.0, 0.0];
        assert!(accepts(&fog), "a squared length equal to the threshold passes");
        fog.fog_light_direction = [f32::NAN, 0.0, 0.0];
        assert!(!accepts(&fog), "native requires an ordered squared length");
        fog.fog_light_direction = [1.0, 0.0, 0.0];
        fog.shaft.tint[0] = f32::NAN;
        assert!(!accepts(&fog), "native requires an ordered luminance");
        fog.shaft.tint = [1.0; 3];
        fog.shaft.decay = f32::NAN;
        assert!(!accepts(&fog), "native requires an ordered decay");
        fog.shaft.decay = 0.8;
        fog.shaft.intensity = f32::NAN;
        assert!(!accepts(&fog), "native requires an ordered shaft weight");
    }

    /// No fog light: the sun streams, its colour × the tint; with a fog
    /// light its direction and the tint alone (the control: the sun's
    /// direction is not the fog light's).
    #[test]
    fn the_source_is_the_sun_or_the_fog_light() {
        let sun = [([0.0, -1.0, 0.0], [2.0, 2.0, 2.0])];
        let s = halo4_light_shaft_source(&blend(false), &sun).expect("the sun streams");
        assert_eq!(s.direction, [0.0, 1.0, 0.0]);
        assert_eq!(s.colour, [2.0, 1.0, 0.5]);
        let f = halo4_light_shaft_source(&blend(true), &sun).expect("the fog light streams");
        assert_eq!((f.direction, f.colour), ([0.0, 0.0, 1.0], [1.0, 0.5, 0.25]));
        assert!(halo4_light_shaft_source(&blend(false), &[]).is_none(), "no sun, no fog light: nothing");
        let mut none = blend(false);
        none.shaft.intensity = 0.0;
        assert!(halo4_light_shaft_source(&none, &sun).is_none(), "no shaft weight");
    }

    /// The regular branch preserves the unclamped count, including
    /// Zanzibar's 25; the near-one branch writes 64 in both lanes.
    #[test]
    fn the_constants_follow_the_decay_and_facing() {
        assert_eq!(ray_samples(0.6), [11.0, 11.0]);
        assert_eq!(ray_samples(0.8), [25.0, 25.0]);
        assert_eq!(ray_samples(0.99), [552.0, 64.0]);
        assert!(ray_samples(0.9998)[0] > 64.0);
        assert_eq!(ray_samples(0.99995), [64.0, 64.0]);
        assert_eq!(ray_samples(1.0), [64.0, 64.0]);
        assert_eq!(ray_samples(1.01), [64.0, 64.0]);
        let s = Halo4LightShaftSource { direction: [1.0, 0.0, 0.0], colour: [1.0; 3] };
        let shaft = blend(false).shaft;
        let c = halo4_light_shaft_constants(&s, &shaft, [0.8, 0.6, 0.0], Some([0.5, 0.4])).expect("in front");
        assert_eq!(c.screen_sun_pos, [0.5, 0.4, 100.0, 2.0]);
        assert!((c.screen_sun_col[0] - 0.8).abs() < 1e-6 && c.screen_sun_col[3] == 0.5);
        assert!(halo4_light_shaft_constants(&s, &shaft, [-1.0, 0.0, 0.0], Some([0.5, 0.4])).is_none());
        assert!(halo4_light_shaft_constants(&s, &shaft, [1.0, 0.0, 0.0], None).is_none());
    }
}
