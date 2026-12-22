//! Halo 4's and Halo 2 Anniversary multiplayer's auto exposure
//! (H4-EXPOSURE, `todo/scenario-preview/briefs/notes-f15-h4exposure.md`).
//! The two MCC Sapiens run the same instructions (H2AMP addresses first,
//! then Halo 4's):
//!
//! - **The surface** (`c_screen_postprocess::downsample_generate`, H2AMP
//!   Sapien `0x140C490F0`, H4 `0x140C4AB40`): after the bloom curve fills
//!   `aux_small` (21), two 49 `downsample_4x4_gaussian` into `aux_tiny`
//!   (22) and `aux_mini` (23, a sixty-fourth of the frame, RGBA16F), then 35
//!   `exposure_downsample` from the mini into a 1 × 1 RGBA16F exposure
//!   surface (25–40, a ring of 16), its scale the camera fx's
//!   `sensitivity` (values +520); sampler 1 the rasterizer globals' default
//!   bitmap 7, `auto_exposure_weight`, clamped and bilinear. The game's
//!   source (H2AMP `explicit_shaders/postprocess/exposure_downsample.fx`):
//!   12 × 8 taps at `(x/24, y/16)`, x −11…11 and y −7…7 in odd steps, each
//!   weighted by the weight bitmap's green at the same coordinate; of each
//!   tap the linear intensity of its **colour** (`GetLinearColorIntensity`,
//!   `dot(rgb, (0.3086, 0.6094, 0.0820))`: the bloom curve's output, not its
//!   alpha); the weighted mean of `log2(1e-5 + i)` and `log2(1e-5 +` the
//!   weighted mean of `i)`, mixed by the sensitivity. Halo 4's and H2AMP's
//!   weight bitmap is their own (`blam_render::render::screen_postprocess_halo4::exposure::H4_EXPOSURE_WEIGHTS`, not Halo 3's).
//!   The surface joins a queue of three (`sub_140C025B0`); the update reads
//!   the oldest once three are in.
//! - **The update** (`s_real_exposure_parameter::calculate_new_value`,
//!   H2AMP `0x140C009B0`, H4 `0x140C01F10`, from `c_camera_fx_values::
//!   update` `0x140C01E80` once a frame before the view draws): an auto
//!   target is `prev + brightness − measured` (no measurement yet: no
//!   offset), clamped into `[min, max]`, pushed into a 120-entry history;
//!   the exposure moves only when it is below the target and below the
//!   history's least over the delay (`(int)(delay · tick rate)` entries,
//!   1…120), or above both and above its greatest; then by `t − e`, scaled
//!   by `clamp(blend speed / (tick rate / 30), 0, 1)` when `maximum change
//!   is relative`, and limited to ± `maximum change`. Halo 3 and Reach
//!   instead apply `min(blend, |e − t|·0.05)`.
//! - **The view** (`sub_140C01E80` +600): the exposure plus the screen
//!   effects' boost, unclamped (`effects::screen_effect_halo4::h4_view_exposure`).
//!
//! The game tick rate is 60 (`game_time_globals` +6 from the game options
//! +12, which `game_options_new` sets to `(int)(get_vblank_rate() + 0.5)`
//! (/ the debug divider, 1 in `.data`), and `get_vblank_rate` returns 60.0:
//! H2AMP Sapien `0x14052CC30` → `0x14044D5A0` → `0x140BD19F0`; H4 Sapien
//! `0x14052E600` → `0x14044F180` → `0x140BD2530`, divider `0x1424C3358`),
//! as Halo 3's, ODST's and Reach's (REACH-WIND). So the delay counts 60
//! entries a second, and the relative scale divides the blend speed by
//! `game_tick_rate_scalar_get` (`0x140458ED0`: tick rate / 30 = 2).
//!
//! A still view converges where `m(e) = brightness` (or a bound). The
//! measured log intensity is not one stop per stop here: the bloom curve
//! scales the colour by its own highlight term, so `m` can rise two stops
//! a stop, and setting the exposure to each target in turn (Halo 3's snap)
//! would swing between two values. A bracketed secant search closes in on
//! the fixed point.

use blam_tags::TagStruct;
use blam_tags_definitions::runtime::TagReference;

use crate::render::camera_fx_settings::{Param, WHITE_POINT_SCALE};

/// A still view's search for `m(e) = brightness`:
/// the exposures drawn so far whose clamped target lay above (`below`) and
/// below (`above`) them, with how far.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Bracket {
    /// `(e, g)` with `g = target − e > 0`: the fixed point is above `e`.
    below: Option<(f32, f32)>,
    /// `(e, g)` with `g < 0`.
    above: Option<(f32, f32)>,
}

impl Bracket {
    /// The next exposure to draw at after drawing at `e` with target `t`,
    /// or `Err(settled)` once within a hundredth of a stop.
    pub(super) fn next(&mut self, e: f32, t: f32) -> Result<f32, f32> {
        let g = t - e;
        if g.abs() < 0.01 {
            return Err(t);
        }
        if g > 0.0 {
            self.below = Some((e, g));
        } else {
            self.above = Some((e, g));
        }
        match (self.below, self.above) {
            (Some((lo, glo)), Some((hi, ghi))) => {
                if (hi - lo).abs() < 0.01 {
                    return Err(0.5 * (lo + hi));
                }
                // The secant between the two sides, kept inside them.
                let x = lo - glo * (hi - lo) / (ghi - glo);
                let (a, b) = (lo.min(hi), lo.max(hi));
                Ok(if x > a && x < b { x } else { 0.5 * (lo + hi) })
            }
            // One side known: the game's own target.
            _ => Ok(t),
        }
    }
}

// Halo 4's camera fx for an object with no level, its exposure and its filmic
// tone curve (from Baboon's h4/lighting): `c_camera_fx_values::
// get_render_exposure`, `SetFilmicToneCurveParameters` and the default colour
// grading.
/// The camera fx the preview frames Halo 4 objects with, its own choice (user
/// decision, 2026-11-04). `globals\defaults\default.camera_fx_settings` is
/// like no level (bloom 0.3, no self-illumination bloom or exposure, no tone
/// curve), so the preview takes one real level's instead:
/// `environments\solo\m80_delta\m80_cam_fx_global`, the set Cortana's
/// mission and her m81, m82 and m91 cinematics share (13 kit tags), without
/// its colour grading so nothing is tinted. Its exposure auto-adjusts, and
/// against a dark picture climbs to its `maximum`, +1, which is also the
/// maximum of 70 of the kit's 110 auto-exposed camera fx.
pub const H4_OBJECT_VIEW_STOPS: f32 = 1.0;

/// The preview camera fx's `filmic_tone_curve` (enabled): shoulder strength,
/// linear strength, linear angle, toe strength, toe numerator, toe
/// denominator, linear white point. Every one of the kit's 125 enabled
/// curves is this one.
pub const H4_FILMIC_CURVE: [f32; 7] =
    [0.2, 0.3, 0.2, 0.2, 0.01, 0.4, 4.0];

/// `SetFilmicToneCurveParameters` (X360 0x83AFD0A0): the five constants
/// `ApplyFilmicToneCurve` and `InverseFilmicToneCurve` read, each a splat.
/// A field within 1e-4 of zero makes the curve identity, whose constants
/// differ for the inverse.
pub fn h4_filmic_params(curve: [f32; 7], inverse: bool) -> [f32; 5] {
    let [a, b, c, d, e, f, w] = curve;
    if curve.iter().any(|field| field.abs() < 1e-4) {
        return if inverse {
            [1.0, 0.0, 0.0, 1.0, 0.0]
        } else {
            [0.0, 1.0, 0.0, 0.0, 1.0]
        };
    }
    let white = 1.0 / ((w * (a * w + c * b) + d * e) / (w * (a * w + b) + d * f) - e / f);
    [
        white * (a * f - a * e),
        white * (b * c * f - b * e),
        a * f,
        b * f,
        d * f * f,
    ]
}

/// `ApplyFilmicToneCurve`: `x(x·p0 + p1) / (x(x·p2 + p3) + p4)`.
#[cfg(test)]
fn apply_filmic(params: [f32; 5], x: f32) -> f32 {
    x * (x * params[0] + params[1]) / (x * (x * params[2] + params[3]) + params[4])
}

/// `c_camera_fx_values::get_render_exposure`: `2^stops / 1.4938016`.
pub fn h4_exposure(stops: f32) -> f32 {
    stops.exp2() * WHITE_POINT_SCALE
}

/// `c_camera_fx_values::g_HDR_target_stops` (X360 0x86E3C54C): the HDR
/// target holds light three stops down.
pub const H4_DARK_MULTIPLIER: f32 = 8.0;

/// The chosen filmic parameter of a view; grading's referenced textures
/// live in the camera FX table.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct H4CameraFx {
    pub filmic: Option<[f32; 7]>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct H4PostLayer {
    pub(super) filmic: Option<Param<Option<[f32; 7]>>>,
    pub(super) grading: Option<Param<Option<TagReference>>>,
}

impl H4PostLayer {
    pub(super) fn read(root: TagStruct<'_>) -> Self {
        let uses_default = |parameter: TagStruct<'_>| {
            parameter.read_flag_names("flags").unwrap_or_default().iter().any(|(_, name)| {
                name.to_ascii_lowercase().starts_with("use default")
            })
        };
        let filmic = root.descend("filmic_tone_curve").map(|curve| {
            let values = curve.has_flag("flags", "enabled").then(|| {
                [
                    "shoulder strength", "linear strength", "linear angle", "toe strength",
                    "toe numerator", "toe denominator", "linear white point",
                ].map(|name| curve.real(name))
            });
            Param::new(uses_default(curve), values)
        });
        let grading = root.descend("color_grading").map(|grading| {
            let reference = grading.reference("color grading texture")
                .map(|reference| TagReference { group: Some(reference.group), path: reference.name.to_owned() });
            Param::new(uses_default(grading), reference)
        });
        Self { filmic, grading }
    }

    pub(super) fn heap_bytes(&self) -> usize {
        self.grading.as_ref().and_then(|param| param.value.as_ref()).map_or(0, |reference| reference.path.capacity())
    }
}

/// The two bitmap references in `c_camera_fx_values::update` (Halo 4
/// `0x140875C40`, H2AMP `0x140873BB5`, H2AMP Sapien `0x140C02343`).
/// Indices identify distinct referenced bitmaps, including references
/// that may later fail to bind. `None` is the engine's unset reference.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct H4GradingTransition {
    current: Option<usize>,
    pending: Option<usize>,
    current_weight: f32,
    previous_eye: Option<[f32; 3]>,
}

impl H4GradingTransition {
    /// A cut substitutes zero for the fade time, retaining the promotion order.
    pub fn step(&mut self, desired: Option<usize>, eye: [f32; 3], game_dt: f32) {
        // `render_color_grading_fade_time`: H2AMP Sapien 0x142760954,
        // Halo 4 0x142476234. H2AMP 0x1408B70DE and H4 0x1408B9990 set
        // the cut above 5 wu.
        let cut = self.previous_eye.replace(eye).is_some_and(|old| {
            let [dx, dy, dz] = [0, 1, 2].map(|i| eye[i] - old[i]);
            dx * dx + dy * dy + dz * dz > 25.0
        });
        let step = if cut && game_dt > 0.0 { 1.0 } else { game_dt.max(0.0) / 10.0 };
        if self.current.is_none() {
            self.current = desired;
            self.current_weight = 1.0;
        }
        if desired != self.current {
            self.current_weight = (self.current_weight - step).max(0.0);
            if self.current_weight == 0.0 {
                // A third lookup requested before A→B has finished waits
                // for B to become current; it never replaces B mid-fade.
                self.current = self.pending;
                self.pending = desired;
                self.current_weight = 1.0;
            } else if self.pending.is_none() && step > 0.0 {
                self.pending = desired;
            }
        }
        if desired == self.current {
            self.current_weight = (self.current_weight + step).min(1.0);
            if self.current_weight == 1.0 {
                self.pending = None;
            }
        }
        if self.current == self.pending {
            self.pending = None;
            self.current_weight = 1.0;
        }
    }

    /// `SetColorGradingParameters` (H4 `0x1408BDB30`, H2AMP `0x1408BAC90`).
    /// The screen competes before binding. Do not normalize the weights
    /// after a failed bind, or discard a valid zero-weight second slot.
    pub fn slots(&self, screen: Option<(usize, f32)>) -> [(Option<usize>, f32); 2] {
        let mut slots = [(self.current, self.current_weight), (self.pending, 1.0 - self.current_weight)];
        if slots[1].1 > slots[0].1 {
            slots.swap(0, 1);
        }
        if let Some((lookup, strength)) = screen
            && strength > slots[1].1
        {
            let replace = usize::from(slots[0].1 != slots[1].1);
            slots[replace] = (Some(lookup), strength);
            slots[1 - replace].1 = 1.0 - strength;
        }
        slots
    }
}

#[cfg(test)]
mod camera_fx_chain_tests {
    use super::*;

    #[test]
    fn a_third_grading_lookup_waits_for_promotion_and_a_return_reverses_the_fade() {
        let game_dt = 1.0 / 30.0;
        let step = game_dt / 10.0;
        let mut transition = H4GradingTransition::default();
        let mut update = |id| {
            transition.step(Some(id), [0.0; 3], game_dt);
            transition.slots(None)
        };
        assert_eq!(update(0), [(Some(0), 1.0), (None, 0.0)]);
        let first = update(1);
        assert_eq!(first[0], (Some(0), 1.0 - step));
        assert_eq!(first[1], (Some(1), 1.0 - first[0].1));
        assert_eq!(update(0), [(Some(0), 1.0), (None, 0.0)]);
        update(1);
        let mut weight = first[0].1;
        let mut updates = 1;
        while weight > step {
            weight -= step;
            let slots = update(2);
            let mut expected = [(Some(0), weight), (Some(1), 1.0 - weight)];
            if weight < 0.5 {
                expected.swap(0, 1);
            }
            assert_eq!(slots, expected);
            updates += 1;
        }
        assert!((299..=300).contains(&updates));
        assert_eq!(update(2), [(Some(1), 1.0), (Some(2), 0.0)]);
        assert_eq!(update(2)[0], (Some(1), first[0].1));
    }

    #[test]
    fn grading_cuts_bootstrap_and_screen_effects_compete_before_binding() {
        let mut t = H4GradingTransition::default();
        t.step(Some(0), [0.0; 3], 1.0 / 30.0);
        t.step(Some(1), [5.0, 0.0, 0.0], 1.0 / 30.0);
        assert_eq!(t.slots(None)[0].0, Some(0));
        t.step(Some(0), [5.0, 0.0, 0.0], 1.0 / 30.0);
        t.step(Some(1), [10.01, 0.0, 0.0], 1.0 / 30.0);
        assert_eq!(t.slots(None), [(None, 1.0), (Some(1), 0.0)]);
        t.step(Some(1), [10.01, 0.0, 0.0], 1.0 / 30.0);
        assert_eq!(t.slots(None), [(Some(1), 1.0), (None, 0.0)]);
        t.current_weight = 0.25;
        t.pending = Some(2);
        assert_eq!(t.slots(Some((3, 0.25))), [(Some(2), 0.75), (Some(1), 0.25)]);
        assert_eq!(t.slots(Some((3, 0.875))), [(Some(2), 0.125), (Some(3), 0.875)]);
        t.current_weight = 0.5;
        assert_eq!(t.slots(Some((3, 0.75))), [(Some(3), 0.75), (Some(2), 0.25)]);
        t.step(None, [10.01, 0.0, 0.0], 1.0 / 30.0);
        assert_eq!(t.slots(None)[0].0, Some(2));
    }

}

#[cfg(test)]
mod object_view_tests {
    use super::*;

    /// The curve maps its white point to 1 and darkens the toe; with a field
    /// at zero it is identity, both ways.
    #[test]
    fn the_filmic_curve_reaches_one_at_its_white_point() {
        let params = h4_filmic_params(H4_FILMIC_CURVE, false);
        assert!((apply_filmic(params, 4.0) - 1.0).abs() < 1e-5);
        assert!(apply_filmic(params, 0.1) < 0.1, "the toe is darker");
        let identity = h4_filmic_params([0.0, 0.3, 0.2, 0.2, 0.01, 0.4, 4.0], false);
        assert_eq!(apply_filmic(identity, 0.37), 0.37);
        assert_eq!(h4_filmic_params([0.0; 7], true), [1.0, 0.0, 0.0, 1.0, 0.0]);
    }

    /// With `BLAM_TEST_H4EK`: the object view's camera fx is
    /// `m80_cam_fx_global`'s, as its doc says.
    #[test]
    #[allow(clippy::disallowed_methods, reason = "compare against the kit's stored camera settings")]
    fn the_object_view_camera_fx_is_m80s() -> Result<(), Box<dyn std::error::Error>> {
        let Some(tags) = blam_tags::test_kits::game_kit_tags(blam_tags::game::GameId::Halo4) else {
            return Ok(());
        };
        let path = tags.join("environments/solo/m80_delta/m80_cam_fx_global.camera_fx_settings");
        let tag = blam_tags::TagFile::read(path)?;
        let root = tag.root();
        let real = |holder, field| root.descend(holder).and_then(|holder| holder.read_real(field));
        assert_eq!(real("exposure", "maximum"), Some(H4_OBJECT_VIEW_STOPS));
        assert_eq!(
            real("self_illum_preferred", "preferred exposure"),
            Some(crate::render::render_objects_static_lighting_halo4::SELF_ILLUM_PREFERRED)
        );
        assert_eq!(real("self_illum_scale", "exposure change"), Some(crate::render::render_objects_static_lighting_halo4::SELF_ILLUM_CHANGE));
        let curve = [
            "shoulder strength",
            "linear strength",
            "linear angle",
            "toe strength",
            "toe numerator",
            "toe denominator",
            "linear white point",
        ];
        assert_eq!(
            curve.map(|field| real("filmic_tone_curve", field)),
            H4_FILMIC_CURVE.map(Some)
        );
        Ok(())
    }
}
