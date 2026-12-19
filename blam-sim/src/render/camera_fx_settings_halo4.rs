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
//!   is relative`, and limited to ± `maximum change` ([`H4ExposureMeter::
//!   update`]). Not Halo 3's or Reach's blend (`min(blend, |e − t|·0.05)`).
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
//! would swing between two values. [`H4ExposureMeter::snap`] and
//! `H4ExposureMeter::settle` instead bracket the fixed point and close
//! in on it by secant steps.

use std::collections::VecDeque;

use crate::render::camera_fx_settings::{EXPOSURE_QUEUE, Exposure, exposure_target};

/// `MAX_EXPOSURE_BUFFER`: 120 (`calculate_new_value`'s wrap).
pub const H4_EXPOSURE_HISTORY: usize = 120;

/// The game tick rate the delay and the relative scale count in (module
/// doc): Halo 4's MCC rate.
const TICK_RATE: f32 = crate::game::game_rules::MCC_TICK_RATE;

/// The chosen exposure parameter's movement: `maximum change` and its
/// `maximum change is relative` flag.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct H4ExposureRule {
    pub max_change: f32,
    pub relative: bool,
}

impl Default for H4ExposureRule {
    /// The engine's own exposure parameter (`set(0, 0.05, 0.05, …)`,
    /// absolute), for a level with no default tag.
    fn default() -> Self {
        Self { max_change: 0.05, relative: false }
    }
}

/// Snaps the first-frame settle takes at most.
const MAX_SNAPS: u8 = 16;

/// Read-backs of frames drawn before a snap that may still arrive
/// (`halo3::exposure::ExposureReadback` keeps up to four).
const SNAP_WAIT: usize = 4;

/// A still view's search for `m(e) = brightness` ([`H4ExposureMeter::snap`]):
/// the exposures drawn so far whose clamped target lay above (`below`) and
/// below (`above`) them, with how far.
#[derive(Debug, Clone, Copy, Default)]
struct Bracket {
    /// `(e, g)` with `g = target − e > 0`: the fixed point is above `e`.
    below: Option<(f32, f32)>,
    /// `(e, g)` with `g < 0`.
    above: Option<(f32, f32)>,
}

impl Bracket {
    /// The next exposure to draw at after drawing at `e` with target `t`,
    /// or `Err(settled)` once within a hundredth of a stop.
    fn next(&mut self, e: f32, t: f32) -> Result<f32, f32> {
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

/// An auto level's exposure state (`c_exposure` over `calculate_new_value`,
/// module doc).
#[derive(Debug, Clone)]
pub struct H4ExposureMeter {
    /// The exposure the last frame drew at (`*(a2 + 0)`).
    pub prev: f32,
    /// The exposure, stops (`*(a2 + 4)`).
    pub exposure: f32,
    history: [f32; H4_EXPOSURE_HISTORY],
    index: usize,
    /// Measurements drawn and not yet read, oldest first.
    queue: VecDeque<f32>,
    bracket: Bracket,
    snap_wait: usize,
    snaps: u8,
    /// Whether the first-frame settle has converged ([`Self::snap`]).
    pub settled: bool,
}

impl Default for H4ExposureMeter {
    /// 0 stops, an empty history and queue.
    fn default() -> Self {
        Self { prev: 0.0, exposure: 0.0, history: [0.0; H4_EXPOSURE_HISTORY], index: 0, queue: VecDeque::new(), bracket: Bracket::default(), snap_wait: 0, snaps: 0, settled: false }
    }
}

impl H4ExposureMeter {
    /// A meter holding `e` (a still view drawn at `e` while settling).
    #[cfg(any(test, feature = "test-support"))]
    pub fn at(e: f32) -> Self {
        let mut meter = Self::default();
        meter.hold(e);
        meter
    }

    /// One frame's `calculate_new_value` for an auto `exposure` moving by
    /// `rule` (module doc).
    pub fn update(&mut self, exposure: &Exposure, rule: H4ExposureRule) {
        let measured = if self.queue.len() == EXPOSURE_QUEUE { self.queue.front().copied() } else { None };
        let target = exposure_target(exposure, self.prev, measured);
        self.prev = self.exposure;
        self.history[self.index] = target;
        self.index = (self.index + 1) % H4_EXPOSURE_HISTORY;
        let search = ((exposure.delay * TICK_RATE) as i32).clamp(1, H4_EXPOSURE_HISTORY as i32) as usize;
        let recent = (0..search).map(|k| self.history[(self.index + H4_EXPOSURE_HISTORY - 1 - k) % H4_EXPOSURE_HISTORY]);
        let (least, most) = recent.fold((f32::MAX, f32::MIN), |(lo, hi), t| (lo.min(t), hi.max(t)));
        let e = self.exposure;
        if (e < target && e < least) || (e > target && e > most) {
            let mut delta = target - e;
            if rule.relative {
                // `game_tick_rate_scalar_get` is an integer (tick rate / 30).
                let scalar = crate::game::game_rules::game_tick_rate_scalar(TICK_RATE);
                delta *= (exposure.blend_speed / scalar).clamp(0.0, 1.0);
            }
            let step = if delta <= 0.0 { delta.max(-rule.max_change) } else { delta.min(rule.max_change) };
            self.exposure = e + step;
        }
    }

    /// The surfaces read back since the last frame, oldest first: each
    /// joins the queue (`sub_140C025B0`) and the meter takes one update.
    pub fn step(&mut self, exposure: &Exposure, rule: H4ExposureRule, measured: &[f32]) {
        for &m in measured {
            self.queue.push_back(m);
            if self.queue.len() > EXPOSURE_QUEUE {
                self.queue.pop_front();
            }
            self.update(exposure, rule);
        }
    }

    /// Hold `e`: the exposure, its history and no queued surface.
    fn hold(&mut self, e: f32) {
        self.prev = e;
        self.exposure = e;
        self.history = [e; H4_EXPOSURE_HISTORY];
        self.queue.clear();
    }

    /// A view not yet shown (FIRST-FRAME): each surface of a frame drawn
    /// at the meter's exposure brackets the fixed point (module doc); the
    /// meter moves to the next exposure to try and waits out the frames
    /// still in flight. Settled once within a hundredth of a stop, or after
    /// [`MAX_SNAPS`]; the history holds it, so the game's adaptation goes on
    /// from there once the view shows.
    pub fn snap(&mut self, exposure: &Exposure, measured: &[f32]) {
        for &m in measured {
            if self.settled {
                break;
            }
            if self.snap_wait > 0 {
                self.snap_wait -= 1;
                continue;
            }
            let e = self.exposure;
            let t = exposure_target(exposure, e, Some(m));
            self.snaps += 1;
            match self.bracket.next(e, t) {
                Ok(next) => {
                    self.hold(next);
                    self.snap_wait = SNAP_WAIT;
                    self.settled = self.snaps >= MAX_SNAPS;
                }
                Err(settled) => {
                    self.hold(settled);
                    self.settled = true;
                }
            }
        }
    }

    /// The exposure a still view settles at: `measure(e)` is the exposure
    /// surface of the view drawn at `e`; the same search as [`Self::snap`],
    /// drawn at once. The meter holds the result.
    #[cfg(any(test, feature = "test-support"))]
    pub fn settle(&mut self, exposure: &Exposure, mut measure: impl FnMut(f32) -> Option<f32>) -> f32 {
        let mut bracket = Bracket::default();
        let mut e = self.exposure;
        for _ in 0..MAX_SNAPS {
            let Some(m) = measure(e) else { break };
            match bracket.next(e, exposure_target(exposure, e, Some(m))) {
                Ok(next) => e = next,
                Err(settled) => {
                    e = settled;
                    break;
                }
            }
        }
        self.hold(e);
        self.settled = true;
        e
    }
}

// Halo 4's camera fx for an object with no level, its exposure and its filmic
// tone curve (from Baboon's h4/lighting): `c_camera_fx_values::
// get_render_exposure`, `SetFilmicToneCurveParameters` and the default colour
// grading.
/// MCC's scale on the render exposure (`xmmword_1424A1488` +0x2C):
/// `get_render_exposure` (X360 0x82B97C98) divides `2^stops` by it.
const EXPOSURE_SCALE: f32 = 1.493_801_6;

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
    stops.exp2() / EXPOSURE_SCALE
}

/// `c_camera_fx_values::g_HDR_target_stops` (X360 0x86E3C54C): the HDR
/// target holds light three stops down.
pub const H4_DARK_MULTIPLIER: f32 = 8.0;

/// `globals\defaults\default`'s colour grading texture: the camera fx
/// settings the game falls back on with no cluster to read others from
/// (`c_player_view::setup_camera_fx_parameters`, X360 0x82B704C8).
pub fn read_h4_color_grading(
    reader: &crate::tag_files::tag_loader::TagLoader,
) -> Option<crate::bitmaps::bitmap_images::Gen3Bitmap> {
    let settings = reader
        .load("globals\\defaults\\default", "camera_fx_settings", *b"cfxs")
        .ok()?;
    let grading = settings.root().descend("color_grading")?;
    let path = grading
        .read_tag_ref_path("color grading texture")
        .filter(|path| !path.is_empty())?;
    crate::bitmaps::bitmap_images::read_gen3_bitmap(
        reader,
        &path,
        0,
        blam_tags::bitmap::SamplerKind::Volume,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn auto(min: f32, max: f32, brightness: f32) -> Exposure {
        Exposure { auto: true, stops: 0.0, min, max, brightness, blend_speed: 0.6, delay: 0.1 }
    }

    /// The shader parses and validates; another sensitivity is another
    /// shader.
    /// of the way) moves far less.
    #[test]
    fn the_meter_moves_by_maximum_change() {
        let exposure = auto(-0.5, 1.25, 0.0);
        let rule = H4ExposureRule { max_change: 0.5, relative: true };
        let mut meter = H4ExposureMeter::default();
        // Surfaces reading 1 stop under the brightness: the third update
        // reads the first (target 0 + 0 − (−1) = 1), and the delay's six
        // entries (0.1 s at 60 ticks) hold the two earlier targets of 0
        // until the eighth.
        meter.step(&exposure, rule, &[-1.0; 7]);
        assert_eq!(meter.exposure, 0.0, "held while the delay's history is below the exposure");
        meter.step(&exposure, rule, &[-1.0]);
        // Relative: 1 · 0.6 / (60 / 30).
        assert!((meter.exposure - 0.3).abs() < 1e-6, "{}", meter.exposure);
        let mut absolute = H4ExposureMeter::default();
        absolute.step(&exposure, H4ExposureRule { max_change: 0.5, relative: false }, &[-1.0; 8]);
        assert!((absolute.exposure - 0.5).abs() < 1e-6, "absolute: at most maximum change");
        let halo3_blend = 0.6f32.min(1.0 * 0.05);
        assert!((meter.exposure - halo3_blend).abs() > 0.2, "control: Halo 3's rule would move {halo3_blend}");
    }

    /// The snap finds `m(e) = brightness` where `m` rises two stops a stop
    /// (the bloom curve's highlight term), and holds a bound when the
    /// target lies past it. The control: Halo 3's snap (the target each
    /// time) swings between two exposures.
    #[test]
    fn the_snap_brackets_the_fixed_point() {
        let m = |e: f32| -9.0 + 2.0 * e;
        let exposure = auto(-0.5, 1.25, -8.0);
        let mut meter = H4ExposureMeter::default();
        let settled = meter.settle(&exposure, |e| Some(m(e)));
        assert!((settled - 0.5).abs() < 0.02, "m(e) = −8 at 0.5: {settled}");
        let mut live = H4ExposureMeter::default();
        let mut frames = 0;
        while !live.settled && frames < 200 {
            let e = live.exposure;
            live.snap(&exposure, &[m(e)]);
            frames += 1;
        }
        assert!(live.settled && (live.exposure - 0.5).abs() < 0.02, "live: {} after {frames}", live.exposure);
        let mut e = 0.0f32;
        let mut seen = Vec::new();
        for _ in 0..6 {
            e = exposure_target(&exposure, e, Some(m(e)));
            seen.push(e);
        }
        assert!((seen[4] - seen[2]).abs() < 1e-6 && (seen[3] - seen[2]).abs() > 0.5, "control: the naive snap swings {seen:?}");
        // Bright everywhere: the minimum.
        let bright = H4ExposureMeter::default().settle(&exposure, |e| Some(m(e) + 6.0));
        assert_eq!(bright, -0.5);
        let dark = H4ExposureMeter::default().settle(&exposure, |e| Some(m(e) - 6.0));
        assert_eq!(dark, 1.25);
    }
}

// The camera fx chain a Halo 4 level view takes (`c_camera_fx_values::update`
// over the cluster palette entry, the scenario's and the default's), from
// Baboon's next/level/halo4_compose.

/// A Halo 4 level's camera fx: its tags and palette (H4-A's), and each
/// BSP's cluster palette indices.
#[derive(Debug, Clone, Default)]
pub struct H4CameraFx {
    pub in_use: crate::scenario::scenario_level_assembly::CameraFxInUse,
    pub clusters: Vec<(u8, Vec<Option<u16>>)>,
}

impl H4CameraFx {
    pub fn from_assembly(assembly: &crate::scenario::scenario_level_assembly_halo4::Halo4LevelAssembly) -> Self {
        Self { in_use: assembly.camera_fx.clone(), clusters: assembly.bsps.iter().map(|b| (b.index, b.camera_fx.clone())).collect() }
    }

    /// The camera cluster's palette entry index, if it names one.
    pub fn entry_index(&self, cluster: Option<(u8, u16)>) -> Option<usize> {
        let (bsp, cluster) = cluster?;
        let (_, clusters) = self.clusters.iter().find(|(b, _)| *b == bsp)?;
        clusters.get(usize::from(cluster)).copied().flatten().map(usize::from).filter(|&i| i < self.in_use.palette.len())
    }

    /// The sources highest first: the cluster palette entry's tag, the
    /// scenario's, the default's (each `None` where the level has none).
    pub fn sources(&self, cluster: Option<(u8, u16)>) -> [Option<&crate::scenario::scenario_level_assembly::CameraFxTag>; 3] {
        self.sources_of(self.entry_index(cluster))
    }

    /// [`Self::sources`] for palette entry `entry` (`None`: no entry).
    pub fn sources_of(&self, entry: Option<usize>) -> [Option<&crate::scenario::scenario_level_assembly::CameraFxTag>; 3] {
        let tag = |i: Option<usize>| i.and_then(|i| self.in_use.tags.get(i));
        let own = entry.and_then(|i| self.in_use.palette.get(i)).and_then(|e| e.settings);
        [tag(own), tag(self.in_use.scenario), tag(self.in_use.default)]
    }

    /// The sources' tag paths, highest first.
    pub fn paths(&self, cluster: Option<(u8, u16)>) -> Vec<String> {
        self.sources(cluster).iter().flatten().map(|t| t.tag.path.clone()).collect()
    }

    /// Resolve each postprocess parameter independently at load, for the
    /// unassigned camera and every cluster palette entry.
    pub fn post_choices(&self, reader: &crate::tag_files::tag_loader::TagLoader) -> Vec<H4PostChoice> {
        std::iter::once(None).chain((0..self.in_use.palette.len()).map(Some)).map(|entry| {
            let paths: Vec<_> = self.sources_of(entry).iter().flatten().map(|tag| tag.tag.path.clone()).collect();
            halo4_post_choice(reader, &paths)
        }).collect()
    }

    /// The exposure parameter `choose_valid_parameter` picks for palette
    /// entry `entry` (the first source not `use default`, else the last):
    /// its `maximum change` and `maximum change is relative`
    /// (`calculate_new_value` reads `+8` and flag bit 1).
    pub fn exposure_rule(&self, entry: Option<usize>) -> crate::render::camera_fx_settings_halo4::H4ExposureRule {
        use crate::render::camera_fx_settings::parameter_flag;
        let mut chosen = None;
        for tag in self.sources_of(entry.filter(|&i| i < self.in_use.palette.len())).into_iter().flatten() {
            let e = &tag.settings.exposure;
            chosen = Some(crate::render::camera_fx_settings_halo4::H4ExposureRule {
                max_change: e.maximum_change,
                relative: parameter_flag(&e.flags, "maximum change is relative"),
            });
            if !parameter_flag(&e.flags, "use default (ignore these values)") {
                break;
            }
        }
        chosen.unwrap_or_default()
    }

    /// `c_camera_fx_values::update` for a view in `cluster` (module doc).
    pub fn values(&self, cluster: Option<(u8, u16)>) -> crate::render::camera_fx_settings::CameraFxValues {
        self.values_of(self.entry_index(cluster))
    }

    /// [`Self::values`] for palette entry `entry` (`None`: no entry).
    pub fn values_of(&self, entry: Option<usize>) -> crate::render::camera_fx_settings::CameraFxValues {
        let entry = entry.filter(|&i| i < self.in_use.palette.len());
        let [own, scenario, default] = self.sources_of(entry).map(|t| t.map(|t| crate::render::camera_fx_settings::CameraFxLayer::from_tag(&t.settings)));
        let palette = entry.map(|i| &self.in_use.palette[i]).map(|e| crate::render::camera_fx_settings::PaletteOverride {
            force_exposure: e.force_exposure,
            force_auto_exposure: e.force_auto_exposure,
            override_exposure_bounds: e.override_exposure_bounds,
            override_inherent_bloom: crate::scenario::scenario_level_assembly_halo4::halo4_bloom_override_applies(e),
            forced_exposure: e.forced_exposure,
            exposure_min: e.exposure_bounds.0,
            exposure_max: e.exposure_bounds.1,
            inherent_bloom: e.inherent_bloom,
            bloom_intensity: e.bloom_intensity,
        });
        crate::render::camera_fx_settings::camera_fx_values(own.as_ref(), scenario.as_ref(), default.as_ref(), palette.as_ref())
    }
}

/// Halo 4's two composite parameters, chosen over the sources.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct H4PostChoice {
    /// `filmic_tone_curve`'s seven fields when its `enabled` bit is set;
    /// `None` draws the identity curve (`SetFilmicToneCurveParameters`,
    /// Halo 4 tag test `0x1408BDE30`).
    pub filmic: Option<[f32; 7]>,
    /// `color_grading`'s texture.
    pub grading: Option<String>,
}

/// `choose_valid_parameter` (as `CameraFxChain::choose`) for one struct of
/// tags read in order: the first whose `flags` lack `use default (ignore
/// these values)`, else the last read.
pub fn choose_struct<'a>(roots: &[blam_tags::TagStruct<'a>], name: &str) -> Option<(blam_tags::TagStruct<'a>, Vec<String>)> {
    let mut chosen = None;
    for root in roots {
        let Some(found) = root.descend(name) else { continue };
        let flags: Vec<String> = found.read_flag_names("flags").unwrap_or_default().into_iter().map(|(_, n)| n.to_ascii_lowercase()).collect();
        let use_default = flags.iter().any(|f| f.starts_with("use default"));
        chosen = Some((found, flags));
        if !use_default {
            break;
        }
    }
    chosen
}

/// The composite's filmic curve and grading texture over the tags at
/// `paths` (highest first).
pub fn halo4_post_choice(reader: &crate::tag_files::tag_loader::TagLoader, paths: &[String]) -> H4PostChoice {
    let tags: Vec<_> = paths.iter().filter_map(|path| reader.load(path, "camera_fx_settings", *b"cfxs").ok()).collect();
    let roots: Vec<blam_tags::TagStruct<'_>> = tags.iter().map(|t| t.root()).collect();
    post_choice_of(&roots)
}

/// [`halo4_post_choice`] over the roots already read.
pub fn post_choice_of(roots: &[blam_tags::TagStruct<'_>]) -> H4PostChoice {
    let filmic = choose_struct(roots, "filmic_tone_curve").filter(|(_, flags)| flags.iter().any(|f| f == "enabled")).map(|(curve, _)| {
        let real = |name: &str| curve.read_real(name).unwrap_or(0.0);
        [
            real("shoulder strength"),
            real("linear strength"),
            real("linear angle"),
            real("toe strength"),
            real("toe numerator"),
            real("toe denominator"),
            real("linear white point"),
        ]
    });
    let grading = choose_struct(roots, "color_grading").and_then(|(grading, _)| grading.read_tag_ref_path("color grading texture")).filter(|p| !p.is_empty());
    H4PostChoice { filmic, grading }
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
    /// One camera update. The renderer decrements the weight once per
    /// update, even when a redraw has no simulation time delta. A cut
    /// substitutes zero for the fade time, retaining the promotion order.
    pub fn update(&mut self, desired: Option<usize>, eye: [f32; 3]) {
        // `render_color_grading_fade_time`: H2AMP Sapien 0x142760954,
        // Halo 4 0x142476234. H2AMP 0x1408B70DE and H4 0x1408B9990 set
        // the cut above 5 wu.
        let cut = self.previous_eye.replace(eye).is_some_and(|old| {
            let [dx, dy, dz] = [0, 1, 2].map(|i| eye[i] - old[i]);
            dx * dx + dy * dy + dz * dz > 25.0
        });
        let seconds: f32 = if cut { 0.0 } else { 10.0 };
        let step = 1.0 / (seconds * 30.0).max(1.0e-4);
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
            } else if self.pending.is_none() {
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
        let mut transition = H4GradingTransition::default();
        let mut update = |id| {
            transition.update(Some(id), [0.0; 3]);
            transition.slots(None)
        };
        assert_eq!(update(0), [(Some(0), 1.0), (None, 0.0)]);
        let first = update(1);
        assert_eq!(first[0], (Some(0), 1.0 - 1.0 / 300.0));
        assert_eq!(first[1], (Some(1), 1.0 - first[0].1));
        assert_eq!(update(0), [(Some(0), 1.0), (None, 0.0)]);
        update(1);
        let mut weight = first[0].1;
        let mut updates = 1;
        while weight > 1.0 / 300.0 {
            weight -= 1.0 / 300.0;
            let slots = update(2);
            let mut expected = [(Some(0), weight), (Some(1), 1.0 - weight)];
            if weight < 0.5 {
                expected.swap(0, 1);
            }
            assert_eq!(slots, expected);
            updates += 1;
        }
        // Repeated f32 subtraction leaves a positive remainder at update 300.
        assert_eq!(updates, 300);
        assert_eq!(update(2), [(Some(1), 1.0), (Some(2), 0.0)]);
        assert_eq!(update(2)[0], (Some(1), first[0].1));
    }

    #[test]
    fn grading_cuts_bootstrap_and_screen_effects_compete_before_binding() {
        let mut t = H4GradingTransition::default();
        t.update(Some(0), [0.0; 3]);
        t.update(Some(1), [5.0, 0.0, 0.0]);
        assert_eq!(t.slots(None)[0].0, Some(0));
        t.update(Some(0), [5.0, 0.0, 0.0]);
        t.update(Some(1), [10.01, 0.0, 0.0]);
        assert_eq!(t.slots(None), [(None, 1.0), (Some(1), 0.0)]);
        t.update(Some(1), [10.01, 0.0, 0.0]);
        assert_eq!(t.slots(None), [(Some(1), 1.0), (None, 0.0)]);
        t.current_weight = 0.25;
        t.pending = Some(2);
        assert_eq!(t.slots(Some((3, 0.25))), [(Some(2), 0.75), (Some(1), 0.25)]);
        assert_eq!(t.slots(Some((3, 0.875))), [(Some(2), 0.125), (Some(3), 0.875)]);
        t.current_weight = 0.5;
        assert_eq!(t.slots(Some((3, 0.75))), [(Some(3), 0.75), (Some(2), 0.25)]);
        t.update(None, [10.01, 0.0, 0.0]);
        assert_eq!(t.slots(None)[0].0, Some(2));
    }

    /// A cluster whose palette entry forces the exposure holds it; a cluster
    /// naming none, or no cluster, holds the engine default's (the control);
    /// the palette's bloom bit is Halo 4's (bit 3, `override inherent bloom`).
    #[test]
    fn the_camera_cluster_picks_the_exposure() {
        use crate::scenario::scenario_level_assembly::{CameraFxInUse, CameraFxPaletteEntry};
        let entry = CameraFxPaletteEntry {
            force_exposure: true,
            forced_exposure: 2.5,
            override_inherent_bloom: true,
            inherent_bloom: 0.75,
            bloom_intensity: 0.5,
            ..CameraFxPaletteEntry::default()
        };
        let fx = H4CameraFx { in_use: CameraFxInUse { palette: vec![entry], ..CameraFxInUse::default() }, clusters: vec![(0, vec![None, Some(0)])] };
        let forced = fx.values(Some((0, 1)));
        assert_eq!(forced.stops(), 2.5);
        assert_eq!((forced.bloom_inherent, forced.bloom_intensity), (0.75, 0.5));
        assert_ne!(fx.values(Some((0, 0))).stops(), 2.5);
        assert_ne!(fx.values(None).stops(), 2.5);
        assert_ne!(fx.values(Some((1, 1))).stops(), 2.5, "another BSP names no entry");
        assert!(fx.paths(Some((0, 1))).is_empty(), "no tags read");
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
    fn the_object_view_camera_fx_is_m80s() {
        let Some(tags) = blam_tags::test_kits::game_kit_tags(blam_tags::game::GameId::Halo4) else {
            return;
        };
        let path = tags.join("environments/solo/m80_delta/m80_cam_fx_global.camera_fx_settings");
        let tag = blam_tags::TagFile::read(path).unwrap();
        let root = tag.root();
        let real = |name: &str| {
            root.descend(name.rsplit_once('/').unwrap().0)
                .and_then(|holder| holder.read_real(name.rsplit_once('/').unwrap().1))
                .unwrap()
        };
        assert_eq!(real("exposure/maximum"), H4_OBJECT_VIEW_STOPS);
        assert_eq!(
            real("self_illum_preferred/preferred exposure"),
            crate::render::render_objects_static_lighting_halo4::SELF_ILLUM_PREFERRED
        );
        assert_eq!(real("self_illum_scale/exposure change"), crate::render::render_objects_static_lighting_halo4::SELF_ILLUM_CHANGE);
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
            curve.map(|field| real(&format!("filmic_tone_curve/{field}"))),
            H4_FILMIC_CURVE
        );
    }
}
