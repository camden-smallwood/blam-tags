//! Which lights of a world a view draws, and what a light with a fall-off is to
//! a shader.
//!
//! Halo 3 and ODST have few places: the lights in view are ranked by priority
//! and fade in and out over time
//! (`fade_and_process_highest_priority_visible_lights`, Ares
//! `render_lights.cpp:632`; Halo 3 Sapien `0x14083E9F0`, ODST Sapien
//! `0x1408C6C80`): [`LightFades`]. What the other games do instead is in
//! [`LightChoiceRules`].
//!
//! A light without a pass of its own becomes five rows of constants
//! (`initialize_simple_light`, Halo 3 Sapien `0x14083E640`) that every lit pass
//! reads: [`simple_light_rows`], [`SimpleLightRows`].

use std::collections::BTreeMap;

#[cfg(any(test, feature = "test-support"))]
use blam_tags::math::real_math::{dot, unit_or_unchanged as normalize};
use blam_tags::math::real_math::{BoundingSphere, distance};

use crate::objects::light_priority::LightPriority;
use crate::objects::light_rules::LightRules;
use crate::render::rasterizer_performance_throttles::{BudgetRules, StepGate};
use crate::render::render_view::View;

/// How a game picks the lights of a view.
#[derive(Debug, Clone, Copy)]
pub struct LightChoiceRules {
    pub order: LightOrder,
    /// Halo 4 and Halo 2 Anniversary: a scale on the camera's distance keeps the
    /// count under a limit.
    pub budget: Option<BudgetRules>,
    /// Most lights drawn as a volume, in list order; 0: no such cap.
    pub cheap_cap: usize,
    /// Halo 4 and Halo 2 Anniversary: a light the level places is off past its
    /// own `fade out distance`; this one where its tag names none.
    pub cut: Option<f32>,
    /// Halo 4 and Halo 2 Anniversary: the level's throttle times both distances
    /// of each light's camera fade; 1 elsewhere.
    pub fade_scale: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LightOrder {
    /// As the walk found them.
    Listed,
    /// By priority, with fades over time ([`LightFades`]).
    Fading,
    /// By priority, cut at the cap.
    Priority,
}

/// `light_prepare_for_window` (Halo 3 Sapien `0x140969980`): the view scales
/// the projected light size after clamping its world distance to 0.1.
pub fn halo3_light_priority(priority: LightPriority, sphere: &BoundingSphere, view: &View) -> (f32, f32) {
    let distance = distance(sphere.center, view.position).max(0.1);
    let share = (sphere.radius / (2.0 * distance * view.fov_scale.max(1e-6))).clamp(0.0, 1.0).powf(priority.power);
    let priority = (1.0 - share) * priority.far + share * priority.near;
    (priority, ((priority - 0.3) * 5.0).clamp(0.0, 1.0))
}

/// Whether a view collects a light, for its light and for its flare
/// (`light_theoretically_produces_light`, Halo 3 Sapien `0x140968210`, ODST
/// Sapien `0x140A04ED0`): one too dark or faded out by distance leaves its place
/// to another, `never priority cull` or not. The flares are submitted from the
/// collected lights alone (Halo 3 Sapien `0x140840B70`).
pub fn halo3_gives_light(color: [f32; 3], distance_fade: f32) -> bool {
    distance_fade > 0.0 && LightRules::HALO3.dark.lets(color)
}

/// `add_simple_light_to_draw_list`'s fallbacks (the object viewer's): a range of 5 and a cone of 0.5 for none.
const FALLBACK_DISTANCE: f32 = 5.0;
const FALLBACK_CONE: f32 = 0.5;
/// The simple-light slots the shaders have (640 bytes: 8 × 5 `float4`).
pub const SIMPLE_LIGHT_SLOTS: usize = 8;

/// `g_fade_out_frames`: how long a light that went out waits before it may come
/// back.
const FADE_OUT_FRAMES: u8 = 60;
/// What the priority of a light counts for while it waits (Halo 3 Sapien
/// `0x140969980`, ODST Sapien `0x140A06650`): it must beat the others by that
/// much to come back.
const PAUSED_PRIORITY_SCALE: f32 = 0.8;
/// `g_fade_in_rate`.
const FADE_IN_RATE: u8 = 1;
/// A light is at full strength from this fade on.
const FULL_FADE: u8 = 100;
/// The most lights `insert_light_priority` ranks (`light_priorities[16]`).
const PRIORITY_SLOTS: usize = 16;
/// How far a light must be above the first one without a place.
const CUTOFF_STEP: f32 = 0.01;
/// Fades kept at most: lights that effects made are gone for good, and their
/// numbers with them.
const MOST_FADES: usize = 4096;

/// What the lights of one kind do while those that no priority may cull take
/// every place.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FadeWithoutPlaces {
    /// Halo 3 skips the whole step: each keeps the fade it has
    /// (`0x14083E9F0`).
    Hold,
    /// ODST fades them out like any light without a place (`0x1408C6C80`).
    FadeOut,
}

/// One light's `fade` and `fade_out_pause_frames`
/// (`s_nondeterministic_light_data::window[]`).
#[derive(Debug, Clone, Copy)]
struct Fade {
    fade: u8,
    pause: u8,
    gate: StepGate,
}

impl Default for Fade {
    /// A light starts full (`setup_nondeterministic_light_data`).
    fn default() -> Self {
        Self { fade: u8::MAX, pause: 0, gate: StepGate::default() }
    }
}

impl Fade {
    fn go_out(&mut self) {
        (self.fade, self.pause) = (0, FADE_OUT_FRAMES);
    }

    /// One frame with a place, or without one.
    fn step(&mut self, has_place: bool, priority: f32) {
        if !has_place {
            let rate = ((36.0 - priority * 2.0) as i32).max(1);
            self.fade = (i32::from(self.fade) - rate).max(0) as u8;
            if self.fade < FULL_FADE {
                self.pause = FADE_OUT_FRAMES;
            }
        } else if self.pause > 0 {
            self.pause -= 1;
        } else {
            self.fade = self.fade.saturating_add(FADE_IN_RATE);
        }
    }

    fn strength(self) -> f32 {
        f32::from(self.fade.min(FULL_FADE)) * 0.01
    }
}

/// How bright a view shows each light, by the light's number, from frame to
/// frame. A number must stay the same light's.
#[derive(Debug, Clone, Default)]
pub struct LightFades {
    fades: BTreeMap<u32, Fade>,
}

impl LightFades {
    /// One frame of one kind of light: `candidates` are `(light, priority)` as
    /// the walk found them, without those that no priority may cull; `places`
    /// what those leave of the cap. Puts `(light, strength)` into `out`, highest
    /// priority first, strength above 0 and at most 1.
    ///
    /// The highest 16 are ranked, an equal priority after. A rejected light
    /// goes out; a displaced one keeps its fade but is not drawn this frame.
    /// Those above the first one without a place fade in by one a
    /// frame once their pause is over, the rest fade out by `max(36 − 2 x
    /// priority, 1)` and then wait 60 frames.
    ///
    /// A step is taken at most once a frame and once in 1/60 s, each light by its
    /// own count, so both kinds may ask in the same frame. In a view that knows
    /// none of the candidates yet, those without a place start dark: a picture
    /// taken at once is the one the fades come to.
    pub fn frame(&mut self, candidates: &[(u32, f32)], places: usize, without_places: FadeWithoutPlaces, dt: f32, out: &mut Vec<(u32, f32)>) {
        let first = !candidates.iter().any(|(light, _)| self.fades.contains_key(light));
        if self.fades.len() > MOST_FADES {
            self.fades.retain(|light, _| candidates.iter().any(|(kept, _)| kept == light));
        }
        if places == 0 {
            match without_places {
                FadeWithoutPlaces::Hold => {
                    for &(light, _) in candidates {
                        let strength = self.fades.entry(light).or_default().strength();
                        if strength > 0.0 {
                            out.push((light, strength));
                        }
                    }
                    return;
                }
                FadeWithoutPlaces::FadeOut => {}
            }
        }
        let mut ranked: Vec<(u32, f32)> = Vec::with_capacity(PRIORITY_SLOTS + 1);
        for &(light, priority) in candidates {
            let fade = self.fades.entry(light).or_default();
            let priority = if fade.pause > 0 { priority * PAUSED_PRIORITY_SCALE } else { priority };
            let at = ranked.iter().position(|(_, other)| priority > *other).unwrap_or(ranked.len());
            if at >= PRIORITY_SLOTS {
                fade.go_out();
                continue;
            }
            ranked.insert(at, (light, priority));
            // Sapien only resets a candidate that cannot enter the list
            // (Halo 3 0x14083E9F0, ODST 0x1408C6C80).
            ranked.truncate(PRIORITY_SLOTS);
        }
        let cutoff = ranked.get(places).map_or(0.0, |(_, priority)| priority + CUTOFF_STEP);
        for (light, priority) in ranked {
            let Some(fade) = self.fades.get_mut(&light) else { continue };
            let has_place = places > 0 && priority >= cutoff;
            if first && !has_place {
                fade.go_out();
            } else if fade.gate.due(dt) {
                fade.step(has_place, priority);
            }
            if fade.fade > 0 {
                out.push((light, fade.strength()));
            }
        }
    }
}

/// How a simple light falls off.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightFalloff {
    pub size: f32,
    pub max_distance: f32,
    /// The cone's full angle; τ for a sphere (lit every way).
    pub cone: f32,
    pub smoothness: f32,
    pub spherical: f32,
}

/// `initialize_simple_light` (Halo 3 Sapien `0x14083E640`): the five rows of
/// `s_simple_light`.
pub fn simple_light_rows(position: [f32; 3], direction: [f32; 3], color: [f32; 3], falloff: LightFalloff) -> [[f32; 4]; 5] {
    let LightFalloff { size, max_distance, cone, smoothness, spherical } = falloff;
    let d = if max_distance > 0.0 { max_distance } else { FALLBACK_DISTANCE };
    let cone = if cone > 0.0 { cone } else { FALLBACK_CONE };
    let smoothness = if smoothness > 0.0 { smoothness } else { 1.0 };
    let squared = d * d;
    let cos_edge = (cone * 0.5).cos();
    let cone_scale = (1.0 - spherical).powf(1.0 / smoothness) / (1.0 - cos_edge);
    let color = color.map(|c| c / size.max(1e-6));
    [
        [position[0], position[1], position[2], size],
        [-direction[0], -direction[1], -direction[2], spherical],
        [color[0], color[1], color[2], smoothness],
        [size * (size + squared) / squared, cone_scale, -size / squared, -cone_scale * cos_edge],
        [squared, 0.0, 0.0, 0.0],
    ]
}

/// What `simple_lights_fx` makes of the rows at a point with normal `n`:
/// the radiance, for tests and the CPU side (HLSL `simple_lights_fx`).
#[cfg(any(test, feature = "test-support"))]
pub fn simple_light_radiance(rows: &[[f32; 4]; 5], at: [f32; 3], n: [f32; 3]) -> [f32; 3] {
    let to: [f32; 3] = std::array::from_fn(|i| rows[0][i] - at[i]);
    let d2 = dot(to, to);
    if d2 >= rows[4][0] {
        return [0.0; 3];
    }
    let l = normalize(to);
    let axis = [rows[1][0], rows[1][1], rows[1][2]];
    let fx = (1.0 / (rows[0][3] + d2)) * rows[3][0] + rows[3][2];
    let fy = dot(l, axis) * rows[3][1] + rows[3][3];
    let (fx, fy) = (fx.max(1e-4), fy.max(1e-4));
    let lambert = dot(l, n).max(0.0);
    let k = fx.clamp(0.0, 1.0) * (fy.powf(rows[2][3]) + rows[1][3]).clamp(0.0, 1.0) * lambert;
    [rows[2][0] * k, rows[2][1] * k, rows[2][2] * k]
}

/// A view's simple lights as the lit passes read them: `simple_light_count`
/// and `simple_lights`' 8 rows of 5 `float4` (`simple_lights.fx`;
/// `k_maximum_simple_light_count` is 8 on PC), unused rows zero.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimpleLightRows {
    pub count: u32,
    pub rows: [[f32; 4]; SIMPLE_LIGHT_SLOTS * 5],
}

impl Default for SimpleLightRows {
    fn default() -> Self {
        Self { count: 0, rows: [[0.0; 4]; SIMPLE_LIGHT_SLOTS * 5] }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dark_or_distant_light_is_not_collected() {
        assert!(halo3_gives_light([0.0, 0.09, 0.0], 0.1));
        assert!(!halo3_gives_light([0.08; 3], 1.0));
        assert!(!halo3_gives_light([1.0; 3], 0.0));
    }

    /// Frames with the clock at 0, which take a step each. What each light
    /// draws at, by its number; 0 for one that is not drawn.
    fn frame<const N: usize>(fades: &mut LightFades, candidates: &[(u32, f32)], places: usize, without: FadeWithoutPlaces) -> [f32; N] {
        let mut out = Vec::new();
        fades.frame(candidates, places, without, 0.0, &mut out);
        std::array::from_fn(|light| out.iter().find(|(of, _)| *of == light as u32).map_or(0.0, |(_, strength)| *strength))
    }

    fn state(fades: &LightFades, light: u32) -> (u8, u8) {
        let Fade { fade, pause, .. } = fades.fades[&light];
        (fade, pause)
    }

    #[test]
    fn light_priority_uses_the_observers_field_of_view() {
        let priority = LightPriority { near: 5.0, far: 0.0, power: 1.0 };
        let sphere = BoundingSphere { center: [6.0, 0.0, 0.0], radius: 1.0 };
        let wide = View::default();
        let narrow = View { fov_scale: 0.785, ..wide };
        let (_, wide_fade) = halo3_light_priority(priority, &sphere, &wide);
        let (_, narrow_fade) = halo3_light_priority(priority, &sphere, &narrow);
        assert!(wide_fade < narrow_fade);
        assert_eq!(narrow_fade, 1.0);
    }

    /// Size 2, range 10, a cone of 1, smooth 1.
    #[test]
    fn simple_light_rows_follow_initialize_simple_light() {
        let falloff = LightFalloff { size: 2.0, max_distance: 10.0, cone: 1.0, smoothness: 1.0, spherical: 0.0 };
        let rows = simple_light_rows([0.0; 3], [1.0, 0.0, 0.0], [1.0; 3], falloff);
        assert_eq!(rows[0], [0.0, 0.0, 0.0, 2.0]);
        assert_eq!(rows[1], [-1.0, -0.0, -0.0, 0.0]);
        assert_eq!(rows[2], [0.5, 0.5, 0.5, 1.0], "color over size");
        assert!((rows[3][0] - 2.0 * 102.0 / 100.0).abs() < 1e-6);
        assert!((rows[3][2] + 0.02).abs() < 1e-6);
        let cos = 0.5f32.cos();
        assert!((rows[3][1] - 1.0 / (1.0 - cos)).abs() < 1e-4);
        assert!((rows[3][3] + cos / (1.0 - cos)).abs() < 1e-4);
        assert_eq!(rows[4][0], 100.0);
        // Fallbacks: no range → 5, no cone → 0.5.
        let none = simple_light_rows([0.0; 3], [0.0, 0.0, 1.0], [1.0; 3], LightFalloff { max_distance: 0.0, cone: 0.0, ..falloff });
        assert_eq!(none[4][0], 25.0);
        // Radiance: inside the cone lights, outside does not, past the range nothing.
        let r = simple_light_rows([0.0; 3], [1.0, 0.0, 0.0], [1.0; 3], falloff);
        assert!(simple_light_radiance(&r, [3.0, 0.0, 0.0], [-1.0, 0.0, 0.0])[0] > 0.0);
        let inside = simple_light_radiance(&r, [3.0, 0.0, 0.0], [-1.0, 0.0, 0.0])[0];
        let outside = simple_light_radiance(&r, [0.0, 3.0, 0.0], [0.0, -1.0, 0.0])[0];
        assert!(outside < inside * 1e-2, "outside the cone only the 1e-4 floor is left: {outside} vs {inside}");
        assert_eq!(simple_light_radiance(&r, [11.0, 0.0, 0.0], [-1.0, 0.0, 0.0]), [0.0; 3], "past the range");
    }

    /// Seven lights and six places. The view first shows six and the seventh
    /// not at all. When the first goes, the seventh has its place, waits its
    /// pause out and comes in by one a frame; when the first is back, the
    /// seventh fades out by `36 − 2 x priority` a frame and stays at full
    /// strength until it drops under 100.
    #[test]
    fn light_fades_step_as_the_game_does() {
        let all: Vec<(u32, f32)> = (0..7).map(|light| (light, 5.0 - light as f32 * 0.5)).collect();
        let mut fades = LightFades::default();
        let hold = FadeWithoutPlaces::Hold;
        assert_eq!(frame::<7>(&mut fades, &all, 6, hold), [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0], "the first picture is settled");
        for step in 0..60 {
            assert_eq!(state(&fades, 6), (0, FADE_OUT_FRAMES - step));
            frame::<7>(&mut fades, &all[1..], 6, hold);
        }
        assert_eq!(frame::<7>(&mut fades, &all[1..], 6, hold)[6], 0.01, "then fades in by one a frame");
        for _ in 0..300 {
            frame::<7>(&mut fades, &all[1..], 6, hold);
        }
        assert_eq!(state(&fades, 6), (u8::MAX, 0));
        // The priority of the seventh is 2: 32 a frame.
        assert_eq!(frame::<7>(&mut fades, &all, 6, hold), [1.0; 7], "a light fading out still draws");
        assert_eq!(state(&fades, 6), (255 - 32, 0));
        for _ in 0..3 {
            assert_eq!(frame::<7>(&mut fades, &all, 6, hold)[6], 1.0);
        }
        let dim = frame::<7>(&mut fades, &all, 6, hold)[6];
        assert!((dim - 0.95).abs() < 1e-6, "{dim}");
        assert_eq!(state(&fades, 6), (95, FADE_OUT_FRAMES), "paused once under 100");
        assert_eq!(state(&fades, 0), (u8::MAX, 0), "the ones with a place stay full");
    }

    /// Lights that no priority may cull take every place: Halo 3 leaves the
    /// others as they are, ODST fades them out.
    #[test]
    fn without_places_halo_3_holds_and_odst_fades_out() {
        for (rule, after) in [(FadeWithoutPlaces::Hold, 255), (FadeWithoutPlaces::FadeOut, 255 - 26)] {
            let mut fades = LightFades::default();
            frame::<1>(&mut fades, &[(0, 5.0)], 1, rule);
            frame::<1>(&mut fades, &[(0, 5.0)], 0, rule);
            assert_eq!(state(&fades, 0), (after, 0), "{rule:?}");
        }
    }

    /// A light whose fade-out is paused counts at 0.8 of its priority: one
    /// place, held by a light of priority 5. The other went out at 4.5, and
    /// at 6 (4.8 paused) it still loses the place, its pause starting over;
    /// at 7 (5.6) it wins it, and the pause runs down. A light that never went
    /// out wins at 6 at once.
    #[test]
    fn a_paused_light_counts_at_less_than_its_priority() {
        let step = |fades: &mut LightFades, other: f32| frame::<2>(fades, &[(0, 5.0), (1, other)], 1, FadeWithoutPlaces::Hold);
        let mut fades = LightFades::default();
        step(&mut fades, 4.5);
        assert_eq!(state(&fades, 1), (0, FADE_OUT_FRAMES));
        for _ in 0..3 {
            step(&mut fades, 6.0);
            assert_eq!((state(&fades, 0), state(&fades, 1).1), ((u8::MAX, 0), FADE_OUT_FRAMES), "the place stays with the first");
        }
        step(&mut fades, 7.0);
        assert_eq!(state(&fades, 1).1, FADE_OUT_FRAMES - 1, "it has the place, and waits its pause out");
        assert!(state(&fades, 0).0 < u8::MAX, "the first goes out");

        let mut fresh = LightFades::default();
        frame::<2>(&mut fresh, &[(0, 5.0)], 1, FadeWithoutPlaces::Hold);
        step(&mut fresh, 6.0);
        assert_eq!(state(&fresh, 1), (u8::MAX, 0), "6 beats 5");
        assert!(state(&fresh, 0).0 < u8::MAX);
    }

    /// Only 16 are ranked. A rejected light goes out; an evicted light
    /// keeps its fade for the next frame.
    #[test]
    fn a_light_past_the_ranks_goes_out() {
        let mut fades = LightFades::default();
        let sixteen: Vec<(u32, f32)> = (0..16).map(|light| (light, 5.0)).collect();
        frame::<1>(&mut fades, &sixteen, 16, FadeWithoutPlaces::Hold);
        let mut more = sixteen;
        more.push((16, 5.0));
        frame::<1>(&mut fades, &more, 16, FadeWithoutPlaces::Hold);
        assert_eq!(state(&fades, 16), (0, FADE_OUT_FRAMES), "an equal priority ranks after");
        assert_eq!(state(&fades, 15), (u8::MAX, 0));
        more[16].1 = 6.0;
        frame::<1>(&mut fades, &more, 16, FadeWithoutPlaces::Hold);
        assert_eq!(state(&fades, 16), (0, FADE_OUT_FRAMES), "6 counts as 4.8 while paused");
        more[16].1 = 7.0;
        let draws = frame::<17>(&mut fades, &more, 16, FadeWithoutPlaces::Hold);
        assert_eq!(state(&fades, 16), (0, FADE_OUT_FRAMES - 1), "7 counts as 5.6 and displaces the last rank");
        assert_eq!(draws[15], 0.0, "the displaced light is not drawn");
        assert_eq!(state(&fades, 15), (u8::MAX, 0), "displacement preserves fade");
        assert_eq!(frame::<17>(&mut fades, &more[..16], 16, FadeWithoutPlaces::Hold)[15], 1.0);
    }
}
