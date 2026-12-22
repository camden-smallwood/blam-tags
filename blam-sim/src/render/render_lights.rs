//! Which of a level's lights a view draws, and how (2-h3-placed §7.3):
//! `light_prepare_for_window`'s priority and distance fade (G
//! `0x18039E740`), `light_theoretically_produces_light` (G `0x1803A0148`),
//! then the two paths of `fade_and_process_highest_priority_visible_lights`
//! (Ares `render_lights.cpp:632`, G `0x1802A4EEC`): simple lights become
//! `s_simple_light` rows (`initialize_simple_light`, G `0x1802A4D38`) that
//! every lit pass reads; flagged frustum lights get their own shadow map and
//! additive `dynamic_light` pass ([`ExpensiveLight`]: its geometry and
//! shadow camera; the renderer draws it).
//!
//! A still view takes every light at fade 100 under the caps, as §7.3
//! allows. The lights considered are those the view's region walk collected
//! from its visible clusters ([`LightPartition::collect`]); with no walk
//! (every cluster shown, or lights made without a level) those whose sphere
//! meets the view frustum. The lights themselves are
//! [`objects::lights`](crate::objects::lights).

use blam_tags::math::real_math::{BoundingSphere, SphereTest, cross, dot, length, plus_scaled, unit_or_unchanged as normalize, sphere_test};
use crate::objects::light_locations::{LightPartition, LightSearch, light_find_valid_point};
use crate::objects::lights::{Halo3Light, Halo3LightTag, Halo3Lights, LightSource};
use crate::objects::object_placement::LevelObjects;
use crate::physics::collisions::LeafLocator;
use crate::render::render_view::{DepthConvention, Mat4, View, look_along};
use crate::scenario::scenario_zone_state::Level;
use crate::structures::cluster_partitions::engine_point;
use crate::structures::structure_bsp_constants::ClusterReference;

/// `k_light_priority_near` (Ares `lights.cpp:305`, `0x180F2C820`), by `near
/// priority` option.
pub const PRIORITY_NEAR: [f32; 12] = [5.0, 20.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, -5.0];
/// `k_light_priority_far` (`0x180F2C850`), by `far priority` option.
pub const PRIORITY_FAR: [f32; 12] = [0.0, 10.0, 3.0, 2.0, 1.0, 0.5, 0.0, -0.5, -1.0, -2.0, -3.0, -10.0];
/// `k_light_priority_bias_power` (`0x180F2C880`), by `transition distance`.
pub const PRIORITY_POWER: [f32; 6] = [1.0, 3.0, 1.7, 1.0, 0.6, 0.3];

/// `add_simple_light_to_draw_list`'s fallbacks (the object viewer's): a range of 5 and a cone of 0.5 for none.
const FALLBACK_DISTANCE: f32 = 5.0;
const FALLBACK_CONE: f32 = 0.5;
/// The simple-light slots the shaders have (640 bytes: 8 × 5 `float4`).
pub const SIMPLE_LIGHT_SLOTS: usize = 8;
/// The most lights a view collects (Ares `visibility_collection.h:122`;
/// Halo 3 Sapien `0x1407748A0`, ODST Sapien `0x1407FDD80`). Only lights that
/// give light and are seen through a visible cluster take a place.
pub const MAXIMUM_VISIBLE_LIGHTS: usize = 50;
/// A light none of whose colours is over this gives none
/// (`light_theoretically_produces_light`).
const LEAST_LIGHT_COLOR: f32 = 0.08;

/// `s_nondeterministic_light_data::window[]`'s `fade` and
/// `fade_out_pause_frames` per light, and what the last frame drew:
/// `fade_and_process_highest_priority_visible_lights` (Ares
/// `render_lights.cpp:632`, halo3.dll `0x1802A4EEC`), run once a frame.
#[derive(Debug, Clone, Default)]
pub struct LightFades {
    /// Per light: `fade` (0 to 255; a new light starts at 255,
    /// `setup_nondeterministic_light_data`) and its pause frames.
    states: Vec<(u8, u8)>,
    /// What the last tick drew, in the game's callback order: each light
    /// and its `min(fade, 100) / 100` (1 for an `ignores priority` light).
    drawn: Vec<(u32, f32)>,
    /// Whether a frame has ticked: until then the view is a still.
    started: bool,
}

/// The half tick `EffectTimes::begins_within` adds to an onset.
pub(crate) const ONE_TICK_HALF: f32 = 0.5 / 60.0;

/// `g_fade_out_frames`.
pub const FADE_OUT_FRAMES: u8 = 60;
/// What `light_prepare_for_window` scales the priority of a light by while
/// its fade-out is paused, after its distance fade is taken (Halo 3 Sapien
/// `0x140969980`, ODST Sapien `0x140A06650`): a light that just went out
/// must beat the others by that much to come back.
const PAUSED_PRIORITY_SCALE: f32 = 0.8;
/// `g_fade_in_rate`.
pub const FADE_IN_RATE: u8 = 1;
/// The most lights `insert_light_priority` keeps (`light_priorities[16]`).
pub const PRIORITY_SLOTS: usize = 16;

impl LightFades {
    fn state(&mut self, index: u32) -> &mut (u8, u8) {
        let index = index as usize;
        if self.states.len() <= index {
            self.states.resize(index + 1, (u8::MAX, 0));
        }
        &mut self.states[index]
    }

    /// A light's fade and pause frames (a light never ticked: full, none).
    #[cfg(test)]
    pub fn of(&self, index: u32) -> (u8, u8) {
        self.states.get(index as usize).copied().unwrap_or((u8::MAX, 0))
    }

    /// One kind's frame (`cpu_lights` or `gpu_lights`): `ignores priority`
    /// lights draw at once and take one of the `desired` places; the rest
    /// are kept highest priority first, 16 at most (a light past them goes
    /// out: fade 0, paused); those at or above the cutoff (the priority
    /// past the `desired` count, plus 0.01) fade in by 1 a frame after any
    /// pause, the rest fade out by `max(36 − 2·priority, 1)` and pause 60
    /// frames once under 100. A paused light's priority counts at
    /// [`PAUSED_PRIORITY_SCALE`]. Every one left with a fade draws.
    fn frame(&mut self, candidates: &[(u32, f32, bool)], desired: usize) {
        let mut desired = desired as i64;
        let mut kept: Vec<(u32, f32)> = Vec::new();
        for &(index, priority, ignores) in candidates {
            if ignores {
                self.drawn.push((index, 1.0));
                desired -= 1;
                continue;
            }
            let paused = self.state(index).1 > 0;
            let priority = if paused { priority * PAUSED_PRIORITY_SCALE } else { priority };
            // `insert_light_priority`: in order, an equal priority after.
            let at = kept.iter().position(|&(_, p)| priority > p).unwrap_or(kept.len());
            if at >= PRIORITY_SLOTS {
                *self.state(index) = (0, FADE_OUT_FRAMES);
                continue;
            }
            kept.insert(at, (index, priority));
            kept.truncate(PRIORITY_SLOTS);
        }
        let cutoff = if kept.len() as i64 > desired {
            kept[desired.clamp(0, kept.len() as i64 - 1) as usize].1 + 0.01
        } else {
            0.0
        };
        for (index, priority) in kept {
            let mut state = *self.state(index);
            if priority >= cutoff && desired > 0 {
                if state.1 > 0 {
                    state.1 -= 1;
                } else {
                    state.0 = state.0.saturating_add(FADE_IN_RATE);
                }
            } else {
                let rate = ((36.0 - priority * 2.0) as i32).max(1);
                state.0 = (i32::from(state.0) - rate).max(0) as u8;
                if state.0 < 100 {
                    state.1 = FADE_OUT_FRAMES;
                }
            }
            *self.state(index) = state;
            if state.0 != 0 {
                self.drawn.push((index, f32::from(state.0.min(100)) * 0.01));
            }
        }
    }
}

/// `light_prepare_for_window`: `size = clamp(lod_radius / (max(d, 0.1) ·
/// 2 · fov_scale), 0, 1) ^ power[transition]`, priority between far and near
/// by size, distance fade `clamp((priority − 0.3) · 5, 0, 1)`. (MCC halves
/// the size against Ares's `lights.cpp:2235`, which has no 2; 2-h3-placed
/// §7.3 read G `0x18039E740`.) Returns (priority, distance fade).
pub fn light_priority(tag: &Halo3LightTag, sphere: &BoundingSphere, eye: [f32; 3], fov_scale: f32) -> (f32, f32) {
    let d = length(std::array::from_fn(|i| sphere.center[i] - eye[i])).max(0.1);
    let (near, far, transition) = tag.priority;
    let size = (sphere.radius / (d * 2.0 * fov_scale)).clamp(0.0, 1.0);
    let size = size.powf(PRIORITY_POWER.get(transition).copied().unwrap_or(1.0));
    let near = PRIORITY_NEAR.get(near).copied().unwrap_or(PRIORITY_NEAR[0]);
    let far = PRIORITY_FAR.get(far).copied().unwrap_or(PRIORITY_FAR[0]);
    let priority = (1.0 - size) * far + size * near;
    (priority, ((priority - 0.3) * 5.0).clamp(0.0, 1.0))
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

/// `initialize_simple_light` (G `0x1802A4D38`), the five rows of
/// `s_simple_light` (2-h3-placed §7.3; the GL preview's `h3/lights.rs`
/// `simple_light` is the same formula).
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

/// The caps (scenario `performance throttles`, else the rasterizer globals'
/// defaults: 6 simple, 2 expensive for one window) and the light scale
/// (`m_light_intensity_scale = illum_render_scale × 1 × 1`, from the camera
/// effects).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LightCaps {
    pub max_simple: usize,
    pub max_expensive: usize,
    pub intensity_scale: f32,
    pub fov_scale: f32,
    /// Seconds since the lights were made.
    pub time: f32,
}

impl Default for LightCaps {
    fn default() -> Self {
        Self { max_simple: 6, max_expensive: 2, intensity_scale: 1.0, fov_scale: 1.0, time: 0.0 }
    }
}

/// A simple light this view draws.
#[derive(Debug, Clone, PartialEq)]
pub struct SimpleLight {
    pub light: u32,
    pub rows: [[f32; 4]; 5],
}

/// An expensive light this view draws in its own pass.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpensiveLight {
    pub light: u32,
    /// The simple-light buffer of its pass: this light alone (origin,
    /// colour × scale, size, `d` = cutoff, direction = skew, angle = fov).
    pub rows: [[f32; 4]; 5],
    /// The frustum's apex.
    pub origin: [f32; 3],
    /// The shadow camera (direct reversed depth), for `shadow casting`.
    pub shadow_view: View,
    pub shadow_casting: bool,
    /// `m_light_intensity_scale × distance_fade²` this frame; `rows`
    /// already hold it.
    pub scale: f32,
}

/// The lights a view draws.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ViewLights {
    pub simple: Vec<SimpleLight>,
    pub expensive: Vec<ExpensiveLight>,
    /// Lights that passed the view and `light_theoretically_produces_light`.
    pub visible: usize,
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

impl ViewLights {
    /// [`Self::simple`] as [`SimpleLightRows`].
    pub fn simple_rows(&self) -> SimpleLightRows {
        let mut out = SimpleLightRows { count: self.simple_count(), ..SimpleLightRows::default() };
        for (slot, light) in self.simple.iter().take(SIMPLE_LIGHT_SLOTS).enumerate() {
            out.rows[slot * 5..slot * 5 + 5].copy_from_slice(&light.rows);
        }
        out
    }

    /// `simple_lights` as the lit passes read it: 8 rows of 5 `float4` (640
    /// bytes), unused rows zero; the count goes in `simple_light_count`.
    #[cfg(test)]
    pub fn simple_block(&self) -> Vec<u8> {
        let mut out = vec![0u8; SIMPLE_LIGHT_SLOTS * 5 * 16];
        for (slot, light) in self.simple.iter().take(SIMPLE_LIGHT_SLOTS).enumerate() {
            for (r, row) in light.rows.iter().enumerate() {
                for (c, v) in row.iter().enumerate() {
                    let at = ((slot * 5 + r) * 4 + c) * 4;
                    out[at..at + 4].copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        out
    }

    pub fn simple_count(&self) -> u32 {
        self.simple.len().min(SIMPLE_LIGHT_SLOTS) as u32
    }
}

/// A reversed perspective with a far plane, writing direct depth: `n(f −
/// d) / (d(f − n))`, 1 at `n`, 0 at `f`. `fov` is horizontal; `aspect` the
/// height over the width.
pub fn reversed_perspective(fov: f32, aspect: f32, near: f32, far: f32) -> Mat4 {
    let x = 1.0 / (fov * 0.5).tan().max(1e-6);
    let y = x / aspect.max(1e-6);
    let a = near / (far - near);
    [[x, 0.0, 0.0, 0.0], [0.0, y, 0.0, 0.0], [0.0, 0.0, a, -1.0], [0.0, 0.0, a * far, 0.0]]
}

impl Halo3Light {
    /// Its colour at `time` on the level's clock, `tag` its light tag.
    pub fn color(&self, tag: &Halo3LightTag, time: f32) -> [f32; 3] {
        let (age, scale) = match (&self.effect, &self.scale) {
            (Some(clock), gate) => (clock.age_under(gate.as_ref(), time, tag.destroy_after), 1.0),
            (None, scale) => (Some(time), scale.as_ref().map_or(1.0, |scale| scale.while_on(time))),
        };
        let Some(age) = age else { return [0.0; 3] };
        let c = tag.color_at(age);
        let tint = self.tint.unwrap_or([1.0; 3]);
        std::array::from_fn(|i| c[i] * tint[i] * scale)
    }

    /// Its bounding sphere about `point`, `offset` along the way to its
    /// target (`light_update_bounding_sphere`, Ares `lights.cpp:2247`): a
    /// sphere's own radius and the offset, or for a frustum the distance to
    /// the far corner its skew leans to.
    pub fn bounds_at(&self, point: [f32; 3], offset: f32) -> BoundingSphere {
        /// The field of view's bounds, just inside 0 and π.
        const FIELD_OF_VIEW: [f32; 2] = [0.005_555_555_7, 3.136_037];
        const LEAST_WIDTH: f32 = 1e-4;
        let g = &self.geometry;
        if !g.frustum {
            return BoundingSphere { center: point, radius: offset + g.radius };
        }
        let delta: [f32; 3] = std::array::from_fn(|i| self.target[i] - self.position[i]);
        let along = dot(delta, self.forward);
        let skew = if along > LEAST_WIDTH { delta.map(|v| v / along) } else { self.forward };
        let right = cross(self.forward, self.up);
        let width = g.near_width.max(LEAST_WIDTH) + (g.field_of_view.clamp(FIELD_OF_VIEW[0], FIELD_OF_VIEW[1]) * 0.5).tan() * 2.0 * g.cutoff;
        let height = g.height_scale * width;
        let sideways = if dot(right, skew) >= 0.0 { width } else { -width };
        let upward = if dot(self.up, skew) < 0.0 { -height } else { height };
        let corner = plus_scaled(plus_scaled(normalize(skew).map(|v| v * g.cutoff), right, sideways * 0.5), self.up, upward * 0.5);
        BoundingSphere { center: point, radius: length(corner) }
    }

    /// Where it is looked for (`light_reconnect_to_map`, Ares
    /// `lights.cpp:1390`, Halo 3 Sapien `0x1409672D0`): a scenario light
    /// from the first point inside the world on the way to its target,
    /// any other from its position. A light that casts shadows does not
    /// fall back on its owner's location.
    pub fn search(&self, tag: &Halo3LightTag, locate: &dyn Fn([f32; 3]) -> Option<ClusterReference>, objects: Option<&LevelObjects>) -> LightSearch {
        let marched = matches!(self.source, LightSource::Scenario(_)).then(|| light_find_valid_point(locate, self.position, self.target)).flatten();
        let (point, offset) = marched.unwrap_or((self.position, 0.0));
        LightSearch {
            point,
            bounds: self.bounds_at(point, offset),
            falls_back: !tag.shadow_casting,
            owner: self.source.owner_object().and_then(|object| objects?.light_owner(object as usize)),
            end: None,
        }
    }
}

impl Halo3Lights {
    /// List each light in `level`'s clusters, from where it and the objects
    /// it hangs on now are (`light_reconnect_to_map`). What an earlier walk
    /// collected is forgotten.
    pub fn connect(&mut self, level: &Level, objects: Option<&LevelObjects>) {
        let locate = |p: [f32; 3]| level.collision.cluster_at(level.active, engine_point(p));
        self.partition = LightPartition::of_level(level, self.lights.iter().map(|light| Some(light.search(&self.tags[light.tag as usize], &locate, objects))));
    }

    /// List the lights `changed` again from where they now are, as
    /// [`Self::connect`] lists every light; one whose object is gone
    /// ([`Self::edited`]) in no cluster.
    pub fn reconnect(&mut self, level: &Level, objects: &LevelObjects, changed: &[u32]) {
        let locate = |p: [f32; 3]| level.collision.cluster_at(level.active, engine_point(p));
        let searches = changed.iter().filter_map(|&index| {
            let light = self.lights.get(index as usize)?;
            let there = light.tint != Some([0.0; 3]);
            Some((index, there.then(|| light.search(&self.tags[light.tag as usize], &locate, Some(objects)))))
        });
        let partition = self.partition.relisted_in(level, searches);
        self.partition = partition;
    }

    /// The light's colour this frame, its tint applied.
    pub fn color(&self, light: &Halo3Light, time: f32) -> [f32; 3] {
        light.color(&self.tags[light.tag as usize], time)
    }

    /// The view's lights that could draw this frame: `(index, priority,
    /// distance fade, colour)`, at most [`MAXIMUM_VISIBLE_LIGHTS`]. They are
    /// taken in the walk's order from the lights it collected, so a light
    /// behind a wall takes no place from one in sight; a light that gives no
    /// light (`light_theoretically_produces_light`, Halo 3 Sapien
    /// `0x140968210`) takes none either.
    fn candidates(&self, view: &View, caps: &LightCaps) -> Vec<(u32, f32, f32, [f32; 3])> {
        let hidden = self.hidden.current();
        let produces_light = |index: u32| {
            let light = self.lights.get(index as usize)?;
            let tag = &self.tags[light.tag as usize];
            if light.cinematic_only || tag.first_person_only || light.source.owner_object().is_some_and(|object| hidden.contains(&object)) {
                return None;
            }
            let color = self.color(light, caps.time);
            let (priority, fade) = light_priority(tag, &light.sphere(), view.position, caps.fov_scale);
            (fade > 0.0 && color.iter().any(|&c| c > LEAST_LIGHT_COLOR)).then_some((index, priority, fade, color))
        };
        match self.partition.collected() {
            Some(collected) => collected.iter().filter_map(|&index| produces_light(index)).take(MAXIMUM_VISIBLE_LIGHTS).collect(),
            None => {
                let planes = view.frustum();
                (0..self.lights.len() as u32)
                    .filter(|&index| self.partition.is_located(index) && sphere_test(&planes, &self.lights[index as usize].sphere()) != SphereTest::Outside)
                    .filter_map(produces_light)
                    .take(MAXIMUM_VISIBLE_LIGHTS)
                    .collect()
            }
        }
    }

    /// One frame of the per-light fades from `view`: the expensive kind
    /// (`cpu_dynamic_light_max_count`) then the simple
    /// (`gpu_dynamic_light_max_count`), each
    /// `fade_and_process_highest_priority_visible_lights`. From the first
    /// tick, [`Self::for_view`] draws what the last tick picked at its fades.
    pub fn tick_fades(&self, view: &View, caps: &LightCaps) {
        let candidates = self.candidates(view, caps);
        let mut fades = self.fades.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        fades.started = true;
        fades.drawn.clear();
        let of_kind = |expensive: bool| -> Vec<(u32, f32, bool)> {
            candidates
                .iter()
                .filter(|(index, ..)| {
                    let tag = &self.tags[self.lights[*index as usize].tag as usize];
                    if expensive { tag.allow_shadows_and_gels && tag.expensive() } else { !tag.allow_shadows_and_gels }
                })
                .map(|&(index, priority, ..)| (index, priority, self.tags[self.lights[index as usize].tag as usize].never_priority_cull))
                .collect()
        };
        fades.frame(&of_kind(true), caps.max_expensive);
        fades.frame(&of_kind(false), caps.max_simple);
    }

    /// Back to a still: every pick at full fade, the counters forgotten.
    pub fn reset_fades(&self) {
        *self.fades.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = LightFades::default();
    }

    /// The lights `view` draws: those its walk collected (or whose sphere
    /// meets the view), that are active (a colour channel > 0.08), not
    /// cinematic-only and not faded by distance, at most
    /// [`MAXIMUM_VISIBLE_LIGHTS`]; then `never priority cull` lights, then
    /// the rest by priority, simple and expensive each under its cap. Scale
    /// = intensity scale × distance fade² (fade 100).
    pub fn for_view(&self, view: &View, caps: &LightCaps) -> ViewLights {
        let mut visible = self.candidates(view, caps);
        let count = visible.len();
        // Animating: what the last tick drew, at its fades
        // (`light_intensity_scale = min(fade, 100) · distance fade · 0.01`,
        // squared, times the global scale).
        let fades = self.fades.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if fades.started {
            let mut out = ViewLights { visible: count, ..ViewLights::default() };
            for &(index, factor) in &fades.drawn {
                let Some(&(_, _, fade, color)) = visible.iter().find(|v| v.0 == index) else { continue };
                let light = &self.lights[index as usize];
                let tag = &self.tags[light.tag as usize];
                let scale = caps.intensity_scale * (factor * fade).powi(2);
                let color = color.map(|c| c * scale);
                if tag.allow_shadows_and_gels {
                    out.expensive.push(self.expensive(index, light, tag, color, scale));
                } else if out.simple.len() < SIMPLE_LIGHT_SLOTS {
                    out.simple.push(SimpleLight { light: index, rows: simple_light_rows(light.position, light.forward, color, self.falloff(tag)) });
                }
            }
            return out;
        }
        drop(fades);
        // `never priority cull` first, then by priority (stable).
        visible.sort_by(|a, b| {
            let never = |i: u32| self.tags[self.lights[i as usize].tag as usize].never_priority_cull;
            never(b.0).cmp(&never(a.0)).then(b.1.total_cmp(&a.1))
        });
        let mut out = ViewLights { visible: count, ..ViewLights::default() };
        for (index, _, fade, color) in visible {
            let light = &self.lights[index as usize];
            let tag = &self.tags[light.tag as usize];
            let scale = caps.intensity_scale * fade * fade;
            let color = color.map(|c| c * scale);
            let never = tag.never_priority_cull;
            if tag.allow_shadows_and_gels {
                if !tag.expensive() || (out.expensive.len() >= caps.max_expensive && !never) {
                    continue;
                }
                out.expensive.push(self.expensive(index, light, tag, color, scale));
            } else {
                if out.simple.len() >= caps.max_simple.min(SIMPLE_LIGHT_SLOTS) && !never {
                    continue;
                }
                if out.simple.len() >= SIMPLE_LIGHT_SLOTS {
                    continue;
                }
                out.simple.push(SimpleLight { light: index, rows: simple_light_rows(light.position, light.forward, color, self.falloff(tag)) });
            }
        }
        out
    }

    /// A simple light's falloff: position, forward, distance and field of
    /// view from the tag, never custom geometry (G `0x1802A5438`).
    fn falloff(&self, tag: &Halo3LightTag) -> LightFalloff {
        LightFalloff {
            size: tag.diffusion,
            max_distance: tag.maximum_distance,
            cone: if tag.frustum { tag.field_of_view } else { std::f32::consts::TAU },
            smoothness: tag.smoothness,
            spherical: if tag.frustum { tag.spherical } else { 1.0 },
        }
    }

    /// Light `index`'s expensive pass at rest: its colour at `time`, scale
    /// 1 (the per-frame scale is applied on top); none for a light that is
    /// not the drawing expensive kind.
    pub fn expensive_at_rest(&self, index: usize, time: f32) -> Option<ExpensiveLight> {
        let light = self.lights.get(index)?;
        let tag = &self.tags[light.tag as usize];
        tag.expensive().then(|| self.expensive(index as u32, light, tag, self.color(light, time), 1.0))
    }

    /// The expensive pass's geometry (G `0x18039EC5C`): `skew = (target −
    /// position) / ((target − position)·forward)`, apex `origin = position −
    /// skew · near_width / (2 tan(fov / 2))`; the shadow camera at the apex
    /// along forward, `z_far = offset + cutoff`, `z_near = max(offset,
    /// z_far / 100)` (Ares `render/render_lights.cpp:167–271`). The gel's
    /// aspect is not read: the frustum takes the height scale alone.
    fn expensive(&self, index: u32, light: &Halo3Light, tag: &Halo3LightTag, color: [f32; 3], scale: f32) -> ExpensiveLight {
        let g = &light.geometry;
        let delta: [f32; 3] = std::array::from_fn(|i| light.target[i] - light.position[i]);
        let along = dot(delta, light.forward);
        let skew = if along.abs() > 1e-6 { delta.map(|v| v / along) } else { light.forward };
        let tangent = (g.field_of_view.max(1e-4) * 0.5).tan();
        let offset = g.near_width / (2.0 * tangent);
        let origin = std::array::from_fn(|i| light.position[i] - skew[i] * offset);
        let far = offset + g.cutoff;
        let near = offset.max(far / 100.0).max(1e-3);
        let aspect = if g.height_scale > 0.0 { g.height_scale } else { 1.0 };
        let shadow_view = View {
            position: origin,
            view: look_along(origin, light.forward, light.up),
            projection: reversed_perspective(g.field_of_view.max(1e-4), aspect, near, far.max(near + 1e-3)),
            size: [512, 512],
            forward: light.forward,
            depth: DepthConvention::Direct,
        };
        let falloff = LightFalloff { size: tag.diffusion, max_distance: g.cutoff, cone: g.field_of_view, smoothness: tag.smoothness, spherical: tag.spherical };
        ExpensiveLight {
            light: index,
            rows: simple_light_rows(origin, normalize(skew), color, falloff),
            origin,
            shadow_view,
            shadow_casting: tag.shadow_casting,
            scale,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::camera::flying_camera::FlyingCamera;
    use crate::objects::lights::*;
    use blam_tags::math::matrix_math::euler_basis;
    use blam_tags::math::RealPoint3d;

    /// An effect's light part (s3d_turf's `sparks_large`: one event of 0.5
    /// to 3.5 s, 2 s here; `hangar_light` out after 0.5 s). The event's
    /// first pass makes the light; with part reuse (the default: no `do not
    /// re-use parts when looping`) a looping event that comes back to itself
    /// is `_event_running_already` and makes no more, so it flashes once.
    /// Control: an effect that does not reuse parts makes it at every pass,
    /// its age starting over. And a light without `destroy light after`
    /// stays once made.
    #[test]
    fn an_effect_light_flashes_once_unless_parts_are_not_reused() {
        let times = std::sync::Arc::new(crate::effects::effects::EffectTimes::of_events(&[([0.0, 0.0], [0.5, 3.5])], false));
        let once = EffectLightClock { times: std::sync::Arc::clone(&times), event: 0, first_only: true };
        assert!(once.age(0.25, 0.5).is_some_and(|age| (age - 0.25).abs() < 1e-3), "on as the first burst begins");
        assert_eq!(once.age(1.0, 0.5), None, "out after half a second");
        assert_eq!(once.age(2.1, 0.5), None, "the next pass makes no light: running already");
        let each = EffectLightClock { times, event: 0, first_only: false };
        let again = each.age(2.1, 0.5).expect("control: without part reuse, on again at the next pass");
        assert!((again - 0.1).abs() < 1e-3, "its age starts over: {again}");
        assert_eq!(each.age(1.0, 0.5), None, "control: out between");
        assert!(once.age(7.0, 0.0).is_some(), "no destroy time: it stays");
    }

    /// A light whose scale function moves shines by it frame by frame, one
    /// that is off at the still too; an effect's makes its light again each
    /// time its attachment's scale comes on, and what it made outlives the
    /// scale going off.
    #[test]
    fn a_light_follows_a_scale_that_moves() {
        let objects = crate::objects::object_functions::live::blinking_test_level();
        let blink = objects.live.function(0, "blink");
        assert!(blink.is_some());
        let lights = |destroy_after: f32| Halo3Lights { tags: vec![Halo3LightTag { destroy_after, ..tag(false) }], ..Default::default() };
        let shines = |lights: &Halo3Lights, light: &Halo3Light, time: f32| lights.color(light, time)[0];
        let attached = Halo3Light { tint: Some([0.5; 3]), scale: blink, ..small_light(0, 0.0) };
        let steady = Halo3Light { scale: None, ..attached.clone() };
        let lasting = lights(0.0);
        for (time, scale) in [(0.0, 0.0), (0.25, 0.0), (0.75, 0.75), (1.25, 0.0)] {
            assert!((shines(&lasting, &attached, time) - 0.5 * scale).abs() < 1e-2, "at {time}");
            assert_eq!(shines(&lasting, &steady, time), 0.5, "control: at {time}");
        }
        // The scale is on from 0.5 to 1 and from 1.5: the light it makes
        // lasts 0.75 of a second.
        let times = std::sync::Arc::new(crate::effects::effects::EffectTimes::of_events(&[([0.0, 0.0], [0.5, 3.5])], false));
        let clock = EffectLightClock { times, event: 0, first_only: true };
        let flash = Halo3Light { effect: Some(clock), ..attached };
        let brief = lights(0.75);
        for (time, on) in [(0.4, false), (0.6, true), (1.2, true), (1.3, false), (1.6, true)] {
            assert_eq!(shines(&brief, &flash, time) > 0.0, on, "at {time}");
        }
        let times = std::sync::Arc::new(crate::effects::effects::EffectTimes::of_events(&[([0.2, 0.2], [0.5, 3.5])], false));
        let later = EffectLightClock { times, event: 0, first_only: true };
        assert_eq!([0.1, 0.3].map(|stopped| later.age_in_run(1.0, Some(stopped), 0.0).is_some()), [false, true], "stopped before and after its event began");
    }

    /// A looping rolled effect's light (s3d_turf's `sparks_large`: one
    /// parallel event of 0.5 to 3.5 s) answers its age at once at any time:
    /// its first onset rolls only to the first pass. Asking the passes up to
    /// the end of time rolled a looping run forever (LOAD-PERF, build 19:16:
    /// the level hung in `Halo3Lights::for_view`). Control: the same clock
    /// still finds the flash at the first pass, and an effect that does not
    /// reuse parts, its light outlasting any pass (10 s), has one alive at
    /// a level-sized time.
    #[test]
    fn a_looping_rolled_lights_age_answers_promptly() {
        let events = [([0.0, 0.0], [0.5, 3.5])];
        let times = std::sync::Arc::new(crate::effects::effects::EffectTimes::of_events(&events, false).rolled_events(&events, 0x5eed, true));
        let (done, answer) = std::sync::mpsc::channel();
        let asked = std::sync::Arc::clone(&times);
        std::thread::spawn(move || {
            let once = EffectLightClock { times: std::sync::Arc::clone(&asked), event: 0, first_only: true };
            let each = EffectLightClock { times: asked, event: 0, first_only: false };
            let first = once.times.first_begins(0).expect("a first onset");
            let _ = done.send((first, once.age(first, 0.5), once.age(1.0e6, 0.5), once.age(1.0e6, 0.0), each.age(600.0, 10.0).is_some()));
        });
        let (first, at_first, late, stays, every) = answer.recv_timeout(std::time::Duration::from_secs(10)).expect("the light's age must come back promptly, not roll the loop forever");
        assert!(first < 4.0, "the first pass begins within one cycle: {first}");
        assert!(at_first.is_some(), "control: on at its first onset");
        assert_eq!(late, None, "long out by a late time");
        assert!(stays.is_some(), "no destroy time: still there late");
        assert!(every, "control: without reuse, a light at a level-sized time");
    }

    fn tag(frustum: bool) -> Halo3LightTag {
        Halo3LightTag {
            path: "t".into(),
            allow_shadows_and_gels: false,
            shadow_casting: false,
            first_person_only: false,
            never_priority_cull: false,
            frustum,
            maximum_distance: 10.0,
            near_width: 0.0,
            height_scale: 1.0,
            field_of_view: 1.0,
            color: None,
            intensity: None,
            gel: None,
            diffusion: 1.0,
            smoothness: 1.0,
            spherical: 0.0,
            destroy_after: 0.0,
            priority: (0, 0, 0),
            lens_flare: None,
        }
    }

    /// The rows match the GL preview's `simple_light` on the same inputs
    /// (its tests' numbers): size 2, range 10, a cone of 1, smooth 1.
    #[test]
    fn simple_light_rows_follow_initialize_simple_light() {
        let falloff = LightFalloff { size: 2.0, max_distance: 10.0, cone: 1.0, smoothness: 1.0, spherical: 0.0 };
        let rows = simple_light_rows([0.0; 3], [1.0, 0.0, 0.0], [1.0; 3], falloff);
        assert_eq!(rows[0], [0.0, 0.0, 0.0, 2.0]);
        assert_eq!(rows[1], [-1.0, -0.0, -0.0, 0.0]);
        assert_eq!(rows[2], [0.5, 0.5, 0.5, 1.0], "colour over size");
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

    /// A default tag at fov scale 1 is full to 5 radii and gone from 8.33
    /// (2-h3-placed §7.3); Ares's size without the 2 would keep it to 16.7.
    #[test]
    fn a_default_light_fades_from_five_radii_to_eight_and_a_third() {
        let t = tag(false);
        let sphere = BoundingSphere { center: [0.0; 3], radius: 1.0 };
        let at = |d: f32| light_priority(&t, &sphere, [d, 0.0, 0.0], 1.0).1;
        assert_eq!(at(4.9), 1.0);
        assert!(at(6.5) > 0.0 && at(6.5) < 1.0);
        assert_eq!(at(8.4), 0.0);
        assert_eq!(at(12.0), 0.0, "must disagree with Ares's rule, which still lights at 12");
    }

    #[test]
    fn a_scenario_light_aims_at_its_target() {
        let frustum = LightGeometry { frustum: true, radius: 20.0, near_width: 1.0, height_scale: 1.0, field_of_view: 1.0, falloff: 20.0, cutoff: 20.0 };
        let (position, target) = aim([0.0; 3], [0.0, 0.0, 1.0], [0.0, 1.0, 10.0], &frustum, false);
        assert_eq!(position, [0.0; 3]);
        let t = normalize([0.0, 1.0, 10.0]);
        assert!((target[2] - t[2] * t[2] * 20.0).abs() < 1e-3, "{target:?}");
        // Off by more than 60°: forward.
        let (_, behind) = aim([0.0; 3], [0.0, 0.0, 1.0], [10.0, 0.0, 1.0], &frustum, false);
        assert_eq!(behind, [0.0, 0.0, 20.0]);
        let sphere = LightGeometry { frustum: false, radius: 4.0, ..frustum };
        let (moved, target) = aim([0.0; 3], [0.0, 0.0, 1.0], [10.0, 0.0, 0.0], &sphere, true);
        assert_eq!(target, [4.0, 0.0, 0.0], "a sphere aims anywhere, at its radius");
        assert!((moved[0] - 0.001).abs() < 1e-7, "a shadow-casting tag steps 0.001 along");
        // Zero rotation's M.up is +z.
        let [_, _, up] = euler_basis(blam_tags::math::RealEulerAngles3d { yaw: 0.0, pitch: 0.0, roll: 0.0 });
        assert_eq!(up, [0.0, 0.0, 1.0]);
    }

    /// `fade_and_process_highest_priority_visible_lights`' fades, a frame
    /// at a time: seven simple lights under a cap of six. Control: the
    /// still (no tick) draws six at full fade. Ticking, the seventh (the
    /// lowest priority, under the cutoff) is still drawn while it fades out
    /// by `36 − 2·priority` a frame from the 255 a new light starts at, at
    /// full strength until it drops under 100, when it is paused 60 frames.
    /// With the first light gone it is back above the cutoff: it holds its
    /// fade through the 60 paused frames, and only the 61st fades it in by 1.
    #[test]
    fn light_fades_tick_as_the_game_does() {
        let camera = FlyingCamera { position: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 }, yaw: 0.0, pitch: 0.0, fov_y: 1.2, speed: 1.0 };
        let view = camera.view([640, 360]);
        let mut small = tag(false);
        small.maximum_distance = 1.0;
        let mut lights = Halo3Lights { tags: vec![small], ..Default::default() };
        lights.lights = (0..7)
            .map(|i| {
                let x = 3.0 + i as f32 * 0.5;
                Halo3Light {
                    source: LightSource::Scenario(i),
                    tag: 0,
                    position: [x, 0.0, 0.0],
                    forward: [1.0, 0.0, 0.0],
                    up: [0.0, 0.0, 1.0],
                    target: [x + 1.0, 0.0, 0.0],
                    geometry: tag_geometry(&lights.tags[0]),
                    cinematic_only: false,
                    tint: None,
                    effect: None,
                    scale: None,
                }
            })
            .collect();
        let caps = LightCaps::default();
        let still = lights.for_view(&view, &caps);
        assert_eq!(still.simple.len(), 6, "control: the still draws the six");
        assert!(still.simple.iter().all(|s| s.light != 6), "control: not the seventh");
        lights.tick_fades(&view, &caps);
        let (fade, pause) = lights.fades.lock().unwrap().of(6);
        assert!((100..u8::MAX).contains(&fade) && pause == 0, "fading out from 255: {fade}, {pause}");
        let drawn = lights.for_view(&view, &caps);
        assert_eq!(drawn.simple.len(), 7, "a light fading out still draws");
        assert_eq!(lights.fades.lock().unwrap().of(0), (u8::MAX, 0), "the top six stay full");
        let mut ticks = 1;
        while lights.fades.lock().unwrap().of(6).0 >= 100 {
            lights.tick_fades(&view, &caps);
            ticks += 1;
            assert!(ticks < 20);
        }
        let (low, pause) = lights.fades.lock().unwrap().of(6);
        println!("under 100 after {ticks} ticks: fade {low}, pause {pause}");
        assert_eq!(pause, FADE_OUT_FRAMES, "paused once under 100");
        let dim = lights.for_view(&view, &caps).simple.iter().find(|s| s.light == 6).map(|s| s.rows[2][0]);
        let bright = lights.for_view(&view, &caps).simple.iter().find(|s| s.light == 5).map(|s| s.rows[2][0]);
        assert!(dim.unwrap_or(0.0) < bright.unwrap_or(0.0), "under 100 it draws dimmer: {dim:?} vs {bright:?}");
        // The first light goes; the seventh is back within the six.
        lights.lights[0].cinematic_only = true;
        for frame in 1..=u32::from(FADE_OUT_FRAMES) {
            lights.tick_fades(&view, &caps);
            assert_eq!(lights.fades.lock().unwrap().of(6).0, low, "held through paused frame {frame}");
        }
        lights.tick_fades(&view, &caps);
        assert_eq!(lights.fades.lock().unwrap().of(6), (low + FADE_IN_RATE, 0), "then fades in by one a frame");
        lights.reset_fades();
        assert_eq!(lights.for_view(&view, &caps).simple.len(), 6, "back to a still: full fades, the cap");
    }

    /// A light whose fade-out is paused counts at 0.8 of its priority: one
    /// place, held by a light of priority 5. The other went out at 4.5, and
    /// at 6 (4.8 paused) it still loses the place, its pause starting over;
    /// at 7 (5.6) it wins it, and the pause runs down. Control: at 6 a light
    /// that never went out wins at once.
    #[test]
    fn a_paused_light_counts_at_less_than_its_priority() {
        let frame = |fades: &mut LightFades, other: f32| fades.frame(&[(0, 5.0, false), (1, other, false)], 1);
        let mut fades = LightFades::default();
        while fades.of(1).1 == 0 {
            frame(&mut fades, 4.5);
        }
        assert!(fades.of(1).0 < 100);
        for _ in 0..3 {
            frame(&mut fades, 6.0);
            assert_eq!((fades.of(0), fades.of(1).1), ((u8::MAX, 0), FADE_OUT_FRAMES), "the place stays with the first");
        }
        frame(&mut fades, 7.0);
        assert_eq!(fades.of(1).1, FADE_OUT_FRAMES - 1, "it has the place, and waits its pause out");
        assert!(fades.of(0).0 < u8::MAX, "the first goes out");

        let mut fresh = LightFades::default();
        frame(&mut fresh, 6.0);
        assert_eq!(fresh.of(1), (u8::MAX, 0), "control: not paused, 6 beats 5");
        assert!(fresh.of(0).0 < u8::MAX);
    }

    /// A small sphere light at `x` down the test view's axis.
    fn small_light(index: u32, x: f32) -> Halo3Light {
        let mut small = tag(false);
        small.maximum_distance = 1.0;
        Halo3Light {
            source: LightSource::Scenario(index),
            tag: 0,
            position: [x, 0.0, 0.0],
            forward: [1.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            target: [x + 1.0, 0.0, 0.0],
            geometry: tag_geometry(&small),
            cinematic_only: false,
            tint: None,
            effect: None,
            scale: None,
        }
    }

    /// The places a view has go to the lights of the clusters its walk
    /// reached, whatever stands before them in the list. Sixty lights are
    /// in the frustum, the last the nearest; all but the last five are in a
    /// cluster behind a wall. Control: with no walk the first fifty of the
    /// list fill the places, the hidden ones' among them, and the nearest is
    /// not drawn.
    #[test]
    fn a_light_in_a_hidden_cluster_takes_no_place() {
        const HIDDEN: ClusterReference = ClusterReference { bsp: 0, cluster: 7 };
        const SEEN: ClusterReference = ClusterReference { bsp: 0, cluster: 1 };
        let camera = FlyingCamera { position: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 }, yaw: 0.0, pitch: 0.0, fov_y: 1.2, speed: 1.0 };
        let view = camera.view([640, 360]);
        let caps = LightCaps::default();
        let mut lights = Halo3Lights { tags: vec![tag(false)], ..Default::default() };
        lights.lights = (0..60).map(|i| small_light(i, 5.0 - i as f32 * 0.05)).collect();
        let drawn = |lights: &Halo3Lights| -> Vec<u32> { lights.for_view(&view, &caps).simple.iter().map(|light| light.light).collect() };
        let unlisted = lights.for_view(&view, &caps);
        assert_eq!(unlisted.visible, MAXIMUM_VISIBLE_LIGHTS, "control: the places are full");
        assert!(drawn(&lights).iter().all(|&light| light < 50), "control: the nearest is past them");
        let places = lights.lights.iter().map(|light| {
            let at = if matches!(light.source, LightSource::Scenario(index) if index >= 55) { SEEN } else { HIDDEN };
            Some((at, light.bounds_at(light.position, 0.0)))
        });
        lights.partition = LightPartition::new(places.collect(), &|start, _| vec![start]);
        lights.partition.collect(Some(&[(SEEN.bsp, SEEN.cluster)]), &|_, _| true);
        assert_eq!(drawn(&lights), [59, 58, 57, 56, 55], "nearest first");
        // A light that gives no light leaves its place to the others.
        lights.lights[59].tint = Some([0.0; 3]);
        assert_eq!(drawn(&lights), [58, 57, 56, 55]);
        // Both clusters: the places fill in the walk's order, then each
        // cluster's newest light first.
        lights.partition.collect(Some(&[(SEEN.bsp, SEEN.cluster), (HIDDEN.bsp, HIDDEN.cluster)]), &|_, _| true);
        let collected: Vec<u32> = lights.candidates(&view, &caps).iter().map(|&(index, ..)| index).collect();
        assert_eq!(collected, (9..59).rev().collect::<Vec<u32>>());
        // The fades tick over the same lights.
        lights.partition.collect(Some(&[(SEEN.bsp, SEEN.cluster)]), &|_, _| true);
        lights.tick_fades(&view, &caps);
        assert_eq!(drawn(&lights), [58, 57, 56, 55]);
    }

    /// Where a light is looked for: a scenario light from the first point
    /// inside the world on its way to its target, its sphere reaching as
    /// much farther as that is; any other light from its own position; and
    /// one that casts shadows not at its owner's. A frustum's sphere reaches
    /// its far corner.
    #[test]
    fn a_light_is_looked_for_from_inside_the_world() {
        let above_floor = |p: [f32; 3]| (p[2] > 0.0).then_some(ClusterReference { bsp: 0, cluster: 0 });
        let plain = tag(false);
        let casting = Halo3LightTag { shadow_casting: true, ..tag(false) };
        let buried = Halo3Light { position: [0.0, 0.0, -0.05], target: [0.0, 0.0, 1.0], ..small_light(0, 0.0) };
        let found = buried.search(&plain, &above_floor, None);
        assert!(found.point[2] > 0.0 && found.point[2] < 0.1, "{found:?}");
        assert_eq!(found.bounds.center, found.point);
        assert!((found.bounds.radius - (1.0 + found.point[2] + 0.05)).abs() < 1e-5, "{found:?}");
        assert!(found.falls_back && !buried.search(&casting, &above_floor, None).falls_back);
        let marker = Halo3Light { source: LightSource::Marker { bsp: 0, marker: 0 }, ..buried };
        assert_eq!(marker.search(&plain, &above_floor, None).point, marker.position, "control: only a scenario light marches");
        // A cutoff of 3 whose far end is 8 wide and 8 high: the corner is
        // 3 out, 4 across and 4 up.
        let frustum = LightGeometry { frustum: true, radius: 3.0, near_width: 2.0, height_scale: 1.0, field_of_view: std::f32::consts::FRAC_PI_2, falloff: 3.0, cutoff: 3.0 };
        let spot = Halo3Light { position: [0.0; 3], target: [3.0, 0.0, 0.0], geometry: frustum, ..small_light(0, 0.0) };
        assert!((spot.bounds_at(spot.position, 0.0).radius - 41f32.sqrt()).abs() < 1e-4);
    }

    #[test]
    fn a_view_splits_simple_and_expensive_lights_under_the_caps() {
        let camera = FlyingCamera { position: RealPoint3d { x: 0.0, y: 0.0, z: 0.0 }, yaw: 0.0, pitch: 0.0, fov_y: 1.2, speed: 1.0 };
        let view = camera.view([640, 360]);
        let mut expensive = tag(true);
        expensive.allow_shadows_and_gels = true;
        expensive.shadow_casting = true;
        expensive.near_width = 1.0;
        let mut sphere_flagged = tag(false);
        sphere_flagged.allow_shadows_and_gels = true;
        let mut lights = Halo3Lights { tags: vec![tag(false), expensive, sphere_flagged], ..Default::default() };
        let light = |t: u32, x: f32| Halo3Light {
            source: LightSource::Scenario(0),
            tag: t,
            position: [x, 0.0, 0.0],
            forward: [1.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            target: [x + 10.0, 0.0, 0.0],
            geometry: tag_geometry(&lights_tag(t)),
            cinematic_only: false,
            tint: None,
            effect: None,
            scale: None,
        };
        fn lights_tag(t: u32) -> Halo3LightTag {
            let mut x = tag(t == 1);
            x.near_width = 1.0;
            x
        }
        lights.lights = (0..10).map(|i| light(0, 3.0 + i as f32 * 0.5)).collect();
        lights.lights.push(light(1, 4.0));
        lights.lights.push(light(2, 4.0));
        lights.lights.push(light(0, -50.0)); // behind the camera
        let out = lights.for_view(&view, &LightCaps::default());
        assert_eq!(out.simple.len(), 6, "the default simple cap");
        assert_eq!(out.expensive.len(), 1, "the flagged sphere draws nothing");
        assert_eq!(out.simple_count(), 6);
        assert_eq!(out.simple_block().len(), 640);
        let e = &out.expensive[0];
        assert!(e.origin[0] < 4.0, "the apex sits behind the near plane");
        let clip = e.shadow_view.clip([12.0, 0.0, 0.0]);
        let depth = clip[2] / clip[3];
        assert!((0.0..=1.0).contains(&depth), "a point inside the frustum lands in depth {depth}");
        assert!(out.simple.iter().all(|s| s.light != 12), "the light behind is not drawn");
    }
}
