//! Halo 2's patchy fog: the `patchy_fog` tag, the per-window animation that
//! turns it into four noise layers, and the planar fog's own patchy block
//! (MCC `halo2_tag_test.exe`, `rasterizer\dx11\rasterizer_dx11_fog.cpp`;
//! 3-h2-carryover §2.4–2.5). No Ares counterpart. Package W9.
//!
//! [`PatchyFogState::update`] is `rasterizer_patchy_fog_update`
//! (M `0x9353F0`, read for this package) with its wind,
//! `rasterizer_patchy_fog_update_wind` (M `0x936390`):
//!
//! 1. `k = cos(forward.z·π)·0.5 + 0.5` (the camera's world forward); the vertical scale is
//!    `lerp(noise vertical scale up, … forward, k)` and the opacity scale
//!    `lerp(noise opacity scale up, 1, k)`;
//! 2. the first update clears the window's state, gives each layer a random
//!    UV offset and remembers the camera;
//! 3. the wind (when `wind velocity` upper > 0): direction and speed ease
//!    toward a target by `wind acceleration weight`; when the period ends, a
//!    new target direction `dir·(1 − p) + perp·(±p)`, normalised, with
//!    `p = random^(1 − wind perpendicular weight)` (the exponent read in the
//!    disassembly at `0x9365EF..0x93662F`: `1.0 − [def+0x48]`), a random
//!    sign, a speed in `wind velocity` and a period in `wind period`. The
//!    wind vector is `speed·dir`, z 0; `dt` = time − the last update's time
//!    (the cleared state's last time is 0, so the first update's `dt` is the
//!    window's whole time, as the game's);
//! 4. `R = camera_now · W · camera_previous⁻¹` (each camera the view's
//!    `world_to_view`, Sapien `0x1CFB8C0`: `R` is in view space), `W` the identity with its
//!    translation `(wind constant velocity × 30 + wind) × dt`
//!    (`[inferred]`: `W` is copied from a global matrix whose rotation was
//!    not traced; the identity here);
//! 5. nothing more when far ≤ near (the layers keep their last values);
//! 6. the rotation angle += `atan2(R·x̂) × rotation multiplier`;
//! 7. the base depth fraction moves by `−zoom multiplier × R.z / spacing`,
//!    its whole part moving the base layer (mod 4) and re-randomising the
//!    offset of the layer that wrapped;
//! 8. each layer's noise frame: `x = count·phase[i] + time/period`, frame
//!    `⌊x⌋ mod count`, blend `clamp01(frac x)` (period ≤ 0: frame `i mod
//!    count`), phases `(0, 0.7135, 0.3422, 0.5798)` (M `0xD80880`);
//! 9. per layer `n` (slot `(n + base) mod 4`): depth `z`, its fraction `zn`,
//!    opacity `(1 − |2zn − 1|³)² × opacity scale`, the offset moved by
//!    `R·(0, 0, −z)`, the layer's constant (the three frame weights and
//!    `zn`) and its two UV rows.
//!
//! The game's random numbers come from its global seed; the preview runs
//! its own generator (the game's LCG constants, its own seed), so the
//! offsets and wind targets are the game's kind, not the game's values.
//! `patchy_fog` has no postprocess (the group at M `0xE6A230` names none):
//! the "0 defaults to 1" in its field names is the editor's, and a 0 is
//! used as 0.

use blam_tags::TagStruct;
use blam_tags::tag_files::tag_fields::TagFieldData;

use crate::scenario::scenario_fog_halo2::{Halo2FogLevel, Halo2RenderFog, PatchyFog};
use crate::structures::structures::tag_ref_field;
use crate::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;
use blam_tags::math::real_math::dot;

/// The phases of the four layers' noise animation (M `0xD80880`).
pub const LAYER_PHASES: [f32; 4] = [0.0, 0.7135, 0.3422, 0.5798];
/// The strafing constant `dword_EBC7F8`.
pub const STRAFE_SCALE: f32 = 35.0;

/// A `patchy_fog` tag.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PatchyFogDefinition {
    pub tag: TagReference,
    /// Flag 0: shaders 7 and 3 (the layers kept apart) instead of 6 and 1.
    pub separate_layer_depths: bool,
    /// Flag 1: drawn before the transparents (`render_scene` step 17), else
    /// after them (step 24).
    pub sort_behind_transparents: bool,
    pub rotation_multiplier: f32,
    pub strafing_multiplier: f32,
    pub zoom_multiplier: f32,
    pub noise_map_scale: f32,
    pub noise_map: Option<TagReference>,
    /// Images in the noise map (`bitmaps.count`, at least 1 to draw).
    pub noise_images: usize,
    pub noise_vertical_scale_forward: f32,
    pub noise_vertical_scale_up: f32,
    pub noise_opacity_scale_up: f32,
    pub animation_period: f32,
    pub wind_velocity: (f32, f32),
    pub wind_period: (f32, f32),
    pub wind_acceleration_weight: f32,
    pub wind_perpendicular_weight: f32,
    pub wind_constant_velocity: [f32; 3],
}

fn bounds(s: &TagStruct<'_>, name: &str) -> (f32, f32) {
    match s.field(name).and_then(|f| f.value()) {
        Some(TagFieldData::RealBounds(b) | TagFieldData::FractionBounds(b)) => (b.lower, b.upper),
        _ => (0.0, 0.0),
    }
}

impl PatchyFogDefinition {
    /// The tag `r` whose root is `root`; `noise_images` is the noise map's
    /// image count (the caller reads the bitmap).
    pub fn from_tag(r: &TagReference, root: &TagStruct<'_>, noise_images: usize) -> PatchyFogDefinition {
        let flags = root.read_flag_names("flags").unwrap_or_default();
        let flag = |name: &str| flags.iter().any(|(_, n)| n.eq_ignore_ascii_case(name));
        let real = |name: &str| root.read_real(name).unwrap_or(0.0);
        PatchyFogDefinition {
            tag: r.clone(),
            separate_layer_depths: flag("separate layer depths"),
            sort_behind_transparents: flag("sort behind transparents"),
            rotation_multiplier: real("rotation multiplier"),
            strafing_multiplier: real("strafing multiplier"),
            zoom_multiplier: real("zoom multiplier"),
            noise_map_scale: real("noise map scale"),
            noise_map: tag_ref_field(root, "noise map"),
            noise_images,
            noise_vertical_scale_forward: real("noise vertical scale forward"),
            noise_vertical_scale_up: real("noise vertical scale up"),
            noise_opacity_scale_up: real("noise opacity scale up"),
            animation_period: real("animation period"),
            wind_velocity: bounds(root, "wind velocity"),
            wind_period: bounds(root, "wind period"),
            wind_acceleration_weight: real("wind acceleration weight"),
            wind_perpendicular_weight: real("wind perpendicular weight"),
            wind_constant_velocity: [real("wind constant velocity x"), real("wind constant velocity y"), real("wind constant velocity z")],
        }
    }
}

/// The `patchy_fog` tag `r` and its noise map's image count.
pub fn halo2_patchy_fog_load(p: &BackendTags, r: &TagReference) -> Result<PatchyFogDefinition, String> {
    let tag = p.read_tag_shared("patchy_fog", &r.path).map_err(|e| format!("patchy fog {}: {e}", r.path))?;
    let root = tag.root();
    let images = tag_ref_field(&root, "noise map")
        .and_then(|b| p.read_tag_shared("bitmap", &b.path).ok())
        .map_or(0, |bitmap| bitmap.root().field("bitmaps").and_then(|f| f.as_block()).map_or(0, |b| b.len()));
    Ok(PatchyFogDefinition::from_tag(r, &root, images))
}

/// The view's patchy fog with the planar fog's own block folded in
/// (`scenario_fog_compute_planar` M `0x582AC0`, 3-h2-carryover §2.2): with
/// `m = clamp(min depth fraction, 0, 0.9999)` and `t = clamp01((eye density
/// − m)/(1 − m))`, when `t > 0` the colour, density and distance bounds
/// move toward the planar tag's block by `t`, and its patchy fog tag is
/// used when the gather found none.
pub fn render_patchy_fog(fog: &Halo2RenderFog, level: &Halo2FogLevel) -> PatchyFog {
    let mut out = fog.patchy.clone();
    let Some(tag) = fog.planar.tag.as_ref() else { return out };
    let planar = level.planar_palette.iter().flatten().find(|p| p.tag.path.eq_ignore_ascii_case(&tag.path));
    let Some((block, min_fraction)) = planar.and_then(|p| p.patchy.as_ref()) else { return out };
    let m = min_fraction.clamp(0.0, 0.9999);
    let t = ((fog.planar.eye_density - m) / (1.0 - m)).clamp(0.0, 1.0);
    if t > 0.0 {
        let lerp = |a: f32, b: f32| a + (b - a) * t;
        out.color = [0, 1, 2].map(|k| lerp(out.color[k], block.color[k]));
        out.density = (lerp(out.density.0, block.density.0), lerp(out.density.1, block.density.1));
        out.distance = (lerp(out.distance.0, block.distance.0), lerp(out.distance.1, block.distance.1));
        if out.tag.is_none() {
            out.tag.clone_from(&block.tag);
        }
    }
    out
}

/// Whether `rasterizer_patchy_fog_draw` (M `0x934AD0`) draws: a tag and a
/// density upper bound above 0.
pub fn patchy_fog_draws(p: &PatchyFog) -> bool {
    p.tag.is_some() && p.density.1 > 0.0
}

/// A Halo `real_matrix4x3` with scale 1: columns forward, left, up, then
/// the position. `p' = forward·x + left·y + up·z + position`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Frame {
    pub forward: [f32; 3],
    pub left: [f32; 3],
    pub up: [f32; 3],
    pub position: [f32; 3],
}

impl Default for Frame {
    fn default() -> Self {
        Frame { forward: [1.0, 0.0, 0.0], left: [0.0, 1.0, 0.0], up: [0.0, 0.0, 1.0], position: [0.0; 3] }
    }
}

impl Frame {
    pub fn vector(&self, v: [f32; 3]) -> [f32; 3] {
        [0, 1, 2].map(|k| self.forward[k] * v[0] + self.left[k] * v[1] + self.up[k] * v[2])
    }

    pub fn point(&self, p: [f32; 3]) -> [f32; 3] {
        let v = self.vector(p);
        [0, 1, 2].map(|k| v[k] + self.position[k])
    }

    /// The inverse of an orthonormal frame.
    pub fn inverse(&self) -> Frame {
        let rows = [self.forward, self.left, self.up];
        let forward = [rows[0][0], rows[1][0], rows[2][0]];
        let left = [rows[0][1], rows[1][1], rows[2][1]];
        let up = [rows[0][2], rows[1][2], rows[2][2]];
        let p = self.position;
        let position = [-dot(rows[0], p), -dot(rows[1], p), -dot(rows[2], p)];
        Frame { forward, left, up, position }
    }

    /// `self · other`: `other` first, then `self` (`matrix4x3_multiply`).
    pub fn then_after(&self, other: &Frame) -> Frame {
        Frame { forward: self.vector(other.forward), left: self.vector(other.left), up: self.vector(other.up), position: self.point(other.position) }
    }
}

/// The game's generator constants; the preview's own seed (module doc).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PatchyRandom(pub u32);

impl PatchyRandom {
    fn step(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0
    }

    /// A real in [0, 1).
    pub fn real(&mut self) -> f32 {
        (self.step() >> 8) as f32 / 16_777_216.0
    }

    /// `random_boolean`: the new seed's sign.
    pub fn sign(&mut self) -> f32 {
        if (self.step() as i32) >= 0 { 1.0 } else { -1.0 }
    }

    pub fn between(&mut self, (lower, upper): (f32, f32)) -> f32 {
        lower + self.real() * (upper - lower)
    }
}

/// What one view hands the update.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PatchyFogView {
    /// The view's `world_to_view` (`render_projection` +0, Sapien
    /// `0x1CFB8C0`: the inverse of `view_to_world`, whose columns are the
    /// camera's right, up and back, as Ares' `render_camera_build_projection`
    /// builds it; Halo 2's weather moves `(0, 0, −d)` by `view_to_world` the
    /// same way). The update's `R` is therefore the frame's turn and
    /// movement in view space: its angle is the camera's roll, its z the
    /// movement along the view.
    pub camera: Frame,
    /// The camera's world forward z (`render_camera.forward.k`, Sapien
    /// `0x1CFB7EC`): the vertical and opacity scales' `k`.
    pub forward_z: f32,
    /// The window's time, seconds.
    pub time: f32,
    pub z_near: f32,
    /// The frustum's right edge at the near plane (`M 0x1B9C9EC`).
    pub frustum_right: f32,
    /// The frustum's height over its width (`(top − bottom)/(right − left)`).
    pub aspect: f32,
    /// `render_fog`'s patchy distance bounds.
    pub near: f32,
    pub far: f32,
}

/// One layer's values (`patchy_fog_globals.layers[i]`, 56 bytes).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PatchyFogLayer {
    /// The noise map image the layer pass binds at stage `i`.
    pub frame: usize,
    /// The blend within the frame's period.
    pub t: f32,
    /// The three sub-frame weights (R, G, B of the noise image) and the
    /// layer's depth fraction.
    pub constant: [f32; 4],
    /// `u = X·row0.x + Y·row0.y·vscale + row0.w`, `v` from row 1.
    pub rows: [[f32; 4]; 2],
}

/// The four layers after an update.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PatchyFogLayers {
    pub layers: [PatchyFogLayer; 4],
    pub vertical_scale: f32,
}

impl PatchyFogLayers {
    /// The composite's `layer_depths` (`rasterizer_patchy_fog_composite_setup`
    /// M `0x9350B0`): each layer's depth fraction clamped.
    pub fn layer_depths(&self) -> [f32; 4] {
        self.layers.map(|l| l.constant[3].clamp(0.0, 1.0))
    }

    /// Layer `i`'s noise coordinate as an affine function of the quad's
    /// corner `c` ∈ {0,1}² (texcoord callback M `0x9360D0`, `X = 2c.x − 1`,
    /// `Y = 1 − 2c.y`): `(a, b, k)` with `uv = a·c.x + b·c.y + k`.
    pub fn texcoord(&self, i: usize) -> ([f32; 2], [f32; 2], [f32; 2]) {
        let [r0, r1] = self.layers[i].rows;
        let vs = self.vertical_scale;
        let a = [2.0 * r0[0], 2.0 * r1[0]];
        let b = [-2.0 * r0[1] * vs, -2.0 * r1[1] * vs];
        let k = [-r0[0] + r0[1] * vs + r0[3], -r1[0] + r1[1] * vs + r1[3]];
        (a, b, k)
    }
}

/// The wind's state (`+0x68` of the window state).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PatchyWind {
    pub direction: [f32; 2],
    pub target_direction: [f32; 2],
    pub speed: f32,
    pub target_speed: f32,
    pub period_start: f32,
    pub period: f32,
}

/// One window's patchy fog state (136 bytes at M `0x1C54D2C`).
#[derive(Debug, Clone, PartialEq)]
pub struct PatchyFogState {
    pub initialized: bool,
    pub previous_camera: Frame,
    pub base_layer: i32,
    pub angle: f32,
    pub base_z_fraction: f32,
    pub last_time: f32,
    pub offsets: [[f32; 2]; 4],
    pub wind: PatchyWind,
    pub random: PatchyRandom,
    pub layers: PatchyFogLayers,
}

impl Default for PatchyFogState {
    fn default() -> Self {
        PatchyFogState {
            initialized: false,
            previous_camera: Frame::default(),
            base_layer: 0,
            angle: 0.0,
            base_z_fraction: 0.0,
            last_time: 0.0,
            offsets: [[0.0; 2]; 4],
            wind: PatchyWind::default(),
            random: PatchyRandom(0x5EED_0F06),
            layers: PatchyFogLayers::default(),
        }
    }
}

fn normalize2(v: [f32; 2]) -> Option<[f32; 2]> {
    let length = (v[0] * v[0] + v[1] * v[1]).sqrt();
    (length.abs() >= 1e-4).then(|| [v[0] / length, v[1] / length])
}

impl PatchyFogState {
    /// `rasterizer_patchy_fog_update_wind`: the frame's `dt` and wind vector.
    fn update_wind(&mut self, def: &PatchyFogDefinition, time: f32) -> (f32, [f32; 3]) {
        let dt = time - self.last_time;
        self.last_time = time;
        if def.wind_velocity.1 > 0.0 {
            let w = &mut self.wind;
            let a = def.wind_acceleration_weight;
            let mixed = [w.direction[0] * (1.0 - a) + w.target_direction[0] * a, w.direction[1] * (1.0 - a) + w.target_direction[1] * a];
            w.direction = normalize2(mixed).unwrap_or([1.0, 0.0]);
            w.speed += (w.target_speed - w.speed) * a;
            if time - w.period_start >= w.period {
                let p = self.random.real().powf(1.0 - def.wind_perpendicular_weight);
                let sign = self.random.sign();
                let w = &mut self.wind;
                // `sub_41E200`: the direction's perpendicular.
                let perpendicular = [-w.direction[1], w.direction[0]];
                let target = [w.direction[0] * (1.0 - p) + perpendicular[0] * sign * p, w.direction[1] * (1.0 - p) + perpendicular[1] * sign * p];
                w.target_direction = normalize2(target).unwrap_or([1.0, 0.0]);
                self.wind.target_speed = self.random.between(def.wind_velocity);
                self.wind.period_start = time;
                self.wind.period = self.random.between(def.wind_period);
            }
        }
        let w = &self.wind;
        (dt, [w.speed * w.direction[0], w.speed * w.direction[1], 0.0])
    }

    /// One view's update (module doc); returns the layers (the last ones
    /// when far ≤ near, as the game keeps them).
    pub fn update(&mut self, def: &PatchyFogDefinition, view: &PatchyFogView) -> PatchyFogLayers {
        let camera = view.camera;
        let k = (view.forward_z * std::f32::consts::PI).cos() * 0.5 + 0.5;
        let vertical_scale = def.noise_vertical_scale_up * (1.0 - k) + def.noise_vertical_scale_forward * k;
        let opacity_scale = def.noise_opacity_scale_up * (1.0 - k) + k;
        if !self.initialized {
            let random = self.random;
            *self = PatchyFogState { random, ..PatchyFogState::default() };
            for offset in &mut self.offsets {
                let first = self.random.real();
                let second = self.random.real();
                *offset = [second, first];
            }
            self.previous_camera = camera;
            self.initialized = true;
        }
        let (dt, wind) = self.update_wind(def, view.time);
        let w = Frame { position: [0, 1, 2].map(|i| (def.wind_constant_velocity[i] * 30.0 + wind[i]) * dt), ..Frame::default() };
        let r = camera.then_after(&w.then_after(&self.previous_camera.inverse()));
        self.previous_camera = camera;
        self.layers.vertical_scale = vertical_scale;
        let (near, far) = (view.near, view.far);
        if far <= near {
            return self.layers;
        }
        let spacing = (far - near) * 0.25;
        let inverse_range = 1.0 / (far - near).max(1e-4);
        let strafe = view.z_near / (far.max(1e-4) * view.frustum_right) * (def.noise_map_scale * 0.5) * STRAFE_SCALE;
        let x = r.vector([1.0, 0.0, 0.0]);
        self.angle += x[1].atan2(x[0]) * def.rotation_multiplier;
        let (s, c) = self.angle.sin_cos();
        let z = self.base_z_fraction - def.zoom_multiplier * r.position[2] / spacing.max(1e-4);
        let whole = z.floor();
        self.base_z_fraction = z - whole;
        self.base_layer = (self.base_layer - whole as i32).rem_euclid(4);
        if whole < 0.0 {
            let previous = (self.base_layer + 3).rem_euclid(4) as usize;
            let first = self.random.real();
            let second = self.random.real();
            self.offsets[previous] = [second, first];
        } else if whole > 0.0 {
            let first = self.random.real();
            let second = self.random.real();
            self.offsets[self.base_layer as usize] = [second, first];
        }
        if !(0.0..1.0).contains(&self.base_z_fraction) {
            return self.layers;
        }
        let count = def.noise_images.max(1);
        for (i, layer) in self.layers.layers.iter_mut().enumerate() {
            if def.animation_period <= 0.0 {
                layer.frame = i % count;
                layer.t = 0.0;
            } else {
                let x = count as f32 * LAYER_PHASES[i] + view.time / def.animation_period;
                let whole = x.floor();
                layer.frame = (whole as i64).rem_euclid(count as i64) as usize;
                layer.t = (x - whole).clamp(0.0, 1.0);
            }
        }
        for n in 0..4 {
            let slot = (n + self.base_layer as usize) % 4;
            let depth = (n as f32 + self.base_z_fraction) * spacing + near;
            let zn = (depth - near) * inverse_range;
            let opacity = (1.0 - (2.0 * zn - 1.0).abs().powi(3)).powi(2) * opacity_scale;
            let p = r.point([0.0, 0.0, -depth]);
            let offset = &mut self.offsets[slot];
            offset[0] -= (p[1] * s * vertical_scale + p[0] * c) * 0.5 * strafe * def.strafing_multiplier;
            offset[1] -= (p[1] * c * vertical_scale - p[0] * s) * 0.5 * strafe * def.strafing_multiplier;
            let layer = &mut self.layers.layers[slot];
            layer.constant = if def.animation_period == 0.0 {
                [0.0, opacity.clamp(0.0, 1.0), 0.0, zn.clamp(0.0, 1.0)]
            } else {
                let t = layer.t;
                [
                    ((1.0 - t) * (1.0 - t) * opacity).clamp(0.0, 1.0),
                    (2.0 * t * (1.0 - t) * opacity).clamp(0.0, 1.0),
                    (t * t * opacity).clamp(0.0, 1.0),
                    zn.clamp(0.0, 1.0),
                ]
            };
            let m = def.noise_map_scale * depth / far.max(1e-4);
            layer.rows = [[0.5 * c * m, 0.5 * s * m * view.aspect, 0.0, offset[0]], [-0.5 * s * m, 0.5 * c * m * view.aspect, 0.0, offset[1]]];
        }
        self.layers
    }
}
