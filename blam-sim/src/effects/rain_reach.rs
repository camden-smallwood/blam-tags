//! Reach rain (`rain_definition`): which rain a camera sees, where the drops
//! of a still frame are, and the rain occlusion map that keeps them out from
//! under cover. Package FX-R (Ares has no counterpart: Halo 3 has no
//! `weather/` folder; Reach's is `omaha\weather\weather.cpp`,
//! `weather_control.cpp` and `render\render_rain_occlusion.cpp`).
//!
//! Addresses: X = the 360's `haloreach_tag_debug.xex` (2011-07-07, symbolled),
//! M = MCC `reach_tag_test.exe`. Where they differ, M is taken and the
//! difference is named.
//!
//! **Which rain** (`rain_sample_and_update` X `0x82785D98`, M `0x140815240`;
//! the deterministic twin `rain_update_deterministic` X `0x827868E0` follows
//! the same order). The scenario's `weather palette` (up to 32 entries) and
//! `weather dumplings` choose; the clusters' `weather properties` are not
//! read by either (no code path reads them).
//!
//! 1. A scenario with no palette entry: no rain (`accum(none, 1)`; that is
//!    the "use default rain" state of `debug_rain_toggle` X `0x82785BD0` with
//!    an empty palette).
//! 2. Each palette entry whose scripted weight (`weather_animate` X
//!    `0x82785978`: a target and a rate per entry, all 0 at
//!    `weather_initialize_for_new_map` X `0x827856E0`) is above 0 adds its
//!    rain at that weight. A still runs no script: every weight is 0.
//! 3. While the weight is under 1, every weather dumpling that holds the
//!    camera adds its entry's rain at the dumpling's weight
//!    ([`weather_dumpling_test_point`], [`weather_dumpling_weight`]).
//! 4. While the weight is still under 1, palette entry 0 takes the rest.
//! 5. With no weight at all, the game globals' `weather globals` `default
//!    rain` (unreachable once a scenario with a palette is loaded: step 1 or
//!    4 always fills the weight).
//! 6. `s_rain_parameters::normalize` (X `0x82795190`, M `0x140800E20`), then
//!    `density` is divided by the rain amount.
//!
//! So a level rains at load exactly when palette entry 0 names rain (m30,
//! ff30) or a dumpling holds the camera; m10's entry 0 is `off` (its rain is
//! scripted).
//!
//! **The drops** (`render_rain_particles` X `0x8278E8B8` / M `0x14087F550`,
//! explicit shaders 120 `render_rain_particles` and 122
//! `update_rain_particles`, the kit's `shaders\weather\*.hlsl_include`):
//! 128 × 128 drops (M draws 16384 instances of 4 vertices), drop `(u, v)` at
//! cube position `(u/128, v/128, noise(u, v).x) + virtual offset`, wrapped
//! into the unit cube, scaled by `density` about a centre `density × 0.45`
//! ahead of the camera ([`rain_center`], `setup_particle_registers` X
//! `0x8278D4F8` / M `0x14087FB50`). The virtual offset moves by the rain's
//! velocity over the cube's size each frame ([`still_virtual_state`]). A
//! drop dies where it is under the occlusion map's height or meets the depth
//! buffer within half the `collision range`, and is born again only in the
//! top fifth of the cube above the occlusion height
//! ([`drop_alive_still`]).
//!
//! **The occlusion map** (`render_rain_occlusion_map` X `0x8272E1E8`, inline
//! in M's `render_fullscreen_shadow_buffer` `0x1408365F0`;
//! `c_rain_occlusion_view::render` M `0x140878DF0`, its submit M
//! `0x140879280`): an orthographic depth of the structure designs'
//! `instanced geometry instances` flagged `rain blocker` (with
//! `render_rain_occlusion_from_design_tag` set: M `0x142059984` = 1; objects
//! are not drawn, M `0x144E0FFD0` = 0), from 160 wu above the camera looking
//! down, 180 wu deep, `max(density, rain sheet minimum distance) × 2.03` wu
//! square, 512 texels a side (`k_surface_rain_occlusion_edge_length` X
//! `0x852025E0`). An instance draws when its bounding sphere's square meets
//! the map's ([`RainOcclusion::rasterize`]).
//!
//! Not here (the renderer's notes name them): splashes and ripples need the
//! frame's depth and normals of earlier frames (a drop that meets the depth
//! within `collision range / 2` where the normal's z > 0.2 writes a splash
//! into slot `screen x × 511`, `update_rain_particles.hlsl`); the rain sheet
//! (`queue_rain_sheet`) is absent from M's frame (1-reach §1.3); light
//! volumes; wetness. The rain definition's `effect` is not started by the
//! view's parameters (no reader of `s_rain_parameters` +12 was found among
//! the view's xrefs, X).

use blam_tags::TagStruct;
use blam_tags::geometry::{CompressionBounds, read_compression_bounds_at};
use blam_tags::render_model::{IndexFormatPolicy, extract_render_geometry_meshes_at_with};

use crate::scenario::scenario_zone_state::Level;
use crate::structures::structures::tag_ref_field;
use crate::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;

/// Drops a side of the drop state texture (`k_rain_depth_texture_size` X
/// `0x82022A50`, the shaders' `DROP_TEXTURE_SIZE`).
pub const DROP_TEXTURE_SIZE: usize = 128;
/// Drops drawn (M `render_drop_particles` `0x14087F410`: 0x4000 instances).
pub const DROP_COUNT: usize = DROP_TEXTURE_SIZE * DROP_TEXTURE_SIZE;
/// The occlusion map's texels a side (`k_surface_rain_occlusion_edge_length`).
pub const OCCLUSION_EDGE: usize = 512;
/// How far above the camera the occlusion camera sits.
pub const OCCLUSION_LIFT: f32 = 160.0;
/// The occlusion camera's depth range (`occlusion_settings` X `0x8520F114`,
/// its fourth float).
pub const OCCLUSION_DEPTH: f32 = 180.0;
/// `normalize`'s occlusion size factor.
pub const OCCLUSION_SIZE_SCALE: f32 = 2.03;
/// How far ahead the drop cube's centre sits, in cube sizes.
pub const CENTER_AHEAD: f32 = 0.45;
/// The drop vertex shader's alpha scale (M `0x14205A18C` = 0.5, the third
/// float of the near-fade register; X writes 0 there, M is taken).
pub const DROP_ALPHA_SCALE: f32 = 0.5;
/// The frame a still is: one 60 Hz frame `[inferred]` (the velocity times
/// `frame_update_time_delta` sets the drops' streak length).
pub const STILL_FRAME_SECONDS: f32 = 1.0 / 60.0;
/// The top of the cube where a dead drop is born again (`update_rain_particles.hlsl`).
pub const REBIRTH_CUBE_Z: f32 = 0.8;

/// A `rain_definition`, the fields the parameters accumulate.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RainDefinition {
    pub tag: TagReference,
    pub amount: f32,
    pub effect: Option<TagReference>,
    pub screen_effect: Option<TagReference>,
    pub camera_fx: Option<TagReference>,
    pub alpha_blend: bool,
    pub disable_collision: bool,
    pub drop_texture: Option<TagReference>,
    pub splash_texture: Option<TagReference>,
    pub density: f32,
    pub direction: [f32; 3],
    pub fall_speed: f32,
    pub size: f32,
    pub max_vertical_motion: f32,
    pub max_aspect: f32,
    pub min_aspect: f32,
    pub tint: [f32; 3],
    pub intensity: f32,
    pub alpha_scale: f32,
    pub drop_near_fade: f32,
    pub collision_range: f32,
    pub splash_size: f32,
    pub splash_height: f32,
    pub splash_lifetime: f32,
    pub splash_near_fade: f32,
    pub splash_tint: [f32; 3],
    pub splash_intensity: f32,
    pub splash_alpha: f32,
    pub ripple_initial_size: f32,
    pub ripple_max_size: f32,
    pub ripple_lifetime: f32,
    pub ripple_intensity: f32,
    pub sheet_texture: Option<TagReference>,
    pub sheet_speed: f32,
    pub sheet_intervals: f32,
    pub sheet_min_distance: f32,
    pub sheet_intensity: f32,
    pub sheet_tile_scale: f32,
    pub sheet_parallax: f32,
    pub sheet_depth_fade: f32,
    pub sort_distance: f32,
    pub sort_layer: f32,
    pub light_volume_texture: Option<TagReference>,
    pub light_volume_intensity: f32,
    pub light_volume_texture_scale: f32,
    pub particle_intensity: f32,
    pub farthest_particle_distance: f32,
    pub closest_sheet_distance: f32,
    pub drop_length_compensation: f32,
    pub wetness_fade_in: f32,
    pub wetness_fade_out: f32,
    pub dim_point_light: f32,
    pub dim_imposters: f32,
    pub dim_decorators: f32,
}

fn real(s: &TagStruct<'_>, name: &str) -> f32 {
    s.read_real(name).unwrap_or(0.0)
}

fn vec3(s: &TagStruct<'_>, name: &str) -> [f32; 3] {
    let v = s.read_vec3(name);
    [v.i, v.j, v.k]
}

fn rgb(s: &TagStruct<'_>, name: &str) -> [f32; 3] {
    let c = s.read_rgb(name);
    [c.red, c.green, c.blue]
}

fn has_flag(s: &TagStruct<'_>, field: &str, flag: &str) -> bool {
    s.read_flag_names(field).is_some_and(|set| set.iter().any(|(_, name)| name == flag))
}

/// `root` (a `rain_definition`'s) as [`RainDefinition`]; a field the tag's
/// layout lacks reads 0 (the m30 rain has no `min aspect for intensity`).
pub fn rain_definition_read(tag: TagReference, root: &TagStruct<'_>) -> RainDefinition {
    RainDefinition {
        tag,
        amount: real(root, "rain amount"),
        effect: tag_ref_field(root, "effect"),
        screen_effect: tag_ref_field(root, "screen effect"),
        camera_fx: tag_ref_field(root, "camera fx"),
        alpha_blend: has_flag(root, "flags", "alpha blend"),
        disable_collision: has_flag(root, "flags", "disable collision"),
        drop_texture: tag_ref_field(root, "drop texture"),
        splash_texture: tag_ref_field(root, "splash texture"),
        density: real(root, "density"),
        direction: vec3(root, "direction"),
        fall_speed: real(root, "fall speed"),
        size: real(root, "size"),
        max_vertical_motion: real(root, "max vertical camera-relative motion"),
        max_aspect: real(root, "max aspect ratio"),
        min_aspect: real(root, "min aspect for intensity"),
        tint: rgb(root, "tint color"),
        intensity: real(root, "intensity"),
        alpha_scale: real(root, "alpha scale"),
        drop_near_fade: real(root, "drop near fade distance"),
        collision_range: real(root, "collision range"),
        splash_size: real(root, "splash size"),
        splash_height: real(root, "splash height"),
        splash_lifetime: real(root, "splash lifetime"),
        splash_near_fade: real(root, "near fade distance"),
        splash_tint: rgb(root, "splash tint"),
        splash_intensity: real(root, "splash intensity"),
        splash_alpha: real(root, "splash alpha"),
        ripple_initial_size: real(root, "ripple initial size"),
        ripple_max_size: real(root, "ripple max size"),
        ripple_lifetime: real(root, "ripple lifetime"),
        ripple_intensity: real(root, "ripple intensity"),
        sheet_texture: tag_ref_field(root, "rain sheet texture"),
        sheet_speed: real(root, "rain sheet speed"),
        sheet_intervals: real(root, "rain sheet intervals"),
        sheet_min_distance: real(root, "rain sheet minimum distance"),
        sheet_intensity: real(root, "rain sheet intensity"),
        sheet_tile_scale: real(root, "rain texture tile scale"),
        sheet_parallax: real(root, "rain sheet parallax speed"),
        sheet_depth_fade: real(root, "rain sheet depth fade"),
        sort_distance: real(root, "transparent sort distance"),
        sort_layer: real(root, "transparent sort layer"),
        light_volume_texture: tag_ref_field(root, "light volume texture"),
        light_volume_intensity: real(root, "light volume intensity"),
        light_volume_texture_scale: real(root, "light volume texture scale"),
        // The clean name of `rain drop/particle intensity` spells `/` as `\`.
        particle_intensity: real(root, "rain drop\\particle intensity"),
        farthest_particle_distance: real(root, "farthest rain particle distance"),
        closest_sheet_distance: real(root, "closest rain sheet distance"),
        drop_length_compensation: real(root, "rain drop length compensation"),
        wetness_fade_in: real(root, "wetness fade in time"),
        wetness_fade_out: real(root, "wetness fade out time"),
        dim_point_light: real(root, "dim of point light"),
        dim_imposters: real(root, "dim of imposters"),
        dim_decorators: real(root, "dim of decorators"),
    }
}

/// `s_rain_parameters` (296 bytes; X `reset` `0x827947B8`, `accum`
/// `0x82794870`, M `accum` `0x140800740`): every definition's values summed
/// at its weight × rain amount, the handles taken from the strongest.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RainParameters {
    pub normalized: bool,
    /// +4: the rain amount, the drops' and the occlusion map's gate.
    pub amount: f32,
    /// +8: the weight accumulated.
    pub weight: f32,
    pub effect: Option<TagReference>,
    pub screen_effect: Option<TagReference>,
    pub screen_effect_secondary: Option<TagReference>,
    pub screen_effect_weight: f32,
    pub screen_effect_weight_secondary: f32,
    pub camera_fx: Option<TagReference>,
    pub alpha_blend: bool,
    pub disable_collision: bool,
    pub drop_texture: Option<TagReference>,
    pub splash_texture: Option<TagReference>,
    /// +52: the drop cube's size (after [`rain_sample`], divided by the
    /// amount).
    pub density: f32,
    /// +56: the direction, unnormalized as authored.
    pub direction: [f32; 3],
    pub fall_speed: f32,
    pub size: f32,
    pub max_vertical_motion: f32,
    pub max_aspect: f32,
    pub min_aspect: f32,
    /// +88: tint × intensity.
    pub tint: [f32; 3],
    pub alpha_scale: f32,
    pub drop_near_fade: f32,
    pub collision_range: f32,
    pub splash_size: f32,
    pub splash_height: f32,
    pub splash_lifetime: f32,
    pub splash_near_fade: f32,
    /// +128: splash tint × splash intensity.
    pub splash_tint: [f32; 3],
    pub splash_alpha: f32,
    pub ripple_max_size: f32,
    pub ripple_initial_size: f32,
    pub ripple_lifetime: f32,
    pub ripple_intensity: f32,
    pub sheet_texture: Option<TagReference>,
    pub sheet_speed: f32,
    pub sheet_intervals: f32,
    pub sheet_min_distance: f32,
    pub sheet_intensity: f32,
    pub sheet_tile_scale: f32,
    pub sheet_parallax: f32,
    pub sheet_depth_fade: f32,
    pub sort_distance: f32,
    pub sort_layer: f32,
    pub light_volume_texture: Option<TagReference>,
    pub light_volume_intensity: f32,
    pub light_volume_texture_scale: f32,
    pub particle_intensity: f32,
    pub farthest_particle_distance: f32,
    pub closest_sheet_distance: f32,
    pub drop_length_compensation: f32,
    pub wetness_fade_in: f32,
    pub wetness_fade_out: f32,
    /// +276..284: accumulated as `1 − dim`, normalized back to the dim.
    pub dim_point_light: f32,
    pub dim_imposters: f32,
    pub dim_decorators: f32,
    /// +288: the strongest weighted amount so far.
    pub strongest: f32,
    /// +292: the weighted amounts' sum.
    pub amount_weight: f32,
    /// `normalize`'s occlusion square size (X `0x8520F124`, M `0x142056C58`).
    pub occlusion_size: f32,
}

impl RainParameters {
    /// `s_rain_parameters::accum(definition, weight)`.
    pub fn accum(&mut self, definition: Option<&RainDefinition>, weight: f32) {
        self.weight += weight;
        let Some(d) = definition else { return };
        self.amount += d.amount * weight;
        let w = weight * d.amount;
        self.amount_weight += w;
        if w > self.strongest {
            self.effect.clone_from(&d.effect);
            self.camera_fx.clone_from(&d.camera_fx);
            self.alpha_blend = d.alpha_blend;
            self.disable_collision = d.disable_collision;
            self.drop_texture.clone_from(&d.drop_texture);
            self.splash_texture.clone_from(&d.splash_texture);
            self.sheet_texture.clone_from(&d.sheet_texture);
            self.sort_layer = d.sort_layer;
            self.light_volume_texture.clone_from(&d.light_volume_texture);
            self.strongest = w;
        }
        if w > 0.0 && d.screen_effect.is_some() && w > self.screen_effect_weight_secondary {
            if w <= self.screen_effect_weight {
                self.screen_effect_secondary.clone_from(&d.screen_effect);
                self.screen_effect_weight_secondary = w;
            } else {
                self.screen_effect_secondary = self.screen_effect.take();
                self.screen_effect_weight_secondary = self.screen_effect_weight;
                self.screen_effect.clone_from(&d.screen_effect);
                self.screen_effect_weight = w;
            }
        }
        self.density += w * d.density;
        self.direction = std::array::from_fn(|k| self.direction[k] + w * d.direction[k]);
        self.tint = std::array::from_fn(|k| self.tint[k] + w * d.tint[k] * d.intensity);
        self.splash_tint = std::array::from_fn(|k| self.splash_tint[k] + w * d.splash_tint[k] * d.splash_intensity);
        self.fall_speed += w * d.fall_speed;
        self.size += w * d.size;
        self.max_vertical_motion += w * d.max_vertical_motion;
        self.max_aspect += w * d.max_aspect;
        self.min_aspect += w * d.min_aspect;
        self.alpha_scale += w * d.alpha_scale;
        self.drop_near_fade += w * d.drop_near_fade;
        self.collision_range += w * d.collision_range;
        self.splash_size += w * d.splash_size;
        self.splash_height += w * d.splash_height;
        self.splash_lifetime += w * d.splash_lifetime;
        self.splash_near_fade += w * d.splash_near_fade;
        self.splash_alpha += w * d.splash_alpha;
        self.ripple_max_size += w * d.ripple_max_size;
        self.ripple_initial_size += w * d.ripple_initial_size;
        self.ripple_lifetime += w * d.ripple_lifetime;
        self.ripple_intensity += w * d.ripple_intensity;
        self.sheet_speed += w * d.sheet_speed;
        self.sheet_intervals += w * d.sheet_intervals;
        self.sheet_min_distance += w * d.sheet_min_distance;
        self.sheet_intensity += w * d.sheet_intensity;
        self.sheet_tile_scale += w * d.sheet_tile_scale;
        self.sheet_parallax += w * d.sheet_parallax;
        self.sheet_depth_fade += w * d.sheet_depth_fade;
        self.sort_distance += w * d.sort_distance;
        self.light_volume_intensity += w * d.light_volume_intensity;
        self.light_volume_texture_scale += w * d.light_volume_texture_scale;
        self.particle_intensity += w * d.particle_intensity;
        self.farthest_particle_distance += w * d.farthest_particle_distance;
        self.closest_sheet_distance += w * d.closest_sheet_distance;
        self.drop_length_compensation += w * d.drop_length_compensation;
        self.wetness_fade_in += w * d.wetness_fade_in;
        self.wetness_fade_out += w * d.wetness_fade_out;
        self.dim_point_light += w * (1.0 - d.dim_point_light);
        self.dim_imposters += w * (1.0 - d.dim_imposters);
        self.dim_decorators += w * (1.0 - d.dim_decorators);
    }

    /// `s_rain_parameters::normalize`: the amount and dims over the weight,
    /// the values over the weighted amounts, then the occlusion size. Once.
    pub fn normalize(&mut self) {
        if self.normalized {
            return;
        }
        let over = 1.0 / self.weight.max(1.0e-4);
        self.amount = (self.amount * over).clamp(0.0, 1.0);
        self.dim_point_light = (1.0 - self.dim_point_light * over).clamp(0.0, 1.0);
        self.dim_imposters = (1.0 - self.dim_imposters * over).clamp(0.0, 1.0);
        self.dim_decorators = (1.0 - self.dim_decorators * over).clamp(0.0, 1.0);
        self.weight = 1.0;
        if self.amount_weight > 0.0 {
            let s = 1.0 / self.amount_weight;
            if s != 1.0 {
                self.density *= s;
                for v in self.direction.iter_mut().chain(self.tint.iter_mut()).chain(self.splash_tint.iter_mut()) {
                    *v *= s;
                }
                for v in [
                    &mut self.fall_speed,
                    &mut self.size,
                    &mut self.max_vertical_motion,
                    &mut self.max_aspect,
                    &mut self.min_aspect,
                    &mut self.alpha_scale,
                    &mut self.drop_near_fade,
                    &mut self.collision_range,
                    &mut self.splash_size,
                    &mut self.splash_height,
                    &mut self.splash_lifetime,
                    &mut self.splash_near_fade,
                    &mut self.splash_alpha,
                    &mut self.ripple_max_size,
                    &mut self.ripple_initial_size,
                    &mut self.ripple_lifetime,
                    &mut self.ripple_intensity,
                    &mut self.sheet_speed,
                    &mut self.sheet_intervals,
                    &mut self.sheet_min_distance,
                    &mut self.sheet_intensity,
                    &mut self.sheet_tile_scale,
                    &mut self.sheet_parallax,
                    &mut self.sheet_depth_fade,
                    &mut self.sort_distance,
                    &mut self.light_volume_intensity,
                    &mut self.light_volume_texture_scale,
                    &mut self.particle_intensity,
                    &mut self.farthest_particle_distance,
                    &mut self.closest_sheet_distance,
                    &mut self.drop_length_compensation,
                    &mut self.wetness_fade_in,
                    &mut self.wetness_fade_out,
                ] {
                    *v *= s;
                }
            }
        }
        self.occlusion_size = self.sheet_min_distance.max(self.density) * OCCLUSION_SIZE_SCALE;
        self.amount_weight = 1.0;
        self.normalized = true;
    }

    /// The rain's velocity, world units a second: direction × fall speed
    /// (M `0x140815240`'s `dword_144D63D48`).
    pub fn velocity(&self) -> [f32; 3] {
        self.direction.map(|c| c * self.fall_speed)
    }

    /// Whether the drops draw: rain amount above 0 (`render_rain_particles`).
    pub fn raining(&self) -> bool {
        self.amount > 0.0
    }
}

/// One `weather palette` entry.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WeatherPaletteEntry {
    pub name: String,
    pub rain: Option<TagReference>,
}

/// One `weather dumplings` element (`s_scenario_weather_dumpling`: the
/// `scenario_dumpling_struct` and its palette index).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WeatherDumpling {
    pub inner: Vec<[f32; 3]>,
    pub outer: Vec<[f32; 3]>,
    pub height: f32,
    pub sink: f32,
    pub inner_value: f32,
    pub outer_value: f32,
    pub center: [f32; 3],
    pub cull_radius_squared: f32,
    /// `weather`: −1 or past the palette is refused (the game's
    /// "non-existant weather palette entry" event).
    pub weather: i16,
}

/// The scenario's weather palette and dumplings.
pub fn reach_weather_read(root: &TagStruct<'_>) -> (Vec<WeatherPaletteEntry>, Vec<WeatherDumpling>) {
    let palette = root
        .field("weather palette")
        .and_then(|f| f.as_block())
        .map(|b| b.iter().map(|e| WeatherPaletteEntry { name: e.read_string_id("name").unwrap_or_default(), rain: tag_ref_field(&e, "rain") }).collect())
        .unwrap_or_default();
    let dumplings = root
        .field("weather dumplings")
        .and_then(|f| f.as_block())
        .map(|b| {
            b.iter()
                .map(|e| {
                    let weather = e.read_block_index("weather");
                    let Some(d) = e.field("dumpling").and_then(|f| f.as_struct()) else {
                        return WeatherDumpling { weather, ..WeatherDumpling::default() };
                    };
                    let points = |name: &str| -> Vec<[f32; 3]> {
                        d.field(name)
                            .and_then(|f| f.as_block())
                            .map(|b| {
                                b.iter()
                                    .map(|p| {
                                        let q = p.read_point3d("position");
                                        [q.x, q.y, q.z]
                                    })
                                    .collect()
                            })
                            .unwrap_or_default()
                    };
                    let c = d.read_point3d("center point");
                    WeatherDumpling {
                        inner: points("inner points"),
                        outer: points("outer points"),
                        height: real(&d, "height"),
                        sink: real(&d, "sink"),
                        inner_value: real(&d, "inner value"),
                        outer_value: real(&d, "outer value"),
                        center: [c.x, c.y, c.z],
                        cull_radius_squared: real(&d, "trivial cull radius squared"),
                        weather,
                    }
                })
                .collect()
        })
        .unwrap_or_default();
    (palette, dumplings)
}

/// Even-odd point in polygon in xy (`point_in_polygon2d`; its rule is
/// `[inferred]`, not read).
fn point_in_polygon(poly: &[[f32; 3]], x: f32, y: f32) -> bool {
    let mut inside = false;
    let n = poly.len();
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + n - 1) % n]);
        if (a[1] > y) != (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0] {
            inside = !inside;
        }
    }
    inside
}

/// The closest point of the closed polygon's edges to `(x, y)`, `None` for
/// no points (`polygon2d_find_closest_point`; `[inferred]`).
fn closest_on_polygon(poly: &[[f32; 3]], x: f32, y: f32) -> Option<[f32; 2]> {
    let n = poly.len();
    let mut best: Option<([f32; 2], f32)> = None;
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + 1) % n]);
        let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
        let len = ex * ex + ey * ey;
        let t = if len > 0.0 { (((x - a[0]) * ex + (y - a[1]) * ey) / len).clamp(0.0, 1.0) } else { 0.0 };
        let q = [a[0] + ex * t, a[1] + ey * t];
        let d = (q[0] - x).powi(2) + (q[1] - y).powi(2);
        if best.is_none_or(|(_, bd)| d < bd) {
            best = Some((q, d));
        }
    }
    best.map(|(q, _)| q)
}

/// `scenario_dumpling_test_point` (X `0x82F9B1C8`; M calls it from `0x140815240`): 0
/// outside the cull sphere, above the top (highest point + `height`) or
/// below the bottom (lowest − `sink`), or outside the outer polygon; 1
/// inside the inner one; between, the distance to the outer edge over the
/// sum of both distances. An empty inner polygon gives 0 there (the closest
/// point search fails).
pub fn weather_dumpling_test_point(d: &WeatherDumpling, p: [f32; 3]) -> f32 {
    let dist2: f32 = (0..3).map(|k| (p[k] - d.center[k]).powi(2)).sum();
    if dist2 > d.cull_radius_squared {
        return 0.0;
    }
    let zs = d.inner.iter().chain(&d.outer).map(|q| q[2]);
    let (lo, hi) = zs.fold((f32::MAX, -f32::MAX), |(lo, hi), z| (lo.min(z), hi.max(z)));
    if p[2] > hi + d.height || p[2] < lo - d.sink {
        return 0.0;
    }
    if !point_in_polygon(&d.outer, p[0], p[1]) {
        return 0.0;
    }
    let Some(outer) = closest_on_polygon(&d.outer, p[0], p[1]) else { return 0.0 };
    if point_in_polygon(&d.inner, p[0], p[1]) {
        return 1.0;
    }
    let Some(inner) = closest_on_polygon(&d.inner, p[0], p[1]) else { return 0.0 };
    let to_outer = ((outer[0] - p[0]).powi(2) + (outer[1] - p[1]).powi(2)).sqrt();
    let to_inner = ((inner[0] - p[0]).powi(2) + (inner[1] - p[1]).powi(2)).sqrt();
    to_outer / (to_inner + to_outer)
}

/// `scenario_dumpling_get_weight` (X `0x82F9B7C0`): from the outer value to
/// the inner value.
pub fn weather_dumpling_weight(d: &WeatherDumpling, t: f32) -> f32 {
    (d.inner_value - d.outer_value) * t + d.outer_value
}

/// The rain a camera at `camera` sees (module doc's steps): `definitions`
/// per palette entry (`None` where it names no rain or the tag would not
/// read), `scripted` the palette's scripted weights (all 0 in a still),
/// `default` the game globals' default rain.
pub fn rain_sample(
    palette_len: usize,
    definitions: &[Option<RainDefinition>],
    dumplings: &[WeatherDumpling],
    scripted: &[f32],
    default: Option<&RainDefinition>,
    camera: [f32; 3],
) -> RainParameters {
    let mut out = RainParameters::default();
    let entry = |i: usize| definitions.get(i).and_then(Option::as_ref);
    if palette_len == 0 {
        out.accum(None, 1.0);
    } else {
        for i in 0..palette_len.min(32) {
            let w = scripted.get(i).copied().unwrap_or(0.0);
            if w > 0.0 {
                out.accum(entry(i), w);
            }
        }
        if out.weight < 1.0 {
            for d in dumplings {
                let Ok(index) = usize::try_from(d.weather) else { continue };
                if index >= palette_len {
                    continue;
                }
                let t = weather_dumpling_test_point(d, camera);
                if t > 0.0 {
                    out.accum(entry(index), weather_dumpling_weight(d, t));
                }
            }
        }
        if out.weight < 1.0 {
            let rest = 1.0 - out.weight;
            out.accum(entry(0), rest);
        }
    }
    if out.weight <= 0.0 {
        out.accum(default, 1.0);
    }
    out.normalize();
    out.density /= out.amount.max(1.0e-4);
    out
}

/// The level's weather: palette, dumplings and each entry's rain read.
#[derive(Debug, Clone, Default)]
pub struct ReachWeather {
    pub palette: Vec<WeatherPaletteEntry>,
    pub dumplings: Vec<WeatherDumpling>,
    pub definitions: Vec<Option<RainDefinition>>,
    /// The game globals' `weather globals` `global textures[0]` (the drops'
    /// noise: `initialize_drop_particles` X `0x8278E020`, shader 123).
    pub noise: Option<TagReference>,
}

impl ReachWeather {
    /// [`rain_sample`] for a still at `camera` (no scripted weights).
    pub fn sample(&self, camera: [f32; 3]) -> RainParameters {
        rain_sample(self.palette.len(), &self.definitions, &self.dumplings, &[], None, camera)
    }
}

/// The rain amount Reach's audio reads, published once per scene update
/// (weather-order.md "Reach, H4 and H2AMP: camera and rain have different
/// clocks": audio reads the last completed sample; a redraw consumes no
/// audio delta and a second window does not advance the weights twice;
/// weather-writers.md: audio reads `0x144D8D7D4`, the normalized
/// `RainParameters.amount`, not the wetness ramp). The host keeps one per
/// scene and passes its value as the sound step's `weather`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ReachRainAudio {
    amount: Option<f32>,
}

impl ReachRainAudio {
    /// The amount for this sound update: a new sample at `camera` when the
    /// scene advanced (a game update) or none was taken yet, else the last
    /// one (a redraw or a second view leaves it as it was).
    pub fn update(&mut self, weather: &ReachWeather, camera: [f32; 3], advanced: bool) -> f32 {
        if advanced || self.amount.is_none() {
            self.amount = Some(weather.sample(camera).amount);
        }
        self.amount.unwrap_or(0.0)
    }

    /// The last published amount (`None` before the first sample).
    pub fn amount(&self) -> Option<f32> {
        self.amount
    }
}

/// Read `level`'s weather (module doc).
pub fn reach_weather_load(p: &BackendTags, level: &Level, warnings: &mut Vec<String>) -> ReachWeather {
    reach_weather_load_path(p, &level.scenario.path, warnings)
}

/// [`reach_weather_load`] for the scenario at `scenario` (a tag path).
pub fn reach_weather_load_path(p: &BackendTags, scenario: &str, warnings: &mut Vec<String>) -> ReachWeather {
    let mut out = ReachWeather::default();
    match p.read_tag_shared("scenario", scenario) {
        Ok(t) => (out.palette, out.dumplings) = reach_weather_read(&t.root()),
        Err(e) => warnings.push(format!("weather: scenario {scenario}: {e}")),
    }
    out.definitions = out
        .palette
        .iter()
        .map(|entry| {
            let rain = entry.rain.as_ref()?;
            match p.read_reference_shared(rain) {
                Ok(t) => Some(rain_definition_read(rain.clone(), &t.root())),
                Err(e) => {
                    warnings.push(format!("weather: {}: {e}", rain.path));
                    None
                }
            }
        })
        .collect();
    // `s_weather_globals::get` (X `0x827946D0`): the game globals' `weather
    // globals`.
    let globals = p.read_tag_shared("globals", "globals\\globals").ok().and_then(|t| tag_ref_field(&t.root(), "weather globals"));
    if let Some(globals) = globals {
        match p.read_reference_shared(&globals) {
            Ok(t) => out.noise = t.root().descend("global textures[0]").and_then(|s| tag_ref_field(&s, "texture")),
            Err(e) => warnings.push(format!("weather: {}: {e}", globals.path)),
        }
    }
    out
}

// ---------------------------------------------------------------- drops

fn frac(v: f32) -> f32 {
    v - v.floor()
}

/// The drop cube's centre: `density × 0.45` ahead of the camera.
pub fn rain_center(camera: [f32; 3], forward: [f32; 3], density: f32) -> [f32; 3] {
    std::array::from_fn(|k| camera[k] + forward[k] * density * CENTER_AHEAD)
}

/// The per-view virtual offset state after the first frame
/// (`rain_sample_and_update`'s per-window record, which
/// `weather_initialize_for_new_map` leaves at offset 0 and `1/size` 1): the
/// size change moves it by `(camera + forward × 0.15) × (1/size − 1)`, the
/// rain by `velocity × dt / size`, then it wraps. Later views of a still keep
/// it (the size no longer changes and no time passes).
pub fn still_virtual_state(camera: [f32; 3], forward: [f32; 3], density: f32, velocity: [f32; 3], dt: f32) -> [f32; 3] {
    let inverse = 1.0 / density.max(0.001);
    let change = inverse - 1.0;
    std::array::from_fn(|k| frac((camera[k] + forward[k] * 0.15) * change + velocity[k] * dt * inverse))
}

/// `setup_particle_registers`' virtual offset: the state less the centre
/// over the size, wrapped.
pub fn virtual_offset(state: [f32; 3], center: [f32; 3], density: f32) -> [f32; 3] {
    std::array::from_fn(|k| frac(state[k] - center[k] / density))
}

/// Drop `index`'s place in the unit cube: `(u/128, v/128, noise)` plus the
/// offset, wrapped.
pub fn drop_cube(index: usize, noise: f32, offset: [f32; 3]) -> [f32; 3] {
    let (u, v) = ((index % DROP_TEXTURE_SIZE) as f32, (index / DROP_TEXTURE_SIZE) as f32);
    let base = [u / DROP_TEXTURE_SIZE as f32, v / DROP_TEXTURE_SIZE as f32, noise];
    std::array::from_fn(|k| frac(base[k] + offset[k]))
}

/// A cube place in the world: `center + density × (cube − 0.5)`.
pub fn drop_world(cube: [f32; 3], center: [f32; 3], density: f32) -> [f32; 3] {
    std::array::from_fn(|k| center[k] + density * (cube[k] - 0.5))
}

/// Whether a drop at `cube` is alive in a still: the steady state of
/// `update_rain_particles.hlsl` under a still camera `[inferred]`. Each frame
/// a live drop dies below the occlusion height, and a dead one is born again
/// where its cube z is above 0.8 and it is above the height; so a drop lives
/// when, back along its path (cube velocity `velocity / density`) to the
/// last point in the top band above the height, it never went under. The
/// depth-buffer collision is left to the draw's depth test (the drops behind
/// the scene are hidden either way).
pub fn drop_alive_still(cube: [f32; 3], cube_velocity: [f32; 3], center: [f32; 3], density: f32, occlusion: &RainOcclusion) -> bool {
    let above = |c: [f32; 3]| {
        let w = drop_world([frac(c[0]), frac(c[1]), c[2]], center, density);
        w[2] >= occlusion.occluder_z(w[0], w[1])
    };
    let reborn = |c: [f32; 3]| {
        let w = drop_world([frac(c[0]), frac(c[1]), c[2]], center, density);
        c[2] > REBIRTH_CUBE_Z && w[2] > occlusion.occluder_z(w[0], w[1])
    };
    if cube_velocity[2] >= 0.0 {
        return above(cube);
    }
    let step = 1.0 / OCCLUSION_EDGE as f32;
    let mut z = cube[2];
    while z < 1.0 {
        let t = (z - cube[2]) / -cube_velocity[2];
        let c = [cube[0] - cube_velocity[0] * t, cube[1] - cube_velocity[1] * t, z];
        if reborn(c) {
            return true;
        }
        if c[2] <= REBIRTH_CUBE_Z && !above(c) {
            return false;
        }
        z += step;
    }
    false
}

// ---------------------------------------------------------------- occlusion

/// One rain-blocking instance: its bounding sphere and world triangles.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RainOccluder {
    pub center: [f32; 3],
    pub radius: f32,
    pub triangles: Vec<[[f32; 3]; 3]>,
}

/// The rain occlusion map for one camera: a square `size` wu a side about
/// the camera's xy, depth 0 at `top` (camera z + 160) to 1 at 180 wu below,
/// cleared to 1 (the far plane `[inferred]`: the shadow-generate target's
/// clear).
#[derive(Debug, Clone, PartialEq)]
pub struct RainOcclusion {
    pub center: [f32; 2],
    pub size: f32,
    pub top: f32,
    pub depth: Vec<f32>,
}

impl RainOcclusion {
    /// The cleared map for a camera at `camera` (`occlusion_settings`: x, y,
    /// z + 160, depth 180, `size`).
    pub fn cleared(camera: [f32; 3], size: f32) -> Self {
        Self { center: [camera[0], camera[1]], size: size.max(1.0e-3), top: camera[2] + OCCLUSION_LIFT, depth: vec![1.0; OCCLUSION_EDGE * OCCLUSION_EDGE] }
    }

    /// The texel `(x, y)` samples: `shadow_proj` = `(1/s, −1/s, 0.5 − cx/s,
    /// 0.5 + cy/s)`, point sampled, clamped (address mode 1).
    fn texel(&self, x: f32, y: f32) -> usize {
        let u = (x - self.center[0]) / self.size + 0.5;
        let v = -(y - self.center[1]) / self.size + 0.5;
        let edge = OCCLUSION_EDGE as f32;
        let i = (u * edge).floor().clamp(0.0, edge - 1.0) as usize;
        let j = (v * edge).floor().clamp(0.0, edge - 1.0) as usize;
        j * OCCLUSION_EDGE + i
    }

    /// The occluder height over `(x, y)`: `depth × −180 + top`
    /// (`shadow_depth`).
    pub fn occluder_z(&self, x: f32, y: f32) -> f32 {
        self.depth[self.texel(x, y)] * -OCCLUSION_DEPTH + self.top
    }

    /// Draw `occluders` (those whose sphere's square meets the map's, as
    /// `rain_occlusion_from_design_tag` culls) top down: nearest wins, both
    /// faces, depth outside [0, 1] clipped.
    pub fn rasterize(&mut self, occluders: &[RainOccluder]) {
        let half = self.size * 0.5;
        for o in occluders {
            let meets = self.center[0] - half <= o.center[0] + o.radius
                && o.center[0] - o.radius <= self.center[0] + half
                && self.center[1] - half <= o.center[1] + o.radius
                && o.center[1] - o.radius <= self.center[1] + half;
            if meets {
                for t in &o.triangles {
                    self.triangle(t);
                }
            }
        }
    }

    /// One triangle into the map, sampled at texel centres.
    fn triangle(&mut self, t: &[[f32; 3]; 3]) {
        let edge = OCCLUSION_EDGE as f32;
        // Texel space: i from x, j from −y.
        let to = |p: [f32; 3]| -> [f32; 3] {
            [((p[0] - self.center[0]) / self.size + 0.5) * edge, (-(p[1] - self.center[1]) / self.size + 0.5) * edge, (self.top - p[2]) / OCCLUSION_DEPTH]
        };
        let [a, b, c] = [to(t[0]), to(t[1]), to(t[2])];
        let area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
        if area.abs() < 1.0e-12 {
            return;
        }
        let lo_i = a[0].min(b[0]).min(c[0]).floor().max(0.0) as usize;
        let hi_i = (a[0].max(b[0]).max(c[0]).ceil().min(edge)) as usize;
        let lo_j = a[1].min(b[1]).min(c[1]).floor().max(0.0) as usize;
        let hi_j = (a[1].max(b[1]).max(c[1]).ceil().min(edge)) as usize;
        for j in lo_j..hi_j {
            for i in lo_i..hi_i {
                let (x, y) = (i as f32 + 0.5, j as f32 + 0.5);
                let w0 = ((b[0] - x) * (c[1] - y) - (b[1] - y) * (c[0] - x)) / area;
                let w1 = ((c[0] - x) * (a[1] - y) - (c[1] - y) * (a[0] - x)) / area;
                let w2 = 1.0 - w0 - w1;
                if w0 < 0.0 || w1 < 0.0 || w2 < 0.0 {
                    continue;
                }
                let d = w0 * a[2] + w1 * b[2] + w2 * c[2];
                if !(0.0..=1.0).contains(&d) {
                    continue;
                }
                let at = j * OCCLUSION_EDGE + i;
                if d < self.depth[at] {
                    self.depth[at] = d;
                }
            }
        }
    }
}

/// Every structure design's `rain blocker` instances in the world (M
/// `0x140879280`: each active design's `instanced geometry instances` whose
/// `flags` have `rain blocker`, every part of its `mesh_index` mesh). Which
/// designs are active is taken as every one the scenario names
/// `[inferred]`: the zone set's design flags are not read. The instance's
/// own matrix places its mesh `[inferred]`, as every instanced draw does.
pub fn rain_occluders_load(p: &BackendTags, level: &Level, warnings: &mut Vec<String>) -> Vec<RainOccluder> {
    let mut designs = Vec::new();
    match p.read_tag_shared("scenario", &level.scenario.path) {
        Ok(t) => {
            if let Some(b) = t.root().field("structure designs").and_then(|f| f.as_block()) {
                designs = b.iter().filter_map(|e| tag_ref_field(&e, "structure design")).collect();
            }
        }
        Err(e) => warnings.push(format!("rain occluders: scenario {}: {e}", level.scenario.path)),
    }
    rain_occluders_of(p, &designs, warnings)
}

/// [`rain_occluders_load`]'s instances from the structure designs `designs`.
pub fn rain_occluders_of(p: &BackendTags, designs: &[TagReference], warnings: &mut Vec<String>) -> Vec<RainOccluder> {
    let mut out = Vec::new();
    for design in designs {
        let tag = match p.read_reference_shared(design) {
            Ok(t) => t,
            Err(e) => {
                warnings.push(format!("rain occluders: {}: {e}", design.path));
                continue;
            }
        };
        let root = tag.root();
        let Some(instances) = root.field("instanced geometry instances").and_then(|f| f.as_block()) else { continue };
        let blockers: Vec<TagStruct<'_>> = instances.iter().filter(|e| has_flag(e, "flags", "rain blocker")).collect();
        if blockers.is_empty() {
            continue;
        }
        // Each mesh decompressed with the first blocker's compression index
        // that uses it.
        let mut compression: Vec<Option<usize>> = Vec::new();
        for e in &blockers {
            let (Ok(mesh), Ok(index)) = (usize::try_from(e.read_int_any("mesh_index").unwrap_or(-1)), usize::try_from(e.read_int_any("compression_index").unwrap_or(-1))) else { continue };
            if compression.len() <= mesh {
                compression.resize(mesh + 1, None);
            }
            compression[mesh].get_or_insert(index);
        }
        let bounds_for = |mesh: usize| -> CompressionBounds {
            match compression.get(mesh).copied().flatten() {
                Some(index) => {
                    let bounds = read_compression_bounds_at(&root, index);
                    if bounds.pos_compressed || bounds.uv_compressed { bounds } else { CompressionBounds::identity() }
                }
                None => CompressionBounds::identity(),
            }
        };
        let meshes = match extract_render_geometry_meshes_at_with(&root, "render geometry", bounds_for, IndexFormatPolicy::ForceTriangleList) {
            Ok(m) => m,
            Err(e) => {
                warnings.push(format!("rain occluders: {}: {e:?}", design.path));
                continue;
            }
        };
        for e in &blockers {
            let Ok(index) = usize::try_from(e.read_int_any("mesh_index").unwrap_or(-1)) else { continue };
            let Some(mesh) = meshes.get(index) else {
                warnings.push(format!("rain occluders: {}: mesh {index} missing", design.path));
                continue;
            };
            let scale = e.read_real("scale").unwrap_or(1.0);
            let (f, l, u, o) = (vec3(e, "forward"), vec3(e, "left"), vec3(e, "up"), e.read_point3d("position"));
            let origin = [o.x, o.y, o.z];
            let place = |v: [f32; 3]| -> [f32; 3] { std::array::from_fn(|k| origin[k] + scale * (v[0] * f[k] + v[1] * l[k] + v[2] * u[k])) };
            let spans: Vec<(usize, usize)> = if mesh.parts.is_empty() {
                vec![(0, mesh.indices.len())]
            } else {
                mesh.parts.iter().map(|part| (part.index_start as usize, part.index_count as usize)).collect()
            };
            let mut triangles = Vec::new();
            for (start, count) in spans {
                let end = (start + count).min(mesh.indices.len());
                for tri in mesh.indices.get(start..end).unwrap_or(&[]).as_chunks::<3>().0 {
                    let vertex = |i: u32| mesh.vertices.get(i as usize).map(|v| place([v.position.x, v.position.y, v.position.z]));
                    if let (Some(a), Some(b), Some(c)) = (vertex(tri[0]), vertex(tri[1]), vertex(tri[2])) {
                        triangles.push([a, b, c]);
                    }
                }
            }
            let c = e.read_point3d("world bounding sphere center");
            out.push(RainOccluder { center: [c.x, c.y, c.z], radius: e.read_real("world bounding sphere radius").unwrap_or(0.0), triangles });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// weather-order.md: a redraw publishes no new rain sample; a scene
    /// update does (an empty palette is dry).
    #[test]
    fn the_audio_rain_amount_moves_only_on_a_scene_update() {
        let weather = ReachWeather::default();
        let mut audio = ReachRainAudio { amount: Some(0.5) };
        assert_eq!(audio.update(&weather, [0.0; 3], false), 0.5, "a redraw keeps the last sample");
        assert_eq!(audio.update(&weather, [0.0; 3], true), 0.0, "an update samples: dry");
        let mut fresh = ReachRainAudio::default();
        assert_eq!(fresh.update(&weather, [0.0; 3], false), 0.0, "the first call samples");
        assert_eq!(fresh.amount(), Some(0.0));
    }

    fn rain(amount: f32, density: f32, tint: [f32; 3]) -> RainDefinition {
        RainDefinition {
            amount,
            density,
            direction: [0.1, 0.1, -1.0],
            fall_speed: 10.0,
            size: 0.015,
            tint,
            intensity: 0.5,
            alpha_scale: 1.0,
            sheet_min_distance: 12.0,
            ..RainDefinition::default()
        }
    }

    /// Two rains blend by weight × amount and normalize back; a single one
    /// keeps its own values (the control: the blend differs from either).
    #[test]
    fn parameters_blend_by_weighted_amount() {
        let (a, b) = (rain(1.0, 20.0, [1.0, 0.0, 0.0]), rain(1.0, 60.0, [0.0, 0.0, 1.0]));
        let mut one = RainParameters::default();
        one.accum(Some(&a), 1.0);
        one.normalize();
        assert!((one.density - 20.0).abs() < 1e-5 && (one.tint[0] - 0.5).abs() < 1e-6, "one rain keeps its own: {one:?}");
        let mut both = RainParameters::default();
        both.accum(Some(&a), 0.25);
        both.accum(Some(&b), 0.75);
        both.normalize();
        assert!((both.density - 50.0).abs() < 1e-4, "{}", both.density);
        assert!((both.tint[0] - 0.125).abs() < 1e-6 && (both.tint[2] - 0.375).abs() < 1e-6);
        assert_ne!(both.density, one.density);
        assert!((both.occlusion_size - 50.0 * OCCLUSION_SIZE_SCALE).abs() < 1e-3, "the occlusion square follows the larger of density and sheet distance");
        assert_eq!(both.drop_texture, b.drop_texture, "the handles are the strongest's");
    }

    /// A still's rain: palette entry 0 fills the weight. Entry 0 `off` gives
    /// none (m10's case); entry 0 raining gives its rain at full amount and
    /// the density over the amount; an empty palette none.
    #[test]
    fn entry_zero_rains_at_load_unless_off() {
        let r = rain(0.5, 20.0, [1.0; 3]);
        let off = rain_sample(2, &[None, Some(r.clone())], &[], &[], None, [0.0; 3]);
        assert!(!off.raining(), "entry 0 off: no rain");
        let on = rain_sample(2, &[Some(r.clone()), None], &[], &[], None, [0.0; 3]);
        assert!(on.raining() && (on.amount - 0.5).abs() < 1e-6);
        assert!((on.density - 40.0).abs() < 1e-3, "density over the amount: {}", on.density);
        assert!(!rain_sample(0, &[], &[], &[], Some(&r), [0.0; 3]).raining(), "no palette: no rain, the default unreached");
        // A scripted weight wins over entry 0.
        let scripted = rain_sample(2, &[None, Some(r)], &[], &[0.0, 1.0], None, [0.0; 3]);
        assert!(scripted.raining());
    }

    fn square(h: f32) -> Vec<[f32; 3]> {
        vec![[-h, -h, 0.0], [h, -h, 0.0], [h, h, 0.0], [-h, h, 0.0]]
    }

    /// Inside the inner polygon 1, outside the outer 0, between the share of
    /// distances; an empty inner polygon gives 0 between (the engine's
    /// closest-point search fails), and a dumpling raining makes entry 1 rain
    /// where entry 0 would not.
    #[test]
    fn dumplings_weigh_by_their_rings() {
        let d = WeatherDumpling { inner: square(1.0), outer: square(3.0), height: 10.0, sink: 10.0, inner_value: 1.0, outer_value: 0.0, center: [0.0; 3], cull_radius_squared: 1000.0, weather: 1 };
        assert_eq!(weather_dumpling_test_point(&d, [0.0, 0.0, 0.0]), 1.0);
        assert_eq!(weather_dumpling_test_point(&d, [5.0, 0.0, 0.0]), 0.0);
        assert!((weather_dumpling_test_point(&d, [2.0, 0.0, 0.0]) - 0.5).abs() < 1e-6);
        assert_eq!(weather_dumpling_test_point(&d, [0.0, 0.0, 50.0]), 0.0, "above the top");
        let hollow = WeatherDumpling { inner: Vec::new(), ..d.clone() };
        assert_eq!(weather_dumpling_test_point(&hollow, [2.0, 0.0, 0.0]), 0.0);
        let r = rain(1.0, 20.0, [1.0; 3]);
        let inside = rain_sample(2, &[None, Some(r.clone())], std::slice::from_ref(&d), &[], None, [0.0; 3]);
        assert!(inside.raining());
        let outside = rain_sample(2, &[None, Some(r)], &[d], &[], None, [9.0, 0.0, 0.0]);
        assert!(!outside.raining());
    }

    /// Drops fill the cube about the centre; the same state seen from
    /// another camera keeps the world lattice (a drop's world place moves by
    /// whole cube sizes only).
    #[test]
    fn drops_fill_the_cube_and_keep_the_world_lattice() {
        let (density, velocity) = (20.0, [1.0, 1.0, -10.0]);
        let state = still_virtual_state([3.0, 4.0, 5.0], [1.0, 0.0, 0.0], density, velocity, STILL_FRAME_SECONDS);
        let look = |camera: [f32; 3]| {
            let center = rain_center(camera, [1.0, 0.0, 0.0], density);
            let offset = virtual_offset(state, center, density);
            (center, drop_world(drop_cube(777, 0.3, offset), center, density))
        };
        let (center, here) = look([3.0, 4.0, 5.0]);
        assert!(here.iter().zip(&center).all(|(h, c)| (h - c).abs() <= density * 0.5 + 1e-3));
        let (_, there) = look([3.7, 4.0, 5.0]);
        for (a, b) in here.iter().zip(&there) {
            let cells = (b - a) / density;
            assert!((cells - cells.round()).abs() < 1e-3, "{here:?} → {there:?}");
        }
    }

    /// A roof over the camera: drops under it are dead, drops beside it
    /// alive; the control without the roof keeps them all.
    #[test]
    fn the_occlusion_map_kills_drops_under_cover() {
        let camera = [0.0, 0.0, 0.0];
        let roof = RainOccluder {
            center: [0.0, 0.0, 3.0],
            radius: 5.0,
            triangles: vec![[[-4.0, -4.0, 3.0], [4.0, -4.0, 3.0], [4.0, 4.0, 3.0]], [[-4.0, -4.0, 3.0], [4.0, 4.0, 3.0], [-4.0, 4.0, 3.0]]],
        };
        let mut covered = RainOcclusion::cleared(camera, 40.0);
        covered.rasterize(std::slice::from_ref(&roof));
        assert!((covered.occluder_z(0.0, 0.0) - 3.0).abs() < 0.05, "{}", covered.occluder_z(0.0, 0.0));
        assert!((covered.occluder_z(15.0, 0.0) - (camera[2] - 20.0)).abs() < 1e-3, "cleared: 20 below the camera");
        let clear = RainOcclusion::cleared(camera, 40.0);
        let (center, density) = ([0.0, 0.0, 0.0], 20.0);
        let falling = [0.0, 0.0, -0.5];
        // Cube z 0.5 is world z 0: under the roof at the middle, in the open at x = 8.
        let under = [0.5, 0.5, 0.5];
        let beside = [0.9, 0.5, 0.5];
        assert!(!drop_alive_still(under, falling, center, density, &covered));
        assert!(drop_alive_still(beside, falling, center, density, &covered));
        assert!(drop_alive_still(under, falling, center, density, &clear), "control: no roof, alive");
        // Far away, the roof's sphere misses the map and draws nothing.
        let mut far = RainOcclusion::cleared([500.0, 0.0, 0.0], 40.0);
        far.rasterize(&[roof]);
        assert!(far.depth.iter().all(|&d| d == 1.0));
    }

    /// Kit: m30's entry 0 rains at load (m30_light_rain, density 20), m10's
    /// is `off` (its rain is scripted: the control); both levels' rain
    /// blockers load as triangles placed inside their bounding spheres.
    #[test]
    fn kit_m30_rains_at_load_and_m10_does_not() {
        use crate::tag_files::BackendTags;
        let Some(tags) = blam_tags::test_kits::kit_tags("BLAM_TEST_HREK") else { return };
        let mut p = BackendTags::kit_folder(blam_tags::game::GameId::HaloReach, tags, blam_tags::test_kits::definitions_root());
        let read = |path: &str| -> ReachWeather {
            let t = p.read_tag_shared("scenario", path).unwrap_or_else(|e| panic!("{path}: {e}"));
            let (palette, dumplings) = reach_weather_read(&t.root());
            let definitions = palette
                .iter()
                .map(|e| e.rain.as_ref().and_then(|r| p.read_reference_shared(r).ok().map(|t| rain_definition_read(r.clone(), &t.root()))))
                .collect();
            ReachWeather { palette, dumplings, definitions, noise: None }
        };
        let m30 = read("levels\\solo\\m30\\m30");
        let m10 = read("levels\\solo\\m10\\m10");
        let (on, off) = (m30.sample([0.0; 3]), m10.sample([0.0; 3]));
        println!("m30: palette {:?}, amount {}, density {}, occlusion {}", m30.palette.iter().map(|e| &e.name).collect::<Vec<_>>(), on.amount, on.density, on.occlusion_size);
        println!("m10: palette {:?}, amount {}", m10.palette.iter().map(|e| &e.name).collect::<Vec<_>>(), off.amount);
        assert!(on.raining() && (on.density - 20.0).abs() < 1e-3 && on.alpha_blend);
        assert!(!off.raining(), "m10 at load: entry 0 is off");
        let designs = |p: &mut BackendTags, path: &str| -> Vec<TagReference> {
            let t = p.read_tag_shared("scenario", path).unwrap_or_else(|e| panic!("{path}: {e}"));
            let root = t.root();
            root.field("structure designs").and_then(|f| f.as_block()).map(|b| b.iter().filter_map(|e| tag_ref_field(&e, "structure design")).collect()).unwrap_or_default()
        };
        let mut warnings = Vec::new();
        let m10_designs = designs(&mut p, "levels\\solo\\m10\\m10");
        let blockers = rain_occluders_of(&p, &m10_designs, &mut warnings);
        let triangles: usize = blockers.iter().map(|o| o.triangles.len()).sum();
        println!("m10: {} designs, {} rain blockers, {triangles} triangles, warnings {warnings:?}", m10_designs.len(), blockers.len());
        assert!(!blockers.is_empty() && triangles > 0, "m10_rain_occluders holds rain blockers");
        // The first blocker's triangles lie inside its bounding sphere.
        let first = blockers.iter().find(|o| !o.triangles.is_empty()).expect("a blocker with triangles");
        let reach = first.triangles.iter().flatten().map(|v| (0..3).map(|k| (v[k] - first.center[k]).powi(2)).sum::<f32>().sqrt()).fold(0.0f32, f32::max);
        assert!(reach <= first.radius * 1.05 + 0.1, "placed by the instance: {reach} from the centre, radius {}", first.radius);
        let m30_designs = designs(&mut p, "levels\\solo\\m30\\m30");
        let m30_blockers = rain_occluders_of(&p, &m30_designs, &mut warnings);
        println!("m30: {} designs, {} rain blockers (m30_soft_ceiling flags its instances rain blockers)", m30_designs.len(), m30_blockers.len());
        assert!(!m30_blockers.is_empty());
    }
}
