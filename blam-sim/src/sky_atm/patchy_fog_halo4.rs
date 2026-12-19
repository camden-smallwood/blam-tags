//! Halo 4's patchy fog, and the atmosphere's other per-view extras (volume
//! fog, light shafts): what H4-A's atmosphere blend
//! (`atmosphere_fog_halo4`) leaves out. Package W1c; 1-h4 §5.4–5.6.
//!
//! Addresses: M = MCC `halo4_tag_test.exe`, X = the symbolled 360
//! `midnight_tag_debug.xex` (2013-01-14), both read for this package.
//!
//! # Tag load (`atmosphere_fog` fix-ups, M `0x140886870`, decompiled)
//!
//! On the runtime struct (float indices of the tag): the patchy `Sheet
//! density` \[45\] is zeroed unless the flag `Patchy Fog Enabled` (0x10) is
//! set; both patchy tints [46..51] are multiplied by the patchy
//! `Intensity` \[52\], which becomes 1; the fog light's intensity \[41\] is
//! zeroed unless `Fog Light Enabled` (0x8), its tint [38..40] multiplied by
//! it; the light shaft tint [63..65] is multiplied by its `light shaft
//! intensity` \[66\], which becomes 1; the shaft `decay rate` \[67\] becomes
//! `1 − decay`. The volume fog [59..62] is kept as authored.
//!
//! # Blend (`s_atmosphere_parameters::AccumFog` M `0x14090ABD0`,
//! `s_atmosphere_parameters::normalize` X `0x82B36940`)
//!
//! For the view's weighted settings (H4-A's `halo4_atmosphere_weights`):
//!
//! - patchy (runtime +280, `sub_1408871F0`): `density += w·d`; every other
//!   field but the intensity `+= w·d·value`; then density `/= Σw`, the rest
//!   `/= max(Σ w·d, 1e−4)` (`s_patchy_fog_parameters::normalize` X
//!   `0x82964170`): a density-weighted average;
//! - volume fog (+336, `sub_140886EC0`) and light shaft (+352,
//!   `sub_140886DD0`): `+= w·value` for settings whose intensity \[62\] / \[66\]
//!   is above 0, then `/= max(Σ w, 1e−4)` over those
//!   (`VolumeFogParameters::normalize` X `0x829642B8`,
//!   `LightShaftParameters::normalize` X `0x829640A0`);
//! - the fog light (+240) uses `w` where its intensity is above 0. It adds
//!   `w·L·u` to direction (`L = 1 − 0.9·cos(π·radius/180)`), where `u`
//!   comes from pitch and yaw, or is `−sun` with `Use Floating Shadow for
//!   Fog Light` and a baked sun in the camera BSP. RGB adds `w·I·tint` for
//!   the authored branch or `w·I·sun_rgb` for the baked branch. Direction
//!   and RGB divide by the fog-light weight; +264 adds `w·I` only for
//!   the baked branch and divides by the total atmosphere weight. Both
//!   divisors have a floor of 1e−4 (Halo 4 Sapien `0x140C97880 →
//!   0x140C08FE0`, `0x140C98570 → 0x140C094C0`; H2AMP tag test
//!   `0x14090C3E0 → 0x140884A30`, `0x14090D0D0 → 0x140884F10`).
//!
//! # The patchy fog's constants (`c_patchy_fog::evaluate_shader_constants`
//! X `0x82B335C8`; M `0x14090C310` does not decompile)
//!
//! [`Halo4PatchyFogState`] is `c_patchy_fog` (Ares `render_patchy_fog.h`:
//! last eye and basis, roll, closest fog z, distance to the first sheet, the
//! starting sheet attribute, 100 lateral and 100 vertical offsets), and
//! [`Halo4PatchyFogState::evaluate`] the 360 body line by line: the camera's
//! motion and the wind (`−dt · wind`) scroll the sheets (forward 1.0, up
//! 0.85, right 0.7 — X `0x86E99CE4/E0/DC`; turns 0.87 and 0.94 — X
//! `0x86E99CEC/E8`), the wind's sideways share scaled per sheet by `atgf`'s
//! `wind strength across distance` at `sheet distance / (8 · spacing)`; the
//! sheets advance or retreat whole to keep the first past the near plane;
//! the result is the shader's `PatchyFogPS` buffer in order
//! ([`Halo4PatchyFogConstants`]). Its parameters
//! (`c_patchy_fog::render_patchy_fog` X `0x82A408D8`, the same in M
//! `0x14090D980`): 8 sheets, `1 / texture repeat rate`, the spacing, the
//! depth fade, the blended density and tints, `half + reference plane` and
//! `full + reference plane`, the wind, the wind function; the near plane is
//! the camera's `z_near` (X `0x83AF44B0`).
//!
//! The turn (read on the 360): `get_relative_movement` → `find_euler_angles`
//! → `quaternion_to_euler_angles`, whose `[1]` is the turn up or down and
//! `[2]` the roll about forward (Halo 3's order differs), `[1]` negated by
//! `get_relative_movement`; the evaluation scrolls the sheets by `−[0]·0.87`
//! sideways and `−[1]·0.94` up and turns the texture basis by `[2]`. The
//! first evaluation after a clear (a zero last basis) reads a half turn
//! about forward, as the engine's does. `dt` is the caller's frame step
//! (`c_patchy_fog::frame_advance_all`): the wind scrolls on the live clock.

// Terms are indexed as the engine's loops index them.
#![allow(clippy::needless_range_loop)]

use blam_tags::{TagFunction, TagStruct};
use blam_tags::math::matrix_math::{matrix3x3_rotation_to_quaternion, quaternion_to_euler_angles};
use blam_tags::math::{RealPoint3d, RealQuaternion};

use crate::structures::structure_lighting_info_halo4::halo4_function_bytes;
use crate::sky_atm::atmosphere_fog_halo4::{Halo4Atmosphere, halo4_atmosphere_weights};
use crate::structures::structures::tag_ref_field;
use crate::tag_files::BackendTags;
use blam_tags_definitions::runtime::TagReference;
use blam_tags::math::real_math::cross;
use blam_tags::math::real_math::dot;
use blam_tags::math::real_math::distance;

/// `c_patchy_fog::k_fog_sheet_types` (X `0x8202BFD4`).
pub const FOG_SHEET_TYPES: u32 = 100;
/// `c_patchy_fog::k_fog_sheet_offset_steps` (X `0x8202BFD0`).
pub const FOG_SHEET_OFFSET_STEPS: u32 = 10;
/// Sheets drawn (`render_patchy_fog`: `num_of_sheets_to_draw` 8).
pub const SHEETS: usize = 8;

/// `c_patchy_fog::evaluate_shader_constants`' sheet step, the same in Halo 3
/// (halo3.dll `0x18029D34E..0x18029D3D1`, `ida_q_halo3_odst.md` "stand-in
/// generators"), Reach and Halo 4: the first sheet's distance is kept
/// within one `spacing` past `near`, the whole sheets it moves by taken at
/// once (`ceil` forward, `floor` back) and the starting attribute stepped
/// by `(int)(count + 1e-6)` with a **signed** `% 100`, so a net retreat past
/// 0 leaves it negative. The draw reads `(start + i)` as an unsigned `% 100`
/// ([`sheet_attribute`]).
pub fn step_first_sheet(distance_to_first_sheet: &mut f32, starting_sheet: &mut i32, near: f32, spacing: f32) {
    if *distance_to_first_sheet < near {
        let advance = ((near - *distance_to_first_sheet) / spacing).ceil();
        *distance_to_first_sheet += advance * spacing;
        *starting_sheet = starting_sheet.wrapping_add((advance + 1e-6) as i32) % FOG_SHEET_TYPES as i32;
    } else if *distance_to_first_sheet > spacing + near {
        let retreat = ((*distance_to_first_sheet - near) / spacing).floor();
        *distance_to_first_sheet -= retreat * spacing;
        *starting_sheet = starting_sheet.wrapping_sub((retreat + 1e-6) as i32) % FOG_SHEET_TYPES as i32;
    }
}

/// Sheet `index`'s attribute: `(start + index)` as an unsigned `% 100`
/// (2³² mod 100 is 96, so a start of −1 reads attribute 95 at sheet 0).
pub fn sheet_attribute(starting_sheet: i32, index: u32) -> u32 {
    (starting_sheet.wrapping_add(index as i32) as u32) % FOG_SHEET_TYPES
}

/// The motion scales of `evaluate_shader_constants` (X `0x86E99CD8…`).
const FORWARD_SCALE: f32 = 1.0;
const UP_SCALE: f32 = 0.85;
const RIGHT_SCALE: f32 = 0.7;
const YAW_SCALE: f32 = 0.87;
const PITCH_SCALE: f32 = 0.94;

/// `atmosphere_globals` (`atgf`): the patchy fog's global parameters.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Halo4AtmosphereGlobals {
    pub fog_bitmap: Option<TagReference>,
    pub texture_repeat_rate: f32,
    pub distance_between_sheets: f32,
    pub depth_fade_factor: f32,
    /// Where the effect sorts among the transparents (+28).
    pub transparent_sort_distance: f32,
    /// `Transparent sort layer` (+32; 0 reads as 2, `queue_patchy_fog` X
    /// `0x82B98498`).
    pub transparent_sort_layer: i32,
    /// `wind strength across distance` (+36): a scalar function's bytes.
    pub wind_strength: Option<Vec<u8>>,
}

/// Read an `atmosphere_globals` root.
pub fn halo4_atmosphere_globals_read(root: TagStruct<'_>) -> Halo4AtmosphereGlobals {
    let real = |n: &str| root.read_real(n).unwrap_or(0.0);
    let wind_strength = root.field("wind strength across distance").and_then(|f| f.as_struct()).and_then(|s| {
        let mapping = s.fields().filter_map(|f| f.as_struct()).find(|m| m.field("data").is_some())?;
        halo4_function_bytes(&mapping)
    });
    Halo4AtmosphereGlobals {
        fog_bitmap: tag_ref_field(&root, "Fog Bitmap"),
        texture_repeat_rate: real("Texture repeat rate"),
        distance_between_sheets: real("Distance between sheets"),
        depth_fade_factor: real("Depth fade factor"),
        transparent_sort_distance: real("Transparent sort distance"),
        transparent_sort_layer: root.read_int_any("Transparent sort layer").map_or(0, |v| v as i32),
        wind_strength,
    }
}

/// The patchy fog block of one `fogg` (runtime +280 once blended).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Halo4PatchyFog {
    pub sheet_density: f32,
    pub tint: [f32; 3],
    pub tint_inner: [f32; 3],
    /// 1 after the tag load (the tints carry it).
    pub intensity: f32,
    pub full_intensity_height: f32,
    pub half_intensity_height: f32,
    pub wind: [f32; 3],
    pub reference_plane_height: f32,
}

/// The volume fog block (+336).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Halo4VolumeFog {
    pub color: [f32; 3],
    pub intensity: f32,
}

/// The light shaft block (+352).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Halo4LightShaft {
    /// × the authored intensity after the tag load.
    pub tint: [f32; 3],
    /// 1 after the tag load.
    pub intensity: f32,
    /// `1 − decay rate` after the tag load.
    pub decay: f32,
    pub maximum_screen_distance: f32,
    pub sample_density: f32,
    pub minimum_caster_distance: f32,
}

/// One `fogg`'s extras, as the tag load leaves them.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Halo4FogExtras {
    pub patchy: Halo4PatchyFog,
    pub volume: Halo4VolumeFog,
    pub shaft: Halo4LightShaft,
    /// Fog light pitch, yaw, angular radius (degrees), tint × intensity,
    /// intensity (0 without `Fog Light Enabled`), floating-shadow flag.
    pub fog_light_angles: [f32; 3],
    pub fog_light_tint: [f32; 3],
    pub fog_light_intensity: f32,
    pub fog_light_from_floating_shadow: bool,
}

fn rgb(s: &TagStruct<'_>, name: &str) -> [f32; 3] {
    let c = s.read_rgb(name);
    [c.red, c.green, c.blue]
}

/// Read a `fogg` root's extras and apply the tag load's fix-ups (module
/// doc).
pub fn halo4_fog_extras_read(root: TagStruct<'_>) -> Halo4FogExtras {
    let flags: Vec<String> = root.read_flag_names("Flags").unwrap_or_default().into_iter().map(|(_, n)| n.to_ascii_lowercase()).collect();
    let has = |n: &str| flags.iter().any(|f| f.starts_with(n));
    let sub = |n: &str| root.field(n).and_then(|f| f.as_struct());
    let real = |s: &TagStruct<'_>, n: &str| s.read_real(n).unwrap_or(0.0);
    let wind = root.read_vec3("Wind direction");
    let mut out = Halo4FogExtras {
        patchy: Halo4PatchyFog {
            sheet_density: real(&root, "Sheet density"),
            tint: rgb(&root, "Color tint"),
            tint_inner: rgb(&root, "Color tint inner"),
            intensity: real(&root, "Intensity"),
            full_intensity_height: real(&root, "Full intensity height"),
            half_intensity_height: real(&root, "Half intensity height"),
            wind: [wind.i, wind.j, wind.k],
            reference_plane_height: real(&root, "Reference plane height"),
        },
        ..Halo4FogExtras::default()
    };
    if let Some(v) = sub("volume fog") {
        out.volume = Halo4VolumeFog { color: rgb(&v, "volume fog color"), intensity: real(&v, "volume fog color intensity") };
    }
    if let Some(s) = sub("light shaft") {
        out.shaft = Halo4LightShaft {
            tint: rgb(&s, "light shaft tint color"),
            intensity: real(&s, "light shaft intensity"),
            decay: real(&s, "light shaft decay rate"),
            maximum_screen_distance: real(&s, "maximum screen distance"),
            sample_density: real(&s, "sample density"),
            minimum_caster_distance: real(&s, "minimum caster distance"),
        };
    }
    if let Some(l) = sub("fog light") {
        out.fog_light_angles = [real(&l, "pitch angle"), real(&l, "yaw angle"), real(&l, "angular radius")];
        out.fog_light_tint = rgb(&l, "tint color");
        out.fog_light_intensity = real(&l, "tint color intensity");
    }
    out.fog_light_from_floating_shadow = has("use floating shadow for fog light");
    halo4_fog_extras_postprocess(&mut out, has("patchy fog enabled"), has("fog light enabled"));
    out
}

/// The tag load's fix-ups of the extras (M `0x140886870`, module doc).
pub fn halo4_fog_extras_postprocess(d: &mut Halo4FogExtras, patchy_enabled: bool, fog_light_enabled: bool) {
    if !patchy_enabled {
        d.patchy.sheet_density = 0.0;
    }
    if !fog_light_enabled {
        d.fog_light_intensity = 0.0;
    }
    let i = d.fog_light_intensity;
    d.fog_light_tint = d.fog_light_tint.map(|c| c * i);
    let k = d.patchy.intensity;
    d.patchy.tint = d.patchy.tint.map(|c| c * k);
    d.patchy.tint_inner = d.patchy.tint_inner.map(|c| c * k);
    d.patchy.intensity = 1.0;
    let s = d.shaft.intensity;
    d.shaft.tint = d.shaft.tint.map(|c| c * s);
    d.shaft.intensity = 1.0;
    d.shaft.decay = 1.0 - d.shaft.decay;
}

/// One view's blended extras.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Halo4FogExtrasBlend {
    pub patchy: Halo4PatchyFog,
    pub volume: Halo4VolumeFog,
    pub shaft: Halo4LightShaft,
    /// `Σ w` of the settings whose fog light has intensity (+80); the shafts
    /// take the sun when it is 0.
    pub fog_light_weight: f32,
    /// Direction (+240), divided by the participating fog-light weight.
    pub fog_light_direction: [f32; 3],
    /// Colour (+252), divided by the same participating weight.
    pub fog_light_colour: [f32; 3],
    /// Floating-shadow intensity (+264), `Σ w·I` over baked contributors,
    /// divided by the total atmosphere weight.
    pub fog_light_sun_weight: f32,
}

/// `AccumFog` then `normalize` over `settings` (module doc); `sun` is the
/// camera BSP's baked sun (direction, intensity).
pub fn halo4_fog_extras_blend(settings: &[(&Halo4FogExtras, f32)], sun: Option<([f32; 3], [f32; 3])>) -> Halo4FogExtrasBlend {
    let mut out = Halo4FogExtrasBlend::default();
    let total: f32 = settings.iter().map(|(_, w)| *w).sum();
    let (mut patchy_w, mut volume_w, mut shaft_w) = (0.0f32, 0.0f32, 0.0f32);
    for (d, w) in settings {
        let w = *w;
        let pw = w * d.patchy.sheet_density;
        patchy_w += pw;
        let p = &mut out.patchy;
        p.sheet_density += pw;
        for k in 0..3 {
            p.tint[k] += pw * d.patchy.tint[k];
            p.tint_inner[k] += pw * d.patchy.tint_inner[k];
            p.wind[k] += pw * d.patchy.wind[k];
        }
        p.full_intensity_height += pw * d.patchy.full_intensity_height;
        p.half_intensity_height += pw * d.patchy.half_intensity_height;
        p.reference_plane_height += pw * d.patchy.reference_plane_height;
        if d.volume.intensity > 0.0 {
            volume_w += w;
            for k in 0..3 {
                out.volume.color[k] += w * d.volume.color[k];
            }
            out.volume.intensity += w * d.volume.intensity;
        }
        if d.shaft.intensity > 0.0 {
            shaft_w += w;
            let s = &mut out.shaft;
            for k in 0..3 {
                s.tint[k] += w * d.shaft.tint[k];
            }
            s.intensity += w * d.shaft.intensity;
            s.decay += w * d.shaft.decay;
            s.maximum_screen_distance += w * d.shaft.maximum_screen_distance;
            s.sample_density += w * d.shaft.sample_density;
            s.minimum_caster_distance += w * d.shaft.minimum_caster_distance;
        }
        if d.fog_light_intensity > 0.0 {
            out.fog_light_weight += w;
            let r = (d.fog_light_angles[2] / 180.0).clamp(0.0, 1.0);
            let length = 1.0 - 0.9 * (r * std::f32::consts::PI).cos();
            match (d.fog_light_from_floating_shadow, sun) {
                (true, Some((dir, intensity))) => {
                    for k in 0..3 {
                        out.fog_light_direction[k] -= w * length * dir[k];
                        out.fog_light_colour[k] += w * d.fog_light_intensity * intensity[k];
                    }
                    out.fog_light_sun_weight += w * d.fog_light_intensity;
                }
                _ => {
                    let (p, y) = (d.fog_light_angles[0].to_radians(), d.fog_light_angles[1].to_radians());
                    let u = [p.cos() * y.cos(), p.cos() * y.sin(), p.sin()];
                    for k in 0..3 {
                        out.fog_light_direction[k] += w * length * u[k];
                        out.fog_light_colour[k] += w * d.fog_light_tint[k];
                    }
                }
            }
        }
    }
    let inv_total = 1.0 / total.max(1e-4);
    let inv_patchy = 1.0 / patchy_w.max(1e-4);
    let p = &mut out.patchy;
    p.sheet_density *= inv_total;
    p.tint = p.tint.map(|c| c * inv_patchy);
    p.tint_inner = p.tint_inner.map(|c| c * inv_patchy);
    p.wind = p.wind.map(|c| c * inv_patchy);
    p.full_intensity_height *= inv_patchy;
    p.half_intensity_height *= inv_patchy;
    p.reference_plane_height *= inv_patchy;
    p.intensity = 1.0;
    let inv_volume = 1.0 / volume_w.max(1e-4);
    out.volume.color = out.volume.color.map(|c| c * inv_volume);
    out.volume.intensity *= inv_volume;
    let inv_shaft = 1.0 / shaft_w.max(1e-4);
    let s = &mut out.shaft;
    s.tint = s.tint.map(|c| c * inv_shaft);
    s.intensity *= inv_shaft;
    s.decay *= inv_shaft;
    s.maximum_screen_distance *= inv_shaft;
    s.sample_density *= inv_shaft;
    s.minimum_caster_distance *= inv_shaft;
    let inv_fog_light = 1.0 / out.fog_light_weight.max(1e-4);
    out.fog_light_direction = out.fog_light_direction.map(|c| c * inv_fog_light);
    out.fog_light_colour = out.fog_light_colour.map(|c| c * inv_fog_light);
    out.fog_light_sun_weight *= inv_total;
    out
}

/// A level's patchy fog inputs: the globals and each H4-A setting's extras,
/// by H4-A's settings index.
#[derive(Debug, Clone, Default)]
pub struct Halo4PatchyFogLevel {
    pub globals: Option<Halo4AtmosphereGlobals>,
    pub extras: Vec<Halo4FogExtras>,
    pub warnings: Vec<String>,
}

impl Halo4PatchyFogLevel {
    /// One view's blended extras: H4-A's weights for the camera `cluster`'s
    /// atmosphere index at `camera`, the camera BSP's `sun`.
    pub fn sample(&self, atmosphere: &Halo4Atmosphere, cluster: Option<u16>, camera: RealPoint3d, sun: Option<([f32; 3], [f32; 3])>) -> Halo4FogExtrasBlend {
        let weights = halo4_atmosphere_weights(atmosphere.globals.is_some(), atmosphere.palette.len(), &atmosphere.dumplings, cluster, camera);
        // Native AccumFog's wrapper adds to +100 before checking the tag.
        // A palette row without a fog tag contributes only to the total.
        let empty = Halo4FogExtras::default();
        let settings: Vec<(&Halo4FogExtras, f32)> = weights
            .iter()
            .map(|(i, w)| {
                let setting = atmosphere.palette.get(usize::from(*i)).and_then(|(_, s)| *s).and_then(|s| self.extras.get(s));
                (setting.unwrap_or(&empty), *w)
            })
            .collect();
        halo4_fog_extras_blend(&settings, sun)
    }

    /// The patchy fog's parameters for `blend` (`render_patchy_fog`), `None`
    /// when it does not draw: no globals, no fog bitmap, or a blended density
    /// at most 0.001.
    pub fn parameters(&self, blend: &Halo4FogExtrasBlend) -> Option<Halo4PatchyParameters> {
        let g = self.globals.as_ref()?;
        g.fog_bitmap.as_ref()?;
        if blend.patchy.sheet_density <= 0.001 || g.distance_between_sheets <= 0.0 {
            return None;
        }
        let p = &blend.patchy;
        Some(Halo4PatchyParameters {
            sheets: SHEETS,
            inverse_repeat: 1.0 / g.texture_repeat_rate,
            distance_between_sheets: g.distance_between_sheets,
            depth_fade_factor: g.depth_fade_factor,
            density: p.sheet_density,
            tint: p.tint,
            tint_inner: p.tint_inner,
            half_height: p.half_intensity_height + p.reference_plane_height,
            full_height: p.full_intensity_height + p.reference_plane_height,
            wind: p.wind,
            wind_strength: g.wind_strength.as_deref().and_then(|b| TagFunction::parse(b).ok()),
        })
    }
}

/// The scenario's `atmosphere globals` and every setting's extras, each
/// `fogg` read again (H4-A keeps neither).
pub fn halo4_patchy_fog_load(p: &BackendTags, atmosphere: &Halo4Atmosphere) -> Halo4PatchyFogLevel {
    let mut out = Halo4PatchyFogLevel::default();
    if let Some(r) = &atmosphere.globals {
        match p.read_reference_shared(r) {
            Ok(t) => out.globals = Some(halo4_atmosphere_globals_read(t.root())),
            Err(e) => out.warnings.push(format!("atmosphere globals {}: {e}", r.path)),
        }
    }
    for (r, _) in &atmosphere.settings {
        match p.read_reference_shared(r) {
            Ok(t) => out.extras.push(halo4_fog_extras_read(t.root())),
            Err(e) => {
                out.warnings.push(format!("atmosphere {}: {e}", r.path));
                out.extras.push(Halo4FogExtras::default());
            }
        }
    }
    out
}

/// `s_patchy_fog_parameters` as `render_patchy_fog` fills it.
#[derive(Debug, Clone)]
pub struct Halo4PatchyParameters {
    pub sheets: usize,
    /// `1 / atgf.texture repeat rate`.
    pub inverse_repeat: f32,
    pub distance_between_sheets: f32,
    pub depth_fade_factor: f32,
    pub density: f32,
    pub tint: [f32; 3],
    pub tint_inner: [f32; 3],
    /// `half intensity height + reference plane` (\[13\]).
    pub half_height: f32,
    /// `full intensity height + reference plane` (\[14\]).
    pub full_height: f32,
    pub wind: [f32; 3],
    pub wind_strength: Option<TagFunction>,
}

/// What `evaluate_shader_constants` reads of the camera and projection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo4PatchyView {
    pub eye: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    /// The camera's `z_near`.
    pub near: f32,
    /// The projection's x and y scales (`P00`, `P11`) and off-centre terms
    /// (`P20`, `P21`).
    pub scale: [f32; 2],
    pub off_centre: [f32; 2],
    /// `k_ps_inverse_z_transform`: stored depth `d` to `(_, 1/distance)` as
    /// `(x·d + z, y·d + w)` (the shader takes `1 / (y·d + w)`).
    pub inverse_z: [f32; 4],
    /// Window and screen pixels (x0, y0, x1, y1).
    pub window: [i32; 4],
}

/// The shader's `PatchyFogPS` buffer, in order (X `0x82A408D8` sets
/// registers 32–51, 80–101).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Halo4PatchyFogConstants {
    pub inverse_z_transform: [f32; 4],
    pub texcoord_basis: [f32; 4],
    pub attenuation_data: [f32; 4],
    pub eye_position: [f32; 4],
    pub window_pixel_bounds: [f32; 4],
    pub tint_color: [f32; 4],
    pub tint_color2: [f32; 4],
    pub optical_depth_scale: [f32; 4],
    pub sheet_fade_factors: [[f32; 4]; 2],
    pub sheet_depths: [[f32; 4]; 2],
    pub tex_coord_transform: [[f32; 4]; 8],
    pub texcoord_offsets: [[f32; 4]; 4],
    pub texcoord_x_scale: [[f32; 4]; 4],
    pub texcoord_y_scale: [[f32; 4]; 4],
    pub height_fade_scales: [[f32; 4]; 2],
    pub height_fade_offset: [[f32; 4]; 2],
    pub depth_fade_scales: [[f32; 4]; 2],
    pub depth_fade_offset: [[f32; 4]; 2],
    pub sheet_fade: [[f32; 4]; 2],
}

/// `c_patchy_fog::get_patchy_fog_sheet_offset` (X `0x83B53FB8`).
pub fn sheet_offset(attribute: u32) -> [f32; 2] {
    let index = attribute.wrapping_mul(77) % FOG_SHEET_TYPES;
    [(index % FOG_SHEET_OFFSET_STEPS) as f32 * 0.1, (index / FOG_SHEET_OFFSET_STEPS) as f32 * 0.1]
}

/// `find_euler_angles` (X `0x82978F70`): the basis forward, `left = up ×
/// forward`, up as rows, to a quaternion, to Halo's angles
/// (`quaternion_to_euler_angles`). A zero basis (the first view after a
/// clear) is not special: it reads as a half turn about forward.
pub fn find_euler_angles(forward: [f32; 3], up: [f32; 3]) -> [f32; 3] {
    let left = cross(up, forward);
    let [i, j, k, w] = matrix3x3_rotation_to_quaternion([forward, left, up]);
    let angles = quaternion_to_euler_angles(RealQuaternion { i, j, k, w });
    [angles.yaw, angles.pitch, angles.roll]
}

/// `c_patchy_fog` (Ares `render_patchy_fog.h`, 852 bytes).
#[derive(Debug, Clone, PartialEq)]
pub struct Halo4PatchyFogState {
    pub last_eye: [f32; 3],
    pub last_forward: [f32; 3],
    pub last_up: [f32; 3],
    pub roll: f32,
    pub closest_fog_z: f32,
    pub distance_to_first_sheet: f32,
    pub starting_sheet_attribute: i32,
    pub lateral: [f32; 100],
    pub vertical: [f32; 100],
}

impl Default for Halo4PatchyFogState {
    /// `c_patchy_fog::clear` (X `0x83B53EC0`).
    fn default() -> Self {
        Self {
            last_eye: [0.0; 3],
            last_forward: [0.0; 3],
            last_up: [0.0; 3],
            roll: 0.0,
            closest_fog_z: 0.0,
            distance_to_first_sheet: 0.0,
            starting_sheet_attribute: 0,
            lateral: [0.0; 100],
            vertical: [0.0; 100],
        }
    }
}

impl Halo4PatchyFogState {
    /// `get_relative_movement` (X `0x82978E80`, read): the turn since the
    /// last view in its basis, and the eye's motion. Halo 4 negates the
    /// angles' `[1]` (Halo 3 does not): `[0]` the yaw, `[1]` the turn up
    /// (`asin(−f.z)` of the relative forward), `[2]` the roll.
    pub fn relative_movement(&self, eye: [f32; 3], forward: [f32; 3], up: [f32; 3]) -> ([f32; 3], [f32; 3]) {
        let last_left = cross(self.last_up, self.last_forward);
        let rf = [dot(self.last_forward, forward), dot(last_left, forward), dot(self.last_up, forward)];
        let ru = [dot(self.last_forward, up), dot(last_left, up), dot(self.last_up, up)];
        let movement = [eye[0] - self.last_eye[0], eye[1] - self.last_eye[1], eye[2] - self.last_eye[2]];
        let mut angles = find_euler_angles(rf, ru);
        angles[1] = -angles[1];
        (movement, angles)
    }

    /// `evaluate_shader_constants` (X `0x82B335C8`, module doc): advances
    /// the state by this view and `dt` seconds of wind; `None` where the
    /// fog is attenuated away below the camera (`exp(−a·max(eye.z − 8·spacing
    /// − full, 0)) < 1e−4`), the state then unchanged but its scroll.
    pub fn evaluate(&mut self, p: &Halo4PatchyParameters, view: &Halo4PatchyView, dt: f32) -> Option<Halo4PatchyFogConstants> {
        let dist = p.distance_between_sheets;
        let n = p.sheets.min(SHEETS);
        let (movement, delta) = self.relative_movement(view.eye, view.forward, view.up);
        let d_theta = -delta[0] * YAW_SCALE;
        let d_phi = -delta[1] * PITCH_SCALE;
        self.roll -= delta[2];
        let half_fov_x = (1.0 / view.scale[0]).atan();
        let half_fov_y = (1.0 / view.scale[1]).atan();
        let wind_movement = p.wind.map(|c| c * -dt);
        let net = [wind_movement[0] + movement[0], wind_movement[1] + movement[1], wind_movement[2] + movement[2]];
        let right = cross(view.forward, view.up);
        let forward_motion = dot(net, view.forward) * FORWARD_SCALE;
        let camera_up = dot(movement, view.up) * UP_SCALE;
        let wind_up = dot(wind_movement, view.up) * UP_SCALE;
        let camera_right = dot(movement, right) * RIGHT_SCALE;
        let wind_right = dot(wind_movement, right) * RIGHT_SCALE;
        self.distance_to_first_sheet -= forward_motion;
        let total_depth = dist * n as f32;
        let near = view.near;
        step_first_sheet(&mut self.distance_to_first_sheet, &mut self.starting_sheet_attribute, near, dist);
        let first = if self.closest_fog_z > self.distance_to_first_sheet { ((self.closest_fog_z - self.distance_to_first_sheet) / dist).ceil() as i32 } else { 0 };
        let fade_z = near.max(self.closest_fog_z);
        let nearest = ((self.distance_to_first_sheet + first as f32 * dist - fade_z) / dist).min(1.0);
        let farthest = 1.0 - nearest;
        let mut c = Halo4PatchyFogConstants { inverse_z_transform: view.inverse_z, ..Halo4PatchyFogConstants::default() };
        let basis = [self.roll.cos(), self.roll.sin(), -self.roll.sin(), self.roll.cos()];
        c.texcoord_basis = basis;
        let attenuation = if p.half_height == p.full_height { 10000.0 } else { std::f32::consts::LN_2 / (p.half_height - p.full_height) };
        let lowest = view.eye[2] - dist * n as f32;
        if (-attenuation * (lowest - p.full_height).max(0.0)).exp() < 1e-4 {
            return None;
        }
        c.attenuation_data = [p.full_height, attenuation, p.depth_fade_factor, dist];
        c.eye_position = [view.eye[0], view.eye[1], view.eye[2], 1.0];
        let [x0, y0, x1, y1] = view.window.map(|v| v as f32);
        let (sx, sy) = (x1.max(1.0), y1.max(1.0));
        c.window_pixel_bounds = [(x0 + x1 + 1.0) * 0.5 / sx, (y0 + y1 + 1.0) * 0.5 / sy, (x1 - x0) * 0.5 / sx, (y1 - y0) * -0.5 / sy];
        c.tint_color = [p.tint[0], p.tint[1], p.tint[2], 0.0];
        c.tint_color2 = [p.tint_inner[0], p.tint_inner[1], p.tint_inner[2], 1.0];
        c.sheet_fade_factors = if n == 8 {
            [[nearest, 1.0, 1.0, 1.0].map(|v| v * p.density), [1.0, 1.0, 1.0, farthest].map(|v| v * p.density)]
        } else {
            [[nearest, 1.0, 1.0, farthest].map(|v| v * p.density), [0.0; 4]]
        };
        for k in 0..8 {
            c.sheet_depths[k / 4][k % 4] = self.distance_to_first_sheet + k as f32 * dist;
        }
        let k_repeat = (1.0 / p.inverse_repeat) / std::f32::consts::TAU;
        for j in 0..n {
            let sheet = first + j as i32;
            let attribute = sheet_attribute(self.starting_sheet_attribute, sheet as u32);
            let offset = sheet_offset(attribute);
            let sheet_distance = self.distance_to_first_sheet + sheet as f32 * dist;
            let scale = sheet_distance / dist;
            let strength = p.wind_strength.as_ref().map_or(0.0, |f| f.evaluate(sheet_distance / total_depth, 0.0));
            let rightward = camera_right + wind_right * strength;
            let upward = camera_up + wind_up * strength;
            let a = attribute as usize;
            self.lateral[a] += rightward / dist * basis[0] + upward / dist * basis[2];
            self.vertical[a] += rightward / dist * basis[1] + upward / dist * basis[3];
            self.lateral[a] += d_theta * scale * basis[0] + d_phi * scale * basis[2];
            self.vertical[a] += d_theta * scale * basis[1] + d_phi * scale * basis[3];
            let centre = [k_repeat * self.lateral[a], k_repeat * self.vertical[a]];
            let half = [k_repeat * half_fov_x * scale, k_repeat * half_fov_y * scale];
            let off = [
                view.off_centre[0] * basis[0] * half[0] + view.off_centre[1] * basis[2] * half[1],
                view.off_centre[0] * basis[1] * half[0] + view.off_centre[1] * basis[3] * half[1],
            ];
            c.tex_coord_transform[j] = [off[0] + centre[0] + offset[0], off[1] + centre[1] + offset[1], half[0], half[1]];
        }
        for k in 0..8 {
            let t = c.tex_coord_transform[k];
            let (row, at) = (k / 2, (k & 1) * 2);
            c.texcoord_offsets[row][at] = t[0];
            c.texcoord_offsets[row][at + 1] = t[1];
            c.texcoord_x_scale[row][at] = t[2] * basis[0];
            c.texcoord_x_scale[row][at + 1] = t[2] * basis[1];
            c.texcoord_y_scale[row][at] = t[3] * basis[2];
            c.texcoord_y_scale[row][at + 1] = t[3] * basis[3];
        }
        let span = p.half_height - p.full_height;
        let s = if span.abs() <= 1e-4 { 0.0 } else { -(0.5f32.sqrt().sqrt()) / span };
        let o = 1.0 - s * p.full_height;
        for m in 0..8 {
            let depth = self.distance_to_first_sheet + m as f32 * dist;
            c.height_fade_scales[m / 4][m % 4] = s * depth;
            c.height_fade_offset[m / 4][m % 4] = s * view.eye[2] + o;
            c.depth_fade_scales[m / 4][m % 4] = p.depth_fade_factor;
            c.depth_fade_offset[m / 4][m % 4] = -depth * p.depth_fade_factor;
            c.sheet_fade[m / 4][m % 4] = match m {
                0 => nearest,
                7 => farthest,
                _ => 1.0,
            };
        }
        c.optical_depth_scale = [-p.density, 1.0, 1.0 / view.scale[0], 1.0 / view.scale[1]];
        self.last_eye = view.eye;
        self.last_forward = view.forward;
        self.last_up = view.up;
        Some(c)
    }
}

// A Halo 4 volume-fog part's distances and the camera's inside test
// (`render_instance_part`), from Baboon's next/games/halo4/volume_fog.

/// `ps_material_generic_parameters[0]` for a part: `(max(0, d − r), d,
/// d − r)`, `d` the eye's distance to the sphere's centre.
pub fn part_distances(eye: [f32; 3], sphere: &blam_tags::math::real_math::BoundingSphere) -> [f32; 4] {
    let d = distance(eye, sphere.center);
    [(d - sphere.radius).max(0.0), d, d - sphere.radius, 0.0]
}

/// The queue's flag 2: inside the sphere grown by the near and within the
/// near of the box (`render_instance_part`, `sub_1400B3630`).
pub fn camera_inside(eye: [f32; 3], near: f32, sphere: &blam_tags::math::real_math::BoundingSphere, bounds: &blam_tags::math::real_math::Aabb) -> bool {
    if distance(eye, sphere.center) > sphere.radius + near {
        return false;
    }
    let gap: f32 = (0..3)
        .map(|k| {
            let outside = if eye[k] > bounds.max[k] {
                eye[k] - bounds.max[k]
            } else if eye[k] < bounds.min[k] {
                bounds.min[k] - eye[k]
            } else {
                0.0
            };
            outside * outside
        })
        .sum();
    near * near >= gap
}


#[cfg(test)]
mod tests {
    use super::*;

    /// The game's sheet step (halo3.dll `0x18029D34E`, `ida_q_halo3_odst.md`):
    /// a retreat of one sheet from attribute 0 leaves −1, which the draw
    /// reads as attribute 95 (not 99: 2³² mod 100 is 96); whole sheets move
    /// at once; a distance within one spacing past near steps nothing (the
    /// control).
    #[test]
    fn the_sheet_step_keeps_the_games_signed_index() {
        let (mut distance, mut start) = (6.0, 0);
        step_first_sheet(&mut distance, &mut start, 1.0, 4.0);
        assert_eq!((distance, start), (2.0, -1));
        assert_eq!(sheet_attribute(start, 0), 95);
        assert_eq!(sheet_attribute(start, 1), 0);
        let (mut distance, mut start) = (-7.5, 98);
        step_first_sheet(&mut distance, &mut start, 1.0, 4.0);
        assert_eq!((distance, start), (4.5, 1), "three sheets forward at once, wrapping");
        let (mut distance, mut start) = (3.0, 7);
        step_first_sheet(&mut distance, &mut start, 1.0, 4.0);
        assert_eq!((distance, start), (3.0, 7));
    }

    fn params() -> Halo4PatchyParameters {
        Halo4PatchyParameters {
            sheets: 8,
            inverse_repeat: 1.0 / 3.0,
            distance_between_sheets: 50.0,
            depth_fade_factor: 0.001,
            density: 8.0,
            tint: [0.9, 0.5, 0.1],
            tint_inner: [0.3, 0.0, 0.0],
            half_height: -25.0,
            full_height: -125.0,
            wind: [-15.0, 15.0, 0.0],
            wind_strength: None,
        }
    }

    fn view(eye: [f32; 3]) -> Halo4PatchyView {
        Halo4PatchyView {
            eye,
            forward: [1.0, 0.0, 0.0],
            up: [0.0, 0.0, 1.0],
            near: 0.05,
            scale: [0.75, 1.33],
            off_centre: [0.0; 2],
            inverse_z: [0.0, 20.0, -1.0, 0.0],
            window: [0, 0, 1280, 720],
        }
    }

    /// The sheet offsets walk the 10×10 grid by 77 (the control: index 1 is
    /// not index 0's place).
    #[test]
    fn sheet_offsets_follow_the_engine_grid() {
        assert_eq!(sheet_offset(0), [0.0, 0.0]);
        assert_eq!(sheet_offset(1), [0.7, 0.7]);
        assert_ne!(sheet_offset(1), sheet_offset(0));
        let wrapped = sheet_offset(u32::MAX - 2);
        assert!(wrapped.iter().all(|v| (0.0..1.0).contains(v)), "an unsigned wrap still lands on the grid");
    }

    /// The tag load: a cleared patchy flag zeroes the density, the tints
    /// carry the intensity, the shaft's decay is `1 − rate`. The control:
    /// with the flag the density stays.
    #[test]
    fn the_tag_load_fixes_the_extras() {
        let raw = Halo4FogExtras {
            patchy: Halo4PatchyFog { sheet_density: 8.0, tint: [0.5, 0.5, 0.5], intensity: 4.0, ..Halo4PatchyFog::default() },
            shaft: Halo4LightShaft { tint: [1.0, 1.0, 1.0], intensity: 2.0, decay: 0.25, ..Halo4LightShaft::default() },
            fog_light_tint: [1.0, 0.5, 0.0],
            fog_light_intensity: 3.0,
            ..Halo4FogExtras::default()
        };
        let mut off = raw;
        halo4_fog_extras_postprocess(&mut off, false, false);
        assert_eq!(off.patchy.sheet_density, 0.0);
        assert_eq!(off.patchy.tint, [2.0; 3]);
        assert_eq!(off.patchy.intensity, 1.0);
        assert_eq!((off.shaft.tint, off.shaft.intensity, off.shaft.decay), ([2.0; 3], 1.0, 0.75));
        assert_eq!((off.fog_light_intensity, off.fog_light_tint), (0.0, [0.0; 3]));
        let mut on = raw;
        halo4_fog_extras_postprocess(&mut on, true, true);
        assert_eq!(on.patchy.sheet_density, 8.0);
        assert_eq!(on.fog_light_tint, [3.0, 1.5, 0.0]);
    }

    /// Density is the weight average, the tints the density-weighted
    /// average; a setting with no shaft does not dilute the shaft (the
    /// control: weighting it in would halve the tint).
    #[test]
    fn the_blend_weighs_by_density() {
        let a = Halo4FogExtras {
            patchy: Halo4PatchyFog { sheet_density: 6.0, tint: [1.0, 0.0, 0.0], ..Halo4PatchyFog::default() },
            shaft: Halo4LightShaft { tint: [1.0; 3], intensity: 1.0, decay: 0.5, ..Halo4LightShaft::default() },
            ..Halo4FogExtras::default()
        };
        let b = Halo4FogExtras { patchy: Halo4PatchyFog { sheet_density: 2.0, tint: [0.0, 1.0, 0.0], ..Halo4PatchyFog::default() }, ..Halo4FogExtras::default() };
        let blend = halo4_fog_extras_blend(&[(&a, 0.5), (&b, 0.5)], None);
        assert!((blend.patchy.sheet_density - 4.0).abs() < 1e-5);
        assert!((blend.patchy.tint[0] - 0.75).abs() < 1e-5 && (blend.patchy.tint[1] - 0.25).abs() < 1e-5);
        assert_eq!(blend.shaft.tint, [1.0; 3]);
        assert_eq!(blend.fog_light_weight, 0.0);
    }

    #[test]
    fn shaft_fog_light_normalizes_each_weight_once() {
        use crate::sky_atm::light_shafts_halo4::{halo4_light_shaft_constants, halo4_light_shaft_source};

        let mut authored = Halo4FogExtras {
            fog_light_angles: [0.0, 90.0, 90.0],
            fog_light_tint: [0.0, 0.5, 0.0],
            fog_light_intensity: 2.0,
            shaft: Halo4LightShaft { tint: [0.5, 0.25, 0.125], intensity: 2.0, decay: 0.2, ..Halo4LightShaft::default() },
            ..Halo4FogExtras::default()
        };
        let mut baked = Halo4FogExtras {
            fog_light_angles: [0.0; 3],
            fog_light_tint: [1.0, 0.0, 0.0],
            fog_light_intensity: 4.0,
            fog_light_from_floating_shadow: true,
            ..authored
        };
        halo4_fog_extras_postprocess(&mut authored, false, true);
        halo4_fog_extras_postprocess(&mut baked, false, true);
        let sun = ([-1.0, 0.0, 0.0], [2.0, 1.0, 0.5]);
        let empty = Halo4FogExtras::default();
        let blend = halo4_fog_extras_blend(&[(&authored, 0.25), (&baked, 0.125), (&empty, 1.125)], Some(sun));
        let assert_close = |actual: [f32; 3], expected: [f32; 3]| {
            assert!(actual.iter().zip(expected).all(|(a, b)| (*a - b).abs() < 1e-6), "{actual:?} vs {expected:?}");
        };
        // The weighted direction sum is (0.0125, 0.25, 0); intensity
        // does not enter it. The weighted RGB sum is (1, 0.75, 0.25).
        assert_eq!(blend.fog_light_weight, 0.375);
        assert_close(blend.fog_light_direction, [1.0 / 30.0, 2.0 / 3.0, 0.0]);
        assert_close(blend.fog_light_colour, [8.0 / 3.0, 2.0, 2.0 / 3.0]);
        assert_eq!(blend.fog_light_sun_weight, 0.5 / 1.5);
        let source = halo4_light_shaft_source(&blend, &[sun]).expect("mixed fog light");
        let norm = 401.0_f32.sqrt();
        assert_close(source.direction, [1.0 / norm, 20.0 / norm, 0.0]);
        assert_close(source.colour, [8.0, 3.0, 0.5]);
        let constants = halo4_light_shaft_constants(&source, &blend.shaft, [0.0, 1.0, 0.0], Some([0.25, 0.5])).unwrap();
        assert_close(constants.screen_sun_col[..3].try_into().unwrap(), [8.0, 3.0, 0.5].map(|c| c * (20.0 / norm)));
        assert_eq!(constants.screen_maximum_range, [25.0, 25.0, 0.0, 0.0]);

        let without_baked_sun = halo4_fog_extras_blend(&[(&baked, 1.0)], None);
        assert_close(without_baked_sun.fog_light_direction, [0.1, 0.0, 0.0]);
        assert_close(without_baked_sun.fog_light_colour, [4.0, 0.0, 0.0]);
        assert_eq!(without_baked_sun.fog_light_sun_weight, 0.0);
        assert_eq!(halo4_light_shaft_source(&without_baked_sun, &[sun]).unwrap().colour, [1.0, 0.5, 0.25]);
    }

    #[test]
    fn shaft_fog_light_magnitude_controls_admission_after_blending() {
        use crate::sky_atm::light_shafts_halo4::halo4_light_shaft_source;

        let fog = Halo4FogExtras {
            fog_light_intensity: 1.0,
            shaft: Halo4LightShaft { tint: [1.0; 3], intensity: 1.0, decay: 0.8, ..Halo4LightShaft::default() },
            ..Halo4FogExtras::default()
        };
        let no_light = Halo4FogExtras { fog_light_intensity: 0.0, ..fog };
        let sample = |weight| halo4_fog_extras_blend(&[(&fog, weight), (&no_light, 1.0 - weight)], None);
        let partial = sample(0.0005);
        assert!((partial.fog_light_direction[0] - 0.1).abs() < 1e-6);
        let direction = halo4_light_shaft_source(&partial, &[]).unwrap().direction;
        assert!((direction[0] - 1.0).abs() < 1e-6 && direction[1..] == [0.0; 2]);
        let tiny = sample(0.000001);
        assert!((tiny.fog_light_direction[0] - 0.001).abs() < 1e-6);
        assert!(halo4_light_shaft_source(&tiny, &[]).is_none(), "below the squared-length gate even after dividing by the floor");
        let opposite = Halo4FogExtras { fog_light_angles: [0.0, 180.0, 0.0], ..fog };
        let cancelled = halo4_fog_extras_blend(&[(&fog, 0.5), (&opposite, 0.5)], None);
        assert!(halo4_light_shaft_source(&cancelled, &[]).is_none());

        for empty in [sample(0.0), halo4_fog_extras_blend(&[], None)] {
            assert_eq!(empty.fog_light_weight, 0.0);
            assert_eq!(empty.fog_light_direction, [0.0; 3]);
            assert_eq!(empty.fog_light_colour, [0.0; 3]);
            assert_eq!(empty.fog_light_sun_weight, 0.0);
            assert!(halo4_light_shaft_source(&empty, &[]).is_none());
        }
    }

    #[test]
    fn an_empty_atmosphere_row_counts_in_the_floating_shadow_denominator() {
        use crate::sky_atm::atmosphere_fog_reach::AtmosphereDumpling;

        let square = |r: f32| [(-r, -r), (r, -r), (r, r), (-r, r)].map(|(x, y)| RealPoint3d { x, y, z: 0.0 }).to_vec();
        let atmosphere = Halo4Atmosphere {
            globals: Some(TagReference::default()),
            palette: vec![(None, None), (None, Some(0))],
            dumplings: vec![AtmosphereDumpling {
                inner: square(2.0), outer: square(4.0), atmosphere: Some(1), trivial_cull_radius_squared: 16.0,
                ..AtmosphereDumpling::default()
            }],
            ..Halo4Atmosphere::default()
        };
        let level = Halo4PatchyFogLevel {
            extras: vec![Halo4FogExtras { fog_light_intensity: 1.0, fog_light_from_floating_shadow: true, ..Halo4FogExtras::default() }],
            ..Halo4PatchyFogLevel::default()
        };
        let sun = ([-1.0, 0.0, 0.0], [2.0, 1.0, 0.5]);
        let blend = level.sample(&atmosphere, None, RealPoint3d { x: 3.0, y: 0.0, z: 0.0 }, Some(sun));
        assert_eq!(blend.fog_light_weight, 0.5);
        assert_eq!(blend.fog_light_colour, sun.1);
        assert_eq!(blend.fog_light_sun_weight, 0.5);
    }

    #[test]
    fn redoubt_and_forge_ravine_fog_lights_keep_their_authored_and_baked_weights() {
        use crate::tag_files::test_kits::{kit_loader, kit_root, kit_source_at};
        use blam_tags::game::GameId;

        let game = GameId::Halo4;
        let Some(root) = kit_root(game) else {
            eprintln!("Redoubt/Forge Ravine fog fixture skipped (no Halo 4 kit)");
            return;
        };
        let source = kit_source_at(&root, game);
        let reader = kit_loader(&source);
        let load = |path| {
            let tag = reader.load(path, "atmosphere_fog", *b"fogg").expect("installed fog tag");
            halo4_fog_extras_read(tag.root())
        };
        let redoubt = load(r"levels\multi\ca_redoubt\post_fx\ca_redoubt_fog");
        let forge_ravine = load(r"levels\multi\ca_forge_ravine\post_fx\ca_forge_ravine_fog");
        assert!(!redoubt.fog_light_from_floating_shadow);
        assert!(forge_ravine.fog_light_from_floating_shadow);
        assert_eq!((redoubt.fog_light_intensity, forge_ravine.fog_light_intensity), (2.0, 0.1));
        assert_eq!(redoubt.fog_light_tint, [2.0; 3]);
        // Take two real authored settings, with controlled weights and a
        // known camera-BSP sun. These levels don't share an atmosphere.
        let empty = Halo4FogExtras::default();
        let sun = ([-1.0, 0.0, 0.0], [2.0, 3.0, 4.0]);
        let blend = halo4_fog_extras_blend(&[(&redoubt, 0.25), (&forge_ravine, 0.25), (&empty, 0.5)], Some(sun));
        assert_eq!(blend.fog_light_weight, 0.5);
        assert_eq!(blend.fog_light_sun_weight, 0.025);
        for (value, expected) in blend.fog_light_colour.into_iter().zip([1.1, 1.15, 1.2]) {
            assert!((value - expected).abs() < 1e-6, "{value} vs {expected}");
        }
    }

    /// A first view puts the first sheet past the near plane within one
    /// spacing; a still second view changes no constant (no motion, no
    /// wind at dt 0), while wind over a second scrolls the sheets (the
    /// control).
    #[test]
    fn a_still_view_holds_its_sheets_and_wind_scrolls_them() {
        let p = params();
        let mut state = Halo4PatchyFogState::default();
        let v = view([10.0, 20.0, 5.0]);
        let first = state.evaluate(&p, &v, 0.0).expect("the fog draws");
        assert!(state.distance_to_first_sheet >= v.near && state.distance_to_first_sheet <= v.near + p.distance_between_sheets);
        assert_eq!(first.sheet_depths[0][0], state.distance_to_first_sheet);
        assert_eq!(first.optical_depth_scale[0], -8.0);
        let again = state.evaluate(&p, &v, 0.0).expect("the fog draws");
        assert_eq!(again, first, "a still view keeps its constants");
        let mut windy = state.clone();
        let scrolled = windy.evaluate(&p, &v, 1.0).expect("the fog draws");
        assert_ne!(scrolled.tex_coord_transform, first.tex_coord_transform, "the wind scrolls the sheets");
    }

    /// The fog is attenuated away well above its full-intensity height
    /// (the control: at that height it draws).
    #[test]
    fn far_above_the_fog_nothing_draws() {
        let p = params();
        assert!(Halo4PatchyFogState::default().evaluate(&p, &view([0.0, 0.0, 10_000.0]), 0.0).is_none());
        assert!(Halo4PatchyFogState::default().evaluate(&p, &view([0.0, 0.0, -125.0]), 0.0).is_some());
    }

    /// The 360's angle order: a turn about z is `[0]` alone, a turn up `[1]`
    /// alone (`asin(f.z)` before `get_relative_movement` negates it), a roll
    /// about forward `[2]` alone; a zero basis reads a half turn about
    /// forward (the engine's quaternion of a zero matrix).
    #[test]
    fn the_angles_follow_the_engine_order() {
        let a = 0.3f32;
        let [yaw, up, roll] = find_euler_angles([a.cos(), a.sin(), 0.0], [0.0, 0.0, 1.0]);
        assert!((yaw - a).abs() < 1e-5 && up.abs() < 1e-5 && roll.abs() < 1e-5, "{yaw} {up} {roll}");
        let [yaw, up, roll] = find_euler_angles([a.cos(), 0.0, a.sin()], [-a.sin(), 0.0, a.cos()]);
        assert!(yaw.abs() < 1e-5 && (up - a).abs() < 1e-5 && roll.abs() < 1e-5, "{yaw} {up} {roll}");
        let [yaw, up, roll] = find_euler_angles([1.0, 0.0, 0.0], [0.0, -a.sin(), a.cos()]);
        assert!(yaw.abs() < 1e-5 && up.abs() < 1e-5 && (roll.abs() - a).abs() < 1e-5, "{yaw} {up} {roll}");
        let zero = find_euler_angles([0.0; 3], [0.0; 3]);
        assert!(zero[0] == 0.0 && zero[1] == 0.0 && (zero[2] - std::f32::consts::PI).abs() < 1e-6, "{zero:?}");
    }

    fn turned(yaw: f32, pitch: f32, roll: f32) -> Halo4PatchyView {
        let (sy, cy) = yaw.sin_cos();
        let (sp, cp) = pitch.sin_cos();
        let forward = [cy * cp, sy * cp, sp];
        let up0 = [-cy * sp, -sy * sp, cp];
        let left0 = cross(up0, forward);
        let (sr, cr) = roll.sin_cos();
        let up = [0, 1, 2].map(|k| up0[k] * cr + left0[k] * sr);
        Halo4PatchyView { forward, up, ..view([0.0, 0.0, 0.0]) }
    }

    /// The user's report (ca_gore_valley, the sheets "rotating like crazy"
    /// as the camera looks up at the sky): turning up or sideways scrolls
    /// the sheets and leaves their texture basis (the roll) as it was; only
    /// a roll about forward turns it, by the roll. A sideways turn moves the
    /// texture `0.87 · turn / half fov` half-widths, the up turn `0.94 · turn
    /// / half fov` half-heights. The controls: the roll turns the basis (so
    /// the basis can move), and Halo 3's order (`[2]` the turn up) would have
    /// turned it by the pitch.
    #[test]
    fn turning_up_or_sideways_keeps_the_texture_basis() {
        let p = params();
        let mut state = Halo4PatchyFogState::default();
        let start = state.evaluate(&p, &turned(0.0, 0.0, 0.0), 0.0).expect("the fog draws");
        let half_fov = [(1.0 / 0.75f32).atan(), (1.0 / 1.33f32).atan()];
        let turn = 0.2f32;
        // Sideways.
        let mut s = state.clone();
        let yawed = s.evaluate(&p, &turned(turn, 0.0, 0.0), 0.0).expect("the fog draws");
        assert_eq!(yawed.texcoord_basis, start.texcoord_basis, "a sideways turn keeps the basis");
        // Pitch up, alone and after a yaw.
        let mut s = state.clone();
        let pitched = s.evaluate(&p, &turned(0.0, turn, 0.0), 0.0).expect("the fog draws");
        assert!((0..4).all(|k| (pitched.texcoord_basis[k] - start.texcoord_basis[k]).abs() < 1e-5), "a turn up keeps the basis: {:?} vs {:?}", pitched.texcoord_basis, start.texcoord_basis);
        let (_, delta) = state.relative_movement([0.0; 3], turned(0.0, turn, 0.0).forward, turned(0.0, turn, 0.0).up);
        assert!(delta[2].abs() < 1e-5 && (delta[1] + turn).abs() < 1e-5, "Halo 3's order would roll by the pitch: {delta:?}");
        // The texture moves by the turn, per sheet in its own half extents.
        for j in 0..SHEETS {
            let (a, b, c) = (start.tex_coord_transform[j], yawed.tex_coord_transform[j], pitched.tex_coord_transform[j]);
            let side = (b[0] - a[0]) * start.texcoord_basis[0] + (b[1] - a[1]) * start.texcoord_basis[1];
            let up = (c[0] - a[0]) * start.texcoord_basis[2] + (c[1] - a[1]) * start.texcoord_basis[3];
            assert!((side.abs() / a[2] - YAW_SCALE * turn / half_fov[0]).abs() < 1e-3, "sheet {j}: sideways {side} of {}", a[2]);
            assert!((up.abs() / a[3] - PITCH_SCALE * turn / half_fov[1]).abs() < 1e-3, "sheet {j}: up {up} of {}", a[3]);
        }
        // The control: a roll turns the basis by the roll.
        let mut s = state.clone();
        let rolled = s.evaluate(&p, &turned(0.0, 0.0, turn), 0.0).expect("the fog draws");
        let angle = |b: [f32; 4]| b[1].atan2(b[0]);
        let d = (angle(rolled.texcoord_basis) - angle(start.texcoord_basis)).rem_euclid(std::f32::consts::TAU);
        assert!((d - turn).abs() < 1e-4 || (d - (std::f32::consts::TAU - turn)).abs() < 1e-4, "the roll turns the basis by {d}");
    }

    /// The part constants are `(max(0, d − r), d, d − r)`; inside the
    /// sphere the first is 0 (the control: outside it is the gap).
    #[test]
    fn part_distances_follow_render_instance_part() {
        let sphere = blam_tags::math::real_math::BoundingSphere { center: [10.0, 0.0, 0.0], radius: 4.0 };
        assert_eq!(part_distances([0.0; 3], &sphere), [6.0, 10.0, 6.0, 0.0]);
        assert_eq!(part_distances([9.0, 0.0, 0.0], &sphere), [0.0, 1.0, -3.0, 0.0]);
    }

    /// Inside: within radius + near of the centre and the near of the box;
    /// the controls: past the sphere, and inside the sphere but off the box.
    #[test]
    fn the_camera_is_inside_by_sphere_and_box() {
        let sphere = blam_tags::math::real_math::BoundingSphere { center: [0.0; 3], radius: 5.0 };
        let bounds = blam_tags::math::real_math::Aabb { min: [-1.0, -1.0, -1.0], max: [1.0, 1.0, 1.0] };
        assert!(camera_inside([0.5, 0.0, 0.0], 0.1, &sphere, &bounds));
        assert!(camera_inside([1.05, 0.0, 0.0], 0.1, &sphere, &bounds), "within the near of the box");
        assert!(!camera_inside([6.0, 0.0, 0.0], 0.1, &sphere, &bounds), "past the sphere");
        assert!(!camera_inside([3.0, 0.0, 0.0], 0.1, &sphere, &bounds), "in the sphere, off the box");
    }
}
