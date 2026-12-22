//! Halo 4's atmosphere fog (`atmosphere_fog`, `fogg`): the sky, ground and
//! ceiling layers and the fog light, their tag-load fix-ups (M `0x140886870`,
//! `0x1408875A0`; Sapien `0x140C088E0`), the blend (`AccumFog`, X `0x829721D8`,
//! M `0x14090ABD0`) and the screen fog constants (`submit_default_atmosphere`
//! M `0x140890BB0`, `calculate_screen_fog_LUT_constants` M `0x14090B4C0`, fog
//! light M `0x140886F70`). Halo 2 Anniversary's are the same.
//!
//! Which settings a view takes, and how much of each, is
//! [`setting_weights`](super::atmosphere::setting_weights)'s to say; the volumes
//! are Reach's ([`Dumpling`]). The tag's patchy fog, volume fog and light shafts
//! are in [`patchy_fog_halo4`](super::patchy_fog_halo4).

// Terms are indexed as the engine's loops index them.
#![allow(clippy::needless_range_loop)]

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, PoisonError};

use blam_tags::{TagFunction, TagStruct};

use super::atmosphere_fog_reach::{Dumpling, dumplings_load};
use super::patchy_fog::tag_reference;
use super::patchy_fog_halo4::{Halo4FogExtras, halo4_fog_extras_read};
use crate::scenario::scenario_zone_state::Level;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};
use crate::tag_files::{TagLoadError, Tags};
use blam_tags_definitions::runtime::TagReference;

/// One fog layer (`solo_fog_parameters_struct_definition`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Halo4SoloFog {
    pub base_height: f32,
    pub fog_height: f32,
    pub thickness: f32,
    pub falloff_end: f32,
    /// × `fog color intensity` after the postprocess.
    pub color: [f32; 3],
    pub color_intensity: f32,
    /// The `Function` block holds a function: the layer fades by the function
    /// tables.
    pub has_function: bool,
}

/// `fog light`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Halo4FogLight {
    pub pitch: f32,
    pub yaw: f32,
    pub angular_radius: f32,
    pub tint: [f32; 3],
    pub intensity: f32,
    pub angular_falloff_steepness: f32,
    pub distance_falloff_steepness: f32,
    pub nearby_cutoff_percentage: f32,
}

/// `atmosphere_flags`, by option name.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Halo4AtmosphereFlags {
    pub sky: bool,
    pub ground: bool,
    pub ceiling: bool,
    pub fog_light: bool,
    pub patchy: bool,
    pub sky_height_camera_relative: bool,
    pub ground_height_camera_relative: bool,
    pub fog_light_from_floating_shadow: bool,
    pub fog_light_only_for_shafts: bool,
}

/// The screen fog of one `atmosphere_fog` tag. The default gives no fog, and
/// thins the others by its weight.
#[derive(Debug, Clone, Default)]
pub struct Halo4AtmosphereFog {
    pub flags: Halo4AtmosphereFlags,
    pub distance_bias: f32,
    pub sky: Halo4SoloFog,
    pub ground: Halo4SoloFog,
    pub ceiling: Halo4SoloFog,
    pub fog_light: Halo4FogLight,
    pub weather_effect: Option<TagReference>,
    /// The sky and ground layers' `Function` (element 0's `mapping`), when the
    /// block holds one; swapped with their layers.
    pub sky_function: Option<TagFunction>,
    pub ground_function: Option<TagFunction>,
}

/// The screen and extra passes use the same finished tag.
pub(super) struct Halo4FogTag {
    screen: Halo4AtmosphereFog,
    pub(super) extras: Halo4FogExtras,
}

impl RuntimeTag for Halo4FogTag {
    type Params = ();
    const LAYER: u8 = layer::LEAF;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let mut screen = halo4_atmosphere_fog_read(tag.root());
        halo4_atmosphere_fog_postprocess(&mut screen);
        Ok(Self { screen, extras: halo4_fog_extras_read(tag.root()) })
    }

    fn heap_bytes(&self) -> usize {
        let functions: usize = [&self.screen.sky_function, &self.screen.ground_function].into_iter().flatten()
            .map(|function| function.to_bytes().len()).sum();
        functions + self.screen.weather_effect.as_ref().map_or(0, |tag| tag.path.capacity())
    }
}

fn read_solo(fog: &TagStruct<'_>, name: &str) -> Halo4SoloFog {
    let Some(s) = fog.field(name).and_then(|f| f.as_struct()) else { return Halo4SoloFog::default() };
    Halo4SoloFog {
        base_height: s.real("base height"),
        fog_height: s.real("fog height"),
        thickness: s.real("fog thickness"),
        falloff_end: s.real("fog falloff end"),
        color: s.rgb("fog color"),
        color_intensity: s.real("fog color intensity"),
        has_function: !s.elements("Function").is_empty(),
    }
}

/// A layer's `Function` block element 0's `mapping` function.
fn layer_function(fog: &TagStruct<'_>, name: &str) -> Option<TagFunction> {
    let layer = fog.field(name)?.as_struct()?;
    let mapping = layer.elements("Function").first()?.field("mapping")?.as_struct()?;
    mapping.holder_of("data")?.field("data")?.as_function()
}

/// Read an `atmosphere_fog` root by field name.
pub fn halo4_atmosphere_fog_read(root: TagStruct<'_>) -> Halo4AtmosphereFog {
    let has = |option: &str| root.has_flag("Flags", option);
    let fog_light = root.field("fog light").and_then(|f| f.as_struct()).map_or_else(Halo4FogLight::default, |l| Halo4FogLight {
        pitch: l.real("pitch angle"),
        yaw: l.real("yaw angle"),
        angular_radius: l.real("angular radius"),
        tint: l.rgb("tint color"),
        intensity: l.real("tint color intensity"),
        angular_falloff_steepness: l.real("angular falloff steepness"),
        distance_falloff_steepness: l.real("distance falloff steepness"),
        nearby_cutoff_percentage: l.real("nearby cutoff percentage"),
    });
    Halo4AtmosphereFog {
        flags: Halo4AtmosphereFlags {
            sky: has("Sky Fog Enabled"),
            ground: has("Ground Fog Enabled"),
            ceiling: has("Ceiling Fog Enabled"),
            fog_light: has("Fog Light Enabled"),
            patchy: has("Patchy Fog Enabled"),
            sky_height_camera_relative: has("Sky Fog Height Camera Relative"),
            ground_height_camera_relative: has("Ground Fog Height Camera Relative"),
            fog_light_from_floating_shadow: has("Use Floating Shadow for Fog Light"),
            fog_light_only_for_shafts: has("Only use fog light for light shafts"),
        },
        distance_bias: root.real("distance bias"),
        sky: read_solo(&root, "sky fog"),
        ground: read_solo(&root, "ground fog"),
        ceiling: read_solo(&root, "ceiling fog"),
        fog_light,
        weather_effect: tag_reference(&root, "Weather effect"),
        sky_function: layer_function(&root, "sky fog"),
        ground_function: layer_function(&root, "ground fog"),
    }
}

/// The tag-load fix-ups, in this order: color ×= `fog color intensity`; a layer
/// with a function gets thickness `996.58 / falloff end`; a layer whose enable
/// flag is clear gets thickness 0; sky enabled with ground thickness ≤ 0 swaps
/// sky and ground; the ceiling is dropped unless sky and ground are both enabled
/// and no layer uses a function. `[inferred: the order of the steps]`. What the
/// step fills in a tag below version 8 lies in the tag's other parts
/// ([`halo4_fog_extras_read`](super::patchy_fog_halo4::halo4_fog_extras_read)).
pub fn halo4_atmosphere_fog_postprocess(d: &mut Halo4AtmosphereFog) {
    for l in [&mut d.sky, &mut d.ground, &mut d.ceiling] {
        let k = l.color_intensity;
        l.color = l.color.map(|c| c * k);
        if l.has_function && l.falloff_end != 0.0 {
            l.thickness = 996.58 / l.falloff_end;
        }
    }
    if !d.flags.sky {
        d.sky.thickness = 0.0;
    }
    if !d.flags.ground {
        d.ground.thickness = 0.0;
    }
    if !d.flags.ceiling {
        d.ceiling.thickness = 0.0;
    }
    // The swap (M `sub_140886870`): on the sky's thickness, its enable flag
    // already folded in, over a ground of none; then `flags & ~3 | 2`, sky off and
    // ground on, and the sky's `height camera relative` (0x20) moved to the
    // ground's (0x40), the sky's cleared.
    if d.sky.thickness > 0.0 && d.ground.thickness <= 0.0 {
        std::mem::swap(&mut d.sky, &mut d.ground);
        std::mem::swap(&mut d.sky_function, &mut d.ground_function);
        d.flags.sky = false;
        d.flags.ground = true;
        d.flags.ground_height_camera_relative = d.flags.sky_height_camera_relative;
        d.flags.sky_height_camera_relative = false;
    }
    let functions = d.sky.has_function || d.ground.has_function || d.ceiling.has_function;
    if !(d.flags.sky && d.flags.ground && !functions) {
        d.flags.ceiling = false;
        d.ceiling.thickness = 0.0;
    }
    // The fog light (MCC H2AMP Sapien `sub_140C07380`, the `fogg`
    // postprocess): a clear `Fog Light Enabled` zeroes `tint color
    // intensity`, then `tint ×= intensity`. The blend adds this premultiplied
    // tint, and the floating-shadow branch uses the intensity itself.
    if !d.flags.fog_light {
        d.fog_light.intensity = 0.0;
    }
    let k = d.fog_light.intensity;
    d.fog_light.tint = d.fog_light.tint.map(|c| c * k);
}

/// One view's blended fog (`AccumFog`): per layer `W = w · thickness`;
/// heights, falloff and color are W-weighted, thickness `ΣW / Σw`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Halo4FogBlend {
    pub sky: Halo4SoloFog,
    pub ground: Halo4SoloFog,
    pub ceiling: Halo4SoloFog,
    pub sky_on: bool,
    pub ground_on: bool,
    pub ceiling_on: bool,
    pub functions: bool,
    pub distance_bias: f32,
    /// The fog light when enabled for screen fog. Shafts sample the fog extras separately.
    pub fog_light: Option<Halo4FogLightBlend>,
}

/// The blended fog light (M `0x140886F70`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Halo4FogLightBlend {
    /// Direction whose length still encodes the angular radius.
    pub direction: [f32; 3],
    pub colour: [f32; 3],
    pub angular_falloff_steepness: f32,
    pub distance_falloff_steepness: f32,
    pub nearby_cutoff_percentage: f32,
}

/// Blend the weighted settings. `camera_z` lifts camera-relative heights;
/// `sun` is the camera BSP's baked sun (direction, intensity) for fog lights
/// flagged `Use Floating Shadow for Fog Light`.
pub fn halo4_atmosphere_blend(settings: &[(&Halo4AtmosphereFog, f32)], camera_z: f32, sun: Option<([f32; 3], [f32; 3])>) -> Halo4FogBlend {
    let mut out = Halo4FogBlend::default();
    let total_w: f32 = settings.iter().map(|(_, w)| w).sum();
    if total_w <= 0.0 {
        return out;
    }
    type Pick = fn(&Halo4AtmosphereFog) -> (Halo4SoloFog, bool);
    let layers: [(Pick, usize); 3] = [(|d| (d.sky, d.flags.sky_height_camera_relative), 0), (|d| (d.ground, d.flags.ground_height_camera_relative), 1), (|d| (d.ceiling, false), 2)];
    for (pick, slot) in layers {
        let mut acc = Halo4SoloFog::default();
        let mut sum_w = 0.0f32;
        for (d, w) in settings {
            let (l, relative) = pick(d);
            let big_w = w * l.thickness;
            if big_w <= 0.0 {
                continue;
            }
            let base = l.base_height + if relative { camera_z } else { 0.0 };
            acc.base_height += big_w * base;
            acc.fog_height += big_w * l.fog_height;
            acc.falloff_end += big_w * l.falloff_end;
            for k in 0..3 {
                acc.color[k] += big_w * l.color[k];
            }
            acc.has_function |= l.has_function;
            sum_w += big_w;
        }
        if sum_w > 0.0 {
            acc.base_height /= sum_w;
            acc.fog_height /= sum_w;
            acc.falloff_end /= sum_w;
            acc.color = acc.color.map(|c| c / sum_w);
            acc.thickness = sum_w / total_w;
        }
        let on = acc.thickness > 0.0;
        match slot {
            0 => (out.sky, out.sky_on) = (acc, on),
            1 => (out.ground, out.ground_on) = (acc, on),
            _ => (out.ceiling, out.ceiling_on) = (acc, on),
        }
        out.functions |= on && acc.has_function;
    }
    out.distance_bias = settings.iter().map(|(d, w)| d.distance_bias * w).sum::<f32>() / total_w;
    let mut light = Halo4FogLightBlend::default();
    let mut lit_weight = 0.0;
    let mut screen_light_enabled = false;
    // MCC H2AMP Sapien `sub_140C07A80` (`halo2a_tag_test` `sub_140884A30`,
    // called from `AccumFog`; the research reads Halo 4's M 0x140886F70 as
    // identical): `AccumFog` weighs the fog light by `w` only when `tint
    // color intensity` > 0. The color is the `tint color`, which the
    // postprocess has already multiplied by the intensity
    // ([`halo4_atmosphere_fog_postprocess`]). From the floating shadow it is
    // `intensity × the BSP's sun color`, with no tint.
    for (d, w) in settings.iter().copied().filter(|(_, w)| *w > 0.0) {
        // The screen gate (+96) is accumulated separately from lit weight
        // (+80) in 0x14090C3E0. A non-shaft-only setting need not be lit to
        // open the gate, and shaft-only settings still contribute light.
        screen_light_enabled |= !d.flags.fog_light_only_for_shafts;
        let l = &d.fog_light;
        let lit = d.flags.fog_light && l.intensity > 0.0;
        if !lit {
            continue;
        }
        lit_weight += w;
        let r = (l.angular_radius / 180.0).clamp(0.0, 1.0);
        let length = 1.0 - 0.9 * (std::f32::consts::PI * r).cos();
        let (u, colour) = match (d.flags.fog_light_from_floating_shadow, sun) {
            (true, Some((dir, sun_colour))) => ([-dir[0], -dir[1], -dir[2]], sun_colour.map(|c| c * l.intensity)),
            _ => {
                let (p, y) = (l.pitch.to_radians(), l.yaw.to_radians());
                ([p.cos() * y.cos(), p.cos() * y.sin(), p.sin()], l.tint)
            }
        };
        for k in 0..3 {
            light.direction[k] += w * length * u[k];
            light.colour[k] += w * colour[k];
        }
        light.angular_falloff_steepness += w * l.angular_falloff_steepness;
        light.distance_falloff_steepness += w * l.distance_falloff_steepness;
        light.nearby_cutoff_percentage += w * l.nearby_cutoff_percentage;
    }
    if screen_light_enabled && lit_weight > 0.0 {
        // 0x14090D0D0 → 0x140884F10: these fields divide by lit weight;
        // only the separate floating-shadow intensity used by shafts divides by total weight.
        let inv_lit = 1.0 / lit_weight.max(0.0001);
        light.direction = light.direction.map(|component| component * inv_lit);
        light.colour = light.colour.map(|component| component * inv_lit);
        light.angular_falloff_steepness *= inv_lit;
        light.distance_falloff_steepness *= inv_lit;
        light.nearby_cutoff_percentage *= inv_lit;
        out.fog_light = Some(light);
    }
    out
}

/// The screen fog's constants.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Halo4ScreenFogConstants {
    /// −1 with neither sky nor ground; else bit 0 separate (not mixed), bit
    /// 1 function tables, bit 2 fog light.
    pub fog_type: i32,
    /// `s_atmosphere_constant_0…_3`.
    pub lut: [[f32; 4]; 4],
    /// Table generation: sky, ground, ceiling `(color, thickness′)` and
    /// `(fog height, base height, falloff end, distance bias)`.
    pub layers: [[[f32; 4]; 2]; 3],
    /// Applying with the fog light: `(dir, radius scale)`, `(color, radius
    /// offset)`, `(angular, distance steepness, 1/(nearby cutoff − 1), 0)`.
    pub fog_light: Option<[[f32; 4]; 3]>,
}

/// `thickness′`.
pub fn actual_thickness(t: f32) -> f32 {
    (if t < 0.0002 { (2.0 * (t - 0.0001)).max(0.0) } else { t }) * 0.01
}

/// `submit_default_atmosphere` / `calculate_screen_fog_LUT_constants` for a
/// camera height.
pub fn halo4_screen_fog_constants(b: &Halo4FogBlend, camera_z: f32) -> Halo4ScreenFogConstants {
    let mut out = Halo4ScreenFogConstants { fog_type: -1, ..Halo4ScreenFogConstants::default() };
    if !(b.sky_on || b.ground_on) {
        return out;
    }
    let active: Vec<&Halo4SoloFog> = [(b.ground_on, &b.ground), (b.sky_on, &b.sky), (b.ceiling_on, &b.ceiling)].into_iter().filter(|(on, _)| *on).map(|(_, l)| l).collect();
    let (mut max_dist, mut z_ceil, mut z_floor) = (0.0f32, f32::MIN, f32::MAX);
    for l in &active {
        let t = actual_thickness(l.thickness);
        // H2AMP tag_test 0x14090C230 uses -logf(0.001) / logf(2), then divides by thickness′.
        let big_d = if t <= 1e-6 { 100.0 } else { -(0.001_f32.ln() / 2.0_f32.ln()) / t };
        let d = big_d.min(l.falloff_end.max(100.0));
        let r = if b.ceiling_on { big_d.min(l.falloff_end) } else { d };
        max_dist = max_dist.max(d);
        let top = l.base_height + l.fog_height;
        let (hi, lo) = if l.fog_height >= 0.0 { (top.min(camera_z + r), top.min(camera_z) - r) } else { (camera_z.max(top) + r, (camera_z - r).max(top)) };
        z_ceil = z_ceil.max(hi);
        z_floor = z_floor.min(lo);
    }
    let negative = active.iter().any(|l| l.fog_height < 0.0);
    let mixed = !b.ground_on || !b.sky_on || (!negative && !b.ceiling_on);
    let mut z_mid = (z_floor + z_ceil) / 2.0;
    if mixed && b.ground_on && b.sky_on {
        z_mid = z_mid.min((b.ground.base_height + b.ground.fog_height).min(b.sky.base_height + b.sky.fog_height));
    }
    // H2AMP tag_test 0x14090CF28–0x14090D05C computes each logarithm by
    // change of base. The rounded reciprocal also feeds the offsets.
    let log_base_two = |x: f32| x.ln() / 2.0f32.ln();
    let a = log_base_two(z_ceil - z_floor);
    let bb = log_base_two(z_mid - z_floor) - a;
    let coeff_b = -bb;
    let y = -a / bb;
    let upper = 1.0 / (z_ceil - z_mid);
    let lower = 1.0 / (z_mid - z_floor);
    out.lut = [
        [max_dist, 1.0 / max_dist, z_floor, z_ceil],
        [2f32.powf(y), coeff_b, camera_z.clamp(z_floor, z_ceil), z_mid],
        [1.0 / coeff_b, y, 2f32.powf(-y), log_base_two(1.0 / coeff_b)],
        [upper, -z_mid * upper, lower, -z_floor * lower],
    ];
    for (slot, l) in [&b.sky, &b.ground, &b.ceiling].into_iter().enumerate() {
        out.layers[slot] = [[l.color[0], l.color[1], l.color[2], actual_thickness(l.thickness)], [l.fog_height, l.base_height, l.falloff_end, b.distance_bias]];
    }
    out.fog_type = i32::from(!mixed) | if b.functions { 2 } else { 0 };
    if let Some(l) = &b.fog_light {
        let [x, y, z] = l.direction;
        let len = (x * x + y * y + z * z).sqrt();
        // 0x14090D2A0 uses the original length for the radius and uploads the unit
        // direction. Below the normalization threshold it keeps the vector and uses length 0.
        let (direction, len) = if len < 0.0001 {
            (l.direction, 0.0)
        } else {
            let inv_len = 1.0 / len;
            (l.direction.map(|component| component * inv_len), len)
        };
        let c = (len - 1.0) / -0.9;
        let scale = 1.0 / (1.001 - c);
        out.fog_light = Some([
            [direction[0], direction[1], direction[2], scale],
            [l.colour[0], l.colour[1], l.colour[2], -c * scale],
            [l.angular_falloff_steepness, l.distance_falloff_steepness, 1.0 / (l.nearby_cutoff_percentage - 1.0), 0.0],
        ]);
        out.fog_type |= 4;
    }
    out
}

/// The function-blended fog tables (`s_atmosphere_parameters::
/// GenerateShaderFunctionTables` M `0x14090AE80`, decompiled), uploaded as
/// `atmosphereSkyFunction[64]` / `atmosphereGroundFunction[64]` (M ids
/// 0x720040 / 0x720000, 64 vectors = 256 floats each) when built.
#[derive(Debug, Clone, PartialEq)]
pub struct FogTables {
    pub sky: [f32; 256],
    pub ground: [f32; 256],
}

/// Built only when a weighted setting's sky or ground `Function` block
/// holds a function. For each weighted setting (weight `w` as accumulated,
/// before normalizing) and `n` in 0..256, `t = n/255`:
/// `d = min(t · blended falloff end, the setting's falloff end) · k`, `k` =
/// the setting's `thickness′` (`1 / its falloff end` when the layer has a
/// function); the table adds `(1 − f(d))·w` with the function, else
/// `(1 − (1 − exp(−d)))·w`. Then every entry × `1 / max(Σw, 1e-4)` (the normalize step's
/// scale, M `s_atmosphere_parameters::normalize`). H2AMP tag_test `0x14090C690 →
/// 0x1403C5A80` uses the normalized function value before output-range mapping.
/// The function is evaluated at `(d, 0)` `[inferred: the range argument]`.
pub fn halo4_fog_function_tables(settings: &[(&Halo4AtmosphereFog, f32)], blend: &Halo4FogBlend) -> Option<FogTables> {
    if !settings.iter().any(|(d, weight)| *weight > 0.0 &&
        ((d.sky.thickness > 0.0 && d.sky.has_function) || (d.ground.thickness > 0.0 && d.ground.has_function))) {
        return None;
    }
    let total: f32 = settings.iter().map(|(_, w)| w).sum();
    let scale = 1.0 / total.max(0.0001);
    // H2AMP Sapien 0x140C9B15A and 0x140C9B1B7, Tag Test 0x14090C690:
    // both subss instructions round before the weighting multiply.
    let exponential = |d: f32| 1.0 - (1.0 - (-d).exp());
    let mut out = FogTables { sky: [0.0; 256], ground: [0.0; 256] };
    for (d, w) in settings {
        let k_sky = if d.sky.has_function && d.sky.falloff_end != 0.0 { 1.0 / d.sky.falloff_end } else { actual_thickness(d.sky.thickness) };
        let k_ground = if d.ground.has_function && d.ground.falloff_end != 0.0 { 1.0 / d.ground.falloff_end } else { actual_thickness(d.ground.thickness) };
        for n in 0..256 {
            let t = n as f32 / 255.0;
            let ds = (t * blend.sky.falloff_end).min(d.sky.falloff_end) * k_sky;
            let dg = (t * blend.ground.falloff_end).min(d.ground.falloff_end) * k_ground;
            out.sky[n] += match &d.sky_function {
                Some(f) => (1.0 - f.evaluate_legacy(ds, 0.0)) * w,
                None => exponential(ds) * w,
            };
            out.ground[n] += match &d.ground_function {
                Some(f) => (1.0 - f.evaluate_legacy(dg, 0.0)) * w,
                None => exponential(dg) * w,
            };
        }
    }
    for v in out.sky.iter_mut().chain(out.ground.iter_mut()) {
        *v *= scale;
    }
    Some(out)
}

/// A D3D11 blend factor as the MCC packs it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Halo4BlendState {
    pub src: u32,
    pub dst: u32,
    pub op: u32,
    pub src_alpha: u32,
    pub dst_alpha: u32,
    pub op_alpha: u32,
}

/// `D3D11_BLEND` values.
pub const D3D11_BLEND_ONE: u32 = 2;
pub const D3D11_BLEND_SRC_ALPHA: u32 = 5;
/// `D3D11_BLEND_OP_ADD`.
pub const D3D11_BLEND_OP_ADD: u32 = 1;

/// Unpack a word of `c_rasterizer_states::set_alpha_blend_mode`'s table (M
/// `0x1408576D0`): 5 bits source, 5 destination, 3 op, then the same for
/// alpha.
pub fn halo4_decode_blend_word(w: u32) -> Halo4BlendState {
    Halo4BlendState {
        src: w & 31,
        dst: (w >> 5) & 31,
        op: (w >> 10) & 7,
        src_alpha: (w >> 13) & 31,
        dst_alpha: (w >> 18) & 31,
        op_alpha: (w >> 23) & 7,
    }
}

/// The screen fog apply pass (`render_screen_atm_fog` M `0x140890280`,
/// decompiled): blend mode 15, word `0x3C9444A2` (mode 0, opaque, under a
/// debug toggle), color write RGB, explicit 128 entry 4 (5 with the fog
/// light), target accumulation (surface 12) with depth read-only.
pub const SCREEN_FOG_APPLY_BLEND_WORD: u32 = 0x3C94_44A2;

/// The table pass (same function): blend mode 0, color write RGBA, target
/// surface 54, entry `fog type & 3`, drawn by `sub_1408C62C0`'s quad whose
/// corners are position (−1, 1) → uv (0, 0), (1, 1) → (1, 0), (−1, −1) →
/// (0, 1), (1, −1) → (1, 1): v grows downward, the D3D convention, so the
/// table is not flipped; the apply quad (`sub_1408C60E0`, no offsets) maps
/// the same way.
pub const SCREEN_FOG_TABLE_QUAD: [([f32; 2], [f32; 2]); 4] = [([-1.0, 1.0], [0.0, 0.0]), ([1.0, 1.0], [1.0, 0.0]), ([-1.0, -1.0], [0.0, 1.0]), ([1.0, -1.0], [1.0, 1.0])];

/// A level's atmosphere: globals, palette (each tag read once and finished),
/// and the volumes that choose from it.
#[derive(Debug, Clone, Default)]
pub struct Halo4Atmosphere {
    pub globals: Option<TagReference>,
    /// `(name, settings index)` per palette entry.
    pub palette: Vec<(Option<String>, Option<usize>)>,
    pub settings: Vec<(TagReference, Halo4AtmosphereFog)>,
    pub dumplings: Vec<Dumpling>,
    pub(super) tables: TableMemo,
}

/// The function tables of the weights asked for last, newest at the end: a view
/// that stands still, or moves within one area, asks for the same again.
#[derive(Debug, Default)]
pub(super) struct TableMemo(Mutex<VecDeque<(WeightBits, Option<Arc<FogTables>>)>>);

/// A view's weights as the memo compares them.
type WeightBits = Vec<(u16, u32)>;

/// As many views as may look at one level at a time.
const KEPT_TABLES: usize = 8;

impl Clone for TableMemo {
    /// A copy starts empty: its settings may change.
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl Halo4Atmosphere {
    /// The settings index of a palette row; `None` past the palette and for a
    /// row without a readable tag.
    pub(super) fn setting_of(&self, row: u16) -> Option<usize> {
        self.palette.get(usize::from(row)).and_then(|(_, setting)| *setting)
    }

    /// The settings behind `weights`, all of them: a row that gives no fog
    /// still counts in the total (Sapien `0x140C980C0`), as `empty`.
    fn weighted<'a>(&'a self, weights: &[(u16, f32)], empty: &'a Halo4AtmosphereFog) -> Vec<(&'a Halo4AtmosphereFog, f32)> {
        weights
            .iter()
            .map(|&(row, weight)| {
                let setting = self.setting_of(row).and_then(|index| self.settings.get(index));
                (setting.map_or(empty, |(_, fog)| fog), weight)
            })
            .collect()
    }

    /// The fog of a view with these `weights` of palette rows; `sun` is the
    /// camera BSP's baked sun as `(direction of travel, color)`. No fog without
    /// `atmosphere globals` or a palette.
    pub fn blend(&self, weights: &[(u16, f32)], camera_z: f32, sun: Option<([f32; 3], [f32; 3])>) -> Halo4FogBlend {
        if self.globals.is_none() || self.palette.is_empty() {
            return Halo4FogBlend::default();
        }
        halo4_atmosphere_blend(&self.weighted(weights, &empty_row()), camera_z, sun)
    }

    /// The function tables of a view's weights ([`halo4_fog_function_tables`]),
    /// made when the weights change; `None` when no weighted setting has a
    /// function.
    pub fn function_tables(&self, weights: &[(u16, f32)]) -> Option<Arc<FogTables>> {
        if self.globals.is_none() || !self.settings.iter().any(|(_, fog)| fog.sky.has_function || fog.ground.has_function) {
            return None;
        }
        let bits = || weights.iter().map(|&(row, weight)| (row, weight.to_bits()));
        let mut kept = self.tables.0.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((_, tables)) = kept.iter().find(|(key, _)| key.iter().copied().eq(bits())) {
            return tables.clone();
        }
        let empty = empty_row();
        let settings = self.weighted(weights, &empty);
        // The falloff ends, all the tables take of the blend, depend on neither
        // the camera's height nor the sun.
        let tables = halo4_fog_function_tables(&settings, &halo4_atmosphere_blend(&settings, 0.0, None)).map(Arc::new);
        if kept.len() == KEPT_TABLES {
            kept.pop_front();
        }
        kept.push_back((bits().collect(), tables.clone()));
        tables
    }
}

/// What a palette row without a tag, or past the palette, adds: its weight
/// alone. The flag keeps it from opening the screen's gate for the fog light,
/// which only a setting's own flags do.
fn empty_row() -> Halo4AtmosphereFog {
    Halo4AtmosphereFog { flags: Halo4AtmosphereFlags { fog_light_only_for_shafts: true, ..Halo4AtmosphereFlags::default() }, ..Halo4AtmosphereFog::default() }
}

/// The level's atmosphere: the `atmosphere globals` of the first scenario that
/// names one, the `atmosphere` palettes of the scenario and its children one
/// after the other, each tag read once and finished, and their volumes, whose
/// indices move with the palettes.
pub fn halo4_atmosphere_load(tags: &Tags, level: &Level) -> Halo4Atmosphere {
    let mut out = Halo4Atmosphere {
        globals: level.scenario.settings.atmosphere_globals.clone(),
        dumplings: dumplings_load(tags, level, "atmosphere dumplings", "atmosphere", Some("atmosphere")),
        ..Halo4Atmosphere::default()
    };
    let mut seen: HashMap<String, Option<usize>> = HashMap::new();
    for row in &level.scenario.cluster_palettes.atmosphere {
        let setting = row.tag.as_ref().and_then(|reference| {
            *seen.entry(reference.path.to_ascii_lowercase()).or_insert_with(|| {
                let form = tags.noted(tags.runtime::<Halo4FogTag>(reference, &()))?;
                out.settings.push((reference.clone(), form.screen.clone()));
                Some(out.settings.len() - 1)
            })
        });
        out.palette.push((row.name.clone(), setting));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fog(thickness: f32, base: f32, height: f32) -> Halo4AtmosphereFog {
        let l = Halo4SoloFog { base_height: base, fog_height: height, thickness, falloff_end: 200.0, color: [1.0, 1.0, 1.0], color_intensity: 1.0, has_function: false };
        Halo4AtmosphereFog { flags: Halo4AtmosphereFlags { sky: true, ground: true, ..Halo4AtmosphereFlags::default() }, sky: l, ground: l, ..Halo4AtmosphereFog::default() }
    }

    /// A row without a tag, and one past the palette, thin the fog and leave the
    /// screen light's gate to the others.
    #[test]
    fn rows_without_a_tag_count_in_the_total() {
        let mut lit = fog(0.5, 0.0, 10.0);
        lit.flags.fog_light = true;
        lit.flags.fog_light_only_for_shafts = true;
        lit.fog_light = Halo4FogLight { tint: [1.0; 3], intensity: 1.0, ..Halo4FogLight::default() };
        let atmosphere = Halo4Atmosphere {
            globals: Some(TagReference::default()),
            palette: vec![(None, Some(0)), (None, None)],
            settings: vec![(TagReference::default(), lit)],
            ..Halo4Atmosphere::default()
        };
        for other in [1, 9] {
            let blend = atmosphere.blend(&[(0, 0.5), (other, 0.5)], 0.0, None);
            assert_eq!((blend.sky.thickness, blend.sky.color), (0.25, [1.0; 3]));
            assert_eq!(blend.fog_light, None);
        }
        assert_eq!(Halo4Atmosphere { globals: None, ..atmosphere }.blend(&[(0, 1.0)], 0.0, None), Halo4FogBlend::default());
    }

    /// The same weights give the same tables, not new ones.
    #[test]
    fn function_tables_are_kept_by_weights() {
        let mut curved = fog(0.5, 0.0, 10.0);
        curved.sky.has_function = true;
        curved.sky_function = Some(blam_tags::BlobFunction::new(blam_tags::FunctionType::Identity).into());
        let atmosphere = Halo4Atmosphere {
            globals: Some(TagReference::default()),
            palette: vec![(None, Some(0)), (None, None)],
            settings: vec![(TagReference::default(), curved)],
            ..Halo4Atmosphere::default()
        };
        let first = atmosphere.function_tables(&[(0, 1.0)]).expect("a curve");
        let again = atmosphere.function_tables(&[(0, 1.0)]).expect("a curve");
        assert!(Arc::ptr_eq(&first, &again));
        let thinned = atmosphere.function_tables(&[(0, 0.5), (1, 0.5)]).expect("a curve");
        assert!((thinned.sky[255] - (0.5 * first.sky[255] + 0.5)).abs() < 1e-6, "the empty row lets everything through");
    }

    #[test]
    fn the_postprocess_swaps_and_drops_layers() {
        let mut d = fog(0.5, 0.0, 10.0);
        d.ground.thickness = 0.0;
        d.sky.color_intensity = 2.0;
        d.flags.ceiling = true;
        d.ceiling.thickness = 1.0;
        halo4_atmosphere_fog_postprocess(&mut d);
        // Sky enabled over a zero ground: swapped.
        assert_eq!(d.ground.thickness, 0.5);
        assert_eq!(d.ground.color, [2.0, 2.0, 2.0]);
        // The swap leaves sky off and ground on (`flags & ~3 | 2`), so the
        // ceiling, which needs both, is dropped.
        assert!(!d.flags.sky && d.flags.ground);
        assert!(!d.flags.ceiling && d.ceiling.thickness == 0.0);
        let mut f = fog(0.5, 0.0, 10.0);
        f.ground.has_function = true;
        f.flags.ceiling = true;
        f.ceiling.thickness = 1.0;
        halo4_atmosphere_fog_postprocess(&mut f);
        assert!(!f.flags.ceiling && f.ceiling.thickness == 0.0, "a function drops the ceiling");
        assert!((f.ground.thickness - 996.58 / 200.0).abs() < 1e-4);
    }

    /// z11_valhalla's `valhalla_fog`: sky fog alone, `Sky Fog Height Camera
    /// Relative`. The swap makes it the ground layer and moves the camera-
    /// relative flag with it (M `sub_140886870`: 0x20 → 0x40), so the blend
    /// still lifts its base by the camera's height. The control: a sky layer
    /// without the flag stays absolute after the swap; and a sky enabled with
    /// no thickness is not swapped.
    #[test]
    fn the_swap_carries_the_camera_relative_height() {
        let mut d = fog(0.6, 8.0, 30.0);
        d.flags.ground = false;
        d.flags.sky_height_camera_relative = true;
        halo4_atmosphere_fog_postprocess(&mut d);
        assert!(!d.flags.sky && d.flags.ground);
        assert!(d.flags.ground_height_camera_relative && !d.flags.sky_height_camera_relative);
        assert_eq!((d.ground.base_height, d.ground.thickness, d.sky.thickness), (8.0, 0.6, 0.0));
        let mut control = fog(0.6, 8.0, 30.0);
        control.flags.ground = false;
        halo4_atmosphere_fog_postprocess(&mut control);
        assert!(!control.flags.ground_height_camera_relative);
        let mut thin = fog(0.0, 8.0, 30.0);
        thin.flags.ground = false;
        halo4_atmosphere_fog_postprocess(&mut thin);
        assert!(thin.flags.sky && !thin.flags.ground, "no thickness: no swap");
    }

    #[test]
    fn the_apply_blend_is_one_src_alpha_and_the_table_is_unflipped() {
        let b = halo4_decode_blend_word(SCREEN_FOG_APPLY_BLEND_WORD);
        assert_eq!((b.src, b.dst, b.op), (D3D11_BLEND_ONE, D3D11_BLEND_SRC_ALPHA, D3D11_BLEND_OP_ADD));
        assert_eq!((b.src_alpha, b.dst_alpha, b.op_alpha), (D3D11_BLEND_ONE, D3D11_BLEND_SRC_ALPHA, D3D11_BLEND_OP_ADD));
        // Control: mode 1's word (0x3C884442) is additive ONE, ONE.
        let additive = halo4_decode_blend_word(0x3C88_4442);
        assert_eq!((additive.src, additive.dst), (D3D11_BLEND_ONE, D3D11_BLEND_ONE));
        assert_ne!(additive, b);
        // The top-left corner samples uv (0, 0); a flipped table would put
        // v = 1 there.
        assert_eq!(SCREEN_FOG_TABLE_QUAD[0], ([-1.0, 1.0], [0.0, 0.0]));
    }

    #[test]
    fn function_tables_need_a_function_and_fall_with_distance() {
        let a = fog(0.5, 0.0, 10.0);
        let blend = halo4_atmosphere_blend(&[(&a, 1.0)], 0.0, None);
        assert!(halo4_fog_function_tables(&[(&a, 1.0)], &blend).is_none(), "no function, no tables");
        // A function layer: the exp(-d) form on the other layer still fills.
        let mut f = a;
        f.sky.has_function = true;
        f.sky_function = Some(blam_tags::BlobFunction::new(blam_tags::FunctionType::Identity).into());
        let t = halo4_fog_function_tables(&[(&f, 2.0)], &blend).expect("tables");
        // Ground has no function: exp(−min(t·200, 200)·thickness′), × w/Σw.
        let k = actual_thickness(0.5);
        assert!((t.ground[0] - 1.0).abs() < 1e-6);
        assert!((t.ground[255] - (-200.0 * k).exp()).abs() < 1e-5);
        assert!(t.ground[255] < t.ground[0]);
        let mut rounded = false;
        for (i, &actual) in t.ground.iter().enumerate() {
            let transmission = (-(i as f32 / 255.0) * 200.0 * k).exp();
            assert_eq!(actual, 1.0 - (1.0 - transmission));
            rounded |= actual != transmission;
        }
        assert!(rounded, "the fixture must distinguish the two subtractions from exp alone");
        // Control: without the normalize step's 1/Σw the first entry would be 2.
        assert!((t.ground[0] - 2.0).abs() > 0.5);
    }

    #[test]
    fn fog_function_tables_use_the_normalized_curve_for_both_layers() {
        let mut function = blam_tags::BlobFunction::new(blam_tags::FunctionType::Identity);
        function.set_clamp_range(0.2, 0.6);
        let input = 128.0_f32 / 255.0;
        assert_ne!(function.evaluate(input, 0.0), input);

        let mut d = fog(0.5, 0.0, 10.0);
        d.sky.falloff_end = 128.0;
        d.ground.falloff_end = 128.0;
        d.sky.has_function = true;
        d.ground.has_function = true;
        d.sky_function = Some(function.clone().into());
        d.ground_function = Some(function.into());
        halo4_atmosphere_fog_postprocess(&mut d);
        let settings = [(&d, 1.0)];
        let blend = halo4_atmosphere_blend(&settings, 0.0, None);
        let tables = halo4_fog_function_tables(&settings, &blend).expect("both authored functions");
        for table in [&tables.sky, &tables.ground] {
            assert_eq!([table[0], table[128], table[255]], [1.0, 1.0 - input, 0.0]);
        }
    }

    /// ca_zanzibar's `ca_zan_fog`: fog light tint (0.825, 0.709, 0.498) at
    /// `tint color intensity` 200. MCC's postprocess (H2AMP Sapien
    /// `sub_140C07380`) multiplies the tint by the intensity at load, and the
    /// blend (`sub_140C07A80`) adds that tint. With the floating shadow, the
    /// color is intensity × the sun's color, with no tint. Controls:
    /// intensity 0 drops the fog light (`AccumFog` weighs it by `w ·
    /// (intensity > 0)`), and a clear `Fog Light Enabled` zeroes the
    /// intensity at load.
    #[test]
    fn the_fog_light_colour_is_the_tint() {
        let mut d = fog(0.5, 0.0, 10.0);
        d.flags.fog_light = true;
        d.fog_light = Halo4FogLight { pitch: 20.0, yaw: 132.0, angular_radius: 90.0, tint: [0.825, 0.709, 0.498], intensity: 200.0, angular_falloff_steepness: 2.0, distance_falloff_steepness: 100.0, nearby_cutoff_percentage: 0.75 };
        let mut disabled = d.clone();
        disabled.flags.fog_light = false;
        halo4_atmosphere_fog_postprocess(&mut disabled);
        assert_eq!(disabled.fog_light.intensity, 0.0, "a clear flag zeroes the intensity");
        halo4_atmosphere_fog_postprocess(&mut d);
        let light = halo4_atmosphere_blend(&[(&d, 1.0)], 0.0, None).fog_light.expect("fog light");
        for (got, want) in light.colour.iter().zip([0.825 * 200.0, 0.709 * 200.0, 0.498 * 200.0]) {
            assert!((got - want).abs() < 1e-3, "{:?}", light.colour);
        }
        let mut shadowed = d.clone();
        shadowed.flags.fog_light_from_floating_shadow = true;
        let sun = Some(([0.0, 0.0, -1.0], [2.0, 1.0, 0.5]));
        let light = halo4_atmosphere_blend(&[(&shadowed, 1.0)], 0.0, sun).fog_light.expect("fog light");
        assert_eq!(light.colour, [400.0, 200.0, 100.0]);
        assert_eq!(light.direction[2], 1.0, "towards the sun, at length 1 for a 90° radius");
        let mut off = d;
        off.fog_light.intensity = 0.0;
        assert!(halo4_atmosphere_blend(&[(&off, 1.0)], 0.0, None).fog_light.is_none());
    }

    #[test]
    fn screen_fog_light_normalizes_by_lit_weight_and_uploads_unit_direction() {
        let mut lit = fog(0.5, 0.0, 10.0);
        lit.flags.fog_light = true;
        lit.fog_light = Halo4FogLight {
            tint: [1.0, 0.5, 0.25],
            intensity: 2.0,
            angular_falloff_steepness: 2.0,
            distance_falloff_steepness: 8.0,
            nearby_cutoff_percentage: 0.75,
            ..Halo4FogLight::default()
        };
        halo4_atmosphere_fog_postprocess(&mut lit);
        let unlit = fog(0.5, 0.0, 10.0);
        let blend = |w| halo4_atmosphere_blend(&[(&lit, w), (&unlit, 1.0 - w)], 0.0, None);
        let one = blend(1.0).fog_light.expect("lit");
        let quarter = blend(0.25);
        assert_eq!(quarter.fog_light, Some(one));
        assert_eq!(one.direction, [1.0_f32 - 0.9, 0.0, 0.0]);
        assert_eq!(one.colour, [2.0, 1.0, 0.5]);
        let below_floor = 0.000025;
        let dim = blend(below_floor).fog_light.expect("positive lit weight below the normalization floor");
        assert_eq!(dim.colour, one.colour.map(|component| (component * below_floor) * (1.0 / 0.0001)));

        let rows = halo4_screen_fog_constants(&quarter, 0.0).fog_light.expect("screen light");
        let scale = 1.0_f32 / (1.001_f32 - 1.0);
        assert_eq!(rows, [[1.0, 0.0, 0.0, scale], [2.0, 1.0, 0.5, -scale], [2.0, 8.0, -4.0, 0.0]]);

        // Below the direction threshold, MCC preserves the vector but uses zero for its length.
        let tiny = [0.00005, 0.0, 0.0];
        let blend = Halo4FogBlend { fog_light: Some(Halo4FogLightBlend { direction: tiny, ..one }), ..quarter };
        let rows = halo4_screen_fog_constants(&blend, 0.0).fog_light.expect("screen light");
        let cosine = 1.0_f32 / 0.9;
        assert_eq!(rows[0], [tiny[0], 0.0, 0.0, 1.0 / (1.001 - cosine)]);
    }

    #[test]
    fn screen_fog_light_shaft_only_gate_counts_positive_weights_independently() {
        let mut shaft_only = fog(0.5, 0.0, 10.0);
        shaft_only.flags.fog_light = true;
        shaft_only.flags.fog_light_only_for_shafts = true;
        shaft_only.fog_light = Halo4FogLight { tint: [1.0; 3], intensity: 2.0, ..Halo4FogLight::default() };
        halo4_atmosphere_fog_postprocess(&mut shaft_only);
        let mut unlit = fog(0.5, 0.0, 10.0);
        // A cleared enable flag excludes this light even if intensity is nonzero.
        unlit.fog_light.intensity = 8.0;
        let constants = |shaft_weight, unlit_weight| {
            let blend = halo4_atmosphere_blend(&[(&shaft_only, shaft_weight), (&unlit, unlit_weight)], 0.0, None);
            halo4_screen_fog_constants(&blend, 0.0)
        };
        let shaft_alone = constants(1.0, 0.0);
        assert_eq!(shaft_alone.fog_type, 0);
        assert_eq!(shaft_alone.fog_light, None);
        let zero_lit = constants(0.0, 1.0);
        assert_eq!(zero_lit.fog_type, 0);
        assert_eq!(zero_lit.fog_light, None);
        let gated_on = constants(0.25, 0.75);
        assert_eq!(gated_on.fog_type, 4);
        assert_eq!(gated_on.fog_light.expect("non-shaft-only weight opens the screen gate")[1][..3], [2.0; 3]);
    }

    #[test]
    fn screen_fog_lut_limits_extent_by_the_exact_optical_depth() {
        let mut d = fog(1.0, 0.0, 10.0);
        d.sky.falloff_end = 4096.0;
        d.ground.falloff_end = 4096.0;
        let constants = |d: &Halo4AtmosphereFog| halo4_screen_fog_constants(&halo4_atmosphere_blend(&[(d, 1.0)], 0.0, None), 0.0);
        let extent = -(0.001_f32.ln() / 2.0_f32.ln()) / 0.01;
        assert_ne!(extent, 9.966_f32 / 0.01);
        assert_eq!(constants(&d).lut[0], [extent, 1.0 / extent, -extent, 10.0]);
        d.sky.thickness = 0.0001;
        d.ground.thickness = 0.0001;
        assert_eq!(constants(&d).lut[0], [100.0, 0.01, -100.0, 10.0]);
    }

    #[test]
    fn ascension_uses_mixed_function_fog_without_screen_light() {
        use blam_tags::game::GameId;
        use crate::tag_files::test_kits::kit;

        let Some(kit) = kit(GameId::Halo2Amp) else {
            eprintln!("Ascension fog fixture skipped (no H2AMP kit)");
            return;
        };
        let tag = kit.tags().tag((b"fogg", r"levels\sway\ca_ascension\post_fx\ca_ascension_fog")).expect("installed Ascension fog tag");
        let mut d = halo4_atmosphere_fog_read(tag.root());
        assert_eq!(d.flags, Halo4AtmosphereFlags {
            sky: true,
            ground: true,
            patchy: true,
            sky_height_camera_relative: true,
            ground_height_camera_relative: true,
            ..Halo4AtmosphereFlags::default()
        });
        assert!(d.sky_function.is_some() && d.ground_function.is_none());
        halo4_atmosphere_fog_postprocess(&mut d);
        let settings = [(&d, 1.0)];
        let blend = halo4_atmosphere_blend(&settings, 8.47, None);
        assert_eq!((blend.sky.base_height, blend.ground.base_height, blend.distance_bias), (-391.53, 13.47, -3.0));
        let screen = halo4_screen_fog_constants(&blend, 8.47);
        assert_eq!(screen.fog_type, 2);
        assert_eq!(screen.fog_light, None);
        assert_eq!(screen.lut[0][0], 250.0);
        let [_, _, floor, ceiling] = screen.lut[0];
        let mid = screen.lut[1][3];
        assert_eq!(screen.lut[2][3], screen.lut[2][0].ln() / 2.0f32.ln());
        let (upper, lower) = ((ceiling - mid).recip(), (mid - floor).recip());
        assert_eq!(screen.lut[3], [upper, -mid * upper, lower, -floor * lower]);

        let tables = halo4_fog_function_tables(&settings, &blend).expect("Ascension sky curve");
        // At tap 51 the authored compact uses slope -2 and intercept 0.6308920383.
        assert_eq!([tables.sky[0], tables.sky[51], tables.sky[255]], [1.0, f32::from_bits(0x3f44_e442), 1.0]);
        assert_eq!(tables.ground[255], (-0.5_f32).exp());
    }

    #[test]
    fn halo4_kit_authored_and_baked_screen_fog_lights_share_lit_weight() {
        use blam_tags::game::GameId;
        use crate::tag_files::test_kits::kit;

        let Some(kit) = kit(GameId::Halo4) else {
            eprintln!("Redoubt/Forge Ravine screen fog fixture skipped (no Halo 4 kit)");
            return;
        };
        let tags = kit.tags();
        let load = |path: &str| {
            let tag = tags.tag((b"fogg", path)).expect("installed Halo 4 fog tag");
            let mut d = halo4_atmosphere_fog_read(tag.root());
            assert!(d.flags.fog_light && !d.flags.fog_light_only_for_shafts);
            halo4_atmosphere_fog_postprocess(&mut d);
            d
        };
        let redoubt = load(r"levels\multi\ca_redoubt\post_fx\ca_redoubt_fog");
        let ravine = load(r"levels\multi\ca_forge_ravine\post_fx\ca_forge_ravine_fog");
        assert!(!redoubt.flags.fog_light_from_floating_shadow);
        assert!(ravine.flags.fog_light_from_floating_shadow);
        assert_eq!((redoubt.fog_light.intensity, ravine.fog_light.intensity), (2.0, 0.1));

        let unlit = Halo4AtmosphereFog::default();
        let sun = ([-1.0, 0.0, 0.0], [2.0, 3.0, 4.0]);
        let full = halo4_atmosphere_blend(&[(&redoubt, 0.5), (&ravine, 0.5)], 0.0, Some(sun));
        let partial = halo4_atmosphere_blend(&[(&redoubt, 0.25), (&ravine, 0.25), (&unlit, 0.5)], 0.0, Some(sun));
        assert_eq!(partial.fog_light, full.fog_light);
        let light = partial.fog_light.expect("authored and floating-shadow contributions");
        let expected = sun.1.map(|channel| (2.0 + 0.1 * channel) * 0.5);
        assert_eq!(light.colour, expected);
    }

    #[test]
    fn the_blend_weights_by_thickness_and_the_lut_spans_the_layers() {
        let a = fog(0.5, 0.0, 10.0);
        let b = fog(1.5, 20.0, 10.0);
        let blend = halo4_atmosphere_blend(&[(&a, 0.5), (&b, 0.5)], 5.0, None);
        // W = w·thickness: 0.25 and 0.75 → base 15, not the plain mean 10.
        assert!((blend.ground.base_height - 15.0).abs() < 1e-4);
        assert!((blend.ground.thickness - 1.0).abs() < 1e-5);
        let c = halo4_screen_fog_constants(&blend, 5.0);
        assert_eq!(c.fog_type & 1, 0, "positive heights, no ceiling: mixed");
        assert!(c.lut[0][2] < 5.0 && c.lut[0][3] > 5.0, "the camera lies between floor and ceiling");
        let none = halo4_screen_fog_constants(&Halo4FogBlend::default(), 0.0);
        assert_eq!(none.fog_type, -1);
    }
}
