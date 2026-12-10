//! Halo 4's atmosphere fog (`atmosphere_fog`, `fogg`, 300 bytes: sky,
//! ground and ceiling fog, fog light, patchy, volume fog, light shaft): the
//! tag-load fix-ups (M `0x140886870`, `0x1408875A0`), the per-view selection
//! (`c_atmosphere_fog_interface::sample_atmosphere`, X `0x82B78870`, M
//! `0x1408907E0`), the blend (`AccumFog`, X `0x829721D8`, M `0x14090ABD0`)
//! and the screen fog constants (`submit_default_atmosphere` M `0x140890BB0`,
//! `calculate_screen_fog_LUT_constants` M `0x14090B4C0`, fog light M
//! `0x140886F70`). Package H4-A; 1-h4 §5.1–5.2. Reach's dumpling read and
//! test are shared (the same rule, M `0x14044FE10`).

// Terms are indexed as the engine's loops index them.
#![allow(clippy::needless_range_loop)]

use std::collections::HashMap;

use blam_tags::{TagFile, TagStruct};
use blam_tags::math::RealPoint3d;

use crate::sky_atm::atmosphere_fog_reach::{AtmosphereDumpling, atmosphere_dumpling_read, scenario_dumpling_test_point};
use crate::structures::structures::tag_ref_field;
use crate::tag_files::{TagProvider, TagRef};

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
    /// The `Function` block holds a function (function tables).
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

/// One `atmosphere_fog` tag.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Halo4AtmosphereFog {
    pub flags: Halo4AtmosphereFlags,
    pub distance_bias: f32,
    pub sky: Halo4SoloFog,
    pub ground: Halo4SoloFog,
    pub ceiling: Halo4SoloFog,
    pub fog_light: Halo4FogLight,
    pub sheet_density: f32,
    pub volume_fog_color: [f32; 3],
    pub volume_fog_intensity: f32,
    pub light_shaft_tint: [f32; 3],
    pub light_shaft_intensity: f32,
    pub light_shaft_decay: f32,
    pub weather_effect: Option<TagRef>,
}

fn rgb(s: &TagStruct<'_>, name: &str) -> [f32; 3] {
    let c = s.read_rgb(name);
    [c.red, c.green, c.blue]
}

fn read_solo(s: Option<TagStruct<'_>>) -> Halo4SoloFog {
    let Some(s) = s else { return Halo4SoloFog::default() };
    let real = |n: &str| s.read_real(n).unwrap_or(0.0);
    Halo4SoloFog {
        base_height: real("base height"),
        fog_height: real("fog height"),
        thickness: real("fog thickness"),
        falloff_end: real("fog falloff end"),
        color: rgb(&s, "fog color"),
        color_intensity: real("fog color intensity"),
        has_function: s.field("Function").and_then(|f| f.as_block()).is_some_and(|b| !b.is_empty()),
    }
}

/// Read an `atmosphere_fog` root by field name.
pub fn halo4_atmosphere_fog_read(root: TagStruct<'_>) -> Halo4AtmosphereFog {
    let names: Vec<String> = root.read_flag_names("Flags").unwrap_or_default().into_iter().map(|(_, n)| n.to_ascii_lowercase()).collect();
    let has = |n: &str| names.iter().any(|f| f.starts_with(n));
    let sub = |n: &str| root.field(n).and_then(|f| f.as_struct());
    let real = |s: &TagStruct<'_>, n: &str| s.read_real(n).unwrap_or(0.0);
    let fog_light = sub("fog light").map_or(Halo4FogLight::default(), |l| Halo4FogLight {
        pitch: real(&l, "pitch angle"),
        yaw: real(&l, "yaw angle"),
        angular_radius: real(&l, "angular radius"),
        tint: rgb(&l, "tint color"),
        intensity: real(&l, "tint color intensity"),
        angular_falloff_steepness: real(&l, "angular falloff steepness"),
        distance_falloff_steepness: real(&l, "distance falloff steepness"),
        nearby_cutoff_percentage: real(&l, "nearby cutoff percentage"),
    });
    let volume = sub("volume fog");
    let shaft = sub("light shaft");
    Halo4AtmosphereFog {
        flags: Halo4AtmosphereFlags {
            sky: has("sky fog enabled"),
            ground: has("ground fog enabled"),
            ceiling: has("ceiling fog enabled"),
            fog_light: has("fog light enabled"),
            patchy: has("patchy fog enabled"),
            sky_height_camera_relative: has("sky fog height camera relative"),
            ground_height_camera_relative: has("ground fog height camera relative"),
            fog_light_from_floating_shadow: has("use floating shadow for fog light"),
            fog_light_only_for_shafts: has("only use fog light for light shafts"),
        },
        distance_bias: real(&root, "distance bias"),
        sky: read_solo(sub("sky fog")),
        ground: read_solo(sub("ground fog")),
        ceiling: read_solo(sub("ceiling fog")),
        fog_light,
        sheet_density: real(&root, "Sheet density"),
        volume_fog_color: volume.as_ref().map_or([0.0; 3], |v| rgb(v, "volume fog color")),
        volume_fog_intensity: volume.as_ref().map_or(0.0, |v| real(v, "volume fog color intensity")),
        light_shaft_tint: shaft.as_ref().map_or([0.0; 3], |v| rgb(v, "light shaft tint color")),
        light_shaft_intensity: shaft.as_ref().map_or(0.0, |v| real(v, "light shaft intensity")),
        light_shaft_decay: shaft.as_ref().map_or(0.0, |v| real(v, "light shaft decay rate")),
        weather_effect: tag_ref_field(&root, "Weather effect"),
    }
}

/// The tag-load fix-ups (1-h4 §5.1), in this order: colour ×= `fog color
/// intensity`; a layer with a function gets thickness `996.58 / falloff
/// end`; a layer whose enable flag is clear gets thickness 0; sky enabled
/// with ground thickness ≤ 0 swaps sky and ground; the ceiling is dropped
/// unless sky and ground are both enabled and no layer uses a function.
/// `[inferred: the order of the steps]`.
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
    if d.flags.sky && d.ground.thickness <= 0.0 {
        std::mem::swap(&mut d.sky, &mut d.ground);
        std::mem::swap(&mut d.flags.sky, &mut d.flags.ground);
    }
    let functions = d.sky.has_function || d.ground.has_function || d.ceiling.has_function;
    if !(d.flags.sky && d.flags.ground && !functions) {
        d.flags.ceiling = false;
        d.ceiling.thickness = 0.0;
    }
}

/// `sample_atmosphere`'s weights (1-h4 §5.1) as `(palette index, w)`: no
/// `atmosphere globals` or an empty palette → none; a palette of one →
/// entry 0; else each dumpling with weight > 0 adds its entry; below a total
/// of 1 the camera cluster's entry takes the rest (a cluster with none, or
/// past the palette, leaves it); still below 1, entry 0 takes the rest.
pub fn halo4_atmosphere_weights(has_globals: bool, palette_len: usize, dumplings: &[AtmosphereDumpling], cluster: Option<u16>, camera: RealPoint3d) -> Vec<(u16, f32)> {
    if !has_globals || palette_len == 0 {
        return Vec::new();
    }
    if palette_len == 1 {
        return vec![(0, 1.0)];
    }
    let mut out: Vec<(u16, f32)> = Vec::new();
    let add = |index: u16, w: f32, out: &mut Vec<(u16, f32)>| match out.iter_mut().find(|(i, _)| *i == index) {
        Some(e) => e.1 += w,
        None => out.push((index, w)),
    };
    let mut total = 0.0f32;
    for d in dumplings {
        let w = scenario_dumpling_test_point(d, camera);
        if w > 0.0
            && let Some(i) = d.atmosphere.filter(|&i| usize::from(i) < palette_len)
        {
            add(i, w, &mut out);
            total += w;
        }
    }
    if total < 1.0
        && let Some(c) = cluster.filter(|&c| usize::from(c) < palette_len)
    {
        add(c, 1.0 - total, &mut out);
        total = 1.0;
    }
    if total < 1.0 {
        add(0, 1.0 - total, &mut out);
    }
    out
}

/// One view's blended fog (`AccumFog`): per layer `W = w · thickness`;
/// heights, falloff and colour are W-weighted, thickness `ΣW / Σw`.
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
    pub fog_light: Option<Halo4FogLightBlend>,
}

/// The blended fog light (M `0x140886F70`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Halo4FogLightBlend {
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
    let mut any = false;
    for (d, w) in settings {
        if !d.flags.fog_light {
            continue;
        }
        any = true;
        let l = &d.fog_light;
        let r = (l.angular_radius / 180.0).clamp(0.0, 1.0);
        let length = 1.0 - 0.9 * (std::f32::consts::PI * r).cos();
        let (u, colour) = match (d.flags.fog_light_from_floating_shadow, sun) {
            (true, Some((dir, intensity))) => ([-dir[0], -dir[1], -dir[2]], [intensity[0] * l.tint[0], intensity[1] * l.tint[1], intensity[2] * l.tint[2]]),
            _ => {
                let (p, y) = (l.pitch.to_radians(), l.yaw.to_radians());
                ([p.cos() * y.cos(), p.cos() * y.sin(), p.sin()], l.tint.map(|c| c * l.intensity))
            }
        };
        for k in 0..3 {
            light.direction[k] += w * length * u[k];
            light.colour[k] += w * colour[k];
        }
        light.angular_falloff_steepness += w * l.angular_falloff_steepness / total_w;
        light.distance_falloff_steepness += w * l.distance_falloff_steepness / total_w;
        light.nearby_cutoff_percentage += w * l.nearby_cutoff_percentage / total_w;
    }
    out.fog_light = any.then_some(light);
    out
}

/// The screen fog's constants (1-h4 §5.2).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Halo4ScreenFogConstants {
    /// −1 with neither sky nor ground; else bit 0 separate (not mixed), bit
    /// 1 function tables, bit 2 fog light.
    pub fog_type: i32,
    /// `s_atmosphere_constant_0…_3`.
    pub lut: [[f32; 4]; 4],
    /// Table generation: sky, ground, ceiling `(colour, thickness′)` and
    /// `(fog height, base height, falloff end, distance bias)`.
    pub layers: [[[f32; 4]; 2]; 3],
    /// Applying with the fog light: `(dir, radius scale)`, `(colour, radius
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
        let big_d = if t <= 1e-6 { 100.0 } else { 9.966 / t };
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
    let a = (z_ceil - z_floor).log2();
    let bb = (z_mid - z_floor).log2() - a;
    let coeff_b = -bb;
    let y = -a / bb;
    out.lut = [
        [max_dist, 1.0 / max_dist, z_floor, z_ceil],
        [2f32.powf(y), coeff_b, camera_z.clamp(z_floor, z_ceil), z_mid],
        [1.0 / coeff_b, y, 2f32.powf(-y), (1.0 / coeff_b).log2()],
        [1.0 / (z_ceil - z_mid), -z_mid / (z_ceil - z_mid), 1.0 / (z_mid - z_floor), -z_floor / (z_mid - z_floor)],
    ];
    for (slot, l) in [&b.sky, &b.ground, &b.ceiling].into_iter().enumerate() {
        out.layers[slot] = [[l.color[0], l.color[1], l.color[2], actual_thickness(l.thickness)], [l.fog_height, l.base_height, l.falloff_end, b.distance_bias]];
    }
    out.fog_type = i32::from(!mixed) | if b.functions { 2 } else { 0 };
    if let Some(l) = &b.fog_light {
        let len = (l.direction[0] * l.direction[0] + l.direction[1] * l.direction[1] + l.direction[2] * l.direction[2]).sqrt();
        let c = (len - 1.0) / -0.9;
        let scale = 1.0 / (1.001 - c);
        out.fog_light = Some([
            [l.direction[0], l.direction[1], l.direction[2], scale],
            [l.colour[0], l.colour[1], l.colour[2], -c * scale],
            [l.angular_falloff_steepness, l.distance_falloff_steepness, 1.0 / (l.nearby_cutoff_percentage - 1.0), 0.0],
        ]);
        out.fog_type |= 4;
    }
    out
}

/// A level's atmosphere: globals, palette (each tag read once and fixed
/// up), dumplings.
#[derive(Debug, Clone, Default)]
pub struct Halo4Atmosphere {
    pub globals: Option<TagRef>,
    /// `(name, settings index)` per palette entry.
    pub palette: Vec<(Option<String>, Option<usize>)>,
    pub settings: Vec<(TagRef, Halo4AtmosphereFog)>,
    pub dumplings: Vec<AtmosphereDumpling>,
}

impl Halo4Atmosphere {
    /// One view's weights, blend and constants: `cluster` is the camera
    /// cluster's `atmosphere index`, `sun` the camera BSP's baked sun.
    pub fn sample(&self, cluster: Option<u16>, camera: RealPoint3d, sun: Option<([f32; 3], [f32; 3])>) -> (Vec<(u16, f32)>, Halo4FogBlend, Halo4ScreenFogConstants) {
        let weights = halo4_atmosphere_weights(self.globals.is_some(), self.palette.len(), &self.dumplings, cluster, camera);
        let settings: Vec<(&Halo4AtmosphereFog, f32)> =
            weights.iter().filter_map(|(i, w)| self.palette.get(usize::from(*i)).and_then(|(_, s)| *s).map(|s| (&self.settings[s].1, *w))).collect();
        let blend = halo4_atmosphere_blend(&settings, camera.z, sun);
        let constants = halo4_screen_fog_constants(&blend, camera.z);
        (weights, blend, constants)
    }
}

/// The scenario's `atmosphere globals` (the root's: one-element and root
/// fields merge in place, root wins) and its `atmosphere` palette and
/// `atmosphere dumplings` appended over the scenario tree in pre-order (the
/// child merge, 1-h4 §10.5). `layers` are the root then each merged child.
pub fn halo4_atmosphere_load(p: &mut dyn TagProvider, layers: &[TagFile], warnings: &mut Vec<String>) -> Halo4Atmosphere {
    let mut out = Halo4Atmosphere::default();
    let mut raw: Vec<(Option<String>, Option<TagRef>)> = Vec::new();
    for (k, t) in layers.iter().enumerate() {
        let root = t.root();
        if k == 0 || out.globals.is_none() {
            out.globals = out.globals.take().or_else(|| tag_ref_field(&root, "atmosphere globals"));
        }
        if let Some(b) = root.field("atmosphere").and_then(|f| f.as_block()) {
            raw.extend(b.iter().map(|e| (e.read_string_id("name"), tag_ref_field(&e, "atmosphere"))));
        }
        if let Some(b) = root.field("atmosphere dumplings").and_then(|f| f.as_block()) {
            out.dumplings.extend(b.iter().map(|e| atmosphere_dumpling_read(&e)));
        }
    }
    let mut seen: HashMap<String, Option<usize>> = HashMap::new();
    for (name, tag) in raw {
        let setting = tag.as_ref().and_then(|r| {
            *seen.entry(r.path.to_ascii_lowercase()).or_insert_with(|| match p.read_tag(&r.group, &r.path) {
                Ok(t) => {
                    let mut d = halo4_atmosphere_fog_read(t.root());
                    halo4_atmosphere_fog_postprocess(&mut d);
                    out.settings.push((r.clone(), d));
                    Some(out.settings.len() - 1)
                }
                Err(e) => {
                    warnings.push(format!("atmosphere {} {}: {e}", r.group, r.path));
                    None
                }
            })
        });
        out.palette.push((name, setting));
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

    #[test]
    fn weights_fall_to_the_cluster_then_entry_zero() {
        // No globals: nothing.
        assert!(halo4_atmosphere_weights(false, 3, &[], Some(2), RealPoint3d::default()).is_empty());
        // The camera cluster's entry takes all without dumplings.
        assert_eq!(halo4_atmosphere_weights(true, 3, &[], Some(2), RealPoint3d::default()), vec![(2, 1.0)]);
        // A cluster with none: entry 0 (Reach's rule adds 1e-4; Halo 4's does not).
        assert_eq!(halo4_atmosphere_weights(true, 3, &[], None, RealPoint3d::default()), vec![(0, 1.0)]);
        assert_eq!(halo4_atmosphere_weights(true, 1, &[], Some(2), RealPoint3d::default()), vec![(0, 1.0)]);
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
        // Both layers stay enabled after the swap, so the ceiling stays.
        assert!(d.flags.ceiling);
        let mut f = fog(0.5, 0.0, 10.0);
        f.ground.has_function = true;
        f.flags.ceiling = true;
        f.ceiling.thickness = 1.0;
        halo4_atmosphere_fog_postprocess(&mut f);
        assert!(!f.flags.ceiling && f.ceiling.thickness == 0.0, "a function drops the ceiling");
        assert!((f.ground.thickness - 996.58 / 200.0).abs() < 1e-4);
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
