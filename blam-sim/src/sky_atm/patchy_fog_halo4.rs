//! What Halo 4's atmosphere blend ([`atmosphere_fog_halo4`]) leaves to other
//! passes of a view: patchy fog, volume fog, light shafts, and the fog light as
//! the shafts take it. The patchy fog's sheets themselves are every game's
//! ([`patchy_fog`]).
//!
//! Addresses: M = MCC `halo4_tag_test.exe`, X = the symbolled 360
//! `midnight_tag_debug.xex` (2013-01-14).
//!
//! [`atmosphere_fog_halo4`]: super::atmosphere_fog_halo4
//! [`patchy_fog`]: super::patchy_fog
//!
//! # Tag load (`atmosphere_fog` fix-ups, M `0x140886870`)
//!
//! A tag below version 8 first gets the values of the fields that came later
//! (Sapien `0x140C088E0`, Halo 2 Anniversary `0x140C07380`): up to version 1
//! both patchy tints and the patchy `Intensity` 1; up to 5 the volume fog
//! color 0.5 each and its intensity 0.25; up to 6 the light shaft tint 1, its
//! intensity 0, decay rate 0.12, maximum screen distance 100 and sample density
//! 2; up to 7 the minimum caster distance 100.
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
//! For the view's weighted settings
//! ([`setting_weights`](super::atmosphere::setting_weights)):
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

// Terms are indexed as the engine's loops index them.
#![allow(clippy::needless_range_loop)]

use blam_tags::TagStruct;
use blam_tags::math::real_math::distance;

use super::atmosphere_fog_halo4::Halo4Atmosphere;
use super::patchy_fog::PatchyFogGlobals;
use crate::tag_files::Tags;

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

/// Read a `fogg` root's extras and apply the tag load's fix-ups (module
/// doc).
pub fn halo4_fog_extras_read(root: TagStruct<'_>) -> Halo4FogExtras {
    let has = |option: &str| root.has_flag("Flags", option);
    let sub = |name: &str| root.field(name).and_then(|f| f.as_struct());
    let wind = root.read_vec3("Wind direction");
    let mut out = Halo4FogExtras {
        patchy: Halo4PatchyFog {
            sheet_density: root.real("Sheet density"),
            tint: root.rgb("Color tint"),
            tint_inner: root.rgb("Color tint inner"),
            intensity: root.real("Intensity"),
            full_intensity_height: root.real("Full intensity height"),
            half_intensity_height: root.real("Half intensity height"),
            wind: [wind.i, wind.j, wind.k],
            reference_plane_height: root.real("Reference plane height"),
        },
        ..Halo4FogExtras::default()
    };
    if let Some(v) = sub("volume fog") {
        out.volume = Halo4VolumeFog { color: v.rgb("volume fog color"), intensity: v.real("volume fog color intensity") };
    }
    if let Some(s) = sub("light shaft") {
        out.shaft = Halo4LightShaft {
            tint: s.rgb("light shaft tint color"),
            intensity: s.real("light shaft intensity"),
            decay: s.real("light shaft decay rate"),
            maximum_screen_distance: s.real("maximum screen distance"),
            sample_density: s.real("sample density"),
            minimum_caster_distance: s.real("minimum caster distance"),
        };
    }
    if let Some(l) = sub("fog light") {
        out.fog_light_angles = [l.real("pitch angle"), l.real("yaw angle"), l.real("angular radius")];
        out.fog_light_tint = l.rgb("tint color");
        out.fog_light_intensity = l.real("tint color intensity");
    }
    out.fog_light_from_floating_shadow = has("Use Floating Shadow for Fog Light");
    raise_version(&mut out, root.int("Version"));
    halo4_fog_extras_postprocess(&mut out, has("Patchy Fog Enabled"), has("Fog Light Enabled"));
    out
}

/// The load step's first part: what a tag saved before the fields existed
/// holds in them (module doc).
fn raise_version(d: &mut Halo4FogExtras, version: i64) {
    if version <= 1 {
        d.patchy.tint = [1.0; 3];
        d.patchy.tint_inner = [1.0; 3];
        d.patchy.intensity = 1.0;
    }
    if version <= 5 {
        d.volume = Halo4VolumeFog { color: [0.5; 3], intensity: 0.25 };
    }
    if version <= 6 {
        d.shaft.tint = [1.0; 3];
        d.shaft.intensity = 0.0;
        d.shaft.decay = 0.12;
        d.shaft.maximum_screen_distance = 100.0;
        d.shaft.sample_density = 2.0;
    }
    if version <= 7 {
        d.shaft.minimum_caster_distance = 100.0;
    }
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
    /// Color (+252), divided by the same participating weight.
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

/// A level's inputs of these passes: the patchy fog's globals and each
/// setting's extras, by [`Halo4Atmosphere::settings`]' index.
#[derive(Debug, Clone, Default)]
pub struct Halo4PatchyFogLevel {
    pub globals: Option<PatchyFogGlobals>,
    pub extras: Vec<Halo4FogExtras>,
}

impl Halo4PatchyFogLevel {
    /// The extras of a view with these `weights` of palette rows; `sun` is the
    /// camera BSP's baked sun as `(direction of travel, color)`.
    pub fn sample(&self, atmosphere: &Halo4Atmosphere, weights: &[(u16, f32)], sun: Option<([f32; 3], [f32; 3])>) -> Halo4FogExtrasBlend {
        if atmosphere.globals.is_none() || atmosphere.palette.is_empty() {
            return halo4_fog_extras_blend(&[], sun);
        }
        // `AccumFog`'s caller adds to +100 before it looks for the tag: a
        // palette row without a fog tag still counts in the total.
        let empty = Halo4FogExtras::default();
        let settings: Vec<(&Halo4FogExtras, f32)> =
            weights.iter().map(|&(row, weight)| (atmosphere.setting_of(row).and_then(|index| self.extras.get(index)).unwrap_or(&empty), weight)).collect();
        halo4_fog_extras_blend(&settings, sun)
    }
}

/// The scenario's `atmosphere globals` and every setting's extras.
pub fn halo4_patchy_fog_load(tags: &Tags, atmosphere: &Halo4Atmosphere) -> Halo4PatchyFogLevel {
    let extras = atmosphere
        .settings
        .iter()
        .map(|(reference, _)| tags.noted(tags.runtime::<super::atmosphere_fog_halo4::Halo4FogTag>(reference, &()))
            .map_or_else(Halo4FogExtras::default, |fog| fog.extras))
        .collect();
    Halo4PatchyFogLevel { globals: PatchyFogGlobals::read(tags, atmosphere.globals.as_ref()), extras }
}

/// A volume fog part's `ps_material_generic_parameters[0]`: `(max(0, d − r), d,
/// d − r)`, `d` the eye's distance to the sphere's center
/// (`render_instance_part`).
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

    #[test]
    fn an_old_tag_gets_the_values_of_later_fields() {
        let authored = Halo4FogExtras {
            patchy: Halo4PatchyFog { tint: [0.2; 3], tint_inner: [0.4; 3], intensity: 3.0, ..Halo4PatchyFog::default() },
            volume: Halo4VolumeFog { color: [0.7; 3], intensity: 0.75 },
            shaft: Halo4LightShaft { tint: [0.1; 3], intensity: 5.0, minimum_caster_distance: 25.0, ..Halo4LightShaft::default() },
            ..Halo4FogExtras::default()
        };
        let legacy_patchy = Halo4PatchyFog { tint: [1.0; 3], tint_inner: [1.0; 3], intensity: 1.0, ..authored.patchy };
        let legacy_volume = Halo4VolumeFog { color: [0.5; 3], intensity: 0.25 };
        let legacy_shaft = Halo4LightShaft {
            tint: [1.0; 3], intensity: 0.0, decay: 0.12, maximum_screen_distance: 100.0, sample_density: 2.0, minimum_caster_distance: 100.0,
        };
        let shaft_v7 = Halo4LightShaft { minimum_caster_distance: 100.0, ..authored.shaft };
        for (version, patchy, volume, shaft) in [
            (1, legacy_patchy, legacy_volume, legacy_shaft),
            (2, authored.patchy, legacy_volume, legacy_shaft),
            (5, authored.patchy, legacy_volume, legacy_shaft),
            (6, authored.patchy, authored.volume, legacy_shaft),
            (7, authored.patchy, authored.volume, shaft_v7),
            (8, authored.patchy, authored.volume, authored.shaft),
        ] {
            let mut fog = authored;
            raise_version(&mut fog, version);
            assert_eq!(fog, Halo4FogExtras { patchy, volume, shaft, ..authored }, "version {version}");
        }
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
        use blam_tags_definitions::runtime::TagReference;

        let atmosphere = Halo4Atmosphere {
            globals: Some(TagReference::default()),
            palette: vec![(None, None), (None, Some(0))],
            ..Halo4Atmosphere::default()
        };
        let level = Halo4PatchyFogLevel {
            extras: vec![Halo4FogExtras { fog_light_intensity: 1.0, fog_light_from_floating_shadow: true, ..Halo4FogExtras::default() }],
            ..Halo4PatchyFogLevel::default()
        };
        let sun = ([-1.0, 0.0, 0.0], [2.0, 1.0, 0.5]);
        let blend = level.sample(&atmosphere, &[(1, 0.5), (0, 0.5)], Some(sun));
        assert_eq!(blend.fog_light_weight, 0.5);
        assert_eq!(blend.fog_light_colour, sun.1);
        assert_eq!(blend.fog_light_sun_weight, 0.5);
    }

    #[test]
    fn redoubt_and_forge_ravine_fog_lights_keep_their_authored_and_baked_weights() {
        use crate::tag_files::test_kits::kit;
        use blam_tags::game::GameId;

        let Some(kit) = kit(GameId::Halo4) else {
            eprintln!("Redoubt/Forge Ravine fog fixture skipped (no Halo 4 kit)");
            return;
        };
        let tags = kit.tags();
        let load = |path: &str| {
            let tag = tags.tag((b"fogg", path)).expect("installed fog tag");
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

    /// The part constants are `(max(0, d − r), d, d − r)`; inside the
    /// sphere the first is 0 (the control: outside it is the gap).
    #[test]
    fn part_distances_follow_render_instance_part() {
        let sphere = blam_tags::math::real_math::BoundingSphere { center: [10.0, 0.0, 0.0], radius: 4.0 };
        assert_eq!(part_distances([0.0; 3], &sphere), [6.0, 10.0, 6.0, 0.0]);
        assert_eq!(part_distances([9.0, 0.0, 0.0], &sphere), [0.0, 1.0, -3.0, 0.0]);
    }

    /// Inside: within radius + near of the center and the near of the box;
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
