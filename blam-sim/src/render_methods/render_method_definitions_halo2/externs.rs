//! The values a Halo 2 pass's `source extern` takes at runtime for a level
//! draw (`rasterizer_get_value_extern`): an object's lighting record and the
//! view's fog (from Baboon's next/games/halo2/level). Binding them is the
//! renderer's.

use crate::render::render_objects_static_lighting_halo2::Halo2RenderLighting;
use crate::scenario::scenario_fog_halo2::Halo2RenderFog;

/// An object lighting extern's value (2-h2-placed §2.1, `rasterizer_get_
/// value_extern`) for `record`; `None` is the NULL record structure draws
/// with: black colours and vectors, `env brightness` 1. The direct,
/// indirect, specular and ambient scales are 1 and the shader's ambient bias
/// 0 `[inferred: their globals were not read]`; `GLOBAL lightmap shadow
/// darkening` is `M 0xEB9CAC` = 1. `None` for any other extern.
pub fn object_extern_value(name: &str, record: Option<&Halo2RenderLighting>, specular_brightness: f32) -> Option<[f32; 4]> {
    let clamp = |c: [f32; 3]| c.map(|v| v.clamp(0.0, 1.0));
    let rgb = |c: [f32; 3]| [c[0], c[1], c[2], 1.0];
    let luminance = |c: [f32; 3]| (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]).clamp(0.0, 1.0);
    if name == "GLOBAL lightmap shadow darkening" {
        return Some([1.0; 4]);
    }
    let Some(r) = record else {
        return match name {
            "LIGHTMAP object env brightness" => Some([1.0; 4]),
            _ if name.starts_with("LIGHTMAP object") => Some([0.0, 0.0, 0.0, 1.0]),
            _ => None,
        };
    };
    Some(match name {
        "LIGHTMAP object direct vector" => rgb(r.primary_direction),
        "LIGHTMAP object direct color" => rgb(r.primary_color),
        "LIGHTMAP object indirect vector" => rgb(r.secondary_direction),
        "LIGHTMAP object indirect color" => rgb(r.secondary_color),
        "LIGHTMAP object specular color" => rgb(clamp(r.primary_color.map(|c| c * specular_brightness))),
        "LIGHTMAP object specular color times one half" => rgb(clamp(r.primary_color.map(|c| c * specular_brightness * 0.5))),
        "LIGHTMAP object ambient color" | "LIGHTMAP object ambient factor" => rgb(clamp(r.ambient)),
        "LIGHTMAP object env brightness" => [luminance(std::array::from_fn(|i| r.ambient[i] + r.primary_color[i])); 4],
        _ => return None,
    })
}

/// A `FOG …` extern's value for `fog` (3-h2-carryover §2.3's table: the
/// colours, their `adj` × density, the densities, the two blends and the
/// planar eye density with their `adj` / `adj inv`); `None` for any other.
/// The sky fog's density is its alpha `[inferred]`.
pub fn fog_extern_value(name: &str, fog: &Halo2RenderFog) -> Option<[f32; 4]> {
    let (d1, d2, dp) = (fog.atmospheric.max_density, fog.secondary.max_density, fog.planar.max_density);
    let (b, a, e) = (fog.planar.atmospheric_planar_blend, fog.atmospheric_secondary_blend, fog.planar.eye_density);
    let color = |c: [f32; 3], scale: f32| [c[0] * scale, c[1] * scale, c[2] * scale, 1.0];
    Some(match name {
        "FOG atmospheric color" => color(fog.atmospheric.color, 1.0),
        "FOG atmospheric color adj" => color(fog.atmospheric.color, d1),
        "FOG secondary color" => color(fog.secondary.color, 1.0),
        "FOG secondary color adj" => color(fog.secondary.color, d2),
        "FOG sky color" => color(fog.sky_fog_color, 1.0),
        "FOG sky color adj" => color(fog.sky_fog_color, fog.sky_fog_alpha),
        "FOG planar color" => color(fog.planar.color, 1.0),
        "FOG planar color adj" => color(fog.planar.color, dp),
        "FOG atmospheric max density" => [d1; 4],
        "FOG secondary max density" => [d2; 4],
        "FOG planar max density" => [dp; 4],
        "FOG sky density" => [fog.sky_fog_alpha; 4],
        "FOG atmospheric-planar blend" => [b; 4],
        "FOG atmospheric-planar blend adj" => [b * d1; 4],
        "FOG atmospheric-planar blend adj inv" => [(1.0 - b) * dp; 4],
        "FOG atmospheric-secondary blend" => [a; 4],
        "FOG atmospheric-secondary blend adj" => [a * d1; 4],
        "FOG atmospheric-secondary blend adj inv" => [(1.0 - a) * d2; 4],
        "FOG planar eye density" => [e; 4],
        "FOG planar eye density adj" => [e * dp; 4],
        "FOG planar eye density adj inv" => [(1.0 - e) * dp; 4],
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The NULL record: black colours and vectors, `env brightness` 1. An
    /// object's record fills them (the control: they differ); unknown
    /// externs are not filled.
    #[test]
    fn object_externs_follow_the_record() {
        assert_eq!(object_extern_value("LIGHTMAP object direct color", None, 1.0), Some([0.0, 0.0, 0.0, 1.0]));
        assert_eq!(object_extern_value("LIGHTMAP object env brightness", None, 1.0), Some([1.0; 4]));
        let record = Halo2RenderLighting::render_default();
        assert_eq!(object_extern_value("LIGHTMAP object direct color", Some(&record), 1.0), Some([0.12, 0.12, 0.12, 1.0]));
        let half = object_extern_value("LIGHTMAP object specular color times one half", Some(&record), 2.0).unwrap();
        assert!((half[0] - 0.12).abs() < 1e-6);
        let env = object_extern_value("LIGHTMAP object env brightness", Some(&record), 1.0).unwrap();
        assert!((env[0] - 0.21).abs() < 1e-5, "{env:?}");
        assert_eq!(object_extern_value("OBJECT change color primary", Some(&record), 1.0), None);
    }
}
