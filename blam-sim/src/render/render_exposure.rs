//! Effect-lighting probes for Reach, Halo 4 and Halo 2 Anniversary.

/// `final_composite_base`'s factor on the lit target and on the bloom.
pub const REACH_DARK_MULTIPLIER: f32 = 8.0;

/// Halo 3's `get_render_exposure` at no stops and a white point of one.
pub const H3_RENDER_EXPOSURE: f32 = super::camera_fx_settings::WHITE_POINT_SCALE;

/// `c_geometry_sampler::m_default_lightprobe_sample` (MCC 0x14201E920, the
/// 360's 0x8527C000, the same floats): its dual vMF, as
/// `set_lightmap_vmf_constants` copies it into `p_lighting_constant_0..3`.
/// Each lobe is a direction with its analytical mask, then a colour with its
/// bandwidth, the lookup table's row.
pub const DEFAULT_DUAL_VMF: [[f32; 4]; 4] = [
    [-0.045971, -0.25616, 0.965541, 1.0],
    [1.754306, 1.543852, 2.033247, 0.294311],
    [-0.174406, -0.984354, 0.025111, 1.0],
    [0.289907, 0.122187, 0.0, 0.996935],
];

/// The same sample's analytical light (+76), directional: the light
/// `convert_light_for_object_lighting` hands on with no level.
#[allow(
    clippy::approx_constant,
    reason = "a sampled direction, not 1/√2; the constant's bits differ"
)]
pub const DEFAULT_LIGHT_DIRECTION: [f32; 3] =
    [-0.122788, -0.696364, 0.707107];
pub const DEFAULT_LIGHT_COLOR: [f32; 3] =
    [4.659558, 3.947189, 3.600812];

/// `effect_lightprobe_setup_lighting_constants` (the 360's 0x82ED2E90, MCC
/// sub_1405CE3C0) of the default sample, which
/// `effect_lightprobe_get_geometry_sample` returns with no level: what a lit
/// particle's `v_lighting_constant_0..3` and `p_lighting_constant_0..3` hold.
/// Effects sample the probe, so the preview's turning of the object's light
/// does not reach them [inferred: with no level, the default sample unturned].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProbeParticleLight {
    /// `get_bright_direction` (0x8273F890): the analytical light's direction.
    pub direction: [f32; 3],
    /// `get_bright_color` (0x8273F8C0): `(c1·c1.w + c3 + c2.w²·L) / π`.
    pub bright: [f32; 3],
    /// `get_dark_color` (0x8273FA00): `(c3 + c1·(1 − c1.w)) / π`.
    pub dark: [f32; 3],
    /// `convert_to_ambient(…, true)` (0x8273FAF8): `(c1 + c3 + c2.w·L) · 0.5 / π`.
    pub ambient: [f32; 3],
}

impl ProbeParticleLight {
    /// A geometry sample's, from its dual vMF's colours (`c1`, `c3`), their
    /// masks and its analytical light (`direction`, colour `L`).
    pub fn of_sample(dual_vmf: &[[f32; 4]; 4], direction: [f32; 3], light: [f32; 3]) -> Self {
        use std::f32::consts::PI;
        let [_, first, second, third] = *dual_vmf;
        Self {
            direction,
            bright: std::array::from_fn(|at| {
                (first[at] * first[3] + third[at] + second[3] * second[3] * light[at]) / PI
            }),
            dark: std::array::from_fn(|at| (third[at] + first[at] * (1.0 - first[3])) / PI),
            ambient: std::array::from_fn(|at| {
                (first[at] + third[at] + second[3] * light[at]) * 0.5 / PI
            }),
        }
    }

    /// `effect_lightprobe_get_lightmap_tint_rgbe` (the 360's 0x82ED2F38, MCC
    /// sub_1405CE1B0), as `tint from lightmap` comes out in `default_vs`:
    /// the ambient over its exponent in 255ths of a stop (of at most one),
    /// back up by it as `initial.rgb · exp2(initial.w)`. The colour goes out
    /// as an `argb_color`, so it holds at most 1 \[inferred\].
    /// `s_lightmap_sample::get_intensity(…, true)` (the 360's 0x8273F820):
    /// the ambient's luminance, `0.3 r + 0.59 g + 0.11 b`, which a cheap
    /// emitter's lighting packs (`effects_submit_cheap_attachments`).
    pub fn intensity(&self) -> f32 {
        self.ambient[0] * 0.3 + self.ambient[1] * 0.59 + self.ambient[2] * 0.11
    }

    pub fn lightmap_tint(&self) -> [f32; 3] {
        let ambient = self.ambient;
        let brightest = ambient[0].max(ambient[1]).max(ambient[2]).max(1e-4);
        let exponent = (brightest.log2().clamp(0.0, 1.0) * 255.0).floor() / 255.0;
        ambient.map(|channel| (channel * 2f32.powf(-exponent)).min(1.0) * 2f32.powf(exponent))
    }
}

/// The default sample's [`ProbeParticleLight`].
pub fn probe_particle_light() -> ProbeParticleLight {
    ProbeParticleLight::of_sample(&DEFAULT_DUAL_VMF, DEFAULT_LIGHT_DIRECTION, DEFAULT_LIGHT_COLOR)
}

/// The default sample's [`ProbeParticleLight::lightmap_tint`].
#[cfg(any(test, feature = "test-support"))]
pub fn probe_lightmap_tint() -> [f32; 3] {
    probe_particle_light().lightmap_tint()
}

/// What marks a set's ten lighting constants as an effect lightprobe's
/// [`ProbeParticleLight`] ([`pack_probe_lighting`]) rather than a Halo 3
/// probe's `ravi_constants`: row 9's w, a value no packed SH coefficient
/// takes (bits compared, -3.4e38).
const PROBE_MARK: u32 = 0xFF7F_BEEF;

/// An effect lightprobe's light as a set's ten lighting constants (rows 0–3:
/// direction, bright, dark, ambient; row 9's w the mark), so it reaches both
/// the vertices (`ParticleDraw::lighting`) and the level's particle block.
pub fn pack_probe_lighting(light: &ProbeParticleLight) -> [[f32; 4]; 10] {
    let row = |v: [f32; 3]| [v[0], v[1], v[2], 0.0];
    let mut rows = [[0.0; 4]; 10];
    rows[0] = row(light.direction);
    rows[1] = row(light.bright);
    rows[2] = row(light.dark);
    rows[3] = row(light.ambient);
    rows[9][3] = f32::from_bits(PROBE_MARK);
    rows
}

/// The lightprobe a set's constants carry ([`pack_probe_lighting`]), else the
/// default sample's (an object with no level around it).
pub fn probe_of_lighting(lighting: &[[f32; 4]; 10]) -> ProbeParticleLight {
    if lighting[9][3].to_bits() != PROBE_MARK {
        return probe_particle_light();
    }
    let xyz = |row: [f32; 4]| [row[0], row[1], row[2]];
    ProbeParticleLight { direction: xyz(lighting[0]), bright: xyz(lighting[1]), dark: xyz(lighting[2]), ambient: xyz(lighting[3]) }
}

// ---------------------------------------------------------------------------
// Halo 4's effect lightprobe

/// `effect_lightprobe_setup_lighting_constants` (X 0x82A13950): the four
/// vectors a lit Halo 4 particle (`LightingPerParticle` / `LightingSmooth`,
/// `set_particle_lightmap_lit` in `c_particle_definition::postprocess` X
/// 0x831F0A18) reads at VS 252 / PS 204 (`vsLighting*`, `psLighting*`), from
/// its effect's lightprobe sample (`sample`; `None` lights as
/// `s_lightmap_sample::SetDefaultLighting`). With the sample's dual vMF `v`
/// (`s_lightmap_sample` floats 0–15) and its analytic light (floats 16–21,
/// `s_analytical_light::clear`: up and black when there is none):
///
/// - bright direction: the analytic light's vector (`get_bright_direction`
///   X 0x82B61550);
/// - bright colour: `(v1·v0.w + v3 + v3.w·analytic) / π` (`get_bright_color`
///   X 0x829C5448);
/// - dark colour: `(v3 + v1·(1 − v0.w)) / π` (`get_dark_color` X 0x82B61458);
/// - ambient: a pure air-probe sample's SH DC terms plus `v1.w·analytic`
///   (`ConvertAirProbeSampleToAmbient` X 0x834E0288), else `v0.w·v1 + v2.w·v3
///   + v1.w·analytic` (`ConvertLinearSHToAmbient(.., true)` X 0x82B4C8A0).
///
/// Every `w` is 0 (the constant block is zeroed first).
pub fn effect_lighting_constants(sample: Option<&crate::geometry::geometry_sampling_halo4::Halo4Sample>) -> [[f32; 4]; 4] {
    use crate::scenario::scenario_lightmap_halo4::DEFAULT_LIGHTING;
    let vmf = sample.map_or(DEFAULT_LIGHTING, |s| s.vmf);
    let (direction, analytic) = sample.and_then(|s| s.analytic).map_or(([0.0, 0.0, 1.0], [0.0; 3]), |light| (light.vector, light.colour));
    let rgb = |row: usize| [vmf[row][0], vmf[row][1], vmf[row][2]];
    let (c0, c1) = (rgb(1), rgb(3));
    let pi = std::f32::consts::PI;
    let bright: [f32; 3] = std::array::from_fn(|k| (c0[k] * vmf[0][3] + c1[k] + vmf[3][3] * analytic[k]) / pi);
    let dark: [f32; 3] = std::array::from_fn(|k| (c1[k] + c0[k] * (1.0 - vmf[0][3])) / pi);
    let ambient: [f32; 3] = match sample.filter(|s| s.pure_air_probe) {
        Some(s) => std::array::from_fn(|k| s.sh[k][0] + vmf[1][3] * analytic[k]),
        None => std::array::from_fn(|k| vmf[0][3] * c0[k] + vmf[2][3] * c1[k] + vmf[1][3] * analytic[k]),
    };
    let w = |v: [f32; 3]| [v[0], v[1], v[2], 0.0];
    [w(direction), w(bright), w(dark), w(ambient)]
}

/// `s_lightmap_sample::get_intensity(sample, true)` (MCC 0x1408E71A0), as
/// `EffectsSubmitCheapAttachment` (MCC 0x14036B960) reads the effect
/// lightprobe's for a `cpem` part: with the sample's dual
/// vMF `v` and analytic colour `a`, per channel `v0.w·v1 + v2.w·v3 + v1.w·a`,
/// weighed 0.3, 0.59, 0.11. `None` reads the default lighting (as
/// [`effect_lighting_constants`]).
pub fn effect_probe_intensity(sample: Option<&crate::geometry::geometry_sampling_halo4::Halo4Sample>) -> f32 {
    let rgb = effect_probe_color(sample);
    rgb[0] * 0.3 + rgb[1] * 0.59 + rgb[2] * 0.11
}

/// The colour [`effect_probe_intensity`] weighs, `v0.w·v1 + v2.w·v3 + v1.w·a`
/// (Halo 4 Sapien 0x140C51440 with its analytic flag set). `None` reads the
/// default lighting.
pub fn effect_probe_color(sample: Option<&crate::geometry::geometry_sampling_halo4::Halo4Sample>) -> [f32; 3] {
    use crate::scenario::scenario_lightmap_halo4::DEFAULT_LIGHTING;
    let vmf = sample.map_or(DEFAULT_LIGHTING, |s| s.vmf);
    let analytic = sample.and_then(|s| s.analytic).map_or([0.0; 3], |light| light.colour);
    std::array::from_fn(|k| vmf[0][3] * vmf[1][k] + vmf[2][3] * vmf[3][k] + vmf[1][3] * analytic[k])
}

/// `effect_lightprobe_get_lightmap_tint_rgbe` (Halo 4 Sapien 0x1409B7EA0) of
/// a sample's [`effect_probe_color`], as `[r, g, b, e]`, the order a
/// profile's initial colour is packed in (`[1, 1, 1, 0]` untinted): with `l`
/// the log2 of the brightest channel (at least 1e-4), `c = min(l, 1)`, and
/// `e = trunc(max(c, 0)·255)/255`, each channel times `2^(c − l − e)`, all
/// four held to 0..1. Decoded `rgb·2^e`: the colour brought to a brightness
/// of `2^c`, at most 2.
pub fn lightmap_tint_rgbe(color: [f32; 3]) -> [f32; 4] {
    let brightest = color[0].max(color[1]).max(color[2]).max(1e-4);
    let level = brightest.log2();
    let capped = level.min(1.0);
    let exponent = ((capped.max(0.0) * 255.0) as i32) as f32 / 255.0;
    let scale = (capped - level - exponent).exp2();
    let [r, g, b] = color.map(|channel| channel * scale);
    [r, g, b, exponent].map(|value| value.clamp(0.0, 1.0))
}

#[cfg(test)]
mod probe_tests {
    use crate::render::render_exposure::*;

    /// REACH-FX-AUDIT: an effect lightprobe packed into a set's lighting
    /// constants comes back whole, and the default sample's is the preview's
    /// probe. A darker sample (a shaded object's: its colours a tenth) lights
    /// a particle a tenth as bright, ambient and lightmap tint alike.
    /// Control: unmarked constants (a Halo 3 probe's `ravi_constants`, or
    /// none) read as the default sample.
    #[test]
    fn a_packed_lightprobe_comes_back_and_unmarked_constants_are_the_default() {
        let default = probe_particle_light();
        let mut dark = DEFAULT_DUAL_VMF;
        for row in [1, 3] {
            #[allow(clippy::needless_range_loop, reason = "the test reads as the rows and channels it scales")]
            for channel in 0..3 {
                dark[row][channel] *= 0.1;
            }
        }
        let shaded = ProbeParticleLight::of_sample(&dark, DEFAULT_LIGHT_DIRECTION, DEFAULT_LIGHT_COLOR.map(|c| c * 0.1));
        assert_eq!(probe_of_lighting(&pack_probe_lighting(&shaded)), shaded);
        for channel in 0..3 {
            assert!((shaded.ambient[channel] - default.ambient[channel] * 0.1).abs() < 1e-6);
        }
        assert!(shaded.lightmap_tint()[0] < default.lightmap_tint()[0]);
        assert_eq!(ProbeParticleLight::of_sample(&DEFAULT_DUAL_VMF, DEFAULT_LIGHT_DIRECTION, DEFAULT_LIGHT_COLOR), default);
        assert_eq!(probe_of_lighting(&[[0.0; 4]; 10]), default, "the control: unmarked constants");
        let luminance = default.ambient[0] * 0.3 + default.ambient[1] * 0.59 + default.ambient[2] * 0.11;
        assert!((default.intensity() - luminance).abs() < 1e-6 && (shaded.intensity() - luminance * 0.1).abs() < 1e-5, "`get_intensity`: the ambient's luminance");
        let mut sh = [[0.5; 4]; 10];
        sh[9][3] = -3.0e38;
        assert_eq!(probe_of_lighting(&sh), default, "the control: a near value is not the mark");
    }
}
