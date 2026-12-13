//! `shader_transparent_water`'s ripples, as MCC draws them (`haloce_mcc_sapien.exe`,
//! `rasterizer_dx9_water.c`, read through the IDA bridge):
//!
//! - **The ripple target** (`rasterizer_water_build_bumpmap`, `sub_622740`): once a
//!   frame, before the first water draws, target 8 (128 × 128, `B8G8R8A8_UNORM`, 4
//!   levels; `rasterizer_primary_targets_initialize`'s table) is drawn level by level,
//!   `min(ripple mipmap levels, 4)` of them, each a full quad of effect 104
//!   (`convolution.vsh`, `transparent_water_bumpmap_convolution.psh`) over the
//!   level. Ripple `k` (the first four; a missing one is zeros with `map repeats` 1)
//!   is bound to stage `k` as bitmap `map index` of `ripple maps`, wrapped and
//!   trilinear, and transformed by vertex c13+2k, c14+2k: `T = (repeats·u +
//!   offset.x + velocity·t·cos(angle), repeats·v + offset.y + velocity·t·sin(angle))`,
//!   `t` the frame's time in seconds (ticks / 30). Pixel c0.a, c1.a, c2.a are
//!   `c₀/(c₀+c₁)`, `c₂/(c₂+c₃)`, `(c₀+c₁)/(c₀+c₁+c₂+c₃)` of the contribution factors
//!   (a pair both 0 takes its second as 1); c3 is `(128/255, 128/255, 1, l/(L−1) ×
//!   fade factor)` at level `l` of `L` (`(…, 0)` when `L` ≤ 1).
//! - **The surface** (`rasterizer_water_draw`, `sub_623200`, the reflection pass):
//!   vertex c10 = `(ripple scale, ripple scale, cos A·V·t, sin A·V·t)` of the
//!   shader's own `ripple animation angle` `A` and `velocity` `V`
//!   (`transparent_water_reflection.vsh`: `T0 = uv × c10.xy + c10.zw`); the target
//!   on stage 0 wrapped, trilinear, `MaxLOD = L − 1`, `MipLODBias = min(log2(view
//!   height / 480) − ripple mipmap detail bias, 3)` (a global the binary never
//!   writes adds 0).
//!
//! wgpu targets here have no levels, so the reflection pass works the target out
//! where it reads it ([`WATER_RIPPLE_GLSL`]): its own level of detail from the
//! derivatives as the sampler's (`log2` of the larger texel step, plus the bias,
//! clamped to `[0, L − 1]`), the two levels' four bilinear texels each, and each
//! texel the convolution of the four ripples at its centre as the level's draw
//! samples them (the explicit level of detail its full quad gives, `log2(ripple
//! size × repeats / level side)`), stored to 8 bits as the target stores it. One
//! quirk is kept: the water draw leaves stage 0's `MaxLOD` at `L − 1` (nothing else
//! sets it), so ripple 0's level is capped there when the next frame builds the
//! target.
//!
//! Not ported: the game builds the target from the first water shader a frame
//! draws and every water samples it; here each water samples its own ripples (the
//! kit's levels have one water shader each). Ripple maps are bound as bitmap 0 of
//! `ripple maps` (every kit water's ripples use index 0).

use crate::effects::halo1::shader_animation::nonzero;
use blam_tags::TagStruct;

/// The levels the target holds (`RASTERIZER_TARGET_WATER_MAX_MIPMAP_LEVELS`).
pub const RIPPLE_TARGET_LEVELS: i16 = 4;
/// The first pixel register the ripples take in the reflection pass (its own
/// `c0`, `c1` are the tint and the fog flag).
pub const RIPPLE_FIRST_REGISTER: u32 = 2;
/// Registers `c2`..`c7`: four ripples, the weights and level count, the fade.
pub const RIPPLE_REGISTERS: u32 = 6;
/// No cap on a ripple stage's level of detail (D3D11's default `MaxLOD`).
pub const NO_LOD_CAP: f32 = 1000.0;

/// One element of `ripples`, as `rasterizer_water_build_bumpmap` copies it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CeRipple {
    pub contribution: f32,
    pub angle: f32,
    pub velocity: f32,
    pub offset: [f32; 2],
    pub repeats: f32,
}

impl CeRipple {
    /// A ripple the block does not hold: zeros, `map repeats` 1.
    pub const MISSING: Self = Self { contribution: 0.0, angle: 0.0, velocity: 0.0, offset: [0.0; 2], repeats: 1.0 };

    /// Its texture transform at `time`: `(repeats, u offset, v offset)`.
    pub fn transform(&self, time: f32) -> [f32; 3] {
        let moved = self.velocity * time;
        [self.repeats, moved * self.angle.cos() + self.offset[0], moved * self.angle.sin() + self.offset[1]]
    }
}

/// What the water's reflection pass works out each draw for its ripples.
#[derive(Debug, Clone, PartialEq)]
pub struct CeWaterRipples {
    pub ripples: [CeRipple; 4],
    /// `ripple scale` (0 → 1, the field's own default).
    pub scale: f32,
    /// `ripple animation angle` and `velocity`: the surface's scroll.
    pub angle: f32,
    pub velocity: f32,
    /// The target's levels drawn: `min(ripple mipmap levels, 4)`, at least 1.
    pub levels: i16,
    pub fade: f32,
    pub detail_bias: f32,
    /// The larger side of the ripple map, in texels.
    pub ripple_size: f32,
}

impl CeWaterRipples {
    /// The shader's ripples, its ripple map `ripple_size` texels on its larger side.
    pub fn read(root: TagStruct<'_>, ripple_size: f32) -> Self {
        let real = |name: &str| root.read_real(name).unwrap_or(0.0);
        let mut ripples = [CeRipple::MISSING; 4];
        if let Some(block) = root.field("ripples").and_then(|field| field.as_block()) {
            for (k, element) in block.iter().take(4).enumerate() {
                let offset = element.read_vec2("map offset");
                ripples[k] = CeRipple {
                    contribution: element.read_real("contribution factor").unwrap_or(0.0),
                    angle: element.read_real("animation angle").unwrap_or(0.0),
                    velocity: element.read_real("animation velocity").unwrap_or(0.0),
                    offset: [offset.i, offset.j],
                    // `ripples[ripple_index].map_repeats > 0`: 0 is the field's 1.
                    repeats: f32::from(element.read_int_any("map repeats").map_or(1, |n| n as i16).max(1)),
                };
            }
        }
        // `ripples[0].contibution_factor + ripples[1].contibution_factor > 0`: a pair
        // both at 0 takes its second as 1.
        for pair in [0, 2] {
            if ripples[pair].contribution == 0.0 && ripples[pair + 1].contribution == 0.0 {
                ripples[pair + 1].contribution = 1.0;
            }
        }
        let levels = root.read_int_any("ripple mipmap levels").map_or(1, |n| n as i16);
        Self {
            ripples,
            scale: nonzero(root.read_real("ripple scale"), 1.0),
            angle: real("ripple animation angle"),
            velocity: real("ripple animation velocity"),
            levels: levels.clamp(1, RIPPLE_TARGET_LEVELS),
            fade: real("ripple mipmap fade factor"),
            detail_bias: real("ripple mipmap detail bias"),
            ripple_size,
        }
    }

    /// The reflection pass's texture rows: `T0 = uv × scale + scroll` (the
    /// `Bumped` stage's rows 0 and 2).
    pub fn apply_rows(&self, rows: &mut [[f32; 4]; crate::render::render_globals_dx9::DX9_TEXTURE_ROWS], time: f32) {
        let moved = self.velocity * time;
        rows[0] = [1.0, 1.0, 0.0, 0.0];
        rows[2] = [self.scale, self.scale, moved * self.angle.cos(), moved * self.angle.sin()];
    }

    /// The value of pixel register `register` at `time`, if it is one of the ripples'.
    pub fn constant(&self, register: u32, time: f32) -> Option<[f32; 4]> {
        let index = register.checked_sub(RIPPLE_FIRST_REGISTER)?;
        let [c0, c1, c2, c3] = self.ripples.map(|ripple| ripple.contribution);
        Some(match index {
            0..=3 => {
                let [repeats, u, v] = self.ripples[index as usize].transform(time);
                // Stage 0 keeps the `MaxLOD` the water draw left on it.
                let cap = if index == 0 { f32::from(self.levels - 1) } else { NO_LOD_CAP };
                [repeats, u, v, cap]
            }
            4 => [c0 / (c0 + c1), c2 / (c2 + c3), (c0 + c1) / (c0 + c1 + c2 + c3), f32::from(self.levels)],
            5 => [self.fade, -self.detail_bias, self.ripple_size, f32::from(self.levels)],
            _ => return None,
        })
    }

    /// The registers it fills, with their values at time 0.
    pub fn constants(&self) -> Vec<(u32, [f32; 4])> {
        (RIPPLE_FIRST_REGISTER..RIPPLE_FIRST_REGISTER + RIPPLE_REGISTERS)
            .filter_map(|register| Some((register, self.constant(register, 0.0)?)))
            .collect()
    }
}

/// The pixel registers the ripples take (`c2`..`c7`).
pub fn water_ripple_registers() -> std::ops::Range<u32> {
    RIPPLE_FIRST_REGISTER..RIPPLE_FIRST_REGISTER + RIPPLE_REGISTERS
}

/// What the reflection pass reads in place of target 8 (see the module doc):
/// `ce_water_bump(uv)` returns the target's trilinear sample at `uv`. Its
/// registers: `c2`–`c5` ripple `k`'s `(repeats, u offset, v offset, level cap)`,
/// `c6` the convolution's three weights and the levels `L` the target was
/// built with, `c7` `(fade factor, −detail bias, ripple map size, levels)`, the
/// last two of the water drawing (its sampler's bias and `MaxLOD + 1`); `s0`
/// the ripple map; `u_view_size` the view.
/// The convolution is `transparent_water_bumpmap_convolution.psh`'s, line for line.
pub const WATER_RIPPLE_GLSL: &str = "uniform vec4 c2;
uniform vec4 c3;
uniform vec4 c4;
uniform vec4 c5;
uniform vec4 c6;
uniform vec4 c7;
uniform vec2 u_view_size;
vec4 ce_water_ripple(vec4 ripple, vec2 uv, float side) {
    float lod = min(max(log2(c7.z * ripple.x / side), 0.0), ripple.w);
    return 2.0 * textureLod(s0, uv * ripple.x + ripple.yz, lod) - 1.0;
}
vec4 ce_water_texel(vec2 uv, float level) {
    float side = 128.0 / exp2(level);
    vec4 t0 = ce_water_ripple(c2, uv, side);
    vec4 t1 = ce_water_ripple(c3, uv, side);
    vec4 t2 = ce_water_ripple(c4, uv, side);
    vec4 t3 = ce_water_ripple(c5, uv, side);
    vec4 r0 = mix(t0, t1, c6.x);
    vec4 r1 = mix(t2, t3, c6.y);
    r0 = (mix(r0, r1, c6.z) + 1.0) * 0.5;
    float fade = c6.w > 1.0 ? level / (c6.w - 1.0) * c7.x : 0.0;
    r0 = mix(r0, vec4(128.0 / 255.0, 128.0 / 255.0, 1.0, fade), fade);
    return floor(clamp(r0, 0.0, 1.0) * 255.0 + 0.5) / 255.0;
}
vec4 ce_water_level(vec2 uv, float level) {
    float side = 128.0 / exp2(level);
    vec2 p = uv * side - 0.5;
    vec2 base = floor(p);
    vec2 w = p - base;
    vec4 a = ce_water_texel((base + vec2(0.5, 0.5)) / side, level);
    vec4 b = ce_water_texel((base + vec2(1.5, 0.5)) / side, level);
    vec4 c = ce_water_texel((base + vec2(0.5, 1.5)) / side, level);
    vec4 d = ce_water_texel((base + vec2(1.5, 1.5)) / side, level);
    return mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
}
vec4 ce_water_bump(vec2 uv) {
    vec2 texels = uv * 128.0;
    float rho = max(length(dFdx(texels)), length(dFdy(texels)));
    float bias = min(log2(max(u_view_size.y, 1.0) / 480.0) + c7.y, 3.0);
    float top = max(c7.w - 1.0, 0.0);
    float lod = clamp(log2(rho) + bias, 0.0, top);
    float l0 = floor(lod);
    float l1 = min(l0 + 1.0, top);
    vec2 at = fract(uv);
    return mix(ce_water_level(at, l0), ce_water_level(at, l1), lod - l0);
}
";

/// The reflection pass's fragment `fragment` (the kit's
/// `transparent_water_reflection.psh`, translated) reading the ripples where it
/// read target 8: its one `texture(s0, …)` becomes `ce_water_bump(…)`, declared
/// after the translator's uniforms (before its helpers, which open with
/// `saturate`), so `s0` is declared first. An error when the text samples `s0`
/// other than once, or has no helpers.
pub fn with_ripples(fragment: &str) -> Result<String, String> {
    const SAMPLE: &str = "texture(s0,";
    const HELPERS: &str = "float saturate(float x)";
    if fragment.matches(SAMPLE).count() != 1 {
        return Err(format!("the water reflection samples s0 {} times", fragment.matches(SAMPLE).count()));
    }
    let at = fragment.find(HELPERS).ok_or("a water reflection without the translator's helpers")?;
    let (head, rest) = fragment.split_at(at);
    Ok(format!("{head}{WATER_RIPPLE_GLSL}{}", rest.replacen(SAMPLE, "ce_water_bump(", 1)))
}

