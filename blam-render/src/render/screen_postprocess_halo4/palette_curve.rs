use std::sync::LazyLock;

use super::{BloomCurve, BloomGrading, FullScreenBinding, H4BloomSettings, LUT_SAMPLE_WGSL, ShaderStage, UNIFORM_MAX_ROWS, curve_shader_with, warn_unsupported_lut};

const HEADER_ROWS: usize = 7;
// An authored pair is two independent 16³ volumes, each aligned to a row.
const AUTHORED_ROWS: usize = 2 * (16usize * 16 * 16).div_ceil(12);
const LARGE_ROWS: usize = UNIFORM_MAX_ROWS - HEADER_ROWS;

static AUTHORED: LazyLock<[ShaderStage; 2]> = LazyLock::new(|| curve_shaders(Some(AUTHORED_ROWS)));
static LARGE: LazyLock<[ShaderStage; 2]> = LazyLock::new(|| curve_shaders(Some(LARGE_ROWS)));
static STORAGE: LazyLock<[ShaderStage; 2]> = LazyLock::new(|| curve_shaders(None));

pub(super) fn shaders() -> impl Iterator<Item = &'static ShaderStage> {
    AUTHORED.iter().chain(LARGE.iter()).chain(STORAGE.iter())
}

// A float stores the low 24 bits of the starting row exactly. Only
// exceptionally large storage bindings need the high bits in offset.w.
const ROW_OFFSET_RADIX: usize = 1 << 24;

fn curve_shaders(capacity: Option<usize>) -> [ShaderStage; 2] {
    let (rows, address_space) = if let Some(capacity) = capacity {
        (format!("array<vec4<f32>, {capacity}>"), "uniform")
    } else {
        ("array<vec4<f32>>".to_owned(), "storage, read")
    };
    let extra = format!(
        r#"
struct GradingSlot {{
    dimensions: vec4<f32>, // xyz: size, w: first row (low 24 bits)
    scale: vec4<f32>,      // xyz: coordinate scale, w: weight
    offset: vec4<f32>,     // xyz: coordinate offset, w: first row (high bits)
}};
struct PaletteCurve {{
    settings: vec4<f32>,   // highlight, self illum, inherent, count
    slots: array<GradingSlot, 2>,
    rows: {rows},
}};
@group(0) @binding(2) var<{address_space}> lut: PaletteCurve;
{LUT_SAMPLE_WGSL}

fn grading_alpha(c: vec3<f32>, slot: GradingSlot) -> f32 {{
    let start = i32(slot.dimensions.w) + {ROW_OFFSET_RADIX} * i32(slot.offset.w);
    return lut_alpha(c * slot.scale.xyz + slot.offset.xyz, vec3<i32>(slot.dimensions.xyz), start);
}}

// final_composite_functions.fxh: apply_color_grading(sample, count).a
fn graded_intensity(c: vec3<f32>, source_alpha: f32) -> f32 {{
    if lut.settings.w == 0.0 {{
        return source_alpha;
    }}
    let first = grading_alpha(c, lut.slots[0]);
    if lut.settings.w == 1.0 {{
        return first;
    }}
    var weight = lut.slots[0].scale.w;
    var accum = first * weight;
    let second_weight = lut.slots[1].scale.w;
    if second_weight > 0.0 {{
        accum += grading_alpha(c, lut.slots[1]) * second_weight;
        weight += second_weight;
    }}
    return mix(source_alpha, accum, weight);
}}
"#,
    );
    [false, true].map(|packed| {
        curve_shader_with(packed, "graded_intensity(c, a)", "lut.settings.x", "lut.settings.y", "lut.settings.z", &extra)
    })
}

pub(super) fn ungraded(settings: &H4BloomSettings) -> BloomCurve {
    pack(settings, &[], vec![[0.0; 4]; HEADER_ROWS + AUTHORED_ROWS], &AUTHORED)
}

pub(super) fn make(settings: &H4BloomSettings, lookups: &[(&BloomGrading, f32)]) -> Option<BloomCurve> {
    let mut rows = 0;
    for (lut, _) in lookups {
        // The shader computes texel indices in i32; dimensions are
        // represented exactly in the float header. The executor separately
        // checks the actual device's binding and buffer limits.
        if !lut.fits(usize::MAX)
            || lut.alpha.len() > i32::MAX as usize
            || lut.size.into_iter().any(|side| side > ROW_OFFSET_RADIX)
        {
            warn_unsupported_lut();
            return None;
        }
        rows += lut.rows();
    }
    let (capacity, shaders) = if rows <= AUTHORED_ROWS {
        (AUTHORED_ROWS, &AUTHORED)
    } else if rows <= LARGE_ROWS {
        (LARGE_ROWS, &LARGE)
    } else {
        (rows, &STORAGE)
    };
    let mut constants = Vec::new();
    if constants.try_reserve_exact(HEADER_ROWS + capacity).is_err() {
        warn_unsupported_lut();
        return None;
    }
    constants.resize(HEADER_ROWS + capacity, [0.0; 4]);
    Some(pack(settings, lookups, constants, shaders))
}

fn pack(
    settings: &H4BloomSettings,
    lookups: &[(&BloomGrading, f32)],
    mut constants: Vec<[f32; 4]>,
    shaders: &[ShaderStage; 2],
) -> BloomCurve {
    let finite = |v: f32| if v.is_finite() { v } else { 0.0 };
    constants[0] = [finite(settings.highlight), finite(settings.self_illum), finite(settings.inherent), lookups.len() as f32];
    let mut start = 0;
    for (slot, (lut, weight)) in lookups.iter().enumerate() {
        let row = 1 + slot * 3;
        let [w, h, d] = lut.size;
        let [sx, sy, sz] = lut.scale.map(finite);
        let [ox, oy, oz] = lut.offset.map(finite);
        constants[row] = [w as f32, h as f32, d as f32, (start % ROW_OFFSET_RADIX) as f32];
        constants[row + 1] = [sx, sy, sz, finite(*weight)];
        constants[row + 2] = [ox, oy, oz, (start / ROW_OFFSET_RADIX) as f32];
        let end = start + lut.rows();
        lut.pack(&mut constants[(HEADER_ROWS + start)..(HEADER_ROWS + end)]);
        start = end;
    }
    let binding = if constants.len() > UNIFORM_MAX_ROWS {
        FullScreenBinding::Storage
    } else {
        FullScreenBinding::UniformOrStorage { rgba: STORAGE[0].id(), packed: STORAGE[1].id() }
    };
    BloomCurve { rgba: shaders[0].clone(), packed: Some(shaders[1].clone()), binding, constants: Some(constants.into()) }
}
