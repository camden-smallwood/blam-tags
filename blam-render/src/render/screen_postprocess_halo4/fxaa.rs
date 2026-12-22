//! Halo 4 and H2AMP's level FXAA resolve (explicit shader 212, entry 0).
//! H4 tag-test `0x1408BCD50` resolves 69 → 1; H2AMP Sapien `0x140C471B0`
//! resolves 67 → 1, via `0x140C473C9`. Both use RGBA8 UNORM views.
//! FXAA uses the composite's LUT alpha for contrast and filtering. H4
//! `0x1408BCEB9` and `0x1408BCECD` upload the tap vectors. The source
//! sampler is bilinear clamp (`0x1408C8100` → `0x140906FA0`).

use crate::rasterizer::rasterizer_shader_definitions::{ShaderStage, StageSource};
use crate::render::{FrameDesc, StageDesc, StageKind, TargetDesc, TargetRef, TargetSet};

pub(crate) const INPUT: &str = "halo4 fxaa input";
pub(crate) const STAGE: &str = "halo4 fxaa";

/// Resolve the level's composite through a separate, full-size UNORM surface.
pub(crate) fn append(frame: &mut FrameDesc) {
    append_resolve(frame, !crate::render::render::frame_caches_off("campaign_fxaa"));
}

fn append_resolve(frame: &mut FrameDesc, reuse_corner_loads: bool) {
    let Some(output) = frame
        .stages
        .iter_mut()
        .find(|stage| stage.name == "composite")
        .and_then(|stage| stage.targets.color.iter_mut().find(|target| **target == TargetRef::Ldr))
    else {
        return;
    };

    let input = TargetRef::Frame(frame.targets.len() as u32);
    *output = input;
    frame.targets.push(TargetDesc { name: INPUT, format: wgpu::TextureFormat::Rgba8Unorm, size: None });
    let shader = resolve_shader(reuse_corner_loads);
    frame.stages.push(StageDesc {
        name: STAGE,
        kind: StageKind::FullScreen(shader.id()),
        targets: TargetSet { color: vec![TargetRef::Ldr], inputs: vec![input], depth: None },
        ..StageDesc::default()
    });
    frame.shaders.push(shader);
}

fn resolve_shader(reuse_corner_loads: bool) -> ShaderStage {
    let source = format!(
        "@group(0) @binding(0) var scene: texture_2d<f32>;\n{}{RESOLVE_BEGIN}{corners}{RESOLVE_END}",
        super::HEADER,
        corners = if reuse_corner_loads { REUSE_CORNERS } else { "" },
    );
    ShaderStage { label: STAGE, source: StageSource::Wgsl(source.into()), entry: "fs_main".to_owned() }
}

const RESOLVE_BEGIN: &str = r#"
// Offsets are in physical screen texels, with positive Y pointing down.
// Scene storage is bottom-up, so only the relative offset changes sign.
fn screen_tap(uv: vec2<f32>, step: vec2<f32>, offset: vec2<f32>) -> vec4<f32> {
    return bilinear(scene, uv + offset * step * vec2<f32>(1.0, -1.0));
}

// H2AMP Sapien uploads the far tap range as a span of eight texels with
// origin at minus four. The math multiplier (0.25) times that span gives
// 2; the midpoint cancels the origin. Use the signed saturated limit on
// the major axis when the minor component is zero.
fn outer_offset(direction: vec2<f32>) -> vec2<f32> {
    let scale = 8.0 * min(abs(direction.x), abs(direction.y));
    if scale == 0.0 {
        return sign(direction) * 4.0;
    }
    return clamp(2.0 * direction / scale, vec2<f32>(-4.0), vec2<f32>(4.0));
}

fn corner_alpha(uv: vec2<f32>, step: vec2<f32>, at: vec2<i32>, center: vec4<f32>) -> vec4<f32> {
"#;

const REUSE_CORNERS: &str = r#"
    let size = vec2<i32>(textureDimensions(scene));
    // SW and NE supply the low and high coordinates in storage order.
    // The other two corners use the same components in opposite pairings.
    let lo_uv = uv + vec2<f32>(-0.5, 0.5) * step * vec2<f32>(1.0, -1.0);
    let hi_uv = uv + vec2<f32>(0.5, -0.5) * step * vec2<f32>(1.0, -1.0);
    let lo_p = lo_uv * vec2<f32>(size) - vec2<f32>(0.5);
    let hi_p = hi_uv * vec2<f32>(size) - vec2<f32>(0.5);
    let lo_base = floor(lo_p);
    let hi_base = floor(hi_p);
    // Only share if the original bilinear bases really give this 3x3 footprint.
    if all(vec2<i32>(lo_base) == at - vec2<i32>(1)) && all(vec2<i32>(hi_base) == at) {
        let lo = max(at - vec2<i32>(1), vec2<i32>(0));
        let hi = min(at + vec2<i32>(1), size - vec2<i32>(1));
        let lo_f = lo_p - lo_base;
        let hi_f = hi_p - hi_base;
        let top_left = textureLoad(scene, lo, 0);
        let top_center = textureLoad(scene, vec2<i32>(at.x, lo.y), 0);
        let top_right = textureLoad(scene, vec2<i32>(hi.x, lo.y), 0);
        let mid_left = textureLoad(scene, vec2<i32>(lo.x, at.y), 0);
        let mid_right = textureLoad(scene, vec2<i32>(hi.x, at.y), 0);
        let bottom_left = textureLoad(scene, vec2<i32>(lo.x, hi.y), 0);
        let bottom_center = textureLoad(scene, vec2<i32>(at.x, hi.y), 0);
        let bottom_right = textureLoad(scene, hi, 0);
        let top_lo = mix(top_left, top_center, lo_f.x);
        let top_hi = mix(top_center, top_right, hi_f.x);
        let mid_lo = mix(mid_left, center, lo_f.x);
        let mid_hi = mix(center, mid_right, hi_f.x);
        let bottom_lo = mix(bottom_left, bottom_center, lo_f.x);
        let bottom_hi = mix(bottom_center, bottom_right, hi_f.x);
        return vec4<f32>(
            mix(top_hi, mid_hi, lo_f.y).a,
            mix(top_lo, mid_lo, lo_f.y).a,
            mix(mid_hi, bottom_hi, hi_f.y).a,
            mix(mid_lo, bottom_lo, hi_f.y).a,
        );
    }
"#;

const RESOLVE_END: &str = r#"
    // The uploaded corner pairs are (+0.5,+0.5), (-0.5,-0.5).
    // With the game's top-left UV origin, the four swizzles read SE, SW, NE, NW.
    return vec4<f32>(
        screen_tap(uv, step, vec2<f32>(0.5, 0.5)).a,
        screen_tap(uv, step, vec2<f32>(-0.5, 0.5)).a,
        screen_tap(uv, step, vec2<f32>(0.5, -0.5)).a,
        screen_tap(uv, step, vec2<f32>(-0.5, -0.5)).a,
    );
}

fn filtered_rgb(uv: vec2<f32>, step: vec2<f32>, at: vec2<i32>, center: vec4<f32>) -> vec3<f32> {
    let corners = corner_alpha(uv, step, at, center);
    let se = corners.x;
    let sw = corners.y + 1.0 / 384.0;
    let ne = corners.z;
    let nw = corners.w;
    let low = min(min(nw, ne), min(sw, se));
    let high = max(max(nw, ne), max(sw, se));
    let contrast = max(center.a, high) - min(center.a, low);
    if contrast <= max(0.05, high * 0.125) {
        return center.rgb;
    }

    let gradient = vec2<f32>((ne + nw) - (se + sw), (se + ne) - (sw + nw));
    let axis = normalize(gradient);
    let near = 0.5 * axis;
    let far = outer_offset(axis);
    let narrow = 0.5 * (screen_tap(uv, step, near) + screen_tap(uv, step, -near));
    let wide = 0.5 * narrow + 0.25 * (screen_tap(uv, step, far) + screen_tap(uv, step, -far));
    if wide.a <= low || wide.a > high {
        return narrow.rgb;
    }
    return wide.rgb;
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let step = texel(scene);
    // The full-size game quad spans the texture without a half-texel shift.
    let at = vec2<i32>(frag.xy);
    let center = textureLoad(scene, at, 0);
    return vec4<f32>(filtered_rgb(frag.xy * step, step, at, center), 1.0);
}
"#;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::cache::{Budget, ResourceCaches};
    use crate::rasterizer::{Gpu, SceneTargets, read_back_rgba8};
    use crate::render::render::draw_until_ready;
    use crate::render::render_scene::Scene;
    use crate::render::render_visibility::VisibleSet;
    use blam_sim::camera::flying_camera::FlyingCamera;

    const SIZE: [u32; 2] = [16, 32];
    const CENTER: [u32; 2] = [8, 8];
    const SKY: [u32; 2] = [2, 2];
    const INTERIOR: [u32; 2] = [13, 12];
    const BASE: [u8; 3] = [32, 126, 206];
    const MARKER: [u8; 3] = [224, 30, 62];
    const SKY_RGB: [u8; 3] = [17, 37, 77];

    fn opaque([r, g, b]: [u8; 3]) -> [u8; 4] {
        [r, g, b, 255]
    }

    // Fixtures and the reference use top-down pixel coordinates throughout.
    fn fixture(pixel: impl Fn(u32, u32) -> [u8; 4]) -> Vec<[u8; 4]> {
        (0..SIZE[1]).flat_map(|y| (0..SIZE[0]).map(move |x| (x, y)))
            .map(|(x, y)| pixel(x, y)).collect()
    }

    fn at(image: &[[u8; 4]], [x, y]: [u32; 2]) -> [u8; 4] {
        image[(y * SIZE[0] + x) as usize]
    }

    /// Independent scalar reference in byte units. Interpolation uses the
    /// four area weights in a texel-center coordinate system.
    fn sample(size: [u32; 2], image: &impl Fn([u32; 2]) -> [u8; 4], x: f64, y: f64, channel: usize) -> f64 {
        let left = x.floor() as i32;
        let top = y.floor() as i32;
        let right_weight = x - f64::from(left);
        let bottom_weight = y - f64::from(top);
        let mut value = 0.0;
        for (row, row_weight) in [(top, 1.0 - bottom_weight), (top + 1, bottom_weight)] {
            for (column, column_weight) in [(left, 1.0 - right_weight), (left + 1, right_weight)] {
                let x = column.clamp(0, size[0] as i32 - 1) as u32;
                let y = row.clamp(0, size[1] as i32 - 1) as u32;
                value += f64::from(image([x, y])[channel]) * row_weight * column_weight;
            }
        }
        value
    }

    fn oracle(image: &[[u8; 4]], pixel: [u32; 2], y_sign: f64) -> [u8; 4] {
        resolve(SIZE, |p| at(image, p), pixel, y_sign)
    }

    /// Apply the same independent calculation to a real, bottom-up RGBA8
    /// composite readback at a top-left-origin screen coordinate.
    pub(crate) fn resolve_composite(size: [u32; 2], rgba: &[u8], pixel: [u32; 2]) -> [u8; 4] {
        let pixels = rgba.as_chunks::<4>().0;
        assert_eq!(pixels.len(), (size[0] * size[1]) as usize);
        resolve(size, |[x, y]| pixels[((size[1] - y - 1) * size[0] + x) as usize], pixel, 1.0)
    }

    fn resolve(size: [u32; 2], image: impl Fn([u32; 2]) -> [u8; 4], pixel: [u32; 2], y_sign: f64) -> [u8; 4] {
        let center = image(pixel);
        let [x, y] = pixel.map(f64::from);
        let tap = |dx, dy, channel| sample(size, &image, x + dx, y + y_sign * dy, channel);
        let mut corners = [
            tap(-0.5, -0.5, 3), tap(0.5, -0.5, 3),
            tap(-0.5, 0.5, 3), tap(0.5, 0.5, 3),
        ];
        corners[2] += 255.0 / 384.0;
        let lo = corners.into_iter().fold(f64::INFINITY, f64::min);
        let hi = corners.into_iter().fold(0.0, f64::max);
        let mid = f64::from(center[3]);
        if hi.max(mid) - lo.min(mid) <= (255.0_f64 / 20.0).max(hi / 8.0) {
            return [center[0], center[1], center[2], 255];
        }

        // Along-edge vector from differences between the two row means and
        // between the two column means. Its magnitude cancels for far taps.
        let [a, b, c, d] = corners;
        let tangent = [(c - a) + (d - b), (a - b) + (c - d)];
        let length = tangent[0].hypot(tangent[1]);
        let inner = tangent.map(|v| v / (2.0 * length));
        let short_axis = tangent[0].abs().min(tangent[1].abs());
        let outer = tangent.map(|v| {
            if v == 0.0 { 0.0 } else { v.signum() * (v.abs() / (4.0 * short_axis)).min(4.0) }
        });
        let pair = |[dx, dy]: [f64; 2], channel| (tap(dx, dy, channel) + tap(-dx, -dy, channel)) / 2.0;
        let wide_alpha = (pair(inner, 3) + pair(outer, 3)) / 2.0;
        let rgb = [0, 1, 2].map(|channel| {
            let near = pair(inner, channel);
            let value = if wide_alpha > lo && wide_alpha <= hi {
                (near + pair(outer, channel)) / 2.0
            } else {
                near
            };
            value.round() as u8
        });
        opaque(rgb)
    }

    fn render_fixture(gpu: &Gpu, caches: &mut ResourceCaches, image: &[[u8; 4]]) -> Vec<[u8; 4]> {
        render_fixture_with(gpu, caches, image, SIZE, append)
    }

    fn render_fixture_with(
        gpu: &Gpu,
        caches: &mut ResourceCaches,
        image: &[[u8; 4]],
        size: [u32; 2],
        append_fxaa: impl FnOnce(&mut FrameDesc),
    ) -> Vec<[u8; 4]> {
        let [width, height] = size;
        let source = format!(
            "struct Seed {{ pixels: array<vec4<f32>, {}> }};\n\
             @group(0) @binding(0) var<uniform> seed: Seed;\n\
             @fragment fn fs_main(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {{\n\
                 let screen_y = {}u - u32(p.y);\n\
                 return seed.pixels[screen_y * {width}u + u32(p.x)];\n\
             }}",
            image.len(), height - 1,
        );
        let seed = ShaderStage { label: "fxaa fixture composite", source: StageSource::Wgsl(source.into()), entry: "fs_main".to_owned() };
        let mut frame = FrameDesc {
            targets: vec![TargetDesc {
                name: "fxaa fixture existing target",
                format: wgpu::TextureFormat::Rgba8Unorm,
                size: None,
            }],
            stages: vec![StageDesc {
                name: "composite",
                kind: StageKind::FullScreenWith {
                    fragment: seed.id(),
                    constants: image.iter().map(|pixel| pixel.map(|byte| f32::from(byte) / 255.0)).collect::<Vec<_>>().into(),
                },
                targets: TargetSet { color: vec![TargetRef::Ldr], ..Default::default() },
                ..Default::default()
            }],
            shaders: vec![seed],
        };
        append_fxaa(&mut frame);
        assert_eq!(frame.target_named(INPUT), Some(TargetRef::Frame(1)));
        assert_eq!(frame.stages[0].targets.color, [TargetRef::Frame(1)]);
        assert_eq!(frame.stages[1].name, STAGE);
        assert_eq!(frame.stages[1].targets.inputs, [TargetRef::Frame(1)]);
        assert_eq!(frame.stages[1].targets.color, [TargetRef::Ldr]);
        assert!(matches!(frame.stages[1].kind, StageKind::FullScreen(_)));

        let targets = SceneTargets::new(gpu, size);
        let stats = draw_until_ready(
            gpu, &frame, &Scene::default(), &VisibleSet::default(), caches,
            &FlyingCamera::default().view(size), &targets,
        );
        assert_eq!((stats.stages, stats.pipeline_switches, stats.draws_waiting), (2, 2, 0), "{stats:?}");
        assert!(stats.errors.is_empty(), "{stats:?}");

        let (format, size, ordinal) = frame.targets_for_output(gpu, &targets)[1];
        assert_eq!((format, size), (wgpu::TextureFormat::Rgba8Unorm, [width, height]));
        assert_eq!(ordinal, 1);
        let input = caches.meshes.frame.target_nth(gpu, format, size, ordinal);
        let bytes = read_back_rgba8(gpu, &input);
        let expected: Vec<u8> = image.chunks_exact(width as usize).rev().flatten().flatten().copied().collect();
        assert_eq!(bytes, expected, "the composite preserves its native alpha and bottom-up rows");

        let bytes = read_back_rgba8(gpu, &targets.ldr);
        let pixels = bytes.as_chunks::<4>().0;
        assert!(pixels.iter().all(|pixel| pixel[3] == 255));
        pixels.chunks_exact(width as usize).rev().flatten().copied().collect()
    }

    #[test]
    fn fxaa_gpu_uses_composite_alpha_and_traced_corner_order() {
        let Some(gpu) = crate::harness::device::gpu_for("fxaa_gpu_uses_composite_alpha_and_traced_corner_order") else { return };
        let mut caches = ResourceCaches::new(gpu, Budget::UNLIMITED);
        let edge = fixture(|x, y| {
            // The SW bias shifts the north outer tap east of the vertical
            // alpha edge, where it sees the marker.
            let [r, g, b] = if y <= 2 { SKY_RGB } else if x == 9 && y == 4 { MARKER } else { BASE };
            [r, g, b, if x < 8 { 32 } else { 192 }]
        });
        let horizontal = fixture(|x, y| {
            // The same bias shifts the east outer tap south of a horizontal
            // alpha edge. Together the two edges distinguish all four lanes.
            let [r, g, b] = if y <= 2 { SKY_RGB } else if x == 12 && y == 9 { MARKER } else { BASE };
            [r, g, b, if y < 8 { 32 } else { 192 }]
        });
        let flat_alpha: Vec<_> = edge.iter().map(|&[r, g, b, _]| [r, g, b, 32]).collect();
        assert_eq!(oracle(&edge, CENTER, 1.0), [44, 120, 197, 255]);
        assert_eq!(oracle(&edge, CENTER, -1.0), opaque(BASE), "sampling y as if the surface were top-down misses the marker");
        let resolved = render_fixture(gpu, &mut caches, &edge);
        let resolved_horizontal = render_fixture(gpu, &mut caches, &horizontal);
        let control = render_fixture(gpu, &mut caches, &flat_alpha);
        for (name, image, result, center) in [
            ("vertical LUT edge", &edge, &resolved, [44, 120, 197, 255]),
            ("horizontal LUT edge", &horizontal, &resolved_horizontal, [44, 120, 197, 255]),
            ("flat alpha control", &flat_alpha, &control, opaque(BASE)),
        ] {
            for (pixel, expected) in [(CENTER, center), (SKY, opaque(SKY_RGB)), (INTERIOR, opaque(BASE))] {
                assert_eq!(oracle(image, pixel, 1.0), expected, "{name}, reference {pixel:?}");
                assert_eq!(at(result, pixel), expected, "{name}, GPU {pixel:?}");
            }
        }
        let opaque_input: Vec<_> = flat_alpha.iter().map(|&[r, g, b, _]| [r, g, b, 255]).collect();
        assert_eq!(control, opaque_input, "RGB-only edges must not trigger FXAA");
    }

    #[test]
    fn fxaa_gpu_rejects_wide_pair_outside_corner_alpha_range() {
        let Some(gpu) = crate::harness::device::gpu_for("fxaa_gpu_rejects_wide_pair_outside_corner_alpha_range") else { return };
        let mut caches = ResourceCaches::new(gpu, Budget::UNLIMITED);
        let impulse = fixture(|x, y| {
            if [x, y] == CENTER { [MARKER[0], MARKER[1], MARKER[2], 240] } else { [BASE[0], BASE[1], BASE[2], 32] }
        });
        let expected = [112, 86, 146, 255];
        assert_eq!(oracle(&impulse, CENTER, 1.0), expected);
        let result = render_fixture(gpu, &mut caches, &impulse);
        assert_eq!(at(&result, CENTER), expected);
        assert_eq!(at(&result, INTERIOR), opaque(BASE));
    }

    #[test]
    fn fxaa_gpu_shared_corners_match_original_resolve_byte_for_byte() {
        let Some(gpu) = crate::harness::device::gpu_for("fxaa_gpu_shared_corners_match_original_resolve_byte_for_byte") else { return };
        let mut caches = ResourceCaches::new(gpu, Budget::UNLIMITED);
        // Odd dimensions exercise non-exact reciprocals. The image has borders,
        // low-contrast areas, and high-contrast edges with independent RGB.
        let [width, height] = [37, 23];
        let image: Vec<_> = (0..height).flat_map(|y| (0..width).map(move |x| {
            let luma = if x < 11 { 80 + (x + y) % 3 } else { (17 * x + 31 * y) % 256 };
            [(13 * x + 3 * y) as u8, (7 * x + 19 * y) as u8, (5 * x + 29 * y) as u8, luma as u8]
        })).collect();
        let original = render_fixture_with(gpu, &mut caches, &image, [width, height], |frame| append_resolve(frame, false));
        let shared = render_fixture_with(gpu, &mut caches, &image, [width, height], |frame| append_resolve(frame, true));
        assert_eq!(shared, original);
    }
}
