use super::*;
use crate::cache::{Budget, ResourceCaches};
use crate::rasterizer::{SceneTargets, read_back_rgba16f};
use crate::render::render::draw_until_ready;
use crate::render::render_scene::Scene;
use crate::render::render_visibility::VisibleSet;
use crate::render::FrameDesc;
use blam_sim::camera::flying_camera::FlyingCamera;
use blam_tags::math::floating_point_tools::half_to_f32;
use wgpu::TextureFormat;

const LOAD: H4BloomSettings = H4BloomSettings {
    highlight: 0.25,
    inherent: 1.0 / 64.0,
    self_illum: 4.0,
    ..H4BloomSettings::NONE
};
const PALETTE: H4BloomSettings = H4BloomSettings {
    highlight: 0.5,
    inherent: 1.0 / 16.0,
    self_illum: 8.0,
    ..LOAD
};

fn constant_grading(alpha: u8) -> BloomIntensity {
    BloomIntensity::Graded(BloomGrading::from_rgba([1; 3], &[0, 0, 0, alpha], [1.0; 3], [0.0; 3]))
}

// CPU reference for the kit's ordinary curve. The grading reads expanded
// RGB, and the ramp never contributes to output alpha.
fn reference(sample: [f32; 4], settings: H4BloomSettings, intensity: &BloomIntensity, packed: bool) -> [f32; 4] {
    let c = [0, 1, 2].map(|k| sample[k].clamp(0.0, 1.0) * 8.0);
    let alpha = if packed { 0.0 } else { sample[3].min(1.0 / 32.0) };
    let highlight = match intensity {
        BloomIntensity::Alpha => alpha,
        BloomIntensity::Graded(lut) => lut.alpha_at(std::array::from_fn(|k| c[k] * lut.scale[k] + lut.offset[k])),
    };
    let self_illum = if packed {
        let luma = c[0] * 0.3086 + c[1] * 0.6094 + c[2] * 0.0820;
        ((luma - 1.8) / 0.1).clamp(0.0, 1.0) / 32.0
    } else {
        alpha
    };
    let scale = settings.inherent + settings.self_illum * self_illum + settings.highlight * highlight;
    [c[0] * scale, c[1] * scale, c[2] * scale, highlight]
}

#[test]
fn level_bloom_curve_ramp_and_alpha_controls() {
    for (luma, ramp) in [(1.75, 0.0), (1.8, 0.0), (1.85, 0.5), (1.9, 1.0), (2.0, 1.0)] {
        for (intensity, highlight) in [(BloomIntensity::Alpha, 0.0), (constant_grading(0), 0.0), (constant_grading(255), 1.0)] {
            let [r, g, b, a] = reference([luma / 8.0, luma / 8.0, luma / 8.0, 1.0], LOAD, &intensity, true);
            assert_eq!(a, highlight);
            let expected = luma * (LOAD.inherent + LOAD.highlight * highlight + LOAD.self_illum * ramp / 32.0);
            assert!([r, g, b].into_iter().all(|c| (c - expected).abs() < 1e-6), "{luma}: {r} vs {expected}");
            assert_eq!(
                [r, g, b, a],
                reference([luma / 8.0, luma / 8.0, luma / 8.0, 0.0], LOAD, &intensity, true),
                "packed HDR discards the sample's alpha"
            );
        }
    }
    for (alpha, capped_alpha) in [(0.0, 0.0), (1.0 / 64.0, 1.0 / 64.0), (1.0, 1.0 / 32.0)] {
        let sample = [0.25, 0.25, 0.25, alpha];
        let ungraded = reference(sample, LOAD, &BloomIntensity::Alpha, false);
        assert_eq!(ungraded[3], capped_alpha);
        assert_eq!(ungraded, bloom_curve(sample, &LOAD));
        let graded = reference(sample, LOAD, &constant_grading(255), false);
        assert_eq!(graded[3], 1.0);
        assert_eq!(graded[0], 2.0 * (LOAD.inherent + LOAD.self_illum * capped_alpha + LOAD.highlight));
    }
}

#[test]
fn level_bloom_curve_variants_follow_palette_swap() {
    for intensity in [BloomIntensity::Alpha, constant_grading(0), constant_grading(255)] {
        let layer = H4BloomLayer::for_level(3, LOAD, &[PALETTE], &intensity);
        let mut stages = layer.chain(None).stages.clone();
        let before = stages[1].kind.clone();
        swap_bloom(&mut stages, layer.chain(Some(0)));
        let after = &stages[1].kind;
        assert_eq!(stages[1].name, CURVE);
        assert_eq!(stages[1].targets.inputs, [TargetRef::Frame(3), TargetRef::Hdr]);
        assert_eq!(stages[1].targets.color, [TargetRef::Frame(4)]);
        assert_eq!(stages.iter().filter(|s| matches!(&s.kind, StageKind::FullScreenByHdr { .. })).count(), 1);
        let registered = layer.shaders();
        for (settings, kind) in [(LOAD, &before), (PALETTE, after)] {
            let StageKind::FullScreenByHdr { rgba, packed, constants, .. } = kind else {
                panic!("expected HDR-specialized level curve: {kind:?}");
            };
            let ordinary = h4_bloom_chain_with(&settings, 3, &intensity);
            assert_eq!(Some(*rgba), ordinary.stages[1].kind.full_screen_shader());
            assert_eq!(constants.as_deref(), ordinary.stages[1].kind.full_screen_constants());
            assert_ne!(rgba, packed);
            for id in [rgba, packed] {
                let shader = registered.iter().find(|shader| shader.id() == *id).expect("both shaders registered");
                let StageSource::Wgsl(source) = &shader.source else { panic!("WGSL curve") };
                let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{}: {e:?}", shader.label));
            }
        }
        for format in [TextureFormat::Rgba16Float, TextureFormat::Rg11b10Ufloat] {
            assert_ne!(before.full_screen_shader_for(format), after.full_screen_shader_for(format));
        }
    }
}

// Colors at the curve input. The threshold pixel uses two alternating blue
// values in HDR so its downsample hits 1.8 even with packed blue precision.
// The non-gray pixel inside the ramp also checks the luminance weights.
const THRESHOLD_PIXEL: usize = 2;
const SAMPLES: [[f32; 4]; 8] = [
    [0.1875, 0.1875, 0.1875, 1.0],
    [57.0 / 256.0, 57.0 / 256.0, 57.0 / 256.0, 0.0],
    [67.0 / 256.0, 47.0 / 256.0, 101.0 / 256.0, 0.0],
    [59.0 / 256.0, 59.0 / 256.0, 59.0 / 256.0, 0.0],
    [0.3125, 0.1875, 0.203125, 0.0],
    [0.25, 0.25, 0.25, 0.0],
    [0.25, 0.25, 0.25, 1.0 / 64.0],
    [0.25, 0.25, 0.25, 1.0],
];

/// Store the CPU answers through a pass with no curve or sampling. The
/// attachment can truncate half-floats (Metal) or round to nearest. Above
/// one, a single half step is already larger than the arithmetic tolerance.
fn stored_reference(
    gpu: &crate::rasterizer::Gpu,
    caches: &mut ResourceCaches,
    samples: [[f32; 4]; SAMPLES.len()],
) -> Vec<u16> {
    let size = [SAMPLES.len() as u32, 1];
    let targets = SceneTargets::new(gpu, size);
    let shader = ShaderStage {
        label: "level bloom half store control",
        source: StageSource::Wgsl(format!(
            "@group(0) @binding(0) var<uniform> rows: array<vec4<f32>, {}>;\n\
             @fragment fn fs_main(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {{\n\
                 return rows[u32(p.x)];\n\
             }}",
            SAMPLES.len(),
        ).into()),
        entry: "fs_main".into(),
    };
    let frame = FrameDesc {
        stages: vec![StageDesc {
            name: shader.label,
            kind: StageKind::FullScreenWith { fragment: shader.id(), constants: samples.into() },
            targets: TargetSet { color: vec![TargetRef::Hdr], ..Default::default() },
            ..Default::default()
        }],
        shaders: vec![shader],
        ..Default::default()
    };
    let view = FlyingCamera::default().view(size);
    let stats = draw_until_ready(gpu, &frame, &Scene::default(), &VisibleSet::default(), caches, &view, &targets);
    assert_eq!((stats.pipeline_switches, stats.draws_waiting), (1, 0), "{stats:?}");
    assert!(stats.errors.is_empty(), "{stats:?}");
    read_back_rgba16f(gpu, &targets.hdr)
}

#[test]
fn level_bloom_curve_selects_actual_hdr_on_gpu() {
    let Some(gpu) = crate::harness::device::gpu_for("level_bloom_curve_selects_actual_hdr_on_gpu") else { return };
    let size = [SAMPLES.len() as u32 * 4, 4];
    let view = FlyingCamera::default().view(size);
    let scene = Scene::default();
    let visible = VisibleSet::default();
    let mut caches = ResourceCaches::new(gpu, Budget::UNLIMITED);
    let samples = SAMPLES.map(wgsl_vec4).join(", ");
    let source = format!(
        "@fragment fn fs_main(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {{\n\
             var samples = array<vec4<f32>, {}>({samples});\n\
             let x = u32(p.x);\n\
             var color = samples[x / 4u];\n\
             if (x / 4u == {THRESHOLD_PIXEL}u) {{\n\
                 color.b = f32(100u + 2u * (x % 2u)) / 256.0;\n\
             }}\n\
             return color;\n\
         }}",
        SAMPLES.len(),
    );
    let seed = ShaderStage { label: "level bloom curve seed", source: StageSource::Wgsl(Arc::from(source)), entry: "fs_main".to_owned() };
    for format in [TextureFormat::Rgba16Float, TextureFormat::Rg11b10Ufloat] {
        let packed = format == TextureFormat::Rg11b10Ufloat;
        if packed && !gpu.packed_hdr_targets() {
            eprintln!("skip packed HDR curve: Rg11b10Ufloat targets unavailable");
            continue;
        }
        let outputs = SceneTargets::new_with_hdr(gpu, size, format);
        for intensity in [BloomIntensity::Alpha, constant_grading(0), constant_grading(255)] {
            let layer = H4BloomLayer::for_level(0, LOAD, &[PALETTE], &intensity);
            let mut frame = FrameDesc {
                targets: bloom_targets(),
                stages: vec![StageDesc {
                    name: seed.label,
                    kind: StageKind::FullScreen(seed.id()),
                    targets: TargetSet { color: vec![TargetRef::Hdr], ..Default::default() },
                    ..Default::default()
                }],
                shaders: layer.shaders(),
            };
            frame.shaders.push(seed.clone());
            frame.stages.extend(layer.chain(None).stages[..2].iter().cloned());
            let (result_format, result_size, ordinal) = frame.targets_for_output(gpu, &outputs)[SMALL as usize];
            assert_eq!(result_format, TextureFormat::Rgba16Float);
            assert_eq!(result_size, [SAMPLES.len() as u32, 1]);
            for (entry, settings) in [(None, LOAD), (Some(0), PALETTE)] {
                swap_bloom(&mut frame.stages, layer.chain(entry));
                let stats = draw_until_ready(gpu, &frame, &scene, &visible, &mut caches, &view, &outputs);
                // The seed, downsample, and curve each issue one full-screen
                // triangle. FrameStats::draws counts mesh batches only.
                assert_eq!((stats.stages, stats.pipeline_switches, stats.draws, stats.draws_waiting), (3, 3, 0, 0), "{stats:?}");
                assert!(stats.errors.is_empty(), "{stats:?}");
                let result = caches.meshes.frame.target_nth(gpu, result_format, result_size, ordinal);
                let pixels = read_back_rgba16f(gpu, &result);
                assert_eq!(pixels.len(), SAMPLES.len() * 4);
                let expected = SAMPLES.map(|sample| reference(sample, settings, &intensity, packed));
                let stored = stored_reference(gpu, &mut caches, expected);
                assert_eq!(stored.len(), pixels.len());
                for (x, (pixel, expected)) in pixels.as_chunks::<4>().0.iter().zip(expected).enumerate() {
                    let got = pixel.map(half_to_f32);
                    assert_eq!(got[3], expected[3], "{format:?}, {intensity:?}, {entry:?}, pixel {x}");
                    for channel in 0..3 {
                        if expected[channel] >= 1.0 {
                            assert_eq!(pixel[channel], stored[4 * x + channel],
                                "{format:?}, {intensity:?}, {entry:?}, pixel {x}: {got:?} vs {expected:?}");
                        } else {
                            assert!((got[channel] - expected[channel]).abs() <= 0.0005,
                                "{format:?}, {intensity:?}, {entry:?}, pixel {x}: {got:?} vs {expected:?}");
                        }
                    }
                }
            }
        }
    }
}
