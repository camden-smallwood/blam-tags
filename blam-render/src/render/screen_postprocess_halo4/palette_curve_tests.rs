use super::*;
use crate::cache::{Budget, ResourceCaches};
use crate::rasterizer::{SamplerState, SceneTargets, read_back_hdr, read_back_rgba16f};
use crate::render::render::draw_until_ready;
use crate::render::render_scene::Scene;
use crate::render::render_visibility::VisibleSet;
use crate::render_methods::render_method_submit::MaterialTexture;
use blam_sim::camera::flying_camera::FlyingCamera;
use blam_tags::math::floating_point_tools::half_to_f32;
use wgpu::TextureFormat;

const LOAD: H4BloomSettings = H4BloomSettings {
    highlight: 0.5,
    self_illum: 2.0,
    inherent: 1.0 / 32.0,
    ..H4BloomSettings::NONE
};
const ENTRY: H4BloomSettings = H4BloomSettings {
    highlight: 0.25,
    self_illum: 4.0,
    inherent: 1.0 / 64.0,
    ..LOAD
};

fn lookup(bloom: BloomGrading) -> GradingLookup {
    // The composite's texture is unused by this test's bloom-only frame.
    GradingLookup { texture: MaterialTexture::frame(TargetRef::Hdr, SamplerState::point_clamp()), bloom }
}

fn ramps() -> [GradingLookup; 2] {
    // An x ramp with a nonzero scale samples 3/8 and 1/2 for the two
    // source colours below. The other cube is a z ramp sampled at 3/4.
    let alpha = |axis| -> Arc<[u8]> {
        let stride = 16usize.pow(axis);
        (0..16usize.pow(3)).map(|k| if k / stride % 16 >= 8 { 255 } else { 0 }).collect()
    };
    [
        lookup(BloomGrading { size: [16; 3], alpha: alpha(0), scale: [1.0 / 32.0, 0.0, 0.0], offset: [7.0 / 16.0, 0.0, 0.0] }),
        lookup(BloomGrading { size: [16; 3], alpha: alpha(2), scale: [0.0; 3], offset: [0.0, 0.0, 33.0 / 64.0] }),
    ]
}

#[test]
fn palette_bloom_deduplicates_grading_and_packs_large_pairs_intact() {
    let [first, second] = ramps();
    let intensities = [BloomIntensity::Alpha, BloomIntensity::Graded(first.bloom.clone()), BloomIntensity::Graded(first.bloom.clone()), BloomIntensity::Graded(second.bloom)];
    let layer = H4BloomLayer::for_palette(7, LOAD, &[LOAD; 3], &intensities);
    assert_eq!(layer.by_entry, [Some(1), Some(1), Some(2)]);
    assert_eq!(layer.chains.len(), 3);
    let curve = |chain: &H4BloomChain| chain.stages[1].kind.full_screen_shader();
    assert_eq!(curve(layer.chain(None)), curve(layer.chain(Some(2))), "uniform data distinguishes the grading");
    assert_ne!(layer.chain(Some(0)).stages[1].kind.full_screen_constants(), layer.chain(Some(2)).stages[1].kind.full_screen_constants());

    // One volume fits the large uniform; two need the storage variant.
    let n = 32usize;
    let large = [0u8, 83].map(|bias| lookup(BloomGrading {
        size: [n; 3],
        alpha: (0..n.pow(3)).map(|i| (i % 251) as u8 ^ bias).collect(),
        scale: [0.0; 3],
        offset: [1.0; 3],
    }));
    let mut frame = FrameDesc { stages: layer.chain(Some(0)).stages.clone(), shaders: layer.shaders(), ..Default::default() };
    for shader in palette_curve::shaders() {
        let StageSource::Wgsl(source) = &shader.source else { panic!("WGSL curve") };
        let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|error| panic!("{}", error.emit_to_string(source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap();
    }
    let baseline = frame.stages[1].kind.full_screen_constants().unwrap().to_vec();
    let per_volume = n.pow(3).div_ceil(12);
    for (second, capacity, kind) in [
        (&first, UNIFORM_MAX_ROWS, wgpu::BufferBindingType::Uniform),
        (&large[1], 7 + 2 * per_volume, wgpu::BufferBindingType::Storage { read_only: true }),
    ] {
        layer.set_curve(&mut frame, Some(0), &[(&large[0], 0.25), (second, 0.75)]);
        let stage = &frame.stages[1];
        let rows = stage.kind.full_screen_constants().unwrap();
        assert_eq!(rows.len(), capacity);
        assert_eq!(rows[4][3], per_volume as f32);
        for (offset, lut) in [(0, &large[0].bloom), (per_volume, &second.bloom)] {
            for (index, &expected) in lut.alpha.iter().enumerate() {
                let word = rows[7 + offset + index / 12][index / 3 % 4] as u32;
                assert_eq!((word >> (index % 3 * 8)) as u8, expected, "volume {offset}, texel {index}");
            }
        }
        for format in [TextureFormat::Rgba16Float, TextureFormat::Rg11b10Ufloat] {
            let shader = stage.kind.full_screen_shader_for(format).unwrap();
            let registered = frame.shaders.iter().find(|registered| registered.id() == shader).unwrap();
            let program = stage.kind.full_screen_program(format, 64 * 1024);
            assert_eq!(program, Some((registered.id(), Some(kind))));
            let (smaller_device, binding) = stage.kind.full_screen_program(format, 16 * 1024).unwrap();
            assert_eq!(binding, Some(wgpu::BufferBindingType::Storage { read_only: true }));
            assert!(frame.shaders.iter().any(|s| s.id() == smaller_device));
        }
    }
    let invalid = lookup(BloomGrading { size: [n, n, n + 1], ..large[1].bloom.clone() });
    layer.set_curve(&mut frame, Some(0), &[(&large[0], 0.25), (&invalid, 0.75)]);
    assert_eq!(frame.stages[1].kind.full_screen_constants(), Some(baseline.as_slice()));
}

/// The loading pass asks for every chain's stages and for each curve
/// shader the level's volumes can select, alone or in a transition.
#[test]
fn the_loading_pass_asks_for_every_chain_and_curve() {
    use std::collections::HashSet;
    let [small, other] = ramps();
    let large = lookup(BloomGrading { size: [32; 3], alpha: Arc::from(vec![0u8; 32usize.pow(3)]), scale: [0.0; 3], offset: [1.0; 3] });
    let layer = H4BloomLayer::for_palette(0, LOAD, &[ENTRY, H4BloomSettings { intensity: 2.0, colors: [[1.0; 3]; 3], ..LOAD }], &[]);
    let [authored, uniform, storage] = <[_; 3]>::try_from(palette_curve::shaders().step_by(2).map(ShaderStage::id).collect::<Vec<_>>()).expect("three curves");
    for (lookups, curves) in [
        (vec![], vec![authored]),
        (vec![&small, &other], vec![authored]),
        (vec![&large], vec![authored, uniform, storage]),
        (vec![&other, &large], vec![authored, uniform, storage]),
    ] {
        let stages = layer.preload_stages(lookups);
        let asked: HashSet<_> = stages.iter().filter(|stage| stage.name == CURVE).filter_map(|stage| stage.kind.full_screen_shader()).collect();
        assert_eq!(asked, HashSet::from_iter(curves));
        for stage in [None, Some(0), Some(1)].into_iter().flat_map(|entry| &layer.chain(entry).stages) {
            assert!(
                stages.iter().any(|asked| asked.targets == stage.targets && asked.kind.full_screen_shader() == stage.kind.full_screen_shader()),
                "{} of another palette entry", stage.name
            );
        }
        let registered = layer.shaders();
        assert!(stages.iter().filter_map(|stage| stage.kind.full_screen_shader()).all(|id| registered.iter().any(|shader| shader.id() == id)));
    }
}

#[test]
fn palette_bloom_blends_two_lut_alphas_in_actual_hdr_variants_on_gpu() {
    let Some(gpu) = crate::harness::device::gpu_for("palette_bloom_blends_two_lut_alphas_in_actual_hdr_variants_on_gpu") else { return };
    let size = [8, 4];
    let view = FlyingCamera::default().view(size);
    let scene = Scene::default();
    let visible = VisibleSet::default();
    let mut caches = ResourceCaches::new(gpu, Budget::UNLIMITED);
    let [first, second] = ramps();
    let layer = H4BloomLayer::for_palette(0, LOAD, &[ENTRY], &[BloomIntensity::Graded(first.bloom.clone()), BloomIntensity::Graded(second.bloom.clone())]);
    let seed = ShaderStage {
        label: "palette bloom HDR seed",
        source: StageSource::Wgsl(Arc::from(
            "@fragment fn fs_main(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {\n\
                return select(vec4<f32>(0.25, 0.25, 0.25, 1.0), vec4<f32>(0.21875, 0.21875, 0.21875, 0.015625), p.x < 4.0);\n\
            }"
        )),
        entry: "fs_main".into(),
    };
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
    frame.shaders.push(seed);
    frame.stages.extend(layer.chain(None).stages[..2].iter().cloned());
    let registered = frame.shaders.len();
    let curve_target = frame.stages[2].targets.clone();
    assert_eq!(curve_target.inputs, [TargetRef::Frame(TEMP), TargetRef::Hdr]);
    assert_eq!(curve_target.color, [TargetRef::Frame(SMALL)]);

    for format in [TextureFormat::Rgba16Float, TextureFormat::Rg11b10Ufloat] {
        let packed = format == TextureFormat::Rg11b10Ufloat;
        if packed && !gpu.packed_hdr_targets() {
            eprintln!("skip packed HDR palette bloom: Rg11b10Ufloat targets unavailable");
            continue;
        }
        let outputs = SceneTargets::new_with_hdr(gpu, size, format);
        let (dest_format, dest_size, ordinal) = frame.targets_for_output(gpu, &outputs)[SMALL as usize];
        assert_eq!(dest_size, [2, 1]);
        let shader = frame.stages[2].kind.full_screen_shader_for(format);
        for (entry, settings, baseline) in [(None, LOAD, &first), (Some(0), ENTRY, &second)] {
            let pair = |w0, w1| [(&first, w0), (&second, w1)];
            for lookups in [
                &[][..],
                &[(baseline, 0.0)][..],
                &[(&first, 0.0)][..],
                &[(&second, 0.125)][..],
                &pair(0.25, 0.5)[..],
                &pair(0.75, 0.25)[..],
                &pair(0.5, 0.0)[..],
                &pair(0.0, 0.0)[..],
            ] {
                swap_bloom(&mut frame.stages, layer.chain(entry));
                layer.set_curve(&mut frame, entry, lookups);
                assert_eq!(frame.stages[2].targets, curve_target);
                assert_eq!(frame.stages[1].kind.full_screen_shader(), layer.chain(entry).stages[0].kind.full_screen_shader());
                assert_eq!(frame.stages[2].kind.full_screen_shader_for(format), shader, "palette changes and weights reuse the compiled curve");
                assert_eq!(frame.shaders.len(), registered);
                let stats = draw_until_ready(gpu, &frame, &scene, &visible, &mut caches, &view, &outputs);
                assert_eq!((stats.stages, stats.pipeline_switches, stats.draws_waiting), (3, 3, 0), "{stats:?}");
                assert!(stats.errors.is_empty(), "{stats:?}");
                let dest = caches.meshes.frame.target_nth(gpu, dest_format, dest_size, ordinal);
                let pixels = read_back_rgba16f(gpu, &dest);
                assert_eq!(pixels.len(), 8);
                let hdr = read_back_hdr(gpu, &outputs.hdr);
                for (index, pixel) in hdr.as_chunks::<4>().0.iter().enumerate() {
                    let expected = if index % 8 < 4 { [0.21875, 0.21875, 0.21875, if packed { 1.0 } else { 0.015625 }] } else { [0.25, 0.25, 0.25, 1.0] };
                    assert_eq!(pixel.map(half_to_f32), expected, "HDR source texel {index} was changed");
                }
                for (x, pixel) in pixels.as_chunks::<4>().0.iter().enumerate() {
                    // Expanded luma 1.75 and 2.0 are below and above the
                    // packed self-illumination ramp, respectively.
                    let c = [1.75, 2.0][x];
                    let a = if packed { 0.0 } else { [1.0 / 64.0, 1.0 / 32.0][x] };
                    let lut0 = [3.0 / 8.0, 1.0 / 2.0][x];
                    let lut1 = 3.0 / 4.0;
                    let intensity = match lookups {
                        [] => a,
                        [(lut, _)] => if std::ptr::eq(*lut, &first) { lut0 } else { lut1 },
                        [(_, w0), (_, w1)] => {
                            let weight = w0 + w1;
                            a * (1.0 - weight) + (w0 * lut0 + w1 * lut1) * weight
                        }
                        _ => unreachable!(),
                    };
                    let self_illum = if packed { [0.0, 1.0 / 32.0][x] } else { a };
                    let rgb = c * (settings.highlight * intensity + settings.self_illum * self_illum + settings.inherent);
                    assert_eq!(pixel.map(half_to_f32), [rgb, rgb, rgb, intensity], "{format:?}, {entry:?}, pixel {x}, weights {:?}", lookups.iter().map(|(_, w)| *w).collect::<Vec<_>>());
                }
            }
        }
    }
}

#[test]
fn palette_bloom_projects_both_32_cubed_storage_volumes_on_gpu() {
    const POINTS: [[usize; 3]; 8] = [
        [31, 31, 31], [31, 31, 0], [2, 5, 20], [1, 4, 11],
        [0, 0, 0], [5, 2, 20], [0, 0, 31], [9, 3, 6],
    ];
    // Exact texel centers, including independent x/y steps and both ends
    // of z. The second volume's z axis is read in reverse.
    const FIRST: [f32; 8] = [1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
    const SECOND: [f32; 8] = [0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0];
    let Some(gpu) = crate::harness::device::gpu_for("palette_bloom_projects_both_32_cubed_storage_volumes_on_gpu") else { return };
    let size = [32, 4];
    let view = FlyingCamera::default().view(size);
    let scene = Scene::default();
    let visible = VisibleSet::default();
    let mut caches = ResourceCaches::new(gpu, Budget::UNLIMITED);
    let volume = |samples: [f32; 8], reverse_z: bool| {
        let mut alpha = vec![0; 32usize.pow(3)];
        for ([x, y, z], sample) in POINTS.into_iter().zip(samples) {
            let z = if reverse_z { 31 - z } else { z };
            alpha[(z * 32 + y) * 32 + x] = (sample * 255.0) as u8;
        }
        lookup(BloomGrading {
            size: [32; 3],
            alpha: alpha.into(),
            scale: [1.0 / 8.0, 1.0 / 8.0, if reverse_z { -1.0 / 8.0 } else { 1.0 / 8.0 }],
            offset: [1.0 / 64.0, 1.0 / 64.0, if reverse_z { 63.0 / 64.0 } else { 1.0 / 64.0 }],
        })
    };
    let first = volume(FIRST, false);
    let second = volume(SECOND, true);
    let settings = H4BloomSettings { highlight: 1.0, ..H4BloomSettings::NONE };
    let layer = H4BloomLayer::for_palette(0, settings, &[], &[BloomIntensity::Graded(first.bloom.clone())]);
    let colors = POINTS.map(|[x, y, z]| wgsl_vec4([x as f32 / 32.0, y as f32 / 32.0, z as f32 / 32.0, 0.0])).join(", ");
    let seed = ShaderStage {
        label: "palette bloom storage projection seed",
        source: StageSource::Wgsl(Arc::from(format!(
            "@fragment fn fs_main(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {{\n\
                var colors = array<vec4<f32>, 8>({colors});\n\
                return colors[u32(p.x) / 4u];\n\
            }}"
        ))),
        entry: "fs_main".into(),
    };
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
    frame.stages.extend(layer.chain(None).stages[..2].iter().cloned());
    frame.shaders.push(seed);
    layer.set_curve(&mut frame, None, &[(&first, 0.25), (&second, 0.5)]);
    let bytes = frame.stages[2].kind.full_screen_constants().unwrap().len() * 16;
    assert_eq!(bytes, 87_504);
    let outputs = SceneTargets::new(gpu, size);
    // Simulate a tighter host device contract without allocating an
    // oversized buffer. A refusal is final, so it must not hold the picture:
    // the pass is reported and left out, and the stages around it draw.
    let left_out = |refused: &crate::render::render::FrameStats| {
        !refused.picture_held && refused.draws_waiting == 0 && (refused.stages, refused.pipeline_switches) == (3, 2)
    };
    let mut restricted = gpu.clone();
    restricted.limits.max_storage_buffers_per_shader_stage = 1;
    restricted.limits.max_buffer_size = bytes as u64;
    restricted.limits.max_storage_buffer_binding_size = bytes as u64 - 16;
    let refused = draw_until_ready(&restricted, &frame, &scene, &visible, &mut caches, &view, &outputs);
    assert!(left_out(&refused), "{refused:?}");
    assert_eq!(refused.bind_groups_refused, 1);
    assert!(refused.errors.iter().any(|error| error.contains("87504 bytes of read-only storage constants") && error.contains("87488 bytes")), "{refused:?}");
    restricted.limits.max_storage_buffer_binding_size = bytes as u64;
    restricted.limits.max_buffer_size = bytes as u64 - 16;
    let refused = draw_until_ready(&restricted, &frame, &scene, &visible, &mut caches, &view, &outputs);
    assert!(left_out(&refused), "{refused:?}");
    assert!(refused.errors.iter().any(|error| error.contains("87488 bytes")), "{refused:?}");
    restricted.limits.max_storage_buffers_per_shader_stage = 0;
    let refused = draw_until_ready(&restricted, &frame, &scene, &visible, &mut caches, &view, &outputs);
    assert!(left_out(&refused), "{refused:?}");
    assert!(refused.errors.iter().any(|error| error.contains("allows no storage buffers")), "{refused:?}");
    if gpu.limits.max_storage_buffers_per_shader_stage == 0
        || (bytes as u64) > gpu.limits.max_storage_buffer_binding_size.min(gpu.limits.max_buffer_size)
    {
        eprintln!("skip 32³ bloom storage projection: device cannot bind {bytes} bytes of read-only fragment storage");
        return;
    }

    // A single large cube uses the 64 KiB uniform on a device that can
    // bind it. A device with a smaller uniform limit can still draw the
    // same complete volume through the pre-registered storage counterpart.
    let mut uniform_limited = gpu.clone();
    uniform_limited.limits.max_uniform_buffer_binding_size = (64 * 1024 - 16).min(gpu.limits.max_uniform_buffer_binding_size);
    layer.set_curve(&mut frame, None, &[(&first, 0.0)]);
    assert_eq!(frame.stages[2].kind.full_screen_constants().unwrap().len(), UNIFORM_MAX_ROWS);
    let stats = draw_until_ready(&uniform_limited, &frame, &scene, &visible, &mut caches, &view, &outputs);
    assert_eq!((stats.stages, stats.pipeline_switches, stats.draws_waiting), (3, 3, 0), "{stats:?}");
    assert!(stats.errors.is_empty(), "{stats:?}");
    let (dest_format, dest_size, ordinal) = frame.targets_for_output(gpu, &outputs)[SMALL as usize];
    let dest = caches.meshes.frame.target_nth(gpu, dest_format, dest_size, ordinal);
    let pixels = read_back_rgba16f(gpu, &dest);
    let alphas: Vec<_> = pixels.as_chunks::<4>().0.iter().map(|pixel| half_to_f32(pixel[3])).collect();
    assert_eq!(alphas, FIRST);
    layer.set_curve(&mut frame, None, &[(&first, 0.25), (&second, 0.5)]);

    for format in [TextureFormat::Rgba16Float, TextureFormat::Rg11b10Ufloat] {
        if format == TextureFormat::Rg11b10Ufloat && !gpu.packed_hdr_targets() {
            continue;
        }
        let outputs = SceneTargets::new_with_hdr(gpu, size, format);
        let (dest_format, dest_size, ordinal) = frame.targets_for_output(gpu, &outputs)[SMALL as usize];
        assert_eq!(dest_size, [8, 1]);
        let shader = frame.stages[2].kind.full_screen_shader_for(format);
        let mut draw_projected = |frame: &FrameDesc| {
            let stats = draw_until_ready(gpu, frame, &scene, &visible, &mut caches, &view, &outputs);
            assert_eq!((stats.stages, stats.pipeline_switches, stats.draws_waiting), (3, 3, 0), "{stats:?}");
            assert!(stats.errors.is_empty(), "{stats:?}");
            let dest = caches.meshes.frame.target_nth(gpu, dest_format, dest_size, ordinal);
            read_back_rgba16f(gpu, &dest).as_chunks::<4>().0.iter().map(|pixel| pixel.map(half_to_f32)).collect::<Vec<_>>()
        };
        for (w0, w1) in [(0.5, 0.25), (0.25, 0.5)] {
            layer.set_curve(&mut frame, None, &[(&first, w0), (&second, w1)]);
            assert_eq!(frame.stages[2].kind.full_screen_shader_for(format), shader);
            let got = draw_projected(&frame);
            let expected = std::array::from_fn::<_, 8, _>(|i| {
                let [r, g, b] = POINTS[i].map(|v| v as f32 / 4.0);
                let alpha = (w0 * FIRST[i] + w1 * SECOND[i]) * (w0 + w1);
                [r * alpha, g * alpha, b * alpha, alpha]
            });
            assert_eq!(got, expected, "{format:?}, weights {w0}, {w1}");
        }
        let mut bad = frame.clone();
        let StageKind::FullScreenByHdr { constants: Some(rows), .. } = &mut bad.stages[2].kind else { panic!("expected a storage curve") };
        // Negative control: zero the discarded tail as if there were
        // only 64 KiB of LUT constants. The first volume's deepest texel
        // survives, but the same deepest texel in the second is gone.
        Arc::make_mut(rows)[UNIFORM_MAX_ROWS..].fill([0.0; 4]);
        let truncated = draw_projected(&bad);
        assert_eq!(truncated[0][3], 3.0 / 16.0);
        assert_eq!(truncated[1][3], 0.0);

        let mut bad = frame.clone();
        let StageKind::FullScreenByHdr { constants: Some(rows), .. } = &mut bad.stages[2].kind else { panic!("expected a storage curve") };
        // Negative control: floor instead of ceil when stepping past the
        // first cube's partial last row. This shifts even the second
        // volume's samples that lie below the 64 KiB cutoff.
        Arc::make_mut(rows)[4][3] -= 1.0;
        let misstepped = draw_projected(&bad);
        assert_eq!(misstepped[5][3], 0.0, "{format:?}: second lookup's mid-volume marker was shifted");
    }
}
