//! Gore Valley's pre-blur exposure chain, against the H2AMP kit shader formulas.

use super::*;
use super::packed::{bilinear_at, native_curve};
use blam_sim::bitmaps::bitmap_images::{Image, read_gen3_bitmap};
use blam_sim::render::camera_fx_settings_halo4::{H4ExposureMeter, halo4_post_choice};
use blam_sim::structures::cluster_partitions::engine_point;
use blam_tags::math::floating_point_tools::f32_to_half;
use crate::rasterizer::read_back_hdr;
use crate::render::screen_postprocess_halo4::{BloomGrading, H4_EXPOSURE_STAGE};
use crate::render::views::render_player_view_halo4::halo4_bloom_settings;
use wgpu::TextureFormat::{Rg11b10Ufloat, Rgba16Float};

const WEIGHTS: &str = r"shaders\default_bitmaps\bitmaps\auto_exposure_weight";

struct Surface {
    size: [u32; 2],
    texels: Vec<u16>,
}

impl Surface {
    fn read(gpu: &Gpu, texture: &GpuTexture, size: [u32; 2]) -> Self {
        assert_eq!(texture.size, [size[0], size[1], 1]);
        let texels = read_back_hdr(gpu, texture);
        assert_eq!(texels.len(), 4 * (size[0] * size[1]) as usize);
        Self { size, texels }
    }

    fn sample(&self, pos: [f32; 2]) -> [f32; 4] {
        bilinear_at(self.size, pos, |[x, y]| self.texels.as_chunks::<4>().0[(y * self.size[0] + x) as usize].map(half_to_f32))
    }

    fn check(&self, stage: &str, expected: impl Fn([u32; 2]) -> [f32; 4]) {
        for (i, &actual) in self.texels.as_chunks::<4>().0.iter().enumerate() {
            let [x, y] = [i as u32 % self.size[0], i as u32 / self.size[0]];
            for (lane, (bits, want)) in actual.into_iter().zip(expected([x, y])).enumerate() {
                let got = half_to_f32(bits);
                // Allow two binary16 steps at a pass boundary. Near zero,
                // allow a few millionths for different F32 interpolation
                // order (the CPU works in texel space).
                assert!(got.is_finite() && want.is_finite()
                    && ((got - want).abs() <= 4e-6 || bits.abs_diff(f32_to_half(want)) <= 2),
                    "{stage} {:?} at stored ({x}, {y}), lane {lane}: GPU {got}, kit formula {want}", self.size);
            }
        }
    }
}

fn source_center(pixel: [u32; 2], output: [u32; 2], source: [u32; 2]) -> [f32; 2] {
    std::array::from_fn(|axis| ((f64::from(pixel[axis]) + 0.5) * f64::from(source[axis]) / f64::from(output[axis]) - 0.5) as f32)
}

fn gaussian(input: &Surface, center: [f32; 2]) -> [f32; 4] {
    // downsample_4x4_gaussian.fx, PC: equal-weight bilinear taps in source
    // texels and the tiny nonzero accumulator seed.
    let mut sum = [1e-8; 4];
    for dy in [-3.0, -1.0, 1.0, 3.0] {
        for dx in [-3.0, -1.0, 1.0, 3.0] {
            for (total, value) in sum.iter_mut().zip(input.sample([center[0] + dx, center[1] + dy])) {
                *total += value;
            }
        }
    }
    sum.map(|value| value / 16.0)
}

fn meter(mini: &Surface, weights: &StoredTexels, sensitivity: f32) -> f32 {
    // exposure_downsample.fx: the centers of the 12×8 normalized grid,
    // even when the actual mini is smaller. Iterate in the kit's top-down
    // coordinates and flip only the captured mini, which is bottom-up.
    let (mut sum, mut log_sum, mut total) = (0.0, 0.0, 0.0);
    for x in 0..12 {
        for y in 0..8 {
            let u = (x as f32 + 0.5) / 12.0;
            let v = (y as f32 + 0.5) / 8.0;
            let weight_size = [weights.width, weights.height];
            let [weight] = bilinear_at(weight_size, [u * weights.width as f32 - 0.5, v * weights.height as f32 - 0.5],
                |[x, y]| [weights.texel(0, x, y).expect("weight texel")[1]]);
            let [r, g, b, _] = mini.sample([u * mini.size[0] as f32 - 0.5, (1.0 - v) * mini.size[1] as f32 - 0.5]);
            let intensity = 0.3086 * r + 0.6094 * g + 0.0820 * b;
            sum += weight * intensity;
            log_sum += weight * (1e-5 + intensity).log2();
            total += weight;
        }
    }
    assert!(total > 0.0, "the authored mask weights the mini");
    sensitivity * (1e-5 + sum / total).log2() + (1.0 - sensitivity) * log_sum / total
}

#[test]
#[ignore = "read-only Halo 4 kit and GPU: two Gore Valley exposure layouts"]
fn gore_valley_held_exposure_matches_kit_reductions() {
    const SCENARIO: &str = r"levels\multi\ca_gore_valley\ca_gore_valley";
    const PASSES: [&str; 5] = ["halo4 bloom downsample", "halo4 bloom curve", "halo4 bloom tiny", "halo4 bloom mini", H4_EXPOSURE_STAGE];
    const SURFACES: [&str; 5] = ["accum_LDR_temp", "aux_small", "aux_tiny", "aux_mini", crate::render::views::render_player_view::EXPOSURE_TARGET_NAME];

    let game = GameId::Halo4;
    let tags = kit_tags(game);
    let file = tags.join("levels/multi/ca_gore_valley/ca_gore_valley.scenario");
    if !file.exists() {
        blam_tags::test_kits::skip_missing("BLAM_TEST_H4EK", &file);
        return;
    }
    let Some(gpu) = crate::harness::device::gpu_for("Gore Valley exposure reductions") else { return };
    let loaded = load_level(LevelRequest {
        host: crate::host::test_host(), tags_root: tags, kit_root: None, game,
        definitions_root: blam_tags::test_kits::definitions_root(),
        scenario: SCENARIO.to_owned(), document: None, selection: None,
    }).expect("load Gore Valley");
    let tags = loaded.source.tags();
    let globals = tags.read_tag("rasterizer_globals", r"globals\rasterizer_globals").expect("Halo 4 rasterizer globals");
    let weight_path = elements(globals.root(), "default bitmaps").get(7)
        .and_then(|entry| entry.read_tag_ref_path("default bitmaps")).expect("rasterizer default bitmap 7");
    assert!(weight_path.replace('/', "\\").eq_ignore_ascii_case(WEIGHTS), "meter mask: {weight_path}");
    let weight_tag = tags.read_tag("bitmap", WEIGHTS).expect("Halo 4's auto-exposure weight bitmap");
    let weights = StoredTexels::from_tag(&weight_tag, 0).expect("meter weights decode");
    assert_eq!([weights.width, weights.height], [18, 10]);

    let mut camera = loaded.start_camera();
    camera.position = engine_point([-20.0, 19.0, -1.0]);
    (camera.yaw, camera.pitch, camera.fov_y) = (std::f32::consts::PI, 0.0, 1.0);
    let part = loaded.scene.halo4.as_ref().unwrap();
    let fx = part.camera_fx.as_ref().expect("level camera FX");
    let reader = loaded.source.reader();
    let layers = LevelLayers::ALL_ON;
    let mut caches = ResourceCaches::new(gpu, Budget { limit_bytes: u64::MAX });
    for (size, sizes) in [
        ([480, 270], [[240, 135], [120, 68], [30, 17], [8, 4], [1, 1]]),
        ([640, 360], [[320, 180], [160, 90], [40, 23], [10, 6], [1, 1]]),
    ] {
        *part.exposure_meter.lock().unwrap() = Some(H4ExposureMeter::at(0.0));
        let visible = visible_level_layered(&loaded.level, &loaded.scene, &camera, size, false, &mut Default::default(), layers);
        advance_level(&loaded.scene, &camera, size, LevelMoment::still(0.0));
        let cluster = *part.cluster.lock().unwrap();
        assert!(cluster.is_some(), "the interior camera is in a cluster");
        let values = fx.values(cluster);
        assert!(values.exposure.auto);
        let sources = fx.paths(cluster);
        let settings = halo4_bloom_settings(&reader, fx, fx.entry_index(cluster));
        let post = halo4_post_choice(&reader, &sources);
        let lut = post.grading.as_deref().map(|path| {
            let (image, ..) = read_gen3_bitmap(&reader, path, 0, blam_tags::bitmap::SamplerKind::Volume).expect("camera grading bitmap");
            let Image::Volume { width, height, depth, rgba } = image.as_ref() else { panic!("expected a grading volume") };
            let size = [*width, *height, *depth];
            let scale = size.map(|n| (n - 1) as f32 / n as f32);
            let offset = size.map(|n| 0.5 / n as f32);
            BloomGrading::from_rgba(size, rgba, scale, offset)
        });

        let mut frame = layered_frame(&loaded.scene, DebugColour::Game, layers);
        let indices = PASSES.map(|name| frame.stages.iter().position(|s| s.name == name).expect(name));
        assert!(indices.windows(2).all(|pair| pair[0] < pair[1]));
        frame.stages.truncate(indices[4] + 1);
        let mut input = TargetRef::Hdr;
        let outputs = std::array::from_fn::<_, 5, _>(|i| {
            let stage = &frame.stages[indices[i]];
            let expected_inputs = [input, TargetRef::Hdr];
            // The four bloom passes also read the scene dimensions. The
            // exposure shader has only the mini as a frame input.
            assert_eq!(stage.targets.inputs.as_slice(), &expected_inputs[..if i == 4 { 1 } else { 2 }], "{} sources", PASSES[i]);
            assert_eq!(stage.targets.color.len(), 1);
            let output = stage.targets.color[0];
            let TargetRef::Frame(index) = output else { panic!("{} needs a frame target", PASSES[i]) };
            assert_eq!(frame.targets[index as usize].name, SURFACES[i]);
            assert!(!frame.stages[indices[i]..].iter().any(|s| s.targets.color.contains(&input)
                || matches!(s.kind, StageKind::Copy { to, .. } if to == input.index())),
                "{} input must survive until readback", PASSES[i]);
            input = output;
            index as usize
        });
        let StageKind::FullScreenByHdr { rgba, packed, constants: Some(rows), .. } = &frame.stages[indices[1]].kind else {
            panic!("expected the normal level's shader 159 variants");
        };
        assert_ne!(rgba, packed);
        assert_eq!(rows[0], [settings.highlight, settings.self_illum, settings.inherent, u8::from(lut.is_some()) as f32]);
        if let Some(lut) = &lut {
            assert_eq!(rows[1][..3], lut.size.map(|side| side as f32));
            assert_eq!(rows[2][..3], lut.scale);
            assert_eq!(rows[3][..3], lut.offset);
        }

        let scene = scene_at(&loaded.scene.scene, 0.0);
        let view = camera.view(size);
        for format in [Rgba16Float, Rg11b10Ufloat] {
            if format == Rg11b10Ufloat && !gpu.packed_hdr_targets() {
                eprintln!("{size:?}: GPU cannot render packed HDR; checked RGBA16F");
                continue;
            }
            eprintln!("{size:?} {format:?}: cluster {cluster:?}, camera FX {sources:?}, LUT {:?}, held view {} stops, brightness {}, sensitivity {}",
                post.grading, part.lighting.exposure.stops(), values.exposure.brightness, values.exposure_sensitivity);
            let targets = SceneTargets::new_with_hdr(gpu, size, format);
            let layout = frame.targets_for_output(gpu, &targets);
            let stats = draw_until_ready(gpu, &frame, &scene, &visible.visible, &mut caches, &view, &targets);
            assert!(stats.draws > 0 && stats.draws_waiting == 0 && stats.pipelines_failed == 0
                && stats.missing_textures == 0 && stats.errors.is_empty(), "{stats:?}");
            let hdr = Surface::read(gpu, &targets.hdr, size);
            let [temp, small, tiny, mini, exposure] = std::array::from_fn(|i| {
                let (format, extent, ordinal) = layout[outputs[i]];
                assert_eq!((format, extent), (Rgba16Float, sizes[i]), "{}", SURFACES[i]);
                Surface::read(gpu, &caches.meshes.frame.target_nth(gpu, format, extent, ordinal), extent)
            });
            // Start each comparison from that pass's actual GPU input, so a
            // mismatch names the first bad pass rather than compounding error.
            temp.check("29 scene to temp", |at| hdr.sample(source_center(at, temp.size, hdr.size)));
            small.check("159 temp to small", |at| {
                let sample = temp.sample(source_center(at, small.size, temp.size));
                native_curve(sample, settings, lut.as_ref(), format == Rg11b10Ufloat)
            });
            tiny.check("49 small to tiny", |at| gaussian(&small, source_center(at, tiny.size, small.size)));
            mini.check("49 tiny to mini", |at| gaussian(&tiny, source_center(at, mini.size, tiny.size)));
            let first = mini.texels.as_chunks::<4>().0[0];
            assert!(mini.texels.as_chunks::<4>().0.iter().any(|texel| texel[..3] != first[..3]),
                "the interior fixture must supply spatially varying bloom RGB");
            let expected = meter(&mini, &weights, values.exposure_sensitivity);
            eprintln!("  35 exposure red: GPU {}, kit formula {expected}", half_to_f32(exposure.texels[0]));
            exposure.check("35 mini to exposure", |_| [expected; 4]);
        }
    }
}
