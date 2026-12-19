//! Sapien's linear DXGI 26 scene target and 159/8–9 bloom, on still kit views.

use super::*;
use blam_sim::bitmaps::bitmap_images::{Image, read_gen3_bitmap};
use blam_sim::render::camera_fx_settings_halo4::halo4_post_choice;
use blam_sim::structures::cluster_partitions::engine_point;
use blam_tags::math::{floating_point_tools::f32_to_half, real_math::lerp};
use crate::rasterizer::read_back_hdr;
use crate::render::color_grading_halo4::h4_grading_scale_offset;
use crate::render::screen_postprocess_halo4::{BloomGrading, H4BloomSettings};
use crate::render::views::render_player_view_halo4::halo4_bloom_settings;
use wgpu::TextureFormat::{Rg11b10Ufloat, Rgba16Float};

#[derive(PartialEq)]
struct Shot {
    hdr: Vec<u16>,
    input: Vec<u16>,
    preblur: Vec<u16>,
    final_color: Vec<u8>,
}

fn checkpoint(frame: &mut FrameDesc, at: usize, from: TargetRef, desc: TargetDesc) -> TargetRef {
    let to = TargetRef::Frame(frame.targets.len() as u32);
    frame.stages.insert(at, StageDesc {
        name: desc.name,
        kind: StageKind::Copy { from: from.index(), to: to.index() },
        ..Default::default()
    });
    frame.targets.push(desc);
    to
}

fn report_rgb<T: Copy>(name: &str, a: &[T], b: &[T], decode: impl Fn(T) -> f32) -> usize {
    assert_eq!(a.len(), b.len());
    let mut diff = Difference::default();
    let mut nonfinite = 0;
    for (a, b) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        let delta: [f32; 3] = std::array::from_fn(|c| decode(b[c]) - decode(a[c]));
        if !delta.iter().all(|v| v.is_finite()) {
            nonfinite += 1;
            continue;
        }
        diff.changed += usize::from(delta != [0.0; 3]);
        for (c, d) in delta.into_iter().enumerate() {
            diff.mean[c] += f64::from(d);
            diff.mean_abs[c] += f64::from(d.abs());
            diff.max_abs[c] = diff.max_abs[c].max(d.abs());
        }
    }
    let count = a.len() / 4;
    let finite = (count - nonfinite) as f64;
    assert!(finite > 0.0, "{name}: no finite RGB comparisons");
    eprintln!("  {name}: {}/{count} changed, {nonfinite} nonfinite pairs; RGB mean {:?}, mean abs {:?}, max abs {:?}",
        diff.changed, diff.mean.map(|v| v / finite), diff.mean_abs.map(|v| v / finite), diff.max_abs);
    diff.changed
}

fn index(width: u32, [x, y]: [u32; 2]) -> usize {
    (y * width + x) as usize
}

fn curve_sample(input: &[u16], size: [u32; 2], output_size: [u32; 2], at: [u32; 2]) -> [f32; 4] {
    let pos = [0, 1].map(|i| (at[i] as f32 + 0.5) / output_size[i] as f32 * size[i] as f32 - 0.5);
    bilinear_at(size, pos, |at| input.as_chunks::<4>().0[index(size[0], at)].map(half_to_f32))
}

/// Clamp and interpolate at a source position in texels, where 0 is the
/// first texel's center. Callers choose how to map their taps to that space.
pub(super) fn bilinear_at<const N: usize>(size: [u32; 2], pos: [f32; 2], read: impl Fn([u32; 2]) -> [f32; N]) -> [f32; N] {
    let base = pos.map(f32::floor);
    let [fx, fy] = [0, 1].map(|i| pos[i] - base[i]);
    let texel = |dx: i32, dy: i32| {
        let x = (base[0] as i32 + dx).clamp(0, size[0] as i32 - 1) as u32;
        let y = (base[1] as i32 + dy).clamp(0, size[1] as i32 - 1) as u32;
        read([x, y])
    };
    let (a, b, c, d) = (texel(0, 0), texel(1, 0), texel(0, 1), texel(1, 1));
    std::array::from_fn(|i| lerp(lerp(a[i], b[i], fx), lerp(c[i], d[i], fx), fy))
}

// downsample_block_bloom_2x2.fx: 159/8–9 discard input alpha. Highlight
// comes from the grading LUT (or zero); fake SI is a separate RGB term.
pub(super) fn native_curve(sample: [f32; 4], settings: H4BloomSettings, lut: Option<&BloomGrading>, packed: bool) -> [f32; 4] {
    let rgb = [0, 1, 2].map(|i| sample[i].clamp(0.0, 1.0) * 8.0);
    let source_alpha = if packed { 0.0 } else { sample[3].min(1.0 / 32.0) };
    let highlight = lut.map_or(source_alpha, |lut| {
        lut.alpha_at(std::array::from_fn(|i| rgb[i] * lut.scale[i] + lut.offset[i]))
    });
    let [r, g, b] = rgb;
    let luma = r * 0.3086 + g * 0.6094 + b * 0.082;
    let si = if packed { ((luma - 1.8) * 10.0).clamp(0.0, 1.0) / 32.0 } else { source_alpha };
    let gain = settings.highlight * highlight + settings.self_illum * si + settings.inherent;
    [r * gain, g * gain, b * gain, highlight]
}

fn compare_level(
    game: GameId, scenario: &str, selection: Option<BspSelection>,
    position: [f32; 3], angles: (f32, f32), size: [u32; 2], samples: &[[u32; 2]],
) {
    let tags = kit_tags(game);
    let file = tags.join(format!("{}.scenario", scenario.replace('\\', "/")));
    assert!(file.is_file(), "editing kit scenario missing: {}", file.display());
    let gpu = crate::harness::device::gpu_for("packed level HDR").expect("windowless GPU");
    if !gpu.packed_hdr_targets() {
        eprintln!("{scenario}: skipped: GPU cannot render packed HDR");
        return;
    }
    let loaded = load_level(LevelRequest {
        host: crate::host::test_host(), tags_root: tags, kit_root: None, game,
        definitions_root: blam_tags::test_kits::definitions_root(),
        scenario: scenario.to_owned(), document: None, selection,
    }).expect("load kit level");
    let mut camera = loaded.start_camera();
    camera.position = engine_point(position);
    (camera.yaw, camera.pitch) = angles;
    camera.fov_y = game_vertical_fov(game, default_horizontal_fov_degrees(game), size[0] as f32 / size[1] as f32);
    let layers = LevelLayers::ALL_ON;
    let visible = visible_level_layered(&loaded.level, &loaded.scene, &camera, size, false, &mut Default::default(), layers);
    advance_level(&loaded.scene, &camera, size, LevelMoment::still(0.0));
    let scene = scene_at(&loaded.scene.scene, 0.0);
    let view = camera.view(size);
    let halo4 = loaded.scene.halo4.as_ref().unwrap();
    let stops = halo4.lighting.exposure.stops();
    let ascension = scenario == SCENARIO;
    if ascension {
        assert_eq!(stops, 1.5, "Ascension A's fixed exposure");
    }
    let fx = halo4.camera_fx.as_ref().expect("level camera FX");
    let reader = loaded.source.reader();
    let cluster = *halo4.cluster.lock().unwrap();
    let settings = halo4_bloom_settings(&reader, fx, fx.entry_index(cluster)).for_engine(game);
    let sources = fx.paths(cluster);
    let post = halo4_post_choice(&reader, &sources);
    let grading = post.grading.as_deref()
        .and_then(|path| read_gen3_bitmap(&reader, path, 0, blam_tags::bitmap::SamplerKind::Volume));
    eprintln!("  cluster {cluster:?}, camera sources {sources:?}, authored grading {:?}", post.grading);
    let lut = grading.as_ref().and_then(|(image, ..)| {
        let Image::Volume { width, height, depth, rgba } = image.as_ref() else { return None };
        let size = [*width, *height, *depth];
        let (scale, offset) = h4_grading_scale_offset(size);
        let offset = if game == GameId::Halo2Amp { [0.0; 3] } else { offset };
        Some(BloomGrading::from_rgba(size, rgba, scale, offset))
    });
    eprintln!("{scenario}: {size:?}, time 0, exposure {stops} stops, bloom {settings:?}");

    let mut frame = layered_frame(&loaded.scene, DebugColour::Game, layers);
    let curve_at = frame.stages.iter().position(|s| s.name == "halo4 bloom curve").expect("level bloom curve");
    let curve = &frame.stages[curve_at];
    let StageKind::FullScreenByHdr { rgba, packed, constants, .. } = &curve.kind else { panic!("expected the two native HDR variants") };
    assert_ne!(rgba, packed);
    let rows = constants.as_deref().expect("dynamic grading header");
    assert_eq!(rows[0][3], if lut.is_some() { 1.0 } else { 0.0 }, "159/8 without a LUT, 159/9 with a LUT");
    let input = curve.targets.inputs[0];
    let TargetRef::Frame(small) = curve.targets.color[0] else { panic!("expected aux_small") };
    let preblur_desc = TargetDesc {
        name: "packed HDR preblur checkpoint", ..frame.targets[small as usize].clone()
    };
    let preblur = checkpoint(&mut frame, curve_at + 1, TargetRef::Frame(small), preblur_desc);
    let downsample = frame.stages.iter().position(|s| s.name == "halo4 bloom downsample").unwrap();
    assert_eq!(frame.stages[downsample].targets.color, [input]);
    let hdr = checkpoint(&mut frame, downsample, TargetRef::Hdr, TargetDesc {
        name: "packed HDR before bloom", ..Default::default()
    });
    let mut forced = frame.clone();
    let curve = forced.stages.iter_mut().find(|s| s.name == "halo4 bloom curve").unwrap();
    let StageKind::FullScreenByHdr { rgba, packed, .. } = &mut curve.kind else { unreachable!() };
    *rgba = *packed;

    let mut caches = ResourceCaches::new(gpu, Budget { limit_bytes: u64::MAX });
    let packed_targets = SceneTargets::for_frame(gpu, size, &frame);
    let rgba_targets = SceneTargets::new(gpu, size);
    assert_eq!(packed_targets.hdr.format, Rg11b10Ufloat);
    assert_eq!(rgba_targets.hdr.format, Rgba16Float);

    // The HDR clear is exactly representable in half. The discarded low
    // bits are below halfway, so nearest and truncating encoders agree.
    let half = [0x3c17, 0x3c27, 0x3c2f, 0x3800];
    let clear = FrameDesc {
        stages: vec![StageDesc {
            name: "HDR precision control",
            targets: TargetSet { color: vec![TargetRef::Hdr], ..Default::default() },
            clear: Some(ClearValues { color: Some(half.map(|h| f64::from(half_to_f32(h)))), ..Default::default() }),
            ..Default::default()
        }],
        ..Default::default()
    };
    for (targets, expected) in [
        (SceneTargets::new(gpu, [1, 1]), half),
        (SceneTargets::for_frame(gpu, [1, 1], &frame), [0x3c10, 0x3c20, 0x3c20, 0x3c00]),
    ] {
        let stats = draw_until_ready(gpu, &clear, &scene, &visible.visible, &mut caches, &view, &targets);
        assert!(stats.errors.is_empty(), "{stats:?}");
        assert_eq!(read_back_hdr(gpu, &targets.hdr).as_slice(), &expected);
    }

    let mut draw = |frame: &FrameDesc, targets: &SceneTargets| {
        let layout = frame.targets_for_output(gpu, targets);
        let stats = draw_until_ready(gpu, frame, &scene, &visible.visible, &mut caches, &view, targets);
        assert!(stats.draws > 0 && stats.draws_waiting == 0 && stats.pipelines_failed == 0 && stats.missing_textures == 0 && stats.errors.is_empty(), "{stats:?}");
        let mut read = |reference| {
            let TargetRef::Frame(i) = reference else { unreachable!() };
            let (format, extent, nth) = layout[i as usize];
            let tex = caches.meshes.frame.target_nth(gpu, format, extent, nth);
            read_back_hdr(gpu, &tex)
        };
        Shot { hdr: read(hdr), input: read(input), preblur: read(preblur), final_color: read_back_rgba8(gpu, &targets.ldr) }
    };
    let packed = draw(&frame, &packed_targets);
    let rgba = draw(&frame, &rgba_targets);
    let curve = draw(&forced, &rgba_targets);
    let repeat = draw(&frame, &packed_targets);
    assert!(packed == repeat, "unchanged packed repeat, including the curve input and output");
    assert!(rgba.hdr == curve.hdr && rgba.input == curve.input, "forcing a curve leaves its inputs bit-identical");
    for (name, a, b, format_change) in [
        ("format (packed curve held)", &curve, &packed, true),
        ("curve (RGBA held)", &rgba, &curve, false),
    ] {
        eprintln!("  {name}:");
        let hdr_changes = report_rgb("linear scene HDR", &a.hdr, &b.hdr, half_to_f32);
        report_rgb("linear preblur", &a.preblur, &b.preblur, half_to_f32);
        let final_changes = report_rgb("final RGB (byte steps)", &a.final_color, &b.final_color, f32::from);
        if format_change {
            assert!(hdr_changes > 0 && final_changes > 0, "scene target format must affect this view");
        }
        if ascension && !format_change {
            assert!(final_changes > 0, "Ascension's curve changes the final composite");
        }
    }

    let extent = |reference| {
        let TargetRef::Frame(i) = reference else { unreachable!() };
        frame.targets[i as usize].size_at(size)
    };
    let (input_size, small_size) = (extent(input), extent(preblur));
    let input_at = |shot: &Shot, at| curve_sample(&shot.input, input_size, small_size, at);
    let check_curve = |at, shot: &Shot, fake_si| {
        let sample = input_at(shot, at);
        let expected = native_curve(sample, settings, lut.as_ref(), fake_si);
        let actual = shot.preblur.as_chunks::<4>().0[index(small_size[0], at)];
        eprintln!("    {at:?} curve input {sample:?}, expected {expected:?}, actual {:?}", actual.map(half_to_f32));
        for (c, expected) in expected.into_iter().take(3).enumerate() {
            let measured = half_to_f32(actual[c]);
            // Allow two binary16 steps for filtering arithmetic and the store.
            assert!(expected.is_finite() && measured.is_finite()
                && (measured == expected || actual[c].abs_diff(f32_to_half(expected)) <= 2),
                "159 preblur at {at:?}, lane {c}: {measured} vs {expected}");
        }
    };
    for &[x, y] in samples {
        let full = [x, size[1] - 1 - y]; // top-down fixture coordinates
        let small = [0, 1].map(|axis| ((full[axis] as f32 + 0.5) * small_size[axis] as f32 / size[axis] as f32) as u32);
        let p = index(size[0], full);
        eprintln!("  level pixel [{x}, {y}], preblur texel {small:?}");
        for (name, shot, fake_si) in [("packed", &packed, true), ("RGBA", &rgba, false), ("RGBA + packed curve", &curve, true)] {
            eprintln!("    {name}: linear HDR {:?}, final {:?}",
                &shot.hdr.as_chunks::<4>().0[p].map(half_to_f32)[..3], &shot.final_color.as_chunks::<4>().0[p][..3]);
            check_curve(small, shot, fake_si);
        }
    }

    if ascension {
        assert_eq!((settings.self_illum, settings.highlight, settings.inherent), (30.0, 0.0, 0.0));
        // Find the strongest positive native response in the real scene
        // input, with the two curves fed the very same RGBA samples.
        let gain = |at| {
            let sample = input_at(&rgba, at);
            if !sample.iter().all(|v| v.is_finite()) {
                return 0.0;
            }
            let packed = native_curve(sample, settings, None, true);
            if packed[..3] == [0.0; 3] {
                return 0.0;
            }
            let rgba = native_curve(sample, settings, None, false);
            [0, 1, 2].map(|i| packed[i] - rgba[i]).into_iter().fold(0.0, f32::max)
        };
        let [w, h] = small_size;
        let spike = (0..h).flat_map(|y| (0..w).map(move |x| [x, y]))
            .max_by(|&a, &b| gain(a).total_cmp(&gain(b))).unwrap();
        assert!(gain(spike) > 0.0, "the native fake-SI term must light a real Ascension bloom input");
        eprintln!("  Ascension real input spike at {spike:?}: predicted RGB gain {}", gain(spike));
        check_curve(spike, &rgba, false);
        check_curve(spike, &curve, true);
        check_curve(spike, &packed, true);
        let p = 4 * index(w, spike);
        assert!((p..p + 3).any(|i| half_to_f32(curve.preblur[i]) > half_to_f32(rgba.preblur[i])));
        assert!(packed.preblur[p..p + 3].iter().any(|&v| half_to_f32(v) > 0.0), "the actual packed target also carries the spike");
    }
}

#[test]
#[ignore = "read-only H2AMP kit and packed-HDR GPU: Ascension camera A"]
fn ascension_a_packed_hdr_and_native_bloom() {
    compare_level(GameId::Halo2Amp, SCENARIO, Some(BspSelection::ZoneSet(0)),
        [-23.54, 9.83, 7.25], (-0.40, -0.30), SIZE, &[SKY, TERRAIN, COVERED_TERRAIN]);
}

#[test]
#[ignore = "read-only H2AMP kit and packed-HDR GPU: Zanzibar view D"]
fn zanzibar_d_packed_hdr_and_native_bloom() {
    compare_level(GameId::Halo2Amp, r"levels\sway\ca_zanzibar\ca_zanzibar", None,
        [-25.57, -6.25, 7.62], (1.886, 0.057), [1230, 784],
        &[[615, 235], [922, 117], [615, 486], [246, 666]]);
}

#[test]
#[ignore = "read-only Halo 4 kit and packed-HDR GPU: Valhalla base view"]
fn halo4_valhalla_packed_hdr_and_native_bloom() {
    compare_level(GameId::Halo4, r"levels\multi\z11_valhalla\z11_valhalla", None,
        [83.22, 98.97, 4.46], (-2.0, -0.5), [640, 400], &[[320, 200], [160, 100]]);
}
