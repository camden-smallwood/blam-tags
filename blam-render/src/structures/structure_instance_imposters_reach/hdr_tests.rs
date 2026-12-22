//! Follow authored imposters from the shared albedo and normal surfaces into HDR.

use super::*;
use crate::rasterizer::rasterizer_readback::{read_back, read_back_hdr};
use crate::rasterizer::rasterizer_shader_definitions::{ShaderStage, StageSource};
use crate::render::render_stages::{StageKind, TargetDesc, TargetSet};
use crate::render::views::render_player_view_reach::{NORMAL_TARGET, SHADOW_MASK_TARGET};
use blam_sim::render::render_exposure::stops_exposure;
use wgpu::TextureFormat;

const APPLY: &str = "reach mask onto single pass";

#[test]
#[ignore = "Reach kit and GPU; fixed-view HDR and shadow mask control for the authored card"]
fn sword_slayer_card_imposter_hdr_and_mask() {
    check(InstanceImposterKind::Card, 266, camera([-123.59895, 47.514202, 26.433512], -1.5708796, -6.843_239_3e-9));
}

#[test]
#[ignore = "Reach kit and GPU; fixed-view HDR and shadow mask control for the authored polygon"]
fn sword_slayer_polygon_imposter_hdr_and_mask() {
    check(InstanceImposterKind::Polygon, 1631, camera([-128.52466, 45.030823, 23.738752], 0.0, std::f32::consts::FRAC_PI_2.next_down()));
}

fn check(kind: InstanceImposterKind, placement: u16, camera: FlyingCamera) {
    let Some(tags) = blam_tags::test_kits::game_kit_tags(GameId::HaloReach) else { return };
    let Some(gpu) = crate::harness::device::gpu_for("sword_slayer_imposter_hdr_and_mask") else { return };
    let source = LevelSource { host: crate::host::test_host(), tags_root: tags, game: GameId::HaloReach, definitions_root: blam_tags::test_kits::definitions_root(), kit_root: None };
    let provider = BackendTags::kit_folder(source.game, &source.tags_root, &source.definitions_root);
    let level = level_load(&provider, SCENARIO, Some(BspSelection::ZoneSet(0)), &CreationOptions::default()).expect("Sword Slayer zone set 0");
    let assembly = reach_level_assembly(&level, &provider);
    let scene = build_reach_level_scene(&level, &source, &assembly);
    let part = scene.reach.as_ref().expect("Reach part");
    let imposters = part.imposters.as_ref().expect("composed imposters");
    let entry = imposters.selection.entries.iter().find(|entry| entry.bsp == 0 && entry.imposter.instance == placement && entry.instance.is_some()).expect("linked stand-in");
    assert_eq!(entry.imposter.kind, kind);
    let original = crate::structures::structure_instance_imposters_reach::placed_instances(&scene.origins)[&(entry.bsp, placement)];
    let walked = visible_level(&level, &scene, &camera, SIZE, false, &mut CameraClusterState::default());
    assert!(walked.start.is_some() && walked.visible.instances.iter().any(|&(id, _)| id == original), "fixture is not reached by the camera's walk");
    let view = camera.view(SIZE);
    // Give the view-owned stages in the cloned endpoint frames the same
    // camera and cluster inputs as the normal level view.
    part.set_frame_view(view);
    part.set_frame_cluster(walked.start);
    part.set_frame_clusters(Some(walked.clusters.iter().map(|cluster| (cluster.bsp, cluster.cluster)).collect()));
    part.view_camera_fx();
    let stops = part.applied_stops.lock().expect("exposure").expect("applied exposure");
    assert_eq!(stops, 0.0, "the recorded camera's fixed exposure");
    assert_eq!(stops_exposure(stops)[3], 1.0, "the white-mask control is an identity");
    let frames = [Endpoint::Neither, Endpoint::Original, Endpoint::Imposter]
        .map(|mode| endpoint(&scene, &walked.visible, &view, entry, original, mode));
    let preferred = if gpu.packed_hdr_targets() { TextureFormat::Rg11b10Ufloat } else { TextureFormat::Rgba16Float };
    assert_eq!(frames[2].0.hdr_format(gpu), preferred, "the native level frame's accumulation preference");
    let mut caches = ResourceCaches::new(gpu, Budget { limit_bytes: u64::MAX });
    let srgb_loads = srgb_load_table(gpu, &mut caches);
    eprintln!("Sword Slayer BSP 0 placement {placement} {kind:?}: camera {:?}, yaw {}, pitch {}, {SIZE:?}, FOV {FOV}, cluster {:?}, exposure {stops}", camera.position, camera.yaw, camera.pitch, walked.start);
    let half = measure(gpu, &mut caches, &scene.scene, &view, &frames, entry, TextureFormat::Rgba16Float, &srgb_loads);
    if gpu.packed_hdr_targets() {
        let packed = measure(gpu, &mut caches, &scene.scene, &view, &frames, entry, TextureFormat::Rg11b10Ufloat, &srgb_loads);
        let pixels: Vec<_> = half.pixels.iter().copied().filter(|p| packed.pixels.binary_search(p).is_ok()).collect();
        assert!(pixels.len() >= MIN_INTERIOR, "only {} shared interior pixels across formats", pixels.len());
        eprintln!("packed minus half: {} common interior pixels", pixels.len());
        for &p in &pixels {
            assert_eq!(texel(&half.surfaces.albedo, p), texel(&packed.surfaces.albedo, p), "HDR storage changed surface 16 at pixel {p}");
            assert_eq!(texel(&half.surfaces.normal, p), texel(&packed.surfaces.normal, p), "HDR storage changed surface 17 at pixel {p}");
        }
        for (label, half, packed, must_differ) in [
            ("117 direct HDR control", &half.bake, &packed.bake, true),
            ("after 144", &half.masked, &packed.masked, false),
            ("original after static", &half.original, &packed.original, false),
            ("stand-in after static", &half.imposter, &packed.imposter, false),
        ] {
            assert!(pixels.iter().all(|&p| half.depth[p] == packed.depth[p]), "{label}: format changed depth");
            let changed = report_hdr(label, &pixels, &half.hdr, &packed.hdr);
            if must_differ {
                assert!(changed > 0, "{label}: the two accumulation formats must distinguish this bake");
            }
        }
        report("static HDR gap, packed minus half", &pixels, |p| {
            sub(sub(hdr_rgb(&packed.imposter.hdr, p), hdr_rgb(&packed.original.hdr, p)), sub(hdr_rgb(&half.imposter.hdr, p), hdr_rgb(&half.original.hdr, p)))
        });
        for (label, original, imposter) in [("half final gap", &half.original_rgb, &half.imposter_rgb), ("packed final gap", &packed.original_rgb, &packed.imposter_rgb)] {
            report(label, &pixels, |p| sub(rgb(imposter, p), rgb(original, p)));
        }
        report("final RGB gap, packed minus half", &pixels, |p| {
            sub(sub(rgb(&packed.imposter_rgb, p), rgb(&packed.original_rgb, p)), sub(rgb(&half.imposter_rgb, p), rgb(&half.original_rgb, p)))
        });
    } else {
        eprintln!("packed HDR unavailable; half-float controls ran");
    }
}

fn texel_load_shader() -> ShaderStage {
    ShaderStage {
        label: "imposter texel load probe",
        source: StageSource::Wgsl(Arc::from(r"
@group(0) @binding(0) var source_texels: texture_2d<f32>;

@fragment
fn load_texel(@builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {
    return textureLoad(source_texels, vec2<i32>(pixel.xy), 0);
}
")),
        entry: "load_texel".to_owned(),
    }
}

fn texel_load_stage(name: &'static str, shader: &ShaderStage, input: TargetRef, output: TargetRef) -> StageDesc {
    StageDesc {
        name,
        kind: StageKind::FullScreen(shader.id()),
        targets: TargetSet { color: vec![output], inputs: vec![input], depth: None },
        ..StageDesc::default()
    }
}

/// Isolate the sRGB SRV conversion from both the sRGB render-target store
/// and the HDR store. Metal's fragment Load gives different values from
/// the analytical sRGB curve, especially in the dark polygon's range.
fn srgb_load_table(gpu: &Gpu, caches: &mut ResourceCaches) -> [f32; 256] {
    const SIZE: [u32; 2] = [256, 1];
    let load = texel_load_shader();
    let frame = FrameDesc {
        targets: vec![
            TargetDesc { name: "sRGB byte ramp", format: TextureFormat::Rgba8UnormSrgb, size: Some(SIZE) },
            TargetDesc { name: "unquantized sRGB load", format: TextureFormat::Rgba32Float, size: Some(SIZE) },
        ],
        stages: vec![texel_load_stage("sRGB load probe", &load, TargetRef::Frame(0), TargetRef::Frame(1))],
        shaders: vec![load],
    };
    let source = caches.meshes.frame.target_nth(gpu, TextureFormat::Rgba8UnormSrgb, SIZE, 0);
    let bytes: Vec<_> = (0..=u8::MAX).flat_map(|code| [code; 4]).collect();
    gpu.queue.write_texture(
        source.texture.as_image_copy(),
        &bytes,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(SIZE[0] * 4), rows_per_image: None },
        wgpu::Extent3d { width: SIZE[0], height: SIZE[1], depth_or_array_layers: 1 },
    );
    let targets = SceneTargets::new(gpu, SIZE);
    let view = View { size: SIZE, ..View::default() };
    let stats = draw_until_ready(gpu, &frame, &Scene::default(), &VisibleSet::default(), caches, &view, &targets);
    assert_eq!(stats.draws_waiting, 0, "sRGB load probe did not settle");
    assert_eq!(stats.pipelines_failed, 0, "{:?}", stats.errors);
    assert!(stats.errors.is_empty(), "{:?}", stats.errors);
    let decoded = caches.meshes.frame.target_nth(gpu, TextureFormat::Rgba32Float, SIZE, 0);
    let bytes = read_back(gpu, &decoded.texture, wgpu::TextureAspect::All, 0, 0).expect("the sRGB load probe reads back");
    let texels = rgba32f_texels(&bytes);
    assert_eq!(texels.len(), 256);
    let table = std::array::from_fn(|code| {
        let [r, g, b, a] = texels[code];
        assert!(r.is_finite() && (0.0..=1.0).contains(&r));
        assert_eq!([g, b], [r; 2], "sRGB load differs between RGB lanes at code {code}");
        assert!((a - unorm8(code as u8)).abs() <= f32::EPSILON, "sRGB load must leave alpha linear at code {code}");
        r
    });
    assert_eq!([table[0], table[255]], [0.0, 1.0], "the sRGB ramp must cover both endpoints");
    assert!(table.windows(2).all(|lane| lane[0] <= lane[1]), "the sRGB load must be monotonic");
    assert!((table[128] - srgb_linear(unorm8(128))).abs() < unorm8(1), "the sRGB ramp must decode once at mid-gray: {}", table[128]);
    table
}

fn rgba32f_texels(bytes: &[u8]) -> Vec<[f32; 4]> {
    bytes.as_chunks::<16>().0.iter().map(|texel| std::array::from_fn(|lane| {
        let start = lane * 4;
        f32::from_le_bytes(texel[start..start + 4].try_into().unwrap())
    })).collect()
}

/// Capture the raw 117 output, then store the same floats with an independent
/// shader into both 8-bit formats. The byte oracle is the GPU's conversion,
/// with no HDR rounding or analytical sRGB encode between the two stores.
fn bake_store_frame(frame: &FrameDesc, draw_117: usize) -> (FrameDesc, [TargetRef; 3]) {
    let mut out = prefix(frame, draw_117 + 1);
    let mut target = |name, format| {
        let index = TargetRef::Frame(out.targets.len() as u32);
        out.targets.push(TargetDesc { name, format, size: None });
        index
    };
    let raw = target("raw 117 output", TextureFormat::Rgba32Float);
    let srgb = target("117 sRGB store reference", TextureFormat::Rgba8UnormSrgb);
    let linear = target("117 linear store reference", TextureFormat::Rgba8Unorm);
    out.stages[draw_117].targets.color[0] = raw;
    let load = texel_load_shader();
    out.stages.push(texel_load_stage("117 reference sRGB store", &load, raw, srgb));
    out.stages.push(texel_load_stage("117 reference linear store", &load, raw, linear));
    out.shaders.push(load);
    (out, [raw, srgb, linear])
}

struct Measurement {
    pixels: Vec<usize>,
    bake: Sample,
    surfaces: SinglePassSurfaces,
    masked: Sample,
    original: Sample,
    imposter: Sample,
    original_rgb: Vec<u8>,
    imposter_rgb: Vec<u8>,
}

struct SinglePassSurfaces {
    albedo: Vec<u8>,
    normal: Vec<u8>,
}

impl SinglePassSurfaces {
    fn read(gpu: &Gpu, caches: &mut ResourceCaches, frame: &FrameDesc, targets: &SceneTargets) -> Self {
        let albedo = frame_texture(gpu, caches, frame, targets, ALBEDO_TARGET, TextureFormat::Rgba8UnormSrgb);
        let normal = frame_texture(gpu, caches, frame, targets, NORMAL_TARGET, TextureFormat::Rgb10a2Unorm);
        Self {
            albedo: read_back_rgba8(gpu, &albedo),
            normal: read_back(gpu, &normal.texture, wgpu::TextureAspect::All, 0, 0).expect("the normal MRT reads back"),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn measure(
    gpu: &Gpu, caches: &mut ResourceCaches, scene: &Scene, view: &View,
    frames: &[(FrameDesc, VisibleSet); 3], entry: &ImposterEntry, format: TextureFormat, srgb_loads: &[f32; 256],
) -> Measurement {
    let targets = SceneTargets::new_with_hdr(gpu, SIZE, format);
    assert_eq!(targets.hdr.texture.format(), format);
    let word_step = if format == TextureFormat::Rg11b10Ufloat { [16, 16, 32] } else { [1; 3] };
    let draw = |caches: &mut ResourceCaches, frame: &FrameDesc, visible: &VisibleSet, label: &str| {
        let stats = draw_until_ready(gpu, frame, scene, visible, caches, view, &targets);
        assert_eq!(stats.draws_waiting, 0, "{format:?} {label}: pending draws");
        assert_eq!(stats.pipelines_failed, 0, "{format:?} {label}: {:?}", stats.errors);
        assert!(stats.errors.is_empty(), "{format:?} {label}: {:?}", stats.errors);
        let hdr = read_back_hdr(gpu, &targets.hdr);
        if format == TextureFormat::Rg11b10Ufloat {
            assert!(hdr.as_chunks::<4>().0.iter().all(|p| p[3] == 0x3c00), "{label}: packed readback must expand with alpha 1");
        }
        Sample { hdr, depth: read_back_depth(gpu, &targets.depth) }
    };
    let [_, (original_frame, original_visible), (imposter_frame, imposter_visible)] = frames;
    let curve = &imposter_frame.stages[stage_at(imposter_frame, "reach bloom curve")];
    let formats = TargetFormats::for_output(gpu, imposter_frame, &targets);
    let bloom_format = formats.of(curve.targets.color[0]);
    assert_eq!(bloom_format, Some(TextureFormat::Rgba16Float), "the bloom curve must keep its intensity alpha");
    let after_static = frames.each_ref().map(|(frame, visible)| draw(caches, &through_static(frame), visible, "through static"));
    let pixels = shared_interior(&after_static);
    let [_, original, imposter] = after_static;
    let draw_117 = imposter_draw_at(imposter_frame, entry.scene);
    let apply = stage_at(imposter_frame, APPLY);
    let z_prepass = stage_at(imposter_frame, "z prepass");
    let shadow_mask = stage_at(imposter_frame, "shadow mask");
    let static_at = stage_at(imposter_frame, "static lighting");
    let mut previous = draw_117;
    assert!(z_prepass < draw_117 && shadow_mask < apply && apply < static_at);
    for name in ["single pass objects", "single pass sky", "single pass", "single pass far", "albedo", "albedo decals"] {
        let at = stage_at(imposter_frame, name);
        assert!(previous < at && at < shadow_mask, "unexpected order for {name}");
        assert_eq!(imposter_frame.stages[at].targets.color, [ALBEDO_TARGET, NORMAL_TARGET], "{name}");
        previous = at;
    }
    for target in [ALBEDO_TARGET, NORMAL_TARGET] {
        let clears: Vec<_> = imposter_frame.stages[..apply].iter().enumerate().filter_map(|(at, stage)| {
            (stage.targets.color.contains(&target) && stage.clear.as_ref().is_some_and(|clear| clear.color.is_some())).then_some(at)
        }).collect();
        assert_eq!(clears.len(), 1, "expected one clear for {target:?} before 144");
        assert!(clears[0] < z_prepass, "{target:?} was cleared after geometry started");
    }
    assert_eq!(imposter_frame.stages[draw_117].targets.color, [ALBEDO_TARGET, NORMAL_TARGET]);
    let apply_stage = &imposter_frame.stages[apply];
    assert!(apply_stage.kind.full_screen_shader().is_some());
    assert_eq!(apply_stage.targets.color, [TargetRef::Hdr]);
    assert_eq!(apply_stage.targets.depth, None);
    assert_eq!(apply_stage.targets.inputs, [SHADOW_MASK_TARGET, ALBEDO_TARGET]);

    // Sapien 0x140B74760 -> 0x140B41250 binds 16/17 for 117; both views of
    // surface 16 are sRGB (0x1423D2BF0, 0x140B82960 -> 0x140B82490 -> 0x140BBE570).
    let with_hdr_baseline = |mut frame: FrameDesc| {
        frame.stages.insert(0, clear_target(TargetRef::Hdr, [0.0; 4]));
        frame
    };
    let omitted_frame = with_hdr_baseline(prefix(imposter_frame, draw_117));
    let before_bake = draw(caches, &omitted_frame, imposter_visible, "117 omitted");
    let before_117 = SinglePassSurfaces::read(gpu, caches, &omitted_frame, &targets);
    let bake_frame = prefix(imposter_frame, draw_117 + 1);
    let native = draw(caches, &with_hdr_baseline(bake_frame.clone()), imposter_visible, "native 117");
    let after_117 = SinglePassSurfaces::read(gpu, caches, &bake_frame, &targets);
    let direct = direct_bake_frame(imposter_frame, draw_117);
    let bake = draw(caches, &direct, imposter_visible, "117 direct HDR control");

    // Give only 117 a separate, deliberately wrong linear RGBA8 attachment.
    // The polygon's actual RGB is below half an UNORM8 step: black must
    // come from the fragments. Clear to a distinguishable white sentinel.
    let mut unorm_frame = bake_frame;
    let linear = TargetRef::Frame(unorm_frame.targets.len() as u32);
    unorm_frame.targets.push(TargetDesc { name: "linear 117 control", format: TextureFormat::Rgba8Unorm, size: None });
    unorm_frame.stages[draw_117].targets.color[0] = linear;
    unorm_frame.stages.insert(draw_117, clear_target(linear, [1.0; 4]));
    let unorm_depth = draw(caches, &unorm_frame, imposter_visible, "117 into wrong linear RGBA8").depth;
    let linear_target = frame_texture(gpu, caches, &unorm_frame, &targets, linear, TextureFormat::Rgba8Unorm);
    let unorm = read_back_rgba8(gpu, &linear_target);

    let (store_frame, [raw, srgb, linear]) = bake_store_frame(imposter_frame, draw_117);
    let store_depth = draw(caches, &store_frame, imposter_visible, "117 raw output and reference stores").depth;
    let raw = frame_texture(gpu, caches, &store_frame, &targets, raw, TextureFormat::Rgba32Float);
    let srgb = frame_texture(gpu, caches, &store_frame, &targets, srgb, TextureFormat::Rgba8UnormSrgb);
    let linear = frame_texture(gpu, caches, &store_frame, &targets, linear, TextureFormat::Rgba8Unorm);
    let raw = rgba32f_texels(&read_back(gpu, &raw.texture, wgpu::TextureAspect::All, 0, 0).expect("the raw 117 output reads back"));
    let expected_srgb = read_back_rgba8(gpu, &srgb);
    let expected_linear = read_back_rgba8(gpu, &linear);

    let pre_mask_frame = with_hdr_baseline(prefix(imposter_frame, apply));
    let before_mask = draw(caches, &pre_mask_frame, imposter_visible, "144 omitted");
    let before_144 = SinglePassSurfaces::read(gpu, caches, &pre_mask_frame, &targets);
    let mask_target = frame_texture(gpu, caches, &pre_mask_frame, &targets, SHADOW_MASK_TARGET, TextureFormat::Rgba8Unorm);
    let mask = read_back_rgba8(gpu, &mask_target);
    let masked_frame = prefix(imposter_frame, apply + 1);
    let masked = draw(caches, &masked_frame, imposter_visible, "after 144");
    let pixels: Vec<_> = pixels.into_iter().filter(|&p| {
        bake.depth[p] > before_bake.depth[p] && bake.depth[p] == before_mask.depth[p] && bake.depth[p] == imposter.depth[p]
            && rgb_bits(&bake, p) != rgb_bits(&before_bake, p)
    }).collect();
    assert!(pixels.len() >= MIN_INTERIOR, "{format:?}: only {} shared interior pixels owned by the 117 draw", pixels.len());
    eprintln!("{format:?}: {} shared interior pixels owned by 117; bloom curve target {bloom_format:?}", pixels.len());

    let white = draw(caches, &mask_control(imposter_frame, apply, [1.0; 4]), imposter_visible, "white 144");
    let half_mask = draw(caches, &mask_control(imposter_frame, apply, [0.0, 0.0, 0.0, 1.0]), imposter_visible, "half-gain 144");
    // A red-only RA factor with a distractor in G, saturated green in
    // surface 16 and a nonzero source alpha even if the real bake has none.
    // A nonzero HDR destination distinguishes overwrite from multiply/add.
    let mut overwrite_frame = mask_control(imposter_frame, apply, [1.0, 1.0, 0.0, 0.0]);
    overwrite_frame.stages.splice(apply..apply, [
        clear_target(ALBEDO_TARGET, [0.0, 1.0, 0.0, 64.0 / 255.0]),
        clear_target(TargetRef::Hdr, [0.25, 0.5, 1.0, 0.5]),
    ]);
    let overwrite = draw(caches, &overwrite_frame, imposter_visible, "144 overwrites seeded HDR");
    let exposure_w = stops_exposure(0.0)[3];
    let mut exact_half_channels = 0;
    let mut wrong_linear_channels = 0;
    let mut double_decode_channels = 0;
    let mut nonwhite = 0;
    let mut albedo_changed = 0;
    let mut normal_changed = 0;
    for &p in &pixels {
        assert_eq!(native.depth[p], bake.depth[p], "native 117 and its HDR control disagree on depth at pixel {p}");
        assert_eq!(unorm_depth[p], bake.depth[p], "changing the 117 attachment changed depth at pixel {p}");
        assert_eq!(store_depth[p], bake.depth[p], "the raw 117 reference changed depth at pixel {p}");
        assert_eq!(rgb_bits(&native, p), rgb_bits(&before_bake, p), "117 must leave HDR alone at pixel {p}");
        albedo_changed += usize::from(texel(&after_117.albedo, p) != texel(&before_117.albedo, p));
        normal_changed += usize::from(texel(&after_117.normal, p) != texel(&before_117.normal, p));
        assert_eq!(after_117.normal[4*p+3] >> 6, 3, "117 must write normal alpha 1 in surface 17 at pixel {p}");
        assert_eq!(texel(&after_117.albedo, p), texel(&before_144.albedo, p), "albedo/decals clobbered surface 16 at pixel {p}");
        assert_eq!(texel(&after_117.normal, p), texel(&before_144.normal, p), "albedo/decals clobbered surface 17 at pixel {p}");
        assert_eq!(texel(&unorm, p), texel(&expected_linear, p), "117 linear store at pixel {p}, raw {:?}", raw[p]);
        assert_eq!(texel(&after_117.albedo, p), texel(&expected_srgb, p), "117 sRGB store at pixel {p}, raw {:?}", raw[p]);
        for (channel, step) in word_step.into_iter().enumerate() {
            assert_stored(bake.hdr[4*p+channel], step, raw[p][channel], format_args!("{format:?} 117 direct HDR, pixel {p} channel {channel}"));
        }
        for shot in [&masked, &white, &half_mask, &overwrite] {
            assert_eq!(shot.depth[p], before_mask.depth[p], "144 changed depth at pixel {p}");
        }
        assert_eq!(rgb_bits(&overwrite, p), &[0, 0x3800, 0], "144 must overwrite seeded HDR with half of green at pixel {p}");
        let factor = (unorm8(mask[4*p]) + unorm8(mask[4*p+3])) * 0.5;
        nonwhite += usize::from(factor < 1.0);
        for (channel, step) in word_step.into_iter().enumerate() {
            let before = white.hdr[4*p+channel];
            let after = masked.hdr[4*p+channel];
            let source_code = before_144.albedo[4*p+channel];
            let decoded = srgb_loads[usize::from(source_code)];
            let value = decoded * exposure_w;
            for (label, word, gain) in [("white", before, 1.0), ("authored", after, factor), ("half-gain", half_mask.hdr[4*p+channel], 0.5)] {
                assert_stored(word, step, value * gain, format_args!("{format:?} 144 {label}, pixel {p} channel {channel}, sRGB code {source_code}, authored mask {:?}", texel(&mask, p)));
            }
            let interval = storage_interval(before, step);
            wrong_linear_channels += usize::from(!interval.contains(&(unorm8(source_code) * exposure_w)));
            double_decode_channels += usize::from(!interval.contains(&(srgb_linear(decoded) * exposure_w)));
            assert!(after <= before, "144 brightened pixel {p}, channel {channel}");
            if factor == 1.0 {
                assert_eq!(after, before, "authored white mask differs from forced white at pixel {p}, channel {channel}");
            }
            // The forced mask is exactly 0.5. For a stored positive lane
            // with exponent >= 2, both results are normal: halving changes
            // only the exponent, with the same rounding in both stores.
            if (0x0800..0x7c00).contains(&before) {
                assert_eq!(half_mask.hdr[4*p+channel], before - 0x0400, "known R/A mask must halve pixel {p}, channel {channel}");
                exact_half_channels += 1;
            }
        }
        if format == TextureFormat::Rgba16Float {
            let lane = 4 * p + 3;
            let alpha = unorm8(before_144.albedo[lane]) / 256.0;
            for shot in [&masked, &white, &half_mask] {
                assert_stored(shot.hdr[lane], 1, alpha, format_args!("144 alpha must ignore the mask at pixel {p}"));
            }
            assert_stored(overwrite.hdr[lane], 1, unorm8(64) / 256.0, format_args!("144 must overwrite seeded HDR alpha at pixel {p}"));
        }
    }
    assert!(albedo_changed > 0 && normal_changed > 0, "117 must change both shared surfaces");
    assert!(exact_half_channels >= pixels.len(), "the positive mask control needs lit channels");
    assert!(wrong_linear_channels > 0, "144's white-mask control must reject a linear view of surface 16");
    assert!(double_decode_channels > 0, "144's white-mask control must reject decoding sRGB twice");
    let linear_lit = pixels.iter().filter(|&&p| rgb(&unorm, p) != [0.0; 3]).count();
    let srgb_lit = pixels.iter().filter(|&&p| rgb(&after_117.albedo, p) != [0.0; 3]).count();
    match entry.imposter.kind {
        InstanceImposterKind::Card => assert!(linear_lit > 0 && srgb_lit > 0, "the card survives either 8-bit store"),
        InstanceImposterKind::Polygon => {
            let max = pixels.iter().flat_map(|&p| hdr_rgb(&bake.hdr, p)).fold(0.0f32, f32::max);
            eprintln!("  polygon maximum HDR channel {max}, UNORM8 half-step {}", 0.5 / 255.0);
            assert!(max > 0.0 && max < 0.5 / 255.0);
            assert_eq!(linear_lit, 0, "every polygon fragment must overwrite white with black in the wrong linear attachment");
            assert_eq!(srgb_lit, pixels.len(), "the native sRGB attachment must preserve the polygon");
        }
        InstanceImposterKind::RainbowBox => panic!("the fixture requires an authored imposter"),
    }
    eprintln!("  144 controls: {nonwhite} authored nonwhite mask texels; {exact_half_channels} exact half-gain channels; {wrong_linear_channels} reject linear and {double_decode_channels} reject double decode");
    eprintln!("  117 surface 17 normal alpha: 1 at every shared interior pixel; 16/17 unchanged through albedo and decals");
    report_hdr("117 direct HDR control RGB", &pixels, &before_bake.hdr, &bake.hdr);
    report("117 linear RGBA8 attachment replay minus direct HDR", &pixels, |p| sub(rgb(&unorm, p).map(|c| c / 255.0), hdr_rgb(&bake.hdr, p)));
    report_hdr("144 RGB, authored minus omitted", &pixels, &before_mask.hdr, &masked.hdr);
    report_hdr("static HDR, stand-in minus original", &pixels, &original.hdr, &imposter.hdr);
    let p = pixels[pixels.len() / 2];
    eprintln!(
        "  pixel ({}, {}) bottom-up: 117 direct HDR {:?}, native 16 {:?}, native 17 {:?}, wrong linear {:?}; HDR before 144 {:?}, mask {:?}, after 144 {:?}; static original {:?}, stand-in {:?}",
        p % WIDTH, p / WIDTH, hdr_rgb(&bake.hdr, p), texel(&after_117.albedo, p), texel(&after_117.normal, p), texel(&unorm, p), hdr_rgb(&before_mask.hdr, p), texel(&mask, p),
        hdr_rgb(&masked.hdr, p), hdr_rgb(&original.hdr, p), hdr_rgb(&imposter.hdr, p),
    );

    let mut final_without_apply = imposter_frame.clone();
    // With 144 omitted there is no initial writer of the accumulation.
    final_without_apply.stages[apply] = clear_target(TargetRef::Hdr, [0.0; 4]);
    let without_apply = draw(caches, &final_without_apply, imposter_visible, "full frame without 144");
    let without_apply_rgb = read_back_rgba8(gpu, &targets.ldr);
    let full = |caches: &mut ResourceCaches, frame: &FrameDesc, visible: &VisibleSet| {
        let first = draw(caches, frame, visible, "full frame");
        let first_rgb = read_back_rgba8(gpu, &targets.ldr);
        let repeat = draw(caches, frame, visible, "full frame repeat");
        let repeat_rgb = read_back_rgba8(gpu, &targets.ldr);
        for &p in &pixels {
            assert_eq!(first.depth[p], repeat.depth[p], "repeat changed depth at pixel {p}");
            assert_eq!(rgb_bits(&first, p), rgb_bits(&repeat, p), "repeat changed HDR at pixel {p}");
            assert_eq!(rgb(&first_rgb, p), rgb(&repeat_rgb, p), "repeat changed final RGB at pixel {p}");
        }
        (first, first_rgb)
    };
    let (original_full, original_rgb) = full(caches, original_frame, original_visible);
    let (imposter_full, imposter_rgb) = full(caches, imposter_frame, imposter_visible);
    assert!(pixels.iter().all(|&p| imposter_full.depth[p] == without_apply.depth[p]), "omitting 144 changed final depth");
    eprintln!("  full-frame repeats: no depth, HDR RGB or final RGB changes in shared interior");
    report_hdr("composite input HDR, stand-in minus original", &pixels, &original_full.hdr, &imposter_full.hdr);
    report("final RGB, stand-in minus original", &pixels, |p| sub(rgb(&imposter_rgb, p), rgb(&original_rgb, p)));
    report("final RGB, authored 144 minus omitted", &pixels, |p| sub(rgb(&imposter_rgb, p), rgb(&without_apply_rgb, p)));
    eprintln!("  same pixel final RGB: original {:?}, stand-in {:?}, stand-in without 144 {:?}", rgb(&original_rgb, p), rgb(&imposter_rgb, p), rgb(&without_apply_rgb, p));
    Measurement { pixels, bake, surfaces: before_144, masked, original, imposter, original_rgb, imposter_rgb }
}

fn assert_stored(word: u16, step: u16, expected: f32, label: std::fmt::Arguments<'_>) {
    assert!(word < 0x7c00, "{label}: expected a finite, nonnegative store, got {word:#06x}");
    let interval = storage_interval(word, step);
    assert!(interval.contains(&expected), "{label}: expected {expected} outside {interval:?}");
}

fn storage_interval(word: u16, step: u16) -> std::ops::RangeInclusive<f32> {
    // Allow round-to-nearest or truncation within one storage step.
    half_to_f32(word.saturating_sub(step))..=half_to_f32(word + step)
}

fn unorm8(value: u8) -> f32 {
    f32::from(value) / 255.0
}

fn texel(bytes: &[u8], p: usize) -> &[u8] {
    &bytes[4*p..4*p+4]
}

fn mask_control(frame: &FrameDesc, apply: usize, color: [f64; 4]) -> FrameDesc {
    let mut out = prefix(frame, apply + 1);
    out.stages.insert(apply, clear_target(SHADOW_MASK_TARGET, color));
    out
}

fn rgb_bits(sample: &Sample, p: usize) -> &[u16] {
    &sample.hdr[4*p..4*p+3]
}

fn rgb(bytes: &[u8], p: usize) -> [f32; 3] {
    std::array::from_fn(|c| f32::from(bytes[4*p+c]))
}

fn report_hdr(label: &str, pixels: &[usize], before: &[u16], after: &[u16]) -> usize {
    report(label, pixels, |p| sub(hdr_rgb(after, p), hdr_rgb(before, p)))
}

fn report(label: &str, pixels: &[usize], delta: impl Fn(usize) -> [f32; 3]) -> usize {
    let changed = pixels.iter().filter(|&&p| delta(p) != [0.0; 3]).count();
    let quantiles = rgb_quantiles(pixels, delta);
    eprintln!("  {label}: {changed}/{} changed; RGB p10/p50/p90 {quantiles:?}", pixels.len());
    changed
}
