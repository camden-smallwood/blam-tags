//! Explicit 56 on the matched Ascension view. Check the authored noise,
//! the two stored prepass buffers, and the apply at its actual sort point.

use super::*;
use super::packed::bilinear_at;
use blam_sim::render::render_view::View;
use blam_sim::sky_atm::patchy_fog_halo4::Halo4PatchyFogState;
use blam_sim::structures::cluster_partitions::engine_point;
use blam_tags::bitmap::{Bitmap, BitmapCurve};
use blam_tags::math::floating_point_tools::f32_to_half;
use crate::cache::texture_cache::OwnedTexture;
use crate::rasterizer::{Filter, SamplerState};
use crate::rasterizer::rasterizer_readback::read_back_depth;
use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
use crate::rasterizer::rasterizer_states::{BlendKey, ShaderId};
use crate::render::render::{PlannedBatch, RECORD_BYTES};
use crate::render::render_instance::DrawableTags;
use crate::render::render_mesh::SortPlane;
use crate::render::render_patchy_fog_halo4::{PATCHY_FOG_EXPLICIT, PATCHY_PREPASS};
use crate::render::render_stages::{DrawOrder, StageView};
use crate::render::render_visibility::VisibleSet;
use crate::render_methods::render_method_submit::{
    EntryName, MaterialEntry, MaterialId, MaterialPasses, PassRef, SortLayer, StorageData, VertexKind,
};

const EXTENT: [u32; 2] = [1594, 1022];
const POINTS: [([u32; 2], &str); 4] = [
    ([1460, 760], "right cliff"), ([600, 950], "under bridge"), ([302, 56], "sky"), ([1049, 583], "shade"),
];
const NOISE: &str = r"levels\sway\ca_ascension\bitmaps\ca_ascension_patchy_fog_01";
const FOG: &str = r"levels\sway\ca_ascension\post_fx\ca_ascension_fog";
// One entry per replayed prefix batch. Parts of the same instance can
// straddle 56, and removing the fog plane can itself change sorting.
const PREFIX_ENTRIES: [&str; 16] = [
    "56 prefix 0", "56 prefix 1", "56 prefix 2", "56 prefix 3",
    "56 prefix 4", "56 prefix 5", "56 prefix 6", "56 prefix 7",
    "56 prefix 8", "56 prefix 9", "56 prefix 10", "56 prefix 11",
    "56 prefix 12", "56 prefix 13", "56 prefix 14", "56 prefix 15",
];

#[test]
#[ignore = "requires the H2AMP kit and a GPU; matched Ascension view and live patchy fog"]
fn ascension_matched_patchy_fog_follows_kit_apply_and_camera_history() {
    let game = GameId::Halo2Amp;
    let tags = kit_tags(game);
    let file = tags.join("levels/sway/ca_ascension/ca_ascension.scenario");
    if !file.is_file() {
        blam_tags::test_kits::skip_missing("BLAM_TEST_H2AEK", &file);
        return;
    }
    let Some(gpu) = crate::harness::device::gpu_for("ascension_matched_patchy_fog_follows_kit_apply_and_camera_history") else { return };
    let loaded = load_level(LevelRequest {
        host: crate::host::test_host(), tags_root: tags, kit_root: None, game,
        definitions_root: blam_tags::test_kits::definitions_root(), scenario: SCENARIO.to_owned(),
        document: None, selection: Some(BspSelection::ZoneSet(0)),
    }).expect("load matched Ascension");
    let tags = loaded.source.tags();
    let globals = tags.read_tag("rasterizer_globals", r"globals\rasterizer_globals").unwrap();
    let explicit = &elements(globals.root(), "explicit shaders")[PATCHY_FOG_EXPLICIT];
    for name in ["explicit vertex shader", "explicit pixel shader"] {
        assert!(explicit.read_tag_ref_path(name).unwrap().ends_with(r"effects\patchy_fog"));
    }
    let authored = tags.read_tag("atmosphere_fog", FOG).unwrap();
    let globals = tags.read_tag("atmosphere_globals", FOG).unwrap();
    assert_eq!(authored.root().read_real("Full intensity height"), Some(-50.0));
    assert_eq!(authored.root().read_real("Half intensity height"), Some(140.0));
    assert_eq!(authored.root().read_real("Reference plane height"), Some(0.0));
    assert_eq!(globals.root().read_real("Depth fade factor"), Some(0.05));
    assert_eq!(globals.root().read_real("Texture repeat rate"), Some(0.5));
    assert_eq!(globals.root().read_real("Distance between sheets"), Some(7.0));
    let raw_noise = tags.read_tag("bitmap", NOISE).unwrap();
    let image = Bitmap::new(&raw_noise).unwrap();
    let image = image.image(0).unwrap();
    assert_eq!((image.format().unwrap(), image.curve(), image.mipmap_levels()), (BitmapFormat::Dxt5, BitmapCurve::Linear, 1));
    let noise = StoredTexels::from_tag(&raw_noise, 0).unwrap();
    assert_eq!((noise.width, noise.height, noise.layers), (256, 256, 1));
    let patchy = loaded.scene.halo4.as_ref().unwrap().patchy_fog.as_ref().expect("authored patchy fog");
    assert_eq!(patchy.level.globals.as_ref().unwrap().fog_bitmap.as_ref().unwrap().path, NOISE);

    let mut camera = loaded.start_camera();
    camera.position = engine_point([-32.08, 8.86, 8.47]);
    (camera.yaw, camera.pitch) = (-0.28889, -0.23575);
    camera.fov_y = game_vertical_fov(game, default_horizontal_fov_degrees(game), EXTENT[0] as f32 / EXTENT[1] as f32);
    let targets = SceneTargets::new(gpu, EXTENT);
    let mut caches = ResourceCaches::new(gpu, Budget::UNLIMITED);
    let report = |name: &str, state: &Halo4PatchyFogState, view: &View| {
        let v = crate::render::render_patchy_fog_halo4::patchy_view(view);
        let w = authored.root().read_vec3("Wind direction");
        let offsets = std::array::from_fn::<_, 8, _>(|j| {
            let i = blam_sim::sky_atm::patchy_fog_halo4::sheet_attribute(state.starting_sheet_attribute, j as u32) as usize;
            [state.lateral[i], state.vertical[i]]
        });
        eprintln!("motion {name}: {:?}", (v.eye, v.forward, v.up, v.scale, v.near, [w.i, w.j, w.k],
            state.roll, state.distance_to_first_sheet, state.starting_sheet_attribute, offsets));
    };
    let mut capture = |label: &str, moment: LevelMoment, render: bool| {
        let layers = LevelLayers::ALL_ON;
        let visible = visible_level_layered(&loaded.level, &loaded.scene, &camera, EXTENT, false, &mut Default::default(), layers);
        advance_level(&loaded.scene, &camera, EXTENT, moment);
        let frame = layered_frame(&loaded.scene, DebugColour::Game, layers);
        let state = patchy.state.lock().unwrap().clone();
        assert_eq!(*patchy.pending_dt.lock().unwrap(), 0.0, "the frame consumed its actual dt");
        if !render {
            return (state, None);
        }
        let scene = scene_at(&loaded.scene.scene, moment.time);
        let view = camera.view(EXTENT);
        let sheets = check_frame(gpu, &targets, &mut caches, frame, &scene, &visible.visible, &view, patchy.sorted, &noise, &authored, label);
        (state, Some(sheets))
    };
    let (start, start_sheets) = capture("fresh t=0", LevelMoment::still(0.0), true);
    report("fresh", &start, &camera.view(EXTENT));
    let start_block = patchy.prepass.block();
    // Sapien advances the clock even when patchy fog is not drawn. The
    // next frame (including a paused frame) replaces the skipped delta.
    patchy.advance(0.5);
    let (still, _) = capture("changed clock, dt=0", LevelMoment::still(0.5), false);
    assert_eq!(start_block, patchy.prepass.block(), "the wall clock alone must not move the sheets");
    assert_eq!(start, still);

    const DT: f32 = 1.0 / 32.0;
    let mut wind = (still, None);
    patchy.advance(0.5);
    for i in 1..=16 {
        wind = capture("stationary with wind", LevelMoment { time: 0.5 + i as f32 * DT, dt: DT }, i == 16);
    }
    assert_eq!(start.last_eye, wind.0.last_eye);
    assert_ne!(start_block, patchy.prepass.block(), "actual dt reaches the prepass");
    assert!(wind.1.is_some() && wind.1 != start_sheets, "wind changes the stored sheets");
    check_wind(&start, &wind.0, &camera.view(EXTENT), &authored, &globals, 16.0 * DT);
    report("wind", &wind.0, &camera.view(EXTENT));

    // A genuinely different path to the same camera, with no elapsed time.
    // The first pose supplies a different basis and eye translation.
    *patchy.state.lock().unwrap() = Halo4PatchyFogState::default();
    let mut approach = camera;
    approach.position = engine_point([-40.08, 5.86, 8.47]);
    approach.yaw -= 0.125;
    approach.pitch += 0.0625;
    let layers = LevelLayers::ALL_ON;
    let _ = visible_level_layered(&loaded.level, &loaded.scene, &approach, EXTENT, false, &mut Default::default(), layers);
    advance_level(&loaded.scene, &approach, EXTENT, LevelMoment::still(0.0));
    let _ = layered_frame(&loaded.scene, DebugColour::Game, layers);
    report("approach", &patchy.state.lock().unwrap(), &approach.view(EXTENT));
    let visible = visible_level_layered(&loaded.level, &loaded.scene, &camera, EXTENT, false, &mut Default::default(), layers);
    advance_level(&loaded.scene, &camera, EXTENT, LevelMoment::still(0.0));
    let frame = layered_frame(&loaded.scene, DebugColour::Game, layers);
    let history = patchy.state.lock().unwrap().clone();
    report("arrival", &history, &camera.view(EXTENT));
    assert_eq!((history.last_eye, history.last_forward), (start.last_eye, start.last_forward));
    assert_ne!(start_block, patchy.prepass.block(), "arrival history reaches the prepass at the same final pose and time");
    let approached = check_frame(gpu, &targets, &mut caches, frame, &scene_at(&loaded.scene.scene, 0.0), &visible.visible,
        &camera.view(EXTENT), patchy.sorted, &noise, &authored, "same pose, different approach");
    assert!(Some(approached) != start_sheets, "camera history changes the stored sheets");
}

fn check_wind(start: &Halo4PatchyFogState, end: &Halo4PatchyFogState, view: &View, fog: &blam_tags::TagFile, globals: &blam_tags::TagFile, time: f32) {
    use blam_sim::sky_atm::patchy_fog_halo4::sheet_attribute;
    use blam_tags::math::real_math::dot;
    let spacing = globals.root().read_real("Distance between sheets").unwrap();
    let wind = fog.root().read_vec3("Wind direction");
    let drift = [wind.i, wind.j, wind.k].map(|v| -v * time);
    let right = view.view.map(|column| column[0]);
    let up = view.view.map(|column| column[1]);
    let plane = |axis: [f32; 4]| [axis[0], axis[1], axis[2]];
    let [x, y] = [dot(drift, plane(right)) * 0.7, dot(drift, plane(up)) * 0.85];
    let (sin, cos) = start.roll.sin_cos();
    let extent = [x * cos - y * sin, x * sin + y * cos].map(|v| v * 2.0 / spacing);
    // Match by attribute, not lane: the leading sheet can cross one spacing.
    let retained = |state: &Halo4PatchyFogState| {
        let start = state.starting_sheet_attribute;
        (0..8).map(move |i| sheet_attribute(start, i) as usize)
    };
    let retained_end: Vec<_> = retained(end).collect();
    let mut common = 0;
    for i in retained(start).filter(|i| retained_end.contains(i)) {
        common += 1;
        for (before, after, drift) in [(start.lateral[i], end.lateral[i], extent[0]), (start.vertical[i], end.vertical[i], extent[1])] {
            // Sixteen additions to existing f32 sheet coordinates. The
            // actual tag's distance function is constant 2, not identity.
            let error = 32.0 * f32::EPSILON * (before.abs() + drift.abs());
            assert!((after - (before + drift)).abs() <= error, "sheet {i}: wind {after} vs {}", before + drift);
        }
    }
    assert!(common >= 7);
    let sheets = end.starting_sheet_attribute - start.starting_sheet_attribute;
    // The total forward movement is less than one sheet in this view.
    let sheets = match sheets { -99 => 1, 99 => -1, other => other };
    let expected = start.distance_to_first_sheet - dot(drift, view.forward) + sheets as f32 * spacing;
    let error = 32.0 * f32::EPSILON * spacing;
    assert!((end.distance_to_first_sheet - expected).abs() <= error);
}

#[allow(clippy::too_many_arguments)]
fn check_frame(
    gpu: &Gpu, targets: &SceneTargets, caches: &mut ResourceCaches, mut frame: FrameDesc, scene: &Scene,
    visible: &VisibleSet, view: &View, sorted: u32, noise: &StoredTexels, fog: &blam_tags::TagFile, label: &str,
) -> [Vec<u8>; 2] {
    let pre_at = frame.stages.iter().position(|stage| stage.entry == PATCHY_PREPASS).expect("56/albedo prepass");
    let sorted_at = frame.stages.iter().position(|stage| stage.name == "transparents").expect("sorted 56 apply");
    let formats = |frame: &FrameDesc| TargetFormats::for_output(gpu, frame, targets);
    let original = plan_frame(&frame, scene, visible, view, &formats(&frame));
    let batches = &original.stages[sorted_at].batches;
    let at = batches.iter().position(|batch| batch.instance == sorted).expect("56 apply queued in the real sort");
    let draw = &batches[at];
    let pre = &original.stages[pre_at].batches[0];
    let [buffer0, buffer1] = frame.stages[pre_at].targets.color.as_slice() else { panic!("two sheet buffers") };
    let buffers = [*buffer0, *buffer1];
    let pre_context = DrawContext {
        stage: frame.stages[pre_at].name, view, scene, instance: pre.instance, instances: &[pre.instance],
        mesh: pre.mesh, part: pre.part, pass: &pre.pass,
    };
    let material = &scene.materials[pre.material.0 as usize].passes;
    let pre_bindings = pre.pass.interface.as_ref().unwrap();
    let bytes = material.draw_uniforms(PATCHY_PREPASS, &pre_context);
    let constants = Uniforms { interface: pre_bindings, bytes: &bytes };
    let mut ordered: Vec<_> = pre_bindings.textures.iter().collect();
    ordered.sort_by_key(|b| b.binding);
    let noise_at = ordered.iter().position(|b| b.name.contains("tex_noise")).unwrap();
    let binding = &material.draw_textures(PATCHY_PREPASS, &pre_context)[noise_at];
    assert_eq!(binding.sampler, SamplerState { filter: Filter::Bilinear, ..SamplerState::wrap() });
    let OwnedTexture::Bitmap { format, width, height, srgb, mips, .. } = binding.source.load().unwrap() else {
        panic!("56 prepass must bind the bitmap's stored BC3");
    };
    assert_eq!((format, width, height, srgb, mips), (BitmapFormat::Dxt5, 256, 256, false, 1));
    let stage = frame.stages[sorted_at].clone();
    let apply_context = DrawContext { stage: stage.name, view, scene, instance: draw.instance, instances: &[draw.instance],
        mesh: draw.mesh, part: draw.part, pass: &draw.pass };
    let apply_material = &scene.materials[draw.material.0 as usize].passes;
    let apply_bytes = apply_material.draw_uniforms(stage.entry, &apply_context);
    let apply = Uniforms { interface: draw.pass.interface.as_ref().unwrap(), bytes: &apply_bytes };
    let mut ordered: Vec<_> = apply.interface.textures.iter().collect();
    ordered.sort_by_key(|b| b.binding);
    let bound = apply_material.draw_textures(stage.entry, &apply_context);
    for (name, target, sampler) in [("scene_depth", TargetRef::Depth, SamplerState::point_clamp()),
        ("patchy_buffer0", buffers[0], BILINEAR_CLAMP), ("patchy_buffer1", buffers[1], BILINEAR_CLAMP)]
    {
        let i = ordered.iter().position(|b| b.name.contains(name)).unwrap();
        assert_eq!((bound[i].frame_target(), bound[i].sampler), (Some(target), sampler));
    }
    let projection = view.projection;
    assert_eq!(projection[2][2], 0.0);
    assert_eq!(apply.row("k_ps_inverse_z_transform", 0), [0.0, 1.0 / projection[3][2], -1.0, 0.0]);
    assert_eq!(apply.row("k_ps_optical_depth_scale", 0)[0], -0.25);
    let outer = apply.row("k_ps_tint_color", 0);
    let inner = apply.row("k_ps_tint_color2", 0);
    let tint = |name: &str| {
        let c = fog.root().read_rgb(name);
        let intensity = fog.root().read_real("Intensity").unwrap();
        [c.red, c.green, c.blue].map(|v| v * intensity)
    };
    assert_eq!(outer[..3], tint("Color tint"));
    assert_eq!(inner[..3], tint("Color tint inner"));
    assert_eq!(fog.root().read_real("Sheet density"), Some(0.25));
    assert_eq!(fog.root().read_real("Intensity"), Some(4.0));
    let exposure = apply.row("ps_view_exposure", 0);
    eprintln!("{label}: apply inputs {outer:?} {inner:?} exposure {exposure:?}");
    let height_slope = -0.5_f32.sqrt().sqrt() / (140.0 - (-50.0));
    for row in 0..2 {
        let scale = apply.row("k_ps_depth_fade_scales", row);
        let offset = apply.row("k_ps_depth_fade_offset", row);
        let height_scale = constants.row("k_ps_height_fade_scales", row);
        let height_offset = constants.row("k_ps_height_fade_offset", row);
        assert_eq!(scale, [0.05; 4]);
        let intercept = 1.0 + height_slope * (view.position[2] + 50.0);
        for i in 0..4 {
            let depth = -offset[i] / scale[i];
            let expected = height_slope * depth;
            let error = 8.0 * f32::EPSILON;
            assert!((height_scale[i] - expected).abs() <= error * expected.abs());
            assert!((height_offset[i] - intercept).abs() <= error * intercept.abs());
            let sheet = row * 4 + i;
            let lane = 2 * (sheet % 2);
            for (axis, name) in ["k_ps_texcoord_x_scale", "k_ps_texcoord_y_scale"].into_iter().enumerate() {
                let scale = constants.row(name, sheet / 2);
                let magnitude = scale[lane].hypot(scale[lane + 1]);
                let half_fov = projection[axis][axis].recip().atan();
                let expected = half_fov * depth / 7.0 * 0.5 / std::f32::consts::TAU;
                assert!((magnitude - expected).abs() <= error * expected.abs(), "{label}: sheet {sheet} axis {axis}, UV half-width {magnitude}, expected {expected}");
            }
        }
    }

    // Replay the already sorted batches without asking the plane sorter
    // to sort a reduced list. An alias enables just the original mesh
    // part; retaining the original instance IDs preserves per-draw data.
    let ids = &original.record_instances;
    let original_stage_view = stage.view.as_deref();
    let sorted_visible = original_stage_view.and_then(|v| v.visible.as_ref()).unwrap_or(visible);
    let visible_for = |instances: &[u32]| Arc::new(StageView {
        view: original_stage_view.map_or(*view, |v| v.view),
        viewport: original_stage_view.and_then(|v| v.viewport),
        visible: Some(VisibleSet {
            instances: instances.iter().map(|id| *sorted_visible.instances.iter().find(|(visible, _)| visible == id)
                .expect("planned transparent is visible")).collect(),
            objects: sorted_visible.objects.clone(),
        }),
    });
    assert!(stage.clear.is_none() && stage.depth_read_only);
    assert!(at <= PREFIX_ENTRIES.len(), "unexpected number of batches before 56: {at}");
    let mut replay_scene = scene_at(scene, scene.constants.view.time);
    frame.stages.truncate(sorted_at);
    for (wanted, alias) in batches[..at].iter().zip(PREFIX_ENTRIES) {
        let entry = EntryName(alias);
        let part = &mut replay_scene.meshes[wanted.mesh.0 as usize].desc.parts[wanted.part as usize];
        let inner = replay_scene.materials[part.material.0 as usize].passes.clone();
        part.material = MaterialId(replay_scene.materials.len() as u32);
        replay_scene.materials.push(MaterialEntry {
            passes: Arc::new(ReplayPass { inner, entry, original: stage.entry, uniforms: None }),
        });
        let mut replay = stage.clone();
        replay.entry = entry;
        replay.order = DrawOrder::StateSorted;
        replay.view = Some(visible_for(&ids[wanted.first as usize..(wanted.first + wanted.count) as usize]));
        frame.stages.push(replay);
    }
    let before = TargetRef::Frame(frame.targets.len() as u32);
    frame.targets.push(TargetDesc { name: "before patchy", ..TargetDesc::default() });
    frame.stages.push(StageDesc { kind: StageKind::Copy { from: TargetRef::Hdr.index(), to: before.index() }, ..StageDesc::default() });
    let mut only = stage.clone();
    only.select.tags = DrawableTags::PATCHY_FOG;
    only.view = Some(visible_for(&[sorted]));
    assert_eq!(only.targets.depth, Some(TargetRef::Depth));
    assert!(only.depth_read_only);
    frame.stages.push(only.clone());
    let source = TargetRef::Frame(frame.targets.len() as u32);
    frame.targets.push(TargetDesc { name: "patchy source", format: wgpu::TextureFormat::Rgba32Float, size: None });
    only.targets.color = vec![source];
    only.clear = Some(ClearValues { color: Some([-1.0; 4]), ..ClearValues::default() });
    let mut state = draw.pass.state.clone();
    state.blend = [BlendKey::NONE; 4];
    state.write_mask = [wgpu::ColorWrites::ALL.bits() as u8; 4];
    only.state_override = Some(state);
    frame.stages.push(only);
    let actual = plan_frame(&frame, &replay_scene, visible, view, &formats(&frame));
    let same_batch = |got: &PlannedBatch, wanted: &PlannedBatch| {
        assert_eq!((got.mesh, got.part, &got.key), (wanted.mesh, wanted.part, &wanted.key));
        assert_eq!(
            actual.record_instances[got.first as usize..(got.first + got.count) as usize],
            ids[wanted.first as usize..(wanted.first + wanted.count) as usize],
        );
        let record_bytes = |b: &PlannedBatch| b.first as usize * RECORD_BYTES..(b.first + b.count) as usize * RECORD_BYTES;
        for (got, wanted) in actual.records[record_bytes(got)].as_chunks::<RECORD_BYTES>().0.iter()
            .zip(original.records[record_bytes(wanted)].as_chunks::<RECORD_BYTES>().0)
        {
            // The alias is a different material ID, the first word after
            // the transform and fade. Every other record lane stays exact.
            assert_eq!(got[..64], wanted[..64]);
            assert_eq!(got[68..], wanted[68..]);
        }
    };
    for (got, wanted) in actual.stages[..sorted_at].iter().zip(&original.stages[..sorted_at]) {
        assert_eq!(got.batches.len(), wanted.batches.len(), "the replay must preserve the stages before the split");
        for (got, wanted) in got.batches.iter().zip(&wanted.batches) {
            same_batch(got, wanted);
        }
    }
    for (i, wanted) in batches[..=at].iter().enumerate() {
        let replay_at = sorted_at + i + usize::from(i == at);
        let [got] = actual.stages[replay_at].batches.as_slice() else { panic!("expected exactly one replay batch at {replay_at}") };
        same_batch(got, wanted);
    }
    // The split has been checked against the original plan. Snapshot HDR
    // without re-sorting or changing the camera, sheet history or exposure.
    let checkpoints = [
        (STATIC, true),
        ("screen fog", false),
        ("screen fog", true),
        (crate::render::views::render_player_view_halo4::REACH_SKY_TRANSPARENTS_STAGE, true),
    ].map(|(name, after)| {
        let index = frame.stages.iter().position(|s| s.name == name).expect("lighting checkpoint");
        let copy = TargetRef::Frame(frame.targets.len() as u32);
        frame.targets.push(TargetDesc { name: "Ascension lighting checkpoint", ..TargetDesc::default() });
        frame.stages.insert(index + usize::from(after), StageDesc {
            kind: StageKind::Copy { from: TargetRef::Hdr.index(), to: copy.index() }, ..StageDesc::default()
        });
        copy
    });
    let stats = draw_until_ready(gpu, &frame, &replay_scene, visible, caches, view, targets);
    assert!(stats.draws > 0 && stats.draws_waiting == 0 && stats.pipelines_failed == 0 && stats.missing_textures == 0 && stats.errors.is_empty(), "{stats:?}");

    let target = |caches: &mut ResourceCaches, reference| {
        let TargetRef::Frame(i) = reference else { unreachable!() };
        let (format, size, ordinal) = frame.targets_for_output(gpu, targets)[i as usize];
        caches.meshes.frame.target_nth(gpu, format, size, ordinal)
    };
    let sheet_targets = buffers.map(|reference| target(caches, reference));
    let size = [sheet_targets[0].texture.width(), sheet_targets[0].texture.height()];
    assert_eq!(size, [399, 256]);
    assert!(sheet_targets.iter().all(|t| t.format == wgpu::TextureFormat::Rgba8Unorm));
    let samples = probe_sheet_samples(gpu, caches, [&sheet_targets[0], &sheet_targets[1]]);
    let sheets = sheet_targets.map(|texture| read_back_rgba8(gpu, &texture));
    let before_target = before;
    let before = read_back_rgba16f(gpu, &target(caches, before_target));
    let after = read_back_rgba16f(gpu, &targets.hdr);
    let src = read_back(gpu, &target(caches, source).texture, wgpu::TextureAspect::All, 0, 0).unwrap();
    let depth = read_back_depth(gpu, &targets.depth);
    let mut controls = [0; 2];
    let mut point_rejected = false;
    let mut changed = 0;
    for (([x, y], name), samples) in POINTS.into_iter().zip(samples) {
        let row = EXTENT[1] - 1 - y;
        let p = (row * EXTENT[0] + x) as usize;
        let uv = [(x as f32 + 0.5) / EXTENT[0] as f32, (row as f32 + 0.5) / EXTENT[1] as f32];
        let pos = [0, 1].map(|i| uv[i] * size[i] as f32 - 0.5);
        let base = pos.map(|p| p.floor() as u32);
        for [dx, dy] in [[0, 0], [1, 0], [0, 1], [1, 1]] {
            let corner = [base[0] + dx, base[1] + dy];
            let expected = prepass(&constants, view, size, corner, noise, 0, false);
            // Negative controls use the same raw blocks and fade. Only lane
            // or authored y orientation differs.
            let alpha = prepass(&constants, view, size, corner, noise, 3, false);
            let reflected = prepass(&constants, view, size, corner, noise, 0, true);
            for i in 0..8 {
                let actual = sheets[i / 4][(corner[1] * size[0] + corner[0]) as usize * 4 + i % 4];
                assert!(prepass_contains(actual, expected[i]), "{label} {name}: quarter texel {corner:?}, sheet {i}, GPU byte {actual}, CPU {:?}", expected[i]);
                controls[0] += usize::from(!prepass_contains(actual, alpha[i]));
                controls[1] += usize::from(!prepass_contains(actual, reflected[i]));
            }
        }
        let [base, result] = [before.as_chunks::<4>().0[p], after.as_chunks::<4>().0[p]];
        let source = read_row(&src, p * 16);
        let z = depth[p];
        assert!(z.is_finite() && z > 0.0, "{label} {name}: missing non-clear depth");
        let near = apply.row("k_vs_z_epsilon", 0)[0];
        if z > near {
            assert_eq!(source, [-1.0; 4], "real near depth must reject both draws");
            assert_eq!(base, result);
            continue;
        }
        let range = |i: usize| apply.row("k_ps_depth_fade_scales", i);
        let offset = |i: usize| apply.row("k_ps_depth_fade_offset", i);
        let distance = projection[3][2] / z;
        let mut optical = [0.0_f32; 2];
        for (i, (sheet, samples)) in sheets.iter().zip(samples).enumerate() {
            let codes = |[x, y]: [u32; 2]| sheet.as_chunks::<4>().0[(y * size[0] + x) as usize].map(f32::from);
            let ideal = bilinear_at(size, pos, |tap| codes(tap).map(|v| v / 255.0));
            let [lower, upper] = filter_range(size, pos, codes);
            let [filtered, manual, point, tap_min, tap_max] = samples;
            for c in 0..4 {
                // Check the coordinates, corner loads, and mathematical
                // bilerp against the existing subtexel bound, expressed
                // in byte codes so flat footprints compare exactly. Check the
                // hardware result in its own domain, against point samples
                // of those same corners: conversion after filtering is
                // separate from rounding the interpolation weights.
                assert!((lower[c]..=upper[c]).contains(&manual[c]),
                    "{label} {name}: buffer {i} lane {c}, manual GPU bilerp {}, CPU {ideal:?} within {lower:?}..={upper:?}", manual[c]);
                assert!((tap_min[c]..=tap_max[c]).contains(&filtered[c]),
                    "{label} {name}: buffer {i} lane {c}, hardware sample {} outside its corners {}..={}", filtered[c], tap_min[c], tap_max[c]);
            }
            point_rejected |= filtered != point;
            let half_grid = filtered.map(|v| half_to_f32(f32_to_half(v)) == v);
            eprintln!("{label} {name}: buffer {i}, CPU {ideal:?}, manual GPU byte codes {manual:?}, hardware {filtered:?}, point {point:?}, f16 grid {half_grid:?}, hardware bits {:x?}",
                filtered.map(f32::to_bits));
            let scale = range(i);
            let bias = offset(i);
            for j in 0..4 {
                let fade = (distance * scale[j] + bias[j]).clamp(0.0, 1.0);
                for (sum, value) in optical.iter_mut().zip([ideal[j], filtered[j]]) {
                    *sum += value * value * fade;
                }
            }
        }
        let [ideal, transmission] = optical.map(|d| (-0.25 * d).exp2());
        // The supplier was measured separately. Only the original f32
        // arithmetic allowance remains; there is no filtering allowance
        // in the transmission check.
        let error = 32.0 * f32::EPSILON;
        assert!((source[3] / exposure[3] - transmission).abs() <= error,
            "{label} {name}: source alpha {}, from hardware samples {}, from mathematical bilerp {}", source[3], transmission * exposure[3], ideal * exposure[3]);
        for c in 0..3 {
            let expected = (inner[c] + (outer[c] - inner[c]) * transmission) * exposure[0];
            assert!((source[c] - expected).abs() <= error * (outer[c] - inner[c]).abs() * exposure[0] + 8.0 * f32::EPSILON * expected.abs());
            let dst = half_to_f32(base[c]);
            let expected = f64::from(source[c]) * (1.0 - f64::from(source[3])) + f64::from(dst) * f64::from(source[3]);
            let bits = f32_to_half(expected as f32);
            let nearest = f64::from(half_to_f32(bits));
            let low = bits - u16::from(nearest > expected);
            let high = bits + u16::from(nearest < expected);
            assert!((low..=high).contains(&result[c]), "{label} {name} channel {c}: pre {dst}, source {source:?}, expected {expected}, post {}", half_to_f32(result[c]));
        }
        assert_eq!(base[3], result[3]);
        changed += usize::from(base[..3] != result[..3]);
        eprintln!("{label} {name}: depth {z}, distance {distance}, optical depth {}, transmission {transmission}, HDR {:?} -> {:?}",
            optical[0], base.map(half_to_f32), result.map(half_to_f32));
    }
    assert!(changed > 0);
    assert!(point_rejected, "{label}: the hardware bilinear and point probes must distinguish this view");
    assert!(controls.into_iter().all(|count| count > 0), "{label}: controls must reject alpha and mirrored noise, {controls:?}");
    let witness = |data: &[u16], [x,y]: [u32; 2]| {
        let p = ((EXTENT[1] - 1 - y) * EXTENT[0] + x) as usize;
        data.as_chunks::<4>().0[p].map(half_to_f32)
    };
    let lighting = checkpoints.map(|reference| {
        let pixels = read_back_rgba16f(gpu, &target(caches, reference));
        POINTS.map(|(at, _)| witness(&pixels, at))
    });
    for (i, (at, name)) in POINTS.into_iter().enumerate() {
        eprintln!("{label} {name}: static / pre-screen / post-screen / post-sky / pre-patchy / post-patchy {:?} {:?} {:?}",
            lighting.map(|row| row[i]), witness(&before, at), witness(&after, at));
    }
    if label == "fresh t=0" {
        // Apply-only controls. For black tints the remaining radiance is
        // the attenuated background; at zero density even that loss goes away.
        let slot = draw.material.0 as usize;
        let original = replay_scene.materials[slot].passes.clone();
        for (name, zero_outer, zero_inner, zero_density) in [
            ("zero density", false, false, true),
            ("absorption only", true, true, false),
            ("outer only", false, true, false),
            ("inner only", true, false, false),
        ] {
            let mut uniforms = apply_bytes.clone();
            for (field, clear, lanes) in [
                ("k_ps_tint_color", zero_outer, 3), ("k_ps_tint_color2", zero_inner, 3),
                ("k_ps_optical_depth_scale", zero_density, 1),
            ] {
                if clear {
                    let member = apply.interface.block.as_ref().unwrap().members.iter().find(|m| m.name == field).unwrap();
                    let first = member.offset as usize;
                    uniforms[first..first + lanes * 4].fill(0);
                }
            }
            replay_scene.materials[slot].passes = Arc::new(ReplayPass {
                inner: original.clone(), entry: stage.entry, original: stage.entry, uniforms: Some(uniforms),
            });
            let stats = draw_until_ready(gpu, &frame, &replay_scene, visible, caches, view, targets);
            assert!(stats.draws > 0 && stats.draws_waiting == 0 && stats.pipelines_failed == 0 && stats.missing_textures == 0 && stats.errors.is_empty(), "{stats:?}");
            for (i, buffer) in buffers.into_iter().enumerate() {
                assert!(read_back_rgba8(gpu, &target(caches, buffer)) == sheets[i], "{name}: sheet {i} changed");
            }
            assert!(read_back_rgba16f(gpu, &target(caches, before_target)) == before, "{name}: lighting changed");
            let output = read_back_rgba16f(gpu, &targets.hdr);
            let probe = read_back(gpu, &target(caches, source).texture, wgpu::TextureAspect::All, 0, 0).unwrap();
            for (at, region) in POINTS {
                let p = ((EXTENT[1] - 1 - at[1]) * EXTENT[0] + at[0]) as usize;
                let t = if zero_density { 1.0 } else { read_row(&src, p * 16)[3] };
                let observed = read_row(&probe, p * 16);
                assert_eq!(observed[3], t);
                let dst = witness(&before, at);
                let got = witness(&output, at);
                for c in 0..3 {
                    let a = if zero_outer { 0.0 } else { outer[c] };
                    let b = if zero_inner { 0.0 } else { inner[c] };
                    let predicted = ((a - b) * t + b) * exposure[0];
                    let bound = 8.0 * f32::EPSILON * (a.abs() + b.abs()) * exposure[0];
                    assert!((observed[c] - predicted).abs() <= bound, "{name} {region} source {c}");
                    let blended = f64::from(observed[c]) * (1.0 - f64::from(t)) + f64::from(dst[c]) * f64::from(t);
                    let bits = f32_to_half(blended as f32);
                    let nearest = f64::from(half_to_f32(bits));
                    let lo = bits - u16::from(nearest > blended);
                    let hi = bits + u16::from(nearest < blended);
                    assert!((lo..=hi).contains(&f32_to_half(got[c])), "{name} {region} blend {c}: {blended} vs {}", got[c]);
                }
                if zero_density { assert_eq!(got, dst); }
                eprintln!("isolation {name} {region}: source {observed:?}, HDR {got:?}");
            }
        }
        replay_scene.materials[slot].passes = original;
    }
    // Optional read-only comparison with the output of MCC Sapien
    // 0x140C9C240 for these same three histories. Keep the original shader,
    // geometry, noise, camera, and draw order. Replace only PS rows 20–41.
    if let Some(path) = std::env::var_os("BLAM_TEST_ASCENSION_PATCHY_ROWS") {
        let raw = std::fs::read(path).expect("read three sets of Sapien patchy rows");
        let history = match label {
            "fresh t=0" => 0,
            "stationary with wind" => 1,
            "same pose, different approach" => 2,
            _ => unreachable!(),
        };
        assert_eq!(raw.len(), 3 * 22 * 16);
        let rows = &raw[history * 22 * 16..][..22 * 16];
        for (batch, entry, block, fields) in [
            (pre, PATCHY_PREPASS, &constants, &[
                ("k_ps_texcoord_offsets", 20, 4), ("k_ps_texcoord_x_scale", 24, 4),
                ("k_ps_texcoord_y_scale", 28, 4), ("k_ps_height_fade_scales", 32, 2),
                ("k_ps_height_fade_offset", 34, 2), ("k_ps_sheet_fade", 40, 2),
            ][..]),
            (draw, stage.entry, &apply, &[("k_ps_depth_fade_scales", 36, 2), ("k_ps_depth_fade_offset", 38, 2)][..]),
        ] {
            let mut uniforms = block.bytes.to_vec();
            for &(name, start, count) in fields {
                let member = block.interface.block.as_ref().unwrap().members.iter().find(|m| m.name == name).unwrap();
                let mut largest = 0.0f32;
                for i in 0..count {
                    let mut native = read_row(rows, (start + i - 20) * 16);
                    if name == "k_ps_texcoord_y_scale" {
                        native = native.map(|v| -v);
                    }
                    let offset = member.offset as usize + i * member.stride as usize;
                    for (c, (actual, expected)) in block.row(name, i).into_iter().zip(native).enumerate() {
                        assert!(expected.is_finite());
                        largest = largest.max((actual - expected).abs());
                        let first = offset + 4 * c;
                        uniforms[first..first + 4].copy_from_slice(&expected.to_le_bytes());
                    }
                }
                eprintln!("{label}: Sapien {name} max absolute difference {largest}");
            }
            let passes = &mut replay_scene.materials[batch.material.0 as usize].passes;
            *passes = Arc::new(ReplayPass { inner: passes.clone(), entry, original: entry, uniforms: Some(uniforms) });
        }
        let stats = draw_until_ready(gpu, &frame, &replay_scene, visible, caches, view, targets);
        assert!(stats.draws > 0 && stats.draws_waiting == 0 && stats.pipelines_failed == 0 && stats.missing_textures == 0 && stats.errors.is_empty(), "{stats:?}");
        let native = buffers.map(|buffer| read_back_rgba8(gpu, &target(caches, buffer)));
        let native_hdr = read_back_rgba16f(gpu, &targets.hdr);
        assert!(before == read_back_rgba16f(gpu, &target(caches, before_target)), "pre-apply HDR changed");
        for (i, (a, b)) in sheets.iter().zip(&native).enumerate() {
            let changed = a.iter().zip(b).filter(|(a,b)| a != b).count();
            let max = a.iter().zip(b).map(|(a,b)| a.abs_diff(*b)).max().unwrap();
            eprintln!("{label}: Sapien RT{i} {changed}/{} bytes changed, largest difference {max}", a.len());
        }
        for ([x, y], name) in POINTS {
            let p = ((EXTENT[1] - 1 - y) * EXTENT[0] + x) as usize;
            let base = before.as_chunks::<4>().0[p].map(half_to_f32);
            let delta = |data: &[u16]| std::array::from_fn::<_, 3, _>(|c| half_to_f32(data[4*p+c]) - base[c]);
            let [u, v] = [x, EXTENT[1]-1-y].map(|i| i as f32 + 0.5);
            let [a, b] = [u / EXTENT[0] as f32, v / EXTENT[1] as f32];
            let x0 = (a * size[0] as f32 - 0.5).floor() as usize;
            let y0 = (b * size[1] as f32 - 0.5).floor() as usize;
            let taps = |textures: &[Vec<u8>; 2]| std::array::from_fn::<_, 4, _>(|i| {
                let pixel = (y0 + i / 2) * size[0] as usize + x0 + i % 2;
                std::array::from_fn::<_, 8, _>(|k| textures[k/4][pixel*4+k%4])
            });
            eprintln!("{label} {name}: quarter ({x0},{y0}) Sapien taps {:?}, HDR contribution native {:?}, Baboon {:?}", taps(&native), delta(&native_hdr), delta(&after));
            assert_eq!(taps(&native), taps(&sheets), "{label} {name} quarter samples");
            assert_eq!(delta(&native_hdr), delta(&after), "{label} {name} net HDR");
        }
    }
    sheets
}

/// Independent WGSL probe: no patchy shader, constants, reconstruction or
/// blend. Each column represents a full-view pixel center, in storage
/// coordinates. The five rows per sheet return hardware bilinear, manual
/// bilinear, nearest, and the extrema from the bilinear sampler at the
/// four texel centers (so its output conversion is kept in the bounds).
fn probe_sheet_samples(gpu: &Gpu, caches: &mut ResourceCaches, sheets: [&GpuTexture; 2]) -> [[[[f32; 4]; 5]; 2]; POINTS.len()] {
    const PROBE: &str = r"
@group(0) @binding(0) var sheet0: texture_2d<f32>;
@group(0) @binding(1) var sheet1: texture_2d<f32>;
@group(0) @binding(2) var filtered: sampler;
@group(0) @binding(3) var nearest: sampler;

@vertex fn vs_probe(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let corner = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4f(corner * 2.0 - 1.0, 0.0, 1.0);
}

fn code_lerp(a: vec4f, b: vec4f, t: f32) -> vec4f { return a + (b - a) * t; }

fn sample_sheet(sheet: texture_2d<f32>, uv: vec2f, mode: u32) -> vec4f {
    let size = vec2f(textureDimensions(sheet));
    let texel = uv * size - 0.5;
    let lo = vec2i(floor(texel));
    let t = fract(texel);
    let limit = vec2i(size) - 1;
    let a = clamp(lo, vec2i(0), limit);
    let b = clamp(lo + vec2i(1, 0), vec2i(0), limit);
    let c = clamp(lo + vec2i(0, 1), vec2i(0), limit);
    let d = clamp(lo + vec2i(1, 1), vec2i(0), limit);
    switch mode {
        case 0u: { return textureSampleLevel(sheet, filtered, uv, 0.0); }
        case 1u: {
            let p = round(textureLoad(sheet, a, 0) * 255.0);
            let q = round(textureLoad(sheet, b, 0) * 255.0);
            let r = round(textureLoad(sheet, c, 0) * 255.0);
            let s = round(textureLoad(sheet, d, 0) * 255.0);
            return code_lerp(code_lerp(p, q, t.x), code_lerp(r, s, t.x), t.y);
        }
        case 2u: { return textureSampleLevel(sheet, nearest, uv, 0.0); }
        default: {
            let p = textureSampleLevel(sheet, filtered, (vec2f(a) + 0.5) / size, 0.0);
            let q = textureSampleLevel(sheet, filtered, (vec2f(b) + 0.5) / size, 0.0);
            let r = textureSampleLevel(sheet, filtered, (vec2f(c) + 0.5) / size, 0.0);
            let s = textureSampleLevel(sheet, filtered, (vec2f(d) + 0.5) / size, 0.0);
            return select(max(max(p, q), max(r, s)), min(min(p, q), min(r, s)), mode == 3u);
        }
    }
}

@fragment fn fs_probe(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let uv = (vec2f(witnesses[u32(pos.x)]) + 0.5) / full_extent;
    let row = u32(pos.y);
    if row < 5u { return sample_sheet(sheet0, uv, row); }
    return sample_sheet(sheet1, uv, row - 5u);
}
";
    let points = POINTS.map(|([x, y], _)| format!("vec2u({x}u, {}u)", EXTENT[1] - 1 - y));
    let source = format!(
        "const witnesses = array<vec2u, {}>({});\nconst full_extent = vec2f({}.0, {}.0);\n{PROBE}",
        POINTS.len(), points.join(", "), EXTENT[0], EXTENT[1],
    );
    let device = &gpu.device;
    let label = Some("56 independent RGBA8 filter probe");
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label, source: wgpu::ShaderSource::Wgsl(source.into()) });
    let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label, layout: None,
        vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs_probe"), compilation_options: Default::default(), buffers: &[] },
        fragment: Some(wgpu::FragmentState {
            module: &shader, entry_point: Some("fs_probe"), compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba32Float, blend: None, write_mask: wgpu::ColorWrites::ALL })],
        }),
        primitive: Default::default(), depth_stencil: None, multisample: Default::default(), multiview_mask: None, cache: None,
    });
    let filtered = caches.samplers.get(gpu, BILINEAR_CLAMP);
    let point = caches.samplers.get(gpu, SamplerState::point_clamp());
    let resources = [
        wgpu::BindingResource::TextureView(&sheets[0].view),
        wgpu::BindingResource::TextureView(&sheets[1].view),
        wgpu::BindingResource::Sampler(&filtered),
        wgpu::BindingResource::Sampler(&point),
    ];
    let entries = resources.into_iter().enumerate().map(|(i, resource)| wgpu::BindGroupEntry { binding: i as u32, resource }).collect::<Vec<_>>();
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor { label, layout: &pipeline.get_bind_group_layout(0), entries: &entries });
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label, size: wgpu::Extent3d { width: POINTS.len() as u32, height: 10, depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Float, usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC, view_formats: &[],
    });
    let view = target.create_view(&wgpu::TextureViewDescriptor::default());
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label });
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label, depth_stencil_attachment: None, timestamp_writes: None, occlusion_query_set: None, multiview_mask: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view, depth_slice: None, resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
            })],
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.draw(0..3, 0..1);
    }
    gpu.queue.submit([encoder.finish()]);
    let raw = read_back(gpu, &target, wgpu::TextureAspect::All, 0, 0).expect("raw 56 sheet samples");
    std::array::from_fn(|point| std::array::from_fn(|sheet| std::array::from_fn(|row| {
        read_row(&raw, ((sheet * 5 + row) * POINTS.len() + point) * 16)
    })))
}

struct ReplayPass {
    inner: Arc<dyn MaterialPasses>,
    entry: EntryName,
    original: EntryName,
    uniforms: Option<Vec<u8>>,
}

impl ReplayPass {
    fn original_entry(&self, entry: EntryName) -> EntryName {
        if entry == self.entry { self.original } else { entry }
    }
}

impl MaterialPasses for ReplayPass {
    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        self.inner.pass(self.original_entry(entry), vertex)
    }

    fn stage(&self, id: ShaderId) -> Option<ShaderStage> { self.inner.stage(id) }
    fn merges_instances(&self, entry: EntryName) -> bool { self.inner.merges_instances(self.original_entry(entry)) }
    fn draw_block(&self, entry: EntryName, draw: &DrawContext<'_>) -> Option<Vec<u8>> { self.inner.draw_block(self.original_entry(entry), draw) }
    fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> { self.inner.draw_textures(self.original_entry(entry), draw) }
    fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
        if entry == self.entry && let Some(bytes) = &self.uniforms {
            return bytes.clone();
        }
        self.inner.draw_uniforms(self.original_entry(entry), draw)
    }
    fn draw_storage(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<StorageData> { self.inner.draw_storage(self.original_entry(entry), draw) }
    fn blend_constant(&self, entry: EntryName) -> Option<[f64; 4]> { self.inner.blend_constant(self.original_entry(entry)) }
    fn stencil_reference(&self, entry: EntryName) -> Option<u32> { self.inner.stencil_reference(self.original_entry(entry)) }
    fn pose(&self, scene: &Scene, instance: u32) -> Option<Arc<Vec<[f32; 4]>>> { self.inner.pose(scene, instance) }
    fn sort_layer(&self) -> SortLayer { self.inner.sort_layer() }
    fn sort_offset(&self) -> f32 { self.inner.sort_offset() }
    fn view_sort(&self, view: &View) -> Option<([f32; 3], SortPlane)> { self.inner.view_sort(view) }
}

/// Range over one D3D subtexel fraction step in each axis; include the
/// center if the range crosses it. The eight squared terms are monotonic
/// separately, so their nonnegative weighted intervals add.
fn filter_range(size: [u32; 2], pos: [f32; 2], read: impl Fn([u32; 2]) -> [f32; 4]) -> [[f32; 4]; 2] {
    let knots = pos.map(|p| {
        let lo = p - 1.0 / 256.0;
        let hi = p + 1.0 / 256.0;
        [lo, p.floor().clamp(lo, hi), p.ceil().clamp(lo, hi), hi]
    });
    let mut bounds = [[f32::INFINITY; 4], [f32::NEG_INFINITY; 4]];
    for x in knots[0] {
        for y in knots[1] {
            let sample = bilinear_at(size, [x, y], &read);
            for (i, value) in sample.into_iter().enumerate() {
                bounds[0][i] = bounds[0][i].min(value);
                bounds[1][i] = bounds[1][i].max(value);
            }
        }
    }
    bounds
}

fn prepass(
    c: &Uniforms<'_>, view: &View, size: [u32; 2], at: [u32; 2], noise: &StoredTexels, lane: usize, turned: bool,
) -> [(f32, f32); 8] {
    let [x, y] = [0, 1].map(|i| 2.0 * (at[i] as f32 + 0.5) / size[i] as f32 - 1.0);
    let projection = view.projection;
    let dx = x / projection[0][0];
    let dy = y / projection[1][1];
    assert_eq!(projection[2][..2], [0.0, 0.0]);
    let radius = dx * dx + dy * dy;
    let warp = 1.0 - 0.185 * radius - 0.023 * radius * radius;
    let world_z = view.forward[2] + view.view[2][0] * dx + view.view[2][1] * dy;
    std::array::from_fn(|sheet| {
        let (row, i) = (sheet / 2, (sheet % 2) * 2);
        let offset = c.row("k_ps_texcoord_offsets", row);
        let sx = c.row("k_ps_texcoord_x_scale", row);
        let sy = c.row("k_ps_texcoord_y_scale", row);
        // Native y is up; the emitted block carries the renderer's
        // negated y scale for its bottom-up fullscreen convention.
        let sy = if turned { sy } else { sy.map(|v| -v) };
        let uv = [i, i + 1].map(|i| offset[i] + warp * (sx[i] * x + sy[i] * y));
        // Wrap bilinear at texel centers, including neighbors across the
        // tile boundary. Shift into a one-texel padded virtual image.
        let pos = uv.map(|u| (u - u.floor()) * noise.width as f32 + 0.5);
        let sample: [f32; 1] = bilinear_at([noise.width + 2, noise.height + 2], pos, |[x, y]| {
            [noise.texel(0, (x + noise.width - 1) % noise.width, (y + noise.height - 1) % noise.height).unwrap()[lane]]
        });
        let (row, i) = (sheet / 4, sheet % 4);
        let height = (c.row("k_ps_height_fade_scales", row)[i] * world_z + c.row("k_ps_height_fade_offset", row)[i]).clamp(0.0, 1.0);
        let fade = height * height * c.row("k_ps_sheet_fade", row)[i];
        (sample[0] * fade, fade)
    })
}

fn prepass_contains(code: u8, (value, fade): (f32, f32)) -> bool {
    // BC endpoint expansion and palette interpolation each have an 8-bit
    // step; two linear axes can each move by an 8-bit subtexel fraction.
    // The final RGBA8 target then quantizes once.
    let error = (2.0 / 255.0 + 2.0 / 256.0) * fade * 255.0;
    let value = value * 255.0;
    ((value - error).floor()..=(value + error).ceil()).contains(&f32::from(code))
}

struct Uniforms<'a> {
    interface: &'a blam_shade::interface::WgpuInterface,
    bytes: &'a [u8],
}

impl Uniforms<'_> {
    fn row(&self, name: &str, row: usize) -> [f32; 4] {
        let member = self.interface.block.as_ref().unwrap().members.iter().find(|m| m.name == name)
            .unwrap_or_else(|| panic!("56 uniform {name}"));
        assert!(row < member.count as usize);
        read_row(self.bytes, member.offset as usize + row * member.stride as usize)
    }
}

fn read_row(bytes: &[u8], offset: usize) -> [f32; 4] {
    std::array::from_fn(|i| f32::from_le_bytes(bytes[offset + i * 4..offset + i * 4 + 4].try_into().unwrap()))
}
