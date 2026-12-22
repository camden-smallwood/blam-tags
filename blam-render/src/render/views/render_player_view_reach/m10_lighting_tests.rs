//! Transitions between Reach's distance-selected and two-pass lighting on
//! the initial m10 zone set. The two passes share albedo with forward RGB:
//! a receiver left on the wrong route can expose raw decal colour in HDR.

use blam_sim::camera::flying_camera::FlyingCamera;
use blam_sim::render::render_cameras::{default_horizontal_fov_degrees, game_vertical_fov};
use blam_sim::visibility::visibility_collection::CameraClusterState;
use blam_tags::game::GameId;
use crate::cache::ResourceCaches;
use crate::cache::cache_budget::Budget;
use crate::main::main_game::{LevelRequest, LoadedLevel, load_level};
use crate::rasterizer::rasterizer_readback::read_back_rgba8;
use crate::rasterizer::rasterizer_render_targets::SceneTargets;
use crate::render::render::{LevelMoment, advance_level, draw_until_ready, scene_at};
use crate::render::render_debug_structure::DebugColour;
use crate::render::render_layer_filter::{Layer, LevelLayers, layered_frame, visible_level_layered};
use crate::render::render_structure::InstanceOrigin;

const SIZE: [u32; 2] = [1230, 784];

fn m10() -> Option<std::sync::Arc<LoadedLevel>> {
    m10_zone(None)
}

fn m10_zone(selection: Option<blam_sim::scenario::scenario_zone_sets::BspSelection>) -> Option<std::sync::Arc<LoadedLevel>> {
    let game = GameId::HaloReach;
    let tags_root = blam_tags::test_kits::game_kit_tags(game)?;
    let file = tags_root.join("levels/solo/m10/m10.scenario");
    if !file.is_file() {
        blam_tags::test_kits::skip_missing("BLAM_TEST_HREK", &file);
        return None;
    }
    Some(load_level(LevelRequest {
        host: crate::host::test_host(), tags_root, kit_root: None, game,
        definitions_root: blam_tags::test_kits::definitions_root(),
        scenario: "levels\\solo\\m10\\m10".to_owned(), document: None, selection,
    }).expect("m10 loads"))
}

/// The same BSP set carries the bridge and the fast river. Compare the
/// real camera's draw against removing just the named layer/placement so
/// exposure, the receiver's lighting route and all other passes agree.
#[test]
fn m10_kiva_bridge_scorch_fades_and_river_writes_colour_and_depth() {
    use blam_sim::scenario::scenario_zone_sets::BspSelection;
    use crate::rasterizer::rasterizer_readback::read_back_depth;
    use crate::render::render::pick_kind;
    use crate::render::render_instance::{DrawableTags, PickId};
    let Some(loaded) = m10_zone(Some(BspSelection::ZoneSet(5))) else { return };
    let Some(gpu) = crate::harness::device::gpu_for("m10 zone set 5 bridge and river") else { return };
    let scene = scene_at(&loaded.scene.scene, 0.0);
    let scorch = scene.instances.iter().position(|i| i.pick == PickId::new(pick_kind::DECAL, 67)).expect("scorch_3_unclamped") as u32;
    let mut caches = ResourceCaches::new(gpu, Budget::default());
    let mut state = CameraClusterState::default();
    let layers = LevelLayers::ALL_ON;
    let mut render = |pose, bridge: bool, alpha: f32| {
        let camera = camera(&loaded, pose);
        let view = camera.view(SIZE);
        let mut visible = visible_level_layered(&loaded.level, &loaded.scene, &camera, SIZE, false, &mut state, layers).visible;
        advance_level(&loaded.scene, &camera, SIZE, LevelMoment::still(0.0));
        let frame = layered_frame(&loaded.scene, DebugColour::Game, layers);
        let targets = SceneTargets::for_frame(gpu, SIZE, &frame);
        let mut draw = |visible: &_| {
            let stats = draw_until_ready(gpu, &frame, &scene, visible, &mut caches, &view, &targets);
            assert!(stats.errors.is_empty() && stats.draws_waiting == 0 && !stats.picture_held, "{stats:?}");
            read_back_rgba8(gpu, &targets.ldr)
        };
        let drawn = draw(&visible);
        let changes = |a: &[u8], b: &[u8]| a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0)
            .filter(|(x, y)| (0..3).any(|c| x[c].abs_diff(y[c]) > 8)).count();
        if bridge {
            let mark = visible.instances.iter_mut().find(|(id, _)| *id == scorch);
            if alpha == 0.0 {
                assert!(mark.is_none());
                return;
            }
            let (_, fade) = mark.expect("positive distance fade submits the mark");
            assert!((*fade - alpha).abs() < 0.002, "{pose:?}: {fade}");
            *fade = 1.0;
            let full = draw(&visible);
            visible.instances.retain(|(id, _)| *id != scorch);
            let bare = draw(&visible);
            let (actual, whole) = (changes(&drawn, &bare), changes(&full, &bare));
            assert!(whole > 300, "control: a full-strength mark shows ({whole})");
            if alpha < 0.1 {
                assert!(actual * 10 < whole, "a {alpha:.3} fade was drawn at full strength ({actual}/{whole})");
            } else if alpha < 1.0 {
                assert!(actual > 10 && actual < whole && changes(&drawn, &full) > 10, "a partial fade shows ({actual}/{whole})");
            } else {
                assert_eq!(changes(&drawn, &full), 0);
            }
        } else {
            let depth = read_back_depth(gpu, &targets.depth);
            visible.instances.retain(|(id, _)| !scene.instances[*id as usize].tags.intersects(DrawableTags::WATER));
            let dry = draw(&visible);
            let ground = read_back_depth(gpu, &targets.depth);
            let covered = depth.iter().zip(ground).filter(|(a, b)| **a > *b).count();
            assert!(covered > 20_000 && changes(&drawn, &dry) > 20_000, "river_fast missing at {pose:?}: {covered} depth pixels");
        }
    };
    for (pose, alpha) in [
        ([334.00, 158.79, -17.39, -0.294, -0.237], 0.0),
        ([334.59, 158.61, -17.53, -0.294, -0.237], 0.061),
        ([336.60, 158.00, -17.99, -0.294, -0.237], 0.490),
        ([344.97, 155.24, -18.86, -0.294, -0.465], 1.0),
    ] {
        render(pose, true, alpha);
    }
    for pose in [
        [476.73, 207.90, -28.19, 1.16, -0.606],
        [519.68, 181.44, -30.17, 2.38, -0.492],
        [514.88, 187.00, -37.19, 2.38, -0.134],
    ] {
        render(pose, false, 0.0);
    }

    // Kiva building A01: turning in place used to expose the timber
    // through a metal strip. Compare the interior with a control that
    // omits only the underlying wood, then remove the metal to verify
    // we're actually measuring the strip. Preserve part indices.
    let siding = instance(&loaded, 4, 3536);
    let mesh = scene.instances[siding as usize].mesh.0 as usize;
    let mut metal = scene_at(&scene, 0.0);
    metal.meshes[mesh].desc.parts[0].index_count = 0;
    let mut timber = scene_at(&scene, 0.0);
    timber.meshes[mesh].desc.parts[1].index_count = 0;
    for (yaw, pitch, top) in [(1.14, 0.056, 424), (1.08, 0.114, 470), (1.03, -0.262, 164)] {
        let camera = camera(&loaded, [496.31, 222.64, -35.72, yaw, pitch]);
        let view = camera.view(SIZE);
        let visible = visible_level_layered(&loaded.level, &loaded.scene, &camera, SIZE, false, &mut state, layers).visible;
        advance_level(&loaded.scene, &camera, SIZE, LevelMoment::still(0.0));
        let frame = layered_frame(&loaded.scene, DebugColour::Game, layers);
        let targets = SceneTargets::for_frame(gpu, SIZE, &frame);
        let mut strip = |scene: &_| {
            let stats = draw_until_ready(gpu, &frame, scene, &visible, &mut caches, &view, &targets);
            assert!(stats.errors.is_empty() && stats.draws_waiting == 0 && !stats.picture_held, "{stats:?}");
            let rgba = read_back_rgba8(gpu, &targets.ldr);
            let width = SIZE[0] as usize;
            (top..top + 28).flat_map(|y| {
                let row = (SIZE[1] as usize - 1 - y) * width;
                rgba[4 * (row + 485)..4 * (row + 755)].as_chunks::<4>().0.iter().copied()
            }).collect::<Vec<_>>()
        };
        let wall = strip(&scene);
        let trim = strip(&metal);
        let wood = strip(&timber);
        let count = |a: &[[u8; 4]], b: &[[u8; 4]]| a.iter().zip(b)
            .filter(|(x, y)| (0..3).any(|c| x[c].abs_diff(y[c]) > 8)).count();
        let (leaks, contrast) = (count(&wall, &trim), count(&wood, &trim));
        assert!(contrast > 1000 && leaks < contrast / 20, "yaw {yaw}: {leaks} wood pixels through {contrast} trim pixels");
    }
}

fn camera(loaded: &LoadedLevel, pose: [f32; 5]) -> FlyingCamera {
    let mut camera = loaded.start_camera();
    [camera.position.x, camera.position.y, camera.position.z, camera.yaw, camera.pitch] = pose;
    let game = GameId::HaloReach;
    camera.fov_y = game_vertical_fov(game, default_horizontal_fov_degrees(game), SIZE[0] as f32 / SIZE[1] as f32);
    camera
}

fn instance(loaded: &LoadedLevel, bsp: u8, index: u16) -> u32 {
    loaded.scene.origins.iter().position(|origin| {
        matches!(*origin, InstanceOrigin::Instance { bsp: b, index: i } if b == bsp && index == i)
    }).expect("placed geometry") as u32
}

/// Turn from the starting camera as soon as the editor presents it. There
/// is deliberately no pipeline wait, settling frame or retry during motion.
#[test]
fn m10_first_turn_from_spawn_needs_no_more_shaders_or_textures() {
    use std::sync::{Arc, Mutex, mpsc};
    use std::time::{Duration, Instant};
    use crate::render::render_layer_filter::warm_level;
    use crate::render::views::render_view::{LDR_FORMAT, LevelFrame, SceneUniforms, ViewCallback, ViewportResources};
    use crate::render::views::render_view_present::GateReport;

    let Some(loaded) = m10() else { return };
    let Some(gpu) = crate::harness::device::gpu_for("m10 turn from spawn") else { return };
    let mut viewport = ViewportResources::new(gpu, LDR_FORMAT);
    let (tx, rx) = mpsc::sync_channel(1);
    viewport.repaint_on_pipelines(Arc::new(move || { let _ = tx.try_send(()); }));
    viewport.decode_textures_on_workers(crate::cache::texture_cache::app_decoders());
    let gate = Arc::new(Mutex::new(GateReport::default()));
    let mut base = loaded.start_camera();
    base.fov_y = game_vertical_fov(GameId::HaloReach, 78.0, SIZE[0] as f32 / SIZE[1] as f32);
    let layers = LevelLayers::ALL_ON;
    let warm = Arc::new(warm_level(&loaded.level, &loaded.scene, DebugColour::Game, &base, SIZE));
    let mut state = CameraClusterState::default();
    let mut frame_nr = 0;
    let mut draw = |viewport: &mut ViewportResources, camera: FlyingCamera, loading: bool| {
        frame_nr += 1;
        let walked = visible_level_layered(&loaded.level, &loaded.scene, &camera, SIZE, false, &mut state, layers);
        advance_level(&loaded.scene, &camera, SIZE, LevelMoment::still(0.0));
        let frame = layered_frame(&loaded.scene, DebugColour::Game, layers);
        let callback = ViewCallback {
            view: 1, size_px: SIZE, frame_nr, owner: Some(1),
            uniforms: SceneUniforms { view_proj: [0.0; 16], eye: [0.0; 4], light: [0.0; 4] },
            level: Some(LevelFrame {
                instance_queries: true, scene: loaded.scene.clone(), frame, visible: walked.visible, camera,
                time: 0.0, overlay: Default::default(), scene_override: None, label_probe: None,
                warm: loading.then(|| warm.clone()), gate: Some(gate.clone()), problems: None,
            }),
        };
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        viewport.prepare(&callback, &mut encoder);
        gpu.queue.submit([encoder.finish()]);
        assert_eq!(viewport.level_failure_of(1), None);
        let stats = viewport.last_stats().unwrap();
        assert!(stats.errors.is_empty(), "{stats:?}");
        if !loading {
            assert!(stats.draws > 0 && !stats.picture_held && stats.draws_waiting == 0, "turn to {camera:?}: {stats:?}");
        }
    };
    let start = Instant::now();
    loop {
        draw(&mut viewport, base, true);
        let report = *gate.lock().unwrap();
        if report.shown {
            assert!(viewport.pipelines_idle() && viewport.cache_sizes().unwrap().decoding == 0, "{report:?}");
            assert_eq!(report.shaders.done, report.shaders.total);
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(180), "{report:?}");
        let _ = rx.recv_timeout(Duration::from_millis(16));
    }
    let initial = viewport.cache_sizes().unwrap();
    for i in 1..=24 {
        let yaw = base.yaw + std::f32::consts::TAU * i as f32 / 24.0;
        draw(&mut viewport, FlyingCamera { yaw, pitch: -0.22, ..base }, false);
    }
    let after = viewport.cache_sizes().unwrap();
    assert_eq!((after.pipelines, after.textures, after.meshes), (initial.pipelines, initial.textures, initial.meshes));
}

#[test]
fn m10_visible_gate_and_feeder_decals_receive_static_lighting_at_distance() {
    let Some(loaded) = m10() else { return };
    let Some(gpu) = crate::harness::device::gpu_for("m10_visible_gate_and_feeder_decals") else { return };
    let reach = loaded.scene.reach.as_ref().unwrap();
    let order = reach.instance_order.as_deref().unwrap();
    let mut caches = ResourceCaches::new(gpu, Budget::default());
    let layers = LevelLayers::ALL_ON;
    let mut state = CameraClusterState::default();
    // The symbol on the gate wall and the row of pipe holes and caps at
    // the barn. Each feeder tray switches independently as the eye moves.
    for (pose, [x0, y0, x1, y1], bsp, host) in [
        ([75.31, 69.71, 3.26, -1.39, -0.414], [560, 400, 605, 447], 1, 4344),
        ([150.80, 60.52, 0.39, -0.70, 0.045], [410, 532, 810, 570], 2, 2001),
    ] {
        let camera = camera(&loaded, pose);
        let view = camera.view(SIZE);
        let walked = visible_level_layered(&loaded.level, &loaded.scene, &camera, SIZE, false, &mut state, layers);
        advance_level(&loaded.scene, &camera, SIZE, LevelMoment::still(0.0));
        let scene = scene_at(&loaded.scene.scene, 0.0);
        let fixed = layered_frame(&loaded.scene, DebugColour::Game, layers);
        let targets = SceneTargets::for_frame(gpu, SIZE, &fixed);
        let receiver = instance(&loaded, bsp, host);
        let far = order.single_pass_instances(&view, &walked.visible);
        assert!(!far.contains(&receiver) && !far.is_empty());
        // Route the receiver forward and submit the same decals to both.
        // A forward draw stamps 0x20, so those decals should be blocked.
        let hidden = visible_level_layered(&loaded.level, &loaded.scene, &camera, SIZE, false, &mut state, layers.without(Layer::Decals));
        let unmarked = layered_frame(&loaded.scene, DebugColour::Game, layers);
        assert!(order.single_pass_instances(&view, &hidden.visible).contains(&receiver));
        // Reproduce the old leak by also dropping the forward stamp, while
        // preserving the stipple comparison and all geometry.
        let mut unstamped = unmarked.clone();
        for stage in &mut unstamped.stages {
            if crate::rasterizer::rasterizer_stipple_reach::unfade(stage.entry).0 == super::SINGLE_PASS_FAR {
                stage.stencil_reference &= !0x20;
            }
        }
        let mut draw = |frame: &_, visible: &_| {
            let stats = draw_until_ready(gpu, frame, &scene, visible, &mut caches, &view, &targets);
            assert!(stats.errors.is_empty() && stats.draws_waiting == 0 && !stats.picture_held, "{stats:?}");
            let rgba = read_back_rgba8(gpu, &targets.ldr);
            rgba.as_chunks::<4>().0.as_chunks::<{ SIZE[0] as usize }>().0.iter().rev().skip(y0).take(y1 - y0)
                .flat_map(|row| row[x0..x1].iter().map(|pixel| pixel[0]))
                .collect::<Vec<_>>()
        };
        let lit = draw(&fixed, &walked.visible);
        let forward = draw(&unmarked, &walked.visible);
        let raw = draw(&unstamped, &walked.visible);
        let bare = draw(&fixed, &hidden.visible);
        assert!(raw.contains(&255), "control: the unlit decal blooms at {pose:?}");
        assert!(!forward.contains(&255), "the forward stencil must reject the unlit decal at {pose:?}");
        assert!(!lit.contains(&255), "static lighting must replace the unlit colour at {pose:?}");
        assert!(lit != bare, "the fix still draws the decal at {pose:?}");
        assert!(draw(&fixed, &walked.visible) == lit, "the result survives a round trip");
    }
}

/// Turning across the farm exposes the blended fence and distant rubber
/// trim. Check the real draw keys without relying on texture worker timing.
#[test]
fn m10_farm_turn_prepares_each_material_on_a_shared_pipeline() {
    use super::{SINGLE_PASS_FAR, TRANSPARENT};
    use crate::render::render::plan_frame;
    use crate::render::render_instance::DrawableTags;
    use crate::render::render_stages::TargetFormats;
    use std::collections::HashMap;

    let Some(loaded) = m10() else { return };
    let order = loaded.scene.reach.as_ref().unwrap().instance_order.as_deref().unwrap();
    let scene = scene_at(&loaded.scene.scene, 0.0);
    let mut state = CameraClusterState::default();
    let mut prepared = HashMap::new();
    let mut pipelines = HashMap::new();
    let (mut shared, mut transparent) = (false, false);
    for yaw in [2.424, 2.59, 2.644] {
        let camera = camera(&loaded, [149.05, 56.43, 2.63, yaw, 0.156]);
        let layers = LevelLayers::ALL_ON;
        let walked = visible_level_layered(&loaded.level, &loaded.scene, &camera, SIZE, false, &mut state, layers);
        advance_level(&loaded.scene, &camera, SIZE, LevelMoment::still(0.0));
        let frame = layered_frame(&loaded.scene, DebugColour::Game, layers);
        let formats = TargetFormats::scene(&frame);
        if prepared.is_empty() {
            order.warm_instance_variants(&scene, &walked.visible, &frame, &formats, |stage, batch| {
                assert!(prepared.insert((stage.entry, batch.material), batch.key.clone()).is_none());
            });
            let hidden = layered_frame(&loaded.scene, DebugColour::Game, layers.without(Layer::Transparents));
            order.warm_instance_variants(&scene, &walked.visible, &hidden, &formats, |stage, _| assert_ne!(stage.entry, TRANSPARENT));
            assert!(!prepared.is_empty());
        }
        let plan = plan_frame(&frame, &scene, &walked.visible, &camera.view(SIZE), &formats);
        for (stage, draws) in frame.stages.iter().zip(plan.stages) {
            if !matches!(stage.entry, TRANSPARENT | SINGLE_PASS_FAR) { continue; }
            for batch in draws.batches {
                if !scene.instances[batch.instance as usize].tags.intersects(DrawableTags::INSTANCE) { continue; }
                assert_eq!(prepared.get(&(stage.entry, batch.material)), Some(&batch.key), "{} at {yaw}: {:?}", stage.name, batch.material);
                transparent |= stage.entry == TRANSPARENT;
                shared |= pipelines.insert(batch.key, batch.material).is_some_and(|other| other != batch.material);
            }
        }
    }
    assert!(shared && transparent, "the turn must exercise both cases");
}

/// m10_030 stump 4514 switches routes between these two eye positions.
/// Warm the far picture in isolation first: the first request for a new
/// near pipeline must leave the complete far image intact. On a separate
/// cold cache, loading the far view through the editor's gate must also
/// prepare those near pipelines, so stepping forward costs no held frame.
#[test]
fn m10_stump_switches_to_complete_near_lighting() {
    use super::{ALBEDO, SINGLE_PASS, SINGLE_PASS_FAR, STATIC_LIGHTING, Z_PREPASS};
    use crate::render::render::run_frame;
    use crate::render::render_visibility::VisibleSet;
    use crate::render::views::render_object_view::submit_through;
    use crate::render::views::render_view_present::{PresentGate, WARM_SIZE, gated_level_frame};

    let Some(loaded) = m10() else { return };
    let Some(gpu) = crate::harness::device::gpu_for("m10_stump_switches_to_complete_near_lighting") else { return };
    let reach = loaded.scene.reach.as_ref().unwrap();
    let order = reach.instance_order.as_deref().unwrap();
    let stump = instance(&loaded, 2, 4514);
    let visible = VisibleSet { instances: vec![(stump, 1.0)], objects: Vec::new() };
    let scene = scene_at(&loaded.scene.scene, 0.0);
    let picture = |pose, far| {
        let camera = camera(&loaded, pose);
        let view = camera.view(SIZE);
        let walked = visible_level_layered(&loaded.level, &loaded.scene, &camera, SIZE, false, &mut CameraClusterState::default(), LevelLayers::ALL_ON);
        assert!(walked.visible.instances.contains(&(stump, 1.0)));
        assert_eq!(order.single_pass_instances(&view, &walked.visible).contains(&stump), far);
        reach.set_frame_visible(&visible);
        advance_level(&loaded.scene, &camera, SIZE, LevelMoment::still(0.0));
        let mut frame = loaded.scene.frame(DebugColour::Game);
        // Keep the shared-surface resolve, depth, material passes and
        // postprocess. Other geometry has independent pipeline lifetimes.
        frame.stages.retain(|s| {
            !s.kind.is_draw() || matches!(s.entry, Z_PREPASS | SINGLE_PASS | SINGLE_PASS_FAR | ALBEDO | STATIC_LIGHTING)
        });
        (frame, view)
    };
    let (far, far_view) = picture([184.25, 80.71, -0.63, 1.098, 0.061], true);
    let (near, near_view) = picture([184.88, 81.87, -0.51, 1.098, 0.061], false);
    let targets = SceneTargets::for_frame(gpu, SIZE, &far);
    let first_near = |caches: &mut ResourceCaches| {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let stats = run_frame(gpu, &near, &scene, &visible, caches, &near_view, &mut encoder, &targets);
        gpu.queue.submit([encoder.finish()]);
        caches.end_frame();
        assert!(stats.errors.is_empty(), "{stats:?}");
        stats
    };
    let mut caches = ResourceCaches::new(gpu, Budget::default());
    let ready = draw_until_ready(gpu, &far, &scene, &visible, &mut caches, &far_view, &targets);
    assert!(!ready.picture_held && ready.draws_waiting == 0 && ready.errors.is_empty(), "{ready:?}");
    let prior = read_back_rgba8(gpu, &targets.ldr);
    let pending = first_near(&mut caches);
    assert!(pending.waiting_pipelines > 0 && pending.picture_held && pending.stages == 0, "{pending:?}");
    assert!(prior == read_back_rgba8(gpu, &targets.ldr), "a pending near pass overwrote the previous picture");
    let ready = draw_until_ready(gpu, &near, &scene, &visible, &mut caches, &near_view, &targets);
    assert!(!ready.picture_held && ready.draws_waiting == 0 && ready.errors.is_empty(), "{ready:?}");
    let expected = read_back_rgba8(gpu, &targets.ldr);
    assert!(expected != prior, "the near and far views must be distinguishable");

    let mut caches = ResourceCaches::new(gpu, Budget::default());
    let warm = SceneTargets::for_frame(gpu, WARM_SIZE, &far);
    let mut gate = PresentGate::default();
    // A visit uploads for as long as its budget lasts, which on a busy
    // machine is a few textures.
    for _ in 0..1000 {
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        let stats = gated_level_frame(gpu, &far, &scene, &visible, Some(&visible), Some(&loaded.scene),
            &mut caches, &far_view, &mut encoder, &targets, &warm, 1, &mut gate, submit_through);
        gpu.queue.submit([encoder.finish()]);
        caches.end_frame();
        assert!(stats.errors.is_empty(), "{stats:?}");
        if gate.shown() { break; }
        caches.pipelines.wait_idle();
    }
    assert!(gate.shown(), "{:?}", gate.report());
    // Two other placements fade into the walk just before the switch.
    // They share a shader with previously drawn parts but bind image 0
    // of m10_030's cubemap group instead of the previous cluster's image.
    let cubes = reach.cubemaps.as_ref().unwrap();
    for tray in [4943, 4959] {
        let entry = &scene.instances[instance(&loaded, 2, tray) as usize];
        let cube = cubes.texture(entry.cluster, entry.cubemap);
        assert_eq!(cube.key.image, 0);
        assert!(caches.textures.store.contains(&cube.key), "unprepared placement cubemap: {:?}", cube.key);
    }
    let first = first_near(&mut caches);
    assert!(!first.picture_held && first.draws_waiting == 0, "{first:?}");
    assert!(expected == read_back_rgba8(gpu, &targets.ldr), "the first near frame must match settled lighting");
}
