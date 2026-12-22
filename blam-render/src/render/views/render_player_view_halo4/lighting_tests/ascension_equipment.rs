//! The dome is a placed piece of equipment. Test its actual material
//! contribution separately from the moving tower behind it.

use super::*;
use crate::rasterizer::rasterizer_readback::{read_back_depth, read_back_hdr};
use crate::render::render_instance::PickId;
use crate::render_methods::render_method_submit::Halo3LevelObjectState;
use blam_sim::objects::object_placement::ObjectType;

fn load() -> Option<(Arc<LoadedLevel>, usize)> {
    let game = GameId::Halo2Amp;
    let tags = blam_tags::test_kits::game_kit_tags(game)?;
    let loaded = load_level(LevelRequest {
        host: crate::host::test_host(), tags_root: tags, kit_root: None, game,
        definitions_root: blam_tags::test_kits::definitions_root(), scenario: SCENARIO.into(),
        document: None, selection: Some(BspSelection::ZoneSet(0)),
    }).expect("Ascension");
    let objects = &loaded.scene.halo4.as_ref().unwrap().objects;
    let index = objects.objects.iter().enumerate().position(|(i, object)| {
        object.kind == ObjectType::Equipment && object.parent.is_none()
            && objects.definition_of(i).is_some_and(|d| d.tag.path.ends_with(r"\mp_ca_ascension_dome_shield"))
    }).expect("authored dome equipment");
    Some((loaded, index))
}

#[test]
fn ascension_shield_function_uses_the_level_clock() {
    let Some((loaded, index)) = load() else { return };
    let tick = |updates| updates as f32 / 60.0;
    check_shield_clock(&loaded, index, 1500);
    let mut clock = crate::render::render::LevelClock::for_game(GameId::Halo2Amp);
    clock.tick(0.0, true);
    let state = Halo3LevelObjectState::of(&loaded.scene.halo4.as_ref().unwrap().objects);
    let pick = Some(PickId::object(index as u32));
    let read = |time| Halo3LevelObjectState::functions_for(Some(&state), pick, time).unwrap();
    let initial = clock.tick(10.0, false);
    assert_eq!(read(initial.time), read(0.0), "paused creation leaves the cache empty");
    for frame in 1..=15 {
        clock.tick(10.0 + f64::from(frame) / 59.0, true);
    }
    assert_eq!(read(clock.tick(30.0, false).time), read(tick(15)));
    assert_eq!(read(clock.tick(29.0, true).time), read(tick(15)), "backwards host time does not run a tick");
}

fn check_shield_clock(loaded: &LoadedLevel, index: usize, expiry: u32) {
    let objects = &loaded.scene.halo4.as_ref().unwrap().objects;
    let states = Halo3LevelObjectState::of(objects);
    let sample = |updates| {
        let time = updates as f32 / 60.0;
        let values = Halo3LevelObjectState::functions_for(Some(&states), Some(PickId::object(index as u32)), time).unwrap();
        ["alive", "activation", "body_vitality", "shield_vitality", "active_shield_vitality", "shield_depleted"].map(|name| values[name])
    };
    let halfway = (0..15).fold(0.0f32, |value, _| value + 1.0 / 30.0);
    let live = |activation| [1.0, activation, 1.0, 1.0, 1.0, 0.0];
    let dead = |activation| [0.0, activation, 0.0, 0.0, 0.0, 1.0];
    let ticks = [0, 15, 30, expiry - 1, expiry, expiry + 1, expiry + 2, 15];
    assert_eq!(ticks.map(sample), [
        live(0.0), live(halfway), live(1.0), live(1.0), live(1.0), dead(1.0), dead(0.0), live(halfway),
    ], "completed update counts {ticks:?}");
    assert_eq!(sample(15), sample(15), "redrawing at the same time does not tick");
}

#[test]
#[ignore = "H2AMP kit and GPU: isolate the additive dome from the primary shield placement"]
fn ascension_shield_only_adds_light_during_activation() {
    let Some((loaded, index)) = load() else { return };
    let Some(gpu) = crate::harness::device::gpu_for("ascension_shield_only_adds_light_during_activation") else { return };
    let mut camera = loaded.start_camera();
    camera.position = blam_sim::structures::cluster_partitions::engine_point([-32.08, 8.86, 8.47]);
    (camera.yaw, camera.pitch) = (-0.28889, -0.23575);
    let game = GameId::Halo2Amp;
    let size = [797, 511];
    camera.fov_y = game_vertical_fov(game, default_horizontal_fov_degrees(game), size[0] as f32 / size[1] as f32);
    let view = camera.view(size);
    let pick = PickId::object(index as u32);
    let layers = LevelLayers::ALL_ON;
    let mut caches = ResourceCaches::new(gpu, Budget { limit_bytes: u64::MAX });
    let targets = SceneTargets::new(gpu, size);
    for time in [0.0, 0.25, 1.0, 26.0] {
        let visible = visible_level_layered(&loaded.level, &loaded.scene, &camera, size, false, &mut Default::default(), layers).visible;
        advance_level(&loaded.scene, &camera, size, LevelMoment::still(time));
        let mut frame = layered_frame(&loaded.scene, DebugColour::Game, layers);
        let at = frame.stages.iter().position(|s| s.name == "transparents").unwrap();
        frame.stages.truncate(at + 1);
        let scene = scene_at(&loaded.scene.scene, time);
        let shield = |i: u32| scene.instances[i as usize].pick == pick;
        let plan = plan_frame(&frame, &scene, &visible, &view, &TargetFormats::for_output(gpu, &frame, &targets));
        let draws = plan.stages[at].batches.iter().filter(|b| shield(b.instance)).count();
        assert_eq!(draws, 8, "the equipment must still exist in the editor");
        let mut omitted = visible.clone();
        omitted.instances.retain(|&(i, _)| !shield(i));
        let mut render = |visible| {
            let stats = draw_until_ready(gpu, &frame, &scene, visible, &mut caches, &view, &targets);
            assert!(stats.draws > 0 && stats.draws_waiting == 0 && stats.pipelines_failed == 0 && stats.errors.is_empty(), "{stats:?}");
            (read_back_hdr(gpu, &targets.hdr), read_back_depth(gpu, &targets.depth))
        };
        let (a, depth_a) = render(&omitted);
        let (b, depth_b) = render(&visible);
        assert!(depth_a == depth_b, "the additive dome changed depth at {time}s");
        let changed = a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0).filter(|(a, b)| a[..3] != b[..3]).count();
        eprintln!("Ascension {time}s: {draws} transparent equipment draws, {changed} HDR RGB pixels changed, identical depth");
        if time == 0.0 || time == 26.0 {
            assert_eq!(changed, 0, "inactive shield");
        } else {
            assert!(changed > 0, "active shield");
        }
    }
}

/// The H4 kit's own model, equipment, material and shader, composed through
/// the normal H4 level builder. Supply only the placement in memory: the
/// stock maps spawn this definition as equipment rather than placing it loose.
fn halo4_drop_shield() -> Option<(LoadedLevel, usize, blam_sim::camera::flying_camera::FlyingCamera)> {
    use blam_sim::structures::cluster_partitions::engine_point;
    use blam_sim::tag_files::{BackendTags, tag_loader::TagLoader};
    use blam_tags::tag_file_backends::TagSource;
    use blam_tags_definitions::runtime::TagReference;
    use crate::render::views::render_player_view::LevelSource;
    use crate::render::views::render_player_view_halo4::{H4LevelHost, build_halo4_level_scene};

    struct TestHost(crate::host::Host);
    impl H4LevelHost for TestHost {
        fn level_tags(&self, source: &LevelSource) -> BackendTags {
            source.tags()
        }
        fn loader(&self, source: &TagSource) -> TagLoader {
            crate::host::loader(&self.0, source)
        }
        fn bitmap_loads(&self, source: &TagSource, path: &str) -> bool {
            self.0.read_tag(source, path, "bitmap", *b"bitm").is_ok()
        }
    }

    const SHIELD: &str = r"objects\equipment\drop_shield\drop_shield_shield\drop_shield_shield";
    let game = GameId::Halo4;
    let tags = blam_tags::test_kits::game_kit_tags(game)?;
    let request = LevelRequest {
        host: crate::host::test_host(), tags_root: tags, kit_root: None, game,
        definitions_root: blam_tags::test_kits::definitions_root(),
        scenario: r"levels\firefight\ff92_valhalla\ff92_valhalla".into(), document: None,
        selection: None,
    };
    let mut loaded = Arc::into_inner(load_level(request).expect("Halo 4 Valhalla")).unwrap();
    let mut camera = loaded.start_camera();
    let eye = camera.position;
    camera.yaw = 0.0;
    camera.pitch = 0.0;
    let mut created = *loaded.level.objects.first().expect("Valhalla has placements");
    let mut placement = loaded.level.scenario.placements[created.placement as usize].clone();
    placement.name = None;
    placement.parent = None;
    placement.device = None;
    placement.multiplayer = None;
    placement.kind = ObjectType::Equipment;
    placement.position = engine_point([eye.x + 4.0, eye.y, eye.z - 0.5]);
    placement.rotation = Default::default();
    placement.scale = 1.0;
    placement.variant = None;
    placement.definition = Some(TagReference { group: Some(u32::from_be_bytes(*b"eqip")), path: SHIELD.into() });
    created.placement = loaded.level.scenario.placements.len() as u32;
    created.device_position = None;
    loaded.level.scenario.placements.push(placement);
    loaded.level.objects.push(created);
    let host = TestHost(loaded.source.host.clone());
    loaded.scene = Arc::new(build_halo4_level_scene(&loaded.level, &loaded.source, &host));
    let objects = &loaded.scene.halo4.as_ref().unwrap().objects;
    let index = objects.objects.iter().enumerate().position(|(i, object)| {
        object.kind == ObjectType::Equipment && object.placement == created.placement
            && objects.definition_of(i).is_some_and(|d| d.tag.path == SHIELD)
    }).expect("the real Halo 4 equipment placement reaches the scene");
    Some((loaded, index, camera))
}

#[test]
fn halo4_drop_shield_uses_its_own_authored_lifetime() {
    let Some((loaded, index, _)) = halo4_drop_shield() else { return };
    check_shield_clock(&loaded, index, 900);
}

#[test]
#[ignore = "Halo 4 kit and GPU: render the authored loose shield with controlled depth"]
fn halo4_drop_shield_material_reads_the_placed_clock() {
    let Some((loaded, index, camera)) = halo4_drop_shield() else { return };
    let Some(gpu) = crate::harness::device::gpu_for("halo4_drop_shield_material_reads_the_placed_clock") else { return };
    const MATERIAL: &str = r"objects\equipment\drop_shield\drop_shield_shield\shaders\drop_shield";
    let tag = loaded.source.tags().read_tag("material", MATERIAL).expect("Halo 4 drop shield material");
    let material = blam_tags::material::Material::from_tag(&tag);
    assert_eq!(material.shader, r"shaders\material_shaders\materials\srf_constant");
    // The H4 material_shader's embedded srf_constant_core.fxh adds
    // albedo * diffuse_intensity separately from the self-illum term.
    // This material leaves the white albedo tint, diffuse intensity 1
    // and zero scroll rates at the shader defaults.
    for name in ["albedo_tint", "diffuse_intensity", "scroll_rate_u", "scroll_rate_v"] {
        assert!(material.parameter(name).is_none(), "{name} comes from srf_constant");
    }
    let [intensity] = material.parameter("si_intensity").expect("authored self-illum intensity").functions.as_slice() else {
        panic!("expected one self-illum intensity curve");
    };
    assert_eq!(intensity.input_name, "activation");
    let intensity = intensity.function.as_ref().expect("intensity curve");
    assert_eq!(intensity.evaluate(0.0, 1.0), 0.0);
    let half_intensity = intensity.evaluate(0.5, 1.0);
    assert!(half_intensity > 0.0 && half_intensity < 10.0);
    assert_eq!(intensity.evaluate(1.0, 1.0), 10.0);

    let size = [320, 200];
    let view = camera.view(size);
    let mut caches = ResourceCaches::new(gpu, Budget { limit_bytes: u64::MAX });
    let targets = SceneTargets::new(gpu, size);
    let layers = LevelLayers::ALL_ON;
    let pick = PickId::object(index as u32);
    let mut frame = layered_frame(&loaded.scene, DebugColour::Game, layers);
    let at = frame.stages.iter().position(|s| s.name == "transparents").unwrap();
    frame.stages.truncate(at + 1);
    let only_shield = crate::render::render_visibility::VisibleSet {
        instances: loaded.scene.scene.instances.iter().enumerate().filter_map(|(i, instance)| {
            (instance.pick == pick).then_some((i as u32, 1.0))
        }).collect(),
        ..Default::default()
    };
    let empty = Default::default();
    let [diffuse, rising, full, expired, rewound] = [0.0, 0.25, 1.0, 16.0, 0.25].map(|time| {
        advance_level(&loaded.scene, &camera, size, LevelMoment::still(time));
        let scene = scene_at(&loaded.scene.scene, time);
        let plan = plan_frame(&frame, &scene, &only_shield, &view, &TargetFormats::for_output(gpu, &frame, &targets));
        assert_eq!(plan.stages[at].batches.len(), 1, "the H4 shield's one material must be submitted");
        let blend = plan.stages[at].batches[0].pass.state.blend[0].state().expect("drop shield blend state");
        assert_eq!(blend.color, wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        });
        let mut render = |visible| {
            let stats = draw_until_ready(gpu, &frame, &scene, visible, &mut caches, &view, &targets);
            assert!(stats.draws_waiting == 0 && stats.pipelines_failed == 0 && stats.errors.is_empty(), "{stats:?}");
            (read_back_hdr(gpu, &targets.hdr), read_back_depth(gpu, &targets.depth))
        };
        let (baseline, depth) = render(&empty);
        let (shield, shield_depth) = render(&only_shield);
        assert_eq!(shield_depth, depth, "additive shield depth at {time}");
        let rgb = |hdr: &[u16]| hdr.as_chunks::<4>().0.iter().map(|&[r, g, b, _]| [r, g, b]).collect::<Vec<_>>();
        let shield = rgb(&shield);
        assert_ne!(shield, rgb(&baseline), "the diffuse term remains visible at {time}s");
        shield
    });
    assert_ne!(rising, diffuse, "the half-raised material adds emission");
    assert_ne!(full, rising, "full emission differs from the rising sample");
    assert_ne!(full, diffuse, "full emission differs from the diffuse baseline");
    assert_eq!(expired, diffuse, "expiry removes emission and preserves diffuse");
    assert_eq!(rewound, rising, "rewinding restores the earlier material output");
}
