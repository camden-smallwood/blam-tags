//! The opaque sky at the matched Ascension camera, before any fog or blends.

use super::*;
use blam_sim::render::render_view::DepthConvention;
use blam_sim::structures::cluster_partitions::engine_point;
use blam_tags::math::color_math::linear_to_srgb;
use crate::rasterizer::rasterizer_readback::read_back_depth;
use crate::rasterizer::rasterizer_states::DepthBiasKey;
use crate::render::render_instance::DrawableTags;
use crate::render::views::render_player_view_halo4::ALBEDO;

const EXTENT: [u32; 2] = [1594, 1022];
const SAMPLE: [u32; 2] = [302, 56];

#[test]
#[ignore = "requires the H2AMP kit and a GPU; compares the matched Ascension opaque sky to kit shader math"]
fn ascension_matched_opaque_sky_matches_kit_static_hdr() {
    let game = GameId::Halo2Amp;
    let tags = kit_tags(game);
    let file = tags.join("levels/sway/ca_ascension/ca_ascension.scenario");
    if !file.is_file() {
        blam_tags::test_kits::skip_missing("BLAM_TEST_H2AEK", &file);
        return;
    }
    let Some(gpu) = crate::harness::device::gpu_for("ascension_matched_opaque_sky_matches_kit_static_hdr") else { return };
    let loaded = load_level(LevelRequest {
        host: crate::host::test_host(),
        tags_root: tags,
        kit_root: None,
        game,
        definitions_root: blam_tags::test_kits::definitions_root(),
        scenario: SCENARIO.to_owned(),
        document: None,
        selection: Some(BspSelection::ZoneSet(0)),
    }).expect("load Ascension in zone set 0");

    let mut camera = loaded.start_camera();
    camera.position = engine_point([-32.08, 8.86, 8.47]);
    (camera.yaw, camera.pitch) = (-0.28889, -0.23575);
    camera.fov_y = game_vertical_fov(game, default_horizontal_fov_degrees(game), EXTENT[0] as f32 / EXTENT[1] as f32);
    let layers = LevelLayers::ALL_ON;
    let visible = visible_level_layered(&loaded.level, &loaded.scene, &camera, EXTENT, false, &mut Default::default(), layers);
    advance_level(&loaded.scene, &camera, EXTENT, LevelMoment::still(0.0));
    let view = camera.view(EXTENT);
    let scene = scene_at(&loaded.scene.scene, 0.0);
    let mut frame = layered_frame(&loaded.scene, DebugColour::Game, layers);
    let static_at = frame.stages.iter().position(|s| s.entry == STATIC_LIGHTING).expect("static lighting stage");
    let albedo_at = frame.stages.iter().position(|s| s.entry == ALBEDO).expect("opaque albedo stage");
    assert!(albedo_at < static_at);
    assert_eq!(frame.stages[albedo_at].targets.depth, Some(TargetRef::Depth));
    assert_eq!(frame.stages[static_at].targets.depth, Some(TargetRef::Depth));
    assert!(frame.stages[static_at].depth_read_only);
    frame.stages.truncate(static_at + 1);

    let targets = SceneTargets::new(gpu, EXTENT);
    let plan = plan_frame(&frame, &scene, &visible.visible, &view, &TargetFormats::for_output(gpu, &frame, &targets));
    let opaque_sky: Vec<_> = plan.stages[static_at].batches.iter()
        .filter(|batch| scene.instances[batch.instance as usize].tags.intersects(DrawableTags::SKY))
        .collect();
    let albedo_draws = &plan.stages[albedo_at].batches;
    let [x, y] = SAMPLE;
    let ndc = [
        2.0 * (x as f32 + 0.5) / EXTENT[0] as f32 - 1.0,
        1.0 - 2.0 * (y as f32 + 0.5) / EXTENT[1] as f32,
    ];
    let (v, albedo, intensity, (instance, part, point)) = sky::backdrop_albedo(
        &loaded, &scene, &opaque_sky, albedo_draws, &view, camera_ray(&camera, EXTENT, ndc),
        |draw, point| (draw.instance, draw.part, point),
    );
    let producer = albedo_draws.iter().find(|draw| (draw.instance, draw.part) == (instance, part)).unwrap();
    assert!(producer.key.state.depth_write);
    assert_eq!(producer.key.state.bias, DepthBiasKey::NONE);
    assert_eq!(scene.meshes[producer.mesh.0 as usize].desc.parts[part as usize].kind, PartKind::Opaque);
    assert_eq!(view.depth, DepthConvention::Direct);
    let [_, _, clip_z, clip_w] = view.clip(point);
    let expected_depth = clip_z / clip_w;
    assert!((0.0..1.0).contains(&expected_depth) && expected_depth > 0.0);

    let index = ((EXTENT[1] - 1 - y) * EXTENT[0] + x) as usize;
    let mut caches = ResourceCaches::new(gpu, Budget::UNLIMITED);
    let render = |scene: &Scene, caches: &mut ResourceCaches| {
        let stats = draw_until_ready(gpu, &frame, scene, &visible.visible, caches, &view, &targets);
        assert!(stats.draws > 0 && stats.draws_waiting == 0 && stats.pipelines_failed == 0
            && stats.missing_textures == 0 && stats.errors.is_empty(), "{stats:?}");
        let hdr = read_back_rgba16f(gpu, &targets.hdr).as_chunks::<4>().0[index].map(half_to_f32);
        let depth = read_back_depth(gpu, &targets.depth)[index];
        (hdr, depth)
    };
    let (hdr, depth) = render(&scene, &mut caches);
    let TargetRef::Frame(albedo_index) = ALBEDO_TARGET else { unreachable!() };
    let (format, size, ordinal) = frame.targets_for_output(gpu, &targets)[albedo_index as usize];
    assert_eq!((format, size), (wgpu::TextureFormat::Rgba8UnormSrgb, EXTENT));
    let albedo_target = caches.meshes.frame.target_nth(gpu, format, size, ordinal);
    let [r, g, b, _] = read_back_rgba8(gpu, &albedo_target).as_chunks::<4>().0[index];
    let measured_albedo = [r, g, b];
    let expected_albedo = albedo.map(|c| (255.0 * linear_to_srgb(c)).round() as u8);
    let stops = loaded.scene.halo4.as_ref().unwrap().lighting.exposure.stops();
    assert_eq!(stops, 1.5, "Ascension's fixed exposure at this camera");
    // srf_ca_skybox_gradient multiplies the decoded deferred albedo by
    // si_intensity. Static lighting applies the exposure in HDR target units.
    let static_hdr = |c: u8| srgb_to_linear(f32::from(c) / 255.0) * intensity * stops.exp2() / (1.4938016 * 8.0);
    let expected_hdr = expected_albedo.map(static_hdr);
    let deferred_hdr = measured_albedo.map(static_hdr);
    eprintln!(
        "{SAMPLE:?}: backdrop {instance}:{part}, V={v:.6}, depth CPU {expected_depth:.9e} GPU {depth:.9e}, \
         albedo kit {expected_albedo:?} GPU {measured_albedo:?}, static HDR kit {expected_hdr:?} GPU {hdr:?}"
    );
    assert!((depth - expected_depth).abs() <= 2e-4 * expected_depth, "projected backdrop depth");
    assert!(measured_albedo.into_iter().zip(expected_albedo).all(|(a, b)| a.abs_diff(b) <= 2), "kit gradient ramp");
    for (channel, byte) in expected_albedo.into_iter().enumerate() {
        let lower = static_hdr(byte.saturating_sub(2)) - 1e-4;
        let upper = static_hdr(byte.saturating_add(2)) + 1e-4;
        assert!((lower..=upper).contains(&hdr[channel]), "kit static-probe RGB channel {channel}");
        assert!((hdr[channel] - deferred_hdr[channel]).abs() < 1e-4, "static probe reads deferred albedo channel {channel}");
    }
    assert_eq!(hdr[3], 0.0, "si_intensity scales RGB without setting the self-illumination mask");

    // Remove just the reconstructed part from both passes. The GPU must
    // reveal a farther surface or the reversed-depth clear at the sample.
    let mut without_backdrop = scene_at(&scene, 0.0);
    let placed = &mut without_backdrop.instances[instance as usize];
    let mut mesh = without_backdrop.meshes[placed.mesh.0 as usize].clone();
    mesh.desc.parts[part as usize].index_count = 0;
    placed.mesh = MeshId(without_backdrop.meshes.len() as u32);
    without_backdrop.meshes.push(mesh);
    let (without_hdr, without_depth) = render(&without_backdrop, &mut caches);
    eprintln!("{SAMPLE:?} with backdrop omitted: depth {without_depth:.9e}, static HDR {without_hdr:?}");
    assert!((0.0..depth).contains(&without_depth), "the backdrop wins opaque depth");
    assert_ne!(hdr[..3], without_hdr[..3], "the depth-winning backdrop contributes the static RGB");
}
