//! Zanzibar E. Identify the writer under the beach water before postprocessing.

use super::*;
use blam_sim::render_methods::render_method_types::Gen3Value;
use crate::rasterizer::rasterizer_readback::read_back_depth;
use crate::rasterizer::rasterizer_shader_definitions::StageSource;
use crate::rasterizer::rasterizer_states::BlendKey;
use crate::render::render::{PlannedBatch, stage_view};
use crate::render::views::render_player_view_halo4::REACH_SKY_TRANSPARENTS_STAGE;
use crate::render_methods::render_method_submit::MemberValue;

const EXTENT: [u32; 2] = [1230, 784];
const ROWS: [u32; 4] = [125, 126, 127, 175];
const TRANSFORMS: &str = "ps_material_shader_transforms";
type Samples = [[f32; 4]; ROWS.len()];

fn sample_indices() -> [usize; 4] {
    ROWS.map(|y| ((EXTENT[1] - 1 - y) * EXTENT[0] + 404) as usize)
}

fn ocean_transforms(stage: &StageDesc, draw: &DrawContext<'_>) -> (Vec<[f32; 4]>, [usize; 2]) {
    let part = &draw.scene.meshes[draw.mesh.0 as usize].desc.parts[draw.part as usize];
    let material = draw.scene.materials[part.material.0 as usize].passes.as_ref();
    let fragment = material.stage(draw.pass.fragment.unwrap()).unwrap();
    let StageSource::Glsl { source, .. } = fragment.source else { panic!("expected translated ocean shader") };
    // ca_zan_water_ocean_calm uses srf_special_sky_ocean_calm.fx:127–131.
    let indices = ["normal_map", "normal1_map"].map(|wave| {
        let prefix = format!("g_{wave}_transform = {TRANSFORMS}[");
        source.lines().find_map(|line| line.trim().strip_prefix(&prefix)?.strip_suffix("];")?.parse().ok())
            .unwrap_or_else(|| panic!("missing {prefix}"))
    });
    let m = draw.pass.interface.as_ref().unwrap().block.as_ref().unwrap().members.iter().find(|m| m.name == TRANSFORMS).unwrap();
    let bytes = stage.draw_block(material, draw, &[]);
    let values = (0..m.count).map(|row| {
        let at = (m.offset + m.stride * row) as usize;
        std::array::from_fn(|i| f32::from_le_bytes(bytes[at + 4*i..at + 4*i + 4].try_into().unwrap()))
    }).collect();
    (values, indices)
}

/// Keep each original instance, material and part index. An omitted batch
/// contributes zero indices. Only the sky stage and the first world draw are
/// replayed this way; all their opaque inputs are unchanged.
fn isolate(scene: &mut Scene, batches: &[PlannedBatch], select: impl Fn(usize) -> bool) {
    for (i, batch) in batches.iter().enumerate() {
        assert_eq!(batch.count, 1, "isolate one transparent draw per batch");
        if select(i) { continue; }
        let instance = &mut scene.instances[batch.instance as usize];
        if instance.mesh == batch.mesh {
            let copy = scene.meshes[instance.mesh.0 as usize].clone();
            instance.mesh = MeshId(scene.meshes.len() as u32);
            scene.meshes.push(copy);
        }
        scene.meshes[instance.mesh.0 as usize].desc.parts[batch.part as usize].index_count = 0;
    }
}

#[test]
#[ignore = "read-only H2AMP kit and GPU: replay individual Zanzibar sky draws at two times"]
fn zanzibar_beach_edge_separates_ocean_sheet_and_puddle() {
    let game = GameId::Halo2Amp;
    let gpu = crate::harness::device::gpu_for("zanzibar_beach_edge_separates_ocean_sheet_and_puddle").expect("windowless GPU");
    let loaded = load_level(LevelRequest {
        host: crate::host::test_host(), tags_root: kit_tags(game), kit_root: None, game,
        definitions_root: blam_tags::test_kits::definitions_root(),
        scenario: r"levels\sway\ca_zanzibar\ca_zanzibar".to_owned(), document: None, selection: None,
    }).expect("Zanzibar");
    let mut camera = loaded.start_camera();
    camera.position = blam_sim::structures::cluster_partitions::engine_point([-28.15, -0.21, 19.14]);
    (camera.yaw, camera.pitch) = (2.392, -0.767);
    camera.fov_y = game_vertical_fov(game, default_horizontal_fov_degrees(game), EXTENT[0] as f32 / EXTENT[1] as f32);
    let view = camera.view(EXTENT);
    let visible = visible_level_layered(&loaded.level, &loaded.scene, &camera, EXTENT, false, &mut Default::default(), LevelLayers::ALL_ON);
    let targets = SceneTargets::new(gpu, EXTENT);
    let mut caches = ResourceCaches::new(gpu, Budget { limit_bytes: u64::MAX });
    let at = sample_indices();
    let mut initial: Option<(Vec<[f32; 4]>, Samples)> = None;
    for time in [0.0, 5.0] {
        advance_level(&loaded.scene, &camera, EXTENT, LevelMoment::still(time));
        let scene = scene_at(&loaded.scene.scene, time);
        let mut frame = layered_frame(&loaded.scene, DebugColour::Game, LevelLayers::ALL_ON);
        let stage = |name| frame.stages.iter().position(|s| s.name == name).unwrap();
        let sky = stage(REACH_SKY_TRANSPARENTS_STAGE);
        let world = stage("transparents");
        frame.stages.truncate(world + 1);
        assert!(sky < world && frame.stages[sky].depth_read_only && frame.stages[world].depth_read_only);
        let plan = plan_frame(&frame, &scene, &visible.visible, &view, &TargetFormats::scene(&frame));
        let batches = &plan.stages[sky].batches;
        let wet = &plan.stages[world].batches;
        let puddle = &wet[0];
        assert_eq!(loaded.scene.origins[puddle.instance as usize], InstanceOrigin::Instance { bsp: 0, index: 316 });
        let find = |start, count| batches.iter().position(|batch| {
            let part = &scene.meshes[batch.mesh.0 as usize].desc.parts[batch.part as usize];
            (part.index_start, part.index_count) == (start, count)
        }).expect("sky draw range");
        let ocean = find(7656, 783);
        let sheet = find(8505, 1446);
        assert!(ocean < sheet);
        let place = &batches[ocean];
        let (transforms, waves) = ocean_transforms(&frame.stages[sky], &DrawContext {
            scene: &scene, view: stage_view(&frame.stages[sky], &view, &visible.visible).0,
            stage: REACH_SKY_TRANSPARENTS_STAGE, instance: place.instance, instances: &[place.instance],
            mesh: place.mesh, part: place.part, pass: &place.pass,
        });
        eprintln!("E {time}s, x=404 rows {ROWS:?}, ocean {ocean} sheet {sheet}, waves {:?}", waves.map(|i| transforms[i]));
        let mut draw = |name: &str, frame: &FrameDesc, scene: &Scene| {
            let stats = draw_until_ready(gpu, frame, scene, &visible.visible, &mut caches, &view, &targets);
            assert!(stats.draws > 0 && stats.draws_waiting == 0 && stats.pipelines_failed == 0 && stats.missing_textures == 0 && stats.errors.is_empty(), "{stats:?}");
            let rgba = read_back_rgba16f(gpu, &targets.hdr);
            let pixels = at.map(|p| std::array::from_fn::<_, 4, _>(|i| half_to_f32(rgba[p*4 + i])));
            eprintln!("  {name}: {pixels:?}");
            pixels
        };
        let mut prefix = frame.clone();
        prefix.stages.truncate(sky);
        let before = draw("before sky", &prefix, &scene);
        let depth = read_back_depth(gpu, &targets.depth);
        eprintln!("  world depth {:?}", at.map(|p| depth[p]));
        prefix.stages.push(frame.stages[sky].clone());
        let mut base = scene_at(&scene, time);
        isolate(&mut base, batches, |i| i < ocean);
        let under = draw("before ocean", &prefix, &base);
        let mut water = scene_at(&scene, time);
        isolate(&mut water, batches, |i| i <= ocean);
        let ocean_hdr = draw("through ocean", &prefix, &water);
        let mut fog = scene_at(&scene, time);
        isolate(&mut fog, batches, |i| i <= sheet);
        let through_sheet = draw("through sheet", &prefix, &fog);
        let after_sky = draw("after sky", &prefix, &scene);
        let mut bare = frame.clone();
        bare.stages.truncate(world);
        let destination = draw("before puddle", &bare, &scene);
        let mut beach = scene_at(&scene, time);
        isolate(&mut beach, wet, |i| i == 0);
        let blended = draw("through puddle", &frame, &beach);
        let after_depth = read_back_depth(gpu, &targets.depth);
        assert_eq!(at.map(|p| depth[p]), at.map(|p| after_depth[p]));
        assert_eq!(before[..3], under[..3]);
        assert_eq!(under[1], under[2], "the color step has not yet appeared");
        assert_ne!(ocean_hdr[1], ocean_hdr[2], "the ocean shades adjacent rows differently");
        assert_eq!(through_sheet, after_sky);
        assert_eq!(after_sky, destination);
        assert_eq!(destination[..3], blended[..3], "no change at uncovered and zero-opacity rows");
        assert_ne!(destination[3], blended[3], "the interior puddle sample blends");

        // Read the unblended source of each draw with the actual depth test.
        // A negative alpha is the clear value left by a clipped fragment.
        for (name, part, index, draws, stage) in [
            ("ocean", place, ocean, batches, sky),
            ("sheet", &batches[sheet], sheet, batches, sky),
            ("puddle", puddle, 0, wet, world),
        ] {
            let mut isolated = scene_at(&scene, time);
            isolate(&mut isolated, draws, |i| i == index);
            let mut single = frame.clone();
            single.stages.truncate(stage + 1);
            let last = &mut single.stages[stage];
            let mut state = part.key.state.clone();
            eprintln!("  {name} {}:{} blend {:?} depth {:?}", part.instance, part.part, state.blend[0].state(), state.depth_compare);
            state.blend = [BlendKey::NONE; 4];
            state.write_mask[0] = wgpu::ColorWrites::ALL.bits() as u8;
            last.state_override = Some(state);
            last.clear = Some(ClearValues { color: Some([0.0, 0.0, 0.0, -1.0]), ..Default::default() });
            let source = draw(name, &single, &isolated);
            if stage == world {
                assert_eq!((source[0][3], source[1][3], source[2][3]), (-1.0, 0.0, 0.0));
                assert!(source[3][3] > 0.0);
            } else if index == ocean {
                assert!(source[..3].iter().all(|p| p[3] >= 0.0));
                assert_eq!(source, ocean_hdr, "the sky ocean replaces the destination");
                if let Some((rows, first)) = &initial {
                    let mut frozen = transforms.clone();
                    for i in waves { frozen[i] = rows[i]; }
                    assert_ne!(frozen, transforms, "wave transforms animate");
                    single.stages[stage].kind = StageKind::DrawWith {
                        constants: Arc::from([(TRANSFORMS, MemberValue::Value(Gen3Value::FloatArray(frozen)))]),
                        textures: Arc::default(),
                    };
                    let locked = draw("ocean with initial wave transforms", &single, &isolated);
                    assert_ne!(source[2], first[2], "the wave moves across the edge");
                    assert_eq!(locked, *first, "freezing only the wave normals reproduces the initial ocean");
                } else {
                    initial = Some((transforms.clone(), source));
                }
            }
        }
    }
}
