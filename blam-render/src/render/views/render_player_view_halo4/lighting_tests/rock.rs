//! The Zanzibar cliff behind the man cannon. The grass layer of the
//! rockwall material samples a dynamic reflection at full gloss.

use super::*;
use crate::render::render_objects_halo4::H4DynamicCubemaps;
use crate::render_methods::render_method_submit::VertexKind;
use crate::render_methods::render_method_submit_halo4::OWN_REFLECTION;

const ZANZIBAR: &str = r"levels\sway\ca_zanzibar\ca_zanzibar";
const BSP_CUBE: &str = r"levels\sway\ca_zanzibar\bitmaps\ca_zanzibar_skybox_cube_new";
const WALL: InstanceOrigin = InstanceOrigin::Instance { bsp: 0, index: 28 };

fn reflection<T>(own: bool, run: impl FnOnce() -> T) -> T {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) { OWN_REFLECTION.with(|v| v.set(self.0)); }
    }
    let _reset = Reset(OWN_REFLECTION.with(|v| v.replace(own)));
    run()
}

/// The stock H4-family levels have only single-image BSP bitmaps. Author a
/// second record in memory, reversing the registration order. This exercises
/// composition and the edit path; the GPU test below uses the on-disk cube.
#[test]
fn a_cluster_uses_its_first_cube_while_moving_objects_choose_by_reference_point() {
    use crate::render::render_instance::{DrawableTags, PickId};
    use crate::render::render_objects_halo4::H4ReflectionEdits;
    use crate::render::render_picking_placements::{PlacementIndex, level_object_placements};
    use crate::render::render_scene_patch::{PatchKind, PlacedChange, patch_level_with_reflections};
    use crate::render::views::render_player_view::LevelSource;
    use crate::render::views::render_player_view_halo4::{H4LevelHost, build_halo4_level_scene};
    use blam_sim::cubemaps::cubemap_reach::{cubemap_position_checksum, registration_point};
    use blam_sim::scenario::scenario_zone_state::level_load;
    use blam_sim::structures::cluster_partitions::engine_point;
    use blam_sim::tag_files::{BackendTags, tag_loader::TagLoader};
    use blam_tags::{TagFieldData, TagFile, math::Point2d, tag_file_backends::TagSource};

    struct WithCube(crate::host::Host, Arc<TagFile>);
    impl H4LevelHost for WithCube {
        fn level_tags(&self, source: &LevelSource) -> BackendTags {
            source.tags().with_shared_document("bitmap", BSP_CUBE, Arc::clone(&self.1))
        }
        fn loader(&self, source: &TagSource) -> TagLoader {
            crate::host::loader(&self.0, source)
        }
        fn bitmap_loads(&self, source: &TagSource, path: &str) -> bool {
            self.0.read_tag(source, path, "bitmap", *b"bitm").is_ok()
        }
    }
    let game = GameId::Halo2Amp;
    let Some(tags) = blam_tags::test_kits::game_kit_tags(game) else { return };
    let mut loaded = Arc::into_inner(load_level(LevelRequest {
        host: crate::host::test_host(), tags_root: tags, kit_root: None, game, definitions_root: blam_tags::test_kits::definitions_root(),
        scenario: ZANZIBAR.to_owned(), document: None, selection: None,
    }).unwrap()).unwrap();
    let original = loaded.scene.halo4.as_ref().unwrap();
    assert!(loaded.level.scenario.cubemaps.is_empty());
    let mut targets = Vec::new();
    for (index, object) in original.objects.objects.iter().enumerate() {
        if object.cluster != Some((0, 5)) || object.parent.is_some() || object.placement == u32::MAX { continue; }
        let pick = PickId::object(index as u32);
        if !loaded.scene.scene.instances.iter().any(|i| i.pick == pick && i.tags.intersects(DrawableTags::OBJECT)) { continue; }
        let center = object.sphere.center;
        if targets.iter().all(|&(_, _, p): &(_, _, [f32; 3])| (0..3).any(|i| (center[i] - p[i]).abs() > 1.0)) {
            targets.push((pick, object.placement, center));
        }
        if targets.len() == 3 { break; }
    }
    let [(a, placement, first), (b, _, second), (c, _, third)] = targets[..] else { panic!("three placed objects in the beach cluster") };
    let tags = loaded.source.tags();
    let mut scenario = tags.read_tag("scenario", ZANZIBAR).unwrap();
    let mut bitmap = tags.read_tag("bitmap", BSP_CUBE).unwrap();
    bitmap.root_mut().field_mut("bitmaps").unwrap().as_block_mut().unwrap().duplicate_element(0).unwrap();
    for (image, center) in [(1, first), (0, second)] {
        let point = engine_point(center);
        let index = scenario.root_mut().field_mut("cubemaps").unwrap().as_block_mut().unwrap().add_element();
        scenario.root_mut().field_path_mut(&format!("cubemaps[{index}]/cubemap position")).unwrap().set(TagFieldData::RealPoint3d(point)).unwrap();
        let (x, y) = registration_point(cubemap_position_checksum(point));
        bitmap.root_mut().field_path_mut(&format!("bitmaps[{image}]/registration point")).unwrap().set(TagFieldData::Point2d(Point2d { x, y })).unwrap();
    }
    scenario.root_mut().field_path_mut("cubemaps[0]/reference points").unwrap().as_block_mut().unwrap().add_element();
    scenario.root_mut().field_path_mut("cubemaps[0]/reference points[0]/reference point").unwrap().set(TagFieldData::RealPoint3d(engine_point(third))).unwrap();
    let host = WithCube(loaded.source.host.clone(), Arc::new(bitmap));
    let provider = host.level_tags(&loaded.source).with_document("scenario", ZANZIBAR, scenario);
    loaded.level = level_load(&provider, ZANZIBAR, None, &Default::default()).unwrap();
    assert_eq!(loaded.level.scenario.cubemaps[0].reference_points, [engine_point(third)]);
    loaded.scene = Arc::new(build_halo4_level_scene(&loaded.level, &loaded.source, &host));
    let scene = &loaded.scene;
    let lighting = &scene.halo4.as_ref().unwrap().lighting;
    for (origin, image) in [(InstanceOrigin::Cluster { bsp: 0, cluster: 5 }, 1), (WALL, 0)] {
        let i = scene.origins.iter().position(|&o| o == origin).unwrap();
        assert_eq!(scene.scene.instances[i].cubemap, Some(image));
        let key = &lighting.reflections[i].as_ref().unwrap().key;
        assert_eq!((key.tag.as_ref(), key.image), (BSP_CUBE, u32::from(image)));
    }
    let (maps, warnings) = H4DynamicCubemaps::load(&loaded.level, &loaded.source, &provider);
    assert!(warnings.is_empty(), "{warnings:?}");
    let check = |scene: &Scene, pick, expected| {
        let mut found = 0;
        for i in scene.instances.iter().filter(|i| i.pick == pick && i.tags.intersects(DrawableTags::OBJECT)) {
            assert_eq!(i.cluster, Some((0, 5)));
            assert_eq!(i.cubemap, Some(expected));
            assert_eq!(maps.texture(Some(i)).unwrap().key.image, u32::from(expected));
            found += 1;
        }
        assert!(found > 0, "{pick:?}");
    };
    check(&scene.scene, a, 1);
    check(&scene.scene, b, 0);
    check(&scene.scene, c, 1);
    let index = PlacementIndex::build(&loaded.level, scene);
    let by_placement = level_object_placements(&loaded.level, scene);
    let move_to = |target: [f32; 3], previous: Option<&H4ReflectionEdits>| {
        let mut document = loaded.level.scenario.placements[placement as usize].clone();
        let origin = document.position.to_array();
        document.position = engine_point(std::array::from_fn(|i| origin[i] + (target[i] - first[i])));
        let change = PlacedChange { placement, document, kind: PatchKind::Transform };
        patch_level_with_reflections(&loaded, &index, &by_placement, &[change], &[], None, previous).unwrap()
    };
    let moved = move_to(second, None);
    check(&moved.scene, a, 0);
    let moved_again = move_to(third, Some(&moved.reflections));
    check(&moved_again.scene, a, 1);
    check(&moved_again.scene, b, 0);
    let unchanged = move_to(third, Some(&moved_again.reflections));
    check(&unchanged.scene, a, 1);
    let outside = move_to([1.0e5; 3], Some(&unchanged.reflections));
    check(&outside.scene, a, 1);
    eprintln!("Zanzibar in-memory cube: cluster 5 image 1, wall image 0, objects {a:?}/{b:?}/{c:?} images 1/0/1, move 1→0→1, repeat and no leaf retained 1");
}

#[test]
fn zanzibar_rockwall_takes_the_bsp_reflection_in_both_views() {
    let game = GameId::Halo2Amp;
    let Some(tags) = blam_tags::test_kits::game_kit_tags(game) else { return };
    let Some(gpu) = crate::harness::device::gpu_for("zanzibar_rockwall_takes_the_bsp_reflection_in_both_views") else { return };
    let loaded = load_level(LevelRequest {
        host: crate::host::test_host(), tags_root: tags, kit_root: None, game,
        definitions_root: blam_tags::test_kits::definitions_root(), scenario: ZANZIBAR.to_owned(), document: None, selection: None,
    }).expect("Zanzibar");
    let id = loaded.scene.origins.iter().position(|&o| o == WALL).unwrap() as u32;
    assert_eq!(loaded.level.scenario.bsps[0].cubemap_bitmaps.as_ref().unwrap().path, BSP_CUBE);
    assert_eq!(loaded.level.bsps[0].structure.instances[28].cubemap_index, Some(0));
    assert_eq!(loaded.scene.scene.instances[id as usize].cubemap, Some(0));
    // The BSP image must be a cube. Replacing image zero with a readable
    // 2D tag in memory must preserve the material's binding instead.
    let tags = loaded.source.tags();
    let flat = tags.read_tag("bitmap", r"levels\sway\ca_zanzibar\bitmaps\ca_zan_grass_diff").unwrap();
    let (invalid, warnings) = H4DynamicCubemaps::load(&loaded.level, &loaded.source, &tags.with_document("bitmap", BSP_CUBE, flat));
    assert!(warnings.is_empty(), "{warnings:?}");
    assert!(invalid.structure(0, Some(0)).is_none());
    // An image can be tagged as a cube and still be unusable: the
    // dimensions may require more bytes than the bitmap contains, or
    // describe rectangular faces that cannot have a cube view.
    for (width, height) in [(16384, 16384), (16, 32)] {
        let tags = loaded.source.tags();
        let mut broken = tags.read_tag("bitmap", BSP_CUBE).unwrap();
        for (field, value) in [("width", width), ("height", height)] {
            broken.root_mut().field_path_mut(&format!("bitmaps[0]/{field}")).unwrap().set(blam_tags::TagFieldData::ShortInteger(value)).unwrap();
        }
        let bitmap = blam_tags::bitmap::Bitmap::new(&broken).unwrap();
        let image = bitmap.image(0).unwrap();
        assert!(image.is_cube());
        assert_eq!(image.pixel_bytes().is_err(), width == height);
        let (invalid, warnings) = H4DynamicCubemaps::load(&loaded.level, &loaded.source, &tags.with_document("bitmap", BSP_CUBE, broken));
        assert!(invalid.structure(0, Some(0)).is_none(), "invalid cube {width}×{height}");
        assert!(warnings.iter().any(|w| w.contains(BSP_CUBE) && w.contains("image 0")), "{warnings:?}");
    }
    let mut caches = ResourceCaches::new(gpu, Budget::UNLIMITED);
    for (size, eye, yaw, pitch, [x, y], compare_patch) in [
        ([1230, 784], [-16.56, -20.51, 1.74], 0.1413, -0.146, [555, 425], false),
        ([1618, 1022], [-18.80, -21.83, 1.84], 0.2, -0.116, [630, 540], false),
        ([1618, 1022], [-18.80, -21.83, 1.84], 0.2451, -0.1028, [680, 555], true),
    ] {
        let mut camera = loaded.start_camera();
        camera.position = blam_sim::structures::cluster_partitions::engine_point(eye);
        (camera.yaw, camera.pitch) = (yaw, pitch);
        camera.fov_y = game_vertical_fov(game, default_horizontal_fov_degrees(game), size[0] as f32 / size[1] as f32);
        let view = camera.view(size);
        let visible = visible_level_layered(&loaded.level, &loaded.scene, &camera, size, false, &mut Default::default(), LevelLayers::ALL_ON);
        advance_level(&loaded.scene, &camera, size, LevelMoment::still(0.0));
        let scene = scene_at(&loaded.scene.scene, 0.0);
        let full = layered_frame(&loaded.scene, DebugColour::Game, LevelLayers::ALL_ON);
        let mut frame = full.clone();
        frame.stages.truncate(frame.stages.iter().position(|s| s.name == STATIC).unwrap() + 1);
        let ndc = [(x as f32 + 0.5) * 2.0 / size[0] as f32 - 1.0, 1.0 - (y as f32 + 0.5) * 2.0 / size[1] as f32];
        let (origin, direction) = camera_ray(&camera, size, ndc);
        let hit = pick_in(&loaded.scene, &scene, &visible.instance_indices(), origin, direction).unwrap();
        assert_eq!((hit.origin, hit.part), (WALL, 0));
        let instance = &scene.instances[id as usize];
        let part = &scene.meshes[instance.mesh.0 as usize].desc.parts[0];
        let material = &scene.materials[part.material.0 as usize].passes;
        let pass = material.pass(STATIC_LIGHTING, VertexKind::Rigid).unwrap();
        let mut bindings: Vec<_> = pass.interface.as_ref().unwrap().textures.iter().collect();
        bindings.sort_by_key(|b| b.binding);
        let slot = bindings.iter().position(|b| b.name == "reflection_mapTexture" && b.kind == TextureKind::Cube).unwrap();
        let draw = DrawContext { scene: &scene, view: &view, stage: STATIC, instance: id, instances: &[id], mesh: instance.mesh, part: 0, pass: &pass };
        let textures = |own| reflection(own, || material.draw_textures(STATIC_LIGHTING, &draw));
        let (before, after) = (textures(true), textures(false));
        assert_eq!(before.len(), after.len());
        let changed: Vec<_> = before.iter().zip(&after).enumerate().filter_map(|(i, (a, b))| {
            assert_eq!(a.sampler, b.sampler);
            (a.key != b.key).then_some(i)
        }).collect();
        let (local, selected) = (&before[slot], &after[slot]);
        assert!(local.source.describe().unwrap().ends_with("default_cube #0"));
        assert_eq!(selected.sampler, local.sampler);
        let targets = SceneTargets::new(gpu, size);
        let at = ((size[1] - 1 - y) * size[0] + x) as usize;
        let mut sample = |own| reflection(own, || {
            let stats = draw_until_ready(gpu, &frame, &scene, &visible.visible, &mut caches, &view, &targets);
            assert!(stats.draws > 0 && stats.draws_waiting == 0 && stats.pipelines_failed == 0 && stats.missing_textures == 0 && stats.errors.is_empty(), "{stats:?}");
            let hdr = read_back_rgba16f(gpu, &targets.hdr);
            let depth = crate::rasterizer::rasterizer_readback::read_back_depth(gpu, &targets.depth);
            (hdr.as_chunks::<4>().0[at].map(half_to_f32), depth[at])
        });
        let original = sample(true);
        let actual = sample(false);
        eprintln!("{eye:?} ({x},{y}) static HDR: material {:?}, selected {:?} image {} {:?}, depth {}", original.0, selected.key.tag, selected.key.image, actual.0, actual.1);
        assert_eq!(selected.key.tag.as_ref(), BSP_CUBE);
        assert_eq!(selected.key.image, 0);
        assert_eq!(changed, [slot], "only the reflection sampler changes texture");
        assert_eq!(actual.1, original.1);
        assert_eq!(sample(true), original, "restoring the local map restores the frame sample");
        assert!(actual.0[0] < original.0[0] && actual.0[1] < original.0[1] && actual.0[2] < original.0[2]);
        if compare_patch {
            // The supplied Sapien view, registered on the surrounding rock
            // faces and wall. Its moss has warm glints, so compare each
            // channel's median over the top, not the hue of a single glint.
            let reference = [112u8, 109, 60];
            let targets = SceneTargets::for_frame(gpu, size, &full);
            let mut patch = |own| reflection(own, || {
                let stats = draw_until_ready(gpu, &full, &scene, &visible.visible, &mut caches, &view, &targets);
                assert!(stats.draws > 0 && stats.draws_waiting == 0 && stats.pipelines_failed == 0 && stats.missing_textures == 0 && stats.errors.is_empty(), "{stats:?}");
                let rgba = read_back_rgba8(gpu, &targets.ldr);
                std::array::from_fn::<_, 3, _>(|channel| {
                    let mut values = Vec::new();
                    for py in 545..566 {
                        for px in 647..725 {
                            let p = ((size[1] - 1 - py) * size[0] + px) as usize;
                            values.push(rgba[p * 4 + channel]);
                        }
                    }
                    let mid = values.len() / 2;
                    *values.select_nth_unstable(mid).1
                })
            });
            let (own, bsp) = (patch(true), patch(false));
            eprintln!("Zanzibar 78x21 moss patch: material {own:?}, BSP {bsp:?}, Sapien {reference:?}");
            for i in 0..3 {
                assert!(bsp[i].abs_diff(reference[i]) < own[i].abs_diff(reference[i]), "channel {i}");
            }
        }
    }
}
