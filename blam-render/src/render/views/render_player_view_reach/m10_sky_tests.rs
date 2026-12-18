//! m10's falls spray against the sky: the user's report of the spray at the
//! top of the BSP m10_030 falls (`030_river02_01_crest_distant`,
//! `030_river02_01_falls`: `waterfall_impact_spray_large_depth`, alpha
//! blend, depth fade on) cut off along the skyline, the sky's blended
//! clouds drawn over it. The game draws the sky's blended parts first, in
//! their own sort (`REACH_SKY_TRANSPARENTS_STAGE`).

#[cfg(test)]
mod tests {
    use blam_sim::camera::flying_camera::FlyingCamera;
    use blam_sim::visibility::visibility_collection::CameraClusterState;
    use blam_tags::game::GameId;

    use crate::main::main_game::LevelRequest;
    use crate::main::main_game::LoadedLevel;
    use crate::main::main_game::load_level;
    use crate::render::render_instance::DrawableTags;
    use crate::render::render_visibility::instance_sphere;
    use crate::render::render_visibility::visible_level;
    use crate::render::views::render_player_view_reach::REACH_SKY_TRANSPARENTS_STAGE;

    /// The user's view size, halved and a bit (as `falls_tests`).
    const SHOT: [u32; 2] = [1476, 946];
    /// The level's clock for the stills: the effects run to it.
    const TIME: f32 = 3.0;
    /// The top of the falls the user looked up at.
    const FALLS_TOP: [f32; 3] = [208.9, 133.9, 19.5];

    /// The user's two cameras (BSP m10_030, clusters 2 and 5): position,
    /// yaw and pitch (radians, the flying camera's), each facing the falls'
    /// top: the first at (213.89, 113.36, 2.40) toward (208.9, 133.9, 19.5),
    /// the second, closer, at (209.03, 126.45, 15.74) toward its pointer's
    /// sky hit (−1357.95, 4278.29, 3493.79).
    const CAMERAS: [([f32; 3], f32, f32); 2] = [([213.89, 113.36, 2.40], 1.8091, 0.6802), ([209.03, 126.45, 15.74], 1.9317, 0.6648)];

    fn m10() -> Option<std::sync::Arc<LoadedLevel>> {
        let tags = blam_tags::test_kits::game_kit_tags(GameId::HaloReach)?;
        if !tags.join("levels/solo/m10/m10.scenario").is_file() {
            eprintln!("skipping: the Reach kit has no m10");
            return None;
        }
        let request = LevelRequest {
            host: crate::host::test_host(),
            tags_root: tags,
            kit_root: None,
            game: GameId::HaloReach,
            definitions_root: blam_tags::test_kits::definitions_root(),
            scenario: "levels\\solo\\m10\\m10".to_owned(),
            document: None,
            // Sapien's initial selection: the user's "Initial (Sapien)".
            selection: None,
        };
        Some(load_level(request).expect("m10 loads"))
    }

    fn camera(loaded: &LoadedLevel, (position, yaw, pitch): ([f32; 3], f32, f32)) -> FlyingCamera {
        let mut camera = loaded.start_camera();
        (camera.position.x, camera.position.y, camera.position.z) = (position[0], position[1], position[2]);
        camera.yaw = yaw;
        camera.pitch = pitch;
        camera.fov_y = blam_sim::render::render_cameras::game_vertical_fov(
            GameId::HaloReach,
            blam_sim::render::render_cameras::default_horizontal_fov_degrees(GameId::HaloReach),
            SHOT[0] as f32 / SHOT[1] as f32,
        );
        camera
    }

    /// The started effects at the falls' top (centres within 10 wu of it):
    /// the crest's and the falls' effect scenery.
    fn falls_effects(loaded: &LoadedLevel) -> Vec<u32> {
        let reach = loaded.scene.reach.as_ref().expect("a Reach part");
        let scene = &loaded.scene.scene;
        reach
            .effect_instances
            .iter()
            .copied()
            .filter(|&i| instance_sphere(scene, i).is_some_and(|s| (0..3).map(|k| (s.center[k] - FALLS_TOP[k]).powi(2)).sum::<f32>() < 100.0))
            .collect()
    }

    /// From both of the user's cameras the frame draws the sky's blended
    /// parts in their own stage, before the sorted transparents that draw
    /// the falls' spray, so no cloud is drawn over the spray. The control:
    /// the sky's sort point (its origin) lies nearer in the shared sort
    /// than the spray, behind the camera, which drew the clouds last in it.
    #[test]
    fn m10_falls_spray_draws_after_the_sky_transparents() {
        use crate::render::render::LevelMoment;
        use crate::render::render::advance_level;
        use crate::render::render::plan_frame;
        use crate::render::render_debug_structure::DebugColour;
        use crate::render::render_sort::SortKey;
        use crate::render::render_stages::TargetFormats;
        use blam_tags::math::matrix_math::transform_point;
        let Some(loaded) = m10() else { return };
        let scene = &loaded.scene.scene;
        let reach = loaded.scene.reach.as_ref().expect("a Reach part");
        let falls = falls_effects(&loaded);
        println!("falls effects: {:?}", falls.iter().map(|&i| (i, instance_sphere(scene, i))).collect::<Vec<_>>());
        assert!(!falls.is_empty(), "m10 starts the falls' effects at the top of the falls");
        for spec in CAMERAS {
            let camera = camera(&loaded, spec);
            let mut state = CameraClusterState::default();
            let visible = visible_level(&loaded.level, &loaded.scene, &camera, SHOT, false, &mut state);
            reach.set_frame_visible(&visible.visible);
            advance_level(&loaded.scene, &camera, SHOT, LevelMoment::still(TIME));
            let frame = loaded.scene.frame(DebugColour::Game);
            let view = camera.view(SHOT);
            let plan = plan_frame(&frame, scene, &visible.visible, &view, &TargetFormats::scene(&frame));
            let at = |name: &str| frame.stages.iter().position(|s| s.name == name).unwrap_or_else(|| panic!("{name}"));
            let (sky_stage, sorted_stage) = (at(REACH_SKY_TRANSPARENTS_STAGE), at("transparents"));
            assert!(sky_stage < sorted_stage, "the sky's sort draws first");
            let is_sky = |i: u32| scene.instances[i as usize].tags.intersects(DrawableTags::SKY);
            let sky = &plan.stages[sky_stage].batches;
            let sorted = &plan.stages[sorted_stage].batches;
            let spray: Vec<_> = sorted.iter().filter(|b| falls.contains(&b.instance)).collect();
            println!(
                "camera {:?} (cluster {:?}): sky sort {} batches, sorted transparents {} ({} of the sky), falls spray {}",
                spec.0,
                visible.start,
                sky.len(),
                sorted.len(),
                sorted.iter().filter(|b| is_sky(b.instance)).count(),
                spray.len()
            );
            assert!(!sky.is_empty() && sky.iter().all(|b| is_sky(b.instance)), "the sky's stage draws the sky's blended parts, and only them");
            assert!(sorted.iter().all(|b| !is_sky(b.instance)), "no sky part is left in the sorted transparents");
            assert!(!spray.is_empty(), "the falls' spray draws in the sorted transparents");
            // The control (the cause): one shared sort ranks a sky part
            // by its placed origin, which lies behind this camera, so its
            // key is the nearest and its clouds drew after the spray.
            let instance = &scene.instances[sky[0].instance as usize];
            let part = &scene.meshes[sky[0].mesh.0 as usize].desc.parts[sky[0].part as usize];
            let sky_point = part.sort.map_or([instance.transform[9], instance.transform[10], instance.transform[11]], |s| transform_point(&instance.transform, s.position));
            let layer = crate::render_methods::render_method_submit::SortLayer::NORMAL;
            let sky_key = SortKey::new(&view, layer, sky_point, 0.0).z_sort;
            let spray_key = SortKey::new(&view, layer, instance_sphere(scene, spray[0].instance).expect("a sphere").center, 0.0).z_sort;
            println!("  shared-sort keys (larger draws later): sky {sky_key} at {sky_point:?}, spray {spray_key}");
        }
    }

    /// The picture: from the closer camera, the spray's pixels over the sky.
    /// Three stills at the level's time 3: everything; without the falls'
    /// effects; and without them and the sky (the sky's pixels are where
    /// the last two differ). The spray must change a good share of the sky
    /// pixels above the falls' lip, as it does over the rock below it.
    #[cfg(target_os = "macos")]
    #[test]
    fn m10_falls_spray_shows_over_the_sky() {
        use crate::cache::ResourceCaches;
        use crate::cache::cache_budget::Budget;
        let Some(loaded) = m10() else { return };
        let Some(gpu) = crate::harness::device::gpu_for("m10_falls_spray_shows_over_the_sky") else { return };
        let mut caches = ResourceCaches::new(gpu, Budget { limit_bytes: u64::MAX });
        let reach = loaded.scene.reach.as_ref().expect("a Reach part");
        let falls = falls_effects(&loaded);
        let sky: Vec<u32> = reach.skies.iter().flat_map(|(_, range)| range.clone()).collect();
        for spec in CAMERAS {
            let camera = camera(&loaded, spec);
            let _ = shoot(&loaded, gpu, &mut caches, &camera, &[]);
            let all = shoot(&loaded, gpu, &mut caches, &camera, &[]);
            let again = shoot(&loaded, gpu, &mut caches, &camera, &[]);
            let bare = shoot(&loaded, gpu, &mut caches, &camera, &falls);
            let hidden: Vec<u32> = falls.iter().chain(&sky).copied().collect();
            let no_sky = shoot(&loaded, gpu, &mut caches, &camera, &hidden);
            let differs = |a: &[u8; 4], b: &[u8; 4]| (0..3).map(|c| u32::from(a[c].abs_diff(b[c]))).sum::<u32>() > 24;
            let (mut sky_px, mut spray_over_sky, mut spray_elsewhere, mut control) = (0usize, 0usize, 0usize, 0usize);
            for (((a, b), n), r) in all.as_chunks::<4>().0.iter().zip(bare.as_chunks::<4>().0).zip(no_sky.as_chunks::<4>().0).zip(again.as_chunks::<4>().0) {
                if differs(a, r) {
                    control += 1;
                }
                let over_sky = differs(b, n);
                sky_px += usize::from(over_sky);
                if differs(a, b) {
                    *if over_sky { &mut spray_over_sky } else { &mut spray_elsewhere } += 1;
                }
            }
            println!("camera {:?}: sky {sky_px} px; the spray changes {spray_over_sky} over the sky, {spray_elsewhere} elsewhere; the same picture twice {control} px", spec.0);
            assert!(control <= 4, "one picture drawn twice must agree ({control} px)");
            assert!(spray_elsewhere > 1000, "control: the spray shows over the rock ({spray_elsewhere} px)");
            assert!(sky_px > 10_000, "the sky shows above the falls ({sky_px} px)");
            assert!(spray_over_sky > 2000, "the spray shows over the sky ({spray_over_sky} px of {sky_px})");
        }
    }

    /// The camera's LDR picture at [`TIME`], every visible instance drawn
    /// but `hidden`.
    #[cfg(target_os = "macos")]
    fn shoot(loaded: &LoadedLevel, gpu: &crate::rasterizer::Gpu, caches: &mut crate::cache::ResourceCaches, camera: &FlyingCamera, hidden: &[u32]) -> Vec<u8> {
        use crate::rasterizer::rasterizer_readback::read_back_rgba8;
        use crate::rasterizer::rasterizer_render_targets::SceneTargets;
        use crate::render::render::LevelMoment;
        use crate::render::render::advance_level;
        use crate::render::render::draw_until_ready;
        use crate::render::render::scene_at;
        use crate::render::render_debug_structure::DebugColour;
        use crate::render::render_layer_filter::LevelLayers;
        use crate::render::render_layer_filter::layered_frame;
        let mut state = CameraClusterState::default();
        let mut visible = visible_level(&loaded.level, &loaded.scene, camera, SHOT, false, &mut state);
        visible.visible.instances.retain(|(i, _)| !hidden.contains(i));
        if let Some(reach) = &loaded.scene.reach {
            reach.set_frame_visible(&visible.visible);
        }
        advance_level(&loaded.scene, camera, SHOT, LevelMoment::still(TIME));
        let timed = scene_at(&loaded.scene.scene, TIME);
        let frame = layered_frame(&loaded.scene, DebugColour::Game, LevelLayers::ALL_ON);
        let targets = SceneTargets::new(gpu, SHOT);
        let stats = draw_until_ready(gpu, &frame, &timed, &visible.visible, caches, &camera.view(SHOT), &targets);
        assert_eq!(stats.draws_waiting, 0, "the frame drew whole");
        read_back_rgba8(gpu, &targets.ldr)
    }
}
