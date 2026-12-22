//! The level's kit tests, moved from Baboon's `next::level::{debug_frame,
//! frame_perf}`: a level loaded from an editing kit (`BLAM_TEST_*`) and
//! drawn through the engine's own path (`visible_level`, the scene's game
//! frame, the executor). Each skips without its kit; the GPU ones skip
//! without an adapter. The level shot and the start stills, which draw the
//! host's editor overlays, stay in the host.
//!
//! The child modules `use super::*`: what the debug frame had in scope.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use blam_sim::camera::flying_camera::{FLYING_CAMERA_FOV_Y, FlyingCamera};
use blam_sim::physics::collisions::LeafLocator;
use blam_sim::structures::cluster_partitions::engine_point;
use blam_sim::visibility::visibility_collection::CameraClusterState;
use blam_tags::game::GameId;
#[cfg(target_os = "macos")]
use blam_tags::math::RealPoint3d;

use crate::render::render::*;
use crate::render::render_debug_structure::DebugColour;
use crate::render::render_instance::DrawableTags;
use crate::render::render_scene::Scene;
use crate::render::render_visibility::*;
#[cfg(target_os = "macos")]
use crate::render::screen_postprocess::PostChainOf as _;
use crate::render_methods::render_method_submit::MaterialEntry;

/// `game`'s kit tags folder, or a path that is not there when its variable
/// is unset (the test then skips on the missing file).
pub(crate) fn kit_tags(game: GameId) -> PathBuf {
    blam_tags::test_kits::kit_var(game)
        .and_then(blam_tags::test_kits::kit_tags)
        .unwrap_or_else(|| PathBuf::from(format!("<no editing kit for {}>", game.as_str())))
}

/// A kit-gated test's skip when `path` is missing, by the game's id.
pub(crate) fn skip_missing_kit_file(game: &str, path: &Path) {
    match GameId::from_id(game).and_then(blam_tags::test_kits::kit_var) {
        Some(var) => blam_tags::test_kits::skip_missing(var, path),
        None => eprintln!("skip {game}: {} missing (no editing kit)", path.display()),
    }
}

/// What an object's effects draw (particles, light volumes, strips) goes
/// with the object: with every object type hidden, none is left in the
/// level's visible set or in a stage's own, and all are back once shown.
#[cfg(test)]
mod hidden_object_effects {
    use std::collections::BTreeSet;

    use super::*;
    use crate::main::main_game::{LevelRequest, load_level};
    use crate::render::render_picking::Picked;
    use crate::render::render_visibility_publish::{SceneEdits, ShownScene, publish_visible};
    use blam_sim::objects::object_placement::ObjectType;

    const SIZE: [u32; 2] = [640, 360];

    /// Per game, a level whose objects start effects: a30's waterfall
    /// spray, elongation's fire and steam scenery, guardian's man cannons,
    /// sc130's ground smoke, 35_island's heat vents, ca_blood_crash's grav
    /// lift. None is known in Halo 2 Anniversary's.
    const LEVELS: [(GameId, &str); 7] = [
        (GameId::HaloCe, r"levels\a30\a30"),
        (GameId::Halo2, r"scenarios\multi\elongation\elongation"),
        (GameId::Halo3, r"levels\multi\guardian\guardian"),
        (GameId::Halo3Odst, r"levels\atlas\sc130\sc130"),
        (GameId::HaloReach, r"levels\multi\35_island\35_island"),
        (GameId::Halo4, r"levels\multi\ca_blood_crash\ca_blood_crash"),
        (GameId::Halo2Amp, r"levels\sway\ca_zanzibar\ca_zanzibar"),
    ];

    #[test]
    fn an_objects_effects_hide_with_it_in_every_game() {
        for (game, scenario) in LEVELS {
            let tags = super::kit_tags(game);
            let file = tags.join(format!("{}.scenario", scenario.replace('\\', "/")));
            if !file.exists() {
                super::skip_missing_kit_file(game.as_str(), &file);
                continue;
            }
            let loaded = load_level(LevelRequest {
                host: crate::host::test_host(),
                tags_root: tags,
                kit_root: None,
                game,
                definitions_root: blam_tags::test_kits::definitions_root(),
                scenario: scenario.to_owned(),
                document: None,
                selection: None,
            })
            .expect("the level loads");
            let scene = &loaded.scene.scene;
            let of_effect = |index: u32| matches!(scene.instances[index as usize].pick.decode(), Picked::Effect(_));
            let all: BTreeSet<u32> = (0..scene.instances.len() as u32).filter(|&index| of_effect(index)).collect();
            println!("{scenario}: {} draws of objects' effects", all.len());
            assert!(!all.is_empty() || game == GameId::Halo2Amp, "{scenario}'s objects start effects");

            let camera = loaded.start_camera();
            let walked = visible_level(&loaded.level, &loaded.scene, &camera, SIZE, true, &mut CameraClusterState::default());
            let edits = SceneEdits::default();
            let drawn = |hidden: &[ObjectType]| {
                // Every effect, wherever the camera looks. Halo CE's draw in
                // a stage with a set of its own.
                let mut visible = walked.clone();
                visible.visible.instances.retain(|&(index, _)| !of_effect(index));
                visible.visible.instances.extend(all.iter().map(|&index| (index, 1.0)));
                publish_visible(&loaded.level, &loaded.scene, ShownScene { scene, edits: &edits, hidden }, &mut visible, camera.view(SIZE), true);
                let frame = loaded.scene.frame(DebugColour::Game);
                let own = frame.stages.iter().filter_map(|stage| stage.view.as_ref()?.visible.as_ref());
                own.chain([&visible.visible]).flat_map(|set| &set.instances).map(|&(index, _)| index).filter(|&index| of_effect(index)).collect::<BTreeSet<u32>>()
            };
            assert_eq!(drawn(&ObjectType::creation_order(game)), BTreeSet::new(), "{scenario} with its objects hidden");
            assert_eq!(drawn(&[]), all, "{scenario} with them shown");
        }
    }
}

/// The live view's time reaches the level's picture (the user's case:
/// riverworld's water held still in the app): drawn through the app's path
/// (`visible_level`, `advance_level`, `scene_at`, the executor), the water
/// moves between two moments where the same frames without the water do
/// not, and one moment drawn twice is the same picture.
#[cfg(test)]
mod level_time {
    use super::*;
    use crate::cache::cache_budget::Budget;
    use crate::cache::ResourceCaches;
    use crate::rasterizer::rasterizer_render_targets::SceneTargets;
    use crate::harness::shot::shoot_into;
    use crate::main::main_game::LevelRequest;
    use crate::main::main_game::LoadedLevel;
    use crate::main::main_game::load_level;
    use crate::render::render::run_frame;
    use blam_tags::game::GameId;

    const SIZE: [u32; 2] = [480, 270];
    const SCENARIO: &str = "levels\\multi\\riverworld\\riverworld";

    /// `loaded` from `camera` at the still `time`, the visible instances
    /// `keep` keeps, drawn until every pipeline is built.
    fn shoot_at(loaded: &LoadedLevel, gpu: &crate::rasterizer::rasterizer::Gpu, caches: &mut ResourceCaches, camera: &FlyingCamera, time: f32, keep: &dyn Fn(u32) -> bool) -> Vec<u8> {
        let mut walk = CameraClusterState::default();
        let mut visible = visible_level(&loaded.level, &loaded.scene, camera, SIZE, true, &mut walk);
        advance_level(&loaded.scene, camera, SIZE, LevelMoment::still(time));
        let scene = scene_at(&loaded.scene.scene, time);
        let frame = loaded.scene.frame(DebugColour::Game);
        visible.visible.instances.retain(|(i, _)| keep(*i));
        let view = camera.view(SIZE);
        let targets = SceneTargets::new(gpu, SIZE);
        let mut last = Vec::new();
        for _ in 0..12 {
            let shot = shoot_into(gpu, &targets, |encoder| run_frame(gpu, &frame, &scene, &visible.visible, caches, &view, encoder, &targets));
            last = shot.ldr;
            if shot.stats.draws_waiting == 0 && caches.pipelines.pending() == 0 {
                break;
            }
            caches.pipelines.wait_idle();
        }
        last
    }

    fn pixels(a: &[u8]) -> Vec<[u8; 4]> {
        a.as_chunks::<4>().0.to_vec()
    }

    #[test]
    fn riverworld_water_moves_with_the_level_clock() {
        let tags = super::kit_tags(GameId::Halo3);
        let file = tags.join("levels/multi/riverworld/riverworld.scenario");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &file);
            return;
        }
        let Some(gpu) = crate::harness::device::gpu_for("riverworld_water_moves_with_the_level_clock") else { return };
        let request = LevelRequest { host: crate::host::test_host(),
            tags_root: tags,
            kit_root: None,
            game: GameId::Halo3,
            definitions_root: blam_tags::test_kits::definitions_root(),
            scenario: SCENARIO.to_owned(),
            document: None,
            selection: None,
        };
        let loaded = load_level(request).expect("riverworld loads");
        let scene = &loaded.scene.scene;
        let water: Vec<u32> = (0..scene.instances.len() as u32).filter(|&i| scene.instances[i as usize].tags.intersects(DrawableTags::WATER)).collect();
        println!("riverworld: {} water instances of {}", water.len(), scene.instances.len());
        assert!(!water.is_empty(), "riverworld has water");
        assert!(level_animates(&loaded.scene, DebugColour::Game) && !level_animates(&loaded.scene, DebugColour::Cluster));
        // Cameras over the first water instances: their transform's place
        // and their bounds' centre, 6 units back along −x and 1.5 up.
        let camera_at = |at: [f32; 3]| FlyingCamera { position: engine_point([at[0] - 6.0, at[1], at[2] + 1.5]), yaw: 0.0, pitch: -0.24, fov_y: 1.2, speed: 1.0 };
        let mut cameras = Vec::new();
        for &i in water.iter().take(3) {
            let instance = &scene.instances[i as usize];
            let t = instance.transform;
            cameras.push(camera_at([t[9], t[10], t[11]]));
            cameras.push(camera_at(scene.meshes[instance.mesh.0 as usize].desc.bounds.transformed(&instance.transform).center()));
        }
        let mut caches = ResourceCaches::new(gpu, Budget { limit_bytes: u64::MAX });
        let (early, late) = (0.0, 2.5);
        let mut best = 0;
        for camera in &cameras {
            let all = |_: u32| true;
            let dry = |i: u32| !water.contains(&i);
            // In time order, so the particles only run forward.
            let a = pixels(&shoot_at(&loaded, gpu, &mut caches, camera, early, &all));
            let a_dry = pixels(&shoot_at(&loaded, gpu, &mut caches, camera, early, &dry));
            let b = pixels(&shoot_at(&loaded, gpu, &mut caches, camera, late, &all));
            let again = pixels(&shoot_at(&loaded, gpu, &mut caches, camera, late, &all));
            let b_dry = pixels(&shoot_at(&loaded, gpu, &mut caches, camera, late, &dry));
            let moved = a.iter().zip(&b).filter(|(x, y)| x != y).count();
            let dry_moved = a_dry.iter().zip(&b_dry).filter(|(x, y)| x != y).count();
            // Pixels the water moves: they change over time with the water
            // and hold without it.
            let water_moved = (0..a.len()).filter(|&k| a[k] != b[k] && a_dry[k] == b_dry[k]).count();
            let control = b.iter().zip(&again).filter(|(x, y)| x != y).count();
            println!("  camera {:?}: {moved} px move from {early} s to {late} s, {dry_moved} without the water, {water_moved} by the water; the same moment twice {control} px", camera.position);
            assert!(control <= 4, "one moment drawn twice must agree ({control} px; the level gates allow 4)");
            best = best.max(water_moved);
        }
        assert!(best >= 100, "riverworld's water does not move with the level clock (best {best} px)");
    }

    /// The mean luma difference of two pictures.
    fn mean_luma_change(a: &[u8], b: &[u8]) -> f32 {
        let luma = |p: &[u8; 4]| 0.299 * f32::from(p[0]) + 0.587 * f32::from(p[1]) + 0.114 * f32::from(p[2]);
        let (a, b) = (a.as_chunks::<4>().0, b.as_chunks::<4>().0);
        a.iter().zip(b).map(|(x, y)| (luma(x) - luma(y)).abs()).sum::<f32>() / a.len().max(1) as f32
    }

    /// The user's ca_sanctuary view (cluster 9 of bsp01): the wet rocks
    /// (`ca_sanctuary_rockflat_water`, `srf_pbr_rock_world_grime_up_vrough_
    /// water`) scroll a water normal map along their second UV (`uv2 =
    /// texcoord.zw`, `offset v` over a 1 s period). With the raw `texcoord1`
    /// at `TEXCOORD5` the ripples vary over the rock and two frames 1/30 s
    /// apart barely differ. The control, the same level built with the
    /// second UV zero (as before), reads one texel of the wave map over the
    /// whole rock, which pulses as it scrolls: the user's flicker.
    #[test]
    fn sanctuary_wet_rocks_do_not_flicker_on_their_second_uv() {
        use crate::render::views::object_view_halo4::second_uv_control;
        let tags = super::kit_tags(GameId::Halo2Amp);
        let file = tags.join("levels/sway/ca_sanctuary/ca_sanctuary.scenario");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H2AEK", &file);
            return;
        }
        let Some(gpu) = crate::harness::device::gpu_for("sanctuary_wet_rocks_do_not_flicker_on_their_second_uv") else { return };
        let load = |zero: bool| {
            second_uv_control::set_zero(zero);
            let loaded = load_level(LevelRequest { host: crate::host::test_host(),
                tags_root: tags.clone(),
                kit_root: None,
                game: GameId::Halo2Amp,
                definitions_root: blam_tags::test_kits::definitions_root(),
                scenario: "levels\\sway\\ca_sanctuary\\ca_sanctuary".to_owned(),
                document: None,
                selection: None,
            });
            second_uv_control::set_zero(false);
            loaded.expect("ca_sanctuary loads")
        };
        let change = |loaded: &LoadedLevel| {
            let mut camera = loaded.start_camera();
            camera.position = engine_point([2.39, -6.18, 8.29]);
            (camera.yaw, camera.pitch) = (0.15, 0.35);
            let mut caches = ResourceCaches::new(gpu, Budget { limit_bytes: u64::MAX });
            let all = |_: u32| true;
            // Two pairs of frames 1/30 s apart, the worst kept.
            [(1.0333, 1.0667), (1.5, 1.5333)]
                .into_iter()
                .map(|(a, b)| mean_luma_change(&shoot_at(loaded, gpu, &mut caches, &camera, a, &all), &shoot_at(loaded, gpu, &mut caches, &camera, b, &all)))
                .fold(0.0_f32, f32::max)
        };
        let fixed = change(&load(false));
        let control = change(&load(true));
        println!("ca_sanctuary: mean luma change over 1/30 s {fixed:.2} with the second UV, {control:.2} with it zero");
        // Measured on 14:26: 0.50 with the second UV, 6.33 with it zero.
        assert!(control > 5.0 * fixed, "control: the zero second UV must pulse far more ({control:.2} against {fixed:.2})");
        assert!(fixed < 1.0, "the wet rocks still flicker ({fixed:.2})");
    }
}

/// F14-GLASS: riverworld's glass floor (the lower room under the gravity
/// lift, cluster 8's `glass_wall` part: material model `glass`, blend
/// `pre_multiplied_alpha`, part type `transparent`) reaches the sorted
/// transparents. `submit_visibility` (MCC `0x18068E860`) routes a structure
/// part by its render method's blend (`get_is_transparent`, `0x1806917C0`);
/// Halo 3 parts carry no `transparent` flag, so before the fix every blended
/// structure part was an opaque part with only a transparent pass and drew
/// in no stage. The pictures from the user's two cameras (above the glass
/// looking down, below it looking up) differ with the glass parts taken out
/// of their meshes, and one picture drawn twice agrees.
#[cfg(test)]
mod glass_floor {
    use super::*;
    use crate::cache::cache_budget::Budget;
    use crate::cache::ResourceCaches;
    use crate::render::views::render_player_view::STATIC_LIGHTING;
    use crate::render::views::render_player_view::TRANSPARENT;
    use crate::render::render_transparents::structure_transparents;
    use crate::rasterizer::rasterizer_render_targets::SceneTargets;
    use crate::harness::shot::shoot_into;
    use crate::main::main_game::LevelRequest;
    use crate::main::main_game::LoadedLevel;
    use crate::main::main_game::load_level;
    use crate::render::render_structure::mesh_vertex_position;
    use blam_tags::math::matrix_math::transform_point;
    use crate::rasterizer::rasterizer_shader_definitions::ShaderStage;
    use crate::rasterizer::rasterizer_states::ShaderId;
    use crate::render_methods::render_method_submit::MaterialTexture;
    use crate::render_methods::render_method_submit::SortLayer;
    use crate::render_methods::render_method_submit::DrawContext;
    use crate::render_methods::render_method_submit::EntryName;
    use crate::render_methods::render_method_submit::MaterialId;
    use crate::render::render_mesh::PartKind;
    use crate::render_methods::render_method_submit::PassRef;
    use crate::render_methods::render_method_submit::VertexKind;
    use crate::render::render::vertex_kind;
    use crate::render::render::run_frame;
    use blam_tags::game::GameId;

    const SIZE: [u32; 2] = [480, 270];
    const SCENARIO: &str = "levels\\multi\\riverworld\\riverworld";
    /// Riverworld's forerunner glass: `glass_wall`, `glass_wall_waterfallbase`
    /// and `glass_wall_lakebase` (one render method each, the same template).
    /// The glass over the lower room the cameras below look through is
    /// `glass_wall_waterfallbase` (cluster 16, z 2.38); `glass_wall` there is
    /// a thin frame at z 0.82, barely in either picture.
    const GLASS: &str = "levels\\multi\\riverworld\\shaders\\forerunner\\glass_wall";

    /// `scene` (a moment of `loaded`'s) from `camera`, every cluster
    /// visible, drawn until every pipeline is built.
    fn shoot(loaded: &LoadedLevel, scene: &Scene, gpu: &crate::rasterizer::rasterizer::Gpu, caches: &mut ResourceCaches, camera: &FlyingCamera) -> Vec<[u8; 4]> {
        let mut walk = CameraClusterState::default();
        let visible = visible_level(&loaded.level, &loaded.scene, camera, SIZE, true, &mut walk);
        advance_level(&loaded.scene, camera, SIZE, LevelMoment::still(0.0));
        let frame = loaded.scene.frame(DebugColour::Game);
        let view = camera.view(SIZE);
        let targets = SceneTargets::new(gpu, SIZE);
        let mut last = Vec::new();
        for _ in 0..12 {
            let shot = shoot_into(gpu, &targets, |encoder| run_frame(gpu, &frame, scene, &visible.visible, caches, &view, encoder, &targets));
            last = shot.ldr;
            if shot.stats.draws_waiting == 0 && caches.pipelines.pending() == 0 {
                let s = &shot.stats;
                println!(
                    "    drawn: {} draws, {} triangles, {} waiting, {} failed, {} without a pass, {} layout mismatches",
                    s.draws, s.triangles, s.draws_waiting, s.pipelines_failed, s.parts_without_pass, s.layout_mismatches
                );
                break;
            }
            caches.pipelines.wait_idle();
        }
        last.as_chunks::<4>().0.to_vec()
    }

    /// Forwards a material, its blended passes drawn with `cull`.
    struct Culled {
        inner: Arc<dyn crate::render_methods::render_method_submit::MaterialPasses>,
        cull: crate::rasterizer::rasterizer_states::CullKey,
    }

    impl crate::render_methods::render_method_submit::MaterialPasses for Culled {
        fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
            let mut pass = self.inner.pass(entry, vertex)?;
            if entry == TRANSPARENT {
                pass.state.cull = self.cull;
            }
            Some(pass)
        }
        fn textures(&self, entry: EntryName) -> Vec<MaterialTexture> {
            self.inner.textures(entry)
        }
        fn uniforms(&self, entry: EntryName) -> Vec<u8> {
            self.inner.uniforms(entry)
        }
        fn merges_instances(&self, entry: EntryName) -> bool {
            self.inner.merges_instances(entry)
        }
        fn draw_block(&self, entry: EntryName, draw: &DrawContext<'_>) -> Option<Vec<u8>> {
            self.inner.draw_block(entry, draw)
        }
        fn stage(&self, id: ShaderId) -> Option<ShaderStage> {
            self.inner.stage(id)
        }
        fn draw_textures(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<MaterialTexture> {
            self.inner.draw_textures(entry, draw)
        }
        fn draw_uniforms(&self, entry: EntryName, draw: &DrawContext<'_>) -> Vec<u8> {
            self.inner.draw_uniforms(entry, draw)
        }
        fn sort_layer(&self) -> SortLayer {
            self.inner.sort_layer()
        }
    }

    /// `scene` with `glass`'s blended passes drawn with `cull`.
    fn glass_culled(scene: &Scene, glass: &[MaterialId], cull: crate::rasterizer::rasterizer_states::CullKey) -> Scene {
        let mut out = scene_at(scene, 0.0);
        for m in glass {
            let inner = Arc::clone(&out.materials[m.0 as usize].passes);
            out.materials[m.0 as usize] = MaterialEntry { passes: Arc::new(Culled { inner, cull }) };
        }
        out
    }

    /// The vertex normal of vertex `i` (after the position in every layout).
    fn vertex_normal(desc: &crate::render::render_mesh::MeshDesc, i: usize) -> [f32; 3] {
        let at = i * desc.layout.stride as usize + 12;
        std::array::from_fn(|k| f32::from_le_bytes(desc.vertices[at + 4 * k..at + 4 * k + 4].try_into().expect("four bytes")))
    }

    /// Riverworld's two-sided glass carries both faces in its mesh (every
    /// triangle twice, one copy per side, normals opposed), and the game
    /// culls back faces in the transparents (`c_transparency_renderer::render`,
    /// MCC `0x1802A92EC`: `D3D11_CULL_FRONT`, the opaque structure's
    /// `_cull_mode_cw`). Seen from above, the floor over the lower room
    /// (`glass_wall_waterfallbase`) drew its downward copy too, whose fresnel
    /// saturates the alpha to 1: a dark mirror. Now the picture differs from
    /// the both-sides one from above and from below, and equals the picture
    /// of the glass with its back-facing copies removed. Control: that
    /// front-only glass renders the same culled or not.
    #[test]
    fn riverworld_glass_draws_only_the_side_facing_the_eye() {
        use crate::rasterizer::rasterizer_states::CullKey;
        let tags = super::kit_tags(GameId::Halo3);
        let file = tags.join("levels/multi/riverworld/riverworld.scenario");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &file);
            return;
        }
        let request = LevelRequest { host: crate::host::test_host(),
            tags_root: tags,
            kit_root: None,
            game: GameId::Halo3,
            definitions_root: blam_tags::test_kits::definitions_root(),
            scenario: SCENARIO.to_owned(),
            document: None,
            selection: None,
        };
        let loaded = load_level(request).expect("riverworld loads");
        let scene = &loaded.scene.scene;
        let halo3 = loaded.scene.halo3.as_ref().expect("a Halo 3 level dresses");
        let glass: Vec<MaterialId> = halo3
            .material_origin
            .iter()
            .enumerate()
            .filter(|(_, (bsp, local))| {
                let b = loaded.level.bsps.iter().find(|b| b.index == *bsp);
                b.and_then(|b| b.structure.materials.get(usize::from(*local))).is_some_and(|m| m.path.to_ascii_lowercase().starts_with(GLASS))
            })
            .map(|(m, _)| MaterialId(m as u32))
            .collect();
        // Every glass triangle has a twin on the same corners facing the
        // other way.
        let mut parts = 0;
        for instance in scene.instances.iter().filter(|i| i.tags.intersects(DrawableTags::STRUCTURE.union(DrawableTags::INSTANCE))) {
            let desc = &scene.meshes[instance.mesh.0 as usize].desc;
            for part in desc.parts.iter().filter(|p| glass.contains(&p.material)) {
                let start = part.index_start as usize;
                let tris = desc.indices[start..start + part.index_count as usize].as_chunks::<3>().0;
                let mut corners: Vec<(Vec<[i32; 3]>, bool)> = tris
                    .iter()
                    .map(|tri| {
                        let mut key: Vec<[i32; 3]> = tri.iter().map(|&v| mesh_vertex_position(desc, v as usize).map(|x| (x * 100.0).round() as i32)).collect();
                        key.sort_unstable();
                        (key, vertex_normal(desc, tri[0] as usize)[2] > 0.0)
                    })
                    .collect();
                corners.sort();
                let twins = corners.chunks(2).filter(|pair| pair.len() == 2 && pair[0].0 == pair[1].0 && pair[0].1 != pair[1].1).count();
                println!("  glass part: material {:?}, {} triangles, {twins} front/back twins", part.material, tris.len());
                assert_eq!(twins * 2, tris.len(), "every glass triangle has an opposed twin");
                parts += 1;
            }
        }
        assert!(parts > 0);
        let Some(gpu) = crate::harness::device::gpu_for("riverworld_glass_draws_only_the_side_facing_the_eye") else { return };
        let cameras = [
            FlyingCamera { position: engine_point([80.0, -146.7, 3.2]), yaw: 0.0, pitch: -1.45, fov_y: 1.2, speed: 1.0 },
            FlyingCamera { position: engine_point([80.0, -146.7, 1.7]), yaw: 0.0, pitch: 1.45, fov_y: 1.2, speed: 1.0 },
        ];
        for camera in &cameras {
            let eye = [camera.position.x, camera.position.y, camera.position.z];
            // The glass without its copies facing away from the eye (their
            // indices collapsed to one corner).
            let mut front_only = scene_at(scene, 0.0);
            for instance in scene.instances.iter().filter(|i| i.tags.intersects(DrawableTags::STRUCTURE)) {
                let desc = &mut front_only.meshes[instance.mesh.0 as usize].desc;
                if !desc.parts.iter().any(|p| glass.contains(&p.material)) {
                    continue;
                }
                let mut indices = desc.indices.to_vec();
                for part in desc.parts.iter().filter(|p| glass.contains(&p.material)) {
                    let start = part.index_start as usize;
                    for tri in indices[start..start + part.index_count as usize].as_chunks_mut::<3>().0 {
                        let p = transform_point(&instance.transform, mesh_vertex_position(desc, tri[0] as usize));
                        let n = vertex_normal(desc, tri[0] as usize);
                        let local = mesh_vertex_position(desc, tri[0] as usize);
                        let q = transform_point(&instance.transform, [local[0] + n[0], local[1] + n[1], local[2] + n[2]]);
                        let facing = (0..3).map(|k| (q[k] - p[k]) * (eye[k] - p[k])).sum::<f32>();
                        if facing < 0.0 {
                            *tri = [tri[0]; 3];
                        }
                    }
                }
                desc.indices = Arc::from(indices);
            }
            let fresh = || ResourceCaches::new(gpu, Budget { limit_bytes: u64::MAX });
            let game = shoot(&loaded, &scene_at(scene, 0.0), gpu, &mut fresh(), camera);
            let both = shoot(&loaded, &glass_culled(scene, &glass, CullKey::NONE), gpu, &mut fresh(), camera);
            let front = shoot(&loaded, &front_only, gpu, &mut fresh(), camera);
            let front_both = shoot(&loaded, &glass_culled(&front_only, &glass, CullKey::NONE), gpu, &mut fresh(), camera);
            let differ = |a: &[[u8; 4]], b: &[[u8; 4]]| a.iter().zip(b).filter(|(x, y)| x != y).count();
            let (fixed, same, control) = (differ(&game, &both), differ(&game, &front), differ(&front, &front_both));
            println!("  camera {:?} pitch {}: both sides differ by {fixed} px; front-only differs by {same} px; front-only culled or not {control} px", camera.position, camera.pitch);
            assert!(fixed >= 1000, "the back-facing copies no longer draw ({fixed} px)");
            assert!(same <= 4, "the glass draws as its eye-facing copies alone ({same} px)");
            assert!(control <= 4, "control: front faces render the same culled or not ({control} px)");
        }
    }

    #[test]
    fn riverworld_glass_floor_draws_in_the_transparents() {
        let tags = super::kit_tags(GameId::Halo3);
        let file = tags.join("levels/multi/riverworld/riverworld.scenario");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &file);
            return;
        }
        let request = LevelRequest { host: crate::host::test_host(),
            tags_root: tags,
            kit_root: None,
            game: GameId::Halo3,
            definitions_root: blam_tags::test_kits::definitions_root(),
            scenario: SCENARIO.to_owned(),
            document: None,
            selection: None,
        };
        let loaded = load_level(request).expect("riverworld loads");
        let scene = &loaded.scene.scene;
        let halo3 = loaded.scene.halo3.as_ref().expect("a Halo 3 level dresses");
        // The scene materials whose render method is the glass.
        let glass: Vec<MaterialId> = halo3
            .material_origin
            .iter()
            .enumerate()
            .filter(|(_, (bsp, local))| {
                let b = loaded.level.bsps.iter().find(|b| b.index == *bsp);
                b.and_then(|b| b.structure.materials.get(usize::from(*local))).is_some_and(|m| m.path.to_ascii_lowercase().starts_with(GLASS))
            })
            .map(|(m, _)| MaterialId(m as u32))
            .collect();
        let count = structure_transparents(scene);
        println!("riverworld: {} transparent structure parts ({} with a sort point); glass materials {glass:?}", count.parts, count.with_sort_point);
        assert!(!glass.is_empty(), "riverworld's structure names {GLASS}");
        // Every structure part drawn with the glass: transparent, a pass for
        // the transparents' entry and none for the opaque lighting stage.
        let structure = DrawableTags::STRUCTURE.union(DrawableTags::INSTANCE);
        let (mut parts, mut lo, mut hi, mut flat) = (0, [f32::MAX; 3], [f32::MIN; 3], 0);
        for instance in scene.instances.iter().filter(|i| i.tags.intersects(structure)) {
            let desc = &scene.meshes[instance.mesh.0 as usize].desc;
            for part in desc.parts.iter().filter(|p| glass.contains(&p.material)) {
                let passes = &scene.materials[part.material.0 as usize].passes;
                let vertex = vertex_kind(instance.tags);
                println!(
                    "  glass part: material {:?}, kind {:?}, {} indices, transparent pass {}, static lighting pass {}",
                    part.material,
                    part.kind,
                    part.index_count,
                    passes.pass(TRANSPARENT, vertex).is_some(),
                    passes.pass(STATIC_LIGHTING, vertex).is_some()
                );
                assert_eq!(part.kind, PartKind::Transparent, "a glass part is a transparent part (get_is_transparent)");
                assert!(passes.pass(TRANSPARENT, vertex).is_some() && passes.pass(STATIC_LIGHTING, vertex).is_none());
                parts += 1;
                let start = part.index_start as usize;
                for tri in desc.indices[start..start + part.index_count as usize].as_chunks::<3>().0 {
                    let p: [[f32; 3]; 3] = std::array::from_fn(|k| transform_point(&instance.transform, mesh_vertex_position(desc, tri[k] as usize)));
                    for v in &p {
                        for ((l, h), x) in lo.iter_mut().zip(hi.iter_mut()).zip(v) {
                            *l = l.min(*x);
                            *h = h.max(*x);
                        }
                    }
                    let (a, b) = ([p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]], [p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]]);
                    let n = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
                    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                    flat += usize::from(len > 0.0 && n[2].abs() / len > 0.9);
                }
            }
        }
        println!("  {parts} glass parts drawn, world box {lo:?}..{hi:?}, {flat} level triangles (a floor)");
        assert!(parts > 0 && count.parts >= parts, "the glass parts are among the structure's transparents");
        let Some(gpu) = crate::harness::device::gpu_for("riverworld_glass_floor_draws_in_the_transparents") else { return };
        // The scene without the glass: the same meshes, the glass parts out.
        let with = scene_at(scene, 0.0);
        let mut without = scene_at(scene, 0.0);
        for mesh in &mut without.meshes {
            mesh.desc.parts.retain(|p| !glass.contains(&p.material));
        }
        let mut caches = ResourceCaches::new(gpu, Budget { limit_bytes: u64::MAX });
        // The user's cameras: above the glass looking down, below it looking up.
        let cameras = [
            FlyingCamera { position: engine_point([80.0, -146.7, 3.2]), yaw: 0.0, pitch: -1.45, fov_y: 1.2, speed: 1.0 },
            FlyingCamera { position: engine_point([80.0, -146.7, 1.7]), yaw: 0.0, pitch: 1.45, fov_y: 1.2, speed: 1.0 },
        ];
        for camera in &cameras {
            let a = shoot(&loaded, &with, gpu, &mut caches, camera);
            let again = shoot(&loaded, &with, gpu, &mut caches, camera);
            let bare = shoot(&loaded, &without, gpu, &mut caches, camera);
            let control = a.iter().zip(&again).filter(|(x, y)| x != y).count();
            let glass_px = a.iter().zip(&bare).filter(|(x, y)| x != y).count();
            println!("  camera {:?} pitch {}: the glass changes {glass_px} px of {}; the same picture twice {control} px", camera.position, camera.pitch, a.len());
            assert!(control <= 4, "one picture drawn twice must agree ({control} px)");
            assert!(glass_px >= 1000, "the glass floor must show from {:?} ({glass_px} px)", camera.position);
        }
    }
}

/// Cyberdyne's sky: its blended parts (clouds, the smoke trails, haze) draw
/// in their own sort, first in the transparents (`render_transparents`:
/// `submit_and_render_sky(_render_sky_transparents)` before the effects and
/// the scene's sort, Ares `render_player_view.cpp:746`), ordered within it
/// as `add_transparent_mesh_part` orders an object's parts: a region's
/// parts a tenth farther per region index (`render_objects.cpp:687`). The
/// controls: a placed object's blended parts stay in the scene's sort, and
/// no sky part is left in it.
#[cfg(test)]
mod sky_transparents {
    use super::*;
    use crate::render::views::render_player_view::SKY_TRANSPARENT;
    use crate::render::views::render_player_view::SKY_TRANSPARENTS_STAGE;
    use crate::render::views::render_player_view::TRANSPARENT;
    use crate::render::render_sky::SKY_TAGS;
    use crate::main::main_game::LevelRequest;
    use crate::main::main_game::load_level;
    use blam_tags::math::matrix_math::transform_point;
    use crate::render::render_mesh::PartKind;
    use crate::render::render_stages::TargetFormats;
    use crate::render::render::plan_frame;
    use crate::render::render::vertex_kind;
    use blam_tags::game::GameId;

    const SIZE: [u32; 2] = [1280, 720];

    #[test]
    fn cyberdyne_sky_transparents_draw_in_their_own_sort_first() {
        let tags = super::kit_tags(GameId::Halo3);
        let file = tags.join("levels/multi/cyberdyne/cyberdyne.scenario");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &file);
            return;
        }
        let request = LevelRequest { host: crate::host::test_host(),
            tags_root: tags,
            kit_root: None,
            game: GameId::Halo3,
            definitions_root: blam_tags::test_kits::definitions_root(),
            scenario: "levels\\multi\\cyberdyne\\cyberdyne".to_owned(),
            document: None,
            selection: None,
        };
        let loaded = load_level(request).expect("cyberdyne loads");
        let scene = &loaded.scene.scene;
        // Every blended part answers exactly one of the two sorts' entries:
        // the sky's the sky's, a placed object's the scene's.
        let (mut sky_parts, mut object_parts) = (0, 0);
        for instance in &scene.instances {
            let sky = instance.tags == SKY_TAGS;
            let object = instance.tags.intersects(DrawableTags::OBJECT) && !instance.tags.intersects(DrawableTags::SKY);
            if !sky && !object {
                continue;
            }
            for part in scene.meshes[instance.mesh.0 as usize].desc.parts.iter().filter(|p| p.kind == PartKind::Transparent) {
                let passes = &scene.materials[part.material.0 as usize].passes;
                let vertex = vertex_kind(instance.tags);
                let (own, other) = if sky { (SKY_TRANSPARENT, TRANSPARENT) } else { (TRANSPARENT, SKY_TRANSPARENT) };
                if passes.pass(own, vertex).is_none() {
                    continue;
                }
                assert!(passes.pass(other, vertex).is_none(), "a blended part draws in one sort only");
                *if sky { &mut sky_parts } else { &mut object_parts } += 1;
            }
        }
        println!("blended parts: sky {sky_parts}, placed objects {object_parts}");
        assert!(sky_parts > 0 && object_parts > 0, "cyberdyne's sky and its placed objects both have blended parts");

        // From the hillside: the sky's sort draws before the scene's, holds
        // every sky part drawn, and orders a region's parts behind the
        // regions before it.
        for (position, yaw) in [([117.25, 347.97, 32.44], 1.57), ([143.51, 351.72, 31.95], 1.57)] {
            let camera = FlyingCamera { position: engine_point(position), yaw, pitch: 0.0, fov_y: FLYING_CAMERA_FOV_Y, speed: 1.0 };
            let mut walk = CameraClusterState::default();
            let visible = visible_level(&loaded.level, &loaded.scene, &camera, SIZE, false, &mut walk);
            advance_level(&loaded.scene, &camera, SIZE, LevelMoment::still(0.0));
            let frame = loaded.scene.frame(DebugColour::Game);
            let view = camera.view(SIZE);
            let plan = plan_frame(&frame, scene, &visible.visible, &view, &TargetFormats::scene(&frame));
            let at = |name: &str| frame.stages.iter().position(|s| s.name == name).unwrap_or_else(|| panic!("{name}"));
            let (sky_stage, scene_stage) = (at(SKY_TRANSPARENTS_STAGE), at("halo3 transparents"));
            assert!(sky_stage < scene_stage, "the sky's sort draws first");
            let sky = &plan.stages[sky_stage].batches;
            let sky_in_scene = plan.stages[scene_stage].batches.iter().filter(|b| scene.instances[b.instance as usize].tags == SKY_TAGS).count();
            // (sort point, how much farther) of each sky batch, in draw order.
            let keys: Vec<([f32; 3], f32)> = sky
                .iter()
                .map(|b| {
                    let instance = &scene.instances[b.instance as usize];
                    let sort = scene.meshes[b.mesh.0 as usize].desc.parts[b.part as usize].sort.unwrap_or_default();
                    (transform_point(&instance.transform, sort.position), sort.farther)
                })
                .collect();
            let regions = keys.iter().filter(|(_, farther)| *farther > 0.0).count();
            println!("  camera {position:?}: sky sort {} batches ({regions} past region 0), scene sort {} batches ({sky_in_scene} of the sky)", sky.len(), plan.stages[scene_stage].batches.len());
            assert!(!sky.is_empty() && sky.iter().all(|b| scene.instances[b.instance as usize].tags == SKY_TAGS), "the sky's sort draws the sky's blended parts only");
            assert_eq!(sky_in_scene, 0, "no sky part is left in the scene's sort");
            assert!(regions > 0, "the sky's blended parts span several regions");
            for pair in keys.windows(2) {
                if pair[0].0 == pair[1].0 {
                    assert!(pair[0].1 >= pair[1].1, "at one sort point, a later region draws first: {pair:?}");
                }
            }
        }
    }
}

/// Halo 4's and H2AMP's sky transparents: `render_transparents` (X
/// `0x82B15340`, M `0x1408B8DB0`, A `0x1408B5BF0`) draws the sky's blended
/// parts first, in their own sort (`submit_and_render_sky(2, …)`), before
/// the misc transparents, the effects and the sorted list. Before, the sky
/// sat in the shared sort at its origin, often behind the eye, so its
/// clouds drew last, over the waterfalls along the skyline: ca_forge_ravine's
/// (`ca_ravine_waterfall_thick` / `_thin`, additive structure, under the
/// alpha-blended `ca_ravine_skybox_clouds1..3`) and ca_sanctuary's (the
/// sky's alpha-blended cards and backplates). From each camera, looking up
/// at a waterfall's top against the sky, the sky's stage draws the sky's
/// blended parts and only them, and the sorted stage none of them but the
/// level's transparents. The control: in one shared sort a sky part's key
/// (its sort point, else the sky's origin) is printed beside the level's.
#[cfg(test)]
mod halo4_sky_transparents {
    use super::*;
    use crate::main::main_game::LevelRequest;
    use crate::main::main_game::load_level;
    use crate::render::render::plan_frame;
    use crate::render::render_sort::SortKey;
    use crate::render::render_stages::TargetFormats;
    use crate::render::views::render_player_view_halo4::REACH_SKY_TRANSPARENTS_STAGE;
    use crate::render_methods::render_method_submit::SortLayer;
    use blam_tags::math::matrix_math::transform_point;

    const SIZE: [u32; 2] = [1476, 946];

    /// `scenario` of `game` from each `(position, yaw, pitch)`: the sky's
    /// sort first, holding the sky's blended parts only; the sorted list
    /// holding none of them and the level's own transparents.
    fn sky_sorts_first(game: GameId, scenario: &str, cameras: &[([f32; 3], f32, f32)]) {
        let tags = super::kit_tags(game);
        let file = tags.join(format!("{}.scenario", scenario.replace('\\', "/")));
        if !file.exists() {
            super::skip_missing_kit_file(game.as_str(), &file);
            return;
        }
        let request = LevelRequest {
            host: crate::host::test_host(),
            tags_root: tags,
            kit_root: None,
            game,
            definitions_root: blam_tags::test_kits::definitions_root(),
            scenario: scenario.to_owned(),
            document: None,
            selection: None,
        };
        let loaded = load_level(request).expect("the level loads");
        let scene = &loaded.scene.scene;
        let is_sky = |i: u32| scene.instances[i as usize].tags.intersects(DrawableTags::SKY);
        for &(position, yaw, pitch) in cameras {
            let mut camera = loaded.start_camera();
            camera.position = engine_point(position);
            (camera.yaw, camera.pitch) = (yaw, pitch);
            let mut walk = CameraClusterState::default();
            let visible = visible_level(&loaded.level, &loaded.scene, &camera, SIZE, false, &mut walk);
            advance_level(&loaded.scene, &camera, SIZE, LevelMoment::still(0.0));
            let frame = loaded.scene.frame(DebugColour::Game);
            let view = camera.view(SIZE);
            let plan = plan_frame(&frame, scene, &visible.visible, &view, &TargetFormats::scene(&frame));
            let at = |name: &str| frame.stages.iter().position(|s| s.name == name).unwrap_or_else(|| panic!("{name}"));
            let (sky_stage, sorted_stage) = (at(REACH_SKY_TRANSPARENTS_STAGE), at("transparents"));
            assert!(sky_stage < sorted_stage, "the sky's sort draws first");
            let sky = &plan.stages[sky_stage].batches;
            let sorted = &plan.stages[sorted_stage].batches;
            let level: Vec<_> = sorted.iter().filter(|b| scene.instances[b.instance as usize].tags.intersects(DrawableTags::STRUCTURE.union(DrawableTags::INSTANCE))).collect();
            // The control: the shared sort's keys (larger draws later).
            let key = |b: &crate::render::render::PlannedBatch| {
                let instance = &scene.instances[b.instance as usize];
                let part = &scene.meshes[b.mesh.0 as usize].desc.parts[b.part as usize];
                let point = part.sort.map_or([instance.transform[9], instance.transform[10], instance.transform[11]], |s| transform_point(&instance.transform, s.position));
                SortKey::new(&view, SortLayer::NORMAL, point, 0.0).z_sort
            };
            let sky_nearest = sky.iter().map(&key).fold(f32::MIN, f32::max);
            let level_nearest = level.iter().copied().map(&key).fold(f32::MIN, f32::max);
            println!(
                "{scenario} {position:?} (cluster {:?}): sky sort {} batches, sorted transparents {} ({} of the sky, {} structure or instance); shared-sort nearest keys: sky {sky_nearest}, level {level_nearest}",
                visible.start,
                sky.len(),
                sorted.len(),
                sorted.iter().filter(|b| is_sky(b.instance)).count(),
                level.len()
            );
            assert!(!sky.is_empty() && sky.iter().all(|b| is_sky(b.instance)), "the sky's stage draws the sky's blended parts, and only them");
            assert!(sorted.iter().all(|b| !is_sky(b.instance)), "no sky part is left in the sorted transparents");
            assert!(!level.is_empty(), "control: the level's own transparents draw in the sorted list");
        }
    }

    /// Halo 4: ca_forge_ravine's falls (x 22–34, y −3..6, z −3..16) from
    /// the designers' `terrainDistant2`, `FRcourtyard` and `tower` camera
    /// points, each aimed at the falls' top (28.5, 2, 16).
    #[test]
    fn ravine_sky_transparents_draw_before_the_falls() {
        sky_sorts_first(
            GameId::Halo4,
            "levels\\multi\\ca_forge_ravine\\ca_forge_ravine",
            &[([29.749, 46.938, 2.858], -1.5986, 0.40), ([29.026, 40.270, 2.645], -1.5845, 0.45), ([21.925, 13.811, 5.299], -1.0628, 0.6696)],
        );
    }

    /// H2AMP: ca_sanctuary's falls from the wet-rocks camera of
    /// `sanctuary_wet_rocks_do_not_flicker_on_their_second_uv` (cluster 9
    /// of bsp01), toward the main falls (22.7, 17.8) and the scenery falls
    /// (18.0, 0.4), looking up at the sky's cards.
    #[test]
    fn sanctuary_sky_transparents_draw_before_the_falls() {
        sky_sorts_first(GameId::Halo2Amp, "levels\\sway\\ca_sanctuary\\ca_sanctuary", &[([2.39, -6.18, 8.29], 0.8681, 0.35), ([2.39, -6.18, 8.29], 0.40, 0.35)]);
    }
}

/// Halo 4's and H2AMP's instance imposters follow the portal walk: the game
/// reaches a stand-in only through a visible cluster's instance-group query
/// (`collect_structure_elements_from_regions` X `0x8385C2D8` calls
/// `AddInstanceGroupsToVisibilityViaFrusta` X `0x82AA1450` / M
/// `0x14077D4F0` / A `0x140774680` per visible cluster, the only caller of
/// the imposter-group add X `0x8385CB40` / M `0x14077EC90` / A
/// `0x140775E20`). Before, every imposter past its distance in the frustum
/// drew, from wherever the camera stood, so a camera above the level (lost:
/// the walk runs from the first BSP's cluster 0) or behind a wall showed
/// stand-ins of instances the walk culled, hanging where no structure drew.
/// From each camera the frame's imposter stage now holds only imposters
/// whose instance's cluster the walk reached, exactly the old rule's less
/// those; the control: over the cameras the old rule drew some the walk
/// does not reach. Each camera prints its `BABOON_LEVEL_CAMERA`.
#[cfg(test)]
mod halo4_imposter_walk {
    use super::*;
    use crate::main::main_game::LevelRequest;
    use crate::main::main_game::LoadedLevel;
    use crate::main::main_game::load_level;
    use crate::render::render_objects_halo4::imposters::OBJECT_IMPOSTER_STAGE;
    use crate::structures::structure_instance_imposters_reach::imposter_reached;

    /// The level shot's default size.
    const SIZE: [u32; 2] = [1280, 720];

    /// ca_gore_valley's cameras (BSP 0 of 36 clusters, the vista's 6):
    /// above the level, outside every leaf; the designers'
    /// `cp_fullmap_01`..`04` overviews; and inside the refinery, pump
    /// station, vehicle bay and outpost (`cp_*_int_*`), whose walls hide the
    /// valley.
    const GORE_VALLEY: [(&str, [f32; 3], f32, f32); 9] = [
        ("above", [-10.0, 15.0, 150.0], 0.0, -1.2),
        ("cp_fullmap_01", [-73.949844, 25.178114, 43.90114], -0.055829275, -0.56198555),
        ("cp_fullmap_02", [-48.098866, 87.29744, 47.336647], -0.9836611, -0.31913516),
        ("cp_fullmap_03", [-45.213013, -71.23934, 40.771], 1.1674116, -0.17612877),
        ("cp_fullmap_04", [-48.819782, 20.197824, 56.981556], -0.018374024, -0.98709077),
        ("cp_refinery_int_03", [13.574669, 69.23508, -3.4242735], -2.6664445, -0.015106185),
        ("cp_pumpstation_int_01", [-14.863946, 32.1221, -3.076619], 2.4887445, -0.016641041),
        ("cp_vehicle_int_01", [-21.625395, 1.3443351, -2.673073], -0.60659575, -0.046023272),
        ("cp_outpost_int_01", [9.037449, -26.645346, -3.5106487], -0.9487421, 0.050787184),
    ];

    /// `scenario` of `game` from the kit, `None` (skipped) without it.
    fn load(game: GameId, scenario: &str) -> Option<Arc<LoadedLevel>> {
        let tags = super::kit_tags(game);
        let file = tags.join(format!("{}.scenario", scenario.replace('\\', "/")));
        if !file.exists() {
            super::skip_missing_kit_file(game.as_str(), &file);
            return None;
        }
        let request = LevelRequest {
            host: crate::host::test_host(),
            tags_root: tags,
            kit_root: None,
            game,
            definitions_root: blam_tags::test_kits::definitions_root(),
            scenario: scenario.to_owned(),
            document: None,
            selection: None,
        };
        Some(load_level(request).expect("the level loads"))
    }

    /// Each named `(position, yaw, pitch)`, then the start camera turned
    /// four ways.
    fn cameras(loaded: &LoadedLevel, named: &[(&str, [f32; 3], f32, f32)]) -> Vec<(String, [f32; 3], f32, f32)> {
        let start = loaded.start_camera();
        let start_at = [start.position.x, start.position.y, start.position.z];
        let turned = [("start", start.yaw), ("start, right", start.yaw - std::f32::consts::FRAC_PI_2), ("start, back", start.yaw + std::f32::consts::PI), ("start, left", start.yaw + std::f32::consts::FRAC_PI_2)];
        let mut all: Vec<(String, [f32; 3], f32, f32)> = named.iter().map(|&(name, at, yaw, pitch)| (name.to_owned(), at, yaw, pitch)).collect();
        all.extend(turned.into_iter().map(|(name, yaw)| (name.to_owned(), start_at, yaw, start.pitch)));
        all
    }

    /// The scene instances `stage` of the frame draws.
    fn stage_instances(frame: &crate::render::render_stages::FrameDesc, stage: &str) -> Vec<u32> {
        frame
            .stages
            .iter()
            .filter(|s| s.name == stage)
            .flat_map(|s| s.view.as_ref().and_then(|v| v.visible.as_ref()).map(|v| v.instances.iter().map(|&(i, _)| i).collect::<Vec<_>>()).unwrap_or_default())
            .collect()
    }

    /// `scenario` of `game` from each named `(position, yaw, pitch)`, then
    /// from the start camera turned four ways: per camera, how many
    /// imposters the old rule (every cluster) drew whose instance's cluster
    /// the walk did not reach. `None` without the kit.
    fn imposters_follow_the_walk(game: GameId, scenario: &str, named: &[(&str, [f32; 3], f32, f32)]) -> Option<Vec<(String, usize)>> {
        let loaded = load(game, scenario)?;
        let halo4 = loaded.scene.halo4.as_ref().expect("a Halo 4 family level has its game part");
        let imposters = halo4.imposters.clone().expect("the level has instance imposters");
        let entries = &imposters.selection.entries;
        let linked = entries.iter().filter(|e| e.cluster.is_some()).count();
        println!("{scenario}: {} imposters, {linked} linked to their instances' clusters", entries.len());
        assert!(linked * 2 >= entries.len(), "most imposters take their instance's cluster ({linked} of {})", entries.len());
        let cluster_of = |scene: u32| entries.iter().find(|e| e.scene == scene).expect("a framed imposter is placed").cluster;
        let mut out = Vec::new();
        for (name, position, yaw, pitch) in cameras(&loaded, named) {
            let mut camera = loaded.start_camera();
            camera.position = engine_point(position);
            (camera.yaw, camera.pitch) = (yaw, pitch);
            let mut walk = CameraClusterState::default();
            let visible = visible_level(&loaded.level, &loaded.scene, &camera, SIZE, false, &mut walk);
            let reached: Vec<(u8, u16)> = visible.clusters.iter().map(|c| (c.bsp, c.cluster)).collect();
            let framed = stage_instances(&halo4.frame_now(), "instance imposters");
            let region = crate::render::render_visibility::walk_region(&loaded.level, &loaded.scene, &camera, SIZE, visible.start.expect("seed"));
            assert!(!region.overflowed);
            let view = camera.view(SIZE);
            let actual: std::collections::HashSet<_> = framed.iter().copied().collect();
            assert_eq!(actual.len(), framed.len(), "a repeated cluster cannot draw a card twice");
            // Exercise the previous own-cluster rule separately as the
            // fallback when there is no usable group query.
            halo4.collect_instance_visibility(&view, None);
            let fallback = stage_instances(&halo4.frame_now(), "instance imposters");
            let mut checked = 0;
            let mut expected = std::collections::HashSet::new();
            for entry in entries {
                let shown = halo4.expected_card(&region, &view, entry).inspect(|_| checked += 1)
                    .unwrap_or_else(|| fallback.contains(&entry.scene));
                if shown { expected.insert(entry.scene); }
            }
            println!("{name}: {checked} cards checked against group listings and all box corners, {} drawn", framed.len());
            assert_eq!(actual, expected, "{name}: exact card coverage through every reached group");
            assert_eq!(checked, entries.len(), "{name}: both kit levels use the group collector");
            if game == GameId::Halo2Amp && name == "above" {
                assert!(framed.iter().any(|&s| !imposter_reached(Some(&reached), cluster_of(s))), "a neighboring cluster also lists a visible group");
            }
            // The control: the old rule, every cluster.
            let old = imposters.selection.drawn_in(&camera.view(SIZE), None);
            let unreached = old.iter().filter(|&&(s, _, _)| !imposter_reached(Some(&reached), cluster_of(s))).count();
            println!(
                "  {name}: BABOON_LEVEL_CAMERA={},{},{},{yaw},{pitch} (start {:?}, {} clusters reached): old rule {} imposters, {unreached} from unreached clusters; framed {}",
                position[0],
                position[1],
                position[2],
                visible.start,
                reached.len(),
                old.len(),
                framed.len()
            );
            for &s in &fallback {
                assert!(imposter_reached(Some(&reached), cluster_of(s)), "{name}: imposter {s} framed from unreached cluster {:?}", cluster_of(s));
                assert!(old.iter().any(|d| d.0 == s), "{name}: the walk only takes imposters away");
            }
            assert_eq!(fallback.len(), old.len() - unreached, "{name}: every reached imposter the old rule drew is framed in fallback");
            out.push((name, unreached));
        }
        Some(out)
    }

    /// Halo 4: ca_gore_valley ([`GORE_VALLEY`]).
    #[test]
    fn gore_valley_imposters_follow_the_walk() {
        let Some(unreached) = imposters_follow_the_walk(GameId::Halo4, "levels\\multi\\ca_gore_valley\\ca_gore_valley", &GORE_VALLEY) else { return };
        let best = unreached.iter().max_by_key(|(_, n)| *n).expect("cameras");
        println!("most stand-ins the walk does not reach: {} ({})", best.0, best.1);
        assert!(best.1 > 0, "control: from some camera the old rule drew stand-ins the walk does not reach");
    }

    /// H2AMP: ca_coagulation (BSP 0 of 21 clusters): above the level,
    /// outside every leaf, and from the start camera.
    #[test]
    fn coagulation_imposters_follow_the_walk() {
        let cameras = [("above", [-20.0, -17.0, 150.0], 0.0, -1.2)];
        let Some(unreached) = imposters_follow_the_walk(GameId::Halo2Amp, "levels\\sway\\ca_coagulation\\ca_coagulation", &cameras) else { return };
        let best = unreached.iter().max_by_key(|(_, n)| *n).expect("cameras");
        println!("most stand-ins the walk does not reach: {} ({})", best.0, best.1);
        assert!(best.1 > 0, "control: from some camera the old rule drew stand-ins the walk does not reach");
    }

    /// Halo 4's and H2AMP's object imposters follow the walk as their
    /// objects do: the game reaches an object, model or imposter, only
    /// through a visible cluster's object partition
    /// (`collect_objects_and_lights_from_regions` X `0x82B139C8` / M
    /// `0x140780080` / A `0x140777210`, per region cluster; the imposter
    /// pass draws the visible objects whose `compute_lod_and_alpha` byte is
    /// not 0, `s_render_type_imposter::render_object` X `0x82AA57C0`).
    /// Before, every object imposter past its distance in the frustum drew
    /// from wherever the camera stood. From each camera the frame's object
    /// imposter stage now holds exactly the old rule's less those whose
    /// object no reached cluster lists; the control: over the cameras the
    /// old rule drew some the walk does not reach. Per camera, how many;
    /// each prints its `BABOON_LEVEL_CAMERA`, and how many the walk reached
    /// only through a cluster other than the object's own (the partition's
    /// part.
    fn object_imposters_follow_the_walk(loaded: &LoadedLevel, scenario: &str, named: &[(&str, [f32; 3], f32, f32)]) -> Vec<(String, usize, usize)> {
        let halo4 = loaded.scene.halo4.as_ref().expect("a Halo 4 family level has its game part");
        let imposters = halo4.object_imposters.as_ref().expect("the level has object imposters");
        let entries = &imposters.entries;
        let own = entries.iter().filter(|e| e.cluster.is_some()).count();
        println!("{scenario}: {} object imposters, {own} with their object's cluster", entries.len());
        let index_of = |scene: u32| entries.iter().position(|e| e.scene == scene).expect("a framed object imposter is placed");
        let mut out = Vec::new();
        for (name, position, yaw, pitch) in cameras(loaded, named) {
            let mut camera = loaded.start_camera();
            camera.position = engine_point(position);
            (camera.yaw, camera.pitch) = (yaw, pitch);
            let mut walk = CameraClusterState::default();
            let visible = visible_level(&loaded.level, &loaded.scene, &camera, SIZE, false, &mut walk);
            let listed = imposters.listed.get().expect("the walk links the object partition");
            assert_eq!(listed.len(), entries.len());
            let reached: Vec<(u8, u16)> = visible.clusters.iter().map(|c| (c.bsp, c.cluster)).collect();
            let framed = stage_instances(&halo4.frame_now(), OBJECT_IMPOSTER_STAGE);
            // The control: the old rule, every cluster.
            let old = imposters.visible(&camera.view(SIZE));
            let unreached = old.iter().filter(|&&(s, _)| !imposters.reached(index_of(s), Some(&reached))).count();
            let through_partition = old.iter().filter(|&&(s, _)| imposters.reached(index_of(s), Some(&reached)) && !imposter_reached(Some(&reached), entries[index_of(s)].cluster)).count();
            println!(
                "  {name}: BABOON_LEVEL_CAMERA={},{},{},{yaw},{pitch} (start {:?}, {} clusters reached): old rule {} object imposters, {unreached} of unreached objects, {through_partition} reached only through the partition; framed {}",
                position[0],
                position[1],
                position[2],
                visible.start,
                reached.len(),
                old.len(),
                framed.len()
            );
            for &s in &framed {
                let k = index_of(s);
                assert!(listed[k].iter().any(|c| reached.contains(c)) || (listed[k].is_empty() && !reached.is_empty()), "{name}: object imposter {s} framed though the walk reached none of {:?}", listed[k]);
                assert!(old.iter().any(|d| d.0 == s), "{name}: the walk only takes object imposters away");
            }
            assert_eq!(framed.len(), old.len() - unreached, "{name}: every reached object imposter the old rule drew is framed");
            out.push((name, unreached, framed.len()));
        }
        out
    }

    /// Halo 4: ca_gore_valley ([`GORE_VALLEY`]).
    #[test]
    fn gore_valley_object_imposters_follow_the_walk() {
        let scenario = "levels\\multi\\ca_gore_valley\\ca_gore_valley";
        let Some(loaded) = load(GameId::Halo4, scenario) else { return };
        let unreached = object_imposters_follow_the_walk(&loaded, scenario, &GORE_VALLEY);
        let best = unreached.iter().max_by_key(|(_, n, _)| *n).expect("cameras");
        println!("most object imposters the walk does not reach: {} ({})", best.0, best.1);
        assert!(best.1 > 0, "control: from some camera the old rule drew object imposters the walk does not reach");
    }

    /// H2AMP: ca_sanctuary, whose plasma grenades carry imposters: the
    /// grenades' camera (`games::halo4::imposters` in Baboon) and a camera
    /// 150 wu above the start looking down.
    ///
    /// Every grenade lies in a cluster the walk reaches from its camera, so
    /// here the walk must take none away: the grenades' imposters all stay
    /// framed. The control (a camera where the walk does take object
    /// imposters away) is gore valley's ([`gore_valley_object_imposters_follow_the_walk`]);
    /// ca_sanctuary has no such camera among these.
    #[test]
    fn sanctuary_object_imposters_follow_the_walk() {
        let scenario = "levels\\sway\\ca_sanctuary\\ca_sanctuary";
        let Some(loaded) = load(GameId::Halo2Amp, scenario) else { return };
        let start = loaded.start_camera();
        let above = [start.position.x, start.position.y, start.position.z + 150.0];
        let cameras = [("grenades", [-1.96, -7.40, 4.75], 0.4, -0.05), ("above", above, 0.0, -1.2)];
        let unreached = object_imposters_follow_the_walk(&loaded, scenario, &cameras);
        let grenades = unreached.iter().find(|(name, _, _)| *name == "grenades").expect("the grenades' camera");
        assert!(grenades.2 > 0, "the grenades' camera frames their object imposters");
        assert_eq!(grenades.1, 0, "the walk reaches every grenade from the grenades' camera");
    }
}

/// TEMPORARY: what draws at a pixel of docks (the dark grating).
#[cfg(test)]
mod zz_docks_probe {
    use super::*;
    use crate::rasterizer::rasterizer_shader_definitions::StageSource;
    use crate::render::views::render_player_view::STATIC_LIGHTING;
    use crate::render::views::render_player_view::TRANSPARENT;
    use crate::main::main_game::LevelRequest;
    use crate::main::main_game::load_level;
    use crate::render::render_picking::ray_triangle;
    use crate::render::render_structure::mesh_vertex_position;
    use blam_tags::math::matrix_math::transform_point;
    use crate::render::render::vertex_kind;
    use blam_tags::game::GameId;

    #[test]
    fn zz_docks_probe() {
        let tags = super::kit_tags(GameId::Halo3);
        let scenario = std::env::var("ZZ_SCEN").unwrap_or("levels\\dlc\\docks\\docks".into());
        if !tags.join(format!("{}.scenario", scenario.replace('\\', "/"))).is_file() {
            eprintln!("skipping: set BLAM_TEST_H3EK to a Halo 3 kit's tags folder");
            return;
        }
        let request = LevelRequest { host: crate::host::test_host(), tags_root: tags, kit_root: None, game: GameId::Halo3, definitions_root: blam_tags::test_kits::definitions_root(), scenario, document: None, selection: None };
        let loaded = load_level(request).expect("the level loads");
        let scene = &loaded.scene.scene;
        let cam: Vec<f32> = std::env::var("ZZ_CAM").unwrap_or("-20.74,-1.00,0.10,0.6,0.1".into()).split(',').map(|s| s.parse().unwrap()).collect();
        let px: Vec<f32> = std::env::var("ZZ_PX").unwrap_or("530,480".into()).split(',').map(|s| s.parse().unwrap()).collect();
        let start = loaded.start_camera();
        let camera = FlyingCamera { position: engine_point([cam[0], cam[1], cam[2]]), yaw: cam[3], pitch: cam[4], ..start };
        let size = [1280u32, 720];
        let mut walk = CameraClusterState::default();
        let visible = visible_level(&loaded.level, &loaded.scene, &camera, size, false, &mut walk);
        let (y, p) = (camera.yaw, camera.pitch);
        let f = [p.cos() * y.cos(), p.cos() * y.sin(), p.sin()];
        let r = { let c = [f[1], -f[0], 0.0f32]; let l = (c[0] * c[0] + c[1] * c[1]).sqrt(); [c[0] / l, c[1] / l, 0.0] };
        let u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
        let t = (camera.fov_y * 0.5).tan();
        let (nx, ny) = ((2.0 * (px[0] + 0.5) / size[0] as f32 - 1.0) * t * size[0] as f32 / size[1] as f32, (1.0 - 2.0 * (px[1] + 0.5) / size[1] as f32) * t);
        let d: [f32; 3] = std::array::from_fn(|k| f[k] + r[k] * nx + u[k] * ny);
        let o = [cam[0], cam[1], cam[2]];
        let mut hits = Vec::new();
        for &(i, _) in &visible.visible.instances {
            let inst = &scene.instances[i as usize];
            let desc = &scene.meshes[inst.mesh.0 as usize].desc;
            for (pi, part) in desc.parts.iter().enumerate() {
                let s = part.index_start as usize;
                for tri in desc.indices[s..s + part.index_count as usize].as_chunks::<3>().0 {
                    let q: [[f32; 3]; 3] = std::array::from_fn(|k| transform_point(&inst.transform, mesh_vertex_position(desc, tri[k] as usize)));
                    if let Some(dist) = ray_triangle(o, d, q) {
                        hits.push((dist, i, pi, *tri));
                    }
                }
            }
        }
        hits.sort_by(|a, b| a.0.total_cmp(&b.0));
        hits.dedup_by_key(|h| (h.1, h.2));
        for (dist, i, pi, hit_tri) in hits.iter().take(6) {
            let inst = &scene.instances[*i as usize];
            let part = &scene.meshes[inst.mesh.0 as usize].desc.parts[*pi];
            let passes = &scene.materials[part.material.0 as usize].passes;
            let v = vertex_kind(inst.tags);
            let origin = loaded.scene.origins.get(*i as usize);
            {
                let desc = &scene.meshes[inst.mesh.0 as usize].desc;
                let stride = desc.layout.stride as usize;
                for &v in hit_tri {
                    let at = v as usize * stride;
                    let floats: Vec<f32> = desc.vertices[at..at + stride].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
                    println!("  vertex {v}: {floats:?}");
                }
            }
            println!("HIT d {dist:.2} instance {i} tags {:?} pick {:?} origin {origin:?} part {pi} kind {:?} material {:?} lighting {:?} transparent {} static {}", inst.tags, inst.pick, part.kind, part.material, inst.lighting, passes.pass(TRANSPARENT, v).is_some(), passes.pass(STATIC_LIGHTING, v).is_some());
            for entry in [TRANSPARENT, STATIC_LIGHTING] {
                if let Some(pass) = passes.pass(entry, v)
                    && let Some(stage) = pass.fragment.and_then(|id| passes.stage(id))
                        && let StageSource::Glsl { source, .. } = &stage.source
                        && let Some(dir) = std::env::var_os("ZZ_DOCKS_GLSL_DIR") {
                            let out = std::path::PathBuf::from(dir).join(format!("hit_{i}_{pi}_{}.glsl", entry.0));
                            std::fs::write(&out, source.as_bytes()).unwrap();
                            println!("  wrote {}", out.display());
                        }
            }
        }
    }
}

/// Halo 3's auto exposure through the app's path (`camera_fx::ExposureMeter`,
/// `exposure_stage`): construct (auto, 0.045 brightness, bounds −0.5…1) from
/// the user's camera out over the sea. Settled, the exposure is the game's
/// fixed point: the last surface read gives back the stops it was drawn at
/// (`clamp(e + brightness − measured)`). The bright frame settles darker
/// than the same view with nothing drawn (a dark frame, the surface
/// lower); the control: the dark frame's surface reads lower than the
/// bright one's at the same stops.
#[cfg(test)]
mod auto_exposure {
    use super::*;
    use crate::cache::cache_budget::Budget;
    use crate::cache::ResourceCaches;
    use blam_sim::render::camera_fx_settings::exposure_target;
    use crate::render::camera_fx_settings::read_exposure;
    use crate::rasterizer::rasterizer_render_targets::SceneTargets;
    use crate::main::main_game::LevelRequest;
    use crate::main::main_game::load_level;

    const SIZE: [u32; 2] = [640, 400];

    #[test]
    fn construct_settles_at_the_games_fixed_point_and_darker_than_a_dim_frame() {
        let tags = super::kit_tags(GameId::Halo3);
        let file = tags.join("levels/multi/construct/construct.scenario");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &file);
            return;
        }
        let Some(gpu) = crate::harness::device::gpu_for("construct_settles_at_the_games_fixed_point") else { return };
        let request = LevelRequest { host: crate::host::test_host(),
            tags_root: tags,
            kit_root: None,
            game: GameId::Halo3,
            definitions_root: blam_tags::test_kits::definitions_root(),
            scenario: "levels\\multi\\construct\\construct".to_owned(),
            document: None,
            selection: None,
        };
        let loaded = load_level(request).expect("construct loads");
        let halo3 = loaded.scene.halo3.as_ref().expect("a Halo 3 level");
        let camera = FlyingCamera { position: engine_point([0.54, -20.54, 7.33]), yaw: 4.71, pitch: -0.1, fov_y: 1.2, speed: 1.0 };
        let mut walk = CameraClusterState::default();
        let visible = visible_level(&loaded.level, &loaded.scene, &camera, SIZE, false, &mut walk);
        advance_level(&loaded.scene, &camera, SIZE, LevelMoment::still(0.0));
        let exposure = halo3.state.view().camera_fx.exposure;
        assert!(exposure.auto, "construct's exposure is auto");
        let view = camera.view(SIZE);
        let targets = SceneTargets::new(gpu, SIZE);
        let mut caches = ResourceCaches::new(gpu, Budget { limit_bytes: u64::MAX });
        let scene = &loaded.scene.scene;
        let measure = |dim: bool, caches: &mut ResourceCaches| {
            let mut frame = loaded.scene.frame(DebugColour::Game);
            if dim {
                // Dark: no draw stage (the cleared targets through the post
                // chain; dropping only the lit stages leaves the sky's and the
                // transparents' light, which meters brighter, not darker).
                frame.stages.retain(|s| !s.kind.is_draw());
            }
            draw_until_ready(gpu, &frame, scene, &visible.visible, caches, &view, &targets);
            read_exposure(gpu, caches, &frame, &targets)
        };
        // At the starting 0 stops, both frames' surfaces.
        let bright0 = measure(false, &mut caches).expect("the surface reads");
        let dim0 = measure(true, &mut caches).expect("the surface reads");
        println!("construct at 0 stops: bright surface {bright0:.3}, dim {dim0:.3} (log2 intensity)");
        assert!(dim0 < bright0 - 0.5, "the control: the dark frame meters lower ({dim0} vs {bright0})");

        let mut last = None;
        let settled = halo3
            .state
            .settle_exposure(|e| {
                let m = measure(false, &mut caches);
                last = m.map(|m| (e, m));
                m
            })
            .expect("auto");
        let (drawn_at, measured) = last.expect("measured");
        println!("construct settles at {settled:.3} stops (last drawn at {drawn_at:.3}, surface {measured:.3})");
        assert!((exposure_target(&exposure, drawn_at, Some(measured)) - drawn_at).abs() < 0.02, "the fixed point: the target is the stops drawn at");
        assert!((halo3.state.view().camera_fx.stops() - settled).abs() < 1e-6, "the view holds the settled stops");
        assert!(settled < 0.0, "a bright sea and sky settle darker than the starting 0 stops ({settled})");
        let dim_settled = exposure_target(&exposure, 0.0, Some(dim0));
        println!("the dim frame's target from 0 stops: {dim_settled:.3}");
        assert!(dim_settled > settled, "the dim frame settles brighter ({dim_settled} vs {settled})");
    }
}

/// The app's BSP switch (the Level card's zone set picker): a Halo 2 level
/// drawn at BSP 0, reloaded at BSP 1, then at BSP 0 again, each load
/// dropping the last before the next is made, through one set of caches.
/// Caches keyed by a decoded image's address (`<halo2 image {address}>`)
/// once handed the first load's textures to the third load's images made at
/// the freed addresses (a cube on a 2D binding: an invalid "pass textures"
/// bind group, which panicked the app at submit). Every frame runs in a
/// validation error scope and no texture is refused for its shape. With
/// `BLAM_TEST_H2EK`; `BABOON_BSP_SWITCH=<scenario path>` picks the level
/// (03a by default).
#[cfg(all(test, target_os = "macos"))]
mod bsp_switch {
    use super::*;
    use crate::cache::cache_budget::Budget;
    use crate::cache::ResourceCaches;
    use crate::rasterizer::rasterizer_render_targets::SceneTargets;
    use crate::rasterizer::rasterizer_errors::with_error_scope;
    use crate::render::render_layer_filter::LevelLayers;
    use crate::render::render_layer_filter::layered_frame;
    use crate::render::render_layer_filter::visible_level_layered;
    use crate::main::main_game::LevelRequest;
    use crate::main::main_game::load_level;
    use crate::render::render::run_frame;
    use blam_sim::scenario::scenario_zone_sets::BspSelection;

    const SIZE: [u32; 2] = [640, 400];

    #[test]
    fn switching_bsps_and_back_keeps_every_binding_valid() {
        if std::env::var_os("BLAM_TEST_H2EK").is_none() {
            eprintln!("skip: BLAM_TEST_H2EK not set");
            return;
        }
        let scenario = std::env::var("BABOON_BSP_SWITCH").unwrap_or_else(|_| "scenarios\\solo\\03a_oldmombasa\\03a_oldmombasa".to_owned());
        let Some(gpu) = crate::harness::device::gpu_for("bsp_switch") else { return };
        let targets = SceneTargets::new(gpu, SIZE);
        let mut caches = ResourceCaches::new(gpu, Budget::default());
        for bsp in [0u8, 1, 0, 1, 0] {
            let request = LevelRequest { host: crate::host::test_host(),
                tags_root: super::kit_tags(GameId::Halo2),
                kit_root: None,
                game: GameId::Halo2,
                definitions_root: blam_tags::test_kits::definitions_root(),
                scenario: scenario.clone(),
                document: None,
                selection: Some(BspSelection::SingleBsp(bsp)),
            };
            let loaded = load_level(request).expect("the level loads");
            let camera = loaded.start_camera();
            let mut state = CameraClusterState::default();
            let visible = visible_level_layered(&loaded.level, &loaded.scene, &camera, SIZE, true, &mut state, LevelLayers::ALL_ON);
            advance_level(&loaded.scene, &camera, SIZE, LevelMoment::still(0.0));
            let timed = scene_at(&loaded.scene.scene, 0.0);
            let frame = layered_frame(&loaded.scene, DebugColour::Game, LevelLayers::ALL_ON);
            let view = camera.view(SIZE);
            let mut stats = Default::default();
            for _ in 0..60 {
                stats = with_error_scope(gpu, || {
                    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("bsp switch") });
                    let stats = run_frame(gpu, &frame, &timed, &visible.visible, &mut caches, &view, &mut encoder, &targets);
                    gpu.queue.submit([encoder.finish()]);
                    stats
                })
                .unwrap_or_else(|error| panic!("BSP {bsp}: wgpu refused the frame: {error}"));
                caches.end_frame();
                if stats.draws_waiting == 0 && caches.pipelines.pending() == 0 {
                    break;
                }
                caches.pipelines.wait_idle();
            }
            gpu.wait_idle();
            println!("BSP {bsp}: {} draws, {} missing textures, {} bind groups refused, errors {:?}", stats.draws, stats.missing_textures, stats.bind_groups_refused, stats.errors);
            assert!(stats.draws > 0, "BSP {bsp} draws");
            assert_eq!(stats.bind_groups_refused, 0, "BSP {bsp}: {:?}", stats.errors);
            let refused: Vec<&String> = stats.errors.iter().filter(|e| e.contains("its binding samples")).collect();
            assert!(refused.is_empty(), "BSP {bsp}: textures of another shape than their binding: {refused:?}");
            // The level is dropped here, before the next is loaded: its
            // images' addresses are free for the next load's.
        }
    }
}

/// Cyclotron's elevator (`machines[0]`, origin 0, 16, −1.2): its model's
/// sphere (offset 0, −0.5, 2.25, radius 3.08) has its centre under the
/// shaft's floor, in no cluster. Halo 2 then locates it from its origin
/// ([`ObjectLocationRetry::Position`]) and lists it in every cluster the
/// sphere reaches, the corridor's beside the shaft among them. Before, it
/// was listed nowhere and drew only through its origin's cluster, popping
/// out while still on screen (the user's shots from 0.91, 14.61, 4.95).
/// From there, turned until it is at the screen's lower-right edge, it is
/// drawn; the control, turned away, is off screen and not drawn. With
/// `BLAM_TEST_H2EK`.
#[cfg(test)]
mod halo2_object_location {
    use super::*;
    use crate::main::main_game::LevelRequest;
    use crate::main::main_game::load_level;
    use blam_tags::math::real_math::SphereTest;
    use blam_tags::math::real_math::sphere_test;

    #[test]
    fn cyclotrons_elevator_draws_while_any_of_it_is_on_screen() {
        let tags = super::kit_tags(GameId::Halo2);
        let file = tags.join("scenarios/multi/cyclotron/cyclotron.scenario");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H2EK", &file);
            return;
        }
        let request = LevelRequest { host: crate::host::test_host(),
            tags_root: tags,
            kit_root: None,
            game: GameId::Halo2,
            definitions_root: blam_tags::test_kits::definitions_root(),
            scenario: "scenarios\\multi\\cyclotron\\cyclotron".to_owned(),
            document: None,
            selection: None,
        };
        let loaded = load_level(request).expect("cyclotron loads");
        let scene = &loaded.scene.scene;
        let elevator = (0..scene.instances.len() as u32)
            .find(|&i| {
                let instance = &scene.instances[i as usize];
                let t = &instance.transform;
                instance.tags.intersects(DrawableTags::OBJECT) && (t[9] - 0.0).abs() < 0.01 && (t[10] - 16.0).abs() < 0.01 && (t[11] + 1.2).abs() < 0.01
            })
            .expect("the elevator's instance");
        let sphere = instance_sphere(scene, elevator).expect("its sphere");
        println!("elevator instance {elevator}: sphere {sphere:?}");
        assert!(loaded.level.collision.cluster_at(loaded.level.active, engine_point(sphere.center)).is_none(), "its centre is in no cluster");
        let partition = loaded.scene.walk.objects(&loaded.level, scene);
        assert!(partition.location.contains_key(&elevator), "located from its origin");
        let size = [2460, 1568];
        let camera = |yaw: f32, pitch: f32| FlyingCamera { position: engine_point([0.91, 14.61, 4.95]), yaw, pitch, fov_y: FLYING_CAMERA_FOV_Y, speed: 1.0 };
        let drawn = |camera: &FlyingCamera| {
            let mut state = CameraClusterState::default();
            let visible = visible_level(&loaded.level, &loaded.scene, camera, size, false, &mut state);
            let on_screen = sphere_test(&camera.view(size).frustum(), &sphere) != SphereTest::Outside;
            (visible.visible.instances.iter().any(|&(i, _)| i == elevator), on_screen)
        };
        // The user's shot 278 (at the lower right) and 279 (turned a little
        // left, where it vanished).
        for yaw in [3.0, 3.05, 3.1] {
            assert_eq!(drawn(&camera(yaw, -0.25)), (true, true), "yaw {yaw}");
        }
        assert_eq!(drawn(&camera(3.05 - std::f32::consts::PI, 0.3)), (false, false), "control: turned away");
    }
}

/// 01b_spacestation's floor fire by the user's camera (75.76, −37.76, 3.71,
/// looking at about 74.9, −39.8, 3.3): it vanished whole once the floor it
/// burns on left the bottom of the screen, its flames still in view. Its
/// instance was culled by the bounds of the quads it showed when the layer
/// was built, which for a particle out of the load camera's sight is a point
/// at the set's origin. Halo 2 culls a particle location by the sphere its
/// live particles span (`c_particle_location::frame_advance`, tag_test
/// `0x68F470`; `particle_system::submit`, tool `0x815E80`, against the
/// cluster's volumes, `sub_899640`). Pitched up until the burning floor is
/// off the bottom of the screen, the fire is drawn and its location sphere
/// reaches into the view while the layer's bounds do not; the controls,
/// pitched on past the flames and turned away, are not drawn. With
/// `BLAM_TEST_H2EK`.
#[cfg(test)]
mod halo2_particle_location {
    use super::*;
    use crate::main::main_game::LevelRequest;
    use crate::main::main_game::load_level;
    use blam_tags::math::real_math::SphereTest;
    use blam_tags::math::real_math::sphere_test;

    #[test]
    fn spacestation_floor_fire_draws_while_its_flames_are_on_screen() {
        let tags = super::kit_tags(GameId::Halo2);
        let file = tags.join("scenarios/solo/01b_spacestation/01b_spacestation.scenario");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H2EK", &file);
            return;
        }
        let request = LevelRequest { host: crate::host::test_host(),
            tags_root: tags,
            kit_root: None,
            game: GameId::Halo2,
            definitions_root: blam_tags::test_kits::definitions_root(),
            scenario: "scenarios\\solo\\01b_spacestation\\01b_spacestation".to_owned(),
            document: None,
            selection: None,
        };
        let loaded = load_level(request).expect("01b loads");
        let scene = &loaded.scene.scene;
        let halo2 = loaded.scene.halo2.as_ref().expect("a Halo 2 level");
        let near = |c: [f32; 3]| ((c[0] - 74.9).powi(2) + (c[1] + 39.8).powi(2)).sqrt() < 2.5 && (c[2] - 3.3).abs() < 3.0;
        let mut fires: Vec<(u32, blam_tags::math::real_math::BoundingSphere)> = halo2
            .effect_systems
            .keys()
            .filter_map(|&instance| halo2.effect_sphere(instance).map(|sphere| (instance, sphere)))
            .filter(|(_, sphere)| near(sphere.center))
            .collect();
        fires.sort_by_key(|&(instance, _)| instance);
        for (instance, sphere) in &fires {
            println!("fire instance {instance}: location sphere {sphere:?}, layer bounds {:?}, cluster {:?}", instance_sphere(scene, *instance), scene.instances[*instance as usize].cluster);
        }
        assert!(!fires.is_empty(), "the fire's systems near the user's view");
        let size = [1280, 720];
        let camera = |yaw: f32, pitch: f32| FlyingCamera { position: engine_point([75.76, -37.76, 3.71]), yaw, pitch, fov_y: FLYING_CAMERA_FOV_Y, speed: 1.0 };
        // Toward the fire, pitched up until the floor it burns on (its
        // origin) is below the screen.
        let yaw = (-39.8f32 + 37.76).atan2(74.9 - 75.76);
        let drawn = |camera: &FlyingCamera| {
            let mut state = CameraClusterState::default();
            let visible = visible_level(&loaded.level, &loaded.scene, camera, size, false, &mut state);
            let frustum = camera.view(size).frustum();
            fires
                .iter()
                .map(|&(instance, sphere)| {
                    let layer = instance_sphere(scene, instance).expect("its layer bounds");
                    (
                        visible.visible.instances.iter().any(|&(i, _)| i == instance),
                        sphere_test(&frustum, &sphere) != SphereTest::Outside,
                        sphere_test(&frustum, &layer) != SphereTest::Outside,
                    )
                })
                .collect::<Vec<_>>()
        };
        for pitch in [-0.18f32, 0.1, 0.2, 0.5, 0.9] {
            let seen = drawn(&camera(yaw, pitch));
            println!("pitch {pitch}: (drawn, location sphere in view, layer bounds in view) {seen:?}");
        }
        // The user's view, its floor still on screen: every system drawn.
        assert!(drawn(&camera(yaw, -0.18)).iter().all(|&(drawn, _, _)| drawn), "the user's view");
        // Pitched up, the floor off the bottom: the systems whose sphere
        // still meets the view are drawn, among them some the layer's
        // bounds would have culled.
        let up = drawn(&camera(yaw, 0.2));
        assert!(up.iter().all(|&(drawn, live, _)| drawn == live), "drawn by the location sphere: {up:?}");
        assert!(up.iter().any(|&(drawn, _, layer)| drawn && !layer), "a system the layer's bounds left out is drawn: {up:?}");
        // Pitched on until the flames leave the view too: none drawn.
        let past = drawn(&camera(yaw, 0.9));
        assert!(past.iter().all(|&(drawn, _, _)| !drawn), "control: pitched past the flames: {past:?}");
        let away = drawn(&camera(yaw + std::f32::consts::PI, 0.0));
        assert!(away.iter().all(|&(drawn, _, _)| !drawn), "control: turned away: {away:?}");
    }
}

/// H3-ORBS: the live view's post chain while it turns. On 040_voi (zone set
/// 2, faa_lakea, bsp 040_bsp_010 cluster 0) the user saw a row of soft
/// glows held at the same pixels whatever the camera looked at: the bloom
/// of a view drawn earlier. The live view meters its exposure every frame,
/// and Halo 3's bloom threshold held the exposure in its source, so each
/// frame asked for a new threshold pipeline and, finding it pending, left
/// the bloom source as an earlier frame drew it.
#[cfg(all(test, target_os = "macos"))]
mod live_post {
    use super::*;
    use crate::cache::cache_budget::Budget;
    use crate::cache::ResourceCaches;
    use crate::rasterizer::rasterizer_render_targets::SceneTargets;
    use crate::rasterizer::rasterizer_readback::read_back_rgba8;
    use crate::render::render_layer_filter::LevelLayers;
    use crate::render::render_layer_filter::layered_frame;
    use crate::render::render_layer_filter::visible_level_layered;
    use crate::main::main_game::LevelRequest;
    use crate::main::main_game::load_level;
    use crate::render::render::run_frame;

    const SIZE: [u32; 2] = [640, 360];

    /// The camera at the user's place, looking along `yaw` and `pitch`.
    fn at(loaded: &crate::main::main_game::LoadedLevel, yaw: f32, pitch: f32) -> FlyingCamera {
        let mut camera = loaded.start_camera();
        camera.position = RealPoint3d { x: 23.15, y: -97.16, z: -0.73 };
        camera.yaw = yaw;
        camera.pitch = pitch;
        camera
    }

    /// Two views from the user's place drawn until built, then live frames
    /// turning between them while the meter moves the exposure (a fiftieth
    /// of a stop a frame): no live frame asks for a new pipeline or waits on
    /// one, and the last is the picture its view draws once everything is
    /// built (no earlier frame's bloom held in it). The controls: the
    /// threshold's constant is another value every frame (written into its
    /// source, as it was, every frame was a new shader), and the two views'
    /// pictures differ, so the comparison sees whose picture it is.
    #[test]
    fn a_turning_live_view_asks_for_no_new_pipelines_as_its_exposure_moves() {
        let root = super::kit_tags(GameId::Halo3);
        let file = root.join("levels/solo/040_voi/040_voi.scenario");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_H3EK", &file);
            return;
        }
        let Some(gpu) = crate::harness::device::gpu_for("a_turning_live_view_asks_for_no_new_pipelines_as_its_exposure_moves") else { return };
        let loaded = load_level(LevelRequest { host: crate::host::test_host(),
            tags_root: root,
            kit_root: None,
            game: GameId::Halo3,
            definitions_root: blam_tags::test_kits::definitions_root(),
            scenario: "levels\\solo\\040_voi\\040_voi".to_owned(),
            document: None,
            selection: Some(blam_sim::scenario::scenario_zone_sets::BspSelection::ZoneSet(2)),
        })
        .expect("040_voi loads");
        let halo3 = loaded.scene.halo3.as_ref().expect("a Halo 3 level");
        let mut caches = ResourceCaches::new(gpu, Budget::default());
        let targets = SceneTargets::new(gpu, SIZE);
        let mut walk = CameraClusterState::default();
        // One frame from `camera`: drawn once (a live frame), or until every
        // pipeline is built; its picture.
        let mut draw = |caches: &mut ResourceCaches, camera: &FlyingCamera, settle: bool| {
            let visible = visible_level_layered(&loaded.level, &loaded.scene, camera, SIZE, false, &mut walk, LevelLayers::ALL_ON);
            advance_level(&loaded.scene, camera, SIZE, LevelMoment::still(0.0));
            let timed = scene_at(&loaded.scene.scene, 0.0);
            let frame = layered_frame(&loaded.scene, DebugColour::Game, LevelLayers::ALL_ON);
            let view = camera.view(SIZE);
            let stats = if settle {
                draw_until_ready(gpu, &frame, &timed, &visible.visible, caches, &view, &targets)
            } else {
                let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("live frame") });
                let stats = run_frame(gpu, &frame, &timed, &visible.visible, caches, &view, &mut encoder, &targets);
                gpu.queue.submit([encoder.finish()]);
                caches.end_frame();
                stats
            };
            (read_back_rgba8(gpu, &targets.ldr), stats)
        };
        let differing = |a: &[u8], b: &[u8]| a.chunks(4).zip(b.chunks(4)).filter(|(x, y)| x.iter().zip(*y).any(|(p, q)| p.abs_diff(*q) > 2)).count();
        // The hall ahead, and the floor behind.
        let views = [at(&loaded, 0.0, 0.0), at(&loaded, 2.0, -0.6)];
        // The first view drawn walks the camera's cluster, whose camera fx
        // the view then holds (040_voi's `voi_camera`: auto exposure within
        // 0.5..5 stops, anti-bloom 0.2). Then the meter settled three stops
        // up (a surface that much darker than the target brightness, then
        // on it), as the lit hall's meter holds it (5 stops settled): above
        // 0 stops the threshold follows the exposure (`2^(S·anti_bloom)`, at
        // least 1).
        draw(&mut caches, &views[0], true);
        let brightness = halo3.state.view().camera_fx.exposure.brightness;
        let mut under = true;
        halo3.state.settle_exposure(|_| {
            let measured = if under { brightness - 3.0 } else { brightness };
            under = false;
            Some(measured)
        });
        let start = halo3.state.view().camera_fx;
        println!("exposure {} stops (bounds {}..{}, auto {}), anti-bloom {}", start.stops(), start.exposure.min, start.exposure.max, start.exposure.auto, start.anti_bloom);
        assert!(start.exposure.auto && start.stops() > 0.5 && start.anti_bloom > 0.0, "the threshold follows this view's exposure");
        let (first, _) = draw(&mut caches, &views[0], true);
        let (second, _) = draw(&mut caches, &views[1], true);
        let warmed = caches.pipelines.len();
        let (mut thresholds, mut stops) = (std::collections::HashSet::new(), std::collections::HashSet::new());
        let mut last = None;
        const LIVE: usize = 8;
        for k in 0..LIVE {
            // The meter's step: a measurement a fiftieth of a stop over the
            // target brightness, then on it.
            let mut over = true;
            halo3.state.settle_exposure(|_| {
                let measured = if over { brightness + 0.02 } else { brightness };
                over = false;
                Some(measured)
            });
            let values = halo3.state.view().camera_fx;
            stops.insert(values.stops().to_bits());
            thresholds.insert(format!("{:?}", values.post_chain().threshold.constants));
            let camera = &views[k % 2];
            let (picture, stats) = draw(&mut caches, camera, false);
            assert_eq!(stats.draws_waiting, 0, "live frame {k} waits on a pipeline: {:?}", stats.errors);
            last = Some((k % 2, picture));
        }
        let live_pipelines = caches.pipelines.len();
        let (view, live) = last.expect("live frames");
        let (built, _) = draw(&mut caches, &views[view], true);
        let (stale, apart) = (differing(&live, &built), differing(&first, &second));
        println!(
            "pipelines: {warmed} warmed, {live_pipelines} after {LIVE} live frames; {} threshold constants; the last live frame differs from its view built at {stale} pixels, the two views at {apart}",
            thresholds.len()
        );
        assert_eq!(stops.len(), LIVE, "the meter moved the exposure every frame");
        assert_eq!(live_pipelines, warmed, "the live frames asked for no new pipeline");
        assert_eq!(thresholds.len(), LIVE, "control: the threshold's constant moved every frame");
        assert!(apart > (SIZE[0] * SIZE[1] / 10) as usize, "control: the two views differ ({apart} pixels)");
        assert!(stale * 1000 < (SIZE[0] * SIZE[1]) as usize, "the last live frame is its own view's picture ({stale} pixels differ)");
    }
}

/// ZAN-FOAM: every texture LOD bias member a level's material passes read
/// is written (`TranslateOptions::lod_bias`).
#[cfg(test)]
mod lod_bias_walk {
    use super::DebugColour;
    use blam_sim::bitmaps::bitmap_images::LodBias;
    use blam_sim::render_methods::render_method_types::LOD_BIAS_SUFFIX;
    use crate::harness::device;
    use crate::main::main_game::LevelRequest;
    use crate::main::main_game::LoadedLevel;
    use crate::main::main_game::load_level;
    use crate::render_methods::render_method_submit::DrawContext;
    use crate::render::render::vertex_kind;
    use blam_tags::game::GameId;
    use blam_shade::interface::UniformMember;
    use std::sync::Arc;

    const SIZE: [u32; 2] = [1476, 946];

    fn load(game: GameId, scenario: &str, test: &str) -> Option<Arc<LoadedLevel>> {
        let tags = super::kit_tags(game);
        let file = tags.join(format!("{}.scenario", scenario.replace('\\', "/")));
        if !file.exists() {
            super::skip_missing_kit_file(game.as_str(), &file);
            return None;
        }
        device::gpu_for(test)?;
        let request = LevelRequest { host: crate::host::test_host(),
            tags_root: tags,
            kit_root: None,
            game,
            definitions_root: blam_tags::test_kits::definitions_root(),
            scenario: scenario.to_owned(),
            document: None,
            selection: None,
        };
        Some(load_level(request).expect("the level loads"))
    }

    /// The bias members of `members` in `bytes` that do not hold what
    /// `biases` gives at `height` (0 for a texture the material does not own:
    /// the engine's own, which the game binds unbiased), as `(member, read,
    /// wanted)`; and how many were checked and how many want a bias.
    fn unwritten(members: &[UniformMember], bytes: &[u8], biases: &[(String, LodBias)], height: u32) -> (Vec<(String, f32, f32)>, usize, usize) {
        let mut wrong = Vec::new();
        let (mut checked, mut biased) = (0, 0);
        for member in members {
            let Some(texture) = member.name.strip_suffix(LOD_BIAS_SUFFIX) else { continue };
            let wanted = biases.iter().find(|(uniform, _)| uniform == texture).map_or(0.0, |(_, bias)| bias.at(height));
            let at = member.offset as usize;
            let read = bytes.get(at..at + 4).map_or(f32::NAN, |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
            checked += 1;
            biased += usize::from(wanted != 0.0);
            if read != wanted {
                wrong.push((member.name.clone(), read, wanted));
            }
        }
        (wrong, checked, biased)
    }

    /// Every instance part, over every entry the level's frame draws, whose
    /// pass reads bias members: their blocks as the material writes them
    /// for the start camera. `(label, members, block, biases)`.
    #[allow(clippy::type_complexity, reason = "a one-off type, spelled where it is used")]
    fn blocks(loaded: &LoadedLevel) -> Vec<(String, Vec<UniformMember>, Vec<u8>, Vec<(String, LodBias)>)> {
        let scene = &loaded.scene.scene;
        let view = loaded.start_camera().view(SIZE);
        let frame = loaded.scene.frame(DebugColour::Game);
        let mut entries: Vec<(&'static str, crate::render_methods::render_method_submit::EntryName)> = Vec::new();
        for stage in &frame.stages {
            if !entries.iter().any(|(_, entry)| *entry == stage.entry) {
                entries.push((stage.name, stage.entry));
            }
        }
        let mut out = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for (index, instance) in scene.instances.iter().enumerate() {
            let desc = &scene.meshes[instance.mesh.0 as usize].desc;
            for (part_index, part) in desc.parts.iter().enumerate() {
                let passes = &scene.materials[part.material.0 as usize].passes;
                for &(stage, entry) in &entries {
                    let Some(pass) = passes.pass(entry, vertex_kind(instance.tags)) else { continue };
                    let Some(members) = pass.interface.as_ref().and_then(|i| i.block.as_ref()).map(|block| block.members.clone()) else { continue };
                    if !members.iter().any(|member| member.name.ends_with(LOD_BIAS_SUFFIX)) {
                        continue;
                    }
                    // One block per material, entry and vertex kind.
                    if !seen.insert((part.material.0, entry, vertex_kind(instance.tags))) {
                        continue;
                    }
                    let instances = [index as u32];
                    let draw = DrawContext { stage, view: &view, scene, instance: index as u32, instances: &instances, mesh: instance.mesh, part: part_index as u32, pass: &pass };
                    // As the executor takes it: a game pass's whole block
                    // (`draw_block`), else the material's own part, whose
                    // members its writer puts at their offsets.
                    let bytes = passes.draw_block(entry, &draw).unwrap_or_else(|| passes.draw_uniforms(entry, &draw));
                    assert!(!bytes.is_empty(), "instance {index} part {part_index} {entry:?}: no block written");
                    out.push((format!("instance {index} part {part_index} material {} {entry:?}", part.material.0), members, bytes, passes.lod_biases()));
                }
            }
        }
        out
    }

    /// With the H2AMP and Reach kits and a GPU: in ca_zanzibar and
    /// 20_sword_slayer, every bias member of every material pass the start
    /// camera's frame draws holds its texture's bias (the game's
    /// `MipLODBias`: H2AMP sapien 0x140C269C0, Reach tool 0x14119C7E0), and
    /// some want one (Reach's mode 10, H2AMP's sharpened maps). The control:
    /// a real block with one biased member zeroed, as a writer that left it,
    /// is caught, that member alone.
    #[test]
    fn every_lod_bias_member_of_a_levels_passes_is_written() {
        for (game, scenario) in [(GameId::Halo2Amp, "levels\\sway\\ca_zanzibar\\ca_zanzibar"), (GameId::HaloReach, "levels\\multi\\20_sword_slayer\\20_sword_slayer")] {
            let Some(loaded) = load(game, scenario, "every_lod_bias_member_of_a_levels_passes_is_written") else { continue };
            let blocks = blocks(&loaded);
            let (mut checked, mut biased) = (0, 0);
            let mut wrong = Vec::new();
            for (label, members, bytes, biases) in &blocks {
                let (found, c, b) = unwritten(members, bytes, biases, SIZE[1]);
                checked += c;
                biased += b;
                wrong.extend(found.into_iter().map(|(member, read, wanted)| format!("{label} {member}: {read} (want {wanted})")));
            }
            println!("{game:?} {scenario}: {} blocks, {checked} bias members, {biased} biased, {} wrong", blocks.len(), wrong.len());
            for line in wrong.iter().take(20) {
                println!("  {line}");
            }
            assert!(checked > 0, "{scenario}: no pass reads a bias member");
            assert!(biased > 0, "{scenario}: no texture wants a bias");
            assert!(wrong.is_empty(), "{scenario}: {} bias members unwritten or wrong", wrong.len());
            // Control: one biased member zeroed is caught, alone.
            let wants_bias = |members: &[UniformMember], biases: &[(String, LodBias)]| {
                members.iter().find(|member| {
                    member.name.strip_suffix(LOD_BIAS_SUFFIX).is_some_and(|texture| biases.iter().any(|(uniform, bias)| uniform == texture && bias.at(SIZE[1]) != 0.0))
                }).cloned()
            };
            let (label, members, bytes, biases, member) = blocks
                .iter()
                .find_map(|(label, members, bytes, biases)| wants_bias(members, biases).map(|member| (label, members, bytes, biases, member)))
                .expect("a block with a biased member");
            let target = member.name.clone();
            let mut zeroed = bytes.clone();
            zeroed[member.offset as usize..member.offset as usize + 4].copy_from_slice(&0f32.to_le_bytes());
            let (caught, _, _) = unwritten(members, &zeroed, biases, SIZE[1]);
            assert_eq!(caught.len(), 1, "control: {label}'s zeroed {target} is caught alone: {caught:?}");
        }
    }
}

/// FRAME-PERF: where a live level view's frame time goes.
///
/// The panel's per-frame path ((Baboon's `host::panel`)) drawn the way
/// the app draws it: the walk (`visible_level_layered`, run whenever the
/// camera moves), the stepped layers (`advance_level`), the frame
/// (`layered_frame`) and the executor (`run_frame`: plan, prepare, record),
/// then the GPU. Each frame's CPU stages are timed, the GPU's passes by
/// timestamp queries where the adapter has them, and the frame's counts
/// (draws, instances, pipeline switches, bind groups, bytes written)
/// printed. A measurement, not a test: nothing is asserted.
#[cfg(all(test, target_os = "macos"))]
mod frame_perf {
    use std::collections::HashMap;
    use std::time::Instant;

    use blam_sim::camera::flying_camera::FlyingCamera;
    use crate::cache::cache_budget::Budget;
    use crate::cache::ResourceCaches;
    use crate::rasterizer::rasterizer::Gpu;
    use crate::rasterizer::rasterizer_render_targets::SceneTargets;
    use crate::render::render_layer_filter::LevelLayers;
    use crate::render::render_layer_filter::layered_frame;
    use crate::render::render_layer_filter::visible_level_layered;
    use crate::render::render_debug_structure::DebugColour;
    use crate::render::render::LevelMoment;
    use crate::render::render::advance_level;
    use crate::render::render::draw_until_ready;
    use crate::render::render::scene_at;
    use crate::main::main_game::LevelRequest;
    use crate::main::main_game::LoadedLevel;
    use crate::main::main_game::load_level;
    use crate::render::render_structure::starting_camera;
    use crate::render::render::FRAME_CACHES_OFF;
    use crate::render::render::STAGE_TIMER;
    use crate::render::render::StageTimer;
    use crate::rasterizer::rasterizer_readback::read_back_rgba8;
    use crate::render::render::FrameStats;
    use crate::render::render::run_frame;
    use blam_sim::visibility::visibility_collection::CameraClusterState;
    use blam_tags::game::GameId;

    /// Timestamps the query set holds: two per render pass.
    const QUERIES: u32 = 1024;

    fn load(game: GameId, scenario: &str, selection: Option<blam_sim::scenario::scenario_zone_sets::BspSelection>) -> std::sync::Arc<LoadedLevel> {
        load_level(LevelRequest { host: crate::host::test_host(),
            tags_root: super::kit_tags(game),
            kit_root: None,
            game,
            definitions_root: blam_tags::test_kits::definitions_root(),
            scenario: scenario.to_owned(),
            document: None,
            selection,
        })
        .expect("the level loads")
    }

    fn percentile(values: &[f64], p: f64) -> f64 {
        if values.is_empty() {
            return 0.0;
        }
        let mut sorted = values.to_vec();
        sorted.sort_by(f64::total_cmp);
        sorted[((sorted.len() - 1) as f64 * p).round() as usize]
    }

    /// The cameras: `BABOON_PERF_CAMERAS="x,y,z,yaw,pitch;..."`, else the
    /// overview (above the structure) and the start (the first spawn).
    fn cameras(loaded: &LoadedLevel) -> Vec<(String, FlyingCamera)> {
        let start = loaded.start_camera();
        if let Ok(spec) = std::env::var("BABOON_PERF_CAMERAS") {
            return spec
                .split(';')
                .filter(|s| !s.trim().is_empty())
                .map(|one| {
                    let v: Vec<f32> = one.split(',').map(|n| n.trim().parse().expect("a number")).collect();
                    let mut camera = start;
                    camera.position.x = v[0];
                    camera.position.y = v[1];
                    camera.position.z = v[2];
                    camera.yaw = v[3];
                    camera.pitch = v[4];
                    (one.trim().to_owned(), camera)
                })
                .collect();
        }
        if let Ok(count) = std::env::var("BABOON_PERF_LOCATIONS") {
            use blam_sim::physics::collisions::LeafLocator;
            // Sample actual occupied leaves, including BSPs far from the
            // scenario's initial player spawn. Face back through the portal.
            let count: usize = count.parse().expect("locations per BSP");
            let mut result = Vec::new();
            let level = &loaded.level;
            for bsp in &level.portals.bsps {
                let mut seen = std::collections::HashSet::new();
                let mut locations = Vec::new();
                let mut add = |camera: FlyingCamera| {
                    if let Some(hit) = level.collision.cluster_at(level.active, camera.position)
                        && hit.bsp == bsp.index && seen.insert(hit.cluster)
                    {
                        locations.push((hit.cluster, camera));
                    }
                };
                add(start);
                for p in &bsp.portals {
                    if p.flags.no_way { continue; }
                    for sign in [1.0, -1.0] {
                        let mut camera = start;
                        camera.position = p.centroid;
                        camera.position.x += sign * p.plane.i * 0.8;
                        camera.position.y += sign * p.plane.j * 0.8;
                        camera.position.z += sign * p.plane.k * 0.8;
                        camera.yaw = (-sign * p.plane.j).atan2(-sign * p.plane.i);
                        camera.pitch = -0.08;
                        add(camera);
                    }
                }
                for c in &bsp.clusters {
                    if let Some(bounds) = c.bounds {
                        let mut camera = start;
                        [camera.position.x, camera.position.y, camera.position.z] = bounds.map(|b| (b.lower + b.upper) * 0.5);
                        add(camera);
                        // A portal-free cluster's box can describe the solid
                        // set piece, with the camera leaf around it (Halo 2
                        // Delta Approach, bsp_x05). Try its sides as well.
                        if bsp.portals.is_empty() {
                            camera.pitch = 0.0;
                            for (x, yaw) in [(bounds[0].lower - 1.0, 0.0), (bounds[0].upper + 1.0, std::f32::consts::PI)] {
                                camera.position.x = x;
                                camera.yaw = yaw;
                                add(camera);
                            }
                        }
                    }
                }
                let n = locations.len().min(count);
                for k in 0..n {
                    let (cluster, camera) = locations[k * locations.len() / n];
                    let p = camera.position;
                    println!("location bsp={} cluster={cluster} pose={},{},{},{},{}", bsp.index, p.x, p.y, p.z, camera.yaw, camera.pitch);
                    result.push((format!("b{}c{cluster}", bsp.index), camera));
                }
            }
            assert!(!result.is_empty(), "no occupied camera leaf in selection");
            return result;
        }
        vec![("overview".to_owned(), starting_camera(&loaded.scene.scene)), ("start".to_owned(), start)]
    }

    /// Resolve the frame's timestamps, wait for the GPU, and read them:
    /// per pass, its stage and its GPU microseconds, and the frame's span
    /// (the first pass's start to the last pass's end, microseconds): on a
    /// tiler passes overlap, so their sum overstates the frame.
    fn read_timestamps(gpu: &Gpu, set: &wgpu::QuerySet, names: &[&'static str], encoder: wgpu::CommandEncoder) -> (Vec<(&'static str, f64)>, f64) {
        let mut encoder = encoder;
        let count = names.len() as u32 * 2;
        let bytes = u64::from(count.max(2)) * 8;
        let resolve = gpu.device.create_buffer(&wgpu::BufferDescriptor { label: Some("perf resolve"), size: bytes, usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let read = gpu.device.create_buffer(&wgpu::BufferDescriptor { label: Some("perf read"), size: bytes, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        if count > 0 {
            encoder.resolve_query_set(set, 0..count, &resolve, 0);
            encoder.copy_buffer_to_buffer(&resolve, 0, &read, 0, bytes);
        }
        gpu.queue.submit([encoder.finish()]);
        if count == 0 {
            let _ = gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(std::time::Duration::from_secs(10)) });
            return (Vec::new(), 0.0);
        }
        read.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(std::time::Duration::from_secs(10)) });
        let data = read.slice(..).get_mapped_range().expect("the timestamps' bytes");
        let ticks: Vec<u64> = data.chunks(8).map(|c| u64::from_le_bytes(c.try_into().expect("eight bytes"))).collect();
        drop(data);
        read.unmap();
        let period = f64::from(gpu.queue.get_timestamp_period());
        let first = ticks.iter().step_by(2).copied().filter(|&t| t > 0).min().unwrap_or(0);
        let last = ticks.iter().skip(1).step_by(2).copied().max().unwrap_or(0);
        let span = last.saturating_sub(first) as f64 * period / 1000.0;
        (names.iter().enumerate().map(|(i, name)| (*name, ticks[2 * i + 1].saturating_sub(ticks[2 * i]) as f64 * period / 1000.0)).collect(), span)
    }

    #[derive(Default)]
    struct Samples {
        walk: Vec<f64>,
        advance: Vec<f64>,
        frame: Vec<f64>,
        plan: Vec<f64>,
        prepare: Vec<f64>,
        record: Vec<f64>,
        run: Vec<f64>,
        cpu: Vec<f64>,
        gpu_wait: Vec<f64>,
        gpu_passes: Vec<f64>,
        gpu_span: Vec<f64>,
        passes: HashMap<&'static str, Vec<f64>>,
    }

    fn line(name: &str, values: &[f64]) -> String {
        format!("{name} {:.2}/{:.2}", percentile(values, 0.5), percentile(values, 0.95))
    }

    /// `BABOON_PERF=<game>:<scenario>[@<bsp>|@z<zone>]`: the level drawn from each
    /// camera (`BABOON_PERF_LOCATIONS=N` samples N distinct leaves per BSP)
    /// for `BABOON_PERF_FRAMES` (120) frames once built, the clock
    /// stepping 1/60 s a frame. `BABOON_PERF_MOVE=1`: the camera turns a
    /// little each frame, so the walk runs every frame (a flying camera);
    /// else it runs once (a still camera, as the panel keys it).
    /// `BABOON_PERF_SIZE=<w>x<h>` (2460x1568, the user's view).
    /// `BABOON_PERF_NATIVE=1` uses the viewport's HDR target selection.
    /// `BABOON_PERF_GAME_FOV=1` uses the game's default horizontal FOV.
    /// `BABOON_PERF_TURN` sweeps this many radians to either side.
    /// `BABOON_PERF_HASH=1` fingerprints the warm and final LDR pictures
    /// outside the sample interval for comparisons using the same toolchain.
    /// `BABOON_PERF_COMPARE=campaign` replays the same steps on two independent
    /// levels, alternating which goes first, and checks visibility and pixels.
    /// `BABOON_PERF_BUFFERS=1` also compares raw HDR, depth and stencil.
    /// `BABOON_PERF_TRAVEL=2` moves two world units forward and back during
    /// the paired turn, crossing the portal for the near-portal cameras.
    /// Prints, per camera, the median/p95 milliseconds of each stage and
    /// the frame's counts.
    #[test]
    fn level_frame_perf() {
        let Ok(wanted) = std::env::var("BABOON_PERF") else {
            eprintln!("skip: BABOON_PERF not set");
            return;
        };
        let (game, scenario) = wanted.split_once(':').expect("<game id>:<scenario path>");
        let (scenario, selection) = match scenario.split_once('@') {
            Some((s, zone)) if zone.starts_with('z') => (s, Some(blam_sim::scenario::scenario_zone_sets::BspSelection::ZoneSet(zone[1..].parse().expect("a zone index")))),
            Some((s, bsp)) => (s, Some(blam_sim::scenario::scenario_zone_sets::BspSelection::SingleBsp(bsp.parse().expect("a BSP index")))),
            None => (scenario, None),
        };
        let game = GameId::ALL.iter().copied().find(|g| format!("{g:?}") == game).expect("a game id");
        let frames: usize = std::env::var("BABOON_PERF_FRAMES").ok().and_then(|n| n.parse().ok()).unwrap_or(120);
        let moving = std::env::var("BABOON_PERF_MOVE").is_ok_and(|v| v == "1");
        let size: [u32; 2] = std::env::var("BABOON_PERF_SIZE")
            .ok()
            .and_then(|s| s.split_once('x').and_then(|(w, h)| Some([w.trim().parse().ok()?, h.trim().parse().ok()?])))
            .unwrap_or([2460, 1568]);
        let Some(gpu) = crate::harness::device::gpu_for("level_frame_perf") else { return };
        let timed_gpu = gpu.has(wgpu::Features::TIMESTAMP_QUERY);
        let loaded = load(game, scenario, selection);
        println!("selection {:?} active {:?} loaded {:?} available {} BSPs, zones {:?}", loaded.level.selection, loaded.level.active,
            loaded.level.bsps.iter().map(|b| b.index).collect::<Vec<_>>(), loaded.level.scenario.bsps.len(),
            loaded.level.scenario.zone_sets.iter().map(|z| (&z.name, z.bsps.0)).collect::<Vec<_>>());
        if let Some(expected) = selection {
            assert_eq!(loaded.level.selection, expected);
            assert!(!loaded.level.active.is_empty());
        }
        println!("perf {wanted}: loaded in {:.2} s; {} instances, {} meshes, {} materials; size {size:?}, moving {moving}, GPU timestamps {timed_gpu}", loaded.elapsed.as_secs_f64(), loaded.scene.scene.instances.len(), loaded.scene.scene.meshes.len(), loaded.scene.scene.materials.len());
        use crate::render::render::FRAME_PART_OFF;
        // A second load keeps view-dependent material, particle, fog, and
        // portal state independent. A second target alone would share all
        // those, and one ResourceCaches would also share frame textures.
        static COMPARE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        let comparison = std::env::var("BABOON_PERF_COMPARE").ok().map(|mode| {
            let off = COMPARE.get_or_init(|| mode).as_str();
            let off = if off.starts_with("campaign_") { off } else { "campaign" };
            FRAME_PART_OFF.set(Some(off));
            let control = load(game, scenario, selection);
            FRAME_PART_OFF.set(None);
            (off, control)
        });
        let mut caches = ResourceCaches::new(gpu, Budget::default());
        let mut control_caches = comparison.as_ref().map(|_| ResourceCaches::new(gpu, Budget::default()));
        let layers = LevelLayers::ALL_ON;
        let mut time = 0.0f32;
        let turn = std::env::var("BABOON_PERF_TURN").ok().and_then(|s| s.parse::<f32>().ok());
        for (name, mut base) in cameras(&loaded) {
            if std::env::var("BABOON_PERF_GAME_FOV").is_ok_and(|v| v == "1") {
                use blam_sim::render::render_cameras::{default_horizontal_fov_degrees, game_vertical_fov};
                base.fov_y = game_vertical_fov(game, default_horizontal_fov_degrees(game), size[0] as f32 / size[1].max(1) as f32);
            }
            let make_targets = |frame: &_| if std::env::var("BABOON_PERF_NATIVE").is_ok_and(|v| v == "1") {
                SceneTargets::for_frame(gpu, size, frame)
            } else { SceneTargets::new(gpu, size) };
            if let Some((control, old)) = &comparison {
                // Same simulation tick, same selected BSPs, both orders.
                // Settle newly encountered resources outside the timed pair.
                // This measures CPU construction, not queued frame throughput.
                let mut costs = [Samples::default(), Samples::default()];
                let mut saved_draws = 0i64;
                let mut counts = [[0u64; 7]; 2];
                let buffers = std::env::var_os("BABOON_PERF_BUFFERS").is_some();
                let travel = std::env::var("BABOON_PERF_TRAVEL").map_or(0.0, |v| v.parse::<f32>().expect("travel distance"));
                let mut last_start = None;
                let mut crossings = 0;
                let mut lanes = [(Some(*control), old, control_caches.as_mut().unwrap()), (None, &loaded, &mut caches)]
                    .map(|(off, loaded, caches)| {
                        FRAME_PART_OFF.set(off);
                        let mut state = CameraClusterState::default();
                        let visible = visible_level_layered(&loaded.level, &loaded.scene, &base, size, false, &mut state, layers);
                        advance_level(&loaded.scene, &base, size, LevelMoment::still(time));
                        let timed = scene_at(&loaded.scene.scene, time);
                        let frame = layered_frame(&loaded.scene, DebugColour::Game, layers);
                        let targets = make_targets(&frame);
                        let scratch = make_targets(&frame);
                        draw_until_ready(gpu, &frame, &timed, &visible.visible, caches, &base.view(size), &scratch);
                        FRAME_PART_OFF.set(None);
                        (off, loaded, caches, state, timed, targets, scratch, Vec::new())
                    });
                for k in 0..frames {
                    let mut camera = base;
                    let phase = std::f32::consts::TAU * k as f32 / frames as f32;
                    camera.yaw += turn.unwrap_or(0.3) * phase.sin();
                    if travel != 0.0 {
                        let distance = travel * (1.0 - phase.cos()) * 0.5;
                        let [x, y, z] = base.forward();
                        camera.position.x += distance * x;
                        camera.position.y += distance * y;
                        camera.position.z += distance * z;
                    }
                    let view = camera.view(size);
                    time += 1.0 / 60.0;
                    let mut reference = None;
                    for side in [k % 2, 1 - k % 2] {
                        let (off, loaded, caches, state, timed, targets, scratch, scratch_extra) = &mut lanes[side];
                        FRAME_PART_OFF.set(*off);
                        let started = Instant::now();
                        let visible = visible_level_layered(&loaded.level, &loaded.scene, &camera, size, false, state, layers);
                        let walk = started.elapsed();
                        advance_level(&loaded.scene, &camera, size, LevelMoment { time, dt: 1.0 / 60.0 });
                        timed.constants.view.time = time;
                        let frame = layered_frame(&loaded.scene, DebugColour::Game, layers);
                        let logic = started.elapsed();
                        std::mem::swap(&mut caches.meshes.frame.targets, scratch_extra);
                        let ready = draw_until_ready(gpu, &frame, timed, &visible.visible, caches, &view, scratch);
                        std::mem::swap(&mut caches.meshes.frame.targets, scratch_extra);
                        assert!(ready.errors.is_empty() && ready.draws_waiting == 0 && !ready.picture_held, "{name} {k} {off:?} {ready:?}");
                        let mut encoder = gpu.device.create_command_encoder(&Default::default());
                        let rendering = Instant::now();
                        let stats = run_frame(gpu, &frame, timed, &visible.visible, caches, &view, &mut encoder, targets);
                        let command = encoder.finish();
                        let cpu = logic + rendering.elapsed();
                        FRAME_PART_OFF.set(None);
                        gpu.queue.submit([command]);
                        caches.end_frame();
                        assert!(stats.errors.is_empty() && stats.draws > 0 && stats.draws_waiting == 0 && !stats.picture_held, "{name} {k} {off:?} {stats:?}");
                        let pixels = read_back_rgba8(gpu, &targets.ldr);
                        if side == 1 && let Some(current) = visible.start
                            && last_start.replace(current).is_some_and(|old| old != current)
                        {
                            crossings += 1;
                        }
                        let mut extra = Vec::new();
                        if buffers {
                            use crate::rasterizer::rasterizer_readback::read_back;
                            use wgpu::TextureAspect::{All, DepthOnly, StencilOnly};
                            extra.push(("hdr", read_back(gpu, &targets.hdr.texture, All, 0, 0).unwrap()));
                            extra.push(("depth", read_back(gpu, &targets.depth.texture, DepthOnly, 0, 0).unwrap()));
                            if targets.depth.format.has_stencil_aspect() {
                                extra.push(("stencil", read_back(gpu, &targets.depth.texture, StencilOnly, 0, 0).unwrap()));
                            }
                        }
                        if let Some((clusters, instances, other, previous)) = reference.take() {
                            assert_eq!(visible.clusters, clusters);
                            assert_eq!(visible.visible.instances, instances);
                            let other: Vec<u8> = other;
                            assert_eq!(differing(&pixels, &other), 0, "{wanted} {name} step {k} max delta {}", largest_difference(&pixels, &other));
                            let previous: Vec<_> = previous;
                            assert_eq!(extra.len(), previous.len());
                            for ((label, bytes), (_, other)) in extra.iter().zip(&previous) {
                                assert!(bytes == other, "{wanted} {name} step {k}: {label} mismatch");
                            }
                        } else {
                            reference = Some((visible.clusters, visible.visible.instances, pixels, extra));
                        }
                        saved_draws += if side == 0 { i64::from(stats.draws) } else { -i64::from(stats.draws) };
                        for (sum, value) in counts[side].iter_mut().zip([u64::from(stats.stages), u64::from(stats.draws), stats.triangles,
                            stats.uniform_bytes, u64::from(stats.bind_groups_made), u64::from(stats.uniform_last_draws), u64::from(stats.passes_joined)]) {
                            *sum += value;
                        }
                        costs[side].walk.push(walk.as_secs_f64() * 1e3);
                        costs[side].cpu.push(cpu.as_secs_f64() * 1e3);
                        costs[side].prepare.push(f64::from(stats.prepare_us) / 1e3);
                    }
                }
                for (side, s) in costs.iter().enumerate() {
                    println!("work {wanted} {name} side={side} control={control} travel={travel} crossings={crossings} hdr_depth_stencil={buffers} stages/draws/triangles/bytes/groups/uniform_last/joined={:?}", counts[side]);
                    println!("paired {wanted} {name} side={side} frames={frames} differing_pixels=0 cpu{} walk{} prepare{} saved_draws={saved_draws}",
                        line("", &s.cpu), line("", &s.walk), line("", &s.prepare));
                }
                continue;
            }
            // A Reach turn must start with the same neighboring material
            // requests as the live panel. Build them before the camera walk
            // restores the active frame's sky, fog, and instance lists.
            let reserve = (moving && frames > 1 && loaded.scene.reach.is_some()).then(|| {
                crate::render::render_layer_filter::warm_level_visible(&loaded.level, &loaded.scene, &base, size, layers)
            });
            let mut state = CameraClusterState::default();
            let visible = visible_level_layered(&loaded.level, &loaded.scene, &base, size, false, &mut state, layers);
            advance_level(&loaded.scene, &base, size, LevelMoment::still(time));
            let frame = layered_frame(&loaded.scene, DebugColour::Game, layers);
            let targets = make_targets(&frame);
            let warm = if let Some(reserve) = reserve {
                draw_until_presented(gpu, &loaded, &frame, &scene_at(&loaded.scene.scene, time), &visible.visible, &reserve, &mut caches, &base.view(size), &targets)
            } else {
                draw_until_ready(gpu, &frame, &scene_at(&loaded.scene.scene, time), &visible.visible, &mut caches, &base.view(size), &targets)
            };
            let fingerprint = |when: &str| {
                if std::env::var("BABOON_PERF_HASH").is_ok_and(|v| v == "1") {
                    use std::hash::{DefaultHasher, Hash, Hasher};
                    let mut hash = DefaultHasher::new();
                    let pixels = read_back_rgba8(gpu, &targets.ldr);
                    pixels.hash(&mut hash);
                    if let Ok(dir) = std::env::var("BABOON_PERF_RGBA_DIR") {
                        std::fs::write(std::path::Path::new(&dir).join(format!("{name}-{when}.rgba")), pixels).unwrap();
                    }
                    println!("perf {wanted} [{name}] {:?} {when} RGBA8: {:016x}", targets.hdr.format, hash.finish());
                }
            };
            fingerprint("warm");
            println!("perf {wanted} [{name}] built: {} draws, {} waiting, {} clusters, {} instances in view", warm.draws, warm.draws_waiting, visible.clusters.len(), visible.visible.instances.len());
            let mut samples = Samples::default();
            let mut walked = visible;
            let mut last = FrameStats::default();
            for k in 0..frames {
                let mut camera = base;
                if moving {
                    camera.yaw += match turn {
                        Some(angle) => angle * (std::f32::consts::TAU * k as f32 / frames as f32).sin(),
                        None => 0.01 * ((k % 2) as f32 * 2.0 - 1.0),
                    };
                }
                time += 1.0 / 60.0;
                let started = Instant::now();
                if moving {
                    let t = Instant::now();
                    walked = visible_level_layered(&loaded.level, &loaded.scene, &camera, size, false, &mut state, layers);
                    samples.walk.push(t.elapsed().as_secs_f64() * 1e3);
                }
                let t = Instant::now();
                advance_level(&loaded.scene, &camera, size, LevelMoment { time, dt: 1.0 / 60.0 });
                samples.advance.push(t.elapsed().as_secs_f64() * 1e3);
                let t = Instant::now();
                let mut frame = layered_frame(&loaded.scene, DebugColour::Game, layers);
                if let Ok(names) = std::env::var("BABOON_PERF_DROP") {
                    frame.stages.retain(|s| !names.split(',').any(|n| s.name == n));
                }
                samples.frame.push(t.elapsed().as_secs_f64() * 1e3);
                let timed = scene_at(&loaded.scene.scene, time);
                let set = timed_gpu.then(|| gpu.device.create_query_set(&wgpu::QuerySetDescriptor { label: Some("perf"), ty: wgpu::QueryType::Timestamp, count: QUERIES }));
                if let Some(set) = &set {
                    STAGE_TIMER.set(Some(StageTimer { set: set.clone(), capacity: QUERIES, names: Vec::new() }));
                }
                let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("perf") });
                let t = Instant::now();
                let stats = run_frame(gpu, &frame, &timed, &walked.visible, &mut caches, &camera.view(size), &mut encoder, &targets);
                samples.run.push(t.elapsed().as_secs_f64() * 1e3);
                samples.cpu.push(started.elapsed().as_secs_f64() * 1e3);
                samples.plan.push(f64::from(stats.plan_us) / 1e3);
                samples.prepare.push(f64::from(stats.prepare_us) / 1e3);
                samples.record.push(f64::from(stats.record_us) / 1e3);
                let names = STAGE_TIMER.take().map(|timer| timer.names).unwrap_or_default();
                let t = Instant::now();
                let (passes, span) = match &set {
                    Some(set) => read_timestamps(gpu, set, &names, encoder),
                    None => {
                        gpu.queue.submit([encoder.finish()]);
                        let _ = gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(std::time::Duration::from_secs(10)) });
                        (Vec::new(), 0.0)
                    }
                };
                samples.gpu_wait.push(t.elapsed().as_secs_f64() * 1e3);
                caches.end_frame();
                if std::env::var_os("BABOON_PERF_LOCATIONS").is_some() {
                    assert!(stats.errors.is_empty(), "{:?}", stats.errors);
                    assert!(stats.draws > 0, "{name} step {k}: {stats:?}");
                    if k == frames / 4 || k == 3 * frames / 4 {
                        fingerprint(&format!("turn{k}"));
                    }
                }
                let mut per_frame: HashMap<&'static str, f64> = HashMap::new();
                for (pass, us) in &passes {
                    *per_frame.entry(pass).or_default() += us / 1e3;
                }
                samples.gpu_passes.push(per_frame.values().sum());
                samples.gpu_span.push(span / 1e3);
                for (pass, ms) in per_frame {
                    samples.passes.entry(pass).or_default().push(ms);
                }
                last = stats;
            }
            fingerprint("final");
            println!(
                "perf {wanted} [{name}] ms median/p95: cpu {} = walk {} + advance {} + frame {} + run_frame {} (plan {}, prepare {}, record {}); gpu span {} (passes summed {}); submit+wait {}",
                line("", &samples.cpu),
                line("", &samples.walk),
                line("", &samples.advance),
                line("", &samples.frame),
                line("", &samples.run),
                line("", &samples.plan),
                line("", &samples.prepare),
                line("", &samples.record),
                line("", &samples.gpu_span),
                line("", &samples.gpu_passes),
                line("", &samples.gpu_wait),
            );
            println!(
                "perf {wanted} [{name}] counts: {} clusters, {} instances in view; {} stages, {} draws, {} instances drawn, {} triangles, {} pipeline switches, {} bind groups made, {} KiB uniforms, {} KiB records, {} texture uploads, {} mesh uploads, {} waiting",
                walked.clusters.len(),
                walked.visible.instances.len(),
                last.stages,
                last.draws,
                last.instances,
                last.triangles,
                last.pipeline_switches,
                last.bind_groups_made,
                last.uniform_bytes / 1024,
                last.record_bytes / 1024,
                last.texture_uploads,
                last.mesh_uploads,
                last.draws_waiting,
            );
            let mut passes: Vec<(&'static str, f64, f64)> = samples.passes.iter().map(|(n, v)| (*n, percentile(v, 0.5), percentile(v, 0.95))).collect();
            passes.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (pass, median, p95) in passes.iter().take(25) {
                println!("perf {wanted} [{name}] gpu pass {pass}: {median:.3}/{p95:.3} ms");
            }
        }
    }

    /// Pixels of `a` and `b` (RGBA8) that differ at all.
    fn differing(a: &[u8], b: &[u8]) -> usize {
        a.chunks(4).zip(b.chunks(4)).filter(|(x, y)| x != y).count()
    }

    /// FRAME-PERF on z11_valhalla at the base camera (the user's "inside
    /// the base"): each optimisation off alone draws the picture drawn with
    /// all of them on, pixel for pixel; a still frame makes under half the
    /// bind groups (it takes the last frame's texture groups). Control: a
    /// frame without its albedo differs, so the comparison sees a change.
    #[test]
    fn valhalla_draws_the_same_picture_with_the_frame_caches() {
        same_picture_with_the_frame_caches(GameId::Halo4, "BLAM_TEST_H4EK", "levels\\multi\\z11_valhalla\\z11_valhalla", Some((83.22, 98.97, 4.46, -2.0, -0.5)), "albedo", &[]);
    }

    /// FRAME-PERF on s3d_reactor at the user's camera (its tag grades
    /// colour and turns lightshafts on): as above, but the lightshafts. On
    /// the game's quarter-size `aux_small` (downsampled by
    /// `downsample_4x4_gaussian`'s bilinear taps, blurred there, read back
    /// bilinearly) they differ from the full-size approximation by a few
    /// levels where the shafts reach (expected: the full-size form was
    /// "equal in extent, not in sampling").
    #[test]
    fn reactor_draws_the_same_picture_with_the_frame_caches() {
        same_picture_with_the_frame_caches(GameId::Halo3, "BLAM_TEST_H3EK", "levels\\multi\\s3d_reactor\\s3d_reactor", Some((-28.62, -21.96, 4.35, 0.6, -0.35)), "halo3 albedo", &[("lightshafts", 16)]);
    }

    /// FRAME-PERF on 30_settlement at its start: as for valhalla, with its
    /// screen lights drawn over their rectangles (`reach::lights::light_rect`).
    /// Drawn over the whole screen, the lights used to light ~2000 far pixels
    /// of the distant tower by up to 20–35 levels, every one outside every
    /// light's rectangle: there the position rebuilt from a far depth
    /// (`world_at`) is imprecise and fell inside a light's reach. The game
    /// draws each light's sphere or frustum, so a pixel whose view ray misses
    /// the sphere takes nothing; `fs_light` now discards those
    /// (closest approach of the ray against the attenuation end), and the two
    /// paths draw the same picture (the diagnostic below still counts any
    /// difference inside or outside the rectangles).
    #[test]
    fn settlement_draws_the_same_picture_with_the_frame_caches() {
        same_picture_with_the_frame_caches(GameId::HaloReach, "BLAM_TEST_HREK", "levels\\multi\\30_settlement\\30_settlement", None, "albedo", &[]);
    }

    #[test]
    fn m10_farm_draws_the_same_picture_with_the_frame_caches() {
        same_picture_with_the_frame_caches(GameId::HaloReach, "BLAM_TEST_HREK", "levels\\solo\\m10\\m10", Some((149.05, 56.43, 2.63, 2.424, 0.156)), "albedo", &[]);
    }

    /// Use the editor's loading gate before timing a turn or issuing the
    /// first visibility queries. Warming just the current heading can leave
    /// a replacement card, another LOD or a newly admitted decal unprepared.
    /// A held picture is never counted as a fast, zero-draw timing sample.
    #[allow(clippy::too_many_arguments, reason = "the editor's gated frame inputs")]
    fn draw_until_presented(
        gpu: &Gpu, loaded: &LoadedLevel, frame: &crate::render::render_stages::FrameDesc,
        scene: &crate::render::render_scene::Scene, visible: &crate::render::render_visibility::VisibleSet,
        warm: &crate::render::render_visibility::VisibleSet, caches: &mut ResourceCaches,
        view: &blam_sim::render::render_view::View, targets: &SceneTargets,
    ) -> FrameStats {
        use crate::render::views::render_object_view::submit_through;
        use crate::render::views::render_view_present::{PresentGate, WARM_SIZE, gated_level_frame};
        let scratch = if targets.hdr.format == wgpu::TextureFormat::Rgba16Float {
            SceneTargets::new(gpu, WARM_SIZE)
        } else {
            SceneTargets::for_frame(gpu, WARM_SIZE, frame)
        };
        let mut gate = PresentGate::default();
        // A visit uploads at least 32 placement streams, m10's near 27,000
        // over many of them.
        for _ in 0..1000 {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            let stats = gated_level_frame(gpu, frame, scene, visible, Some(warm), Some(&loaded.scene),
                caches, view, &mut encoder, targets, &scratch, 1, &mut gate, submit_through);
            gpu.queue.submit([encoder.finish()]);
            caches.end_frame();
            assert!(stats.errors.is_empty(), "{stats:?}");
            if gate.shown() {
                assert!(stats.draws > 0 && !stats.picture_held && stats.draws_waiting == 0, "{stats:?}");
                return stats;
            }
            caches.pipelines.wait_idle();
        }
        panic!("loading gate did not settle: {:?}", gate.report());
    }

    #[test]
    fn m10_rolling_instance_queries_retest_hidden_geometry() {
        use crate::render::render_visibility_reach::{MAX_QUERIES, occlusion::History};
        let tags = super::kit_tags(GameId::HaloReach);
        let file = tags.join("levels/solo/m10/m10.scenario");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_HREK", &file);
            return;
        }
        let Some(gpu) = crate::harness::device::gpu_for("m10_rolling_instance_queries") else { return };
        let loaded = load(GameId::HaloReach, "levels\\solo\\m10\\m10", None);
        let mut camera = loaded.start_camera();
        (camera.position.x, camera.position.y, camera.position.z, camera.yaw, camera.pitch) = (149.05, 56.43, 2.63, 2.424, 0.156);
        let size = [640, 400];
        let view = camera.view(size);
        let warm = crate::render::render_layer_filter::warm_level_visible(&loaded.level, &loaded.scene, &camera, size, LevelLayers::ALL_ON);
        let walked = visible_level_layered(&loaded.level, &loaded.scene, &camera, size, false, &mut CameraClusterState::default(), LevelLayers::ALL_ON);
        let order = loaded.scene.reach.as_ref().unwrap().instance_order.as_deref().unwrap();
        let scene = scene_at(&loaded.scene.scene, 0.0);
        advance_level(&loaded.scene, &camera, size, LevelMoment::still(0.0));
        let frame = layered_frame(&loaded.scene, DebugColour::Game, LevelLayers::ALL_ON);
        let targets = SceneTargets::for_frame(gpu, size, &frame);
        let mut caches = ResourceCaches::new(gpu, Budget::default());
        draw_until_presented(gpu, &loaded, &frame, &scene, &walked.visible, &warm, &mut caches, &view, &targets);
        let mut history = History::default();
        let mut first = None;
        let mut settled = None;
        for n in 0..6 {
            // Force the same GPU results through the late poll too. It
            // must not tick age twice or omit an imposter/mesh transition.
            history.delay_poll = n == 3 || n == 4;
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            let mut filtered = frame.clone();
            let mut visible = walked.visible.clone();
            assert!(history.prepare(gpu, &targets, order, &view, &visible, MAX_QUERIES));
            if history.delay_poll { assert!(history.deferred()); }
            history.filter(&mut filtered, &mut visible, order, &view);
            use crate::render::render::{ReachFrame, run_frame_with_reach};
            let stats = run_frame_with_reach(gpu, &filtered, &scene, &visible, &mut caches, &view, &mut encoder, &targets, Some(ReachFrame::Queries(&mut history, order)));
            gpu.queue.submit([encoder.finish()]);
            caches.end_frame();
            let pixels = read_back_rgba8(gpu, &targets.ldr);
            let changes = first.as_ref().map_or(0, |old: &Vec<u8>| differing(old, &pixels));
            println!("m10 query {n}: issued {}, returned {}, rejected {}, {} draws, {changes} pixels changed from initial", stats.occlusion_issued, stats.occlusion_returned, stats.occlusion_rejected, stats.draws);
            assert!(stats.errors.is_empty() && !stats.picture_held, "{stats:?}");
            assert!(stats.occlusion_issued > 0);
            if n == 0 {
                assert_eq!(stats.occlusion_rejected, 0);
                first = Some(pixels);
            } else {
                assert!(stats.occlusion_returned > 0 && stats.occlusion_rejected > 0);
                if n == 2 {
                    settled = Some(pixels.clone());
                } else if let Some(settled) = &settled {
                    assert_eq!(differing(settled, &pixels), 0, "the same occluded geometry stays hidden");
                }
                if n == 5 {
                    history.keep_all_meshes();
                    let mut control = frame.clone();
                    let mut original = walked.visible.clone();
                    history.filter(&mut control, &mut original, order, &view);
                    let mut encoder = gpu.device.create_command_encoder(&Default::default());
                    let unculled = run_frame(gpu, &control, &scene, &original, &mut caches, &view, &mut encoder, &targets);
                    gpu.queue.submit([encoder.finish()]);
                    let control_pixels = read_back_rgba8(gpu, &targets.ldr);
                    println!("m10: same depth gate, without mesh rejection {} draws; {} differing pixels", unculled.draws, differing(&pixels, &control_pixels));
                    assert!(unculled.draws > stats.draws);
                    // Distinguish a lost visible mesh from a newly selected
                    // imposter protruding beyond the occluded geometry.
                    let entry = crate::structures::structure_instance_imposters_reach::IMPOSTER;
                    let start = filtered.stages.iter().position(|s| s.entry == entry).unwrap();
                    filtered.stages.retain(|s| s.entry != entry);
                    filtered.stages.splice(start..start, frame.stages.iter().filter(|s| s.entry == entry).cloned());
                    let mut encoder = gpu.device.create_command_encoder(&Default::default());
                    run_frame(gpu, &filtered, &scene, &visible, &mut caches, &view, &mut encoder, &targets);
                    gpu.queue.submit([encoder.finish()]);
                    let meshes_only = read_back_rgba8(gpu, &targets.ldr);
                    println!("m10: same stand-ins, mesh rejection alone changed {} pixels; replacement alone changed {}",
                        differing(&meshes_only, &control_pixels), differing(&meshes_only, &pixels));
                    assert_eq!(differing(&meshes_only, &control_pixels), 0, "a rejected mesh cannot remove visible pixels");
                }
            }
        }
        history.clear();
        assert_eq!(history.len(), 0);
    }

    /// The custom Monaco BSP has coincident front/back water faces and
    /// thousands of small environment ranges in a handful of clusters.
    #[test]
    #[ignore = "requires the custom Monaco scenario and a GPU"]
    fn monaco_water_and_opaque_visibility() {
        let gpu = crate::harness::device::gpu_for("monaco_water_and_opaque_visibility").expect("GPU");
        let loaded = load(GameId::HaloCe, "levels\\monaco\\monaco", None);
        let size = [2460, 1568];
        let layers = LevelLayers::ALL_ON;
        let mut caches = ResourceCaches::new(gpu, Budget::default());
        let mut camera = loaded.start_camera();
        camera.fov_y = blam_sim::render::render_cameras::game_vertical_fov(GameId::HaloCe, 70.0, size[0] as f32 / size[1] as f32);
        let mut shoot = |at: [f32; 5], compare: bool| {
            [camera.position.x, camera.position.y, camera.position.z, camera.yaw, camera.pitch] = at;
            let visible = visible_level_layered(&loaded.level, &loaded.scene, &camera, size, false, &mut CameraClusterState::default(), layers);
            advance_level(&loaded.scene, &camera, size, LevelMoment::still(0.0));
            let view = camera.view(size);
            let frame = layered_frame(&loaded.scene, DebugColour::Game, layers);
            let scene = scene_at(&loaded.scene.scene, 0.0);
            let targets = SceneTargets::for_frame(gpu, size, &frame);
            let formats = crate::render::render_stages::TargetFormats::for_output(gpu, &frame, &targets);
            let plan = crate::render::render::plan_frame(&frame, &scene, &visible.visible, &view, &formats);
            let stage = |name: &str| &plan.stages[frame.stages.iter().position(|s| s.name == name).unwrap()].batches;
            let lightmaps = stage("structure lightmaps");
            assert!(!lightmaps.is_empty() && lightmaps.len() <= 983);
            assert!(lightmaps.windows(2).all(|pair| pair[0].material.0 < pair[1].material.0));
            let ranges: HashMap<_, _> = lightmaps.iter().map(|b| (b.material.0, b.frame_indices.clone().unwrap())).collect();
            let ce = loaded.scene.ce.as_ref().expect("CE scene");
            let data = &ce.view.assembly.bsps[0].surface_visibility;
            assert_eq!(data.surface_count, 19_259);
            let lightmap_index = frame.stages.iter().position(|s| s.name == "structure lightmaps").unwrap();
            let crate::render::render_stages::StageKind::CeStructure(surface) = &frame.stages[lightmap_index].kind else {
                panic!("the main view needs the dynamic triangle list");
            };
            let flags = &surface.flags.as_ref().expect("walked view")[0];
            // The last two tag materials are the ocean and the elevated
            // water patch. Every other visible BSP surface is opaque.
            assert_eq!(ranges.values().map(|r| r.len() / 3).sum::<usize>(), flags[..19_219].iter().filter(|&&shown| shown).count());
            if !compare {
                assert!(flags[19_233] && flags[19_234], "both faces of the lighthouse water must be submitted");
            }
            for entry in ["structure diffuse texture", "fog", "reflections", "reflection mask"] {
                for batch in stage(entry) {
                    assert_eq!(batch.frame_indices.as_ref(), ranges.get(&batch.material.0));
                }
            }
            println!("Monaco {at:?}: {} lightmap runs, {} opaque surfaces", ranges.len(), ranges.values().map(|r| r.len() / 3).sum::<usize>());
            let mut draw = |off| {
                crate::render::render::FRAME_PART_OFF.set(off);
                let stats = draw_until_ready(gpu, &frame, &scene, &visible.visible, &mut caches, &view, &targets);
                crate::render::render::FRAME_PART_OFF.set(None);
                assert_eq!(stats.draws_waiting, 0);
                assert!(stats.errors.is_empty(), "{:?}", stats.errors);
                (stats.draws, read_back_rgba8(gpu, &targets.ldr))
            };
            let (draws, pixels) = draw(None);
            if compare {
                // The unbatched preview submitted one draw per cluster
                // range. Count those separately: its pipeline sort is not
                // the native material order and can change depth ties.
                let mut cluster_frame = frame.clone();
                use crate::render::render_stages::StageKind;
                for stage in &mut cluster_frame.stages {
                    if matches!(stage.kind, StageKind::CeStructure(_) | StageKind::CeReceivers(_)) {
                        stage.kind = StageKind::Draw;
                    }
                }
                crate::render::render::FRAME_PART_OFF.set(Some("ce_parts"));
                let clusters = crate::render::render::plan_frame(&cluster_frame, &scene, &visible.visible, &view, &formats);
                let reference = crate::render::render::plan_frame(&frame, &scene, &visible.visible, &view, &formats);
                crate::render::render::FRAME_PART_OFF.set(None);
                let all = clusters.stages.iter().map(|s| s.batches.len() as u32).sum::<u32>();
                let (_, control) = draw(Some("ce_parts"));
                for (i, stage) in frame.stages.iter().enumerate() {
                    if matches!(stage.kind, StageKind::CeStructure(_)) {
                        let list = |plan: &crate::render::render::FramePlan| plan.stages[i].batches.iter().filter_map(|b| {
                            let range = b.frame_indices.as_ref()?;
                            Some((b.material, plan.frame_indices[range.start as usize..range.end as usize].to_vec()))
                        }).collect::<Vec<_>>();
                        assert_eq!(list(&plan), list(&reference));
                    }
                }
                println!("Monaco {at:?}: {draws} vs {all} draws");
                assert!(draws < all);
                assert_eq!(differing(&pixels, &control), 0);
            }
            pixels
        };
        for at in [[-129.87, 96.13, 3.79, 5.50, -0.10], [114.71, -119.80, 4.98, 1.3744, 0.10], [125.45, -99.55, 11.52, 1.90, -0.12]] {
            shoot(at, true);
        }
        // An open-water rectangle clear of the dock. A 0.01-radian turn
        // used to halve the reflected light without advancing the clock.
        let means = [-2.98, -2.99, -3.00].map(|yaw| {
            let pixels = shoot([7.53, 11.05, 2.15, yaw, -0.11], false);
            let sum: u64 = pixels.as_chunks::<{ 2460 * 4 }>().0.iter().skip(368).take(240)
                .flat_map(|row| row.as_chunks::<4>().0.iter().skip(800).take(900)).map(|p| u64::from(p[2])).sum();
            sum as f32 / (240.0 * 900.0)
        });
        println!("Monaco sea blue: {means:?}");
        assert!(means.iter().all(|&v| v > 40.0) && means.windows(2).all(|w| (w[0] - w[1]).abs() < 5.0), "{means:?}");
    }

    /// The largest channel difference between `a` and `b` (RGBA8).
    fn largest_difference(a: &[u8], b: &[u8]) -> u8 {
        a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)).max().unwrap_or(0)
    }

    /// `scenario` from `camera` (x, y, z, yaw, pitch; else its start), every
    /// FRAME-PERF optimisation on, against each one off alone
    /// (`executor::FRAME_PARTS`): the same picture, but for `expected`
    /// parts, whose pictures may differ by up to their level. A still
    /// frame makes under half the bind groups of one with them all off.
    /// Control: dropping the `control` stage differs.
    fn same_picture_with_the_frame_caches(game: GameId, var: &str, scenario: &str, at: Option<(f32, f32, f32, f32, f32)>, control: &str, expected: &[(&str, u8)]) {
        use crate::render::render::FRAME_PART_OFF;
        use crate::render::render::FRAME_PARTS;
        let tags = super::kit_tags(game);
        let file = format!("{}.scenario", scenario.replace('\\', "/"));
        if !tags.join(&file).exists() {
            blam_tags::test_kits::skip_missing(var, &tags.join(&file));
            return;
        }
        let Some(gpu) = crate::harness::device::gpu_for("same_picture_with_the_frame_caches") else { return };
        const SIZE: [u32; 2] = [640, 400];
        let loaded = load(game, scenario, None);
        let mut camera = loaded.start_camera();
        if let Some(at) = at {
            (camera.position.x, camera.position.y, camera.position.z, camera.yaw, camera.pitch) = at;
        }
        let layers = LevelLayers::ALL_ON;
        let mut state = CameraClusterState::default();
        let visible = visible_level_layered(&loaded.level, &loaded.scene, &camera, SIZE, false, &mut state, layers);
        advance_level(&loaded.scene, &camera, SIZE, LevelMoment::still(0.0));
        let timed = scene_at(&loaded.scene.scene, 0.0);
        let view = camera.view(SIZE);
        let targets = SceneTargets::new(gpu, SIZE);
        let draw = |caches: &mut ResourceCaches, frame: &crate::render::render_stages::FrameDesc| {
            let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame caches") });
            let stats = run_frame(gpu, frame, &timed, &visible.visible, caches, &view, &mut encoder, &targets);
            gpu.queue.submit([encoder.finish()]);
            caches.end_frame();
            (stats, read_back_rgba8(gpu, &targets.ldr))
        };
        // A picture drawn built, with fresh caches; the frame made under the
        // same switches (some change the frame's stages).
        let picture = |part: Option<&'static str>, all_off: bool| {
            FRAME_PART_OFF.set(part);
            FRAME_CACHES_OFF.set(all_off);
            let frame = layered_frame(&loaded.scene, DebugColour::Game, layers);
            let mut caches = ResourceCaches::new(gpu, Budget::default());
            draw_until_ready(gpu, &frame, &timed, &visible.visible, &mut caches, &view, &targets);
            let (first, _) = draw(&mut caches, &frame);
            let (second, pixels) = draw(&mut caches, &frame);
            FRAME_PART_OFF.set(None);
            FRAME_CACHES_OFF.set(false);
            // The HDR's non-finite pixels (what the composite clamps).
            let hdr = crate::rasterizer::rasterizer_readback::read_back_rgba16f(gpu, &targets.hdr);
            let non_finite = hdr.chunks(4).filter(|p| p[..3].iter().any(|&h| !blam_tags::math::floating_point_tools::half_to_f32(h).is_finite())).count();
            println!("frame caches: part {part:?} all off {all_off}: {non_finite} HDR pixels not finite");
            (first, second, pixels, frame, caches)
        };
        let (_, all_off, off_pixels, _, _) = picture(None, true);
        let (_, on, on_pixels, frame, mut caches) = picture(None, false);
        let (_, _, again, _, _) = picture(None, false);
        let name = scenario.rsplit('\\').next().unwrap_or("level");
        let save = |tag: &str, pixels: &[u8]| {
            if let Ok(dir) = std::env::var("BABOON_PERF_DIFF_DIR") {
                image::save_buffer(format!("{dir}/{name}-{tag}.png"), pixels, SIZE[0], SIZE[1], image::ExtendedColorType::Rgba8).expect("saved");
            }
        };
        save("on", &on_pixels);
        println!(
            "frame caches {name}: {} draws; bind groups a still frame {} on, {} all off; all off differs at {} px (max {}); drawn again {} px",
            on.draws, on.bind_groups_made, all_off.bind_groups_made, differing(&off_pixels, &on_pixels), largest_difference(&off_pixels, &on_pixels), differing(&again, &on_pixels)
        );
        assert!(on.draws > 300 && on.draws_waiting == 0 && all_off.draws_waiting == 0, "the view draws, built");
        assert_eq!(differing(&again, &on_pixels), 0, "a still view draws the same picture twice");
        let mut failures = Vec::new();
        for part in FRAME_PARTS {
            let (_, stats, pixels, _, _) = picture(Some(part), false);
            save(part, &pixels);
            let (count, largest) = (differing(&pixels, &on_pixels), largest_difference(&pixels, &on_pixels));
            let allowed = expected.iter().find(|(p, _)| *p == part).map_or(0, |(_, level)| *level);
            println!("frame caches {name}: {part} off: {} draws, {count} px differ (max {largest}, allowed {allowed})", stats.draws);
            if name == "m10" && matches!(part, "constants" | "stage_bindings") {
                assert_eq!((on.draws, on.triangles, on.instances), (stats.draws, stats.triangles, stats.instances));
                assert_eq!(stats.draws_waiting, 0);
                if part == "stage_bindings" {
                    println!("m10: {} repeated bindings reused, {} with sharing disabled", on.reused_bindings, stats.reused_bindings);
                    assert!(on.reused_bindings > 0);
                    assert_eq!(stats.reused_bindings, 0);
                }
            }
            if part == "decorators" && name == "m10" {
                assert!(on.draws < stats.draws, "hidden decorator levels must leave the draw list");
            }
            if part == "imposter_runs" && name == "m10" {
                assert_eq!(on.triangles, stats.triangles, "the same visible triangles");
                assert!(on.draws < stats.draws, "packed imposters share draws");
            }
            if part == "buffer_groups" && name == "m10" {
                println!("m10: bind groups made {} cached, {} rebuilt", on.bind_groups_made, stats.bind_groups_made);
                assert!(on.bind_groups_made < stats.bind_groups_made);
                assert_eq!((on.draws, on.triangles), (stats.draws, stats.triangles));
            }
            if part == "particle_corners" && name == "m10" {
                assert!(on.draws < stats.draws && on.triangles < stats.triangles, "empty particle placeholders and unused corners were removed");
            }
            if part == "uniform_last" && name == "m10" && gpu.info.backend == wgpu::Backend::Metal {
                println!("m10: {} draws use the Metal parameter layout", on.uniform_last_draws);
                assert!(on.uniform_last_draws > 0);
                assert_eq!(stats.uniform_last_draws, 0);
                assert_eq!((stats.draws, stats.triangles), (on.draws, on.triangles));
            }
            // Where the screen lights' rectangles left a differing pixel.
            if part == "lights"
                && let Some(lighting) = loaded.scene.reach.as_ref().and_then(|reach| reach.lighting.as_ref())
            {
                use crate::render::render_lights_reach::light_rect;
                let rects: Vec<[f32; 4]> = lighting
                    .lights
                    .for_view(&view)
                    .into_iter()
                    .map(|(i, _)| {
                        let l = &lighting.lights.lights[i];
                        let [x0, y0, x1, y1] = light_rect(&view, l.position, l.attenuation[0]);
                        // In the read-back rows, as the renderer lays them
                        // (y = −y: row = (NDC y + 1) / 2 × height), the rows
                        // `vs_light` draws the rectangle over.
                        [(x0 + 1.0) * 0.5 * SIZE[0] as f32, (y0 + 1.0) * 0.5 * SIZE[1] as f32, (x1 + 1.0) * 0.5 * SIZE[0] as f32, (y1 + 1.0) * 0.5 * SIZE[1] as f32]
                    })
                    .collect();
                let (mut inside, mut outside) = (0, 0);
                for (k, (a, b)) in pixels.chunks(4).zip(on_pixels.chunks(4)).enumerate() {
                    if a == b {
                        continue;
                    }
                    let (x, y) = ((k as u32 % SIZE[0]) as f32 + 0.5, (k as u32 / SIZE[0]) as f32 + 0.5);
                    if rects.iter().any(|r| x >= r[0] && x <= r[2] && y >= r[1] && y <= r[3]) {
                        inside += 1;
                    } else {
                        outside += 1;
                    }
                }
                println!("frame caches {name}: {} lights drawn; differing pixels inside a rectangle {inside}, outside every one {outside}", rects.len());
                assert_eq!(inside, 0, "the rectangles change only pixels no light reaches");
            }
            if largest > allowed {
                failures.push(format!("{part}: {count} px, max {largest} > {allowed}"));
            }
        }
        assert!(failures.is_empty(), "each part off alone draws the same picture: {failures:?}");
        assert!(on.bind_groups_made * 2 < all_off.bind_groups_made, "a still frame takes its texture groups from the last");

        let mut dark = frame.clone();
        dark.stages.retain(|stage| stage.name != control);
        assert!(dark.stages.len() < frame.stages.len(), "control: the frame has a {control} stage");
        let (_, without) = draw(&mut caches, &dark);
        assert!(differing(&without, &on_pixels) > 1000, "control: a frame without its {control} stage differs");
        if name == "m10" {
            // Unlike the submission caches, the sphere test acts during the
            // portal walk. Run the control with its own list and stages.
            FRAME_PART_OFF.set(Some("block_spheres"));
            let old = visible_level_layered(&loaded.level, &loaded.scene, &camera, SIZE, false, &mut state, layers);
            FRAME_PART_OFF.set(None);
            let before = layered_frame(&loaded.scene, DebugColour::Game, layers);
            draw_until_ready(gpu, &before, &timed, &old.visible, &mut caches, &view, &targets);
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            let stats = run_frame(gpu, &before, &timed, &old.visible, &mut caches, &view, &mut encoder, &targets);
            gpu.queue.submit([encoder.finish()]);
            let pixels = read_back_rgba8(gpu, &targets.ldr);
            println!("m10: baked spheres {} draws, padded boxes {} draws, {} pixels differ", on.draws, stats.draws, differing(&pixels, &on_pixels));
            assert_eq!(stats.draws_waiting, 0);
            assert_eq!(differing(&pixels, &on_pixels), 0);
        }
    }
}

/// The user's m10 floor (bsp m10_020, cluster 2): the dark scorch decal on
/// the stone floor showed bright cut-outs of the decorators under and
/// behind the floor. Reach's decorators draw in the single-pass stage,
/// before the structure's albedo, and stamp the object bit 0x20 that keeps
/// the decal system off them (stencil mode 10). Early depth can stop the
/// stamp, but a receiver that missed the prepass must also replace the
/// stamp in albedo. The control omits both protections.
#[cfg(test)]
mod reach_z_prepass {
    use super::*;
    use crate::cache::cache_budget::Budget;
    use crate::cache::ResourceCaches;
    use crate::harness::shot::shoot_into;
    use crate::main::main_game::LevelRequest;
    use crate::main::main_game::LoadedLevel;
    use crate::main::main_game::load_level;
    use crate::rasterizer::rasterizer_render_targets::SceneTargets;
    use crate::render::render::run_frame;
    use crate::render::render_stages::FrameDesc;

    const SIZE: [u32; 2] = [640, 360];

    fn shoot(loaded: &LoadedLevel, frame: &FrameDesc, gpu: &crate::rasterizer::rasterizer::Gpu, caches: &mut ResourceCaches, camera: &FlyingCamera, decorators: bool) -> Vec<[u8; 4]> {
        let mut walk = CameraClusterState::default();
        let mut visible = visible_level(&loaded.level, &loaded.scene, camera, SIZE, true, &mut walk);
        advance_level(&loaded.scene, camera, SIZE, LevelMoment::still(0.0));
        let scene = scene_at(&loaded.scene.scene, 0.0);
        if !decorators {
            visible.visible.instances.retain(|(i, _)| !scene.instances[*i as usize].tags.intersects(DrawableTags::DECORATOR));
        }
        let view = camera.view(SIZE);
        let targets = SceneTargets::new(gpu, SIZE);
        let mut last = Vec::new();
        for _ in 0..12 {
            let shot = shoot_into(gpu, &targets, |encoder| run_frame(gpu, frame, &scene, &visible.visible, caches, &view, encoder, &targets));
            last = shot.ldr;
            if shot.stats.draws_waiting == 0 && caches.pipelines.pending() == 0 {
                break;
            }
            caches.pipelines.wait_idle();
        }
        last.as_chunks::<4>().0.to_vec()
    }

    /// Pixels whose colour differs by more than 24 levels in a channel.
    fn differing(a: &[[u8; 4]], b: &[[u8; 4]]) -> usize {
        a.iter().zip(b).filter(|(a, b)| (0..3).any(|c| a[c].abs_diff(b[c]) > 24)).count()
    }

    #[test]
    fn m10_decorators_under_the_floor_leave_the_decal_whole() {
        let tags = super::kit_tags(GameId::HaloReach);
        let file = tags.join("levels/solo/m10/m10.scenario");
        if !file.exists() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_HREK", &file);
            return;
        }
        let Some(gpu) = crate::harness::device::gpu_for("m10_decorators_under_the_floor_leave_the_decal_whole") else { return };
        let loaded = load_level(LevelRequest { host: crate::host::test_host(),
            tags_root: tags,
            kit_root: None,
            game: GameId::HaloReach,
            definitions_root: blam_tags::test_kits::definitions_root(),
            scenario: "levels\\solo\\m10\\m10".to_owned(),
            document: None,
            selection: None,
        })
        .expect("m10 loads");
        let frame = loaded.scene.frame(DebugColour::Game);
        let prepass = frame.stages.iter().position(|s| s.name == "z prepass").expect("Reach's frame has its z prepass");
        let mut late = frame.clone();
        late.stages[prepass].select.tags = DrawableTags(0);
        let mut control = late.clone();
        let albedo = control.stages.iter_mut().find(|s| s.name == "albedo").unwrap();
        albedo.state_override = Some(crate::rasterizer::rasterizer_states::PassState::opaque());
        let mut caches = ResourceCaches::new(gpu, Budget { limit_bytes: u64::MAX });
        // The user's three cameras over the scorch mark, looking down -x.
        let cameras = [([70.18, 43.31, -6.19], 3.23, -0.6), ([70.29, 42.97, -6.19], 3.0, -0.7), ([70.54, 43.23, -6.02], 3.2, -0.75)];
        for (position, yaw, pitch) in cameras {
            let camera = FlyingCamera { position: engine_point(position), yaw, pitch, fov_y: FLYING_CAMERA_FOV_Y, speed: 1.0 };
            let fixed = shoot(&loaded, &frame, gpu, &mut caches, &camera, true);
            let late_only = shoot(&loaded, &late, gpu, &mut caches, &camera, true);
            let leaking = shoot(&loaded, &control, gpu, &mut caches, &camera, true);
            let fixed_bare = shoot(&loaded, &frame, gpu, &mut caches, &camera, false);
            let control_bare = shoot(&loaded, &control, gpu, &mut caches, &camera, false);
            let again = shoot(&loaded, &frame, gpu, &mut caches, &camera, true);
            let (leak, bare, twice) = (differing(&fixed, &leaking), differing(&fixed_bare, &control_bare), differing(&fixed, &again));
            println!("m10 camera {position:?}: stale stencil changes {leak} px with the decorators, {bare} px without; the same frame twice {twice} px");
            assert!(leak >= 500, "the decorators the floor hides must not cut the decal from {position:?} ({leak} px)");
            assert!(bare * 20 <= leak, "the control must isolate the decorators at {position:?} ({bare} px against {leak})");
            assert_eq!(differing(&fixed, &late_only), 0, "the floor clears stamps even without early depth at {position:?}");
            assert_eq!(twice, 0, "control: one frame drawn twice is the same picture");
        }
    }
}
