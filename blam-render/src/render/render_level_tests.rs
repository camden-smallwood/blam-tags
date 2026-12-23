//! Kit render gates over the same worlds, cameras and renderer as the preview.

use blam_sim::camera::flying_camera::FlyingCamera;
use blam_sim::game::game_rules::GameRules;
use blam_sim::objects::object_placement::ObjectType;
use blam_sim::render::render_view::View;
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_sim::structures::cluster_partitions::engine_point;
use blam_tags::game::GameId;

use crate::harness::device;
use crate::harness::gates::{self, assert_close, compare};
use crate::harness::world_shot::{Picture, WorldShot};
use crate::render::render_frame_ids::StageId;
use crate::render::render_instance::DrawableTags;
use crate::render::render_layer_filter::Layer;
use crate::render::render_picking::Picked;
use crate::render::views::render_view_frame::{ViewFrame, ViewInput};

#[path = "render_level_guardian_edit_tests.rs"]
mod guardian_live_edit;

const SIZE: [u32; 2] = [640, 360];
const LSB: f32 = 1.0 / 255.0;
const RIVERWORLD: &str = r"levels\multi\riverworld\riverworld";
const M10: &str = r"levels\solo\m10\m10";

struct LevelCase {
    game: GameId,
    key: &'static str,
    scenario: &'static str,
    required: &'static [Layer],
    visr: bool,
}

const LEVELS: [LevelCase; 7] = [
    LevelCase { game: GameId::HaloCe, key: "a30", scenario: r"levels\a30\a30", required: &[Layer::Structure, Layer::Objects], visr: false },
    LevelCase { game: GameId::Halo2, key: "oldmombasa", scenario: r"scenarios\solo\03a_oldmombasa\03a_oldmombasa", required: &[Layer::Structure, Layer::Objects, Layer::Post], visr: false },
    LevelCase { game: GameId::Halo3, key: "guardian", scenario: r"levels\multi\guardian\guardian", required: &[Layer::Structure, Layer::Objects, Layer::Lights, Layer::Shadows, Layer::Flares, Layer::Post], visr: false },
    LevelCase { game: GameId::Halo3Odst, key: "sc100", scenario: r"levels\atlas\sc100\sc100", required: &[Layer::Structure, Layer::Objects, Layer::Post], visr: true },
    LevelCase { game: GameId::HaloReach, key: "settlement", scenario: r"levels\multi\30_settlement\30_settlement", required: &[Layer::Structure, Layer::Objects, Layer::Post], visr: false },
    // Valhalla's 12 nonempty cluster meshes contain only river water.
    // The opaque terrain is instanced, so these are two independent layers.
    LevelCase { game: GameId::Halo4, key: "valhalla", scenario: r"levels\multi\z11_valhalla\z11_valhalla", required: &[Layer::Instances, Layer::Objects, Layer::Water, Layer::Post], visr: false },
    LevelCase { game: GameId::Halo2Amp, key: "zanzibar", scenario: r"levels\sway\ca_zanzibar\ca_zanzibar", required: &[Layer::Structure, Layer::Objects, Layer::Post], visr: false },
];

fn opening_input(shot: &WorldShot) -> ViewInput {
    let rules = GameRules::of(shot.preview.world.assets.game).camera;
    shot.input(shot.opening_camera().view(rules, SIZE))
}

fn view_at(game: GameId, xyz: [f32; 3], yaw: f32, pitch: f32, size: [u32; 2]) -> View {
    let camera = FlyingCamera { position: engine_point(xyz), yaw, pitch, ..FlyingCamera::default() };
    camera.view(GameRules::of(Some(game)).camera, size)
}

fn draw(shot: &mut WorldShot, input: &ViewInput, case: &str) -> Picture {
    let picture = shot.draw(input);
    assert!(!picture.stats.picture_held && picture.stats.draws_waiting == 0, "{case}: picture held: {:?}", picture.stats);
    assert_eq!(picture.stats.pipelines_failed, 0, "{case}: failed draws: {:?}", picture.stats.errors);
    assert!(picture.stats.errors.is_empty(), "{case}: {:?}", picture.stats.errors);
    picture
}

fn golden(shot: &WorldShot, game: GameId, key: &str, picture: &Picture) {
    let gpu = device::gpu().unwrap_or_else(|| panic!("{key}: a picture requires an adapter"));
    let name = format!("{}-{key}", game.as_str());
    let stages = shot.stage_lines(&picture.frame);
    let _ = gates::check_kit_golden(gpu, game, &name, picture, &stages, LSB, 0);
}

fn level_golden(case: &LevelCase) {
    let Some(mut shot) = WorldShot::level(case.game, case.scenario, None) else { return };
    let input = opening_input(&shot);
    let picture = draw(&mut shot, &input, case.key);
    assert!(picture.stats.draws > 0 && picture.depth.iter().any(|&depth| depth > 0.0), "{}: opening view sees no geometry", case.key);
    let again = draw(&mut shot, &input, case.key);
    assert_close(&picture.ldr, &again.ldr, LSB, 0);
    assert!(shot.evict_images() > 0);
    let refilled = draw(&mut shot, &input, case.key);
    assert_eq!(picture.stats.draws, refilled.stats.draws);
    assert_eq!(picture.stats.triangles, refilled.stats.triangles);
    assert_close(&picture.ldr, &refilled.ldr, LSB, 0);
    golden(&shot, case.game, case.key, &picture);
    eprintln!("{}: {} draws, {} instances, {} triangles in one frame", case.key, picture.stats.draws, picture.stats.instances, picture.stats.triangles);
}

fn is_one_of(frame: &ViewFrame, ids: &[StageId]) -> bool {
    frame.stages.stages.iter().any(|stage| ids.contains(&stage.id))
}

fn level_toggles(case: &LevelCase) {
    let Some(mut shot) = WorldShot::level(case.game, case.scenario, None) else { return };
    let available = shot.preview.world.game.layers();
    for &layer in case.required {
        assert!(available.has(layer), "{}: {} is missing from the menu", case.key, layer.key());
    }
    assert_eq!(available.visr, case.visr, "{}: VISR availability", case.key);

    // Zanzibar's only nonempty cluster mesh is in cluster 5. Look down
    // toward it from the recorded spawn; the level opening test above
    // separately checks the horizontal camera.
    let mut input = if case.game == GameId::Halo2Amp {
        shot.input(view_at(case.game, [-15.805673, 0.097094774, 2.3325815], 0.785_398_3, -0.350_000_08, [1600, 1000]))
    } else {
        opening_input(&shot)
    };
    // The frame must start drawing with the same eye and clock for every toggle.
    let on = draw(&mut shot, &input, case.key);
    for layer in Layer::ALL.into_iter().filter(|&layer| available.has(layer)) {
        input.layers.set(layer, false);
        let key = format!("{}-without-{}", case.key, layer.key());
        let off = draw(&mut shot, &input, &key);
        let world = &shot.preview.world;
        assert!(off.frame.visible.set.instances.iter().all(|&(slot, _)| world.instances.get(slot).layer != layer), "{key}: a hidden instance is still visible");
        if layer == Layer::Structure || (case.game == GameId::Halo4 && layer == Layer::Instances) {
            assert!(compare(&on.ldr, &off.ldr, LSB).differing > 0, "{key}: hiding the level geometry did not change the picture");
        }
        if case.game == GameId::Halo3 {
            halo3_lighting_toggle(layer, &on.frame, &off.frame, &key);
        }
        golden(&shot, case.game, &key, &off);
        input.layers.set(layer, true);
        let restored = draw(&mut shot, &input, case.key);
        assert!(on.frame.stages.stages.iter().map(|stage| stage.id).eq(restored.frame.stages.stages.iter().map(|stage| stage.id)), "{key}: stage order did not return");
        assert_close(&on.ldr, &restored.ldr, LSB, 0);
    }
    if available.visr {
        input.layers.visr = true;
        let visr = draw(&mut shot, &input, "VISR");
        assert!(is_one_of(&visr.frame, &[StageId::Visr]) && !is_one_of(&on.frame, &[StageId::Visr]));
        assert!(compare(&on.ldr, &visr.ldr, LSB).differing > 0, "VISR did not change the picture");
        golden(&shot, case.game, "sc100-with-visr", &visr);
        input.layers.visr = false;
        assert_close(&on.ldr, &draw(&mut shot, &input, case.key).ldr, LSB, 0);
    }
}

// Guard the lighting features independently, including features whose light,
// caster or flare can be outside the fixed opening view.
fn halo3_lighting_toggle(layer: Layer, on: &ViewFrame, off: &ViewFrame, key: &str) {
    let gone: &[StageId] = match layer {
        Layer::Lights => &[StageId::ScreenLights, StageId::ForwardLights, StageId::RerenderLight],
        Layer::Shadows => &[StageId::ShadowMap, StageId::ShadowStencil, StageId::ShadowApply, StageId::SelfShadowMap],
        Layer::Flares => &[StageId::FlareCount, StageId::Flares, StageId::SunGlow],
        Layer::Sky | Layer::Structure | Layer::Instances | Layer::Imposters | Layer::Water | Layer::Transparents | Layer::Objects | Layer::Decorators
        | Layer::DetailObjects | Layer::Decals | Layer::Fog | Layer::Weather | Layer::Particles | Layer::LightVolumes | Layer::Mirrors | Layer::Post => return,
    };
    assert!(!is_one_of(off, gone), "{key}: hidden lighting stages remain");
    // A feature can add subordinate clears and copies, but none of these
    // toggles is allowed to take another lighting feature away with it.
    let other_lighting = |frame: &ViewFrame| frame.stages.stages.iter().map(|stage| stage.id).filter(|id| !gone.contains(id)).filter(|id| matches!(
        id,
        StageId::ScreenLights | StageId::ForwardLights | StageId::RerenderLight
        | StageId::ShadowMap | StageId::ShadowStencil | StageId::ShadowApply | StageId::SelfShadowMap
        | StageId::FlareCount | StageId::Flares | StageId::SunGlow
    )).collect::<Vec<_>>();
    assert_eq!(other_lighting(on), other_lighting(off), "{key}: hid another lighting feature");
}

macro_rules! level_gates {
    ($($index:literal, $reference:ident, $toggles:ident);+ $(;)?) => {$(
        #[test]
        fn $reference() { level_golden(&LEVELS[$index]); }

        #[test]
        fn $toggles() { level_toggles(&LEVELS[$index]); }
    )+};
}

level_gates! {
    0, halo_ce_level_golden, halo_ce_layer_toggles;
    1, halo_2_level_golden, halo_2_layer_toggles;
    2, halo_3_level_golden, halo_3_layer_toggles;
    3, odst_level_golden, odst_layer_toggles;
    4, reach_level_golden, reach_layer_toggles;
    5, halo_4_level_golden, halo_4_layer_toggles;
    6, h2a_level_golden, h2a_layer_toggles;
}

#[test]
fn basic_object_goldens() {
    for (game, path) in [
        (GameId::HaloCe, r"vehicles\warthog\warthog"),
        (GameId::Halo2, r"objects\vehicles\warthog\warthog"),
        (GameId::Halo3, r"objects\vehicles\warthog\warthog"),
        (GameId::Halo3Odst, r"objects\vehicles\warthog\warthog"),
        (GameId::HaloReach, r"objects\vehicles\human\warthog\warthog"),
        (GameId::Halo4, r"objects\vehicles\human\storm_warthog\storm_warthog"),
        (GameId::Halo2Amp, r"objects\vehicles\h2a_warthog\h2a_warthog"),
    ] {
        let Some(mut shot) = WorldShot::object(game, (b"vehi", path)) else { continue };
        let input = opening_input(&shot);
        let picture = draw(&mut shot, &input, path);
        assert!(picture.depth.iter().any(|&depth| depth > 0.0), "{path}: no model in the picture");
        golden(&shot, game, "object-warthog", &picture);
    }
}

#[test]
fn switching_bsps_and_back_keeps_every_binding_valid() {
    let scenario = r"scenarios\solo\03a_oldmombasa\03a_oldmombasa";
    let mut caches = None;
    let mut original = None;
    for bsp in [0, 1, 0, 1, 0] {
        let Some(shot) = WorldShot::level(GameId::Halo2, scenario, Some(BspSelection::SingleBsp(bsp))) else { return };
        let mut shot = shot.with_caches(caches);
        let input = opening_input(&shot);
        let picture = draw(&mut shot, &input, scenario);
        assert!(!picture.stats.errors.iter().any(|error| error.contains("its binding samples")), "BSP {bsp}: textures of another shape than their binding: {:?}", picture.stats.errors);
        if bsp == 0 {
            if let Some(original) = original.as_deref() {
                assert_close(original, &picture.ldr, LSB, 0);
            } else {
                original = Some(picture.ldr);
            }
        }
        caches = shot.into_caches();
    }
}

#[test]
fn riverworld_water_moves_with_the_level_clock() {
    let game = GameId::Halo3;
    let Some(mut shot) = WorldShot::level(game, RIVERWORLD, None) else { return };
    let world = &shot.preview.world;
    let cameras: Vec<_> = world.instances.iter().filter(|(_, instance)| instance.layer == Layer::Water).take(3).flat_map(|(_, instance)| {
        let t = &instance.transform;
        let bounds = world.assets.meshes[instance.mesh.0 as usize].desc.bounds.transformed(t);
        [[t[9], t[10], t[11]], bounds.center()]
    }).map(|[x, y, z]| view_at(game, [x - 6.0, y, z + 1.5], 0.0, -0.24, [480, 270])).collect();
    let mut early = Vec::new();
    for &camera in &cameras {
        let mut input = shot.input(camera);
        let wet = draw(&mut shot, &input, RIVERWORLD);
        input.layers.set(Layer::Water, false);
        let dry = draw(&mut shot, &input, RIVERWORLD);
        early.push((wet.ldr, dry.ldr));
    }
    shot.advance_to(2.5);
    let mut best = 0;
    for (camera, (wet_early, dry_early)) in cameras.into_iter().zip(early) {
        let mut input = shot.input(camera);
        let wet = draw(&mut shot, &input, RIVERWORLD);
        input.layers.set(Layer::Water, false);
        let dry = draw(&mut shot, &input, RIVERWORLD);
        let water_pixels = wet_early.as_chunks::<4>().0.iter().zip(wet.ldr.as_chunks::<4>().0)
            .zip(dry_early.as_chunks::<4>().0.iter().zip(dry.ldr.as_chunks::<4>().0));
        let changed = |a: &[u8; 4], b: &[u8; 4]| a.iter().zip(b).any(|(a, b)| a.abs_diff(*b) > 1);
        best = best.max(water_pixels.filter(|((a, b), (c, d))| changed(a, b) && !changed(c, d)).count());
    }
    assert!(best >= 100, "riverworld: only {best} pixels moved with the water");
}

#[test]
fn cyclotrons_elevator_draws_while_any_of_it_is_on_screen() {
    let game = GameId::Halo2;
    let Some(mut shot) = WorldShot::level(game, r"scenarios\multi\cyclotron\cyclotron", None) else { return };
    let slot = shot.preview.world.instances.iter().find_map(|(slot, instance)| {
        let t = &instance.transform;
        let at_elevator = t[9].abs() < 0.01 && (t[10] - 16.0).abs() < 0.01 && (t[11] + 1.2).abs() < 0.01;
        (at_elevator && matches!(instance.pick.decode(), Picked::Object(_))).then_some(slot)
    }).unwrap_or_else(|| panic!("cyclotron's elevator is not placed"));
    let mut drawn = |yaw, pitch| {
        let view = view_at(game, [0.91, 14.61, 4.95], yaw, pitch, [2460, 1568]);
        let input = shot.input(view);
        shot.frame(&input).visible.set.contains(slot)
    };
    for yaw in [3.0, 3.05, 3.1] {
        assert!(drawn(yaw, -0.25), "the elevator popped out at yaw {yaw}");
    }
    assert!(!drawn(3.05 - std::f32::consts::PI, 0.3), "the elevator is behind the camera");
}

#[test]
fn an_objects_effects_hide_with_it_in_every_game() {
    use std::collections::BTreeSet;

    for (game, scenario) in [
        (GameId::HaloCe, r"levels\a30\a30"),
        (GameId::Halo2, r"scenarios\multi\elongation\elongation"),
        (GameId::Halo3, r"levels\multi\guardian\guardian"),
        (GameId::Halo3Odst, r"levels\atlas\sc130\sc130"),
        (GameId::HaloReach, r"levels\multi\35_island\35_island"),
        (GameId::Halo4, r"levels\multi\ca_blood_crash\ca_blood_crash"),
        (GameId::Halo2Amp, r"levels\sway\ca_zanzibar\ca_zanzibar"),
    ] {
        let Some(mut shot) = WorldShot::level(game, scenario, None) else { continue };
        let mut input = opening_input(&shot);
        input.all_clusters = true;
        drop(shot.frame(&input));
        shot.advance_to(2.0);
        let mut effects = |input: &ViewInput| {
            let frame = shot.frame(input);
            let plan = shot.planned(&frame);
            let instances = &shot.preview.world.instances;
            plan.instances.iter().filter_map(|instance| match instances.get(instance.slot).pick.decode() {
                Picked::Effect(object) => Some(object),
                Picked::Nothing | Picked::Instance(_) | Picked::Object(_) | Picked::Other(_, _) => None,
            }).collect::<BTreeSet<_>>()
        };
        let on = effects(&input);
        input.hidden = ObjectType::creation_order(game).into();
        assert!(effects(&input).is_empty(), "{scenario} still draws a hidden object's effects");
        input.hidden = Default::default();
        assert_eq!(effects(&input), on, "{scenario} did not restore its object effects");
    }
}

#[test]
fn sky_transparents_draw_in_their_own_sort_first() {
    for (game, scenario, position, yaw, pitch) in [
        (GameId::Halo3, r"levels\multi\cyberdyne\cyberdyne", [117.25, 347.97, 32.44], 1.57, 0.0),
        (GameId::Halo4, r"levels\multi\ca_forge_ravine\ca_forge_ravine", [29.749, 46.938, 2.858], -1.5986, 0.40),
        (GameId::Halo2Amp, r"levels\sway\ca_sanctuary\ca_sanctuary", [2.39, -6.18, 8.29], 0.8681, 0.35),
    ] {
        let Some(mut shot) = WorldShot::level(game, scenario, None) else { continue };
        let input = shot.input(view_at(game, position, yaw, pitch, [1280, 720]));
        let frame = shot.frame(&input);
        let plan = shot.planned(&frame);
        let first = |id| frame.stages.stages.iter().position(|stage| stage.id == id)
            .unwrap_or_else(|| panic!("{scenario}: no {} stage", id.name()));
        let (sky, scene) = (first(StageId::SkyTransparents), first(StageId::Transparents));
        assert!(sky < scene, "{scenario}: the scene's transparents draw before the sky's");
        let is_sky = |slot| {
            let tags = shot.preview.world.instances.get(slot).tags;
            tags.intersects(DrawableTags::SKY) && !tags.intersects(DrawableTags::PATCHY_FOG)
        };
        let slots = |stage: usize| plan.stages[stage].draws.iter().flat_map(|draw| {
            plan.instances[draw.instances.start as usize..draw.instances.end as usize].iter().map(|instance| instance.slot)
        });
        assert!(!plan.stages[sky].draws.is_empty() && slots(sky).all(is_sky), "{scenario}: the sky stage must draw the sky's blended parts only");
        assert!(!slots(scene).any(is_sky), "{scenario}: the scene's sort draws blended sky parts");
        if game == GameId::Halo2Amp {
            // Sanctuary's patchy fog sheet also carries SKY to remain visible.
            // It must still appear in the scene after the optical depth pass.
            assert!(slots(scene).any(|slot| {
                let row = shot.preview.world.instances.get(slot);
                row.tags.intersects(DrawableTags::PATCHY_FOG) && row.layer == Layer::Fog
            }));
        }
    }
}

#[test]
fn riverworld_glass_floor_is_culled_in_the_transparents() {
    use crate::rasterizer::rasterizer_states::CullKey;
    use crate::render::render_mesh::PartKind;

    let game = GameId::Halo3;
    let Some(mut shot) = WorldShot::level(game, RIVERWORLD, None) else { return };
    let glass_path = r"levels\multi\riverworld\shaders\forerunner\glass_wall";
    for (height, pitch) in [(3.2, -1.45), (1.7, 1.45)] {
        let mut input = shot.input(view_at(game, [80.0, -146.7, height], 0.0, pitch, [480, 270]));
        let with = draw(&mut shot, &input, RIVERWORLD);
        let plan = shot.planned(&with.frame);
        let assets = &shot.preview.world.assets;
        let mut panes = 0;
        for (stage, draws) in with.frame.stages.stages.iter().zip(&plan.stages) {
            for draw in &draws.draws {
                let origin = &assets.materials[draw.material.0 as usize].origin;
                if !origin.as_ref().is_some_and(|origin| origin.shader.name.as_str().starts_with(glass_path)) {
                    continue;
                }
                let part = &assets.meshes[draw.mesh.0 as usize].desc.parts[usize::from(draw.part)];
                assert_eq!(part.kind, PartKind::Transparent);
                assert_eq!(stage.id, StageId::Transparents);
                // c_transparency_renderer::render (MCC 0x1802A92EC) only
                // draws the copy facing the camera.
                assert_ne!(draw.pass.key.state.cull, CullKey::NONE);
                panes += 1;
            }
        }
        assert!(panes > 0, "no glass was submitted at height {height}");
        input.layers.set(Layer::Transparents, false);
        let without = draw(&mut shot, &input, RIVERWORLD);
        assert!(compare(&with.ldr, &without.ldr, LSB).differing > 0, "the glass did not affect the image at height {height}");
    }
}

#[test]
fn construct_meters_down_from_its_initial_exposure() {
    use crate::render::render_frame_ids::TargetId;

    let game = GameId::Halo3;
    let scenario = r"levels\multi\construct\construct";
    let Some(mut shot) = WorldShot::level(game, scenario, None) else { return };
    let input = shot.input(view_at(game, [0.54, -20.54, 7.33], 4.71, -0.1, [640, 400]));
    let initial = shot.frame(&input);
    let camera = initial.game.halo3().unwrap_or_else(|| panic!("construct has no Halo 3 camera effects"));
    assert!(camera.camera_effects.exposure.auto && !initial.exposure.settled);
    let picture = draw(&mut shot, &input, scenario);
    assert!(picture.frame.exposure.settled);
    assert!(picture.frame.exposure.stops < initial.exposure.stops, "construct's sea and sky must bring exposure down");
    let meter = shot.target(&input, TargetId::Exposure);
    assert!(meter.first().is_some_and(|intensity| intensity.is_finite()), "construct's exposure surface must contain a finite intensity");
}

#[test]
fn b30_underwater_fog_has_partial_geometry_coverage() {
    use crate::render::render_frame_ids::TargetId;
    let game = GameId::HaloCe;
    let Some(mut shot) = WorldShot::level(game, r"levels\b30\b30", None) else { return };
    shot.advance_to(1.0);
    let input = shot.input(view_at(game, [-50.0, 70.0, -0.25], -1.3, -0.2, [800, 500]));
    let picture = draw(&mut shot, &input, "b30 underwater");
    let stages = &picture.frame.stages.stages;
    let first = |id| stages.iter().position(|stage| stage.id == id).expect("fog pass");
    assert!(first(StageId::CeFogScreenDepth) < first(StageId::CeFogScreenCoverage));
    assert!(first(StageId::CeFogScreenCoverage) < first(StageId::FogScreen));
    let coverage = shot.target(&input, TargetId::CeFogScreenCoverage);
    let partial = coverage.as_chunks::<4>().0.iter().filter(|rgba| (0.01..0.99).contains(&rgba[3])).count();
    assert!((1000..400_000).contains(&partial), "{partial} pixels with partial coverage");
}

#[test]
fn sanctuary_imposters_and_patchy_fog_keep_their_color() {
    let game = GameId::Halo2Amp;
    let scenario = r"levels\sway\ca_sanctuary\ca_sanctuary";
    let Some(mut shot) = WorldShot::level(game, scenario, None) else { return };
    let camera = shot.opening_camera();
    assert_eq!(camera.position.to_array(), [0.0; 3]);
    assert_eq!((camera.yaw, camera.pitch), (0.0, 0.0));
    assert!(camera.speed > 0.0 && camera.speed <= 4.0);
    {
        use crate::harness::world_shot::{graph_caps, new_view};
        use crate::render::render_stages::StageKind;

        // The first simulation tick spawns a point light after the editor
        // has already cached its warm frame.
        let world = &shot.preview.world;
        let input = shot.input(camera.view(GameRules::of(Some(game)).camera, SIZE));
        let warm = world.warm_frame(&mut new_view(world), &input, &graph_caps(world, SIZE)).unwrap();
        assert!(warm.frame.stages.stages.iter().any(|s| s.id == StageId::ScreenLights
            && matches!(&s.kind, StageKind::Draw(draw) if draw.entry.0 == "lamp_artistic_0")));
    }
    for note in &shot.preview.notes {
        assert!(!note.contains("imposters left out") && !note.contains("single-pass composite") && !note.starts_with("underwater:"), "{note}");
    }
    let eye = [-28.06, 11.70, 18.84];
    let sky = shot.input(view_at(game, eye, -1.21, 0.30, [1280, 800]));
    shot.frame(&sky);
    shot.advance_to(2.0);
    let clouds = draw(&mut shot, &sky, scenario);
    assert!(clouds.frame.stages.stages.iter().any(|s| s.id == StageId::PatchyFogLayers));
    // The diagonal fog blanket used to cover the upper left of the sky.
    let pixels = clouds.ldr.as_chunks::<4>().0;
    let region = &pixels.as_chunks::<1280>().0[627..760];
    let green: u32 = region.iter().flat_map(|row| &row[40..500]).map(|p| u32::from(p[1])).sum();
    assert!(green < 80 * 133 * 460, "Sanctuary cloud bank covered by fog");

    let ruins = shot.input(view_at(game, eye, -0.47, -0.54, [1280, 800]));
    let picture = draw(&mut shot, &ruins, scenario);
    assert!(picture.frame.stages.stages.iter().any(|s| s.id == StageId::SinglePassComposite));
    let white = picture.ldr.as_chunks::<4>().0.iter().filter(|p| p[0] > 235 && p[1] > 235).count();
    assert!(white < 3000, "Sanctuary has {white} blown-out pixels on distant geometry");
    assert!(shot.evict_images() > 0);
    let refilled = draw(&mut shot, &ruins, scenario);
    assert_eq!(picture.stats.draws, refilled.stats.draws);
    assert_close(&picture.ldr, &refilled.ldr, LSB, 0);

    // Below the distant sky mesh the lit clear is visible. Passing the raw
    // zone color to HDR makes this whole corner bloom white.
    let outside = shot.input(view_at(game, [-1533.0, -1286.0, 691.0], std::f32::consts::FRAC_PI_4, -0.35, [800, 500]));
    let exterior = draw(&mut shot, &outside, scenario);
    let clear = exterior.frame.stages.stages.iter().find(|s| s.id == StageId::StaticLighting)
        .and_then(|s| s.clear.as_ref()?.color).expect("lit clear");
    assert!((clear[0] - 0.06846).abs() < 0.0001, "{clear:?}");
    let corner = &exterior.ldr.as_chunks::<4>().0.as_chunks::<800>().0[..80];
    let green: u32 = corner.iter().flat_map(|row| &row[640..]).map(|p| u32::from(p[1])).sum();
    assert!(green < 220 * 80 * 160, "uncovered sky glows white");
}

#[test]
fn jungle_water_rings_use_their_placements_light_without_tint_flags() {
    use blam_sim::objects::object_states::ObjectLight;

    let game = GameId::Halo3;
    let Some(mut shot) = WorldShot::level(game, r"levels\solo\010_jungle\010_jungle", None) else { return };
    let view = view_at(game, [-47.15, 188.58, 7.80], -1.84, -0.36, [640, 400]);
    let input = shot.input(view);
    shot.frame(&input);
    shot.advance_to(3.0);
    let world = &shot.preview.world;
    let particles = &world.sim.effects.particles;
    let mut seen = [false; 2];
    for part in particles.parts() {
        let look = &part.definition.look;
        if look.tint_from_lightmap || look.tint_from_diffuse || !look.shader.lit_pixels {
            continue;
        }
        let mut live = Vec::new();
        particles.live(part.key, &view, &mut live);
        for emitter in live {
            let [x, y, z] = emitter.center;
            let Some(i) = [(-47.8141, 182.755), (-50.13255, 184.14745)].iter().position(|&(a, b)| {
                (x - a).abs() < 0.01 && (y - b).abs() < 0.01 && (z - 5.7).abs() < 0.1
            }) else { continue };
            let owner = part.now.object.expect("placed water effect");
            let ObjectLight::Halo3(light) = &world.objects.row(owner).light else { panic!("missing pool lighting") };
            assert_eq!(emitter.lighting, Some(light.constants));
            assert!(light.constants[0][2] > light.constants[0][0], "pool has a blue light probe");
            seen[i] = true;
        }
    }
    assert_eq!(seen, [true, true], "both the pond and waterfall rings must be present");
}

#[test]
fn guardian_respawn_point_stays_visible_when_turning_in_the_doorway() {
    let game = GameId::Halo3;
    let Some(mut shot) = WorldShot::level(game, r"levels\multi\guardian\guardian", None) else { return };
    let marker = {
        let objects = shot.preview.world.objects.objects();
        objects.iter().find_map(|(id, row)| {
            ((row.transform[9] + 10.41732).abs() < 0.01 && (row.transform[10] + 7.41219).abs() < 0.01
                && objects.definition_of(id).is_some_and(|def| def.tag.path.ends_with(r"\respawn_point"))).then_some(id)
        }).expect("Guardian doorway respawn point")
    };
    for yaw in [2.05, 2.10, 2.15, 2.20, 2.25] {
        let input = shot.input(view_at(game, [-7.95, -9.23, 18.95], yaw, -0.39, [2460, 1568]));
        let frame = shot.frame(&input);
        let world = &shot.preview.world;
        assert_eq!(frame.visible.start.map(|at| at.cluster), Some(17));
        assert_eq!(world.objects.row(marker).cluster, frame.visible.start);
        assert!(frame.visible.set.instances.iter().any(|&(slot, _)| {
            let row = world.instances.get(slot);
            row.object == Some(marker) && row.tags == DrawableTags::OBJECT
        }), "respawn point disappeared at yaw {yaw}");
    }
}

#[test]
fn halo_2_new_mombasa_bridge_surfaces_keep_their_shading() {
    let game = GameId::Halo2;
    let scenario = r"scenarios\solo\03b_newmombasa\03b_newmombasa";
    let Some(mut shot) = WorldShot::level(game, scenario, None) else { return };
    // Bottom-first pixel rectangles at the kit field of view. Only count
    // near-black or clipped areas, allowing for animation and adapter variance.
    let cases = [
        ("water", [-419.05, 328.07, 8.60], 0.18, -0.48, [13, 100, 320, 348], true, 30),
        ("toll booth", [-420.22, 322.96, -1.34], -2.43, -0.15, [250, 100, 384, 244], true, 45),
        ("evacuation sign frame", [-415.0, 326.83, -1.94], -0.19, -0.04, [90, 100, 237, 368], false, 10),
        ("barrier support", [-424.64, 321.47, -2.56], 2.6, -0.45, [224, 60, 448, 292], false, 8),
    ];
    for (label, xyz, yaw, pitch, [left, bottom, right, top], dark, limit) in cases {
        let input = shot.input(view_at(game, xyz, yaw, pitch, [640, 400]));
        let picture = draw(&mut shot, &input, scenario);
        let pixels = picture.ldr.as_chunks::<4>().0;
        let area = pixels.as_chunks::<640>().0[bottom..top].iter().flat_map(|row| &row[left..right]);
        let clipped = area.filter(|p| p[..3].iter().all(|&c| if dark { c < 16 } else { c > 248 })).count();
        assert!(clipped * 100 < limit * (right - left) * (top - bottom), "{label}: {clipped} clipped pixels");
    }
    // This car's initial sphere center is below the road. Its origin is
    // inside cluster 14, so it must be reachable without "All clusters".
    let input = shot.input(view_at(game, [-300.28, 318.67, 3.71], -0.14, 0.01, [640, 400]));
    let frame = shot.frame(&input);
    let world = &shot.preview.world;
    let objects = world.objects.objects();
    let car = objects.iter().find_map(|(id, row)| {
        ((row.transform[9] + 283.135).abs() < 0.01
            && objects.definition_of(id).is_some_and(|def| def.tag.path.ends_with(r"\uberchassis"))).then_some(id)
    }).expect("the bridge car is placed");
    assert!(frame.visible.set.instances.iter().any(|&(slot, _)| {
        let row = world.instances.get(slot);
        row.object == Some(car) && row.layer == Layer::Objects && row.tags == DrawableTags::OBJECT
    }), "the car must be visible above the road");
}

#[test]
fn forge_dry_polygon_imposter_keeps_its_baked_color() {
    let game = GameId::HaloReach;
    let scenario = r"levels\multi\forge_halo\forge_halo";
    let Some(mut shot) = WorldShot::level(game, scenario, None) else { return };
    let input = shot.input(view_at(game, [-58.78, -133.49, 6.67], 1.47, -0.06, [2460, 1568]));
    let picture = draw(&mut shot, &input, scenario);
    // A patch inside rock 787 at full imposter distance, in top-down screen
    // coordinates. The missing dry draw constant left only the fog color.
    let pixels = picture.ldr.as_chunks::<4>().0;
    let mut lit = 0;
    for y in 725..730 {
        for x in 1224..1229 {
            let [r, g, b, _] = pixels[(1567 - y) * 2460 + x];
            if [r, g, b].iter().all(|c| (85..225).contains(c)) {
                lit += 1;
            }
        }
    }
    assert!(lit >= 18, "only {lit}/25 rock pixels retained their baked color");
}

#[test]
fn forge_rocks_stay_visible_until_their_imposters_take_over() {
    use crate::render::render_structure::InstanceOrigin;
    let game = GameId::HaloReach;
    let Some(mut shot) = WorldShot::level(game, r"levels\multi\forge_halo\forge_halo", None) else { return };
    // Group 243 used to disappear at d=2.57. At Sapien's distances the
    // three meshes have already given way to their polygons at that point.
    let rocks = [298, 299, 787].map(|index| {
        shot.preview.world.assets.origins.instances.iter()
            .position(|origin| matches!(origin, InstanceOrigin::Instance { bsp: 0, index: n } if *n == index))
            .expect("Forge rock placement") as u32
    });
    let centers = [[-49.57, -62.33, 7.38], [-55.02, -62.53, 5.68], [-52.04, -65.63, 4.62]];
    let mut mixed = [false; 3];
    for d in [-27.0, -22.0, -21.0, -20.0, -19.0, -18.0, -17.0, -16.0, 0.0, 2.57, 18.0, 32.0, 2.57, -18.0, -21.0, -27.0] {
        let eye = [-53.84 - 0.04 * d, -102.49 - d, 7.72];
        let input = shot.input(view_at(game, eye, 1.532, -0.04, [2460, 1568]));
        let frame = shot.frame(&input);
        let world = &shot.preview.world;
        for (i, rock) in rocks.into_iter().enumerate() {
            let mesh = frame.visible.set.instances.iter().find(|(slot, _)| *slot == rock).map_or(0.0, |pair| pair.1);
            let imposter = frame.game.reach().unwrap().imposters.instances.iter().find_map(|&(slot, alpha)| {
                let mesh = &world.assets.meshes[world.instances.get(slot).mesh.0 as usize];
                let center = mesh.desc.bounds.sphere().center;
                center.iter().zip(centers[i]).all(|(a, b)| (a - b).abs() < 0.1).then_some(alpha)
            }).unwrap_or_default();
            assert!((mesh + imposter - 1.0).abs() <= LSB, "rock slot {rock} at {eye:?}: mesh {mesh}, imposter {imposter}");
            mixed[i] |= mesh > 0.0 && imposter > 0.0;
            if d == -27.0 { assert_eq!(mesh, 1.0); }
            if d >= -16.0 { assert_eq!(imposter, 1.0); }
            // Rock 787: transition 17.40427 / 0.9963981 with a 15% band.
            if i == 2 && d == -21.0 { assert!((0.46..0.51).contains(&mesh), "{mesh}"); }
        }
    }
    assert_eq!(mixed, [true; 3]);
}

#[test]
fn reach_forge_shore_keeps_its_lighting_across_headings() {
    let game = GameId::HaloReach;
    let scenario = r"levels\multi\forge_halo\forge_halo";
    let Some(mut shot) = WorldShot::level(game, scenario, None) else { return };
    for yaw in [-1.35, -1.85, -2.35] {
        let input = shot.input(view_at(game, [-0.92, 42.45, 15.74], yaw, -0.48, [640, 400]));
        let picture = draw(&mut shot, &input, scenario);
        // The shoreline and cliff occupy over half the frame. Losing the
        // deferred attachments leaves almost all of that area near black.
        let black = picture.ldr.as_chunks::<4>().0.iter().filter(|p| p[..3].iter().all(|&c| c < 25)).count();
        assert!(black < 640 * 400 / 5, "Forge shoreline at yaw {yaw}: {black} near-black pixels");
    }
}

#[test]
fn reach_m10_scorch_decals_do_not_burn_out_the_courtyard() {
    let game = GameId::HaloReach;
    let Some(mut shot) = WorldShot::level(game, M10, None) else { return };
    let input = shot.input(view_at(game, [72.02, 44.45, -4.98], -2.23, -0.52, [640, 400]));
    let picture = draw(&mut shot, &input, M10);
    let white = picture.ldr.as_chunks::<4>().0.iter().filter(|p| p[..3].iter().all(|&c| c > 245)).count();
    assert!(white < 640 * 400 / 50, "m10 scorch decals: {white} clipped pixels");
}

#[test]
fn m10_kiva_grass_uses_the_first_sky_analytical_sun() {
    use crate::render::render_stages::{OverrideValue, StageKind};

    let game = GameId::HaloReach;
    let Some(mut shot) = WorldShot::level(game, M10, Some(BspSelection::ZoneSet(5))) else { return };
    let input = shot.input(view_at(game, [389.49, 213.54, -12.51], 0.195, -0.016, [1280, 800]));
    let picture = draw(&mut shot, &input, M10);
    let assembly = &shot.preview.level.as_ref().unwrap().assembly;
    let (_, [r, g, b]) = assembly.reach().unwrap().skies[0].sun.unwrap();
    assert!(r > 2.0 && g > 2.0 && b > 2.0);
    let mut count = 0;
    for stage in picture.frame.stages.stages.iter().filter(|stage| stage.id == StageId::Decorators) {
        let StageKind::Draw(draw) = &stage.kind else { continue };
        for (_, name, value) in &draw.overrides.as_ref().unwrap().values {
            if *name == "v_analytical_light_intensity" {
                assert_eq!(*value, OverrideValue::Vec4([r, g, b, 0.0]));
                count += 1;
            }
        }
    }
    assert!(count > 0);
}

#[test]
fn m10_decorators_under_the_floor_leave_the_decal_whole() {
    use crate::rasterizer::rasterizer_states::PassState;
    use crate::render::render_stages::StageKind;

    let game = GameId::HaloReach;
    let Some(mut shot) = WorldShot::level(game, M10, None) else { return };
    let cameras = [([70.18, 43.31, -6.19], 3.23, -0.6), ([70.29, 42.97, -6.19], 3.0, -0.7), ([70.54, 43.23, -6.02], 3.2, -0.75)];
    for (position, yaw, pitch) in cameras {
        let mut input = shot.input(view_at(game, position, yaw, pitch, SIZE));
        let fixed = draw(&mut shot, &input, M10);
        let without_prepass = |frame: &mut ViewFrame| {
            let mut found = false;
            for stage in frame.stages.stages.iter_mut().filter(|stage| matches!(stage.id, StageId::DepthPrepass | StageId::DepthPrepassFaded)) {
                if let StageKind::Draw(draw) = &mut stage.kind {
                    draw.select.tags = DrawableTags(0);
                    found = true;
                }
            }
            assert!(found, "Reach's frame has a depth prepass");
        };
        let without_stamp_clear = |frame: &mut ViewFrame| {
            without_prepass(frame);
            for stage in frame.stages.stages.iter_mut().filter(|stage| stage.id == StageId::Albedo) {
                if let StageKind::Draw(draw) = &mut stage.kind {
                    draw.state_override = Some(PassState::opaque());
                }
            }
        };
        let late = shot.draw_changed(&input, without_prepass);
        let leaking = shot.draw_changed(&input, without_stamp_clear);
        input.layers.set(Layer::Decorators, false);
        let fixed_bare = draw(&mut shot, &input, M10);
        let leaking_bare = shot.draw_changed(&input, without_stamp_clear);
        let leak = compare(&fixed.ldr, &leaking.ldr, 24.0 / 255.0).differing;
        let bare = compare(&fixed_bare.ldr, &leaking_bare.ldr, 24.0 / 255.0).differing;
        assert!(leak >= 500, "control must expose the decal cut by hidden decorators at {position:?}: {leak} pixels");
        assert!(bare * 20 <= leak, "control must isolate the decorators at {position:?}: {bare} pixels against {leak}");
        assert_close(&fixed.ldr, &late.ldr, 24.0 / 255.0, 0);
    }
}

#[test]
fn m10_rolling_instance_queries_retest_hidden_geometry() {
    use crate::cache::{Budget, ResourceCaches};
    use crate::main::load_pool::LoadPool;
    use crate::rasterizer::{SceneTargets, read_back_rgba8};
    use crate::render::render::{DrawCx, FrameState, FrameStore, ViewOutput};
    use crate::render::render_target_pool::TargetPool;
    use crate::render::views::render_view_frame::{OwnerId, ViewId, ViewState};

    let game = GameId::HaloReach;
    let Some(mut shot) = WorldShot::level(game, M10, None) else { return };
    let gpu = device::gpu().unwrap_or_else(|| panic!("m10 requires an adapter"));
    let view = view_at(game, [149.05, 56.43, 2.63], 2.424, 0.156, [640, 400]);
    let mut input = shot.input(view);
    // Compare rejected meshes without substituting imposters in their place.
    input.layers.set(Layer::Imposters, false);
    let control = draw(&mut shot, &input, M10);
    let frame = &control.frame;
    assert!(frame.stages.occlusion.is_some(), "m10 has an instance query order");

    let out = SceneTargets::for_frame(gpu, view.size, &frame.stages);
    let world = &shot.preview.world;
    let state = ViewState::new(ViewId(1), OwnerId(1), world);
    let packet = world.packet(frame.clone(), None, &state);
    let mut caches = shot.into_caches().unwrap_or_else(|| ResourceCaches::new(gpu, Budget::UNLIMITED));
    let mut targets = TargetPool::new();
    let pool = LoadPool::for_app();
    let mut store = FrameStore::new();
    let output = ViewOutput { ldr: out.ldr, size: out.size };
    let mut first = None;
    let mut tested = false;
    let mut app_frame = crate::render::render::next_app_frame(frame.app_frame);
    for _ in 0..16 {
        app_frame += 1;
        caches.begin_app_frame(app_frame);
        caches.textures.upload_finished(gpu);
        targets.begin_app_frame(app_frame);
        store.begin_app_frame(app_frame);
        let mut cx = DrawCx { gpu, caches: &mut caches, targets: &mut targets, pool: &pool };
        let mut encoders = Vec::new();
        let (state, stats) = store.draw(&mut cx, &packet, frame, &output, &mut encoders)
            .unwrap_or_else(|errors| panic!("m10: invalid frame graph: {errors:?}"));
        match state {
            FrameState::Whole => {
                assert!(stats.pipelines_failed == 0, "m10: {:?}", stats.errors);
                assert!(store.submit(gpu, &pool, encoders).expect("m10: frame submission"));
                let pixels = read_back_rgba8(gpu, &output.ldr);
                assert_close(&control.ldr, &pixels, LSB, 0);
                let rejected = frame.visible.set.instances.iter().filter(|(slot, _)| !store.history.keep(*slot, false)).count();
                tested |= rejected > *first.get_or_insert(rejected);
            }
            FrameState::Waiting(_) => {
                caches.pipelines.wait_idle();
                gpu.wait_idle();
            }
            FrameState::OutOfMemory(why) => panic!("m10: {why}"),
        }
    }
    assert!(tested, "m10's rolling tests never rejected additional covered meshes");
}
