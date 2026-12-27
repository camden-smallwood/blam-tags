//! Kit render gates over the same worlds, cameras and renderer as the preview.

use std::sync::Arc;

use blam_sim::camera::flying_camera::FlyingCamera;
use blam_sim::game::game_rules::GameRules;
use blam_sim::objects::object_functions::names::FunctionName;
use blam_sim::objects::object_placement::{ObjectIndex, ObjectType};
use blam_sim::render::render_view::View;
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_sim::structures::cluster_partitions::engine_point;
use blam_tags::game::GameId;

use crate::harness::device;
use crate::harness::gates::{self, assert_close, compare};
use crate::harness::world_shot::{Picture, WorldShot};
use crate::render::render_frame_ids::StageId;
use crate::render::render_mesh::PartKind;
use crate::render::views::render_view_frame::GameView;
use crate::render::render_instance::DrawableTags;
use crate::render::render_layer_filter::Layer;
use crate::render::render_picking::Picked;
use crate::render::render_stages::StageKind;
use crate::render::render_studio::{Backdrop, StudioLight};
use crate::render::views::render_view_frame::{ViewFrame, ViewInput};

#[path = "render_level_guardian_edit_tests.rs"]
mod guardian_live_edit;

#[path = "render_level_feature_tests.rs"]
mod level_features;

#[path = "render_level_light_tests.rs"]
mod level_lights;

#[path = "render_level_offscreen_tests.rs"]
mod level_offscreen;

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

/// Light Follows Camera lights the side the camera sees, from wherever it
/// looks: it comes from over the viewer's shoulder, not from behind the object.
/// `BABOON_TEST_SHOT_DIR`: a folder for the pictures.
#[test]
fn a_light_that_follows_the_camera_lights_what_it_sees() {
    for (game, path) in [
        (GameId::HaloCe, r"vehicles\banshee\banshee"),
        (GameId::HaloCe, r"vehicles\warthog\warthog"),
        (GameId::Halo2, r"objects\vehicles\warthog\warthog"),
    ] {
        let Some(mut shot) = WorldShot::object(game, (b"vehi", path)) else { continue };
        let mut around = shot.opening_camera();
        let rules = GameRules::of(Some(game)).camera;
        let pivot = shot.preview.world.assets.bounds.center();
        for quarter in 0..4 {
            let mut input = shot.input(around.view(rules, [640, 400]));
            let mut brightness = |shot: &mut WorldShot, light: StudioLight, name: &str| {
                Arc::make_mut(input.studio.as_mut().expect("an object's page")).light = light;
                let picture = draw(shot, &input, path);
                save_shot(shot, &picture, &format!("{}-{quarter}-{name}", path.rsplit('\\').next().unwrap_or(path)));
                let object = picture.depth.iter().zip(picture.ldr.as_chunks::<4>().0).filter(|&(&depth, _)| depth > 0.0);
                let (sum, count) = object.fold((0.0, 0.0), |(sum, count), (_, &[r, g, b, _])| (sum + f64::from(r) + f64::from(g) + f64::from(b), count + 1.0));
                sum / f64::max(count, 1.0) / 3.0
            };
            let off = brightness(&mut shot, StudioLight::Off, "off");
            let camera = brightness(&mut shot, StudioLight::Camera, "camera");
            let default = brightness(&mut shot, StudioLight::Default, "default");
            eprintln!("{game} {path} from side {quarter}: off {off:.1}, camera {camera:.1}, default {default:.1}");
            assert!(camera > off * 1.5, "{game} {path} from side {quarter}: {camera} with the light, {off} without");
            around.orbit(pivot, std::f32::consts::FRAC_PI_2, 0.0, 1.5);
        }
    }
}

/// The opening view of an object's page over `backdrop`, `camo` with its
/// camouflage switched on. `BABOON_TEST_SHOT_DIR`: a folder for the pictures.
fn over_backdrop(shot: &mut WorldShot, backdrop: Backdrop, camo: bool, name: &str) -> Picture {
    let mut input = opening_input(shot);
    let page = Arc::make_mut(input.studio.as_mut().expect("an object's page"));
    page.backdrop = backdrop;
    page.switches.camo = camo;
    let picture = draw(shot, &input, name);
    save_shot(shot, &picture, name);
    picture
}

fn save_shot(shot: &WorldShot, picture: &Picture, name: &str) {
    if let Some(folder) = std::env::var_os("BABOON_TEST_SHOT_DIR") {
        let game = shot.preview.world.assets.game.expect("a kit's world");
        let file = std::path::Path::new(&folder).join(format!("{}-{name}.png", game.as_str()));
        let [width, height] = picture.size;
        let rows = picture.ldr.chunks_exact(width as usize * 4).rev();
        let opaque: Vec<u8> = rows.flat_map(|row| row.as_chunks::<4>().0.iter().flat_map(|&[r, g, b, _]| [r, g, b, 255])).collect();
        image::save_buffer(&file, &opaque, width, height, image::ExtendedColorType::Rgba8).expect("the picture is written");
    }
}

/// A camouflaged object bends the backdrop and lets it through, instead of
/// showing the black that its light is made over.
#[test]
fn a_camouflaged_object_shows_its_backdrop() {
    const BACKDROPS: [f32; 2] = [0.1, 0.7];
    for (game, path) in [
        (GameId::HaloCe, r"characters\cyborg\cyborg"),
        (GameId::Halo2, r"objects\characters\masterchief\masterchief"),
        (GameId::Halo3, r"objects\characters\masterchief\masterchief"),
        (GameId::Halo3Odst, r"objects\characters\marine\marine"),
        (GameId::HaloReach, r"objects\characters\spartans\spartans"),
        (GameId::Halo4, r"objects\characters\storm_masterchief\storm_masterchief"),
        (GameId::Halo2Amp, r"objects\characters\storm_masterchief\storm_masterchief"),
    ] {
        let Some(mut shot) = WorldShot::object(game, (b"bipd", path)) else { continue };
        let bare = over_backdrop(&mut shot, Backdrop::Theme([BACKDROPS[0]; 3]), false, "bare");
        let [dark, light] = BACKDROPS.map(|value| over_backdrop(&mut shot, Backdrop::Theme([value; 3]), true, &format!("camo-{value}")));
        let solid: Vec<usize> = (0..bare.depth.len()).filter(|&at| bare.depth[at] > 0.0).collect();
        let mean = |picture: &Picture| solid.iter().map(|&at| f32::from(picture.ldr[at * 4 + 1]) / 255.0).sum::<f32>() / solid.len() as f32;
        let [on_dark, on_light] = [&dark, &light].map(mean);
        eprintln!("{game} {path}: {} solid, {:.3} bare, {on_dark:.3} on {}, {on_light:.3} on {}", solid.len(), mean(&bare), BACKDROPS[0], BACKDROPS[1]);
        assert!(on_light - on_dark > 0.5 * (BACKDROPS[1] - BACKDROPS[0]), "{game} {path}: the backdrop does not show through");
        // An even backdrop hides a bend, so the depth says that it was drawn.
        let laid = solid.iter().filter(|&&at| light.depth[at] > 0.0).count();
        assert!(laid * 10 > solid.len() * 9, "{game} {path}: the camouflage covers {laid} pixels of {}", solid.len());
    }
}

/// Halo 3 and ODST sort a camouflaged object as one element of the normal
/// layer at its middle among everybody else's see-through parts (Sapien
/// `0x1408603D7`, ODST `0x1408D5246`), and its own parts, glass too, are drawn
/// by that element alone (`0x140860DC0`): a group of the one list, which leaves
/// the object's parts out, and the picture behind copied by the first group.
#[test]
fn a_halo3_camouflaged_object_is_one_element_of_the_see_through_sort() {
    for game in [GameId::Halo3, GameId::Halo3Odst] {
        let Some(mut shot) = WorldShot::object(game, (b"vehi", r"objects\vehicles\warthog\warthog")) else { continue };
        let picture = over_backdrop(&mut shot, Backdrop::Theme([0.4; 3]), true, "camo-sort");
        let stages = &picture.frame.stages.stages;
        assert!(!stages.iter().any(|stage| stage.id == StageId::Camo), "{game}: the camouflage is a stage of its own");
        let lists: Vec<_> = stages
            .iter()
            .filter_map(|stage| match &stage.kind {
                StageKind::Draw(draw) if stage.id == StageId::Transparents => Some(draw),
                _ => None,
            })
            .collect();
        assert_eq!(lists.len(), 1, "{game}: the see-through parts are split");
        let groups = &lists[0].sorted_groups;
        assert_eq!(groups.len(), 1, "{game}: one camouflaged object");
        let ids: Vec<StageId> = groups[0].stages.iter().map(|stage| stage.id).collect();
        assert_eq!(ids.first(), Some(&StageId::BehindCopy), "{game}: {ids:?}");
        assert!(ids.contains(&StageId::Camo), "{game}: {ids:?}");
        let parts = lists[0].parts.as_ref().expect("the object's own parts are left out of the list");
        assert!(!parts.0.is_empty() && parts.0.iter().all(|(_, parts)| parts.is_empty()));
    }
}

/// Halo 4 and Halo 2 Anniversary sort a camouflaged object as one element at its
/// middle (Halo 4 Sapien `0x140C9BFA0`), and each copies the picture as it is at
/// its turn.
#[test]
fn a_halo4_camouflaged_object_is_one_element_of_the_see_through_sort() {
    for (game, path) in [(GameId::Halo4, r"objects\vehicles\human\storm_warthog\storm_warthog"), (GameId::Halo2Amp, r"objects\vehicles\h2a_warthog\h2a_warthog")] {
        let Some(mut shot) = WorldShot::object(game, (b"vehi", path)) else { continue };
        let picture = over_backdrop(&mut shot, Backdrop::Theme([0.4; 3]), true, "camo-sort");
        let stages = &picture.frame.stages.stages;
        assert!(!stages.iter().any(|stage| stage.id == StageId::Camo), "{game}: the camouflage is a stage of its own");
        let lists: Vec<_> = stages
            .iter()
            .filter_map(|stage| match &stage.kind {
                StageKind::Draw(draw) if stage.id == StageId::Transparents && !draw.sorted_groups.is_empty() => Some(draw),
                _ => None,
            })
            .collect();
        assert_eq!(lists.len(), 1, "{game}");
        for group in lists[0].sorted_groups.iter() {
            let ids: Vec<StageId> = group.stages.iter().map(|stage| stage.id).collect();
            assert_eq!(ids.first(), Some(&StageId::BehindCopy), "{game}: {ids:?}");
            assert!(ids.contains(&StageId::Camo), "{game}: {ids:?}");
        }
    }
}

/// Halo CE queues every part of a camouflaged object (MCC Sapien 0x6204E0):
/// its `shader_model` parts sort as its camouflage, and its see-through parts
/// (the warthog's meters and decals) wait in a list of their own (0x62099F)
/// that is drawn with their own shaders right after the object's last
/// camouflaged part (0x755BB2 to 0x755BF8), never on their own in the list.
#[test]
fn a_camouflaged_halo1_object_draws_its_see_through_parts_after_it() {
    let Some(mut shot) = WorldShot::object(GameId::HaloCe, (b"vehi", r"vehicles\warthog\warthog")) else { return };
    let picture = over_backdrop(&mut shot, Backdrop::Theme([0.4; 3]), true, "camo-see-through");
    let stages = &picture.frame.stages.stages;
    let list = stages
        .iter()
        .find_map(|stage| match &stage.kind {
            StageKind::Draw(draw) if stage.id == StageId::Transparents && !draw.sorted_groups.is_empty() => Some(draw),
            _ => None,
        })
        .expect("the camouflaged object is a group of the see-through list");
    let parts = list.parts.as_ref().expect("the object's own parts are left out of the list");
    assert!(!parts.0.is_empty() && parts.0.iter().all(|(_, parts)| parts.is_empty()));
    let ids: Vec<StageId> = list.sorted_groups[0].stages.iter().map(|stage| stage.id).collect();
    let camo = ids.iter().position(|id| *id == StageId::Camo).expect("the camouflage");
    assert_eq!(ids.get(camo + 1), Some(&StageId::Transparents), "{ids:?}");
    let StageKind::Draw(own) = &list.sorted_groups[0].stages[camo + 1].kind else { panic!("a draw") };
    assert!(own.parts.as_ref().is_some_and(|parts| parts.0.iter().any(|(_, parts)| !parts.is_empty())), "no see-through part of its own");
}

/// Halo CE hands a unit's camouflage down to the weapon it holds, and a partial
/// one covers the object's own look by its amount.
#[test]
fn a_half_camouflaged_halo1_unit_takes_its_weapon_along() {
    const BACKDROP: Backdrop = Backdrop::Theme([0.7; 3]);
    let Some(mut shot) = WorldShot::object(GameId::HaloCe, (b"bipd", r"characters\cyborg\cyborg")) else { return };
    let unit = ObjectIndex(0);
    let amount = FunctionName::of("active_camouflage");
    let mut picture = |value: f32| {
        Arc::make_mut(&mut shot.preview.world.objects).set_input(unit, amount, Some(value));
        let states = &shot.preview.world.objects;
        let held: Vec<_> = states.objects().iter().filter(|(_, row)| row.parent == Some(unit)).map(|(index, _)| index).collect();
        assert!(!held.is_empty(), "the unit holds nothing");
        for index in held {
            let state = states.row(index);
            assert_eq!((state.camo, state.camo_from), (value, (value > 0.0).then_some(unit)));
        }
        over_backdrop(&mut shot, BACKDROP, false, &format!("amount-{value}"))
    };
    let [none, half, full] = [0.0, 0.5, 1.0].map(&mut picture);
    let solid: Vec<usize> = (0..none.depth.len()).filter(|&at| none.depth[at] > 0.0).collect();
    let mean = |picture: &Picture| solid.iter().map(|&at| f32::from(picture.ldr[at * 4 + 1]) / 255.0).sum::<f32>() / solid.len() as f32;
    let [none, half, full] = [&none, &half, &full].map(mean);
    eprintln!("{none:.3} without, {half:.3} at a half, {full:.3} in full");
    assert!((half - (none + full) / 2.0).abs() < 0.02, "{none} without, {half} at a half, {full} in full");
}

/// A surface that multiplies the picture by its color multiplies the page's
/// color too where nothing solid is behind it: Halo 2 Anniversary's camouflage
/// power-up has a `multiply` shell round an opaque core, and besides it only an
/// `additive` one, which can only brighten. Counted in the light's alpha alone,
/// the shell left the backdrop as it was.
#[test]
fn a_surface_that_multiplies_darkens_the_backdrop() {
    const LIGHT: f32 = 0.7;
    let path = r"objects\multi\powerups\h2a_activecamo_blue\h2a_activecamo";
    let Some(mut shot) = WorldShot::object(GameId::Halo2Amp, (b"eqip", path)) else { return };
    let picture = over_backdrop(&mut shot, Backdrop::Theme([LIGHT; 3]), false, "multiply");
    let darker = (0..picture.depth.len())
        .filter(|&at| picture.depth[at] == 0.0 && f32::from(picture.ldr[at * 4 + 1]) / 255.0 < LIGHT - 0.04)
        .count();
    eprintln!("{path}: {darker} open pixels darker than the backdrop");
    assert!(darker > 0, "{path}: the shell leaves the backdrop as it is");
}

/// The page's color shows through an object's glass and glows, by the coverage
/// in the picture's alpha, and never replaces them.
#[test]
fn an_object_alone_blends_with_its_backdrop() {
    const DARK: f32 = 0.1;
    const LIGHT: f32 = 0.7;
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
        let dark = over_backdrop(&mut shot, Backdrop::Theme([DARK; 3]), false, "dark");
        let light = over_backdrop(&mut shot, Backdrop::Theme([LIGHT; 3]), false, "light");
        if matches!(game, GameId::HaloCe | GameId::Halo2) {
            // Drawn over the backdrop itself, in the game's own blends.
            continue;
        }
        let clear = over_backdrop(&mut shot, Backdrop::Clear, false, "clear");
        let (mut partly, mut glowing) = (0, 0);
        for (at, &depth) in clear.depth.iter().enumerate() {
            let pixel = |picture: &Picture| -> [f32; 4] { std::array::from_fn(|channel| f32::from(picture.ldr[at * 4 + channel]) / 255.0) };
            let [own, on_dark, on_light] = [&clear, &dark, &light].map(pixel);
            let covered = own[3];
            assert!(depth == 0.0 || covered == 1.0, "{path}: a solid pixel covers {covered}");
            partly += usize::from(covered > 0.05 && covered < 0.95);
            glowing += usize::from(covered < 0.05 && own[..3].iter().any(|&value| value > 0.05));
            for channel in 0..3 {
                for (shown, backdrop) in [(on_dark, DARK), (on_light, LIGHT)] {
                    let wanted = (own[channel] + backdrop * (1.0 - covered)).min(1.0);
                    assert!((shown[channel] - wanted).abs() < 2.5 * LSB, "{path}: pixel {at} is {shown:?} over {backdrop}, alone {own:?}");
                }
            }
        }
        eprintln!("{path}: {partly} pixels partly covered, {glowing} only lit");
        assert!(partly > 0, "{path}: no glass over the backdrop");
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

/// The indices of every effect part `stages` draw, those of the sorted groups
/// too.
fn effect_indices(stages: &[crate::render::render_stages::StageDesc]) -> usize {
    stages.iter().map(|stage| match &stage.kind {
        StageKind::Draw(draw) => {
            let own: usize = draw.effects.iter().flat_map(|effect| &effect.draws).map(|draw| draw.indices.len()).sum();
            own + draw.sorted_groups.iter().map(|group| effect_indices(&group.stages)).sum::<usize>()
        }
        _ => 0,
    }).sum()
}

/// Hiding every object type takes the particles, beams, light volumes and
/// sprites the objects carry out of the frame, and showing them again brings
/// back the same draws. What stands on no object (a scenario's effects) stays,
/// so a level can draw fewer but not more; one of the levels must draw less.
#[test]
fn an_objects_effects_hide_with_it_in_every_game() {
    let mut fewer = Vec::new();
    let mut loaded = 0;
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
        loaded += 1;
        let mut input = opening_input(&shot);
        input.all_clusters = true;
        drop(shot.frame(&input));
        shot.advance_to(2.0);
        let mut drawn = |input: &ViewInput| effect_indices(&shot.frame(input).stages.stages);
        let on = drawn(&input);
        input.hidden = ObjectType::creation_order(game).into();
        let hidden = drawn(&input);
        assert!(hidden <= on, "{scenario} draws more effects with its objects hidden: {hidden} of {on} indices");
        input.hidden = Default::default();
        assert_eq!(drawn(&input), on, "{scenario} did not restore its object effects");
        if hidden < on {
            fewer.push(scenario);
        }
    }
    assert!(loaded == 0 || !fewer.is_empty(), "no level drew fewer effects with its objects hidden");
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
    use blam_sim::effects::particles::look::ParticleLighting;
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
        if look.tint_from_lightmap || look.tint_from_diffuse || look.shader.lighting != ParticleLighting::PerPixel {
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
                store.submit(gpu, &pool, encoders).expect("m10: frame submission");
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

/// The stage ids of a level's warm frame. Every frame target that a stage of
/// `checked` names is one the frame declares.
fn warm_stage_ids(game: GameId, scenario: &str, selection: Option<BspSelection>, checked: &[StageId]) -> Option<Vec<StageId>> {
    use crate::harness::world_shot::{graph_caps, new_view};
    use crate::render::render_stages::TargetRef;

    let shot = WorldShot::level(game, scenario, selection)?;
    let world = &shot.preview.world;
    let input = opening_input(&shot);
    let warm = world.warm_frame(&mut new_view(world), &input, &graph_caps(world, SIZE)).expect("a warm frame");
    let frame = &warm.frame.stages;
    for stage in frame.stages.iter().filter(|stage| checked.contains(&stage.id)) {
        let named = stage.targets.color.iter().chain(&stage.targets.depth).chain(&stage.targets.inputs).chain(stage.reads.iter().map(|(target, _)| target));
        for target in named {
            if let TargetRef::Frame(id) = target {
                assert!(frame.targets.iter().any(|known| known.id == *id), "{scenario}: {:?} names {id:?}, which the warm frame does not declare", stage.id);
            }
        }
    }
    Some(frame.stages.iter().map(|stage| stage.id).collect())
}

/// Halo CE's and Halo 2's lights, object shadows and sun glow are asked for
/// while the level loads, whether or not the opening camera sees one. The kit's
/// bloodgulch names no sky, so Halo CE's sun is a30's (`skydusk0`, whose sun
/// has a glow).
#[test]
fn warm_frames_ask_for_lights_shadows_and_the_sun() {
    let halo1 = [StageId::DynamicLights, StageId::SpecularLights, StageId::ShadowMap, StageId::ShadowBlurAcross, StageId::ShadowApply];
    let halo1_sun = [StageId::SunGlowMask, StageId::SunGlowCopy, StageId::SunGlowBlur, StageId::SunGlow];
    let halo2 = [
        StageId::LightShadowMap, StageId::LightAlbedo, StageId::LightReceivers, StageId::LightDiffuse, StageId::LightSpecular,
        StageId::SunGlowMask, StageId::SunGlowCopy, StageId::SunGlowBlur, StageId::SunGlow,
    ];
    for (game, scenario, selection, wanted) in [
        (GameId::HaloCe, r"levels\test\bloodgulch\bloodgulch", None, &halo1[..]),
        (GameId::HaloCe, r"levels\a30\a30", None, &halo1_sun[..]),
        (GameId::Halo2, r"scenarios\solo\03a_oldmombasa\03a_oldmombasa", Some(BspSelection::SingleBsp(1)), &halo2[..]),
    ] {
        let Some(ids) = warm_stage_ids(game, scenario, selection, wanted) else { continue };
        for id in wanted {
            assert!(ids.contains(id), "{scenario}: the warm frame has no {id:?}");
        }
    }
}

/// The post passes that a cluster's camera fx entry switches on are asked for
/// while the level loads, whatever the opening cluster's entry says.
#[test]
fn warm_frames_ask_for_the_post_of_every_cluster() {
    let halo3 = [
        StageId::LightShaftsExtract, StageId::LightShaftsMarch, StageId::LightShaftsAdd,
        StageId::SsaoMask, StageId::SsaoBlur, StageId::SsaoApply, StageId::Exposure,
    ];
    for (game, scenario, wanted) in [
        (GameId::Halo3, r"levels\multi\guardian\guardian", &halo3[..]),
        (GameId::Halo3Odst, r"levels\atlas\sc100\sc100", &[StageId::Exposure][..]),
        (GameId::Halo4, r"levels\multi\z11_valhalla\z11_valhalla", &[StageId::Exposure, StageId::Composite][..]),
        (GameId::Halo2Amp, r"levels\sway\ca_zanzibar\ca_zanzibar", &[StageId::Exposure, StageId::Composite][..]),
    ] {
        let Some(ids) = warm_stage_ids(game, scenario, None, wanted) else { continue };
        for id in wanted {
            assert!(ids.contains(id), "{scenario}: the warm frame has no {id:?}");
        }
    }
}

/// Halo CE's effect scenery runs on the level clock: from a camera above one
/// of a10's steam jets (`scenery\emitters\steam jets\steam jets`, placed at
/// load), the sprites of the level's particles and particle systems at one
/// second differ from those a second later, and both moments draw some.
#[test]
fn ce_effect_scenery_runs_on_the_level_clock() {
    let game = GameId::HaloCe;
    let Some(mut shot) = WorldShot::level(game, r"levels\a10\a10", None) else { return };
    let steam = {
        let objects = shot.preview.world.objects.objects();
        let found = (0u32..).zip(&objects.objects).map(|(at, _)| ObjectIndex(at)).find(|&index| {
            objects.definition_of(index).is_some_and(|definition| definition.tag.path.eq_ignore_ascii_case(r"scenery\emitters\steam jets\steam jets"))
        });
        found.expect("a10 places steam jets at load")
    };
    // The game makes a level's new particles only in the clusters its eyes
    // activate (Sapien 0x4B3EA0, `render_world`): the camera stands inside
    // the level, above the jet or out along its front, looking at it.
    let transform = shot.preview.world.objects.row(steam).transform;
    let jet = [transform[9], transform[10], transform[11]];
    let front = [transform[0], transform[1], transform[2]];
    let candidates = [4.0f32, 2.0, 1.0, 0.5].into_iter().flat_map(|distance| {
        let above = ([jet[0], jet[1], jet[2] + distance], 0.0, -1.5);
        let out = std::array::from_fn::<f32, 3, _>(|axis| jet[axis] + front[axis] * distance);
        let back = (-front[1]).atan2(-front[0]);
        let pitch = (-front[2]).clamp(-1.0, 1.0).asin().clamp(-1.5, 1.5);
        [above, (out, back, pitch)]
    });
    let mut chosen = None;
    for (eye, yaw, pitch) in candidates {
        let input = shot.input(view_at(game, eye, yaw, pitch, SIZE));
        let frame = shot.frame(&input);
        if frame.visible.start.is_some() {
            chosen = Some(input);
            break;
        }
    }
    let input = chosen.expect("a camera by a10's steam jet stands inside the level");
    let sprites = |shot: &WorldShot| {
        let mut out = Vec::new();
        shot.preview.world.sim.effects.classic.quads(&input.view, &mut out);
        out.into_iter().map(|sprite| sprite.corners).collect::<Vec<_>>()
    };
    shot.advance_to(1.0);
    let first = sprites(&shot);
    shot.advance_to(2.0);
    let later = sprites(&shot);
    eprintln!("a10 steam: {} sprites at 1 s, {} at 2 s", first.len(), later.len());
    assert!(!first.is_empty() && !later.is_empty(), "the steam draws");
    assert_ne!(first, later, "the steam moves on with the clock");
}

/// a30's waterfall spray (`waterspray.particle`, whose second map is a
/// `zsprite`) reaches the renderer with a radius: with none it would draw as a
/// plain sprite.
#[test]
fn ce_a30_spray_has_a_zsprite_radius() {
    use blam_sim::bitmaps::bitmap_group_halo1::Anchor;
    use blam_sim::effects::classic_effects::{BigSprites, CeSprite, settle_groups};
    let game = GameId::HaloCe;
    let Some(mut shot) = WorldShot::level(game, r"levels\a30\a30", None) else { return };
    let input = shot.input(view_at(game, [56.41, -58.18, 63.96], 1.75, -0.3, SIZE));
    assert!(shot.frame(&input).visible.start.is_some(), "the camera stands inside the level");
    shot.advance_to(1.0);
    let mut sprites = Vec::new();
    shot.preview.world.sim.effects.classic.quads(&input.view, &mut sprites);
    settle_groups(&input.view, &mut sprites, &mut BigSprites::default());
    let is_zsprite = |sprite: &&CeSprite| sprite.look.secondary.as_ref().is_some_and(|map| map.anchor == Anchor::Zsprite);
    let radii: Vec<f32> = sprites.iter().filter(is_zsprite).filter_map(|sprite| Some(sprite.shader?.radius)).collect();
    assert!(!radii.is_empty(), "the spray is in flight");
    assert!(radii.iter().all(|radius| *radius > 0.0), "{radii:?}");
}

/// Halo 4 draws every placed decal (`DecalManager::RenderDecals`, neither
/// cluster nor distance: Sapien 0x14050BEC0): from cameras around a few of
/// `ca_warhouse`'s decals, the decals change the picture against one drawn
/// without them. Control: the decal stages kept but given nothing to draw
/// agree with the picture without them.
#[test]
fn warhouse_decals_change_the_picture() {
    use crate::render::render_stages::StageView;
    use crate::render::render_visibility::VisibleSet;
    let game = GameId::Halo4;
    let scenario = r"levels\multi\ca_warhouse\ca_warhouse";
    let Some(mut shot) = WorldShot::level(game, scenario, None) else { return };
    let decal_tags = DrawableTags::DECAL.union(DrawableTags::DECAL_LIT);
    let decals: Vec<_> = shot.preview.world.instances.iter().filter(|(_, instance)| instance.tags.intersects(decal_tags)).map(|(slot, _)| slot).collect();
    assert!(!decals.is_empty(), "ca_warhouse places decals");
    let differing = |a: &Picture, b: &Picture| a.ldr.as_chunks::<4>().0.iter().zip(b.ldr.as_chunks::<4>().0).filter(|(a, b)| a != b).count();
    let directions = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]];
    let mut best = 0;
    'decals: for &slot in decals.iter().step_by((decals.len() / 4).max(1)).take(4) {
        let sphere = shot.preview.world.instances.sphere(slot);
        for direction in directions {
            let back = sphere.radius + 2.5;
            let eye: [f32; 3] = std::array::from_fn(|axis| sphere.center[axis] + direction[axis] * back);
            let yaw = (-direction[1]).atan2(-direction[0]);
            let pitch = (-direction[2]).asin().clamp(-1.5, 1.5);
            let with = shot.input(view_at(game, eye, yaw, pitch, SIZE));
            let mut without = shot.input(view_at(game, eye, yaw, pitch, SIZE));
            without.layers = without.layers.without(Layer::Decals);
            let shown = draw(&mut shot, &with, scenario);
            let bare = draw(&mut shot, &without, scenario);
            let changed = differing(&shown, &bare);
            let view = with.view;
            let empty = shot.draw_changed(&with, |frame| {
                for stage in frame.stages.stages.iter_mut().filter(|stage| matches!(stage.id, StageId::DecalsAlbedo | StageId::DecalsLit)) {
                    stage.view = Some(Arc::new(StageView { view, visible: Some(VisibleSet::default()), viewport: None }));
                }
            });
            let agreed = differing(&empty, &bare);
            eprintln!("decal {slot} from {direction:?}: changes {changed} px; the empty control {agreed} px");
            assert!(agreed <= 4, "a decal stage with nothing to draw changed the picture ({agreed} px)");
            best = best.max(changed);
            if best >= 100 {
                break 'decals;
            }
        }
    }
    assert!(best >= 100, "no camera saw a decal change the picture (best {best} px)");
}

/// Guardian (Halo 3) places 78 decals whose shader bump-maps before the
/// lights (`bump_mapping` not `leave`, `render_pass` `pre_lighting`). Seen from
/// above one of them, every relief stage draws one decal, right after an
/// albedo stage whose last decal is that one: its color goes down first,
/// then its normal, before the next placed decal can change what it reads.
#[test]
fn a_bump_decal_draws_its_normal_pass_second() {
    let game = GameId::Halo3;
    let scenario = r"levels\multi\guardian\guardian";
    let Some(mut shot) = WorldShot::level(game, scenario, None) else { return };
    let bumped: Vec<u32> = shot.preview.world.instances.iter().filter(|(_, instance)| instance.tags.intersects(DrawableTags::DECAL_BUMP)).map(|(slot, _)| slot).collect();
    assert!(!bumped.is_empty(), "guardian places decals that bump-map before the lights");
    let drawn = |stage: &crate::render::render_stages::StageDesc| -> Vec<u32> {
        stage.view.as_ref().and_then(|view| view.visible.as_ref()).map_or_else(Vec::new, |visible| visible.instances.iter().map(|(slot, _)| *slot).collect())
    };
    let mut checked = 0;
    for &slot in bumped.iter().take(16) {
        let sphere = shot.preview.world.instances.sphere(slot);
        let eye = [sphere.center[0], sphere.center[1], sphere.center[2] + sphere.radius + 1.5];
        let input = shot.input(view_at(game, eye, 0.0, -1.5, SIZE));
        let frame = shot.frame(&input);
        let stages = &frame.stages.stages;
        for (at, stage) in stages.iter().enumerate().filter(|(_, stage)| stage.id == StageId::DecalsBump) {
            let relief = drawn(stage);
            assert_eq!(relief.len(), 1, "one relief decal a stage: {relief:?}");
            let before = &stages[at - 1];
            assert_eq!(before.id, StageId::DecalsAlbedo, "the relief follows the albedo");
            assert_eq!(drawn(before).last(), relief.first(), "its color goes down just before its relief");
            checked += 1;
        }
        if checked > 0 {
            break;
        }
    }
    assert!(checked > 0, "no view above guardian's bump decals drew a relief stage");
}

/// Valhalla (Halo 4) at the cameras of the owner's shots f15-2129 (313: the
/// ground's crack decal `cracks_tough_valhalla`; 315 and 316: the cliff's
/// `bandage_mesa_grass2`): the pixels the decals change stay finite and lit.
/// A decal pixel is black when its light falls under a tenth of the same
/// pixel without decals; at most 1 in 20 may be.
#[test]
fn valhalla_decals_stay_lit_at_the_users_cameras() {
    let game = GameId::Halo4;
    let scenario = r"levels\multi\z11_valhalla\z11_valhalla";
    let Some(mut shot) = WorldShot::level(game, scenario, None) else { return };
    const SHOT_SIZE: [u32; 2] = [738, 473];
    let luminance = |t: &[f32]| 0.2126 * t[0] + 0.7152 * t[1] + 0.0722 * t[2];
    let cameras: [(&str, [f32; 3], f32, f32); 3] =
        [("313", [166.18, 80.01, 5.91], -2.6195, -0.5537), ("315", [147.92, 70.04, 4.78], -2.5179, 0.9190), ("316", [149.04, 68.63, 5.30], -2.3360, 0.4032)];
    for (name, eye, yaw, pitch) in cameras {
        let with = shot.input(view_at(game, eye, yaw, pitch, SHOT_SIZE));
        let mut without = shot.input(view_at(game, eye, yaw, pitch, SHOT_SIZE));
        without.layers = without.layers.without(Layer::Decals);
        let lit = draw(&mut shot, &with, name).hdr.expect("Halo 4 draws light");
        let bare = draw(&mut shot, &without, name).hdr.expect("Halo 4 draws light");
        let (mut covered, mut black, mut unfinite) = (0usize, 0usize, 0usize);
        for (with, bare) in lit.as_chunks::<4>().0.iter().zip(bare.as_chunks::<4>().0) {
            if with[..3].iter().any(|v| !v.is_finite()) {
                unfinite += 1;
                continue;
            }
            let (a, b) = (luminance(with), luminance(bare));
            if (a - b).abs() <= 1e-4 {
                continue;
            }
            covered += 1;
            black += usize::from(a < 0.1 * b);
        }
        eprintln!("{name}: the decals change {covered} px, {black} black, {unfinite} not finite");
        assert!(covered >= 200, "{name}: the decals changed only {covered} px: not the owner's view of a decal");
        assert_eq!(unfinite, 0, "{name}: non-finite pixels");
        assert!(black * 20 <= covered, "{name}: {black} of {covered} decal pixels black");
    }
}

/// m10's ramp grates (BSP 2, instances 1953 to 1955) are cutouts: seen
/// through them, the ramp both covers the level behind (nearer depth than the
/// picture without the grates) and leaves it open (the same depth). A cutout
/// drawn solid has no open pixels.
#[test]
fn m10_grate_cutouts_keep_their_holes() {
    use crate::render::render_structure::InstanceOrigin;
    const GRATE_SIZE: [u32; 2] = [784, 500];
    let game = GameId::HaloReach;
    let Some(mut shot) = WorldShot::level(game, M10, None) else { return };
    let grate: Vec<u32> = (0..).zip(shot.preview.world.assets.origins.instances.iter())
        .filter(|(_, origin)| matches!(origin, InstanceOrigin::Instance { bsp: 2, index: 1953..=1955 }))
        .map(|(slot, _)| slot)
        .collect();
    assert!(!grate.is_empty(), "m10 places the ramp's grates");
    // Rows from the top as the old shot's, the picture's from the bottom.
    let region = |[left, top, right, bottom]: [usize; 4]| {
        let [w, h] = GRATE_SIZE.map(|n| n as usize);
        (top..bottom).flat_map(move |y| (left..right).map(move |x| (h - 1 - y) * w + x))
    };
    for [x, y, z, yaw, pitch] in [[150.71, 55.10, 0.36, -0.68, -0.46], [151.43, 51.20, -1.46, 1.07, -0.22f32]] {
        let input = shot.input(view_at(game, [x, y, z], yaw, pitch, GRATE_SIZE));
        let with = draw(&mut shot, &input, M10).depth;
        let behind = shot.draw_changed(&input, |frame| {
            Arc::make_mut(&mut frame.visible).set.instances.retain(|(slot, _)| !grate.contains(slot));
        }).depth;
        let ramp = || region([390, 190, 526, 275]);
        let covered = ramp().filter(|&p| with[p] > behind[p]).count();
        let open = ramp().filter(|&p| with[p] == behind[p] && behind[p] > 0.0).count();
        assert!(covered > 500 && open > 500, "{x} {y} {z}: {covered} metal pixels, {open} pixels through the holes");
    }
}

/// The lightmap of New Mombasa's second BSP has 585 images, whose rows are more
/// bytes than a skim's payload: they once read as images without pixels, and
/// every lightmapped wall was white.
#[test]
fn new_mombasas_second_bsp_is_lit() {
    let game = GameId::Halo2;
    let scenario = r"scenarios\solo\03b_newmombasa\03b_newmombasa";
    let Some(mut shot) = WorldShot::level(game, scenario, Some(BspSelection::SingleBsp(1))) else { return };
    let unread: Vec<_> = shot.preview.notes.iter().filter(|note| note.contains("lightmap_bitmaps")).collect();
    assert!(unread.is_empty(), "{} notes: {:?}", unread.len(), unread.first());
    let size = [1230, 784];
    let input = shot.input(view_at(game, [233.56, 206.25, -5.15], -2.09, -0.42, size));
    let picture = draw(&mut shot, &input, scenario);
    if let Some(folder) = std::env::var_os("BABOON_TEST_SHOT_DIR") {
        let rows = picture.ldr.chunks_exact(size[0] as usize * 4).rev();
        let opaque: Vec<u8> = rows.flat_map(|row| row.as_chunks::<4>().0.iter().flat_map(|&[r, g, b, _]| [r, g, b, 255])).collect();
        let file = std::path::Path::new(&folder).join("halo2-newmombasa-bsp1.png");
        image::save_buffer(&file, &opaque, size[0], size[1], image::ExtendedColorType::Rgba8).expect("the picture is written");
    }
    let pixels = picture.ldr.as_chunks::<4>().0;
    let white = pixels.iter().filter(|pixel| pixel[..3].iter().all(|&channel| channel > 250)).count();
    assert!(white * 50 < pixels.len(), "{white} of {} pixels are white", pixels.len());
}

/// The ponds of New Mombasa's park are sections of the BSP whose shader has the
/// `water` flag. The flag only sorts them first in the one list of transparents
/// (MCC Sapien `0xA6F910`); the stage of the water grid draws the grid alone.
#[test]
fn new_mombasas_ponds_are_sorted_transparents() {
    let game = GameId::Halo2;
    let scenario = r"scenarios\solo\03b_newmombasa\03b_newmombasa";
    let Some(mut shot) = WorldShot::level(game, scenario, Some(BspSelection::SingleBsp(1))) else { return };
    let size = [1230, 784];
    let input = shot.input(view_at(game, [235.65, 152.08, -17.93], -1.645, -0.22, size));
    let frame = shot.frame(&input);
    let world = &shot.preview.world;
    let mut ponds = Vec::new();
    for (slot, instance) in world.instances.iter().filter(|(slot, _)| frame.visible.set.contains(*slot)) {
        for part in &world.assets.meshes[instance.mesh.0 as usize].desc.parts {
            let origin = &world.assets.materials[part.material.0 as usize].origin;
            if part.index_count > 0 && origin.as_ref().is_some_and(|origin| format!("{origin:?}").contains("park_pond")) {
                ponds.push((slot, part.kind));
            }
        }
    }
    assert!(!ponds.is_empty(), "no pond is in view");
    assert!(ponds.iter().all(|(slot, _)| ponds.contains(&(*slot, PartKind::Transparent))), "{ponds:?}");

    let wet = draw(&mut shot, &input, scenario);
    let dry = shot.draw_changed(&input, |frame| frame.stages.stages.retain(|stage| stage.id != StageId::Transparents));
    if let Some(folder) = std::env::var_os("BABOON_TEST_SHOT_DIR") {
        for (name, picture) in [("wet", &wet), ("dry", &dry)] {
            let rows = picture.ldr.chunks_exact(size[0] as usize * 4).rev();
            let opaque: Vec<u8> = rows.flat_map(|row| row.as_chunks::<4>().0.iter().flat_map(|&[r, g, b, _]| [r, g, b, 255])).collect();
            let file = std::path::Path::new(&folder).join(format!("halo2-pond-{name}.png"));
            image::save_buffer(&file, &opaque, size[0], size[1], image::ExtendedColorType::Rgba8).expect("the picture is written");
        }
    }
    let changed = compare(&wet.ldr, &dry.ldr, 8.0 / 255.0);
    assert!(changed.differing * 10 > changed.pixels, "the ponds change {} of {} pixels", changed.differing, changed.pixels);
}

/// a30's `valley` fog lies in the ravine. The boulders on its floor draw with
/// `model_fogged.vsh` and sink into the fog; with the fog's plane taken from
/// the view, the same draws are clear.
#[test]
fn ce_a30_boulders_sink_into_the_valley_fog() {
    let game = GameId::HaloCe;
    let scenario = r"levels\a30\a30";
    let Some(mut shot) = WorldShot::level(game, scenario, None) else { return };
    let size = [1230, 784];
    let input = shot.input(view_at(game, [-50.65, 7.90, 84.57], -1.7, -0.6, size));
    let whole = draw(&mut shot, &input, scenario);
    let mut objects = |planar: bool| shot.draw_changed(&input, |frame| {
        frame.stages.stages.retain(|stage| matches!(stage.id, StageId::Clear | StageId::Objects));
        let GameView::Halo1(view) = &mut frame.game else { panic!("a view of Halo CE") };
        assert_eq!(view.fog.planar.mode, 1, "the valley has a fog plane");
        if !planar {
            view.fog.planar.mode = 0;
        }
    });
    let (fogged, clear) = (objects(true), objects(false));
    if let Some(folder) = std::env::var_os("BABOON_TEST_SHOT_DIR") {
        for (name, picture) in [("whole", &whole), ("fogged", &fogged), ("clear", &clear)] {
            let rows = picture.ldr.chunks_exact(size[0] as usize * 4).rev();
            let opaque: Vec<u8> = rows.flat_map(|row| row.as_chunks::<4>().0.iter().flat_map(|&[r, g, b, _]| [r, g, b, 255])).collect();
            let file = std::path::Path::new(&folder).join(format!("ce-a30-fog-{name}.png"));
            image::save_buffer(&file, &opaque, size[0], size[1], image::ExtendedColorType::Rgba8).expect("the picture is written");
        }
    }
    let changed = compare(&fogged.ldr, &clear.ldr, 8.0 / 255.0);
    assert!(changed.differing > 2_000, "the fog changes {} of {} pixels", changed.differing, changed.pixels);
    assert!(changed.differing * 2 < changed.pixels, "control: what is above the plane stays clear: {}", changed.differing);
}

/// Guardian's hologram adds its light to the picture. Its shader divides by
/// `layers_of_4`, an int option that the shader declares a float: written as 0
/// it drew nothing, with no error. The control is the same frame without the
/// hologram's instances.
#[test]
fn guardians_multilayer_hologram_is_lit() {
    let Some(mut shot) = WorldShot::level(GameId::Halo3, r"levels\multi\guardian\guardian", None) else { return };
    let world = &shot.preview.world;
    let objects = world.objects.objects();
    let (hologram, _) = objects
        .iter()
        .find(|(id, _)| objects.definition_of(*id).is_some_and(|definition| definition.tag.path.ends_with("guardian_halogram")))
        .expect("Guardian places its hologram");
    let slots: Vec<u32> = (0..world.instances.len() as u32).filter(|&slot| world.instances.get(slot).object == Some(hologram)).collect();
    let input = shot.input(view_at(GameId::Halo3, [0.17, -19.55, 19.13], 2.7478, 0.6288, SIZE));
    let with = shot.draw(&input);
    let without = shot.draw_changed(&input, |frame| {
        let visible = Arc::make_mut(&mut frame.visible);
        visible.set.instances.retain(|(slot, _)| !slots.contains(slot));
    });
    assert!(with.stats.errors.is_empty(), "{:?}", with.stats.errors);
    let (with, without) = (with.hdr.expect("a lit picture"), without.hdr.expect("a lit picture"));
    let light = |texel: &[f32; 4]| texel[0] + texel[1] + texel[2];
    let lit = with.as_chunks::<4>().0.iter().zip(without.as_chunks::<4>().0).filter(|(a, b)| light(a) > light(b) + 0.01).count();
    assert!(lit > 5_000, "the hologram lights {lit} pixels of {}", SIZE[0] * SIZE[1]);
}

/// The water of Old Mombasa's beach blends by the picture's alpha, which the
/// planar fog under it takes from the sea floor.
#[test]
fn old_mombasas_planar_fog_lets_its_water_cover_the_sea_floor() {
    let scenario = r"scenarios\solo\03a_oldmombasa\03a_oldmombasa";
    let Some(mut shot) = WorldShot::level(GameId::Halo2, scenario, Some(BspSelection::SingleBsp(1))) else { return };
    let input = shot.input(view_at(GameId::Halo2, [-459.38, -545.05, -4.01], 0.8, -0.2, SIZE));
    let whole = draw(&mut shot, &input, "beach");
    // The sea in the middle of the picture, whose rows run up.
    let sea = |picture: &Picture| {
        let row = SIZE[0] as usize * 4;
        let start = SIZE[1] as usize * 6 / 10 * row + row / 2;
        picture.ldr[start..start + 100 * 4].as_chunks::<4>().0.to_vec()
    };
    let without = |shot: &mut WorldShot, ids: &[StageId]| shot.draw_changed(&input, |frame| frame.stages.stages.retain(|stage| !ids.contains(&stage.id)));
    let under = without(&mut shot, &[StageId::Water, StageId::WaterEdgeBlend, StageId::Transparents]);
    let dry = without(&mut shot, &[StageId::Water]);
    assert!(sea(&under).iter().all(|&[.., alpha]| alpha < 32), "the fog leaves the sea floor's alpha: {:?}", sea(&under)[0]);
    let changed = sea(&whole).iter().zip(sea(&dry)).filter(|(wet, dry)| (0..3).any(|at| wet[at].abs_diff(dry[at]) > 8)).count();
    assert!(changed > 50, "the water changes {changed} of 100 pixels of the sea");
}

/// The shore's layer begins with a clear of the picture's alpha, so beyond its
/// mesh the water covers the sea floor whole and no edge shows.
#[test]
fn old_mombasas_water_is_whole_beyond_the_shores_mesh() {
    let scenario = r"scenarios\solo\03a_oldmombasa\03a_oldmombasa";
    let Some(mut shot) = WorldShot::level(GameId::Halo2, scenario, Some(BspSelection::SingleBsp(1))) else { return };
    let input = shot.input(view_at(GameId::Halo2, [-450.38, -576.18, -5.17], 1.25, -0.25, SIZE));
    let shore = shot.draw_changed(&input, |frame| {
        let stages = &mut frame.stages.stages;
        let last = stages.iter().rposition(|stage| stage.id == StageId::WaterEdgeBlend).expect("the shore");
        stages.truncate(last + 1);
    });
    // A row low in the picture: the shore's mesh at its left, the open sea at
    // its right.
    let alpha = |x: u32| shore.ldr[(SIZE[1] / 5 * SIZE[0] + x) as usize * 4 + 3];
    assert!((0..SIZE[0] / 2).any(|x| alpha(x) > 128), "the shore writes its alpha");
    let sea: Vec<u8> = (SIZE[0] * 3 / 4..SIZE[0]).map(alpha).collect();
    assert!(sea.iter().all(|&alpha| alpha == 0), "the sea keeps {:?}", sea.iter().max());
}

/// Some rows of sky show below the water's far edge. The grid's shader reads
/// the picture behind it by a place divided at each vertex, which over the
/// grid's last, longest row falls below them, so the water has none of the sky
/// in it (Sapien: a spread of 4 from the first row; 16 with the `dx9` code).
#[test]
fn zanzibars_water_has_no_sky_in_it_at_the_horizon() {
    let Some(mut shot) = WorldShot::level(GameId::Halo2, r"scenarios\multi\zanzibar\zanzibar", None) else { return };
    let size = [1624, 1023];
    let input = shot.input(view_at(GameId::Halo2, [17.73, 28.49, 2.04], 2.46, -0.105, size));
    let picture = draw(&mut shot, &input, "horizon");
    // Rows from the top, over the open sea.
    let row = |y: u32| {
        let light = (size[0] * 11 / 20..size[0] * 19 / 20).map(|x| {
            let at = ((size[1] - 1 - y) * size[0] + x) as usize * 4;
            picture.ldr[at..at + 3].iter().map(|&value| f32::from(value)).sum::<f32>() / 3.0
        });
        let light: Vec<f32> = light.collect();
        let mean = light.iter().sum::<f32>() / light.len() as f32;
        (mean, (light.iter().map(|value| (value - mean).powi(2)).sum::<f32>() / light.len() as f32).sqrt())
    };
    let edge = (size[1] / 5..size[1] * 3 / 5).max_by(|&a, &b| {
        let step = |y: u32| (row(y).0 - row(y + 2).0).abs();
        step(a).total_cmp(&step(b))
    });
    let edge = edge.expect("the picture has rows");
    let rows: Vec<(f32, f32)> = (2..14).map(|below| row(edge + below)).collect();
    assert!(row(edge - 2).0 - rows[0].0 > 20.0, "the edge at {edge}: {rows:?}");
    assert!(rows.iter().all(|&(_, spread)| spread < 6.0), "sky in the water below {edge}: {rows:?}");
}

/// Every group of this level's decorators stores cluster 0, which the beach
/// does not see: the engine gathers them by the octree's leaves alone. The
/// weeds on this beach are floating decals, laid where their rays meet it.
#[test]
fn old_mombasas_beach_has_its_decorators() {
    use crate::render::render_instance::DrawableTags;
    use crate::render::render_stages::StageKind;
    let scenario = r"scenarios\solo\03a_oldmombasa\03a_oldmombasa";
    let Some(mut shot) = WorldShot::level(GameId::Halo2, scenario, Some(BspSelection::SingleBsp(1))) else { return };
    let input = shot.input(view_at(GameId::Halo2, [-450.38, -576.18, -5.17], 1.7, -0.4, SIZE));
    let whole = draw(&mut shot, &input, "beach");
    let bare = shot.draw_changed(&input, |frame| {
        frame.stages.stages.retain(|stage| !matches!(&stage.kind, StageKind::Draw(draw) if draw.select.tags == DrawableTags::DECORATOR));
    });
    let differing = compare(&whole.ldr, &bare.ldr, 4.0 / 255.0).differing;
    assert!(differing > 100, "the decorators change {differing} pixels");
}

/// New Mombasa's skyline stands before its glowing dome, in the sky and in the
/// water that mirrors it: the sky's parts draw in the model's order. Behind
/// them, the dome's added light washes the towers out.
#[test]
fn new_mombasas_towers_stand_before_the_sky_dome() {
    use crate::render::render_stages::{DrawOrder, StageKind};
    let scenario = r"scenarios\solo\03b_newmombasa\03b_newmombasa";
    let Some(mut shot) = WorldShot::level(GameId::Halo2, scenario, Some(BspSelection::SingleBsp(1))) else { return };
    let input = shot.input(view_at(GameId::Halo2, [482.44, 10.19, 1.71], -0.1, -0.2, SIZE));
    let whole = draw(&mut shot, &input, "skyline");
    for id in [StageId::Sky, StageId::WaterReflection] {
        let stage = whole.frame.stages.stages.iter().find(|stage| stage.id == id).unwrap_or_else(|| panic!("no {id:?}"));
        let StageKind::Draw(draw) = &stage.kind else { panic!("{id:?} draws nothing") };
        assert_eq!(draw.order, DrawOrder::AsListed, "{id:?}");
    }
}

/// The gizmo drags any placement of a level: the world takes the edit, the
/// object goes along, the next frame draws, and it goes back where it was.
#[test]
fn every_placement_of_a_level_can_be_dragged() {
    use crate::render::render_scene_patch::{EditView, PlacementPose};
    let mut stuck = Vec::new();
    for case in &LEVELS {
        let Some(mut shot) = WorldShot::level(case.game, case.scenario, None) else { continue };
        let input = opening_input(&shot);
        let placements: Vec<_> = shot.preview.level.as_ref().expect("a level").scenario.placements.living().map(|(slot, row)| (slot, Arc::clone(row))).collect();
        let mut dragged = 0;
        for (slot, row) in placements {
            let Some(object) = shot.preview.world.objects.objects().of_placement(slot.0) else { continue };
            let what = format!("{}: {:?} {} at {:?}", case.key, row.kind, row.block_index, row.position);
            let from = shot.preview.world.objects.row(object).transform;
            let rides = shot.preview.world.objects.objects().get(object).is_some_and(|row| row.parent.is_some());
            let start = PlacementPose::of(&row);
            let mut away = start;
            away.position[2] += 0.5;
            for (pose, by) in [(away, 0.5), (start, 0.0)] {
                let edit = {
                    let world = &shot.preview.world;
                    let view = EditView {
                        assets: Arc::clone(&world.assets),
                        instances: Arc::clone(&world.instances),
                        objects: Arc::clone(&world.objects),
                        level: shot.preview.level.clone(),
                    };
                    world.game.editor().expect("a level's editor").moved(&view, &[(slot, pose)])
                };
                if let Err(why) = shot.preview.world.edit(edit) {
                    panic!("{what}: {why}");
                }
                let now = shot.preview.world.objects.row(object).transform;
                if !rides && (now[11] - from[11] - by).abs() > 1e-3 {
                    stuck.push(format!("{what}: {} instead of {by}", now[11] - from[11]));
                }
            }
            shot.frame(&input);
            dragged += 1;
        }
        println!("{}: {dragged} placements dragged", case.key);
        assert!(dragged > 0, "{}", case.key);
        draw(&mut shot, &input, case.key);
    }
    assert!(stuck.is_empty(), "{} stay: {stuck:#?}", stuck.len());
}

/// An object dragged to another cubemap of its level shows that one. Halo 3,
/// ODST and Reach fade to it (map 0 is the new one, map 1 the old one) and the
/// two have other pictures meanwhile. No scenario of the Halo 4 kit places one.
#[test]
fn a_dragged_object_takes_the_cubemap_of_its_new_place() {
    use blam_sim::cubemaps::cubemap::ObjectCubemap;

    use crate::render::render_scene_patch::{EditView, PlacementPose};
    for (game, scenario) in [
        (GameId::Halo3, r"levels\multi\guardian\guardian"),
        (GameId::Halo3Odst, r"levels\atlas\sc100\sc100"),
        (GameId::HaloReach, r"levels\multi\30_settlement\30_settlement"),
    ] {
        let Some(mut shot) = WorldShot::level(game, scenario, None) else { continue };
        let level = shot.preview.level.clone().expect("a level");
        let objects = shot.preview.world.objects.objects().clone();
        // A free object, and a cubemap of another image that stands in its own
        // cluster.
        let found = level.scenario.placements.living().find_map(|(slot, row)| {
            let object = objects.of_placement(slot.0)?;
            objects.get(object).filter(|row| row.parent.is_none())?;
            let state = shot.preview.world.objects.row(object);
            let has = state.cubemaps.current.filter(|_| state.sphere.radius < 3.0)?;
            level.assembly.bsps.iter().find_map(|bsp| {
                let lists = bsp.cubemaps.as_ref()?;
                lists.clusters.iter().flatten().find_map(|entry| {
                    let at = entry.position.to_array();
                    let cluster = level.cluster_at(at).filter(|cluster| cluster.bsp == bsp.index)?;
                    let there = ObjectCubemap::nearest(game, lists, cluster, at)?;
                    let differs = there.bitmap_index != 0 && (there.bsp, there.bitmap_index) != (has.bsp, has.bitmap_index);
                    differs.then(|| (slot, PlacementPose::of(row), object, has, at, there))
                })
            })
        });
        let Some((slot, start, object, has, at, there)) = found else { panic!("{scenario}: no object to drag") };
        let sphere = shot.preview.world.objects.row(object).sphere.center;
        let mut away = start;
        for axis in 0..3 {
            away.position[axis] += at[axis] - sphere[axis];
        }
        let drag = |shot: &mut WorldShot, pose| {
            let edit = {
                let world = &shot.preview.world;
                let view = EditView {
                    assets: Arc::clone(&world.assets),
                    instances: Arc::clone(&world.instances),
                    objects: Arc::clone(&world.objects),
                    level: shot.preview.level.clone(),
                };
                world.game.editor().expect("a level's editor").moved(&view, &[(slot, pose)])
            };
            shot.preview.world.edit(edit).expect("the drag");
            shot.preview.world.objects.row(object).cubemaps
        };
        let mut half_way = 0;
        let mut last = drag(&mut shot, away);
        for _ in 0..200 {
            last = drag(&mut shot, away);
            if last.blend < 1.0 {
                assert_eq!((last.current, last.last), (Some(there), Some(has)), "{scenario}");
                half_way += 1;
            }
            if last.current == Some(there) && last.blend >= 1.0 {
                break;
            }
        }
        assert_eq!((last.current, last.blend), (Some(there), 1.0), "{scenario}: from {has:?}");
        assert!(half_way > 0, "{scenario}: it did not fade");
        println!("{scenario}: {has:?} to {there:?}, {half_way} frames");
        let input = shot.input(view_at(game, [at[0] - 4.0, at[1], at[2] + 1.0], 0.0, -0.2, SIZE));
        shot.frame(&input);
        let back = drag(&mut shot, start);
        assert_eq!((back.current, back.last, back.blend), (Some(has), Some(has), 1.0), "{scenario}: put back, it has the one it had");
    }
}

/// Zanzibar's window shutters hang on arms whose shader draws nothing on an
/// object: nothing near them is plain white.
#[test]
fn zanzibars_shutter_arms_are_not_white() {
    let Some(mut shot) = WorldShot::level(GameId::Halo2, r"scenarios\multi\zanzibar\zanzibar", None) else { return };
    let toward = [7.40f32 - 9.82, -22.75 + 20.40];
    let input = shot.input(view_at(GameId::Halo2, [9.82, -20.40, 6.19], toward[1].atan2(toward[0]), -0.1, SIZE));
    let picture = draw(&mut shot, &input, "shutters");
    let white = picture.ldr.as_chunks::<4>().0.iter().filter(|&&[r, g, b, _]| r.min(g).min(b) > 240).count();
    assert!(white < 10, "{white} white pixels");
}

/// Two Halo 4 levels' first pictures: m020's emitters run thousands of
/// dispatches for a new view, and a distorting surface of ff82_scurve reads the
/// fog's table.
#[test]
fn halo_4s_busiest_levels_draw() {
    for scenario in [r"environments\solo\m020\m020", r"levels\firefight\ff82_scurve\ff82_scurve"] {
        let Some(mut shot) = WorldShot::level(GameId::Halo4, scenario, None) else { continue };
        let input = opening_input(&shot);
        draw(&mut shot, &input, scenario);
    }
}

/// Halo 3's main menu has a cluster effect that turns its hue: brown sand under
/// a blue night. Turned the other way it is green.
#[test]
fn halo_3s_main_menu_is_blue() {
    let Some(mut shot) = WorldShot::level(GameId::Halo3, r"levels\ui\mainmenu\mainmenu", None) else { return };
    let input = opening_input(&shot);
    let picture = draw(&mut shot, &input, "main menu");
    let sum = |channel: usize| picture.ldr.as_chunks::<4>().0.iter().map(|pixel| u64::from(pixel[channel])).sum::<u64>();
    let [red, green, blue] = [0, 1, 2].map(sum);
    assert!(blue * 4 > green * 5 && blue * 4 > red * 5, "red {red}, green {green}, blue {blue}");
}

/// `20_sword_slayer`'s grav lift holds a tall blue light volume (as in Reach's
/// Sapien from this camera), which is seen when it is inside the view.
#[test]
fn reachs_grav_lift_has_its_column_of_light() {
    let game = GameId::HaloReach;
    let Some(mut shot) = WorldShot::level(game, r"levels\multi\20_sword_slayer\20_sword_slayer", None) else { return };
    let size = [1224, 542];
    let view = view_at(game, [-128.11, 36.74, 23.07], 0.6, -0.03, size);
    let [x, y, _, w] = view.clip([-123.86, 39.96, 23.9]);
    let place = [(x / w + 1.0) * 0.5 * size[0] as f32, (y / w + 1.0) * 0.5 * size[1] as f32];
    let input = shot.input(view);
    let picture = draw(&mut shot, &input, "grav lift");
    let at = |x: f32, y: f32| {
        let at = (y as usize * size[0] as usize + x as usize) * 4;
        [0, 1, 2].map(|channel| f32::from(picture.ldr[at + channel]))
    };
    let (column, beside) = (at(place[0], place[1]), at(place[0] + 160.0, place[1]));
    assert!(column[2] > beside[2] + 40.0, "column {column:?}, beside {beside:?}");
}

/// s3d_turf's two water pipes drip from above the view. Their emitters have a
/// `bounding radius override` of 5, so the water falls through the picture.
#[test]
fn turfs_water_falls_from_pipes_above_the_view() {
    let game = GameId::Halo3;
    let Some(mut shot) = WorldShot::level(game, r"levels\multi\s3d_turf\s3d_turf", None) else { return };
    let view = view_at(game, [9.97, -7.75, 1.69], 1.5, -0.12, [1230, 784]);
    let input = shot.input(view);
    shot.frame(&input);
    for time in [1.0, 2.0, 3.0] {
        shot.advance_to(time);
        shot.frame(&input);
    }
    let particles = &shot.preview.world.sim.effects.particles;
    let mut live = Vec::new();
    for part in particles.parts() {
        particles.live(part.key, &view, &mut live);
    }
    for pipe in [[10.33, -5.21, 4.84], [9.86, -4.51, 4.53]] {
        let [_, up, _, w] = view.clip(pipe);
        assert!(up > w, "control: the pipe at {pipe:?} is above the view");
        let falling = live.iter().flat_map(|emitter| &emitter.particles).filter(|particle| {
            let [x, y, z] = particle.position;
            (x - pipe[0]).hypot(y - pipe[1]) < 0.25 && (0.5..4.0).contains(&z)
        });
        assert!(falling.count() > 20, "water under the pipe at {pipe:?}");
    }
}

/// It rains in h100's street. Over it lies the seam between two of its BSPs,
/// 8 units up, which is no roof.
#[test]
fn it_rains_under_h100s_open_seam() {
    let game = GameId::Halo3Odst;
    let Some(mut shot) = WorldShot::level(game, r"levels\atlas\h100\h100", Some(BspSelection::ZoneSet(0))) else { return };
    let view = view_at(game, [-33.96, -26.58, 7.53], 0.42, -0.23, SIZE);
    let input = shot.input(view);
    for time in [1.0, 1.5, 2.0] {
        shot.advance_to(time);
        shot.frame(&input);
    }
    let (input, mut dry) = (shot.input(view), shot.input(view));
    dry.layers.set(Layer::Weather, false);
    let [first, again, dry] = [&input, &input, &dry].map(|input| shot.draw(input).ldr);
    let changed = |other: &[u8]| first.iter().zip(other).filter(|(a, b)| a != b).count();
    assert_eq!(changed(&again), 0, "control: the same picture twice");
    assert!(changed(&dry) > 100, "{} values changed by the rain", changed(&dry));
}
