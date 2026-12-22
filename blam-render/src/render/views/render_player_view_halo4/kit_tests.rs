//! What must hold in levels of the editing kits, above all Ascension and
//! Zanzibar of Halo 2 Anniversary: a camera or a moment, and what the world, its
//! frame or its picture has to show. Without a kit every test skips.

use std::sync::Arc;

use blam_shade::shader_library::{ShaderLibrary, ShaderLibraryConfig};
use blam_sim::camera::camera_rules::CameraRules;
use blam_sim::camera::flying_camera::FlyingCamera;
use blam_sim::objects::object_functions::names::FunctionName;
use blam_sim::objects::object_placement::{CreationOptions, ObjectIndex, ObjectOrigin};
use blam_sim::render::render_view::View;
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_sim::tag_files::{TagKit, test_kits};
use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;
use blam_tags::{OpenTag, OpenTags, TagFieldData, TagFile, TagReferenceData, TagStore, TagVersion};

use crate::harness::world_shot::{Picture, WorldShot};
use crate::main::load_pool::{Cancel, LoadPool};
use crate::main::preview_load::{LevelRequest, LoadOptions, LoadServices, PreviewLoad};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_stages::{HdrFormat, TargetRef};
use crate::render::render_structure::InstanceOrigin;
use crate::render::views::render_view_frame::ViewInput;

const ASCENSION: &str = r"levels\sway\ca_ascension\ca_ascension";
const ZANZIBAR: &str = r"levels\sway\ca_zanzibar\ca_zanzibar";
const SIZE: [u32; 2] = [1280, 720];

/// x, y, z, yaw, pitch.
type Pose = [f32; 5];

/// The ground before the tower, and the tower.
const GROUND: Pose = [-23.54, 9.83, 7.25, -0.40, -0.30];
/// Down into the valley with its fog.
const VALLEY: Pose = [-32.08, 8.86, 8.47, -0.28889, -0.23575];

fn ascension() -> Option<WorldShot> {
    WorldShot::level(GameId::Halo2Amp, ASCENSION, Some(BspSelection::ZoneSet(0)))
}

fn camera([x, y, z, yaw, pitch]: Pose) -> View {
    FlyingCamera { position: RealPoint3d { x, y, z }, yaw, pitch, ..FlyingCamera::default() }.view(&CameraRules::H2A, SIZE)
}

fn without(shot: &WorldShot, pose: Pose, layer: Layer) -> ViewInput {
    let mut input = shot.input(camera(pose));
    input.layers = input.layers.without(layer);
    input
}

fn draw(shot: &mut WorldShot, input: &ViewInput) -> Picture {
    let picture = shot.draw(input);
    assert!(picture.stats.errors.is_empty(), "{:?}", picture.stats);
    picture
}

/// The first object that hangs on none and whose definition's path ends so.
fn object_of(shot: &WorldShot, path: &str) -> ObjectIndex {
    let objects = shot.preview.world.objects.objects();
    let found = (0u32..).zip(&objects.objects).map(|(at, object)| (ObjectIndex(at), object)).find(|(index, object)| {
        let definition = objects.definition_of(*index);
        object.parent.is_none() && definition.is_some_and(|definition| definition.tag.path.to_ascii_lowercase().ends_with(path))
    });
    found.unwrap_or_else(|| panic!("no {path} is placed")).0
}

/// The tower turns by its own power, 120 seconds for a round, and its row is
/// what every draw of it reads.
#[test]
fn a_machine_that_moves_moves_its_draw() {
    let Some(mut shot) = ascension() else { return };
    let tower = object_of(&shot, "mp_ca_sway_center_tower_device");
    let input = shot.input(camera(GROUND));
    let frame = shot.frame(&input);
    let drawn = |slot: u32| shot.preview.world.instances.get(slot).object == Some(tower);
    assert!(frame.visible.set.instances.iter().any(|(slot, _)| drawn(*slot)), "the tower is in view");

    let row = |shot: &WorldShot| (shot.preview.world.objects.revision(tower), shot.preview.world.objects.row(tower).pose.clone());
    let (before, early) = row(&shot);
    shot.advance_to(30.0);
    let (after, late) = row(&shot);
    let (early, late) = (early.expect("the tower is posed"), late.expect("the tower is posed"));
    assert_eq!(early.len(), late.len());
    assert!(early != late, "its nodes stand still");
    assert!(after > before, "the row does not say that it changed");
}

/// Equipment that raises itself for a second and is gone after `seconds`: what
/// its materials read as time goes on.
fn lives_for(shot: &mut WorldShot, object: ObjectIndex, seconds: f64) {
    const NAMES: [&str; 6] = ["alive", "activation", "body_vitality", "shield_vitality", "active_shield_vitality", "shield_depleted"];
    let mut at = |time: f64| {
        shot.advance_to(time);
        NAMES.map(|name| shot.preview.world.objects.function(object, FunctionName::of(name)).value)
    };
    let rising = at(0.25);
    assert!((rising[1] - 0.5).abs() < 0.05, "half raised after a quarter of a second: {rising:?}");
    assert_eq!(at(1.0), [1.0, 1.0, 1.0, 1.0, 1.0, 0.0]);
    assert_eq!(at(seconds - 0.1), [1.0, 1.0, 1.0, 1.0, 1.0, 0.0], "just before its end");
    assert_eq!(at(seconds + 0.1), [0.0, 0.0, 0.0, 0.0, 0.0, 1.0], "just after its end");
}

#[test]
fn the_dome_shield_lives_by_the_clock_of_the_level() {
    let Some(mut shot) = ascension() else { return };
    let dome = object_of(&shot, r"\mp_ca_ascension_dome_shield");
    lives_for(&mut shot, dome, 25.0);
}

/// Halo 4's own, whose definition says 15 seconds.
#[test]
fn the_drop_shield_has_a_lifetime_of_its_own() {
    const SHIELD: &str = r"objects\equipment\drop_shield\drop_shield_shield\drop_shield_shield";
    let Some(mut shot) = WorldShot::object(GameId::Halo4, (b"eqip", SHIELD)) else { return };
    let objects = shot.preview.world.objects.objects();
    let opened = objects.objects.iter().position(|object| matches!(object.origin, ObjectOrigin::Opened)).expect("the page has its object");
    lives_for(&mut shot, ObjectIndex(opened as u32), 15.0);
    let input = shot.input(shot.opening_camera().view(&CameraRules::HALO4, SIZE));
    assert_eq!(shot.frame(&input).stages.hdr, HdrFormat::Packed);
}

/// The level's shadow minimum lifts what a shadow takes and nothing else: where
/// the mask is whole the light is the same with and without shadows, and no
/// shadow makes a pixel brighter or black (Halo 2 Anniversary Sapien
/// `0x140C39140`).
#[test]
fn the_shadow_minimum_is_no_light() {
    let Some(mut shot) = ascension() else { return };
    let (shadowed, bare) = (shot.input(camera(GROUND)), without(&shot, GROUND, Layer::Shadows));
    let mask = shot.target(&shadowed, TargetId::ShadowMask);
    let mut light = |input: &ViewInput| draw(&mut shot, input).hdr.expect("the light has a target of its own");
    let (with, without) = (light(&shadowed), light(&bare));

    let texels = mask.as_chunks::<4>().0.iter().zip(with.as_chunks::<4>().0).zip(without.as_chunks::<4>().0);
    let (mut whole, mut wrong) = (0, 0);
    for ((mask, with), without) in texels {
        let in_shadow = mask[..3].iter().any(|channel| *channel < 1.0);
        whole += usize::from(!in_shadow);
        wrong += usize::from((0..3).any(|channel| {
            let (with, without) = (with[channel], without[channel]);
            let slack = 0.02 * without + 1.0e-3;
            with > without + slack || (!in_shadow && with < without - slack) || (without > 0.1 && with <= 0.0)
        }));
    }
    assert!(whole > 0, "nothing lies outside of a shadow");
    // Glass and effects in front read the mask of what is behind them.
    assert!(wrong * 1000 < whole, "{wrong} pixels of {whole}");
}

/// Ascension of the kit with its performance throttles as an unsaved document of
/// a name that no file has: only who reads the open scenario finds them.
fn throttled(disabled: bool) -> Option<WorldShot> {
    const THROTTLES: &str = r"levels\sway\preview_only\open_throttles";
    let kit = test_kits::kit(GameId::Halo2Amp)?;
    let tags = kit.tags();
    let raw = |tag: (&[u8; 4], &str)| TagFile::clone(&tags.raw(tag).unwrap_or_else(|why| panic!("{}: {why}", tag.1)));
    let mut scenario = raw((b"scnr", ASCENSION));
    let own = scenario.root().read_tag_ref_path("performance throttles").expect("Ascension names its throttles");
    let mut throttles = raw((b"perf", &own));
    let reference = TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(*b"perf"), THROTTLES.to_owned())) };
    scenario.root_mut().field_mut("performance throttles").expect("the field").set(TagFieldData::TagReference(reference)).expect("a reference");
    let mut root = throttles.root_mut();
    let mut flags = root.field_path_mut("Performance Throttles[0]/flags").expect("the set of one player");
    flags.flag_mut("disable patchy fog").expect("the flag").set(disabled).expect("a flag");

    let open = OpenTags::default();
    for (id, (group, name, tag)) in (1u64..).zip([(b"scnr", ASCENSION, scenario), (b"perf", THROTTLES, throttles)]) {
        let key = tags.key((group, name)).unwrap_or_else(|why| panic!("{name}: {why}"));
        open.set(key, OpenTag { tag: Arc::new(tag), version: TagVersion::Document { id, revision: 0 } });
    }
    let store = TagStore::new(Arc::clone(kit.store().backend()), kit.store().instances().clone(), open);
    let services = LoadServices {
        kit: TagKit::new(store, kit.definitions_root().into(), kit.forms().clone()),
        shaders: ShaderLibrary::new(ShaderLibraryConfig::default()),
        sink: None,
        cancel: Cancel::default(),
        progress: Arc::default(),
        pool: LoadPool::for_app(),
    };
    let request = LevelRequest {
        scenario: ASCENSION.into(),
        selection: Some(BspSelection::ZoneSet(0)),
        creation: CreationOptions::default(),
        previous: None,
        options: LoadOptions::default(),
    };
    let loaded = PreviewLoad::new(services).level(request).unwrap_or_else(|why| panic!("{ASCENSION}: {why}"));
    Some(WorldShot::of(loaded.world))
}

#[test]
fn the_open_scenario_decides_whether_there_is_patchy_fog() {
    for disabled in [true, false] {
        let Some(mut shot) = throttled(disabled) else { return };
        let input = shot.input(camera(VALLEY));
        let frame = shot.frame(&input);
        let patchy = [StageId::PatchyFogDepth, StageId::PatchyFogLayers, StageId::PatchyFog];
        let drawn = frame.stages.stages.iter().any(|stage| patchy.contains(&stage.id));
        assert_eq!(drawn, !disabled, "disable patchy fog: {disabled}");
    }
}

/// Zanzibar places no cubemaps: what is built into the level reflects the
/// picture that its BSP names.
#[test]
fn the_rock_reflects_the_picture_of_its_bsp() {
    let Some(shot) = WorldShot::level(GameId::Halo2Amp, ZANZIBAR, None) else { return };
    let level = shot.preview.level.as_ref().expect("a level");
    assert!(level.level.scenario.cubemaps.is_empty());
    let own = level.level.scenario.bsps[0].cubemap.as_ref().expect("the BSP names a cubemap");
    assert_eq!(own.path, r"levels\sway\ca_zanzibar\bitmaps\ca_zanzibar_skybox_cube_new");
    let origins = &shot.preview.world.assets.origins.instances;
    let rock = origins.iter().position(|origin| *origin == InstanceOrigin::Instance { bsp: 0, index: 28 }).expect("the rock wall is placed");
    assert_eq!(shot.preview.world.instances.get(rock as u32).cubemap, Some(0));
}

#[test]
fn hiding_post_still_resolves_the_packed_lighting_to_the_picture() {
    let Some(mut shot) = ascension() else { return };
    let input = without(&shot, GROUND, Layer::Post);
    let frame = shot.frame(&input);
    assert_eq!(frame.stages.hdr, HdrFormat::Packed);
    let resolve = frame.stages.stages.iter().find(|stage| stage.id == StageId::Resolve).expect("the exposure resolve");
    assert!(resolve.targets.color.contains(&TargetRef::Ldr));
    assert!(!frame.stages.stages.iter().any(|stage| stage.id == StageId::Composite));
}

#[test]
fn underwater_fog_replaces_the_sorted_transparents_in_h2a() {
    let Some(mut shot) = WorldShot::level(GameId::Halo2Amp, ZANZIBAR, None) else { return };
    let water = &shot.preview.level.as_ref().expect("a level").water;
    let position = water.instances.iter().filter(|instance| !instance.debug_points.is_empty()).find_map(|instance| {
        let points = &instance.debug_points;
        let center = std::array::from_fn(|axis| points.iter().map(|p| p[axis]).sum::<f32>() / points.len() as f32);
        let [x, y, z] = center;
        let at = [center, [x, y, z - 0.1], [x, y, z - 1.0]];
        at.into_iter().find(|position| water.underwater(*position).is_some())
    }).expect("a point in Zanzibar's water");
    let [x, y, z] = position;
    let input = shot.input(camera([x, y, z, 0.0, 0.0]));
    let frame = shot.frame(&input);
    assert!(frame.stages.stages.iter().any(|stage| stage.id == StageId::UnderwaterFog));
    assert!(!frame.stages.stages.iter().any(|stage| matches!(stage.id, StageId::SkyTransparents | StageId::Transparents)));
}
