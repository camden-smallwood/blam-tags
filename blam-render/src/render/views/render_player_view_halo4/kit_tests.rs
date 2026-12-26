//! What must hold in levels of the editing kits, above all Ascension and
//! Zanzibar of Halo 2 Anniversary: a camera or a moment, and what the world, its
//! frame or its picture has to show. Without a kit every test skips.

use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_shade::shader_library::{ShaderLibrary, ShaderLibraryConfig};
use blam_shade::stage::{ShaderStage, StageSource};
use blam_sim::camera::camera_rules::CameraRules;
use blam_sim::camera::flying_camera::FlyingCamera;
use blam_sim::objects::object_functions::names::FunctionName;
use blam_sim::objects::object_placement::{CreationOptions, ObjectIndex, ObjectOrigin};
use blam_sim::render::render_view::View;
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_sim::tag_files::{TagKit, test_kits};
use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;
use blam_tags::math::real_math::{cross, dot, minus};
use blam_tags::{OpenTag, OpenTags, TagFieldData, TagFile, TagReferenceData, TagStore, TagVersion};

use crate::harness::world_shot::{Picture, WorldShot};
use crate::main::load_pool::{Cancel, LoadPool};
use crate::main::preview_load::{LevelRequest, LoadOptions, LoadServices, PreviewLoad};
use crate::rasterizer::rasterizer_dynamic_buffer::BindingWriter;
use crate::rasterizer::rasterizer_states::BlendKey;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_instance::InstanceLighting;
use crate::render::render_layer_filter::Layer;
use crate::render::render_picking::pick_frame;
use crate::render::render_stages::{DrawOverrides, HdrFormat, OverrideValue, StageKind, TargetDesc, TargetRef};
use crate::render::render_structure::InstanceOrigin;
use crate::render::render_visibility::camera_ray;
use crate::render::render_world::WorldRef;
use crate::render::views::render_view_frame::ViewInput;
use crate::render_methods::engine_rows::ExternTexture;
use crate::render_methods::render_method_submit::{
    DrawContext, EntryFacts, EntryName, MaterialPasses, MaterialSort, MaterialTexture, Pass, PassRef, VertexKind, next_revision,
};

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

const DROP_SHIELD: &str = r"objects\equipment\drop_shield\drop_shield_shield\drop_shield_shield";

/// `ca_gore_valley` with Halo 4's drop shield placed loose a unit over the
/// ground by its first vehicle, in an unsaved document of the scenario: no kit
/// level places one. A placed equipment has no owner and lives by its own
/// clock (`item_new`); its ability starts at its creation, so its proximity
/// mine's `self destruct time` counts from there. The shield, and the camera
/// that sees it from four units off and one up.
fn placed_drop_shield() -> Option<(WorldShot, ObjectIndex, View)> {
    let placed = |tags: &blam_sim::tag_files::Tags| {
        let mut scenario = TagFile::clone(&tags.raw((b"scnr", GORE_VALLEY)).unwrap_or_else(|why| panic!("{GORE_VALLEY}: {why}")));
        let by = match scenario.root().field_path("vehicles[0]/object data/position").map(|field| field.value()) {
            Some(Some(TagFieldData::RealPoint3d(point))) => point,
            other => panic!("ca_gore_valley's first vehicle stands nowhere: {other:?}"),
        };
        let at = RealPoint3d { z: by.z + 1.0, ..by };
        {
            let mut root = scenario.root_mut();
            let mut field = root.field_path_mut("equipment palette").expect("the equipment palette");
            let mut palette = field.as_block_mut().expect("a block");
            assert!(palette.is_empty(), "ca_gore_valley places no equipment");
            palette.add_element();
        }
        {
            let mut root = scenario.root_mut();
            let mut placements = root.field_path_mut("equipment").expect("the equipment");
            placements.as_block_mut().expect("a block").add_element();
        }
        let reference = TagReferenceData { group_tag_and_name: Some((u32::from_be_bytes(*b"eqip"), DROP_SHIELD.to_owned())) };
        for (path, value) in [
            ("equipment palette[0]/name", TagFieldData::TagReference(reference)),
            ("equipment[0]/type", TagFieldData::ShortBlockIndex(0)),
            // A new row names the level's first object name: it goes unnamed.
            ("equipment[0]/name", TagFieldData::ShortBlockIndex(-1)),
            ("equipment[0]/object data/position", TagFieldData::RealPoint3d(at)),
        ] {
            let mut root = scenario.root_mut();
            root.field_path_mut(path).unwrap_or_else(|| panic!("no {path}")).set(value).unwrap_or_else(|why| panic!("{path}: {why:?}"));
        }
        vec![(tags.key((b"scnr", GORE_VALLEY)).unwrap_or_else(|why| panic!("{GORE_VALLEY}: {why}")), scenario)]
    };
    let shot = WorldShot::level_with(GameId::Halo4, GORE_VALLEY, None, placed)?;
    let shield = object_of(&shot, r"\drop_shield_shield");
    let t = &shot.preview.world.objects.row(shield).transform;
    let eye = RealPoint3d { x: t[9] - 4.0, y: t[10], z: t[11] + 1.0 };
    let view = FlyingCamera { position: eye, yaw: 0.0, pitch: -(0.25_f32).atan(), ..FlyingCamera::default() }.view(&CameraRules::HALO4, [320, 200]);
    Some((shot, shield, view))
}

/// Halo 4's own, whose definition says 15 seconds, placed in a level. Alone on
/// its own page it is opened, not placed: it waits to be used.
#[test]
fn the_drop_shield_has_a_lifetime_of_its_own() {
    let Some((mut shot, shield, _)) = placed_drop_shield() else { return };
    lives_for(&mut shot, shield, 15.0);
    drop(shot);

    let Some(mut shot) = WorldShot::object(GameId::Halo4, (b"eqip", DROP_SHIELD)) else { return };
    let objects = shot.preview.world.objects.objects();
    let opened = ObjectIndex(objects.objects.iter().position(|object| matches!(object.origin, ObjectOrigin::Opened)).expect("the page has its object") as u32);
    shot.advance_to(16.0);
    assert_eq!(shot.preview.world.objects.function(opened, FunctionName::of("alive")).value, 1.0, "opened alone it does not expire");
    let input = shot.input(shot.opening_camera().view(&CameraRules::HALO4, SIZE));
    // An object alone counts in its light's alpha what it hides of the page.
    assert_eq!(shot.frame(&input).stages.hdr, HdrFormat::Wide);
}

/// The level's shadow minimum lifts what a shadow takes and nothing else:
/// where the mask is whole the light is the same as under a mask left whole,
/// and no shadow makes a pixel brighter or black (Halo 2 Anniversary Sapien
/// `0x140C39140`). The frame to hold it against keeps its floating shadow's
/// frustum and leaves out only the passes that write the mask: inside that
/// frustum the mask's red stands in for the lightmap's own sun
/// (`apply_shadow_mask_to_vmf`, `lerp(shadow_mask.r, analyticScalar,
/// frustum_lerp)`), so with the shadows off altogether the baked sun, which
/// may be darker than a filtered mask's edge, is not what a shadow darkens.
#[test]
fn the_shadow_minimum_is_no_light() {
    let Some(mut shot) = ascension() else { return };
    let shadowed = shot.input(camera(GROUND));
    let mask = shot.target(&shadowed, TargetId::ShadowMask);
    let with = draw(&mut shot, &shadowed).hdr.expect("the light has a target of its own");
    let whole = shot.draw_changed(&shadowed, |frame| {
        let writes_mask = |stage: &crate::render::render_stages::StageDesc| stage.targets.color.contains(&TargetRef::Frame(TargetId::ShadowMask));
        let before = frame.stages.stages.len();
        frame.stages.stages.retain(|stage| !(matches!(stage.id, StageId::ShadowApply | StageId::SunShadowApply) && writes_mask(stage)));
        assert!(frame.stages.stages.len() < before, "a pass writes the shadow mask");
    });
    assert!(whole.stats.errors.is_empty(), "{:?}", whole.stats);
    let whole = whole.hdr.expect("the light has a target of its own");

    let texels = mask.as_chunks::<4>().0.iter().zip(with.as_chunks::<4>().0).zip(whole.as_chunks::<4>().0);
    let (mut unshadowed, mut wrong) = (0, 0);
    for ((mask, with), whole) in texels {
        let in_shadow = mask[..3].iter().any(|channel| *channel < 1.0);
        unshadowed += usize::from(!in_shadow);
        let broken = (0..3).any(|channel| {
            let (with, whole) = (with[channel], whole[channel]);
            let slack = 0.02 * whole + 1.0e-3;
            with > whole + slack || (!in_shadow && with < whole - slack) || (whole > 0.1 && with <= 0.0)
        });
        wrong += usize::from(broken);
    }
    assert!(unshadowed > 0, "nothing lies outside of a shadow");
    // Glass and effects in front read the mask of what is behind them.
    assert!(wrong * 1000 < unshadowed, "{wrong} pixels of {unshadowed}");
}

/// A picture and its depth.
type Drawn = (Vec<f32>, Vec<f32>);
/// `input` drawn with and without the instances of `object`: their light and
/// their depth, and whether any of them is in view.
fn with_and_without(shot: &mut WorldShot, input: &ViewInput, object: ObjectIndex) -> ([Drawn; 2], bool) {
    let slots: Vec<u32> = shot.preview.world.instances.iter().filter(|(_, row)| row.object == Some(object)).map(|(slot, _)| slot).collect();
    let with = draw(shot, input);
    let seen = with.frame.visible.set.instances.iter().any(|(slot, _)| slots.contains(slot));
    let without = shot.draw_changed(input, |frame| {
        Arc::make_mut(&mut frame.visible).set.instances.retain(|(slot, _)| !slots.contains(slot));
    });
    assert!(without.stats.errors.is_empty(), "{:?}", without.stats);
    ([with, without].map(|picture| (picture.hdr.expect("the light has a target of its own"), picture.depth)), seen)
}

/// The pixels whose light differs.
fn changed(a: &[f32], b: &[f32]) -> usize {
    a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0).filter(|(a, b)| a[..3] != b[..3]).count()
}

/// The dome adds light while it is raised and alive, and none once it has
/// expired (25 seconds, `the_dome_shield_lives_by_the_clock_of_the_level`).
/// It never writes depth.
#[test]
fn ascension_shield_only_adds_light_during_activation() {
    let Some(mut shot) = ascension() else { return };
    let dome = object_of(&shot, r"\mp_ca_ascension_dome_shield");
    let input = shot.input(camera(VALLEY));
    for (time, lit) in [(0.25, true), (1.0, true), (26.0, false)] {
        shot.advance_to(time);
        let ([(with, with_depth), (without, without_depth)], seen) = with_and_without(&mut shot, &input, dome);
        assert!(seen || !lit, "the dome is in view at {time} s");
        assert!(with_depth == without_depth, "the additive dome changed depth at {time} s");
        let changed = changed(&with, &without);
        eprintln!("Ascension at {time} s: the dome changes {changed} pixels");
        assert_eq!(changed > 0, lit, "at {time} s");
    }
}

/// Halo 4's drop shield placed in a level (`placed_drop_shield`): the light of
/// its material follows `activation` (rising at a quarter of a second, whole
/// at one) and its emission is gone once it has expired (15 seconds), while it
/// is still drawn and adds to the picture. It never writes depth.
#[test]
fn halo4_drop_shield_material_reads_the_placed_clock() {
    let Some((mut shot, shield, view)) = placed_drop_shield() else { return };
    let input = shot.input(view);
    let [rising, full, expired] = [0.25, 1.0, 16.0].map(|time| {
        shot.advance_to(time);
        let ([(with, with_depth), (without, without_depth)], seen) = with_and_without(&mut shot, &input, shield);
        assert!(seen, "the shield is in view at {time} s");
        assert!(with_depth == without_depth, "the additive shield changed depth at {time} s");
        assert!(changed(&with, &without) > 0, "the shield adds to the picture at {time} s");
        with
    });
    assert!(changed(&rising, &full) > 0, "a half raised shield glows less than a whole one");
    assert!(changed(&full, &expired) > 0, "expiry takes the emission away");
    assert!(changed(&rising, &expired) > 0);
}

/// Ascension of the kit with its performance throttles as an unsaved document of
/// a name that no file has: only who reads the open scenario finds them. `flag`
/// of the first set is `disabled`.
fn throttled(flag: &str, disabled: bool) -> Option<WorldShot> {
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
    flags.flag_mut(flag).expect("the flag").set(disabled).expect("a flag");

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

/// Ascension of the kit with its game objects child scenario as an unsaved
/// document that `edit` changed, and the scenario the load merged.
fn ascension_with_child(edit: impl FnOnce(&mut TagFile)) -> Option<(WorldShot, Arc<blam_sim::scenario::scenario::ScenarioModel>)> {
    const CHILD: &str = r"levels\sway\ca_ascension\ca_ascension_game_objects";
    let kit = test_kits::kit(GameId::Halo2Amp)?;
    let tags = kit.tags();
    let mut child = TagFile::clone(&tags.raw((b"scnr", CHILD)).unwrap_or_else(|why| panic!("{CHILD}: {why}")));
    edit(&mut child);
    let open = OpenTags::default();
    let key = tags.key((b"scnr", CHILD)).unwrap_or_else(|why| panic!("{CHILD}: {why}"));
    open.set(key, OpenTag { tag: Arc::new(child), version: TagVersion::Document { id: 1, revision: 0 } });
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
    let scenario = Arc::clone(&loaded.level.as_ref().expect("a level").level.scenario);
    Some((WorldShot::of(loaded.world), scenario))
}

/// Halo 2 Anniversary binds no scenario device group to a device: Sapien's
/// `device_new` (`0x1412BBAA0`) starts the power and position group handles
/// at NONE (`0x1412BBADB`, `0x1412BBACA`) and makes private groups only from
/// the placement. Groups added to the game objects child and named by every
/// machine there (power 0, position 0.75) merge into the scenario and leave
/// the tower as it was, turning by its own power.
#[test]
fn ascension_child_device_edits_reach_the_tower_draw() {
    const GROUPS: [(&str, f32); 2] = [("test tower power", 0.0), ("test tower position", 0.75)];
    let Some((mut plain, _)) = ascension_with_child(|_| {}) else { return };
    let Some((mut grouped, scenario)) = ascension_with_child(|child| {
        let mut indices = [0i16; 2];
        {
            let mut root = child.root_mut();
            let mut field = root.field_mut("device groups").expect("device groups");
            let mut groups = field.as_block_mut().expect("a block");
            for (at, (name, value)) in GROUPS.into_iter().enumerate() {
                let index = groups.add_element();
                let mut group = groups.element_mut(index).expect("the new group");
                // A device group's `name` is a plain string in this game.
                let name = TagFieldData::String(name.to_owned());
                group.field_mut("name").expect("name").set(name).expect("a name");
                group.field_mut("initial value").expect("initial value").set(TagFieldData::Real(value)).expect("a value");
                indices[at] = i16::try_from(index).expect("a short index");
            }
        }
        let mut machines = 0;
        for at in 0.. {
            let mut bound = false;
            for (field, index) in ["power group (Single Player)", "position group (Single Player)"].into_iter().zip(indices) {
                let mut root = child.root_mut();
                if let Some(mut group) = root.field_path_mut(&format!("machines[{at}]/device data/{field}")) {
                    group.set(TagFieldData::ShortBlockIndex(index)).expect("a group index");
                    bound = true;
                }
            }
            if !bound {
                break;
            }
            machines += 1;
        }
        assert!(machines > 0, "the child places machines");
    }) else { return };
    for (name, value) in GROUPS {
        assert!(
            scenario.device_groups.iter().any(|group| group.name == name && group.initial_value == value),
            "the child's group {name} is merged: the control",
        );
    }
    let tower = object_of(&plain, "mp_ca_sway_center_tower_device");
    assert_eq!(object_of(&grouped, "mp_ca_sway_center_tower_device"), tower);
    let rest = |shot: &WorldShot| shot.preview.world.objects.objects().objects[tower.0 as usize].device;
    assert_eq!(rest(&grouped), rest(&plain), "the groups do not reach the tower");
    let early = grouped.preview.world.objects.row(tower).pose.clone();
    for shot in [&mut plain, &mut grouped] {
        shot.advance_to(30.0);
    }
    let late = grouped.preview.world.objects.row(tower).pose.clone();
    assert!(early.is_some() && late != early, "the tower still turns");
    assert!(late == plain.preview.world.objects.row(tower).pose.clone(), "as it turns without the groups");
}

#[test]
fn the_open_scenario_decides_whether_there_is_patchy_fog() {
    for disabled in [true, false] {
        let Some(mut shot) = throttled("disable patchy fog", disabled) else { return };
        let input = shot.input(camera(VALLEY));
        let frame = shot.frame(&input);
        let patchy = [StageId::PatchyFogDepth, StageId::PatchyFogLayers, StageId::PatchyFog];
        let drawn = frame.stages.stages.iter().any(|stage| patchy.contains(&stage.id));
        assert_eq!(drawn, !disabled, "disable patchy fog: {disabled}");
    }
}

/// `disable anti aliasing` of the throttles the open scenario names takes the
/// smoothing of the picture away; without it the picture is smoothed.
#[test]
fn the_open_scenario_decides_whether_the_picture_is_smoothed() {
    for disabled in [true, false] {
        let Some(mut shot) = throttled("disable anti aliasing", disabled) else { return };
        let input = shot.input(camera(GROUND));
        let frame = shot.frame(&input);
        let smoothed = frame.stages.stages.iter().any(|stage| stage.id == StageId::Fxaa);
        assert_eq!(smoothed, !disabled, "disable anti aliasing: {disabled}");
    }
}

/// The warm frame makes ready both ways the bloom adds its small level: with
/// the light shafts and without, whether or not the sun is in view at the
/// camera it opens with, so that turning past the sun builds nothing new.
#[test]
fn the_warm_frame_keeps_both_small_adds_whatever_the_sun_does() {
    use crate::harness::world_shot::{graph_caps, new_view};

    let Some(shot) = WorldShot::level(GameId::Halo2Amp, ZANZIBAR, None) else { return };
    let world = &shot.preview.world;
    let start = shot.opening_camera();
    for turn in [0.0, std::f32::consts::PI] {
        let mut eye = start;
        eye.yaw += turn;
        let input = shot.input(eye.view(&CameraRules::H2A, SIZE));
        let warm = world.warm_frame(&mut new_view(world), &input, &graph_caps(world, SIZE)).expect("a warm frame");
        let stages = &warm.frame.stages.stages;
        assert!(stages.iter().any(|stage| stage.id == StageId::LightShaftsMarch), "Zanzibar's sun casts shafts");
        let adds: Vec<bool> = stages.iter().filter(|stage| stage.id == StageId::BloomAdd)
            .map(|stage| stage.reads.iter().any(|(target, _)| *target == TargetRef::Frame(TargetId::LightShafts))).collect();
        assert!(adds.contains(&true) && adds.contains(&false), "turned {turn}: {adds:?}");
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

/// Down the valley, the screen atmosphere is the kit's explicit shader 128
/// (`postprocess\screen_atmospheric_fog`, vertex and pixel): its table is
/// drawn right before its apply, and the apply changes the picture.
#[test]
fn ascension_screen_atmosphere_is_the_kits_explicit_apply() {
    let Some(mut shot) = ascension() else { return };
    let kit = test_kits::kit(GameId::Halo2Amp).expect("the kit that loaded the level");
    let globals = kit.tags().raw((b"rasg", r"globals\rasterizer_globals")).expect("the rasterizer globals");
    let root = globals.root();
    let explicit = root.field("explicit shaders").and_then(|field| field.as_block()).and_then(|block| block.element(128)).expect("explicit shader 128");
    for field in ["explicit vertex shader", "explicit pixel shader"] {
        let path = explicit.read_tag_ref_path(field).unwrap_or_default();
        assert!(path.ends_with(r"postprocess\screen_atmospheric_fog"), "{field}: {path}");
    }

    let input = shot.input(camera(VALLEY));
    let frame = shot.frame(&input);
    let at = |id: StageId| frame.stages.stages.iter().position(|stage| stage.id == id);
    let table = at(StageId::FogTable).expect("the atmosphere's table");
    let apply = at(StageId::ScreenFog).expect("the atmosphere's apply");
    assert_eq!(table + 1, apply, "the apply reads the table drawn right before it");
    assert_eq!(frame.stages.stages[table].targets.color, [TargetRef::Frame(TargetId::FogTable)]);

    let fogged = draw(&mut shot, &input);
    let bare = shot.draw_changed(&input, |frame| frame.stages.stages.retain(|stage| stage.id != StageId::ScreenFog));
    assert!(bare.stats.errors.is_empty(), "{:?}", bare.stats);
    let changed = fogged.ldr.as_chunks::<4>().0.iter().zip(bare.ldr.as_chunks::<4>().0).filter(|(a, b)| a[..3] != b[..3]).count();
    let pixels = (SIZE[0] * SIZE[1]) as usize;
    assert!(changed * 10 > pixels, "the fog changes {changed} of {pixels} pixels");
}

// ------------------------------------------------- Halo 4 levels of the kit

const GORE_VALLEY: &str = r"levels\multi\ca_gore_valley\ca_gore_valley";
const WARHOUSE: &str = r"levels\multi\ca_warhouse\ca_warhouse";
const RATTLER: &str = r"levels\dlc\ca_rattler\ca_rattler";
const SMALL: [u32; 2] = [640, 360];

/// A Halo 4 camera at `eye` that looks at `target`.
fn looking(eye: [f32; 3], target: [f32; 3]) -> View {
    let [dx, dy, dz] = std::array::from_fn(|axis| target[axis] - eye[axis]);
    let [x, y, z] = eye;
    let camera = FlyingCamera { position: RealPoint3d { x, y, z }, yaw: dy.atan2(dx), pitch: dz.atan2(dx.hypot(dy)), ..FlyingCamera::default() };
    camera.view(&CameraRules::HALO4, SMALL)
}

/// The pixels whose color differs between two pictures.
fn differing(a: &Picture, b: &Picture) -> usize {
    a.ldr.as_chunks::<4>().0.iter().zip(b.ldr.as_chunks::<4>().0).filter(|(a, b)| a[..3] != b[..3]).count()
}

fn leave_out(frame: &mut crate::render::views::render_view_frame::ViewFrame, ids: &[StageId]) {
    frame.stages.stages.retain(|stage| !ids.contains(&stage.id));
}

/// The stages `id` draw from the frame's camera and see nothing.
fn sees_nothing(frame: &mut crate::render::views::render_view_frame::ViewFrame, id: StageId) {
    use crate::render::render_stages::StageView;
    use crate::render::render_visibility::VisibleSet;
    let view = frame.view;
    for stage in frame.stages.stages.iter_mut().filter(|stage| stage.id == id) {
        stage.view = Some(Arc::new(StageView { view, visible: Some(VisibleSet::default()), viewport: None }));
    }
}

/// The stages a level's first picture warms: their draw stages, by id.
fn warm_stages(shot: &WorldShot) -> Vec<crate::render::render_stages::StageDesc> {
    use crate::harness::world_shot::{graph_caps, new_view};
    let world = &shot.preview.world;
    let input = shot.input(shot.opening_camera().view(&CameraRules::HALO4, SMALL));
    let warm = world.warm_frame(&mut new_view(world), &input, &graph_caps(world, SMALL)).expect("a warm frame");
    warm.frame.stages.stages.clone()
}

fn stipple_of(stage: &crate::render::render_stages::StageDesc) -> Option<&crate::render::render_stages::StippleDraw> {
    match &stage.kind {
        crate::render::render_stages::StageKind::Draw(draw) => draw.stipple.as_ref(),
        _ => None,
    }
}

/// While a level loads, its first picture asks for every imposter material
/// stippled, which prepares it whole and faded, and for both passes of the
/// opaque meshes with their dissolve. A part queued on a list of see-through
/// parts takes its instance's fade in Halo 2 Anniversary only
/// (`Differences::queued_parts_fade`).
#[test]
fn the_warm_frame_asks_for_imposters_and_meshes_whole_and_faded() {
    for (game, scenario, queued_fade) in [(GameId::Halo4, WARHOUSE, false), (GameId::Halo2Amp, ZANZIBAR, true)] {
        let Some(shot) = WorldShot::level(game, scenario, None) else { continue };
        let stages = warm_stages(&shot);
        let stage = |id: StageId| stages.iter().find(|stage| stage.id == id).unwrap_or_else(|| panic!("{scenario}: the warm frame has no {id:?}"));
        for id in [StageId::Albedo, StageId::StaticLighting] {
            assert!(stipple_of(stage(id)).is_some(), "{scenario}: {id:?} warms the dissolve");
        }
        let queued = stipple_of(stage(StageId::ShadowedTransparents)).is_some();
        assert_eq!(queued, queued_fade, "{scenario}: queued parts fade");
        if game == GameId::Halo4 {
            let imposters = stage(StageId::Imposters);
            assert!(stipple_of(imposters).is_some(), "{scenario}: the imposters warm their faded state");
            let listed = imposters.view.as_ref().and_then(|view| view.visible.as_ref()).map_or(0, |visible| visible.instances.len());
            assert!(listed > 0, "{scenario}: the warm imposter stage lists no material");
        }
    }
}

/// From past every transition distance, `ca_warhouse`'s instance imposters
/// change the picture. The control: their stage seeing nothing agrees with the
/// frame without it.
#[test]
fn warhouse_imposters_change_the_picture() {
    let Some(mut shot) = WorldShot::level(GameId::Halo4, WARHOUSE, None) else { return };
    let level = shot.preview.level.as_ref().expect("a level");
    let placed: Vec<([f32; 3], f32)> = level.level.bsps.iter()
        .flat_map(|bsp| bsp.structure.instances.iter())
        .filter(|instance| instance.imposter_transition_distance > 0.0)
        .map(|instance| {
            let p = instance.world_sphere_center;
            ([p.x, p.y, p.z], instance.imposter_transition_distance)
        })
        .collect();
    assert!(!placed.is_empty(), "ca_warhouse has instance imposters");
    let center: [f32; 3] = std::array::from_fn(|axis| placed.iter().map(|(at, _)| at[axis]).sum::<f32>() / placed.len() as f32);
    let farthest = placed.iter().map(|(_, distance)| *distance).fold(0.0f32, f32::max);
    let mut best = 0;
    for (dx, dy) in [(1.0f32, 0.0f32), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)] {
        let off = 1.5 * farthest + 50.0;
        let input = shot.input(looking([center[0] + dx * off, center[1] + dy * off, center[2] + 0.5 * off], center));
        if !shot.frame(&input).stages.stages.iter().any(|stage| stage.id == StageId::Imposters) {
            continue;
        }
        let with = draw(&mut shot, &input);
        let bare = shot.draw_changed(&input, |frame| leave_out(frame, &[StageId::Imposters]));
        let control = shot.draw_changed(&input, |frame| sees_nothing(frame, StageId::Imposters));
        let agreed = differing(&control, &bare);
        assert!(agreed <= 4, "an imposter stage that sees nothing changed {agreed} pixels");
        best = best.max(differing(&with, &bare));
    }
    assert!(best >= 200, "no view saw the imposters change the picture (best {best} pixels)");
}

/// From cameras by `ca_gore_valley`'s decorator blocks, the decorators change
/// the picture (their stage and the single-pass composite against neither).
/// The control: the decorators seeing nothing with the composite kept agree
/// with neither. The imposters are left out of every shot: the composite
/// carries their stamps too.
#[test]
fn gore_valley_decorators_change_the_picture() {
    use crate::render::render_instance::DrawableTags;
    let Some(mut shot) = WorldShot::level(GameId::Halo4, GORE_VALLEY, None) else { return };
    let instances = &shot.preview.world.instances;
    let blocks: Vec<[f32; 3]> = instances.iter()
        .filter(|(_, instance)| instance.tags.intersects(DrawableTags::DECORATOR))
        .map(|(slot, _)| instances.sphere(slot).center)
        .collect();
    assert!(!blocks.is_empty(), "ca_gore_valley places decorators");
    let imposters = [StageId::Imposters, StageId::ObjectImposters];
    let neither = [StageId::Decorators, StageId::SinglePassComposite, StageId::Imposters, StageId::ObjectImposters];
    let mut best = 0;
    for place in blocks.iter().step_by((blocks.len() / 6).max(1)).take(6) {
        let [x, y, z] = *place;
        let camera = FlyingCamera { position: RealPoint3d { x: x - 3.0, y, z: z + 1.0 }, yaw: 0.0, pitch: -0.32, ..FlyingCamera::default() };
        let input = shot.input(camera.view(&CameraRules::HALO4, SMALL));
        let with = shot.draw_changed(&input, |frame| leave_out(frame, &imposters));
        let without = shot.draw_changed(&input, |frame| leave_out(frame, &neither));
        let control = shot.draw_changed(&input, |frame| {
            leave_out(frame, &imposters);
            sees_nothing(frame, StageId::Decorators);
        });
        let agreed = differing(&control, &without);
        assert!(agreed <= 4, "the composite drew where the decorators stamped nothing ({agreed} pixels)");
        best = best.max(differing(&with, &without));
    }
    assert!(best >= 200, "no camera saw the decorators change the picture (best {best} pixels)");
}

/// At the user's eye on `ca_gore_valley`, the screen fog has no step down its
/// rows at the top of the view: the share it adds (with it against without
/// it, the patchy fog left out of both) changes smoothly from row to row. The
/// sky dome (`ca_gore_valley_skybox`, opaque, `render flags` bit 0) turns the
/// atmosphere fog off and is drawn after the screen fog among the transparents
/// (`render_object_mesh_parts`, X360 0x82A9EC88), so where the dome is the fog
/// adds nothing.
#[test]
fn gore_valley_screen_fog_has_no_band_at_the_top() {
    const EYE: [f32; 3] = [-30.30, -1.16, -2.11];
    const AIM: (f32, f32) = (2.8533, 0.5441);
    let Some(mut shot) = WorldShot::level(GameId::Halo4, GORE_VALLEY, None) else { return };
    let [x, y, z] = EYE;
    let camera = FlyingCamera { position: RealPoint3d { x, y, z }, yaw: AIM.0, pitch: AIM.1, ..FlyingCamera::default() };
    let input = shot.input(camera.view(&CameraRules::HALO4, SMALL));
    let patchy = [StageId::PatchyFogDepth, StageId::PatchyFogLayers, StageId::PatchyFog];
    assert!(shot.frame(&input).stages.stages.iter().any(|stage| stage.id == StageId::ScreenFog), "ca_gore_valley has screen fog");
    let fogged = shot.draw_changed(&input, |frame| leave_out(frame, &patchy));
    let bare = shot.draw_changed(&input, |frame| {
        leave_out(frame, &patchy);
        leave_out(frame, &[StageId::ScreenFog]);
    });
    let [w, h] = SMALL.map(|n| n as usize);
    let luminance = |p: &[u8], k: usize| 0.2126 * f32::from(p[k]) + 0.7152 * f32::from(p[k + 1]) + 0.0722 * f32::from(p[k + 2]);
    // Rows are stored lowest first: the top of the view is the last row.
    let share = |top: usize| {
        let row = h - 1 - top;
        (w / 4..3 * w / 4).map(|x| luminance(&fogged.ldr, (row * w + x) * 4) - luminance(&bare.ldr, (row * w + x) * 4)).sum::<f32>() / (w / 2) as f32
    };
    let top: Vec<f32> = (0..h / 3).map(share).collect();
    let (step, at) = (1..top.len()).map(|y| ((top[y] - top[y - 1]).abs(), y)).fold((0.0f32, 0), |best, step| if step.0 > best.0 { step } else { best });
    let sky = top.iter().fold(0.0f32, |most, share| most.max(share.abs()));
    assert!(sky < 0.5, "the screen fog reaches the sky dome: {sky:.2} in the top third");
    assert!(step < 1.0, "the screen fog steps by {step:.2} at row {at} of the top third");
}

/// From cameras by `ca_rattler`'s volume-fog parts (around each and above it
/// looking down), the parts change the picture: the frame against the same
/// frame without the parts' passes (stencil, depth, overlap fix).
///
/// The vista BSP's instance 25 (`fog_volumeshape`, mesh 9) draws with
/// `ca_rattler_volume_fog_01` (material 10), a `volume_fog` shader: only an
/// instance's part is asked for the fog's passes, with rigid vertices.
#[test]
fn rattler_volume_fog_changes_the_picture() {
    let Some(mut shot) = WorldShot::level(GameId::Halo4, RATTLER, None) else { return };
    let mut parts: Vec<u32> = warm_stages(&shot).iter()
        .filter(|stage| stage.id == StageId::VolumeFogDepth)
        .filter_map(|stage| stage.view.as_ref()?.visible.as_ref()?.instances.first().map(|(slot, _)| *slot))
        .collect();
    parts.dedup();
    assert!(!parts.is_empty(), "ca_rattler has volume fog");
    let passes = [StageId::VolumeFogStencil, StageId::VolumeFogDepth, StageId::VolumeFogOverlap];
    let mut best = 0;
    for slot in parts.into_iter().take(4) {
        let sphere = shot.preview.world.instances.sphere(slot);
        let [x, y, z] = sphere.center;
        let (r, away) = (sphere.radius, 2.0 * sphere.radius + 3.0);
        let eyes = [[x + away, y, z], [x, y + away, z], [x - away, y, z], [x, y - away, z], [x + 0.1, y, z + 1.5 * r + 2.0]];
        for eye in eyes {
            let input = shot.input(looking(eye, sphere.center));
            let on = draw(&mut shot, &input);
            let off = shot.draw_changed(&input, |frame| leave_out(frame, &passes));
            best = best.max(differing(&on, &off));
        }
    }
    assert!(best >= 200, "no camera saw the volume fog change the picture (best {best} pixels)");
}

/// A view takes the `default sky` of the BSP its camera is in, not the first
/// sky (`collect_objects_and_lights_from_regions`, 360 `0x82B13B94`). On
/// ca_rattler, which has more than one sky, the camera's BSP names another
/// sky than the first: taking always the first would fail.
#[test]
fn a_view_keeps_its_camera_bsps_default_sky() {
    use crate::render::views::render_view_frame::GameView;
    let Some(mut shot) = WorldShot::level(GameId::Halo4, r"levels\dlc\ca_rattler\ca_rattler", None) else { return };
    let level = shot.preview.level.clone().expect("a level");
    assert!(level.scenario.skies.len() >= 2, "ca_rattler has {} skies", level.scenario.skies.len());
    let input = shot.input(shot.opening_camera().view(&CameraRules::HALO4, SIZE));
    let frame = shot.frame(&input);
    let start = frame.visible.start.expect("the opening camera is in a cluster");
    let wanted = level.scenario.bsps[usize::from(start.bsp)].default_sky;
    assert!(wanted.is_some_and(|sky| sky > 0), "the camera's BSP names a sky other than the first: {wanted:?}");
    let GameView::Halo4(view) = &frame.game else { panic!("a Halo 4 view") };
    assert_eq!(view.sky, wanted);
}

/// A camera takes the camera fx of the cluster it is in (`camera_effects_row`).
/// No kit level names more than one by cluster: ca_gore_valley's camera fx
/// palette is empty and its cluster data names none. So the test gives it two
/// entries that force different exposures, in an unsaved document of the
/// scenario, and names them in turn by cluster. Cameras in clusters with the
/// same palette entry see the same values; cameras in clusters with different
/// entries do not all see the same (always the first, or the level's, would).
#[test]
fn gore_valley_exposes_by_its_camera_fx() {
    use crate::render::views::render_view_frame::GameView;
    let named = |tags: &blam_sim::tag_files::Tags| {
        let mut scenario = TagFile::clone(&tags.raw((b"scnr", GORE_VALLEY)).unwrap_or_else(|why| panic!("{GORE_VALLEY}: {why}")));
        let len = |scenario: &TagFile, path: &str| scenario.root().field_path(path).and_then(|field| field.as_block().map(|block| block.len())).unwrap_or_else(|| panic!("no {path}"));
        assert_eq!(len(&scenario, "camera fx palette"), 0, "ca_gore_valley has no camera fx palette of its own");
        for _ in 0..2 {
            let mut root = scenario.root_mut();
            let mut field = root.field_path_mut("camera fx palette").expect("the camera fx palette");
            field.as_block_mut().expect("a block").add_element();
        }
        let clusters = len(&scenario, "scenario cluster data[0]/camera fx properties");
        assert!(clusters >= 2, "ca_gore_valley's first BSP has {clusters} clusters");
        let mut root = scenario.root_mut();
        for (entry, exposure) in [(0, 1.0), (1, 3.0)] {
            {
                let mut flags = root.field_path_mut(&format!("camera fx palette[{entry}]/flags")).expect("the flags");
                flags.flag_mut("force exposure").expect("force exposure").set(true).expect("a flag");
            }
            let path = format!("camera fx palette[{entry}]/forced exposure");
            root.field_path_mut(&path).expect("the forced exposure").set(TagFieldData::Real(exposure)).unwrap_or_else(|why| panic!("{path}: {why:?}"));
        }
        for cluster in 0..clusters {
            let path = format!("scenario cluster data[0]/camera fx properties[{cluster}]/type");
            let entry = TagFieldData::ShortBlockIndex((cluster % 2) as i16);
            root.field_path_mut(&path).unwrap_or_else(|| panic!("no {path}")).set(entry).unwrap_or_else(|why| panic!("{path}: {why:?}"));
        }
        vec![(tags.key((b"scnr", GORE_VALLEY)).unwrap_or_else(|why| panic!("{GORE_VALLEY}: {why}")), scenario)]
    };
    let Some(mut shot) = WorldShot::level_with(GameId::Halo4, GORE_VALLEY, None, named) else { return };
    let level = shot.preview.level.clone().expect("a level");
    let bounds = shot.preview.world.assets.bounds;
    // One camera for each palette entry the clusters name, and a second one
    // in another cluster of the same entry where there is one.
    let mut by_row: std::collections::BTreeMap<Option<u16>, Vec<([f32; 3], blam_sim::structures::structure_bsp_constants::ClusterReference)>> = std::collections::BTreeMap::new();
    for i in 0..12 {
        for j in 0..12 {
            for k in 1..4 {
                let at = |axis: usize, n: i32, of: i32| bounds.min[axis] + (bounds.max[axis] - bounds.min[axis]) * (n as f32 + 0.5) / of as f32;
                let point = [at(0, i, 12), at(1, j, 12), at(2, k, 4)];
                let Some(cluster) = level.cluster_at(point) else { continue };
                let Some(bsp) = level.assembly.bsp(cluster.bsp) else { continue };
                let row = bsp.camera_fx.get(usize::from(cluster.cluster)).copied().flatten();
                let found = by_row.entry(row).or_default();
                if found.len() < 2 && found.iter().all(|(_, seen)| *seen != cluster) {
                    found.push((point, cluster));
                }
            }
        }
    }
    assert!(by_row.len() >= 2, "ca_gore_valley's clusters name more than one camera fx: {:?}", by_row.keys().collect::<Vec<_>>());
    let mut effects = |point: [f32; 3]| {
        let camera = FlyingCamera { position: RealPoint3d { x: point[0], y: point[1], z: point[2] }, ..FlyingCamera::default() };
        let frame = shot.frame(&shot.input(camera.view(&CameraRules::HALO4, SIZE)));
        let GameView::Halo4(view) = &frame.game else { panic!("a Halo 4 view") };
        view.camera_effects
    };
    let mut seen = Vec::new();
    for (row, points) in &by_row {
        let first = effects(points[0].0);
        if let Some((point, cluster)) = points.get(1) {
            assert_eq!(effects(*point), first, "cluster {cluster:?} names entry {row:?} as the first camera's does");
        }
        seen.push(first);
    }
    assert!(seen.iter().any(|values| *values != seen[0]), "every cluster's camera saw the same camera fx");
}

/// One level of the bloom as drawn: its texels in the order the target holds
/// them.
struct BloomLevel {
    size: [u32; 2],
    texels: Vec<[f32; 4]>,
}

impl BloomLevel {
    fn at(&self, [x, y]: [i32; 2]) -> [f32; 4] {
        let [width, height] = self.size.map(|side| side as i32);
        self.texels[(y.clamp(0, height - 1) * width + x.clamp(0, width - 1)) as usize]
    }

    /// Bilinear and clamped at `pos` in texels, 0 the first texel's center.
    fn sample(&self, pos: [f32; 2]) -> [f32; 4] {
        let base = pos.map(f32::floor);
        let (fx, fy) = (pos[0] - base[0], pos[1] - base[1]);
        let [x, y] = base.map(|value| value as i32);
        let mix = |a: [f32; 4], b: [f32; 4], t: f32| -> [f32; 4] { std::array::from_fn(|k| a[k] * (1.0 - t) + b[k] * t) };
        mix(mix(self.at([x, y]), self.at([x + 1, y]), fx), mix(self.at([x, y + 1]), self.at([x + 1, y + 1]), fx), fy)
    }

    /// How far a card's filtered read at `pos` may be from [`Self::sample`]: a
    /// card keeps eight bits of the place between two texels, which is half of
    /// 1/256 of their difference along each axis.
    fn filter_slack(&self, pos: [f32; 2]) -> [f32; 4] {
        let [x, y] = pos.map(|value| value.floor() as i32);
        let corners = [[x, y], [x + 1, y], [x, y + 1], [x + 1, y + 1]].map(|at| self.at(at));
        std::array::from_fn(|lane| {
            let (low, high) = corners.iter().fold((f32::MAX, f32::MIN), |(low, high), corner| (low.min(corner[lane]), high.max(corner[lane])));
            (high - low) / 256.0
        })
    }
}

/// Where the center of texel `at` of a level of `size` falls in `source`.
fn bloom_source_center(at: [u32; 2], size: [u32; 2], source: [u32; 2]) -> [f32; 2] {
    std::array::from_fn(|axis| (at[axis] as f32 + 0.5) / size[axis] as f32 * source[axis] as f32 - 0.5)
}

/// What `id` holds once the first stage `stage` that writes it has drawn: the
/// stages after it that write it again are left out. With what that stage
/// gives its shader.
fn bloom_written_by(shot: &mut WorldShot, input: &ViewInput, stage: StageId, id: TargetId) -> (BloomLevel, DrawOverrides) {
    let target = TargetRef::Frame(id);
    let (mut size, mut given) = ([0u32; 2], DrawOverrides::default());
    let texels = shot.target_changed(input, id, |frame| {
        let view = frame.view.size;
        size = frame.stages.targets.iter().find(|desc| desc.id == id).expect("the target is declared").size.at(view);
        let stages = &mut frame.stages.stages;
        let at = stages
            .iter()
            .position(|desc| desc.id == stage && desc.targets.color.contains(&target))
            .unwrap_or_else(|| panic!("no {stage:?} writes {id:?}"));
        let StageKind::Draw(draw) = &stages[at].kind else { panic!("{stage:?} is a shader of the kit") };
        given = draw.overrides.as_deref().expect("its constants").clone();
        let mut index = 0;
        stages.retain(|desc| {
            let keep = index <= at || !desc.targets.color.contains(&target);
            index += 1;
            keep
        });
    });
    assert_eq!(texels.len(), 4 * (size[0] * size[1]) as usize, "{id:?}: four channels a texel");
    (BloomLevel { size, texels: texels.as_chunks::<4>().0.to_vec() }, given)
}

/// Within two steps of a half float of `want`, or a few millionths near 0:
/// the level stores halves, the kit's sums are taken here in full floats.
fn near_half(got: f32, want: f32) -> bool {
    let step = if want.abs() < 6.1e-5 { 2f32.powi(-24) } else { 2f32.powi(want.abs().log2().floor() as i32 - 10) };
    got.is_finite() && want.is_finite() && ((got - want).abs() <= 4.0e-6 || (got - want).abs() <= 2.0 * step)
}

/// `expected`: the kit's value and the filter's slack.
fn check_bloom_level(name: &str, level: &BloomLevel, expected: impl Fn([u32; 2]) -> [[f32; 4]; 2]) {
    for (at, got) in level.texels.iter().enumerate() {
        let texel = [at as u32 % level.size[0], at as u32 / level.size[0]];
        let [want, slack] = expected(texel);
        for (lane, ((&got, want), slack)) in got.iter().zip(want).zip(slack).enumerate() {
            assert!(near_half(got, want) || (got - want).abs() <= slack, "{name} {:?} at {texel:?}, lane {lane}: drawn {got}, the kit's {want}", level.size);
        }
    }
}

/// The rows that `given` has under the shader's own `name`.
fn given_rows(given: &DrawOverrides, name: &str) -> Vec<[f32; 4]> {
    match given.values.iter().find(|(_, known, _)| *known == name) {
        Some((_, _, OverrideValue::Vec4(row))) => vec![*row],
        Some((_, _, OverrideValue::Rows(rows))) => rows.to_vec(),
        other => panic!("{name}: {other:?}"),
    }
}

/// A color grading table as the bloom's curve reads it.
struct CurveTable {
    size: [u32; 3],
    alpha: Vec<u8>,
    scale: [f32; 3],
    weight: f32,
    offset: [f32; 3],
}

/// What the bloom's curve is given: `ps_scale` (highlight, inherent, self
/// illumination) and its tables, their texels from the kit's bitmaps.
struct CurveGiven {
    scale: [f32; 4],
    tables: Vec<CurveTable>,
}

impl CurveGiven {
    fn of(given: &DrawOverrides, game: GameId) -> Self {
        let kit = test_kits::kit(game).expect("the kit that loaded the level");
        let scales = given_rows(given, "ps_color_grading_scale_offset");
        let offsets = given_rows(given, "ps_color_grading_half_texel_offset");
        let tables = given.textures.iter().map(|(_, _, texture)| texture).filter(|texture| texture.frame_target().is_none());
        let tables = tables.zip(scales.iter().zip(&offsets)).map(|(texture, (scale, offset))| {
            let name = texture.source.name().expect("a bitmap of the kit");
            let (path, _) = name.split_once(".bitmap").expect("a bitmap's name");
            let tag = kit.tags().raw((b"bitm", path)).unwrap_or_else(|why| panic!("{path}: {why}"));
            let bitmap = blam_tags::bitmap::Bitmap::new(&tag).expect("a bitmap");
            let image = bitmap.image(0).expect("one image");
            let size = [image.width(), image.height(), image.depth()];
            let format = image.format().expect("a format");
            let alpha = (0..size[2]).flat_map(|slice| {
                let stored = image.volume_level_bytes(0, slice).expect("a slice");
                let rgba = blam_tags::bitmap::decode::decode_to_rgba8(format, size[0], size[1], stored, bitmap.p8_palette()).expect("decodes");
                rgba.as_chunks::<4>().0.iter().map(|texel| texel[3]).collect::<Vec<_>>()
            }).collect();
            let [r, g, b, weight] = *scale;
            CurveTable { size, alpha, scale: [r, g, b], weight, offset: [offset[0], offset[1], offset[2]] }
        });
        Self { scale: given_rows(given, "ps_scale")[0], tables: tables.collect() }
    }
}

/// `sample3DLOD` of the alpha of `table` at the light `c`, and how far a card's
/// read may be from it: a step of the eight bits that it keeps of the place
/// between two texels, along each axis, and half a step of what it returns,
/// which for a texture of bytes has four bits more than they do (measured on an
/// Apple M5: every read is a whole number of 1/4080).
fn kit_table_alpha(table: &CurveTable, c: [f32; 3]) -> [f32; 2] {
    let size = table.size.map(|side| side as i32);
    let texel = |i: [i32; 3]| {
        let [x, y, z] = [0, 1, 2].map(|k| i[k].clamp(0, size[k] - 1));
        f32::from(table.alpha[(x + size[0] * (y + size[1] * z)) as usize]) / 255.0
    };
    let p = [0, 1, 2].map(|k| (c[k] * table.scale[k] + table.offset[k]).clamp(0.0, 1.0) * size[k] as f32 - 0.5);
    let base = p.map(f32::floor);
    let corners: [f32; 8] = std::array::from_fn(|corner| texel(std::array::from_fn(|k| base[k] as i32 + ((corner >> k) & 1) as i32)));
    let weight = |corner: usize| -> f32 { (0..3).map(|k| if (corner >> k) & 1 == 1 { p[k] - base[k] } else { 1.0 - (p[k] - base[k]) }).product() };
    let sum = corners.iter().enumerate().map(|(corner, alpha)| weight(corner) * alpha).sum();
    let steepest = |k: usize| (0..8usize).map(|corner| (corners[corner | (1 << k)] - corners[corner]).abs()).fold(0.0, f32::max);
    [sum, (0..3).map(steepest).sum::<f32>() / 256.0 + 0.5 / 4080.0]
}

/// `apply_color_grading(..).a` (`final_composite_functions`): the first table
/// alone, or the tables of weight weighed and `lerp`ed from the light's alpha,
/// which the packed light does not have. `way`: how much of the reads' slack is
/// added.
fn kit_graded(tables: &[CurveTable], c: [f32; 3], way: f32) -> f32 {
    let alpha = |table: &CurveTable| {
        let [read, slack] = kit_table_alpha(table, c);
        read + way * slack
    };
    let Some(table) = tables.first() else { return 0.0 };
    let first = alpha(table);
    let Some(second) = tables.get(1) else { return first };
    let (mut sum, mut weight) = (first * table.weight, table.weight);
    if second.weight > 0.0 {
        sum += alpha(second) * second.weight;
        weight += second.weight;
    }
    sum * weight
}

/// `downsample_block_bloom_2x2` of the packed light (159/8, 159/9 with a
/// table): the light clamped and taken eight times, its intensity the tables'
/// alpha, its self illumination a ramp on its luma, the sampled light off by
/// `nudge` of itself, the tables read `way` of their slack off.
fn kit_bloom_curve_at(sample: [f32; 4], given: &CurveGiven, nudge: f32, way: f32) -> [f32; 4] {
    let c = [0, 1, 2].map(|k| (sample[k] * (1.0 + nudge)).clamp(0.0, 1.0) * 8.0);
    let luma = c[0] * 0.3086 + c[1] * 0.6094 + c[2] * 0.0820;
    let ramp = ((luma - 1.8) * 10.0).clamp(0.0, 1.0);
    let intensity = kit_graded(&given.tables, c, way);
    let [point, inherent, self_illum, _] = given.scale;
    let k = point * intensity + self_illum * ramp + inherent;
    [c[0] * k, c[1] * k, c[2] * k, intensity]
}

/// `downsample_4x4_gaussian`: sixteen equal bilinear taps two texels apart
/// around `center`, the sum started at 1e-8. With the filter's slack.
fn kit_gaussian(source: &BloomLevel, center: [f32; 2]) -> [[f32; 4]; 2] {
    let (mut sum, mut slack) = ([1.0e-8f32; 4], [0.0f32; 4]);
    for dy in [-3.0f32, -1.0, 1.0, 3.0] {
        for dx in [-3.0f32, -1.0, 1.0, 3.0] {
            let at = [center[0] + dx, center[1] + dy];
            for (total, value) in sum.iter_mut().zip(source.sample(at)).chain(slack.iter_mut().zip(source.filter_slack(at))) {
                *total += value;
            }
        }
    }
    [sum, slack].map(|total| total.map(|value| value / 16.0))
}

/// `exposure_downsample`: the 12 x 8 centers of the meter, each weighed by the
/// bitmap (rows from the top down; the level holds the lowest row first), the
/// mean of the logarithms mixed with the logarithm of the mean.
fn kit_exposure(meter: &BloomLevel, weights: &BloomLevel, sensitivity: f32) -> f32 {
    let mut sum = [0.0f32; 3];
    for x in (-11i32..=11).step_by(2) {
        for y in (-7i32..=7).step_by(2) {
            let at = [0.5 + x as f32 / 24.0, 0.5 + y as f32 / 16.0];
            let weight = weights.sample([at[0] * 18.0 - 0.5, (1.0 - at[1]) * 10.0 - 0.5])[0];
            let tap = meter.sample([at[0] * meter.size[0] as f32 - 0.5, at[1] * meter.size[1] as f32 - 0.5]);
            let intensity = tap[0] * 0.3086 + tap[1] * 0.6094 + tap[2] * 0.0820;
            sum[0] += weight * (1.0e-5 + intensity).log2();
            sum[1] += weight * intensity;
            sum[2] += weight;
        }
    }
    assert!(sum[2] > 0.0, "the bitmap weighs the meter");
    let (mean_log, mean) = (sum[0] / sum[2], sum[1] / sum[2]);
    mean_log + ((1.0e-5 + mean).log2() - mean_log) * sensitivity
}

/// The green of `shaders\default_bitmaps\bitmaps\auto_exposure_weight` of the
/// kit, as a level of 18 x 10.
#[allow(clippy::disallowed_methods, reason = "the meter's weights from the kit's own bitmap")]
fn kit_exposure_weights(game: GameId) -> BloomLevel {
    let tags = blam_tags::test_kits::game_kit_tags(game).expect("the kit is there: its level loaded");
    let file = tags.join("shaders/default_bitmaps/bitmaps/auto_exposure_weight.bitmap");
    let tag = TagFile::read(&file).expect("the weights read");
    let bitmap = blam_tags::bitmap::Bitmap::new(&tag).expect("a bitmap");
    let image = bitmap.image(0).expect("one image");
    assert_eq!((image.width(), image.height()), (18, 10));
    let pixels = image.pixel_bytes().expect("pixels");
    let rgba = blam_tags::bitmap::decode::decode_to_rgba8(image.format().expect("a format"), 18, 10, pixels, bitmap.p8_palette()).expect("decodes");
    let texels = rgba.as_chunks::<4>().0.iter().map(|texel| [f32::from(texel[1]) / 255.0; 4]).collect();
    BloomLevel { size: [18, 10], texels }
}

/// The curve of the bloom against the kit's, from the half-size light the stage
/// before it drew. Its tables are read at the centers of their first and last
/// texels; Halo 2 Anniversary's samples by the scale alone (Sapien
/// 0x140C47F90). Its constants and what it drew.
fn bloom_curve_follows_the_kit(shot: &mut WorldShot, input: &ViewInput, game: GameId) -> (CurveGiven, BloomLevel) {
    let (half, _) = bloom_written_by(shot, input, StageId::BloomSource, TargetId::BloomHalf);
    let (small, given) = bloom_written_by(shot, input, StageId::BloomThreshold, TargetId::BloomSmallScratch);
    let given = CurveGiven::of(&given, game);
    for (at, table) in given.tables.iter().enumerate() {
        for k in 0..3 {
            let side = table.size[k] as f32;
            assert_eq!(table.scale[k], (side - 1.0) / side, "the scale of table {at}");
            let offset = if game == GameId::Halo2Amp { 0.0 } else { 0.5 / side };
            assert_eq!(table.offset[k], offset, "the offset of table {at}");
        }
    }
    // The pass reads the half-size level through the sampler, and a filtered
    // tap of a half-float level may come back rounded to a half (a relative
    // 2^-11); the self illumination ramp rises by 10 a unit of luma from 1.8,
    // so at its knee that rounding moves the output by several half steps; the
    // tables are looked up at the same rounded light, through the card's filter
    // too. A texel passes at the kit's light or at the light one half rounding
    // and the filters' slack either way. Those roundings go both ways, so over
    // the whole level the tables' alpha is the kit's much more closely.
    let slack = 2f32.powi(-11);
    let mut intensity = [0.0f64; 2];
    for (at, got) in small.texels.iter().enumerate() {
        let texel = [at as u32 % small.size[0], at as u32 / small.size[0]];
        let center = bloom_source_center(texel, small.size, half.size);
        let (sample, filter) = (half.sample(center), half.filter_slack(center));
        let wants = [(0.0f32, 0.0f32), (-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)].map(|(way, read)| {
            let light = std::array::from_fn(|lane| sample[lane] + way * filter[lane]);
            kit_bloom_curve_at(light, &given, way * slack, read)
        });
        intensity[0] += f64::from(got[3]);
        intensity[1] += f64::from(wants[0][3]);
        for lane in 0..4 {
            let (low, high) = wants.iter().map(|want| want[lane]).fold((f32::MAX, f32::MIN), |(low, high), want| (low.min(want), high.max(want)));
            let got = got[lane];
            let between = got >= low && got <= high;
            assert!(
                between || wants.iter().any(|want| near_half(got, want[lane])),
                "the curve {:?} at {texel:?}, lane {lane}: drawn {got}, the kit's {}",
                small.size,
                wants[0][lane]
            );
        }
    }
    let [drawn, kit] = intensity;
    assert!((drawn - kit).abs() <= 0.002 * kit, "the tables' alpha over the curve {:?}: drawn {drawn}, the kit's {kit}", small.size);
    (given, small)
}

/// `ca_gore_valley` at two sizes, each pass before the blur against the kit's
/// shader, from what the pass before it drew: the curve with the level's
/// table, the two gaussians and the meter (Halo 4 meters its unblurred mini).
#[test]
fn gore_valley_bloom_and_meter_follow_the_kits_shaders() {
    let Some(mut shot) = WorldShot::level(GameId::Halo4, GORE_VALLEY, None) else { return };
    let weights = kit_exposure_weights(GameId::Halo4);
    for size in [[480, 270], [640, 360]] {
        let camera = FlyingCamera { position: RealPoint3d { x: -20.0, y: 19.0, z: -1.0 }, yaw: std::f32::consts::PI, pitch: 0.0, ..FlyingCamera::default() };
        let input = shot.input(camera.view(&CameraRules::HALO4, size));
        let (given, small) = bloom_curve_follows_the_kit(&mut shot, &input, GameId::Halo4);
        assert!(!given.tables.is_empty(), "ca_gore_valley grades its light");
        let (tiny, _) = bloom_written_by(&mut shot, &input, StageId::BloomDown, TargetId::BloomTinyScratch);
        check_bloom_level("the first gaussian", &tiny, |at| kit_gaussian(&small, bloom_source_center(at, tiny.size, small.size)));
        let (meter, _) = bloom_written_by(&mut shot, &input, StageId::BloomDown, TargetId::ExposureInput);
        check_bloom_level("the second gaussian", &meter, |at| kit_gaussian(&tiny, bloom_source_center(at, meter.size, tiny.size)));
        assert!(meter.texels.iter().any(|texel| texel[..3] != meter.texels[0][..3]), "the light of the view varies");
        let (exposure, given) = bloom_written_by(&mut shot, &input, StageId::Exposure, TargetId::Exposure);
        let want = kit_exposure(&meter, &weights, given_rows(&given, "ps_scale")[0][0]);
        // A hundredth of a stop: the filter's rounding in the 96 taps of the
        // meter and of its weights.
        assert!(exposure.texels[0].iter().all(|got| (got - want).abs() <= 0.01), "the meter: drawn {:?}, the kit's {want}", exposure.texels[0]);
    }
}

/// Ascension's camera A: the curve is the kit's on the packed light, and
/// `ca_ascension_camera`'s bloom is all self illumination (highlight 0, self
/// illumination 30, inherent 0), which the ramp lights in some of the view.
#[test]
fn ascension_bloom_curve_follows_the_kit() {
    let Some(mut shot) = ascension() else { return };
    let input = shot.input(camera(GROUND));
    let (given, small) = bloom_curve_follows_the_kit(&mut shot, &input, GameId::Halo2Amp);
    assert_eq!(given.scale[..3], [0.0, 0.0, 30.0 / 32.0]);
    assert!(small.texels.iter().any(|texel| texel[..3].iter().any(|&channel| channel > 0.0)), "the ramp lights nothing of the view");
}

/// Zanzibar's view D: the curve is the kit's on the packed light.
#[test]
fn zanzibar_bloom_curve_follows_the_kit() {
    let Some(mut shot) = WorldShot::level(GameId::Halo2Amp, ZANZIBAR, None) else { return };
    let camera = FlyingCamera { position: RealPoint3d { x: -25.57, y: -6.25, z: 7.62 }, yaw: 1.886, pitch: 0.057, ..FlyingCamera::default() };
    let input = shot.input(camera.view(&CameraRules::H2A, [1230, 784]));
    bloom_curve_follows_the_kit(&mut shot, &input, GameId::Halo2Amp);
}

/// Valhalla's base: the curve is the kit's on the packed light.
#[test]
fn valhalla_bloom_curve_follows_the_kit() {
    let Some(mut shot) = WorldShot::level(GameId::Halo4, r"levels\multi\z11_valhalla\z11_valhalla", None) else { return };
    let camera = FlyingCamera { position: RealPoint3d { x: 83.22, y: 98.97, z: 4.46 }, yaw: -2.0, pitch: -0.5, ..FlyingCamera::default() };
    let input = shot.input(camera.view(&CameraRules::HALO4, [640, 400]));
    bloom_curve_follows_the_kit(&mut shot, &input, GameId::Halo4);
}

/// The frame with its bloom curve at zero: nothing bright is taken out.
fn without_bloom(frame: &mut crate::render::views::render_view_frame::ViewFrame) {
    let mut found = false;
    for stage in frame.stages.stages.iter_mut().filter(|stage| stage.id == StageId::BloomThreshold) {
        let StageKind::Draw(draw) = &mut stage.kind else { continue };
        let Some(given) = draw.overrides.as_mut().map(Arc::make_mut) else { continue };
        for (_, _, value) in given.values.iter_mut().filter(|(_, name, _)| *name == "ps_scale") {
            *value = OverrideValue::Vec4([0.0; 4]);
            found = true;
        }
    }
    assert!(found, "the frame has a bloom curve");
}

/// From one of four turns at `ca_gore_valley`'s opening camera, the bloom
/// changes the picture: the frame against the same frame whose curve takes
/// nothing out.
#[test]
fn gore_valley_bloom_changes_the_picture() {
    let Some(mut shot) = WorldShot::level(GameId::Halo4, GORE_VALLEY, None) else { return };
    let start = shot.opening_camera();
    let mut best = 0;
    for turn in [0.0f32, 1.6, 3.2, 4.8] {
        let camera = FlyingCamera { yaw: start.yaw + turn, ..start };
        let input = shot.input(camera.view(&CameraRules::HALO4, SMALL));
        let with = draw(&mut shot, &input);
        let without = shot.draw_changed(&input, without_bloom);
        assert!(without.stats.errors.is_empty(), "{:?}", without.stats);
        best = best.max(differing(&with, &without));
    }
    assert!(best >= 200, "no camera saw the bloom change the picture (best {best} pixels)");
}

/// `ca_gore_valley`'s curve reads the alpha of its camera's table,
/// `gore_16_color_grading` (16³; its alpha is the graded color's luma: black
/// 0, white 254, the texel at 5, 10, 3 is 143), sampled at its texels' centers.
#[test]
fn gore_valley_bloom_curve_reads_its_grading_table() {
    let Some(mut shot) = WorldShot::level(GameId::Halo4, GORE_VALLEY, None) else { return };
    let input = shot.input(shot.opening_camera().view(&CameraRules::HALO4, SMALL));
    let frame = shot.frame(&input);
    let curve = frame.stages.stages.iter().find(|stage| stage.id == StageId::BloomThreshold).expect("the bloom curve");
    let StageKind::Draw(draw) = &curve.kind else { panic!("the curve is a shader of the kit") };
    let given = CurveGiven::of(draw.overrides.as_deref().expect("the curve's constants"), GameId::Halo4);
    let table = given.tables.first().expect("the camera's table reaches the curve");
    assert_eq!(table.size, [16; 3]);
    assert_eq!(table.scale, [15.0 / 16.0; 3]);
    assert_eq!(table.offset, [0.5 / 16.0; 3]);
    assert_eq!([0, 4095, 5 + 10 * 16 + 3 * 256].map(|at: usize| table.alpha[at]), [0, 254, 143]);
}

// ------------------------------------------- Ascension's sky in static light

/// The sky backdrop's material, and a pixel on the backdrop when the valley
/// camera draws at 1594 by 1022.
const BACKDROP: &str = r"levels\sway\ca_ascension\materials\skybox\ca_ascension_skybox_backdrop";
const MATCHED: [u32; 2] = [1594, 1022];
const ON_BACKDROP: [u32; 2] = [302, 56];

/// Halo 2 Anniversary lights the opaque sky backdrop with its deferred albedo
/// times its `si_intensity` (its shader `srf_ca_skybox_gradient`) times
/// `ps_view_exposure.x`. That is e / 2^3 (H2A Sapien 0x140BFE430 at
/// 0x140BFE532, called from `c_player_view::render_static_lighting`
/// 0x140C71204 with the view's +0x10), and the view's +0x10 is
/// e = 2^stops / 1.4938016 (0x140C72890 at 0x140C72A7A: 2 to the stops, times
/// 1 over 1.4938016 from the global 0x142782290 +0x2C over 0x141E10AFC).
#[test]
fn ascension_static_lighting_of_the_sky_is_its_albedo_by_intensity_and_exposure() {
    let Some(mut shot) = ascension() else { return };
    let kit = test_kits::kit(GameId::Halo2Amp).expect("the kit that loaded the level");
    let tag = kit.tags().raw((b"mat ", BACKDROP)).expect("the backdrop material");
    let material = blam_tags::material::Material::from_tag(&tag);
    assert!(material.shader.ends_with("srf_ca_skybox_gradient"), "{}", material.shader);
    let parameter = material.parameter("si_intensity").expect("the backdrop's si_intensity");
    let intensity = parameter.functions.first().and_then(|function| function.function.as_ref())
        .map_or(parameter.real, |function| function.evaluate(0.0, 0.0));

    let [x, y, z, yaw, pitch] = VALLEY;
    let view = FlyingCamera { position: RealPoint3d { x, y, z }, yaw, pitch, ..FlyingCamera::default() }.view(&CameraRules::H2A, MATCHED);
    let input = shot.input(view);
    let albedo = shot.target(&input, TargetId::Albedo);
    // The light as the static lighting leaves it: the stages after it that
    // draw into the light again are left out, and the rest still end the
    // frame in its picture (a frame cut after the static lighting writes no
    // picture at all).
    let lit = shot.draw_changed(&input, |frame| {
        let stages = &mut frame.stages.stages;
        let at = stages.iter().position(|stage| stage.id == StageId::StaticLighting).expect("the static lighting");
        let mut index = 0;
        stages.retain(|stage| {
            let keep = index <= at || !stage.targets.color.contains(&TargetRef::Hdr);
            index += 1;
            keep
        });
    });
    assert!(lit.stats.errors.is_empty(), "{:?}", lit.stats);
    let hdr = lit.hdr.as_ref().expect("Ascension draws its light apart from the picture");

    let exposure = lit.frame.exposure.stops.exp2() / (1.493_801_6 * 8.0);
    let rows = crate::render::render_view_features::view_exposures(&lit.frame);
    assert!((rows.exposure[0] - exposure).abs() <= 1e-6 * exposure, "ps_view_exposure.x {} for e / 8 = {exposure}", rows.exposure[0]);
    let [px, py] = ON_BACKDROP;
    let at = ((MATCHED[1] - 1 - py) * MATCHED[0] + px) as usize;
    assert!(albedo[4 * at..4 * at + 3].iter().any(|&channel| channel > 0.0), "the backdrop's albedo at {ON_BACKDROP:?}");
    for channel in 0..3 {
        let base = albedo[4 * at + channel];
        let expected = base * intensity * exposure;
        let drawn = hdr[4 * at + channel];
        // The packed light keeps six or five bits of mantissa.
        assert!((drawn - expected).abs() <= 0.04 * expected + 1e-4, "channel {channel}: static {drawn}, albedo {base} × {intensity} × {exposure}");
    }
}

// ------------------------------------- Ascension's cliff in per-vertex light

/// The bitmap of the BSP's per-vertex light: 1024 by 208, five layers.
const VERTEX_LIGHT: &str = r"levels\sway\ca_ascension\ca_ascension_ca_ascension_bsp01_dualvmf_hybrid_vertex_565";
/// A pixel on the cliff when the valley camera draws at 1594 by 1022, the
/// placed instance there, its first texel and the corners of the triangle.
const ON_CLIFF: [u32; 2] = [1460, 760];
const CLIFF: InstanceOrigin = InstanceOrigin::Instance { bsp: 0, index: 390 };
const CLIFF_TEXELS: u32 = 89_952;
const CLIFF_CORNERS: [u32; 3] = [102, 93, 101];
/// A target only Reach's frames declare.
const SHOWN: TargetId = TargetId::RerenderShadowMap;

/// A material whose per-vertex lighting draws one of its inputs instead.
struct ShownInput {
    inner: Arc<dyn MaterialPasses>,
    revision: u64,
    passes: Vec<(EntryName, VertexKind, PassRef)>,
    /// The material's own, in the order of `passes`.
    originals: Vec<PassRef>,
}

impl ShownInput {
    fn of(inner: Arc<dyn MaterialPasses>, input: &str) -> Self {
        let mut passes = Vec::new();
        let mut originals = Vec::new();
        inner.passes(&mut |entry, vertex, pass| {
            let Some(fragment) = &pass.fragment else { return };
            let StageSource::Glsl { source, fragment: true } = fragment.source() else { return };
            if !source.contains("static_per_vertex_default_ps(") {
                return;
            }
            assert!(source.contains(input), "the lighting reads {input}");
            let end = source.rfind('}').expect("the end of the main function");
            let text = format!("{}    o_target0 = {input};\n{}", &source[..end], &source[end..]);
            let shown = ShaderStage::new(fragment.label(), StageSource::Glsl { source: text.into(), fragment: true }, fragment.entry());
            let mut state = pass.state.clone();
            state.blend[0] = BlendKey::NONE;
            state.write_mask[0] = wgpu::ColorWrites::ALL.bits() as u8;
            originals.push(Arc::clone(pass));
            passes.push((entry, vertex, Arc::new(Pass {
                vertex: Arc::clone(&pass.vertex),
                fragment: Some(shown),
                layout: pass.layout,
                interface: pass.interface.clone(),
                state,
                rows: pass.rows,
            })));
        });
        assert!(!passes.is_empty(), "the cliff is lit by its vertices");
        Self { inner, revision: next_revision(), passes, originals }
    }

    /// `draw` with the material's own pass, by which the material knows what
    /// to bind: with another fragment stage it would bind another entry's.
    fn inner_draw<'a>(&'a self, entry: EntryName, draw: &DrawContext<'a>) -> DrawContext<'a> {
        let shown = self.passes.iter().position(|(name, _, pass)| *name == entry && Arc::ptr_eq(pass, draw.pass));
        DrawContext { pass: shown.map_or(draw.pass, |at| &self.originals[at]), ..*draw }
    }
}

impl MaterialPasses for ShownInput {
    fn revision(&self) -> u64 {
        self.revision
    }

    fn pass(&self, entry: EntryName, vertex: VertexKind) -> Option<PassRef> {
        let shown = self.passes.iter().find(|(name, kind, _)| (*name, *kind) == (entry, vertex));
        shown.map(|(_, _, pass)| Arc::clone(pass)).or_else(|| self.inner.pass(entry, vertex))
    }

    fn facts(&self, entry: EntryName) -> EntryFacts {
        self.inner.facts(entry)
    }

    fn frame_inputs(&self, entry: EntryName, visit: &mut dyn FnMut(TargetRef)) {
        self.inner.frame_inputs(entry, visit);
    }

    fn view_inputs(&self, entry: EntryName, visit: &mut dyn FnMut(ExternTexture)) {
        self.inner.view_inputs(entry, visit);
    }

    fn culls_by_frame(&self, entry: EntryName) -> bool {
        self.inner.culls_by_frame(entry)
    }

    fn bind(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        self.inner.bind(entry, &self.inner_draw(entry, draw), out);
    }

    fn bind_draw(&self, entry: EntryName, draw: &DrawContext<'_>, out: &mut BindingWriter<'_>) {
        self.inner.bind_draw(entry, &self.inner_draw(entry, draw), out);
    }

    fn images(&self, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {
        self.inner.images(visit);
    }

    fn entry_images(&self, entry: EntryName, visit: &mut dyn FnMut(&MaterialTexture, TextureKind)) {
        self.inner.entry_images(entry, visit);
    }

    fn passes(&self, visit: &mut dyn FnMut(EntryName, VertexKind, &PassRef)) {
        self.inner.passes(&mut |entry, vertex, pass| {
            let shown = self.passes.iter().find(|(name, kind, _)| (*name, *kind) == (entry, vertex));
            visit(entry, vertex, shown.map_or(pass, |(_, _, shown)| shown));
        });
    }

    fn sort(&self) -> MaterialSort {
        self.inner.sort()
    }
}

/// The lobes `sample_lightprobe_texture_565_vs` (the kit's `vmf.fxh`) makes of
/// texel `index`: direct axis, direct color and sun, indirect axis, indirect
/// color and AO. `channels` reads a stored word.
fn kit_vertex_lobes(map: &[u8], index: u32, gain: [f32; 2], channels: fn(u16) -> [f32; 3]) -> [[f32; 4]; 4] {
    let [direct, indirect, x, y, z] = [0, 1, 2, 3, 4].map(|layer| {
        let word = map.as_chunks::<2>().0[layer * 1024 * 208 + index as usize];
        channels(u16::from_le_bytes(word))
    });
    let axis = |channel: usize| {
        let [i, j, k] = [x, y, z].map(|texel| texel[channel] * 2.0 - 1.0);
        [i, j, k, (1.0 - (i * i + j * j + k * k)).max(0.0).sqrt()]
    };
    let intensity = (-9.0 * z[1]).exp2();
    let color = |[r, g, b]: [f32; 3], gain: f32, w: f32| [r * gain * intensity, g * gain * intensity, b * gain * intensity, w];
    [axis(0), color(direct, gain[0], y[1]), axis(2), color(indirect, gain[1], x[1])]
}

/// Halo 2 Anniversary lights Ascension's cliff by the words of its vertices,
/// each channel divided by its own largest value. Sapien makes the bitmap a
/// `B5G6R5_UNORM` texture (0x140C45CD0's table gives format 85, 0x140C99476
/// keeps the words where the device has the format), and the kit's vertex
/// shader loads the texel `vertex + offset`. The lobes that reach the pixel
/// shader are those of the triangle's corners, interpolated.
///
/// The controls: the words widened to bytes, which 0x140C99330 does for a
/// device without the format, and the texels without the instance's offset.
#[test]
fn ascension_cliff_is_lit_by_the_stored_words_of_its_vertices() {
    let Some(mut shot) = ascension() else { return };
    let [x, y, z, yaw, pitch] = VALLEY;
    let view = FlyingCamera { position: RealPoint3d { x, y, z }, yaw, pitch, ..FlyingCamera::default() }.view(&CameraRules::H2A, MATCHED);
    let input = shot.input(view);
    let frame = shot.frame(&input);

    let [px, py] = ON_CLIFF;
    let row = MATCHED[1] - 1 - py;
    let ndc = [(px as f32 + 0.5) * 2.0 / MATCHED[0] as f32 - 1.0, (row as f32 + 0.5) * 2.0 / MATCHED[1] as f32 - 1.0];
    let (origin, direction) = camera_ray(&input.view, ndc);
    let world = &shot.preview.world;
    let world = WorldRef { assets: &world.assets, instances: &world.instances, objects: &world.objects };
    let hit = pick_frame(world, &frame, origin, direction).expect("the cliff stands there");
    assert_eq!(hit.origin, CLIFF);
    let lighting = world.instance(hit.instance).lighting;
    assert!(matches!(lighting, InstanceLighting::PerVertex { bsp: 0, offset: CLIFF_TEXELS, .. }), "{lighting:?}");

    // The point's weights in its triangle.
    let [a, b, c] = hit.corners;
    let normal = cross(minus(b, a), minus(c, a));
    let weight = |from: [f32; 3], to: [f32; 3]| dot(cross(minus(to, from), minus(hit.point, from)), normal) / dot(normal, normal);
    let weights = [weight(b, c), weight(c, a), weight(a, b)];
    assert!(weights.iter().all(|weight| *weight > 0.0), "{weights:?}");

    let level = shot.preview.level.as_ref().expect("a level");
    let lightmap = level.level.bsps[0].lightmap.as_deref().expect("the BSP's lightmap");
    let gain = [lightmap.compression_scalars[2], lightmap.compression_scalars[3]];
    let kit = test_kits::kit(GameId::Halo2Amp).expect("the kit that loaded the level");
    let tag = kit.tags().raw((b"bitm", VERTEX_LIGHT)).expect("the per-vertex light");
    let bitmap = blam_tags::bitmap::Bitmap::new(&tag).expect("a bitmap");
    let image = bitmap.image(0).expect("one image");
    assert_eq!((image.width(), image.height(), image.layer_count()), (1024, 208, 5));
    assert_eq!(image.format().expect("a format"), blam_tags::bitmap::BitmapFormat::R5g6b5);
    let map = image.pixel_bytes().expect("pixels");
    let lobes = |offset: u32, channels: fn(u16) -> [f32; 3]| {
        let corners = CLIFF_CORNERS.map(|corner| kit_vertex_lobes(map, offset + corner, gain, channels));
        let blended: [[f32; 4]; 4] = std::array::from_fn(|k| {
            std::array::from_fn(|j| corners.iter().zip(weights).map(|(corner, weight)| corner[k][j] * weight).sum())
        });
        blended
    };
    let unorm = |word: u16| [f32::from(word >> 11) / 31.0, f32::from((word >> 5) & 63) / 63.0, f32::from(word & 31) / 31.0];
    let widened = |word: u16| {
        let (r, g, b) = (word >> 11, (word >> 5) & 63, word & 31);
        [(r << 3) | (r >> 2), (g << 2) | (g >> 3), (b << 3) | (b >> 2)].map(|byte| f32::from(byte) / 255.0)
    };
    let (wanted, by_bytes, without_offset) = (lobes(CLIFF_TEXELS, unorm), lobes(CLIFF_TEXELS, widened), lobes(0, unorm));

    // What the pixel shader gets, in a half-float target of its own beside
    // the light: the light is packed and holds no negative number.
    let at = 4 * (row * MATCHED[0] + px) as usize;
    let material = hit.material.0 as usize;
    let inner = Arc::clone(&shot.preview.world.assets.materials[material].passes);
    let drawn = ["v_TEXCOORD6", "v_TEXCOORD7", "v_TEXCOORD8", "v_TEXCOORD9"].map(|varying| {
        Arc::make_mut(&mut shot.preview.world.assets).materials[material].passes = Arc::new(ShownInput::of(Arc::clone(&inner), varying));
        let texels = shot.target_changed(&input, SHOWN, |frame| {
            frame.stages.targets.push(TargetDesc::full(SHOWN, wgpu::TextureFormat::Rgba16Float));
            let stages = &mut frame.stages.stages;
            let lit = stages.iter().position(|stage| stage.id == StageId::StaticLighting).expect("the static lighting");
            let mut shown = stages[lit].clone();
            shown.targets.color = vec![TargetRef::Frame(SHOWN)];
            stages.insert(lit + 1, shown);
        });
        [texels[at], texels[at + 1], texels[at + 2], texels[at + 3]]
    });

    // A half float is within 0.0005 below 1; the rest is the rasterizer's
    // rounding of the corners to parts of a pixel.
    let furthest = |lobes: &[[f32; 4]; 4]| {
        drawn.iter().flatten().zip(lobes.iter().flatten()).map(|(drawn, wanted)| (drawn - wanted).abs()).fold(0.0, f32::max)
    };
    assert!(furthest(&wanted) < 1e-3, "drawn {drawn:?}, the kit's {wanted:?}");
    assert!(furthest(&by_bytes) > 2e-3, "drawn {drawn:?}, widened to bytes {by_bytes:?}");
    assert!(furthest(&without_offset) > 2e-3, "drawn {drawn:?}, without the offset {without_offset:?}");
}
