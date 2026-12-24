//! Kit tests of what grows on the ground: decorator sets and Halo CE detail
//! object collections opened on a page of their own, and the decorators of
//! levels. What the frame lists, what the picture shows, the wind, the fade and
//! the sun. Without a kit every test skips.

use std::sync::Arc;

use blam_shade::shader_library::{ShaderLibrary, ShaderLibraryConfig};
use blam_sim::camera::flying_camera::FlyingCamera;
use blam_sim::decorators::decorator_placement_reach::Layout;
use blam_sim::game::game_rules::GameRules;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::tag_files::object_load::ObjectLoadSettings;
use blam_sim::tag_files::test_kits;
use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;

use crate::harness::world_shot::{Picture, WorldShot};
use crate::harness::{device, gates};
use crate::main::load_pool::{Cancel, LoadPool};
use crate::main::preview_load::{LoadOptions, LoadServices, ObjectRequest, PreviewLoad};
use crate::rasterizer::rasterizer_states::StencilKey;
use crate::rasterizer::rasterizer_stencil_modes::{OdstStencilMode, StencilMode};
use crate::render::render_frame_ids::StageId;
use crate::render::render_instance::DrawableTags;
use crate::render::render_stages::{OverrideValue, StageDesc, StageKind, StippleMode};
use crate::render::render_studio::StudioInput;
use crate::render::views::game_views::WindView;
use crate::render::views::render_view_frame::{GameView, ViewFrame, ViewInput};
use crate::render_methods::render_method_submit::EntryName;
use crate::structures::structure_detail_objects_halo1::level::DETAIL_TAG;

use super::decorator_layer::DecoratorPass;
use super::decorators::Halo3DecoratorPass;

const SIZE: [u32; 2] = [512, 512];

/// The fewest pixels an opened set must draw, of 262,144.
const MIN_DRAWN: usize = 1_000;

/// How far a channel may stray before a pixel counts as drawn.
const TOLERANCE: u8 = 8;

/// What the stages of growth select: decorators of Halo 2 to Halo 4, Halo CE's
/// detail objects.
const GROWTH: DrawableTags = DrawableTags::DECORATOR.union(DrawableTags::CE_DETAIL_OBJECT);

const H3_GRASS: &str = r"levels\shared\decorators\outskirts_tall_grass\isolation_deadgrass";
const REACH_GRASS: &str = r"levels\shared\decorators\grass_arid\grass_arid";
const H4_JUNIPER: &str = r"levels\multi\ca_gore_valley\decorators\ca_longbow_juniper_bush\ca_longbow_juniper_bush";
const H2_GRASS: &str = r"scenarios\decorators\grass\grass_field\grass_field";
const CE_GRASS: &str = r"effects\detail_objects\grass_field\grass_field";

/// One set of each game, opened alone.
const SETS: [(GameId, &[u8; 4], &str); 6] = [
    (GameId::Halo3, b"dctr", H3_GRASS),
    (GameId::Halo3Odst, b"dctr", r"levels\atlas\shared\decorators\hub_plant_varigated_leaf"),
    (GameId::HaloReach, b"dctr", REACH_GRASS),
    (GameId::Halo4, b"dctr", H4_JUNIPER),
    (GameId::Halo2, b"DECR", H2_GRASS),
    (GameId::HaloCe, b"dobc", CE_GRASS),
];

/// The halo3 decorator pass's entry (`decorators::DECORATOR`).
const HALO3_DECORATOR: EntryName = EntryName("halo3_decorator");

fn opening(shot: &WorldShot) -> ViewInput {
    let rules = GameRules::of(shot.preview.world.assets.game).camera;
    shot.input(shot.opening_camera().view(rules, SIZE))
}

/// A camera `distance` off `point`, looking at it along `yaw` and `pitch`.
fn looking_at(shot: &WorldShot, point: [f32; 3], distance: f32, yaw: f32, pitch: f32) -> ViewInput {
    let rules = GameRules::of(shot.preview.world.assets.game).camera;
    let mut camera = FlyingCamera { yaw, pitch, ..FlyingCamera::default() };
    let forward = camera.forward();
    camera.position = RealPoint3d { x: point[0] - forward[0] * distance, y: point[1] - forward[1] * distance, z: point[2] - forward[2] * distance };
    shot.input(camera.view(rules, SIZE))
}

/// Whether `stage` draws growth: a draw that selects decorators or detail
/// objects, and not everything.
fn grows(stage: &StageDesc) -> bool {
    matches!(&stage.kind, StageKind::Draw(draw) if draw.select.tags != DrawableTags::ALL && draw.select.tags.intersects(GROWTH))
}

fn draw_stage(frame: &ViewFrame, id: StageId) -> Option<&crate::render::render_stages::DrawStage> {
    frame.stages.stages.iter().find(|stage| stage.id == id).and_then(|stage| match &stage.kind {
        StageKind::Draw(draw) => Some(draw),
        _ => None,
    })
}

fn position(frame: &ViewFrame, id: StageId) -> Option<usize> {
    frame.stages.stages.iter().position(|stage| stage.id == id)
}

/// Every value the decorator stages of `frame` hold, `(slot, name, value)`.
fn decorator_values(frame: &ViewFrame) -> Vec<(Option<u32>, &'static str, OverrideValue)> {
    frame.stages.stages.iter().filter(|stage| stage.id == StageId::Decorators).filter_map(|stage| match &stage.kind {
        StageKind::Draw(draw) => draw.overrides.clone(),
        _ => None,
    }).flat_map(|overrides| overrides.values.clone()).collect()
}

fn vec4_of(values: &[(Option<u32>, &'static str, OverrideValue)], slot: Option<u32>, name: &str) -> Option<[f32; 4]> {
    values.iter().find_map(|(at, named, value)| match value {
        OverrideValue::Vec4(value) if *at == slot && *named == name => Some(*value),
        _ => None,
    })
}

/// Pixels of `a` and `b` (RGBA) that differ by more than `tolerance` in a color
/// channel.
fn differing(a: &[u8], b: &[u8], tolerance: u8) -> usize {
    a.chunks(4).zip(b.chunks(4)).filter(|(a, b)| a[..3].iter().zip(&b[..3]).any(|(x, y)| x.abs_diff(*y) > tolerance)).count()
}

/// The pixels `input`'s picture has of growth: against the same frame
/// without the stages that draw it, and, for the plain look, without its
/// model either. With Game Shaders off a set opened alone is the baked quads
/// of its plain model, which the plain frame draws in its own stages (they
/// select objects, not `PLAIN_MODEL`): those go too, or the frame without
/// the growth is the frame with it.
fn growth_pixels(shot: &mut WorldShot, input: &ViewInput) -> (Picture, usize) {
    let picture = shot.draw(input);
    assert!(picture.stats.errors.is_empty() && picture.stats.pipelines_failed == 0, "{:?}", picture.stats.errors);
    let bare = shot.draw_changed(input, |frame| {
        frame.stages.stages.retain(|stage| {
            let plain = matches!(&stage.kind, StageKind::Draw(draw)
                if draw.select.tags != DrawableTags::ALL && draw.select.tags.intersects(DrawableTags::PLAIN_MODEL)
                    || matches!(stage.id, StageId::PlainDepth | StageId::PlainOpaque | StageId::PlainTransparents));
            !grows(stage) && !plain
        });
    });
    let drawn = differing(&picture.ldr, &bare.ldr, TOLERANCE);
    (picture, drawn)
}

/// `path` opened alone with Game Shaders as `game_shaders` says: the app's own
/// load, as [`WorldShot::object`] does it.
fn page(game: GameId, group: [u8; 4], path: &str, game_shaders: bool) -> Option<WorldShot> {
    let group = &group;
    let _ = gates::kit_required(game);
    let Some(kit) = test_kits::kit(game) else {
        gates::skip(game, "no editing kit");
        return None;
    };
    if device::gpu().is_none() {
        gates::skip(game, "no adapter");
        return None;
    }
    let tags = kit.tags();
    assert!(tags.exists((group, path)), "{game}: the kit has no {path}");
    let tag = tags.key((group, path)).unwrap_or_else(|why| panic!("{game}: {path}: {why}"));
    let services = LoadServices {
        kit,
        shaders: ShaderLibrary::new(ShaderLibraryConfig::default()),
        sink: None,
        cancel: Cancel::default(),
        progress: Arc::default(),
        pool: LoadPool::for_app(),
    };
    let request = ObjectRequest {
        tag,
        settings: ObjectLoadSettings::default(),
        decorators: Layout::default(),
        options: LoadOptions { game_shaders, ..LoadOptions::default() },
        foreign: None,
    };
    let loaded = PreviewLoad::new(services).object(request).unwrap_or_else(|why| panic!("{game}: {path}: {why}"));
    let notes = loaded.notes.clone();
    let object = loaded.object.clone();
    let mut shot = WorldShot::of(loaded.world);
    shot.preview.object = object;
    shot.preview.notes = notes;
    Some(shot)
}

/// A set of each game opened alone places its plants and draws them through
/// its game's own stages (Halo 3 and ODST decorators, Reach's, Halo 4's, Halo
/// 2's, Halo CE's detail objects): leaving those stages out takes them out of
/// the picture. A set draws each type as an instanced call of its own under its
/// level's material (Reach `c_decorator_lod_renderer::render_with_decimation`
/// M 0x140832580), so there are at least as many instances as materials.
#[test]
fn an_opened_set_draws_through_its_games_stages() {
    for (game, group, path) in SETS {
        let Some(mut shot) = WorldShot::object(game, (group, path)) else { continue };
        let (instances, materials) = {
            let world = &shot.preview.world;
            let growing: Vec<_> = world.instances.iter().filter(|(_, instance)| instance.tags.intersects(GROWTH)).map(|(_, instance)| instance.mesh).collect();
            let materials: std::collections::BTreeSet<u32> = growing.iter()
                .flat_map(|mesh| world.assets.meshes[mesh.0 as usize].desc.parts.iter().map(|part| part.material.0))
                .collect();
            (growing.len(), materials.len())
        };
        assert!(instances > 0, "{game} {path}: nothing placed: {:?}", shot.preview.notes);
        assert!(materials > 0 && instances >= materials, "{game} {path}: {instances} instances of {materials} materials");
        let input = opening(&shot);
        let (picture, drawn) = growth_pixels(&mut shot, &input);
        let stages: Vec<StageId> = picture.frame.stages.stages.iter().filter(|stage| grows(stage)).map(|stage| stage.id).collect();
        eprintln!("{game} {path}: {instances} instances, {materials} materials, stages {stages:?}, {drawn} pixels");
        assert!(!stages.is_empty(), "{game} {path}: no stage draws the set");
        assert!(drawn > MIN_DRAWN, "{game} {path}: {drawn} pixels drawn, at most {MIN_DRAWN}");
    }
}

/// The frame of an opened set keeps its level's order. Reach and Halo 4 lay the
/// stipple pattern before the decorators, which test it with their game's
/// mode; Halo 4 composites the single pass after them. Halo 3 stamps stencil
/// bit 5 (0x20) with its decorators into albedo and normal. Halo CE draws the
/// detail objects in a stage of their own, which an object's frame (the
/// control) does not have.
#[test]
fn an_opened_sets_frame_keeps_its_levels_stages() {
    if let Some(mut shot) = WorldShot::object(GameId::HaloReach, (b"dctr", REACH_GRASS)) {
        let input = opening(&shot);
        let frame = shot.frame(&input);
        let (pattern, decorators) = (position(&frame, StageId::StipplePattern), position(&frame, StageId::Decorators));
        assert!(pattern.is_some() && pattern < decorators, "Reach: the pattern before the decorators: {pattern:?} {decorators:?}");
        let mode = draw_stage(&frame, StageId::Decorators).and_then(|draw| draw.stipple.as_ref()).map(|stipple| stipple.mode);
        assert!(matches!(mode, Some(StippleMode::Reach { .. })), "Reach: {mode:?}");
    }
    if let Some(mut shot) = WorldShot::object(GameId::Halo4, (b"dctr", H4_JUNIPER)) {
        let input = opening(&shot);
        let frame = shot.frame(&input);
        let [pattern, decorators, composite] = [StageId::StipplePattern, StageId::Decorators, StageId::SinglePassComposite].map(|id| position(&frame, id));
        assert!(pattern.is_some() && pattern < decorators && decorators < composite, "Halo 4: {pattern:?} {decorators:?} {composite:?}");
        let mode = draw_stage(&frame, StageId::Decorators).and_then(|draw| draw.stipple.as_ref()).map(|stipple| stipple.mode);
        assert!(matches!(mode, Some(StippleMode::Halo4 { .. })), "Halo 4: {mode:?}");
    }
    if let Some(mut shot) = WorldShot::object(GameId::Halo3, (b"dctr", H3_GRASS)) {
        let input = opening(&shot);
        let frame = shot.frame(&input);
        let stage = frame.stages.stages.iter().find(|stage| stage.id == StageId::Decorators).expect("Halo 3: the decorators");
        assert_eq!(stage.stencil_reference, 0x20);
        assert_eq!(stage.targets.color, Halo3DecoratorPass { odst: false }.stage().targets.color);
    }
    if let Some(mut shot) = WorldShot::object(GameId::HaloCe, (b"dobc", CE_GRASS)) {
        let input = opening(&shot);
        let frame = shot.frame(&input);
        let draw = draw_stage(&frame, StageId::DetailObjects).expect("Halo CE: the detail objects' stage");
        assert!(draw.select.tags.intersects(DETAIL_TAG));
        let Some(mut cyborg) = WorldShot::object(GameId::HaloCe, (b"bipd", r"characters\cyborg\cyborg")) else { return };
        let input = opening(&cyborg);
        let frame = cyborg.frame(&input);
        assert!(draw_stage(&frame, StageId::DetailObjects).is_none(), "the control: an object's frame has no detail objects");
    }
}

/// A set whose shader sways in the wind moves on its page with Sway on: its
/// picture at 2.5 s is not the one at the start, and the wind its stage writes
/// is the wind at the frame's time. A set whose shader does not sway is the
/// same picture at both times (the control), and Sway off holds the wind's
/// time at 0.
#[test]
fn an_opened_set_sways_only_in_the_wind() {
    for (game, swaying, still) in [
        (GameId::Halo3, H3_GRASS, r"levels\dlc\bunkerworld\decorators\crapweed"),
        (GameId::HaloReach, r"levels\shared\decorators\gorse_bush\gorse_bush_m70", r"levels\shared\decorators\rock_small_m20\rock_small_m20"),
        (GameId::Halo4, r"environments\shared\decorators\bush_a\bush_a", r"environments\shared\decorators\crash\crash_rock_med\crash_rock_med"),
    ] {
        let moved = |path: &str, sway: f32| -> Option<(usize, [f32; 4])> {
            let mut shot = WorldShot::object(game, (b"dctr", path))?;
            let mut input = opening(&shot);
            let studio = input.studio.as_deref().cloned().expect("an object page");
            input.studio = Some(Arc::new(StudioInput { decorators: crate::render::render_studio::DecoratorPage { sway, ..studio.decorators }, ..studio }));
            let before = shot.draw(&input);
            shot.advance_to(2.5);
            let after = shot.draw(&input);
            let wind = vec4_of(&decorator_values(&after.frame), None, "wind_data2").unwrap_or_else(|| panic!("{game} {path}: no wind on the decorators"));
            Some((differing(&before.ldr, &after.ldr, 0), wind))
        };
        let Some((swayed, wind)) = moved(swaying, 1.0) else { continue };
        let Some((held, _)) = moved(still, 1.0) else { continue };
        let Some((_, off)) = moved(swaying, 0.0) else { continue };
        eprintln!("{game}: {swaying} moved {swayed} pixels, wind {wind:?}; {still} moved {held}");
        assert!(swayed > MIN_DRAWN, "{game}: the wind moved {swaying} by {swayed} pixels");
        assert_eq!(held, 0, "{game}: nothing moves {still}");
        assert!((wind[3] - 2.5).abs() < 0.04, "{game}: the wind's time is the frame's: {wind:?}");
        assert_eq!(off, [0.0; 4], "{game}: Sway off holds the wind");
    }
}

/// The wind at the camera, `(wind_data, wind_data2)`, and its gusts.
fn wind_of(frame: &ViewFrame) -> &WindView {
    match &frame.game {
        GameView::Halo3(view) => &view.wind,
        GameView::Reach(view) => &view.wind,
        GameView::Halo4(view) => &view.wind,
        GameView::Halo1(_) | GameView::Halo2(_) => panic!("no decorator wind"),
    }
}

/// The decorators of a level sway in its wind: the wind of the camera's BSP
/// goes on with the world (`wind_data2.w` two seconds on after two seconds),
/// bends (`wind_data2.xy`), scrolls its gusts (`wind_data.xy`) and has a gust
/// picture; the decorator stage, where one is drawn, writes that wind. ODST's
/// is sc110, whose BSPs all name `wind_outskirts` but its borrowed `h100_090`;
/// h100 names a wind for `h100_000` alone, and its opening camera stands in
/// `h100_050`, where ODST (0x140CED2B0) takes no wind.
#[test]
fn a_levels_decorators_sway_in_its_wind() {
    for (game, scenario) in [
        (GameId::Halo3, r"levels\multi\riverworld\riverworld"),
        (GameId::Halo3Odst, r"levels\atlas\sc110\sc110"),
        (GameId::HaloReach, r"levels\multi\forge_halo\forge_halo"),
        (GameId::Halo4, r"levels\multi\ca_canyon\ca_canyon"),
    ] {
        let Some(mut shot) = WorldShot::level(game, scenario, None) else { continue };
        let input = opening(&shot);
        shot.advance_to(1.0);
        let early = shot.frame(&input);
        shot.advance_to(3.0);
        let late = shot.frame(&input);
        let level = shot.preview.level.as_ref().expect("a level");
        let bsp = (!late.visible.outside).then_some(late.visible.start).flatten().map(|cluster| cluster.bsp);
        assert!(level.wind.at_camera(bsp).is_some(), "{scenario}: the camera's BSP {bsp:?} names no wind");
        let [gust_early, bend_early] = wind_of(&early).constants;
        let [gust, bend] = wind_of(&late).constants;
        eprintln!("{scenario}: wind {gust_early:?} {bend_early:?} -> {gust:?} {bend:?}");
        assert!([gust, bend, gust_early, bend_early].iter().flatten().all(|value| value.is_finite()));
        assert!((bend[3] - bend_early[3] - 2.0).abs() < 0.04, "{scenario}: the wind's time goes on with the world");
        assert!(bend[0].hypot(bend[1]) > 1e-4, "{scenario}: the wind bends");
        assert_ne!(gust[..2], gust_early[..2], "{scenario}: the gusts scroll");
        assert!(wind_of(&late).texture.is_some(), "{scenario}: the gusts have a picture");
        if let Some(written) = vec4_of(&decorator_values(&late), None, "wind_data2") {
            assert_eq!(written, bend, "{scenario}: the decorators draw in the camera's wind");
        }
    }
}

/// Every Halo 3 decorator pass's block holds the decompression the frame writes
/// under the macros' targets (`Position_Compression_Scale`, ...): the × 2 that
/// the quaternion's √(scale/2) needs reaches the shader, and the block's
/// compression. The wind shaders read `wind_data` and `wind_data2` and sample
/// the gusts. The control: the names of the macros themselves are members of
/// no block, so what is held under them binds nothing.
#[test]
fn decorator_constants_bind_the_blocks_members() {
    let Some(mut shot) = WorldShot::object(GameId::Halo3, (b"dctr", H3_GRASS)) else { return };
    let input = opening(&shot);
    let frame = shot.frame(&input);
    let values = decorator_values(&frame);
    assert_eq!(vec4_of(&values, None, "Position_Compression_Scale"), Some([2.0, 2.0, 2.0, 0.0]), "the × 2 of the quaternion's √(scale/2)");
    let mut interfaces = Vec::new();
    for material in &shot.preview.world.assets.materials {
        material.passes.passes(&mut |entry, _, pass| {
            if entry == HALO3_DECORATOR {
                interfaces.push(pass.interface.clone().expect("a translated pass"));
            }
        });
    }
    assert!(!interfaces.is_empty(), "the set's decorator pass");
    let mut bound: Vec<&str> = Vec::new();
    for interface in &interfaces {
        let members: Vec<&str> = interface.members().map(|(_, member)| member.name.as_str()).collect();
        for name in ["Position_Compression_Scale", "Position_Compression_Offset"] {
            assert!(members.contains(&name), "{name} not in {members:?}");
        }
        for name in ["vertex_compression_scale", "vertex_compression_offset", "texture_compression"] {
            assert!(!members.contains(&name), "the control: the block has the macro's name {name}");
        }
        bound.extend(members);
    }
    for name in ["Position_Compression_Scale", "Position_Compression_Offset", "instance_compression_offset", "instance_compression_scale", "wind_data2"] {
        assert!(bound.contains(&name), "{name} binds in no decorator block");
        assert!(values.iter().any(|(_, held, _)| *held == name), "the frame writes no {name}");
    }
    // isolation_deadgrass is `wind + dynamic lights`, the default shader.
    let interface = &interfaces[0];
    assert!(interface.members().any(|(_, member)| member.name == "wind_data"));
    assert!(interface.textures.iter().any(|texture| texture.name.contains("wind_texture")), "the wind shader samples the gusts");
}

/// The stencil after a draw of `reference` under `key` over `stored`, the
/// depth test passing; `None`: the pixel is not drawn.
fn stenciled(key: StencilKey, reference: u32, stored: u32) -> Option<u32> {
    use wgpu::{CompareFunction as C, StencilOperation as O};
    let state = key.state();
    let (asked, there) = (reference & state.read_mask, stored & state.read_mask);
    let passes = match state.front.compare {
        C::Never => false,
        C::Less => asked < there,
        C::Equal => asked == there,
        C::LessEqual => asked <= there,
        C::Greater => asked > there,
        C::NotEqual => asked != there,
        C::GreaterEqual => asked >= there,
        C::Always => true,
    };
    let written = match state.front.pass_op {
        O::Replace => reference,
        O::Zero => 0,
        _ => stored,
    };
    passes.then_some((stored & !state.write_mask) | (written & state.write_mask))
}

/// Halo 3's decorators keep the level's decals off themselves (Sapien
/// 0x1407EB7E0): drawn under their stage's reference 0x20 they stamp bit 5,
/// which a scenario decal (mode 10 with its reference 0x20,
/// `gen3_entries::DECAL_STENCIL_REFERENCE`) does not draw over; beside them the
/// decal draws. The control: the stage at reference 0 stamps nothing, and the
/// decal covers the decorator.
#[test]
fn decorators_mask_decals_through_the_stage_stencil_reference() {
    let Some(shot) = WorldShot::object(GameId::Halo3, (b"dctr", H3_GRASS)) else { return };
    let mut states = Vec::new();
    for material in &shot.preview.world.assets.materials {
        material.passes.passes(&mut |entry, _, pass| {
            if entry == HALO3_DECORATOR {
                states.push(pass.state.clone());
            }
        });
    }
    assert!(!states.is_empty(), "the set's decorator pass");
    let reference = Halo3DecoratorPass { odst: false }.stage().stencil_reference;
    let decal = StencilMode::Odst(OdstStencilMode::Decals).key();
    for state in states {
        let stamped = stenciled(state.stencil, reference, 0).expect("the decorator draws");
        assert_eq!(stamped & 0x20, 0x20, "the decorator stamps bit 5");
        assert_eq!(stenciled(decal, 0x20, stamped), None, "the decal stays off the decorator");
        assert!(stenciled(decal, 0x20, 0).is_some(), "the decal draws beside it");
        let control = stenciled(state.stencil, 0, 0).expect("the decorator draws");
        assert!(stenciled(decal, 0x20, control).is_some(), "the control: at reference 0 the decal covers the decorator");
    }
}

/// sc110 at the user's camera (zone set Initial, eye (-26.75, -693.50, 7.73)):
/// each decorator in a cluster whose visible sky has a sun light takes that
/// sky's sun (ODST 0x14087E2C0, `decorator_suns`), as `(direction, color)`:
/// `sun_direction` is the direction toward the sun, of length 1, and
/// `sun_color` its intensity. Swapped, the sc110 decorators lit by the sun drew
/// violet.
#[test]
fn sc110_decorators_take_their_clusters_visible_skys_sun() {
    let Some(mut shot) = WorldShot::level(GameId::Halo3Odst, r"levels\atlas\sc110\sc110", None) else { return };
    let rules = GameRules::of(Some(GameId::Halo3Odst)).camera;
    let camera = FlyingCamera { position: RealPoint3d { x: -26.75, y: -693.50, z: 7.73 }, yaw: -2.66, pitch: -0.5, ..FlyingCamera::default() };
    let mut input = shot.input(camera.view(rules, SIZE));
    input.all_clusters = true;
    let frame = shot.frame(&input);
    let level = shot.preview.level.as_ref().expect("a level");
    let values = decorator_values(&frame);
    let mut checked = 0;
    for (slot, name, value) in &values {
        let (Some(slot), "sun_direction", OverrideValue::Vec4(direction)) = (*slot, *name, value) else { continue };
        let length = direction[..3].iter().map(|axis| axis * axis).sum::<f32>().sqrt();
        assert!((length - 1.0).abs() < 1e-3, "slot {slot}: the sun's direction {direction:?} is no direction");
        let Some((bsp, cluster)) = shot.preview.world.instances.get(slot).cluster else { continue };
        let sky = level.portals.visible_sky(ClusterReference { bsp, cluster }).and_then(|sky| usize::try_from(sky).ok());
        let Some((intensity, toward)) = sky.and_then(|sky| level.assembly.skies.get(sky)).and_then(|sky| sky.sun) else { continue };
        let color = vec4_of(&values, Some(slot), "sun_color").expect("a color beside the direction");
        assert_eq!(direction[..3], toward, "slot {slot}: the direction of its cluster's sky");
        assert_eq!(color[..3], intensity, "slot {slot}: the color of its cluster's sky");
        checked += 1;
    }
    assert!(checked > 0, "sc110 draws no decorator under a lit sky at the camera");
}

/// Halo 2's decorators and Halo CE's viewer-facing detail objects turn to the
/// eye with Game Shaders: they cover about as much of the picture from two
/// headings a quarter turn apart. The control: Game Shaders off, the baked
/// quads stand one way and all but vanish edge-on from one heading.
#[test]
fn growth_turns_to_the_eye_with_game_shaders() {
    for (game, group, path) in [(GameId::Halo2, b"DECR", H2_GRASS), (GameId::HaloCe, b"dobc", CE_GRASS)] {
        let covered = |game_shaders: bool| -> Option<[f32; 2]> {
            let mut shot = page(game, *group, path, game_shaders)?;
            let center = shot.preview.world.assets.bounds.center();
            let distance = {
                let at = shot.opening_camera().position;
                ((at.x - center[0]).powi(2) + (at.y - center[1]).powi(2) + (at.z - center[2]).powi(2)).sqrt()
            };
            Some([0.0, std::f32::consts::FRAC_PI_2].map(|yaw| {
                let input = looking_at(&shot, center, distance, yaw, -0.1);
                growth_pixels(&mut shot, &input).1 as f32
            }))
        };
        let Some([along, across]) = covered(true) else { continue };
        let Some([baked_along, baked_across]) = covered(false) else { continue };
        let ratio = |a: f32, b: f32| a.min(b) / a.max(b).max(1.0);
        eprintln!("{game} {path}: Game Shaders {along} / {across}; baked {baked_along} / {baked_across}");
        assert!(along.max(across) > MIN_DRAWN as f32 && baked_along.max(baked_across) > MIN_DRAWN as f32, "{game}: both drew from one heading");
        assert!(ratio(along, across) > 0.6, "{game}: with Game Shaders they face the eye from both headings");
        assert!(ratio(baked_along, baked_across) < 0.4, "{game}: the control: baked, they go edge-on from one");
    }
}

/// With the Halo 3 kit, a decorator set on its own page: the decorators draw
/// into the albedo and normal targets with reference 0x20, and the albedo is
/// copied into the lit picture after them, which is what the picture shows.
/// The control: without that copy no stage brings the albedo into it.
#[test]
fn the_frame_copies_the_decorators_into_the_lit_target() {
    use crate::render::render_frame_ids::TargetId;
    use crate::render::render_stages::TargetRef;

    let Some(mut shot) = WorldShot::object(GameId::Halo3, (b"dctr", H3_GRASS)) else { return };
    let rules = GameRules::of(Some(GameId::Halo3)).camera;
    let input = shot.input(shot.opening_camera().view(rules, SIZE));
    let frame = shot.frame(&input);
    let stages = &frame.stages.stages;
    let albedo = TargetRef::Frame(TargetId::Albedo);
    let decorators = stages.iter().position(|stage| stage.id == StageId::Decorators).expect("the decorators stage");
    assert_eq!(stages[decorators].targets.color, [albedo, TargetRef::Frame(TargetId::Normal)]);
    assert_eq!(stages[decorators].stencil_reference, 0x20);
    let brings = |stage: &StageDesc| matches!(&stage.kind, StageKind::Copy { from, to: TargetRef::Hdr } if *from == albedo);
    let copy = stages.iter().position(brings).expect("a copy of the albedo into the lit picture");
    assert!(decorators < copy, "the copy comes after the decorators");
    let without: Vec<&StageDesc> = stages.iter().filter(|stage| stage.id != StageId::AlbedoCopy).collect();
    assert!(!without.iter().any(|stage| brings(stage)), "the control");
}
