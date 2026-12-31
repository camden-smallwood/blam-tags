//! The rows of [`engine_rows`](super::engine_rows) for a view and instances made
//! up here, read back at the places the tables of `blam_shade` give.

use std::sync::Arc;

use blam_shade::engine_constants::{ConstantFamily, ConstantTable, EngineConstant};
use blam_shade::interface::{BlockLifetime, TextureKind};
use blam_sim::camera::orbiting_camera::{OrbitProjection, OrbitingCamera};
use blam_sim::render::lighting_interface::ProbeLighting;
use blam_sim::render::render_lightmap_shadows_halo4::{SunCascades, sun_cascade};
use blam_sim::render::render_lights::{SIMPLE_LIGHT_SLOTS, SimpleLightRows};
use blam_sim::render::render_view::{View, look_along, reversed_projection};
use blam_sim::sky_atm::atmosphere::DISABLED;
use blam_sim::structures::structure_lighting_info_halo4::{Halo4AnalyticLight, Halo4LightingInfo};
use blam_sim::visibility::visibility_collection::FadeRange;
use blam_tags::game::GameId;
use blam_tags::math::RealRectangle2d;
use blam_tags::math::matrix_math::scale_translation;

use super::engine_rows::{
    ExternTexture, Given, Halo4BspLight, Halo4PieceLight, PieceLight, PieceLights, ReachPieceLight, SkyFollow, Wetness, light_texture, object_row_stamp,
    sky_follow_transform, view_texture, view_variants, whose, worn_camouflage, write_nodes, write_object_row, write_view_row,
};
use super::render_method_submit::{MaterialTexture, ObjectRows, ViewVariant};
use crate::cache::texture_table::TextureTable;
use crate::effects::rain_reach::{BspWetness, PieceWetness, SurfaceWetness, WetnessAtlas};
use crate::rasterizer::rasterizer_render_targets::LDR_FORMAT;
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::render::lighting_interface_reach::gel::ReachGel;
use crate::render::render_frame_ids::TargetId;
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId};
use crate::render::render_layer_filter::{Layer, LevelLayers};
use crate::render::render_lights_screen::InlineLights;
use crate::render::render_mesh::MeshId;
use crate::render::render_scene::Scene;
use crate::render::render_stages::{FrameDesc, TargetDesc, TargetRef, TargetSize};
use crate::render::render_structure::{InstanceOrigin, SceneOrigins};
use crate::render::render_world::{LevelAssets, RenderWorld, WorldKind, WorldRef};
use crate::render::views::game_views::{DefaultLight, Halo3View, Halo4View, ReachView};
use crate::render::views::render_view_frame::{ExposureValue, GameView, ViewFrame};

const FAMILIES: [ConstantFamily; 5] = [ConstantFamily::Plain, ConstantFamily::Halo3, ConstantFamily::Reach, ConstantFamily::Halo4, ConstantFamily::Dx9];
const NEAR: f32 = 0.0625;

/// At (10, 20, 30), along +y.
fn camera() -> View {
    let (position, forward) = ([10.0, 20.0, 30.0], [0.0, 1.0, 0.0]);
    View {
        position,
        forward,
        view: look_along(position, forward, [0.0, 0.0, 1.0]),
        projection: reversed_projection(1.0, 2.0, NEAR, None),
        size: [200, 100],
        ..View::default()
    }
}

fn piece(lighting: InstanceLighting) -> Instance {
    Instance {
        mesh: MeshId(0),
        transform: scale_translation(2.0, [1.0, 2.0, 3.0]),
        lighting,
        cubemap: None,
        fade: FadeRange::default(),
        cluster: Some((0, 0)),
        tags: DrawableTags::INSTANCE,
        pick: PickId::NONE,
        object: None,
        parts: PartChoice::All,
        layer: Layer::Instances,
    }
}

/// A world of pieces without meshes, lit as `lights` says.
fn world(game: GameId, kind: WorldKind, pieces: Vec<Instance>, lights: PieceLights) -> RenderWorld {
    let mut world = RenderWorld::of_scene(game, Scene { instances: pieces, ..Scene::default() });
    world.assets = Arc::new(LevelAssets { kind, piece_lights: Arc::new(lights), ..LevelAssets::clone(&world.assets) });
    world
}

fn parts(world: &RenderWorld) -> WorldRef<'_> {
    WorldRef { assets: &world.assets, instances: &world.instances, objects: &world.objects }
}

fn frame(world: &RenderWorld, game: GameView) -> ViewFrame {
    ViewFrame {
        world: world.id,
        revision: 0,
        app_frame: 0,
        view: camera(),
        clock: 12.0,
        time: 12.0,
        dt: 0.0,
        previous: None,
        exposure: ExposureValue { value: 1.0, stops: 0.0, settled: true },
        visible: Arc::default(),
        layers: LevelLayers::ALL_ON,
        game,
        studio_light: None,
        camouflaged: false,
        only: None,
        hidden: Arc::default(),
        left_out: Arc::default(),
        stages: FrameDesc::default(),
    }
}

fn view_row(family: ConstantFamily, variant: u16, frame: &ViewFrame) -> Vec<u8> {
    let mut row = vec![0xAB; ConstantTable::of(family).view_size as usize];
    write_view_row(family, ViewVariant(variant), &frame.view, frame, &mut row);
    row
}

fn object_row(family: ConstantFamily, slot: u32, world: &RenderWorld, frame: &ViewFrame) -> Vec<u8> {
    object_row_at(family, slot, world, frame, false)
}

fn object_row_at(family: ConstantFamily, slot: u32, world: &RenderWorld, frame: &ViewFrame, reach_inline: bool) -> Vec<u8> {
    let mut row = vec![0xAB; ConstantTable::of(family).object_size_with_nodes as usize];
    write_object_row(family, ObjectRows::Skinned, slot, &[], parts(world), frame, reach_inline, &mut row);
    row
}

/// The bits of `constant` in `row`, by row of 16 bytes.
fn bits(family: ConstantFamily, constant: EngineConstant, row: &[u8]) -> Vec<[u32; 4]> {
    let entry = ConstantTable::of(family).row(constant).expect("a constant of the family");
    let at = entry.offset as usize;
    row[at..at + entry.size() as usize].as_chunks::<16>().0.iter().map(|lanes| bytemuck::cast(*lanes)).collect()
}

fn floats(family: ConstantFamily, constant: EngineConstant, row: &[u8]) -> Vec<[f32; 4]> {
    bits(family, constant, row).into_iter().map(|lanes| lanes.map(f32::from_bits)).collect()
}

fn switch(family: ConstantFamily, constant: EngineConstant, row: &[u8]) -> bool {
    bits(family, constant, row)[0][0] == 1
}

/// A constant that a table keeps in one of the two rows gets its value from
/// that row's side.
#[test]
fn every_kept_constant_has_a_value() {
    for family in FAMILIES {
        for row in ConstantTable::of(family).rows.iter().filter(|row| row.constant != EngineConstant::Nodes) {
            let given = whose(row.constant);
            let right = match row.lifetime {
                BlockLifetime::View => matches!(given, Given::View(_) | Given::Clock(_)),
                BlockLifetime::Object => matches!(given, Given::Object(_) | Given::Clock(_)),
                BlockLifetime::Material | BlockLifetime::Draw => true,
            };
            assert!(right, "{family:?} keeps {:?} in the {:?} row, and its value is {given:?}", row.constant, row.lifetime);
        }
    }
}

#[test]
fn every_view_row_starts_with_the_header() {
    let world = world(GameId::Halo3, WorldKind::Level, Vec::new(), PieceLights::default());
    let frame = frame(&world, GameView::Halo3(Box::default()));
    for family in FAMILIES {
        let row = view_row(family, 0, &frame);
        assert_eq!(floats(family, EngineConstant::DrawViewProjection, &row), frame.view.view_projection(), "{family:?}");
        assert_eq!(floats(family, EngineConstant::DrawEye, &row), [[10.0, 20.0, 30.0, 1.0]], "{family:?}");
        // The Direct3D 9 games' x is the depth's range, which has its own test.
        let first = usize::from(family == ConstantFamily::Dx9);
        assert_eq!(floats(family, EngineConstant::DrawParams, &row)[0][first..], [0.0, 200.0, 100.0, 12.0][first..], "{family:?}");
    }
}

/// `zwriteout.z`, by which Halo 2's lit passes divide the distance for the
/// digits of the depth: the far plane less the near one.
#[test]
fn a_dx9_view_row_has_the_range_of_the_depth() {
    let world = world(GameId::Halo2, WorldKind::Level, Vec::new(), PieceLights::default());
    let mut frame = frame(&world, GameView::Halo3(Box::default()));
    frame.view.projection = reversed_projection(1.0, 2.0, NEAR, Some(1024.0));
    let row = view_row(ConstantFamily::Dx9, 0, &frame);
    let [range, ..] = floats(ConstantFamily::Dx9, EngineConstant::DrawParams, &row)[0];
    assert!((range - (1024.0 - NEAR)).abs() < 1.0, "{range}");
}

#[test]
fn the_camera_has_its_axes_and_its_depth() {
    let world = world(GameId::Halo3, WorldKind::Level, Vec::new(), PieceLights::default());
    let frame = frame(&world, GameView::Halo3(Box::default()));
    let row = view_row(ConstantFamily::Halo3, 0, &frame);
    let halo3 = |constant| floats(ConstantFamily::Halo3, constant, &row)[0];
    assert_eq!(halo3(EngineConstant::CameraForward)[..3], [0.0, 1.0, 0.0]);
    assert_eq!(halo3(EngineConstant::CameraLeft)[..3], [-1.0, 0.0, 0.0]);
    assert_eq!(halo3(EngineConstant::CameraUp)[..3], [0.0, 0.0, 1.0]);
    assert_eq!(halo3(EngineConstant::TextureSize)[..2], [200.0, 100.0]);
    assert_eq!(halo3(EngineConstant::GlobalRenderPixelSize)[..2], [0.005, 0.01]);
    assert_eq!(halo3(EngineConstant::FlatEnvmapMatrixY), [0.0, 0.0, 1.0, 0.0]);

    // A point 7 units ahead, by each game's own reading of its depth.
    let depth = NEAR / 7.0;
    let [_, y, z, _] = halo3(EngineConstant::GlobalDepthConstants);
    assert!((1.0 / (z - y * depth) - 7.0).abs() < 1e-3);
    let row = view_row(ConstantFamily::Halo4, 0, &frame);
    let [x, y, ..] = floats(ConstantFamily::Halo4, EngineConstant::DepthConstants, &row)[0];
    assert!((1.0 / (x + y * (1.0 - depth)) - 7.0).abs() < 1e-3);
    assert_eq!(floats(ConstantFamily::Halo4, EngineConstant::TextureSize, &row), [[200.0, 100.0, 0.005, 0.01]]);
}

/// Each game's depth fade reads the distance of what is behind it from the
/// stored depth by its own constants, on a level and on an object page, in
/// perspective and orthographic. The control: a view without an eye fades
/// nothing.
#[test]
fn depth_fades_read_the_distance_in_any_view() {
    let world = world(GameId::Halo3, WorldKind::Level, Vec::new(), PieceLights::default());
    let mut frame = frame(&world, GameView::Halo3(Box::default()));
    let orbit = OrbitingCamera {
        viewport: RealRectangle2d { x0: 0.0, x1: 200.0, y0: 0.0, y1: 100.0 },
        center: [10.0, 20.0, 30.0],
        radius: 0.7,
        depth_radius: 0.9,
        yaw: 0.6,
        pitch: -0.3,
        scale: 1.5,
        perspective: true,
    };
    let page = |camera: OrbitingCamera| View::of_orbit(&camera.projection(), [200, 100]);
    let level = View { projection: reversed_projection(1.0, 2.0, 0.0078125, Some(10_240.0)), ..camera() };
    for view in [level, page(orbit), page(OrbitingCamera { perspective: false, ..orbit })] {
        frame.view = view;
        // Before the middle of the page and behind it, or before the eye.
        let middle = view.depth_of(orbit.center).max(1.0);
        for distance in [middle - 0.5, middle, middle + 0.6] {
            let clip = view.clip(std::array::from_fn(|i| view.position[i] + view.forward[i] * distance));
            let depth = clip[2] / clip[3];
            let near = |said: f32| (said - distance).abs() < 1e-3 + distance * 1e-4;
            assert!(near(clip[3]), "clip w is {}, not {distance}", clip[3]);
            for family in [ConstantFamily::Halo3, ConstantFamily::Reach] {
                let [_, y, z, _] = floats(family, EngineConstant::GlobalDepthConstants, &view_row(family, 0, &frame))[0];
                assert!(near(1.0 / (z - y * depth)), "{family:?}: {}, not {distance}", 1.0 / (z - y * depth));
            }
            let [x, y, ..] = floats(ConstantFamily::Halo4, EngineConstant::DepthConstants, &view_row(ConstantFamily::Halo4, 0, &frame))[0];
            // `depth_fade.fxh` as the kit has it.
            let said = 1.0 / ((x + y) - y * depth);
            assert!(near(said), "Halo 4: {said}, not {distance}");
        }
    }
    frame.view = View::of_orbit(&OrbitProjection { perspective: 0.0, ..orbit.projection() }, [200, 100]);
    let none = floats(ConstantFamily::Halo3, EngineConstant::GlobalDepthConstants, &view_row(ConstantFamily::Halo3, 0, &frame));
    assert_eq!(none, [[0.0; 4]]);
}

/// 0 is the view's fog, 1 none, 2 on the settings; one that is not there is the
/// view's again.
#[test]
fn halo_3s_fog_goes_by_variant() {
    let world = world(GameId::Halo3, WorldKind::Level, Vec::new(), PieceLights::default());
    let view = Halo3View { fog: [[1.0; 4]; 7], custom_fog: Arc::from([[[2.0; 4]; 7], [[3.0; 4]; 7]]), ..Halo3View::default() };
    let frame = frame(&world, GameView::Halo3(Box::new(view)));
    assert_eq!(view_variants(ConstantFamily::Halo3, &frame), 4);
    assert_eq!(view_variants(ConstantFamily::Plain, &frame), 1);
    for (variant, density) in [(0, 1.0), (1, DISABLED[1][0]), (2, 2.0), (3, 3.0), (4, 1.0)] {
        let row = view_row(ConstantFamily::Halo3, variant, &frame);
        assert_eq!(floats(ConstantFamily::Halo3, EngineConstant::AtmosphereConstant1, &row), [[density; 4]], "variant {variant}");
    }
}

#[test]
fn reachs_fog_and_rain_have_their_switches() {
    let world = world(GameId::HaloReach, WorldKind::Level, Vec::new(), PieceLights::default());
    let row_of = |view: ReachView, variant| view_row(ConstantFamily::Reach, variant, &frame(&world, GameView::Reach(Box::new(view))));
    let reach = |constant, row: &[u8]| floats(ConstantFamily::Reach, constant, row);
    let on = |constant, row: &[u8]| switch(ConstantFamily::Reach, constant, row);
    let foggy = || {
        let mut view = ReachView::default();
        view.fog.fog.enabled = true;
        view.fog.fog.constants = std::array::from_fn(|row| [row as f32; 4]);
        view
    };

    let row = row_of(foggy(), 0);
    assert!(on(EngineConstant::EnableAtmFog, &row));
    assert_eq!(reach(EngineConstant::LutConstants, &row), [[0.0; 4], [1.0; 4], [2.0; 4], [3.0; 4]]);
    assert_eq!(reach(EngineConstant::FogConstants, &row), [[4.0; 4], [5.0; 4], [6.0; 4]]);
    let row = row_of(foggy(), 1);
    assert!(!on(EngineConstant::EnableAtmFog, &row));
    assert_eq!(reach(EngineConstant::LutConstants, &row), [[0.0; 4]; 4]);

    assert!(!on(EngineConstant::EnableWetEffect, &row));
    let rows = [[1.0; 4], [2.0; 4], [3.0; 4]];
    let row = row_of(ReachView { wetness: Wetness { amount: 0.5, rows, ..Wetness::default() }, ..ReachView::default() }, 0);
    assert!(on(EngineConstant::EnableWetEffect, &row));
}

#[test]
fn reach_binds_baked_wetness_by_bsp_and_piece() {
    let family = ConstantFamily::Reach;
    let no_texture = Wetness::NO_VERTEX_TEXTURE;
    let mut world = world(GameId::HaloReach, WorldKind::Level, vec![piece(InstanceLighting::None); 5], PieceLights::default());
    let origins = [
        InstanceOrigin::Cluster { bsp: 1, cluster: 0 },
        InstanceOrigin::Instance { bsp: 1, index: 0 },
        InstanceOrigin::Instance { bsp: 1, index: 1 },
        InstanceOrigin::Cluster { bsp: 0, cluster: 0 },
        InstanceOrigin::Instance { bsp: 1, index: 2 },
    ];
    Arc::make_mut(&mut world.assets).origins = Arc::new(SceneOrigins { instances: origins.to_vec(), ..SceneOrigins::default() });
    let texture = TextureTable::constant(TextureKind::D2, [15, 0, 0, 255], SamplerState::point_clamp());
    let surface = SurfaceWetness {
        bsps: Box::new([None, Some(BspWetness {
            atlas: Some(WetnessAtlas { texture: texture.clone(), width: 4, height: 2 }),
            clusters: Box::new([Some(13)]),
            instances: Box::new([Some(PieceWetness::Vertices(20)), Some(PieceWetness::Probe(0.5)), Some(PieceWetness::Vertices(32))]),
        })]),
    };
    let wetness = Wetness {
        amount: 0.5,
        rows: [no_texture, [0.5, 12.0, 0.0, 0.25], [2.0, -1.0, 1.0, 4.0]],
        surface: Some(Arc::new(surface)),
        ..Wetness::default()
    };
    let dry = frame(&world, GameView::Reach(Box::default()));
    let mut wet = frame(&world, GameView::Reach(Box::new(ReachView { wetness, ..ReachView::default() })));
    wet.stages.targets.push(TargetDesc::sized(TargetId::RainShelter, wgpu::TextureFormat::Depth32Float, [128; 2]));
    assert!(view_texture(ExternTexture::VertexWetness, &wet).is_none(), "rain-drop shelter depth is a separate binding");
    let reach = |constant, row: &[u8]| floats(family, constant, row);
    let dry_row = object_row(family, 0, &world, &dry);
    let [exposure, ..] = reach(EngineConstant::Exposure, &view_row(family, 0, &dry))[0];
    assert_eq!(reach(EngineConstant::WetnessConstants, &dry_row), [no_texture]);
    assert_eq!(reach(EngineConstant::WetnessCoefficients, &dry_row), [[1.0, 1.3 * exposure, 1.0, 1.0]]);

    for (slot, offset) in [(0, 13.0), (1, 20.0)] {
        let row = object_row(family, slot, &world, &wet);
        assert_eq!(reach(EngineConstant::WetnessConstants, &row), [[4.0, offset, 0.0, 1.0]]);
        assert_eq!(reach(EngineConstant::WetnessCoefficients, &row), [[0.5, 12.0, 0.0, 0.25]]);
        let bound = light_texture(ExternTexture::VertexWetness, slot, parts(&world), &wet).expect("the BSP's wetness texture");
        assert_eq!(bound.key, texture.key);
    }
    let probe = object_row(family, 2, &world, &wet);
    assert_eq!(reach(EngineConstant::WetnessConstants, &probe), [no_texture]);
    assert_eq!(reach(EngineConstant::WetnessCoefficients, &probe), [[0.25, 12.0, 0.0, 0.125]]);
    assert_eq!(reach(EngineConstant::RainRippleCoefficients, &probe), [[1.25, -0.625, 0.625, 4.0]]);
    for slot in [2, 3, 4] {
        assert!(light_texture(ExternTexture::VertexWetness, slot, parts(&world), &wet).is_none());
        assert_eq!(reach(EngineConstant::WetnessConstants, &object_row(family, slot, &world, &wet)), [no_texture]);
    }
    assert_ne!(object_row_stamp(family, 0, parts(&world), &dry, false), object_row_stamp(family, 0, parts(&world), &wet, false));
}

fn probe(level: f32) -> ProbeLighting {
    ProbeLighting { constants: std::array::from_fn(|row| [level + row as f32; 4]), dominant_direction: [level; 4], dominant_intensity: [level + 0.5; 4] }
}

fn lights_of(level: f32) -> [[f32; 4]; 5] {
    [[level; 4]; 5]
}

fn shared_lights(level: f32) -> SimpleLightRows {
    let mut rows = [[0.0; 4]; SIMPLE_LIGHT_SLOTS * 5];
    rows[..5].copy_from_slice(&lights_of(level));
    SimpleLightRows { count: 1, rows }
}

/// Slot 0 has a probe and two lights of its own; slot 1 takes the view's.
#[test]
fn a_halo_3_piece_takes_its_own_light_or_the_views() {
    let lights = PieceLights::new(vec![(0, PieceLight::Halo3(probe(10.0)))], Vec::new(), SkyFollow::new());
    let world = world(GameId::Halo3, WorldKind::Level, vec![piece(InstanceLighting::Probe(3)), piece(InstanceLighting::None)], lights);
    let mut view = Halo3View { default_light: DefaultLight(probe(50.0)), ..Halo3View::default() };
    view.lights.simple = shared_lights(7.0);
    view.lights.inline = Arc::new(InlineLights { rows: vec![lights_of(1.0), lights_of(2.0), lights_of(3.0)], by_slot: vec![(0, 1, 2)] });
    let mut frame = frame(&world, GameView::Halo3(Box::new(view)));

    for (slot, level, count, first) in [(0, 10.0, 2.0, 2.0), (1, 50.0, 1.0, 7.0)] {
        let row = object_row(ConstantFamily::Halo3, slot, &world, &frame);
        let value = |constant| floats(ConstantFamily::Halo3, constant, &row);
        assert_eq!(value(EngineConstant::LightingConstant9), [[level + 9.0; 4]], "slot {slot}");
        assert_eq!(value(EngineConstant::DominantLightDirection), [[level; 4]], "slot {slot}");
        assert_eq!(value(EngineConstant::DominantLightIntensity), [[level + 0.5; 4]], "slot {slot}");
        assert_eq!(value(EngineConstant::SimpleLightCount), [[count, 0.0, 5.0, 0.0]], "slot {slot}");
        assert_eq!(value(EngineConstant::SimpleLights)[0], [first; 4], "slot {slot}");
        assert_eq!(value(EngineConstant::PrimaryChangeColor)[0][..3], [1.0; 3], "white without an object");
    }

    frame.studio_light = Some([0.0; 3]);
    let row = object_row(ConstantFamily::Halo3, 0, &world, &frame);
    assert_eq!(floats(ConstantFamily::Halo3, EngineConstant::DominantLightIntensity, &row), [[0.0, 0.0, 0.0, 1.0]], "the light is off");
}

#[test]
fn reach_only_adds_inline_lights_to_blended_parts_of_the_same_instance() {
    let family = ConstantFamily::Reach;
    let world = world(GameId::HaloReach, WorldKind::Level, vec![piece(InstanceLighting::None)], PieceLights::default());
    let lit = |near| {
        let mut view = ReachView::default();
        view.lights.simple = shared_lights(7.0);
        view.lights.inline = Arc::new(InlineLights { rows: vec![lights_of(7.0), lights_of(near)], by_slot: vec![(0, 0, 2)] });
        frame(&world, GameView::Reach(Box::new(view)))
    };
    let first = lit(2.0);
    let next = lit(3.0);
    let read = |inline| {
        let row = object_row_at(family, 0, &world, &first, inline);
        let count = bits(family, EngineConstant::SimpleLightCount, &row)[0][0];
        let rows = floats(family, EngineConstant::SimpleLights, &row);
        (count, rows[0], rows[5])
    };
    assert_eq!(read(false), (1, [7.0; 4], [0.0; 4]));
    assert_eq!(read(true), (2, [7.0; 4], [2.0; 4]));
    let stamp = |inline, frame| object_row_stamp(family, 0, parts(&world), frame, inline);
    assert_eq!(stamp(false, &first), stamp(false, &next));
    assert_ne!(stamp(true, &first), stamp(true, &next));
}

fn reach_light(gel_sky: Option<u8>) -> ReachPieceLight {
    let dual_vmf = std::array::from_fn(|row| [row as f32 + 1.0; 4]);
    ReachPieceLight { dual_vmf, direction: [0.0, 0.6, 0.8], color: [3.0, 2.0, 1.0], directional: gel_sky.is_some(), gel_sky }
}

/// The light of a sky falls through its clouds, a lamp's does not.
#[test]
fn a_reach_piece_has_two_lobes_a_light_and_its_clouds() {
    let picture = MaterialTexture::frame(TargetRef::Ldr, SamplerState::wrap());
    let gel = ReachGel { images: Arc::from([Some(picture.clone())]), scale: 4.0, speed: 0.0, direction: 0.0, time: 0.0, motion: [0.0; 4] };
    let rows = vec![(1, PieceLight::Reach(reach_light(None))), (0, PieceLight::Reach(reach_light(Some(0))))];
    let lights = PieceLights::new(rows, Vec::new(), SkyFollow::new());
    let baked = InstanceLighting::PerVertex { bsp: 0, offset: (-40_i32) as u32, scale: 8.0 };
    let world = world(GameId::HaloReach, WorldKind::Level, vec![piece(baked), piece(InstanceLighting::None)], lights);
    let frame = frame(&world, GameView::Reach(Box::new(ReachView { gel: Some(Arc::new(gel.clone())), ..ReachView::default() })));

    for (slot, of_the_sky, offset) in [(0, true, [-40.0, 8.0, 0.0, 0.0]), (1, false, [0.0; 4])] {
        let row = object_row(ConstantFamily::Reach, slot, &world, &frame);
        let value = |constant| floats(ConstantFamily::Reach, constant, &row);
        assert_eq!(value(EngineConstant::LightingConstant3), [[4.0; 4]]);
        assert_eq!(value(EngineConstant::LightingConstant4), [[0.0; 4]]);
        assert_eq!(value(EngineConstant::AnalyticalLightDirection), [[0.0, 0.6, 0.8, 0.0]]);
        assert_eq!(value(EngineConstant::AnalyticalLightIntensity), [[3.0, 2.0, 1.0, 0.0]]);
        assert_eq!(value(EngineConstant::PerVertexLightingOffset), [offset]);
        assert_eq!(switch(ConstantFamily::Reach, EngineConstant::IsUberLightDirectional, &row), of_the_sky);
        let clouds = if of_the_sky { gel.rows([0.0, 0.6, 0.8]) } else { [[0.0; 4]; 3] };
        assert_eq!(value(EngineConstant::AnalyticalGelXform), clouds);
        let bound = light_texture(ExternTexture::SunGel, slot, parts(&world), &frame);
        assert_eq!(bound.map(|texture| texture.key), of_the_sky.then(|| picture.key.clone()));
    }
}

/// The rain of a view takes from the light that was baked, and the kept row is
/// made anew.
#[test]
fn rain_dims_a_reach_pieces_light() {
    let lights = PieceLights::new(vec![(0, PieceLight::Reach(reach_light(None)))], Vec::new(), SkyFollow::new());
    let world = world(GameId::HaloReach, WorldKind::Level, vec![piece(InstanceLighting::None)], lights);
    let under = |dim_point_light: f32| {
        let wetness = Wetness { dim_point_light, ..Wetness::default() };
        let frame = frame(&world, GameView::Reach(Box::new(ReachView { wetness, ..ReachView::default() })));
        let row = object_row(ConstantFamily::Reach, 0, &world, &frame);
        (floats(ConstantFamily::Reach, EngineConstant::AnalyticalLightIntensity, &row), object_row_stamp(ConstantFamily::Reach, 0, parts(&world), &frame, false))
    };
    let (dry, wet) = (under(1.0), under(0.5));
    assert_eq!((dry.0, wet.0), (vec![[3.0, 2.0, 1.0, 0.0]], vec![[1.5, 1.0, 0.5, 0.0]]));
    assert_ne!(dry.1, wet.1);
}

/// A lamp whose gobo has no picture shines without one; the sun is a switch of
/// its own.
#[test]
fn a_halo_4_piece_has_a_lamp_or_the_sun() {
    let lamp = Halo4AnalyticLight { vector: [4.0, 5.0, 6.0], colour: [1.0, 0.5, 0.25], is_sun: false, index: 0, definition: Some(0) };
    let lit = |lamp, floating_sun| PieceLight::Halo4(Halo4PieceLight { bsp: 2, probe: None, lamp, floating_sun });
    let bsp = Halo4BspLight {
        sun: Some(([0.0, 0.0, 1.0], [9.0, 8.0, 7.0])),
        sharpening: [0.25; 4],
        info: Arc::new(Halo4LightingInfo::default()),
        gobos: Vec::new(),
    };
    let lights = PieceLights::new(vec![(0, lit(Some(lamp), false)), (1, lit(None, true))], vec![(2, bsp)], SkyFollow::new());
    let world = world(GameId::Halo4, WorldKind::Level, vec![piece(InstanceLighting::None), piece(InstanceLighting::None)], lights);
    let frame = frame(&world, GameView::Halo4(Box::default()));

    for (slot, has_lamp) in [(0, true), (1, false)] {
        let row = object_row(ConstantFamily::Halo4, slot, &world, &frame);
        let value = |constant| floats(ConstantFamily::Halo4, constant, &row);
        let on = |constant| switch(ConstantFamily::Halo4, constant, &row);
        assert_eq!((on(EngineConstant::UsingAnalyticLight), on(EngineConstant::UsingFloatingSun)), (has_lamp, !has_lamp));
        assert!(!on(EngineConstant::UsingAnalyticLightGobo));
        let (place, sun) = if has_lamp { ([4.0, 5.0, 6.0, 0.0], [0.0; 4]) } else { ([0.0; 4], [9.0, 8.0, 7.0, 0.0]) };
        assert_eq!(value(EngineConstant::AnalyticLightPosition), [place]);
        assert_eq!(value(EngineConstant::FloatingShadowLightIntensity), [sun]);
        assert_eq!(value(EngineConstant::StaticFloatingShadowSharpening), [[0.25; 4]]);
        assert_eq!(value(EngineConstant::MaterialObjectParameters), [[1.0, 1.0, 1.0, 0.0]; 4], "no colors without an object");
    }
    assert!(light_texture(ExternTexture::AnalyticGobo, 0, parts(&world), &frame).is_none());
}

#[test]
fn a_floating_sun_combines_view_extents_and_the_bsps_lighting() {
    let family = ConstantFamily::Halo4;
    let direction = [0.0, 0.0, -1.0];
    let baked = Halo4BspLight { sun: Some(([0.0, 1.0, 0.0], [9.0, 8.0, 7.0])), sharpening: [1.5, 0.25, 0.0, 0.0], ..Halo4BspLight::default() };
    let receiver = PieceLight::Halo4(Halo4PieceLight { bsp: 2, probe: None, lamp: None, floating_sun: true });
    for game in [GameId::Halo4, GameId::Halo2Amp] {
        let lights = PieceLights::new(vec![(0, receiver.clone())], vec![(2, baked.clone())], SkyFollow::new());
        let world = world(game, WorldKind::Level, vec![piece(InstanceLighting::None)], lights);
        let at = |across, length| {
            let mut view = Halo4View::default();
            let inner = sun_cascade([1.0, 2.0, 3.0], direction, 3.0, 12.0, 512).expect("a valid inner cascade");
            let outer = sun_cascade([1.0, 2.0, 3.0], direction, across, length, 512).expect("a valid cascade");
            view.shadows.sun = Some(SunCascades { views: vec![inner, outer], splits: vec![3.0, across], direction, side: 512 });
            frame(&world, GameView::Halo4(Box::new(view)))
        };
        let lit = at(6.0, 20.0);
        let wider = at(8.0, 20.0);
        let unshadowed = frame(&world, GameView::Halo4(Box::default()));
        let (matrix, extents) =
            lit.game.halo4().and_then(|view| view.shadows.sun.as_ref()?.receiver_frustum()).expect("receiver rows");
        assert_eq!(extents, [10.0, 6.0]);
        for variant in [0, 1] {
            let row = view_row(family, variant, &lit);
            assert_eq!(floats(family, EngineConstant::FloatingShadowInverseFrustumTransform, &row), matrix);
        }
        let row = object_row(family, 0, &world, &lit);
        assert_eq!(floats(family, EngineConstant::FloatingShadowLightDirection, &row), [[0.0, 1.0, 0.0, 6.0]]);
        assert_eq!(floats(family, EngineConstant::FloatingShadowLightIntensity, &row), [[9.0, 8.0, 7.0, 10.0]]);
        assert_eq!(floats(family, EngineConstant::StaticFloatingShadowSharpening, &row), [baked.sharpening]);
        let row = object_row(family, 0, &world, &unshadowed);
        assert_eq!(floats(family, EngineConstant::FloatingShadowLightDirection, &row), [[0.0, 1.0, 0.0, 0.0]]);
        assert_eq!(floats(family, EngineConstant::FloatingShadowLightIntensity, &row), [[9.0, 8.0, 7.0, 0.0]]);
        let row = view_row(family, 0, &unshadowed);
        assert_eq!(floats(family, EngineConstant::FloatingShadowInverseFrustumTransform, &row), [[0.0; 4]; 3]);
        let stamp = |frame: &ViewFrame| object_row_stamp(family, 0, parts(&world), frame, false);
        assert_ne!(stamp(&lit), stamp(&wider));
        assert_ne!(stamp(&lit), stamp(&unshadowed));
    }
}

/// Every game's lone object is lit without a level, and by the studio's light
/// when that follows the camera.
#[test]
fn an_object_alone_takes_the_studios_light() {
    for (game, family, view) in [
        (GameId::Halo3, ConstantFamily::Halo3, GameView::Halo3(Box::default())),
        (GameId::HaloReach, ConstantFamily::Reach, GameView::Reach(Box::default())),
        (GameId::Halo4, ConstantFamily::Halo4, GameView::Halo4(Box::default())),
    ] {
        let world = world(game, WorldKind::Object, vec![piece(InstanceLighting::None)], PieceLights::default());
        let mut frame = frame(&world, view);
        let at_rest = object_row(family, 0, &world, &frame);
        let stamp = object_row_stamp(family, 0, parts(&world), &frame, false);
        assert_eq!(stamp, object_row_stamp(family, 0, parts(&world), &frame, false), "{game:?}: nothing changed");
        frame.studio_light = Some([-1.0, 0.2, 0.4]);
        assert_ne!(object_row(family, 0, &world, &frame), at_rest, "{game:?}: the light turned");
        assert_ne!(object_row_stamp(family, 0, parts(&world), &frame, false), stamp, "{game:?}: the row is old");
    }
}

#[test]
fn foliage_time_changes_the_view_without_invalidating_resting_object_rows() {
    for (game, family, game_view) in [
        (GameId::Halo3, ConstantFamily::Halo3, GameView::Halo3(Box::default())),
        (GameId::Halo3Odst, ConstantFamily::Halo3, GameView::Halo3(Box::default())),
        (GameId::HaloReach, ConstantFamily::Reach, GameView::Reach(Box::default())),
    ] {
        let world = world(game, WorldKind::Level, vec![piece(InstanceLighting::None)], PieceLights::default());
        let mut frame = frame(&world, game_view);
        let stamp = object_row_stamp(family, 0, parts(&world), &frame, false);
        let row = object_row(family, 0, &world, &frame);
        let timer = EngineConstant::TreeAnimationCoeff;
        assert_eq!(ConstantTable::of(family).row(timer).unwrap().lifetime, BlockLifetime::View);
        for time in [0.0, 1.0, 2.5] {
            frame.time = time;
            frame.clock = f64::from(time);
            use super::material_pass_rules::Gen3Rules;
            let timer_of = if game == GameId::HaloReach { Gen3Rules::REACH.tree_timer } else { Gen3Rules::HALO3.tree_timer };
            let expected = timer_of(time)[0];
            assert_eq!(floats(family, timer, &view_row(family, 0, &frame))[0][0], expected);
            assert_eq!(object_row_stamp(family, 0, parts(&world), &frame, false), stamp, "{game:?}");
            assert_eq!(object_row(family, 0, &world, &frame), row, "{game:?}");
        }
    }
}

/// The stamp follows the view's lights, and not the clock while nothing of the
/// row moves with it.
#[test]
fn a_resting_row_is_kept() {
    let halo4 = world(GameId::Halo4, WorldKind::Level, vec![piece(InstanceLighting::None)], PieceLights::default());
    let at = |time: f32| {
        let frame = ViewFrame { time, clock: f64::from(time), ..frame(&halo4, GameView::Halo4(Box::default())) };
        object_row_stamp(ConstantFamily::Halo4, 0, parts(&halo4), &frame, false)
    };
    assert_eq!(at(1.0), at(2.0));

    let reach = world(GameId::HaloReach, WorldKind::Level, vec![piece(InstanceLighting::None)], PieceLights::default());
    let under = |light: f32| {
        let mut view = ReachView::default();
        view.lights.simple = shared_lights(light);
        object_row_stamp(ConstantFamily::Reach, 0, parts(&reach), &frame(&reach, GameView::Reach(Box::new(view))), false)
    };
    assert_eq!(under(1.0), under(1.0));
    assert_ne!(under(1.0), under(2.0));
}

/// A rigid stage gets the one node its mesh hangs on, a skinned stage the
/// mesh's own order; a slot without a node stays with the object.
#[test]
fn nodes_go_by_the_meshs_order() {
    let transform = scale_translation(1.0, [100.0, 0.0, 0.0]);
    let moved = |x: f32| [[1.0, 0.0, 0.0, x], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];
    let pose: Vec<[f32; 4]> = [1.0, 2.0, 3.0].into_iter().flat_map(moved).collect();
    let places = |rows, nodes: &[u16], pose: &[[f32; 4]]| {
        let mut out = vec![0_u8; 3 * 48];
        write_nodes(rows, nodes, &transform, pose, &mut out);
        out.as_chunks::<48>().0.iter().map(|node| bytemuck::cast::<[u8; 48], [[f32; 4]; 3]>(*node)[0][3]).collect::<Vec<_>>()
    };
    assert_eq!(places(ObjectRows::Rigid, &[2], &pose), [103.0, 0.0, 0.0]);
    assert_eq!(places(ObjectRows::Rigid, &[2], &[]), [100.0, 0.0, 0.0], "no pose");
    assert_eq!(places(ObjectRows::Skinned, &[1, 0], &pose), [102.0, 101.0, 100.0]);
}

/// Parallax 0 keeps the sky on the camera, 1 leaves it in the world, for the
/// drawn row too.
#[test]
fn a_sky_goes_with_the_camera() {
    let placed = scale_translation(1.0, [1.0, 2.0, 3.0]);
    assert_eq!(sky_follow_transform(placed, [0.0; 3], 0.0, [10.0, 20.0, 30.0])[9..], [11.0, 22.0, 33.0]);
    assert_eq!(sky_follow_transform(placed, [0.0; 3], 1.0, [10.0, 20.0, 30.0]), placed);

    let skies = SkyFollow::from([(0, ([0.0; 3], 0.0))]);
    let world = world(GameId::HaloReach, WorldKind::Level, vec![piece(InstanceLighting::None)], PieceLights::new(Vec::new(), Vec::new(), skies));
    let row = object_row(ConstantFamily::Reach, 0, &world, &frame(&world, GameView::Reach(Box::default())));
    let nodes = floats(ConstantFamily::Reach, EngineConstant::Nodes, &row);
    assert_eq!([nodes[0][3], nodes[1][3], nodes[2][3]], [11.0, 22.0, 33.0]);
}

/// A target is named only in a frame that makes it, and the last picture goes
/// before what stands behind.
#[test]
fn a_view_names_the_targets_of_its_frame() {
    let world = world(GameId::Halo3Odst, WorldKind::Level, Vec::new(), PieceLights::default());
    let mut frame = frame(&world, GameView::Halo3(Box::default()));
    let target = |which, frame: &ViewFrame| view_texture(which, frame).and_then(|texture| texture.frame_target());
    assert_eq!(target(ExternTexture::SceneCopy, &frame), None);
    assert_eq!(target(ExternTexture::Depth, &frame), Some(TargetRef::Depth));
    assert_eq!(target(ExternTexture::SoftFadeDepth, &frame), Some(TargetRef::Depth));
    for id in [TargetId::Behind, TargetId::PreviousPicture] {
        frame.stages.targets.push(TargetDesc { id, format: LDR_FORMAT, size: TargetSize::View });
        assert_eq!(target(ExternTexture::SceneCopy, &frame), Some(TargetRef::Frame(id)));
        assert_eq!(target(ExternTexture::SceneColor, &frame), Some(TargetRef::Frame(TargetId::Behind)));
    }
    frame.stages.targets.push(TargetDesc { id: TargetId::SoftFadeDepth, format: LDR_FORMAT, size: TargetSize::View });
    assert_eq!(target(ExternTexture::SoftFadeDepth, &frame), Some(TargetRef::Frame(TargetId::SoftFadeDepth)));
    assert_eq!(target(ExternTexture::Depth, &frame), Some(TargetRef::Depth), "the page's own depth for everybody else");
    assert!(view_texture(ExternTexture::TableCc0236, &frame).is_none(), "a bitmap of the kit");
    for role in [
        ExternTexture::LightmapRefinement,
        ExternTexture::SharpenFalloff,
        ExternTexture::LightmapOverlayMicro,
        ExternTexture::LightmapOverlayMacro,
        ExternTexture::VertexLight,
        ExternTexture::VertexOcclusion,
    ] {
        assert!(view_texture(role, &frame).is_none(), "{role:?} is sourced by the material or its BSP");
    }
}

/// Halo 4: `ps_worldspace_normal_axis`, which a decal that writes normals
/// (Valhalla's cracks, `decals\base_alpha_normal`) reads, carries the
/// camera's axes, the same as the camera-to-world matrix: orthonormal, so
/// `EncodeWorldspaceNormal`'s `normalize(mul(n, axis))` is finite for a ground
/// normal. The control: the zero matrix (Valhalla's black cracks) encodes
/// that normal as NaN.
#[test]
fn valhalla_crack_decal_writes_the_worldspace_normal_axis() {
    let world = world(GameId::Halo4, WorldKind::Level, Vec::new(), PieceLights::default());
    let frame = frame(&world, GameView::Halo4(Box::default()));
    let row = view_row(ConstantFamily::Halo4, 0, &frame);
    let axis = floats(ConstantFamily::Halo4, EngineConstant::WorldspaceNormalAxis, &row);
    let camera = floats(ConstantFamily::Halo4, EngineConstant::CameraToWorld, &row);
    assert_eq!(axis.len(), 3);
    for (at, column) in axis.iter().enumerate() {
        assert_eq!(column[..3], camera[at][..3], "column {at}");
        let length = column[..3].iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((length - 1.0).abs() < 1e-4, "a unit column: {axis:?}");
    }
    // `EncodeWorldspaceNormal`: normalize(mul(n, axis)), then the Lambert
    // rescale.
    let encode = |n: [f32; 3], axis: &[[f32; 4]]| -> [f32; 2] {
        let t: [f32; 3] = std::array::from_fn(|c| n[0] * axis[c][0] + n[1] * axis[c][1] + n[2] * axis[c][2]);
        let length = (t[0] * t[0] + t[1] * t[1] + t[2] * t[2]).sqrt();
        let t = t.map(|v| v / length);
        let rescale = (t[2] * 8.0 + 8.0).max(0.0).sqrt();
        let scale = if rescale > 0.0 { rescale } else { 1.0 };
        [t[0] / scale + 512.0 / 1023.0, t[1] / scale + 512.0 / 1023.0]
    };
    let up = [0.0, 0.0, 1.0];
    assert!(encode(up, &axis).iter().all(|v| v.is_finite()), "the ground's normal encodes");
    assert!(encode(up, &[[0.0; 4]; 3]).iter().all(|v| v.is_nan()), "the control: the zero axis gives NaN");
}

/// A held weapon wears the camouflage of what holds it, as the game sets the
/// factor of every part of the camouflaged element from that element's amount
/// (Halo 3 Sapien 0x14086028D, 0x14085D6ED to 0x14085D736): its own where it
/// has some, else that of the nearest holder up the chain that has some.
#[test]
fn a_held_weapon_wears_the_camouflage_of_its_holder() {
    use blam_sim::objects::object_placement::ObjectIndex;
    // 0 holds 1, which holds 2; 3 holds itself, a loop the walk must leave.
    let amounts = [0.75_f32, 0.0, 0.0, 0.0];
    let parents = [None, Some(ObjectIndex(0)), Some(ObjectIndex(1)), Some(ObjectIndex(3))];
    let amount = |object: ObjectIndex| amounts.get(object.at()).copied();
    let parent = |object: ObjectIndex| parents.get(object.at()).copied().flatten();
    let worn = |own: f32, object: usize| worn_camouflage(own, parents[object], amount, parent, amounts.len());
    assert_eq!(worn(0.0, 1), 0.75, "the weapon takes its holder's");
    assert_eq!(worn(0.0, 2), 0.75, "and a thing on the weapon the holder's too");
    assert_eq!(worn(0.25, 1), 0.25, "its own comes first");
    assert_eq!(worn(0.0, 0), 0.0, "the holder hangs on nothing");
    assert_eq!(worn(0.0, 3), 0.0, "a loop of nothing camouflaged ends");
    assert_eq!(worn_camouflage(0.0, Some(ObjectIndex(9)), amount, parent, 4), 0.0, "an object not there ends the walk");
}
