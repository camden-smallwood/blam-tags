//! What must hold in two levels of the editing kit, Forge Halo and m10: a
//! camera, and what its frame or its picture has to show. Without a kit every
//! test skips; those that draw also skip without a GPU.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_sim::camera::camera_rules::CameraRules;
use blam_sim::camera::flying_camera::FlyingCamera;
use blam_sim::effects::screen_effect::{ScreenEffectDefinition, ScreenLayer};
use blam_sim::render::render_view::View;
use blam_sim::render_methods::render_method_forms::DefaultImage;
use blam_sim::scenario::scenario_lightmap::{BakedLight, instance_light};
use blam_sim::scenario::scenario_lightmap_reach::reach_vertex_light;
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::tag_files::test_kits;
use blam_tags::bitmap::decode::decode_to_rgba8;
use blam_tags::bitmap::{BitmapFormat, P8Palette};
use blam_tags::game::GameId;
use blam_tags::math::RealPoint3d;
use blam_tags_definitions::runtime::TagReference;

use crate::cache::texture_table::TextureTable;
use crate::harness::device::gpu_for;
use crate::harness::world_shot::{Picture, WorldShot};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::render::render_frame_graph::GraphCaps;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_instance::{DrawableTags, pick_kind};
use crate::render::render_layer_filter::Layer;
use crate::render::render_mesh::PartKind;
use crate::render::render_picking::Picked;
use crate::render::render_stages::{DrawStage, StageKind, TargetRef};
use crate::render::render_structure::{InstanceOrigin, starting_camera};
use crate::render::render_world::RenderWorld;
use crate::render::views::render_view_frame::{GameView, OwnerId, ViewFrame, ViewId, ViewInput, ViewState};
use crate::render_methods::gen3_entries::{ALBEDO, LIT, SINGLE_PASS};
use crate::render_methods::render_method_submit::VertexKind;

const FORGE: [u32; 2] = [1476, 946];
const M10: [u32; 2] = [1230, 784];

#[test]
fn m30_rain_uses_separate_ring_and_splash_targets() {
    let Some(mut shot) = WorldShot::level(GameId::HaloReach, r"levels\solo\m30\m30", None) else { return };
    let mut eye = shot.opening_camera();
    eye.pitch = -0.35;
    let mut input = shot.input(eye.view(&CameraRules::REACH, [800, 500]));
    shot.frame(&input);
    shot.advance_to(1.0);
    let rainy = draw(&mut shot, &input);
    let targets = rainy.frame.stages.stages.iter().filter(|stage| stage.id == StageId::Splashes)
        .flat_map(|stage| stage.targets.color.iter().copied()).collect::<Vec<_>>();
    assert_eq!(targets, [TargetRef::Frame(TargetId::Normal), TargetRef::Hdr]);
    let first = |id| rainy.frame.stages.stages.iter().position(|stage| stage.id == id);
    assert!(first(StageId::ShadowMaskClear) < first(StageId::Rain), "the shadows fall by the normals without rings");
    assert!(first(StageId::Rain) < first(StageId::StaticLighting), "the baked light takes the rings");
    input.layers.set(Layer::Weather, false);
    let dry = draw(&mut shot, &input);
    assert!(!dry.frame.stages.stages.iter().any(|stage| matches!(stage.id, StageId::Rain | StageId::Splashes)));
}

/// x, y, z, yaw, pitch.
type Pose = [f32; 5];

fn forge_halo() -> Option<WorldShot> {
    let mut shot = WorldShot::level(GameId::HaloReach, r"levels\multi\forge_halo\forge_halo", None)?;
    shot.advance_to(3.0);
    Some(shot)
}

fn m10(selection: Option<BspSelection>) -> Option<WorldShot> {
    WorldShot::level(GameId::HaloReach, r"levels\solo\m10\m10", selection)
}

#[test]
fn reach_vision_screen_shaders_are_attached_view_effects() {
    let Some(kit) = test_kits::kit(GameId::HaloReach) else { return };
    let tags = kit.tags();
    for (group, path, effects, has_stencil) in [
        (b"weap", r"objects\weapons\rifle\sniper_rifle\sniper_rifle", "screen effects", false),
        (b"bipd", r"objects\characters\spartans\spartans", "unit/screen effects", true),
        (b"bipd", r"objects\characters\elite\elite", "unit/screen effects", true),
    ] {
        let object = tags.tag((group, path)).expect("vision effect owner");
        let block = object.root().elements(effects);
        let reference = block[0].reference("screen effect").expect("attached vision screen effect");
        let effect = tags.runtime::<ScreenEffectDefinition>(reference, &()).expect("vision effect definition");
        let element = &effect.effects[0];
        assert!(element.first_person && element.third_person && element.only_attached_object);
        assert!(!element.unattached, "{path}: a free camera cannot see this effect");
        let shader = element.shader.as_ref().expect("vision shader");
        assert_eq!(shader.layer, ScreenLayer::PreTransparents);
        let tag = tags.tag(&shader.shader).expect("vision shader tag");
        let bindings = tag.root().elements("render_method/parameters");
        let uses = |name, mode| bindings.iter().any(|binding| {
            binding.string_id("parameter name") == name
                && binding.int("bitmap flags") & 0x10 != 0
                && binding.int("bitmap extern RTT mode") == mode
        });
        assert!(uses("normal_map", 7), "{path}");
        assert_eq!(uses("stencil_map", 8), has_stencil, "{path}");
    }
}

fn camera([x, y, z, yaw, pitch]: Pose, size: [u32; 2]) -> View {
    FlyingCamera { position: RealPoint3d { x, y, z }, yaw, pitch, ..FlyingCamera::default() }.view(&CameraRules::REACH, size)
}

fn input(shot: &WorldShot, pose: Pose, size: [u32; 2]) -> ViewInput {
    shot.input(camera(pose, size))
}

fn without(shot: &WorldShot, pose: Pose, size: [u32; 2], layer: Layer) -> ViewInput {
    let mut input = input(shot, pose, size);
    input.layers = input.layers.without(layer);
    input
}

fn slot_of(shot: &WorldShot, bsp: u8, index: u16) -> u32 {
    let origins = &shot.preview.world.assets.origins.instances;
    let at = origins.iter().position(|origin| *origin == InstanceOrigin::Instance { bsp, index });
    at.unwrap_or_else(|| panic!("instance {index} of BSP {bsp} is placed")) as u32
}

/// The draw stages `id`, in the order they run.
fn draws(frame: &ViewFrame, id: StageId) -> Vec<&DrawStage> {
    let stages = frame.stages.stages.iter().filter(|stage| stage.id == id);
    stages.filter_map(|stage| if let StageKind::Draw(draw) = &stage.kind { Some(draw) } else { None }).collect()
}

/// Slots that the frame lights in one pass because they are far away.
fn far(frame: &ViewFrame) -> HashSet<u32> {
    let stages = frame.stages.stages.iter().filter(|stage| stage.id == StageId::SinglePassFar);
    let sets = stages.filter_map(|stage| stage.view.as_ref()?.visible.as_ref());
    sets.flat_map(|visible| visible.instances.iter().map(|(slot, _)| *slot)).collect()
}

/// The parts of `slot` that a stage of `id` takes; `None`: all.
fn parts_in(frame: &ViewFrame, id: StageId, slot: u32) -> Option<Arc<[u16]>> {
    draws(frame, id).into_iter().find_map(|draw| {
        let parts = &draw.parts.as_ref()?.0;
        parts.binary_search_by_key(&slot, |(slot, _)| *slot).ok().map(|at| parts[at].1.clone())
    })
}

fn visible_fade(frame: &ViewFrame, slot: u32) -> Option<f32> {
    frame.visible.set.instances.iter().find(|(seen, _)| *seen == slot).map(|(_, fade)| *fade)
}

fn draw(shot: &mut WorldShot, input: &ViewInput) -> Picture {
    let picture = shot.draw(input);
    assert!(picture.stats.errors.is_empty(), "{:?}", picture.stats);
    picture
}

/// Red, green, blue of the box `[x0, y0, x1, y1]`, whose rows count from the
/// top; a picture stores its lowest row first.
fn pixels(picture: &Picture, [x0, y0, x1, y1]: [usize; 4]) -> Vec<[u8; 3]> {
    let [width, height] = picture.size.map(|side| side as usize);
    let texels = picture.ldr.as_chunks::<4>().0;
    (y0..y1).flat_map(|y| &texels[(height - 1 - y) * width..][x0..x1]).map(|&[r, g, b, _]| [r, g, b]).collect()
}

fn whole(picture: &Picture) -> [usize; 4] {
    [0, 0, picture.size[0] as usize, picture.size[1] as usize]
}

/// Pixels whose three colors differ by more than `limit` together.
fn changed(a: &Picture, b: &Picture, limit: u32) -> usize {
    let area = whole(a);
    let differ = |(a, b): &([u8; 3], [u8; 3])| (0..3).map(|c| u32::from(a[c].abs_diff(b[c]))).sum::<u32>() > limit;
    pixels(a, area).into_iter().zip(pixels(b, area)).filter(differ).count()
}

fn brightness(texel: [u8; 3]) -> u32 {
    texel.into_iter().map(u32::from).sum()
}

fn mean_brightness(texels: &[[u8; 3]]) -> f32 {
    texels.iter().copied().map(brightness).sum::<u32>() as f32 / texels.len().max(1) as f32
}

// ---------------------------------------------------------------------------
// Forge Halo

/// The sheets of the lower falls are blended parts of two instances. The camera
/// goes from one cluster into the next between the two heights.
#[test]
fn the_falls_draw_from_both_clusters() {
    let Some(mut shot) = forge_halo() else { return };
    let sheets = [slot_of(&shot, 0, 0), slot_of(&shot, 0, 1178)];
    let mut clusters = Vec::new();
    let mut covered = Vec::new();
    for z in [23.66, 19.66] {
        let pose = [-1.2, 53.56, z, 1.62, -0.15];
        let shown = input(&shot, pose, FORGE);
        let frame = shot.frame(&shown);
        assert!(sheets.iter().any(|sheet| visible_fade(&frame, *sheet).is_some()), "no sheet is seen from height {z}");
        clusters.push(frame.visible.start);
        let bare = without(&shot, pose, FORGE, Layer::Instances);
        let (with, bare) = (draw(&mut shot, &shown), draw(&mut shot, &bare));
        covered.push(changed(&with, &bare, 24));
    }
    assert_ne!(clusters[0], clusters[1], "the two heights are in two clusters");
    assert!(covered[0] > 2000 && covered[1] * 2 > covered[0], "{covered:?} pixels");
}

/// An effect belongs to where it started, not to what the portals show: the
/// spray of the right falls stays while the camera turns.
#[test]
fn the_spray_stays_as_the_camera_turns() {
    let Some(mut shot) = forge_halo() else { return };
    for (yaw, pitch) in [(1.66, -0.30), (1.66, -0.15), (1.60, -0.25)] {
        let pose = [32.23, 69.79, 24.98, yaw, pitch];
        let (shown, bare) = (input(&shot, pose, FORGE), without(&shot, pose, FORGE, Layer::Particles));
        let (with, bare) = (draw(&mut shot, &shown), draw(&mut shot, &bare));
        let spray = changed(&with, &bare, 24);
        assert!(spray > 100, "yaw {yaw} pitch {pitch}: {spray} pixels");
    }
}

/// An effect part is kept by the camera cluster's stored PVS row, not by the
/// portals (Sapien `effect_update` 0x1405C49D0): the falls' particles seen
/// from the upper camera stay from the lower one in another cluster, whose
/// walk reaches less of the falls.
#[test]
fn the_falls_effects_draw_from_both_clusters() {
    let Some(mut shot) = forge_halo() else { return };
    let mut covered = Vec::new();
    for z in [23.66, 19.66] {
        let pose = [-1.2, 53.56, z, 1.62, -0.15];
        let shown = input(&shot, pose, FORGE);
        let frame = shot.frame(&shown);
        let start = frame.visible.start.expect("the camera is in a cluster");
        let row = frame.game.reach().and_then(|view| view.effect_pvs.clone()).expect("forge_halo stores its PVS");
        assert!(row.contains(&start), "height {z}: the row is not cluster {start:?}'s");
        let bare = without(&shot, pose, FORGE, Layer::Particles);
        let (with, bare) = (draw(&mut shot, &shown), draw(&mut shot, &bare));
        covered.push(changed(&with, &bare, 24));
    }
    assert!(covered[0] > 100 && covered[1] * 2 > covered[0], "{covered:?} pixels");
}

const PINES: Pose = [-86.34, -158.74, 32.47, 1.62, -0.22];

/// Instances with a foliage part whose sphere holds the camera of [`PINES`].
fn near_pines(shot: &WorldShot) -> Vec<u32> {
    let world = &shot.preview.world;
    let eye = [PINES[0], PINES[1], PINES[2]];
    let foliage = |slot: u32| {
        let mesh = &world.assets.meshes[world.instances.get(slot).mesh.0 as usize].desc;
        mesh.parts.iter().any(|part| world.assets.materials[part.material.0 as usize].passes.pass(SINGLE_PASS, VertexKind::Rigid).is_some())
    };
    let holds = |slot: u32| {
        let sphere = world.instances.sphere(slot);
        let squared: f32 = (0..3).map(|axis| (sphere.center[axis] - eye[axis]).powi(2)).sum();
        sphere.radius < 15.0 && squared < sphere.radius * sphere.radius
    };
    let instances = world.instances.iter().filter(|(_, row)| row.tags.intersects(DrawableTags::INSTANCE));
    instances.map(|(slot, _)| slot).filter(|&slot| holds(slot) && foliage(slot)).collect()
}

/// Far instances are lit in one pass, and what has that pass is then in neither
/// of the two; near ones keep both.
#[test]
fn far_instances_take_one_pass_and_near_ones_two() {
    let Some(mut shot) = forge_halo() else { return };
    let near = near_pines(&shot);
    assert!(!near.is_empty(), "a pine holds the camera");
    let input = input(&shot, PINES, FORGE);
    let frame = shot.frame(&input);
    let far = far(&frame);
    assert!(!far.is_empty());
    for slot in &near {
        assert!(!far.contains(slot), "pine {slot} holds the camera");
    }
    for &slot in &far {
        let single = parts_in(&frame, StageId::SinglePassFar, slot).expect("a far instance names its parts");
        for id in [StageId::Albedo, StageId::StaticLighting] {
            let two = parts_in(&frame, id, slot).expect("a far instance keeps only some parts");
            assert!(single.iter().all(|part| !two.contains(part)), "instance {slot}: {single:?} and {two:?} in {id:?}");
        }
    }
}

/// The order of `render_static_lighting` (Sapien `0x140B74900`).
#[test]
fn the_baked_light_goes_from_the_objects_to_the_sky() {
    let Some(mut shot) = forge_halo() else { return };
    let frame = shot.frame(&input(&shot, PINES, FORGE));
    let order: Vec<_> = draws(&frame, StageId::StaticLighting).into_iter().filter(|draw| draw.entry == LIT).map(|draw| draw.select.tags).collect();
    assert_eq!(order, [DrawableTags::OBJECT, DrawableTags::STRUCTURE.union(DrawableTags::INSTANCE), DrawableTags::SKY]);
    let albedo = draws(&frame, StageId::Albedo);
    assert!(albedo[0].select.tags.intersects(DrawableTags::STRUCTURE), "the albedo starts with the structure");
}

/// Whatever the distance, every opaque part is lit exactly once.
#[test]
fn no_opaque_part_is_lost_between_the_passes() {
    let Some(mut shot) = forge_halo() else { return };
    for quarter in 0..4 {
        let pose = [-64.96, -138.86, 30.05, quarter as f32 * std::f32::consts::FRAC_PI_2, -0.2];
        let input = input(&shot, pose, FORGE);
        let frame = shot.frame(&input);
        let far = far(&frame);
        let world = &shot.preview.world;
        for &(slot, _) in &frame.visible.set.instances {
            let row = world.instances.get(slot);
            if !row.tags.intersects(DrawableTags::INSTANCE) {
                continue;
            }
            for (number, part) in (0u16..).zip(&world.assets.meshes[row.mesh.0 as usize].desc.parts) {
                let has = |entry| world.assets.materials[part.material.0 as usize].passes.pass(entry, VertexKind::Rigid).is_some();
                if part.kind != PartKind::Opaque || !has(ALBEDO) {
                    continue;
                }
                let one = far.contains(&slot) && parts_in(&frame, StageId::SinglePassFar, slot).is_some_and(|parts| parts.contains(&number));
                let two = parts_in(&frame, StageId::Albedo, slot).is_none_or(|parts| parts.contains(&number));
                assert!(one != two, "part {number} of instance {slot}: one pass {one}, two {two}");
            }
        }
    }
}

/// Foliage is lit in the pass that draws it and never again: a second, lit pass
/// over the whole of a near card, mostly holes, darkens the pines behind it.
#[test]
fn a_near_card_leaves_the_far_pines_lit() {
    let Some(shot) = forge_halo() else { return };
    let world = &shot.preview.world;
    let near = near_pines(&shot);
    assert!(!near.is_empty(), "a pine holds the camera");
    for slot in near {
        let mesh = &world.assets.meshes[world.instances.get(slot).mesh.0 as usize].desc;
        for part in &mesh.parts {
            let has = |entry| world.assets.materials[part.material.0 as usize].passes.pass(entry, VertexKind::Rigid).is_some();
            assert!(!has(SINGLE_PASS) || !has(ALBEDO) && !has(LIT), "a card of {slot} is lit twice");
        }
    }
}

/// The baked light of a pine's vertices: the front of the needles and their
/// back do not get the same.
#[test]
fn pines_have_a_lit_and_a_dark_side() {
    let Some(shot) = forge_halo() else { return };
    let level = shot.preview.level.as_deref().expect("a level");
    let bsp = level.level.bsp(0).expect("BSP 0");
    let lightmap = bsp.lightmap.as_deref().expect("BSP 0 has a lightmap");
    let light = reach_vertex_light(lightmap).expect("light by vertex");
    for instance in [1342, 1339] {
        assert!(matches!(instance_light(Some(lightmap), instance), BakedLight::PerVertex { .. }), "pine {instance} has light of its own");
    }
    // Six bytes a vertex; bits 7 and 8 of the first four say how much of the sun
    // reaches it.
    let probes = light.data.bytes().as_chunks::<6>().0;
    let sun = |level: u32| probes.iter().filter(|probe| u32::from_le_bytes([probe[0], probe[1], probe[2], probe[3]]) >> 7 & 3 == level).count();
    assert!(sun(0) > 0 && sun(3) > 0, "in the shadow {}, in the sun {}", sun(0), sun(3));
}

/// Static lighting draws the instances of a cluster in the order in which the
/// walk collects them, and that cluster's own surfaces after them: where cut-out
/// cards overlap, the last one lit wins.
#[test]
fn instances_draw_before_the_cluster_that_collected_them() {
    let Some(mut shot) = forge_halo() else { return };
    let input = input(&shot, [-87.54, -161.34, 36.53, 0.70, -0.30], FORGE);
    let frame = shot.frame(&input);
    let at = |(bsp, cluster)| ClusterReference { bsp, cluster };
    assert_eq!(frame.visible.start, Some(at((0, 4))), "the camera's cluster");
    assert_eq!(frame.visible.clusters, [(1, 0), (0, 1), (0, 3), (0, 2), (0, 0), (0, 7), (0, 6), (0, 4)].map(at), "the order of the walk");

    let world = &shot.preview.world;
    let place: HashMap<u32, usize> = frame.visible.set.instances.iter().enumerate().map(|(at, (slot, _))| (*slot, at)).collect();
    let origins = &world.assets.origins.instances;
    let cluster_at = |cluster: &ClusterReference| {
        let origin = InstanceOrigin::Cluster { bsp: cluster.bsp, cluster: cluster.cluster };
        origins.iter().position(|seen| *seen == origin).and_then(|slot| place.get(&(slot as u32)))
    };
    let clusters: Vec<usize> = frame.visible.clusters.iter().filter_map(cluster_at).copied().collect();
    assert!(clusters.is_sorted(), "the clusters keep the walk's order: {clusters:?}");
    let last = clusters.last().copied().expect("a cluster is seen");
    let instances = place.iter().filter(|(slot, _)| matches!(origins.get(**slot as usize), Some(InstanceOrigin::Instance { .. })));
    let after = instances.filter(|(_, at)| **at > last).count();
    assert_eq!(after, 0, "every instance belongs to a cluster of the walk");
}

/// The visibility that the bake stores beside the light: the floor under the
/// arch lies in the shadow, the sand in the sun.
#[test]
fn a_shadowed_floor_is_darker_than_sunlit_sand() {
    let Some(mut shot) = forge_halo() else { return };
    let input = input(&shot, [17.69, 18.07, 9.38, 3.627, -0.056], FORGE);
    let picture = draw(&mut shot, &input);
    let floor = mean_brightness(&pixels(&picture, [300, 560, 440, 610]));
    let sand = mean_brightness(&pixels(&picture, [600, 820, 1400, 920]));
    assert!(sand > 150.0 && floor < 0.6 * sand, "floor {floor:.1}, sand {sand:.1}");
}

/// The direction map is stored as `dxn_mono_alpha` and made as BC5 (MCC): its
/// second channel is the visibility. Read as the format's name says, it would
/// repeat the first.
#[test]
fn the_direction_map_keeps_its_visibility() {
    let Some(shot) = forge_halo() else { return };
    let level = shot.preview.level.as_deref().expect("a level");
    let lightmap = level.level.bsp(0).and_then(|bsp| bsp.lightmap.clone()).expect("BSP 0 has a lightmap");
    let Some(kit) = test_kits::kit(GameId::HaloReach) else { return };
    let tags = kit.tags();
    let textures = TextureTable::new(kit);
    let mut seen = false;
    for key in lightmap.headers.bitmaps.iter().flatten() {
        let reference = TagReference { group: Some(key.group), path: key.name.as_str().to_owned() };
        let texture = textures.bitmap(&tags, Some(&reference), DefaultImage::White, TextureKind::D2, SamplerState::wrap());
        let levels = texture.source.load().unwrap_or_else(|fault| panic!("{}: {fault:?}", reference.path));
        if levels.format != wgpu::TextureFormat::Bc5RgUnorm {
            continue;
        }
        seen = true;
        let size = BitmapFormat::Dxn.level_bytes(levels.width, levels.height) as usize;
        let texels = decode_to_rgba8(BitmapFormat::Dxn, levels.width, levels.height, &levels.bytes[..size], P8Palette::Halo2).expect("BC5 decodes");
        let texels = texels.as_chunks::<4>().0;
        let share = |holds: &dyn Fn(&[u8; 4]) -> bool| texels.iter().filter(|texel| holds(texel)).count() as f32 / texels.len() as f32;
        let (shadow, sun, own) = (share(&|t| t[1] < 26), share(&|t| t[1] > 230), share(&|t| t[0] != t[1]));
        assert!(shadow > 0.01 && sun > 0.01 && own > 0.5, "{}: shadow {shadow}, sun {sun}, differs {own}", reference.path);
    }
    assert!(seen, "a page of the lightmap is the direction map");
}

/// The far mountain's trees, blended cards of the structure, take the air's fog.
/// Most of the sky's clouds say `don't fog me` and keep their colors.
#[test]
fn blended_parts_take_the_fog() {
    let Some(mut shot) = forge_halo() else { return };
    let pose = [-140.58, -196.87, 37.51, 0.95, 0.2];
    let fogged = without(&shot, pose, FORGE, Layer::Particles);
    let foggy = draw(&mut shot, &fogged);
    // Disable only the material fog switch after exposure and screen fog
    // have been prepared. Hiding the whole fog layer also changes the
    // opaque background visible through clouds marked "don't fog me".
    let bare = shot.draw_changed(&fogged, |frame| {
        let GameView::Reach(reach) = &mut frame.game else { panic!("expected Reach") };
        assert!(reach.fog.fog.enabled);
        reach.fog.fog.enabled = false;
    });
    assert!(bare.stats.errors.is_empty(), "{:?}", bare.stats);
    assert!(!draws(&bare.frame, StageId::ScreenFog).is_empty());
    let area = whole(&bare);
    let dark: Vec<_> = pixels(&foggy, area)
        .into_iter()
        .zip(pixels(&bare, area))
        .filter(|(fog, bare)| brightness(*bare) < 400 && brightness(*fog).abs_diff(brightness(*bare)) > 24)
        .collect();
    let brighter = dark.iter().filter(|(fog, bare)| brightness(*fog) > brightness(*bare)).count();
    assert!(dark.len() > 150 && brighter * 10 > dark.len() * 8, "{brighter} of {} dark pixels are brighter in the fog", dark.len());
    // The upper quarter is sky and clouds.
    let sky = [0, 0, area[2], area[3] / 4];
    let kept = pixels(&foggy, sky).into_iter().zip(pixels(&bare, sky)).filter(|(fog, bare)| brightness(*fog).abs_diff(brightness(*bare)) <= 24).count();
    assert!(kept * 2 > area[2] * (area[3] / 4), "{kept} pixels of the sky keep their color");
}

/// A still camera at a still time.
#[test]
fn the_same_view_draws_the_same_picture() {
    let Some(mut shot) = forge_halo() else { return };
    let input = input(&shot, [-86.94, -160.49, 37.05, 1.62, -0.25], FORGE);
    let first = draw(&mut shot, &input);
    let again = draw(&mut shot, &input);
    assert_eq!(changed(&first, &again, 0), 0);
}

/// The meter opens in the cave, within its two stops, and stays at the lowest
/// value over the bright lake.
#[test]
fn the_exposure_settles_in_the_cave() {
    let size = [1124, 534];
    for (pose, stops) in [([-0.96, -7.37, 6.95, 4.08, -0.13], 0.5..2.0), ([22.18, 72.50, 39.54, -1.0488, -0.167], -0.001..0.001)] {
        let Some(mut shot) = forge_halo() else { return };
        let input = input(&shot, pose, size);
        let picture = draw(&mut shot, &input);
        let exposure = picture.frame.exposure;
        assert!(exposure.settled && stops.contains(&exposure.stops), "{exposure:?}");
    }
}

// ---------------------------------------------------------------------------
// m10

#[test]
fn kiva_trim_keeps_its_bias_through_the_structure_load() {
    let Some(shot) = m10(Some(BspSelection::ZoneSet(5))) else { return };
    let wall = slot_of(&shot, 4, 3536);
    let world = &shot.preview.world;
    let mesh = &world.assets.meshes[world.instances.get(wall).mesh.0 as usize].desc;
    let bias = |part: usize, entry| {
        let material = &world.assets.materials[mesh.parts[part].material.0 as usize];
        material.passes.pass(entry, VertexKind::Rigid).expect("wall surface pass").state.bias.state().constant
    };
    for entry in [ALBEDO, LIT] {
        assert_eq!(bias(0, entry), 0, "siding: {entry:?}");
        assert!(bias(1, entry) > 0, "trim must win near ties: {entry:?}");
    }
}

/// The falls' spray is in front of the sky's clouds: they sort in a list of
/// their own, before everything else.
#[test]
fn spray_draws_over_the_sky() {
    for pose in [[213.89, 113.36, 2.40, 1.8091, 0.6802], [209.03, 126.45, 15.74, 1.9317, 0.6648]] {
        // Particle creation depends on the eye at each simulation step.
        let Some(mut shot) = m10(None) else { return };
        let (shown, bare) = (input(&shot, pose, FORGE), without(&shot, pose, FORGE, Layer::Particles));
        shot.frame(&shown);
        shot.advance_to(3.0);
        let frame = shot.frame(&shown);
        let ids: Vec<_> = frame.stages.stages.iter().map(|stage| stage.id).collect();
        let place = |id| ids.iter().position(|seen| *seen == id);
        assert!(place(StageId::SkyTransparents) < place(StageId::Transparents) && place(StageId::SkyTransparents).is_some());
        let sky = draws(&frame, StageId::SkyTransparents);
        assert!(sky.iter().all(|draw| draw.select.tags == DrawableTags::SKY));
        let (with, bare) = (draw(&mut shot, &shown), draw(&mut shot, &bare));
        // The upper half is where the falls stand against the sky.
        let upper = [0, 0, FORGE[0] as usize, FORGE[1] as usize / 2];
        let spray = pixels(&with, upper).into_iter().zip(pixels(&bare, upper)).filter(|(a, b)| brightness(*a).abs_diff(brightness(*b)) > 24).count();
        assert!(spray > 100, "{pose:?}: {spray} pixels of spray");
        // The lip can fall below the midpoint. Check the entire silhouette
        // against the distant sky separately from spray over nearby rocks.
        let [z0, z1, w0, w1] = shown.view.depth_to_distance();
        let mut over_sky = 0;
        let mut over_rock = 0;
        for ((a, b), &depth) in with.ldr.as_chunks::<4>().0.iter().zip(bare.ldr.as_chunks::<4>().0).zip(&bare.depth) {
            let value = |p: &[u8; 4]| u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2]);
            if value(a).abs_diff(value(b)) <= 24 { continue; }
            let distance = (z0 + z1 * depth) / (w0 + w1 * depth);
            over_sky += usize::from(distance > 2000.0);
            over_rock += usize::from(distance < 50.0);
        }
        assert!(over_sky > 1000 && over_rock > 1000, "{pose:?}: {over_sky} over sky, {over_rock} over rock");
    }
}

/// A decal goes into the albedo, so what lies under one that shows keeps its two
/// passes at any distance, and the baked light falls on both. Without the decals
/// it is lit in one.
#[test]
fn a_wall_under_a_decal_keeps_its_baked_light() {
    let Some(mut shot) = m10(None) else { return };
    for (pose, area, bsp, index) in [
        ([75.31, 69.71, 3.26, -1.39, -0.414], [560, 400, 605, 447], 1, 4344),
        ([150.80, 60.52, 0.39, -0.70, 0.045], [410, 532, 810, 570], 2, 2001),
    ] {
        let under = slot_of(&shot, bsp, index);
        let (shown, bare) = (input(&shot, pose, M10), without(&shot, pose, M10, Layer::Decals));
        let set = far(&shot.frame(&shown));
        assert!(!set.contains(&under) && !set.is_empty(), "{pose:?}");
        assert!(far(&shot.frame(&bare)).contains(&under), "{pose:?}: far without its decal");
        let (lit, bare) = (draw(&mut shot, &shown), draw(&mut shot, &bare));
        let texels = pixels(&lit, area);
        assert!(texels.iter().all(|texel| texel[0] < u8::MAX), "{pose:?}: a decal without light burns out");
        assert!(texels != pixels(&bare, area), "{pose:?}: the decal shows");
    }
}

/// A stump a step away from the distance at which it changes from one pass to
/// two: it is there whole on both sides, and its look hardly changes.
#[test]
fn a_stump_changes_its_passes_whole() {
    let Some(mut shot) = m10(None) else { return };
    let stump = slot_of(&shot, 2, 4514);
    let mut pictures = Vec::new();
    for (pose, is_far) in [([184.25, 80.71, -0.63, 1.098, 0.061], true), ([184.88, 81.87, -0.51, 1.098, 0.061], false)] {
        let input = input(&shot, pose, M10);
        let frame = shot.frame(&input);
        assert_eq!(visible_fade(&frame, stump), Some(1.0));
        assert_eq!(far(&frame).contains(&stump), is_far, "{pose:?}");
        if !is_far {
            assert_eq!(parts_in(&frame, StageId::Albedo, stump), None, "near, every part takes two passes");
        }
        let picture = draw(&mut shot, &input);
        assert_eq!(picture.stats.draws_waiting, 0);
        pictures.push(mean_brightness(&pixels(&picture, whole(&picture))));
    }
    assert!((pictures[0] - pictures[1]).abs() < 0.1 * pictures[0], "{pictures:?}");
}

/// A scorch mark on the bridge fades with the distance of its own tag, and the
/// river under it writes color and depth.
#[test]
fn a_scorch_mark_fades_with_distance() {
    let Some(mut shot) = m10(Some(BspSelection::ZoneSet(5))) else { return };
    let mark = |shot: &WorldShot| -> Vec<u32> {
        let decals = shot.preview.world.instances.iter().filter(|(_, row)| row.layer == Layer::Decals);
        decals.filter(|(_, row)| row.pick.decode() == Picked::Other(pick_kind::DECAL, 67)).map(|(slot, _)| slot).collect()
    };
    let marks = mark(&shot);
    assert!(!marks.is_empty(), "the mark is placed");
    for (pose, expected) in [
        ([334.00, 158.79, -17.39, -0.294, -0.237], 0.0),
        ([334.59, 158.61, -17.53, -0.294, -0.237], 0.061),
        ([336.60, 158.00, -17.99, -0.294, -0.237], 0.490),
        ([344.97, 155.24, -18.86, -0.294, -0.465], 1.0),
    ] {
        let input = input(&shot, pose, M10);
        let frame = shot.frame(&input);
        let fade = marks.iter().filter_map(|slot| visible_fade(&frame, *slot)).fold(0.0, f32::max);
        assert!((fade - expected).abs() < 0.002, "{pose:?}: {fade} instead of {expected}");
    }
    for pose in [[476.73, 207.90, -28.19, 1.16, -0.606], [519.68, 181.44, -30.17, 2.38, -0.492], [514.88, 187.00, -37.19, 2.38, -0.134]] {
        let (shown, dry) = (input(&shot, pose, M10), without(&shot, pose, M10, Layer::Water));
        let (wet, dry) = (draw(&mut shot, &shown), draw(&mut shot, &dry));
        // Depth is reversed: nearer is larger.
        let nearer = wet.depth.iter().zip(&dry.depth).filter(|(water, ground)| water > ground).count();
        let colored = changed(&wet, &dry, 24);
        assert!(nearer > 20_000 && colored > 20_000, "{pose:?}: {nearer} nearer, {colored} colored");
    }
}

/// What the draw stages of a frame bind: stage, entry and material.
fn bound(world: &RenderWorld, frame: &ViewFrame) -> HashSet<(StageId, &'static str, u32)> {
    let mut out = HashSet::new();
    for stage in &frame.stages.stages {
        let StageKind::Draw(draw) = &stage.kind else { continue };
        let own = stage.view.as_ref().and_then(|view| view.visible.as_ref());
        for &(slot, _) in &own.unwrap_or(&frame.visible.set).instances {
            let row = world.instances.get(slot);
            if !row.tags.intersects(draw.select.tags) {
                continue;
            }
            let chosen = draw.parts.as_ref().and_then(|parts| {
                let at = parts.0.binary_search_by_key(&slot, |(slot, _)| *slot).ok()?;
                Some(&parts.0[at].1)
            });
            for (number, part) in (0u16..).zip(&world.assets.meshes[row.mesh.0 as usize].desc.parts) {
                let material = &world.assets.materials[part.material.0 as usize];
                let kind = if row.tags.intersects(DrawableTags::OBJECT) { VertexKind::Skinned } else { VertexKind::Rigid };
                if chosen.is_none_or(|chosen| chosen.contains(&number)) && material.passes.pass(draw.entry, kind).is_some() {
                    out.insert((stage.id, draw.entry.0, part.material.0));
                }
            }
        }
    }
    out
}

/// The warm frame draws everything the level can: a turn on the spot asks for no
/// shader and no picture that the first shown frame did not wait for.
#[test]
fn the_first_turn_needs_nothing_new() {
    let Some(mut shot) = m10(None) else { return };
    let Some(gpu) = gpu_for("the first turn in m10") else { return };
    let start = shot.preview.level.as_ref().and_then(|level| level.start).expect("m10 has a player start");
    let mut camera = starting_camera(Some(&start), &shot.preview.world.assets.bounds);
    camera.pitch = -0.22;

    let world = &shot.preview.world;
    let mut state = ViewState::new(ViewId(1), OwnerId(1), world);
    let caps = GraphCaps::of(gpu, wgpu::TextureFormat::Rg11b10Ufloat, M10);
    let warm = world.warm_frame(&mut state, &shot.input(camera.view(&CameraRules::REACH, M10)), &caps).expect("a warm frame");
    let ready = bound(world, &warm.frame);

    let yaw = camera.yaw;
    for step in 0..24 {
        camera.yaw = yaw + std::f32::consts::TAU * step as f32 / 24.0;
        let input = shot.input(camera.view(&CameraRules::REACH, M10));
        let frame = shot.frame(&input);
        let used = bound(&shot.preview.world, &frame);
        assert!(!used.is_empty());
        let missing: Vec<_> = used.difference(&ready).collect();
        assert!(missing.is_empty(), "step {step}: {missing:?}");
    }
}
