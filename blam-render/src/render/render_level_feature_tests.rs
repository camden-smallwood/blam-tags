//! Kit gates of single features on whole levels: each feature is found where
//! the level places it, and the frame without it shows what it adds.

use std::collections::HashSet;
use std::sync::Arc;

use blam_sim::camera::flying_camera::FlyingCamera;
use blam_sim::game::game_rules::GameRules;
use blam_sim::render::render_view::View;
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_sim::structures::cluster_partitions::engine_point;
use blam_tags::game::GameId;
use blam_tags::math::real_math::Aabb;

use super::{RIVERWORLD, draw, opening_input, view_at};
use crate::harness::gates::compare;
use crate::harness::world_shot::{Picture, WorldShot};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_instance::{DrawableTags, InstanceLighting};
use crate::render::render_layer_filter::Layer;
use crate::render::render_light_cones_halo4::LIGHT_CONE_PICK_KIND;
use crate::render::render_picking::Picked;
use crate::render::render_stages::{OverrideValue, StageKind, StageView};
use crate::render::render_structure::aim_at_bounds;
use crate::render::render_visibility::VisibleSet;
use crate::render::render_world::LevelAssets;
use crate::render::views::render_view_frame::{ViewFrame, ViewInput};

const VALHALLA: &str = r"levels\multi\z11_valhalla\z11_valhalla";

/// Pixels that differ at all.
fn changed(a: &Picture, b: &Picture) -> usize {
    compare(&a.ldr, &b.ldr, 0.0).differing
}

fn colors(picture: &Picture) -> usize {
    picture.ldr.as_chunks::<4>().0.iter().map(|p| [p[0], p[1], p[2]]).collect::<HashSet<_>>().len()
}

/// The world bounds of the instance in `slot`.
fn bounds_of(shot: &WorldShot, slot: u32) -> Aabb {
    let world = &shot.preview.world;
    let instance = world.instances.get(slot);
    world.assets.meshes[instance.mesh.0 as usize].desc.bounds.transformed(&instance.transform)
}

/// Leaves the slots `out` names out of the frame's visible set and out of
/// every stage that has a view of its own.
fn leave_out(frame: &mut ViewFrame, out: &dyn Fn(u32) -> bool) {
    let keep = |set: &VisibleSet| {
        VisibleSet::new(
            set.instances.iter().copied().filter(|&(slot, _)| !out(slot)).collect(),
            set.parts.iter().filter(|(slot, _)| !out(*slot)).cloned().collect(),
        )
    };
    let level = Arc::make_mut(&mut frame.visible);
    level.set = keep(&level.set);
    for stage in &mut frame.stages.stages {
        if let Some(view) = stage.view.as_mut() {
            let view = Arc::make_mut(view);
            if let Some(set) = view.visible.take() {
                view.visible = Some(keep(&set));
            }
        }
    }
}

fn has_stage(frame: &ViewFrame, id: StageId) -> bool {
    frame.stages.stages.iter().any(|stage| stage.id == id)
}

/// The selection of the zone set whose name holds `wanted`; `None` when the
/// kit or the adapter is missing.
fn zone_set_named(game: GameId, scenario: &str, wanted: &str) -> Option<BspSelection> {
    let shot = WorldShot::level(game, scenario, None)?;
    let level = shot.preview.level.as_ref().expect("a level's load has its level");
    let index = level.level.scenario.zone_sets.iter().position(|set| set.name.contains(wanted))
        .unwrap_or_else(|| panic!("{scenario}: no zone set named {wanted}"));
    Some(BspSelection::ZoneSet(index as u16))
}

/// The opening view of a level with every cluster drawn: a picture of many
/// colors that a camera moved forward and turned a little changes.
fn level_draws(game: GameId, scenario: &str, selection: Option<BspSelection>) -> Option<(WorldShot, ViewInput, Picture)> {
    const SIZE: [u32; 2] = [640, 360];
    let mut shot = WorldShot::level(game, scenario, selection)?;
    let rules = GameRules::of(Some(game)).camera;
    let camera = shot.opening_camera();
    let mut input = shot.input(camera.view(rules, SIZE));
    input.all_clusters = true;
    let picture = draw(&mut shot, &input, scenario);
    assert!(picture.stats.draws > 0, "{scenario}: nothing drew");
    let many = colors(&picture);
    assert!(many >= 32, "{scenario}: a flat picture ({many} colors)");
    let [x, y, z] = camera.forward();
    let at = camera.position;
    let moved = FlyingCamera {
        yaw: camera.yaw + 0.35,
        position: engine_point([at.x + x * camera.speed, at.y + y * camera.speed, at.z + z * camera.speed]),
        ..camera
    };
    let mut moved_input = shot.input(moved.view(rules, SIZE));
    moved_input.all_clusters = true;
    let moved = draw(&mut shot, &moved_input, scenario);
    let differing = changed(&picture, &moved);
    assert!(differing > (SIZE[0] * SIZE[1] / 100) as usize, "{scenario}: the moved camera changed only {differing} pixels");
    Some((shot, input, picture))
}

#[test]
fn voi_intro_level_draws() {
    let (game, scenario) = (GameId::Halo3, r"levels\solo\040_voi\040_voi");
    let Some(selection) = zone_set_named(game, scenario, "intro") else { return };
    let _ = level_draws(game, scenario, Some(selection));
}

#[test]
fn a10_bsp0_level_draws() {
    let _ = level_draws(GameId::HaloCe, r"levels\a10\a10", Some(BspSelection::SingleBsp(0)));
}

#[test]
fn high_charity_bsp0_level_draws() {
    let _ = level_draws(GameId::Halo2, r"scenarios\solo\07a_highcharity\07a_highcharity", Some(BspSelection::SingleBsp(0)));
}

/// A Halo 2 level draws its structure lit by its per-pixel lightmap, with its
/// objects placed; the structure fills a good part of the view. The view is
/// the start's position looking along whichever of its four headings sees the
/// most structure: a start may face a wall up close (07a's opening heading
/// faces a dark wall a few units away, the structure is to its side).
fn halo2_lightmapped_structure(scenario: &str) {
    let Some((mut shot, _, _)) = level_draws(GameId::Halo2, scenario, None) else { return };
    let world = &shot.preview.world;
    assert!(
        world.instances.iter().any(|(_, instance)| instance.layer == Layer::Structure && matches!(instance.lighting, InstanceLighting::PerPixel { .. })),
        "{scenario}: no structure part is lit by the per-pixel lightmap"
    );
    assert!(world.instances.iter().any(|(_, instance)| instance.layer == Layer::Objects), "{scenario}: no object placed");
    const SIZE: [u32; 2] = [640, 360];
    let rules = GameRules::of(Some(GameId::Halo2)).camera;
    let camera = shot.opening_camera();
    let mut best: Option<(usize, usize, f32)> = None;
    for turn in 0..4 {
        let turned = FlyingCamera { yaw: camera.yaw + turn as f32 * std::f32::consts::FRAC_PI_2, ..camera };
        let mut input = shot.input(turned.view(rules, SIZE));
        input.all_clusters = true;
        let picture = draw(&mut shot, &input, scenario);
        input.layers.set(Layer::Structure, false);
        let bare = draw(&mut shot, &input, scenario);
        let differing = changed(&picture, &bare);
        if best.is_none_or(|(most, _, _)| differing > most) {
            best = Some((differing, colors(&picture), turned.yaw));
        }
    }
    let (differing, many, yaw) = best.expect("four headings drawn");
    assert!(many > 64, "{scenario}: {many} colors looking along yaw {yaw}");
    assert!(differing > (SIZE[0] * SIZE[1] / 20) as usize, "{scenario}: the structure barely shows ({differing} pixels) looking along yaw {yaw}");
}

#[test]
fn ascension_draws_its_lightmapped_structure() {
    halo2_lightmapped_structure(r"scenarios\multi\ascension\ascension");
}

#[test]
fn highcharity_07a_draws_its_lightmapped_structure() {
    halo2_lightmapped_structure(r"scenarios\solo\07a_highcharity\07a_highcharity");
}

/// Objects, decals and decorators of a Halo 3 level are each drawn from a
/// camera beside one of them, and leaving the objects out changes the
/// picture from at least one such camera.
fn composes_objects_decals_and_decorators(scenario: &str, selection: Option<BspSelection>) {
    const SIZE: [u32; 2] = [640, 360];
    let game = GameId::Halo3;
    let Some(mut shot) = WorldShot::level(game, scenario, selection) else { return };
    let rules = GameRules::of(Some(game)).camera;
    for layer in [Layer::Objects, Layer::Decals, Layer::Decorators] {
        // The sky is placed as an object too; it stays.
        let slots: Vec<u32> = shot.preview.world.instances.iter()
            .filter(|(_, instance)| instance.layer == layer && !instance.tags.intersects(DrawableTags::SKY))
            .map(|(slot, _)| slot).collect();
        assert!(!slots.is_empty(), "{scenario}: no {} in the level", layer.key());
        let (mut drawn, mut best) = (false, 0);
        for &slot in slots.iter().step_by((slots.len() / 8).max(1)).take(8) {
            let bounds = bounds_of(&shot, slot);
            let (center, radius) = (bounds.center(), bounds.radius().clamp(1.0, 6.0));
            let camera = aim_at_bounds(&Aabb { min: center.map(|axis| axis - radius), max: center.map(|axis| axis + radius) });
            let mut input = shot.input(camera.view(rules, SIZE));
            let frame = shot.frame(&input);
            let plan = shot.planned(&frame);
            let instances = &shot.preview.world.instances;
            drawn |= plan.instances.iter().any(|planned| instances.get(planned.slot).layer == layer);
            let with = draw(&mut shot, &input, scenario);
            input.layers.set(layer, false);
            let without = draw(&mut shot, &input, scenario);
            best = best.max(changed(&with, &without));
            if drawn && (layer != Layer::Objects || best > 0) {
                break;
            }
        }
        assert!(drawn, "{scenario}: no {} drawn beside one", layer.key());
        if layer == Layer::Objects {
            assert!(best > 0, "{scenario}: leaving the objects out must change the picture");
        }
    }
}

#[test]
fn guardian_composes_objects_decals_and_decorators() {
    composes_objects_decals_and_decorators(r"levels\multi\guardian\guardian", None);
}

#[test]
fn voi_intro_composes_objects_decals_and_decorators() {
    let scenario = r"levels\solo\040_voi\040_voi";
    let Some(selection) = zone_set_named(GameId::Halo3, scenario, "intro") else { return };
    composes_objects_decals_and_decorators(scenario, Some(selection));
}

/// Halo 3's water pass declares the engine's tessellation switch
/// (`k_is_water_tessellated` in `WaterPS`): riverworld's river
/// (`riverworld_water_rough`) is drawn as the tessellated patch with the
/// switch on, never flat.
#[test]
fn riverworld_water_draws_its_tessellated_patch() {
    let game = GameId::Halo3;
    let Some(mut shot) = WorldShot::level(game, RIVERWORLD, None) else { return };
    let water: Vec<u32> = shot.preview.world.instances.iter().filter(|(_, instance)| instance.layer == Layer::Water).map(|(slot, _)| slot).take(3).collect();
    let views: Vec<View> = water.iter().map(|&slot| {
        let [x, y, z] = bounds_of(&shot, slot).center();
        view_at(game, [x - 6.0, y, z + 1.5], 0.0, -0.24, [480, 270])
    }).collect();
    let mut tessellated = false;
    for view in views {
        let input = shot.input(view);
        let frame = shot.frame(&input);
        for stage in frame.stages.stages.iter().filter(|stage| stage.id == StageId::Water) {
            let StageKind::Draw(draw) = &stage.kind else { continue };
            tessellated |= draw.overrides.as_ref().is_some_and(|overrides| overrides.values.iter().any(|(slot, name, value)| {
                slot.is_some() && *name == "k_is_water_tessellated" && matches!(value, OverrideValue::Bool(true))
            }));
        }
    }
    assert!(tessellated, "riverworld's river is drawn flat: its pass lacks k_is_water_tessellated");
}

/// Zanzibar's water grid draws: from a point over the bay, inside the
/// water's BSP, the frame has the water stage and the water changes the
/// picture.
#[test]
fn zanzibar_draws_its_water() {
    let game = GameId::Halo2;
    let scenario = r"scenarios\multi\zanzibar\zanzibar";
    let Some(mut shot) = WorldShot::level(game, scenario, None) else { return };
    assert!(
        shot.preview.world.instances.iter().any(|(_, instance)| instance.layer == Layer::Water && instance.tags.intersects(DrawableTags::WATER)),
        "{scenario}: the water grid was not made"
    );
    let height = shot.preview.level.as_ref().and_then(|level| level.assembly.halo2())
        .and_then(|own| own.bsps.iter().find_map(|bsp| bsp.water.as_ref().map(|water| water.height)))
        .expect("zanzibar draws water definition 0");
    let bounds = shot.preview.world.assets.bounds;
    let along = |axis: usize, step: usize| bounds.min[axis] + (bounds.max[axis] - bounds.min[axis]) * (step as f32 + 0.5) / 5.0;
    let mut tried = 0;
    let mut best = 0;
    for k in 0..25 {
        let mut input = shot.input(view_at(game, [along(0, k % 5), along(1, k / 5), height + 3.0], 0.0, -0.3, [640, 360]));
        if !has_stage(&shot.frame(&input), StageId::Water) {
            continue;
        }
        tried += 1;
        let wet = draw(&mut shot, &input, scenario);
        input.layers.set(Layer::Water, false);
        let dry = draw(&mut shot, &input, scenario);
        best = best.max(changed(&wet, &dry));
        if tried == 3 {
            break;
        }
    }
    assert!(tried > 0, "{scenario}: no camera over the bay draws the water");
    assert!(best > 0, "{scenario}: the water changed nothing");
}

/// `ca_blood_crash` (a valid `Lbsp`) lights its instanced geometry per pixel
/// by its BSP's lightmap, and its opening view draws.
#[test]
fn ca_blood_crash_lights_its_instances_per_pixel() {
    let game = GameId::Halo4;
    let scenario = r"levels\multi\ca_blood_crash\ca_blood_crash";
    let Some(mut shot) = WorldShot::level(game, scenario, None) else { return };
    let level = shot.preview.level.as_ref().expect("a level");
    assert!(level.level.bsps.iter().any(|bsp| bsp.lightmap.is_some()), "{scenario}: no BSP has its lightmap");
    let per_pixel = shot.preview.world.instances.iter()
        .filter(|(_, instance)| instance.layer == Layer::Instances && matches!(instance.lighting, InstanceLighting::PerPixel { .. }))
        .count();
    assert!(per_pixel > 0, "{scenario}: no instance is lit per pixel");
    let input = opening_input(&shot);
    let picture = draw(&mut shot, &input, scenario);
    assert!(picture.stats.draws > 0, "{scenario}: nothing drew");
}

/// H2A `ca_relic`'s near-shore sea (`ca_relic_closewater_01`, a part of the
/// sky model drawn among the transparents) covers the shore at the user's two
/// cameras. At the user's H2A Sapien shot (−8.25, −26.46, 1.55) it is lit and
/// translucent with foam: few near-black pixels, the seabed's texture through
/// it, a bright tail. The control: the same water painted near black fails
/// each of those.
#[test]
fn ca_relic_near_shore_water_covers_the_shore() {
    const SIZE: [u32; 2] = [738, 473];
    let game = GameId::Halo2Amp;
    let scenario = r"levels\sway\ca_relic\ca_relic";
    let Some(mut shot) = WorldShot::level(game, scenario, None) else { return };
    let dry = |frame: &mut ViewFrame| frame.stages.stages.retain(|stage| !matches!(stage.id, StageId::SkyTransparents | StageId::Transparents));
    let floor = (SIZE[0] * SIZE[1] / 10) as usize;
    for (name, position) in [("377", [-6.37, -29.92, 6.77]), ("378", [-14.70, -37.29, -2.72])] {
        let mut best = 0;
        for k in 0..16 {
            let (yaw, pitch) = ((k % 8) as f32 * std::f32::consts::FRAC_PI_4, if k < 8 { -0.35 } else { 0.0 });
            let input = shot.input(view_at(game, position, yaw, pitch, SIZE));
            let wet = draw(&mut shot, &input, scenario);
            let bare = shot.draw_changed(&input, dry);
            best = best.max(changed(&wet, &bare));
        }
        assert!(best >= floor, "camera {name}: the close water covers {best} pixels at best, under {floor}");
    }
    let input = shot.input(view_at(game, [-8.28, -25.45, 1.47], 0.0, -0.45, SIZE));
    let wet = draw(&mut shot, &input, scenario);
    let bare = shot.draw_changed(&input, dry);
    let traits = |wet: &[u8]| -> (usize, f32, f32, usize) {
        let luma = |p: &[u8; 4]| 0.2126 * f32::from(p[0]) + 0.7152 * f32::from(p[1]) + 0.0722 * f32::from(p[2]);
        let pairs: Vec<(&[u8; 4], &[u8; 4])> = wet.as_chunks::<4>().0.iter().zip(bare.ldr.as_chunks::<4>().0.iter())
            .filter(|(w, b)| w[..3].iter().zip(&b[..3]).any(|(x, y)| x.abs_diff(*y) > 2)).collect();
        let deviation = |values: &[f32]| {
            let mean = values.iter().sum::<f32>() / values.len().max(1) as f32;
            (values.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / values.len().max(1) as f32).sqrt()
        };
        let wet_luma: Vec<f32> = pairs.iter().map(|(w, _)| luma(w)).collect();
        let bare_luma: Vec<f32> = pairs.iter().map(|(_, b)| luma(b)).collect();
        let black = pairs.iter().filter(|(w, _)| w[..3].iter().all(|c| *c < 20)).count();
        let mut sorted = wet_luma.clone();
        sorted.sort_by(f32::total_cmp);
        let median = sorted.get(sorted.len() / 2).copied().unwrap_or(0.0);
        // Foam: the water's bright tail, over twice its median.
        let foam = wet_luma.iter().filter(|l| **l > 2.0 * median.max(1.0)).count();
        (pairs.len(), black as f32 / pairs.len().max(1) as f32, deviation(&wet_luma) / deviation(&bare_luma).max(1e-3), foam)
    };
    let (water, black, texture, foam) = traits(&wet.ldr[..]);
    assert!(water >= floor, "the water covers too little of the shot: {water} pixels");
    assert!(black < 0.05, "{:.0}% of the water is near black (Sapien: lit, translucent)", black * 100.0);
    assert!(texture > 0.5, "the seabed's texture does not show through the water ({texture:.3})");
    assert!(foam * 50 >= water, "no bright foam along the shore ({foam} of {water} pixels)");
    let painted: Vec<u8> = wet.ldr.as_chunks::<4>().0.iter().zip(bare.ldr.as_chunks::<4>().0.iter())
        .flat_map(|(w, b)| if w[..3].iter().zip(&b[..3]).any(|(x, y)| x.abs_diff(*y) > 2) { [4, 5, 6, 255] } else { *w })
        .collect();
    let (_, black, texture, foam) = traits(&painted[..]);
    assert!(black >= 0.05 && texture <= 0.5 && foam * 50 < water, "control: a near-black sheet passed ({black:.3}, {texture:.3}, {foam})");
}

/// `ca_warhouse`'s light cones change the picture of a camera five units off
/// a cone that faces it. The control: turned round, leaving the same cone out
/// changes nothing.
#[test]
fn warhouse_light_cones_change_the_picture() {
    const SIZE: [u32; 2] = [640, 360];
    let game = GameId::Halo4;
    let scenario = r"levels\multi\ca_warhouse\ca_warhouse";
    let Some(mut shot) = WorldShot::level(game, scenario, None) else { return };
    let cones: Vec<(u32, [f32; 3])> = shot.preview.world.instances.iter()
        .filter(|(_, instance)| matches!(instance.pick.decode(), Picked::Other(kind, _) if kind == LIGHT_CONE_PICK_KIND))
        .map(|(slot, _)| (slot, bounds_of(&shot, slot).center()))
        .collect();
    assert!(!cones.is_empty(), "no light cone placed in {scenario}");
    let pair = |shot: &mut WorldShot, eye: [f32; 3], yaw: f32, target: u32| {
        let input = shot.input(view_at(game, eye, yaw, 0.0, SIZE));
        let with = draw(shot, &input, scenario);
        let without = shot.draw_changed(&input, |frame| leave_out(frame, &|slot| slot == target));
        changed(&with, &without)
    };
    let mut best = 0;
    for &(target, place) in cones.iter().step_by((cones.len() / 6).max(1)).take(6) {
        for (offset, yaw) in [([-5.0, 0.0], 0.0f32), ([0.0, -5.0], std::f32::consts::FRAC_PI_2)] {
            let eye = [place[0] + offset[0], place[1] + offset[1], place[2]];
            let seen = pair(&mut shot, eye, yaw, target);
            let control = pair(&mut shot, eye, yaw + std::f32::consts::PI, target);
            assert!(control <= 4, "cone {target}: behind the camera it changed {control} pixels");
            best = best.max(seen);
        }
    }
    assert!(best >= 100, "no camera saw a light cone change the picture (best {best} pixels)");
}

/// Cameras six units off and four above z11_valhalla's river parts, looking
/// down at them.
fn valhalla_water_views(shot: &WorldShot) -> Vec<View> {
    let water: Vec<u32> = shot.preview.world.instances.iter().filter(|(_, instance)| instance.layer == Layer::Water).map(|(slot, _)| slot).collect();
    assert!(!water.is_empty(), "z11_valhalla's river did not place");
    water.iter().step_by((water.len() / 6).max(1)).take(6).map(|&slot| {
        let [x, y, z] = bounds_of(shot, slot).center();
        view_at(GameId::Halo4, [x - 6.0, y, z + 4.0], 0.0, -0.5, [640, 360])
    }).collect()
}

/// z11_valhalla's river draws after the static lighting: the scene copy, the
/// split of its triangles, the water, its depth, then the transparents, with the copy's own target.
/// `ca_warhouse`, without water, has none of it.
#[test]
fn valhalla_dresses_its_water() {
    let game = GameId::Halo4;
    let Some(mut shot) = WorldShot::level(game, VALHALLA, None) else { return };
    let mut dressed = false;
    for view in valhalla_water_views(&shot) {
        let input = shot.input(view);
        let frame = shot.frame(&input);
        if !has_stage(&frame, StageId::Water) {
            continue;
        }
        let at = |id: StageId| frame.stages.stages.iter().position(|stage| stage.id == id).unwrap_or_else(|| panic!("no {} stage", id.name()));
        let order = [StageId::StaticLighting, StageId::WaterCopy, StageId::WaterTessellation, StageId::Water, StageId::WaterDepth, StageId::Transparents].map(at);
        assert!(order.windows(2).all(|pair| pair[0] < pair[1]), "the water's stages are out of order: {order:?}");
        assert!(frame.stages.targets.iter().any(|target| target.id == TargetId::Behind), "the scene copy has no target");
        dressed = true;
        break;
    }
    assert!(dressed, "no camera over z11_valhalla's river draws it");
    let Some(mut control) = WorldShot::level(game, r"levels\multi\ca_warhouse\ca_warhouse", None) else { return };
    assert!(!control.preview.world.instances.iter().any(|(_, instance)| instance.layer == Layer::Water), "the control has water");
    let input = opening_input(&control);
    let frame = control.frame(&input);
    assert!(!frame.stages.stages.iter().any(|stage| matches!(stage.id, StageId::WaterCopy | StageId::Water | StageId::WaterDepth)), "the control: no water, no stage");
}

/// z11_valhalla's river changes the picture from cameras above its parts.
/// The control: the water and its depth drawn with nothing visible, the copy
/// kept, equal the frame without water.
#[test]
fn valhalla_water_changes_the_picture() {
    let game = GameId::Halo4;
    let Some(mut shot) = WorldShot::level(game, VALHALLA, None) else { return };
    let water_stage = |id: StageId| matches!(id, StageId::WaterCopy | StageId::Water | StageId::WaterDepth);
    let mut best = 0;
    for view in valhalla_water_views(&shot) {
        let input = shot.input(view);
        let with = draw(&mut shot, &input, VALHALLA);
        let dry = shot.draw_changed(&input, |frame| frame.stages.stages.retain(|stage| !water_stage(stage.id)));
        let control = shot.draw_changed(&input, |frame| {
            let eye = frame.view;
            for stage in frame.stages.stages.iter_mut().filter(|stage| matches!(stage.id, StageId::Water | StageId::WaterDepth)) {
                stage.view = Some(Arc::new(StageView { view: eye, visible: Some(VisibleSet::new(Vec::new(), Vec::new())), viewport: None }));
            }
        });
        let agreed = changed(&control, &dry);
        assert!(agreed <= 4, "the water stages drew with nothing visible ({agreed} pixels)");
        best = best.max(changed(&with, &dry));
    }
    assert!(best >= 200, "no camera saw the water change the picture (best {best} pixels)");
}

/// Linear luminance of an sRGB-encoded pixel.
fn luminance(p: [u8; 4]) -> f32 {
    let linear = |c: u8| {
        let c = f32::from(c) / 255.0;
        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    };
    0.2126 * linear(p[0]) + 0.7152 * linear(p[1]) + 0.0722 * linear(p[2])
}

fn median(mut values: Vec<f32>) -> f32 {
    values.sort_by(f32::total_cmp);
    values.get(values.len() / 2).copied().unwrap_or(0.0)
}

/// At the user's f15-2129 cameras on z11_valhalla (314 and 317), the
/// per-vertex lit boulders in the cliff's shadow are about as bright as the
/// shadowed per-pixel lit rocks around them, not glowing. A boulder's pixels
/// are those its draw changes; its neighbors are the per-pixel lit rocks'
/// pixels in its box grown by half. The two largest boulders of each view
/// stay within 3× the median neighbor.
#[test]
fn valhalla_shadowed_boulders_match_their_neighbours() {
    const SIZE: [u32; 2] = [738, 473];
    let game = GameId::Halo4;
    let Some(mut shot) = WorldShot::level(game, VALHALLA, None) else { return };
    let cameras: [(&str, [f32; 3], f32, f32); 2] = [("314", [166.97, 79.71, 6.42], -0.3754, 0.1074), ("317", [137.74, 73.58, 6.64], 0.4565, -0.5401)];
    let width = SIZE[0] as usize;
    for (name, eye, yaw, pitch) in cameras {
        let view = view_at(game, eye, yaw, pitch, SIZE);
        let input = shot.input(view);
        let with = draw(&mut shot, &input, name);
        let boulders: Vec<u32> = with.frame.visible.set.instances.iter().map(|&(slot, _)| slot).filter(|&slot| {
            let instance = shot.preview.world.instances.get(slot);
            if instance.layer != Layer::Instances || !matches!(instance.lighting, InstanceLighting::PerVertex { .. }) {
                return false;
            }
            let center = bounds_of(&shot, slot).center();
            let to: [f32; 3] = std::array::from_fn(|axis| center[axis] - view.position[axis]);
            let ahead = to.iter().zip(view.forward).map(|(a, b)| a * b).sum::<f32>();
            ahead > 0.0 && to.iter().map(|axis| axis * axis).sum::<f32>().sqrt() < 80.0
        }).collect();
        let per_pixel: HashSet<u32> = shot.preview.world.instances.iter()
            .filter(|(_, instance)| matches!(instance.lighting, InstanceLighting::PerPixel { .. })).map(|(slot, _)| slot).collect();
        let rockless = shot.draw_changed(&input, |frame| leave_out(frame, &|slot| per_pixel.contains(&slot)));
        let pixels_of = |picture: &Picture| picture.ldr.as_chunks::<4>().0.to_vec();
        let (lit, rocks_out) = (pixels_of(&with), pixels_of(&rockless));
        let mut measured = Vec::new();
        for boulder in boulders {
            let without = pixels_of(&shot.draw_changed(&input, |frame| leave_out(frame, &|slot| slot == boulder)));
            let covered: Vec<usize> = (0..lit.len()).filter(|&k| lit[k] != without[k]).collect();
            if covered.len() < 200 {
                continue;
            }
            let (mut lo, mut hi) = ([usize::MAX; 2], [0usize; 2]);
            for &k in &covered {
                let (x, y) = (k % width, k / width);
                lo = [lo[0].min(x), lo[1].min(y)];
                hi = [hi[0].max(x), hi[1].max(y)];
            }
            let grow = [(hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2];
            let (x0, y0) = (lo[0].saturating_sub(grow[0]), lo[1].saturating_sub(grow[1]));
            let (x1, y1) = ((hi[0] + grow[0]).min(width - 1), (hi[1] + grow[1]).min(SIZE[1] as usize - 1));
            let inside: HashSet<usize> = covered.iter().copied().collect();
            let around: Vec<f32> = (y0..=y1).flat_map(|y| (x0..=x1).map(move |x| y * width + x))
                .filter(|k| !inside.contains(k) && lit[*k] != rocks_out[*k])
                .map(|k| luminance(lit[k])).collect();
            if around.is_empty() {
                continue;
            }
            let own = median(covered.iter().map(|&k| luminance(lit[k])).collect());
            measured.push((covered.len(), boulder, own / median(around).max(1e-6)));
        }
        measured.sort_by_key(|entry| std::cmp::Reverse(entry.0));
        assert!(!measured.is_empty(), "{name}: no per-vertex boulder covers 200 pixels: not the user's view");
        for &(pixels, boulder, ratio) in measured.iter().take(2) {
            assert!(ratio <= 3.0, "{name}: boulder {boulder} ({pixels} pixels) glows at {ratio:.2}× its shadowed neighbors");
        }
    }
}

/// `ca_gore_valley`'s patchy fog changes the picture from some heading at the
/// player start: its sheets stage, and its apply sorted among the
/// transparents. The control: the sheets drawn but the apply left out equal
/// the frame without either.
#[test]
fn gore_valley_patchy_fog_changes_the_picture() {
    const SIZE: [u32; 2] = [640, 360];
    let game = GameId::Halo4;
    let scenario = r"levels\multi\ca_gore_valley\ca_gore_valley";
    let Some(mut shot) = WorldShot::level(game, scenario, None) else { return };
    let apply: HashSet<u32> = shot.preview.world.instances.iter()
        .filter(|(_, instance)| instance.tags.intersects(DrawableTags::PATCHY_FOG)).map(|(slot, _)| slot).collect();
    assert!(!apply.is_empty(), "{scenario}'s fog has no patchy sheets");
    let rules = GameRules::of(Some(game)).camera;
    let start = shot.opening_camera();
    let mut best = 0;
    for turn in [0.0f32, 1.6, 3.2, 4.8] {
        let camera = FlyingCamera { yaw: start.yaw + turn, pitch: -0.05, ..start };
        let input = shot.input(camera.view(rules, SIZE));
        let on = draw(&mut shot, &input, scenario);
        assert!(has_stage(&on.frame, StageId::PatchyFogLayers), "the start view draws patchy fog");
        let off = shot.draw_changed(&input, |frame| {
            frame.stages.stages.retain(|stage| stage.id != StageId::PatchyFogLayers);
            leave_out(frame, &|slot| apply.contains(&slot));
        });
        let control = shot.draw_changed(&input, |frame| leave_out(frame, &|slot| apply.contains(&slot)));
        let agreed = changed(&control, &off);
        assert!(agreed <= 4, "the sheets alone changed the picture ({agreed} pixels)");
        best = best.max(changed(&on, &off));
    }
    assert!(best >= 200, "no view saw the patchy fog change the picture (best {best} pixels)");
}

/// `ca_coagulation`'s scorpion, whose materials name a rainbow test cube under
/// the level's (`takes_dynamic_cubemap`) and whose cluster lists none: it takes
/// image 0 of the BSP's bitmap. With the test cube its hull is white.
#[test]
fn coagulations_scorpion_reflects_its_bsps_cubemap() {
    let game = GameId::Halo2Amp;
    let scenario = r"levels\sway\ca_coagulation\ca_coagulation.scenario";
    let Some(mut shot) = WorldShot::level(game, scenario, None) else { return };
    let cubes = Arc::clone(&shot.preview.world.assets.cubes);
    let bound = cubes.texture(0, Some(0)).and_then(|texture| texture.key.tag()).map(|tag| tag.name.as_str().to_owned());
    assert_eq!(bound.as_deref(), Some(r"levels\sway\ca_coagulation\bitmaps\ca_coag_bsp_cubemap"));

    let size = [1230u32, 784];
    let input = shot.input(view_at(game, [35.63, 3.13, 3.80], -0.05, -0.45, size));
    let with = draw(&mut shot, &input, scenario);
    let white = |ldr: &[u8]| {
        let rows = ldr.chunks_exact(size[0] as usize * 4).rev().skip(130).take(180);
        rows.flat_map(|row| row.as_chunks::<4>().0[460..720].iter()).filter(|pixel| pixel[..3].iter().all(|&value| value > 215)).count()
    };
    let level = white(&with.ldr);
    let mut assets = LevelAssets::clone(&shot.preview.world.assets);
    assets.cubes = Arc::default();
    shot.preview.world.assets = Arc::new(assets);
    let own = white(&draw(&mut shot, &input, scenario).ldr);
    assert!(own > 1500, "control: the test cube whitens only {own} pixels");
    assert!(level * 10 < own, "{level} white pixels with the level's cube, {own} with the test cube");
}

/// `ca_relic`'s main lift stays while its base is under the picture: the
/// volume's bound is a sphere of its length at its marker.
#[test]
fn relics_lift_glows_with_its_base_out_of_view() {
    let game = GameId::Halo2Amp;
    let scenario = r"levels\sway\ca_relic\ca_relic.scenario";
    let Some(mut shot) = WorldShot::level(game, scenario, None) else { return };
    let input = shot.input(view_at(game, [1.76, 1.06, 0.96], 3.3, 0.1, [1230, 784]));
    let with = draw(&mut shot, &input, scenario);
    let volumes = &shot.preview.world.sim.effects.volumes;
    let lift = volumes.parts().map(|part| part.bounds)
        .find(|bounds| (bounds.center[0] + 2.997).abs() < 0.1 && (bounds.center[1] - 1.298).abs() < 0.1).expect("the lift's volume");
    assert_eq!(lift.radius, 2.0, "its evaluated length");
    let [_, y, _, w] = input.view.clip(lift.center);
    assert!(y < -w, "its marker is under the picture");
    shot.preview.world.sim.effects.volumes = Default::default();
    let without = draw(&mut shot, &input, scenario);
    let seen = changed(&with, &without);
    assert!(seen > 5000, "the glow covers {seen} pixels");
}

/// The splash of `z11_valhalla`'s fall is drawn a unit nearer than it is, over
/// the rocks it falls behind (`camera offset`).
#[test]
fn valhallas_splash_has_its_camera_offset() {
    let Some(mut shot) = WorldShot::level(GameId::Halo4, r"levels\multi\z11_valhalla\z11_valhalla.scenario", None) else { return };
    let input = shot.input(view_at(GameId::Halo4, [163.92, 106.29, 6.71], 0.84, -0.1, [640, 408]));
    shot.frame(&input);
    shot.advance_to(4.0);
    let offsets: Vec<f32> = shot.preview.world.sim.effects.particles.parts()
        .filter(|part| (part.now.frame[9] - 169.138).abs() < 0.1 && (part.now.frame[10] - 112.844).abs() < 0.1)
        .map(|part| part.definition.camera_offset).collect();
    assert!(offsets.iter().filter(|&&offset| offset == -1.0).count() >= 2, "{offsets:?}");
}

/// The structure takes the sun's direction as the lightmap stores it, the way
/// the light falls: turned around, the cliffs were lit from below and the
/// ground was not lit.
#[test]
fn the_sun_falls_on_the_structure_from_above() {
    for (game, scenario) in [
        (GameId::Halo4, r"levels\multi\z11_valhalla\z11_valhalla.scenario"),
        (GameId::Halo2Amp, r"levels\sway\ca_coagulation\ca_coagulation.scenario"),
    ] {
        let Some(shot) = WorldShot::level(game, scenario, None) else { continue };
        let suns = shot.preview.world.assets.piece_lights.sun_directions();
        assert!(!suns.is_empty(), "{scenario} has a baked sun");
        assert!(suns.iter().all(|direction| direction[2] < 0.0), "{scenario}: {suns:?}");
    }
}

/// The two flares on the ground of `010_jungle` light the ivy beside them red
/// and glow: a decorator takes the view's simple lights, and the glow's tested
/// square clears the ground its marker lies on.
#[test]
fn jungles_flares_light_the_ivy_and_glow() {
    let game = GameId::Halo3;
    let Some(mut shot) = WorldShot::level(game, r"levels\solo\010_jungle\010_jungle", Some(BspSelection::ZoneSet(2))) else { return };
    let mut input = shot.input(view_at(game, [-73.87, 93.0, 5.18], 0.06, -0.15, [1230, 784]));
    shot.frame(&input);
    shot.advance_to(4.0);
    let with = draw(&mut shot, &input, "jungle");
    // The ivy behind the farther flare, 36 pixels square; the picture's first
    // row is its lowest.
    let mut sum = [0u32; 3];
    for y in 357..393 {
        for x in 632..668 {
            let pixel = ((783 - y) * 1230 + x) * 4;
            (0..3).for_each(|k| sum[k] += u32::from(with.ldr[pixel + k]));
        }
    }
    assert!(sum[0] * 10 > sum[1] * 12 && sum[0] * 10 > sum[2] * 12, "the ivy is red: {sum:?}");
    let lit: Vec<[f32; 3]> = shot.preview.world.sim.effects.flares.iter().map(|flare| flare.input.position)
        .filter(|at| (at[0] + 71.0).abs() < 2.0 && (at[1] - 93.2).abs() < 1.0).collect();
    assert_eq!(lit.len(), 2, "{lit:?}");
    input.layers.set(Layer::Flares, false);
    let without = draw(&mut shot, &input, "jungle");
    for at in lit {
        let [x, y, _, w] = input.view.clip(at);
        let (x, y) = (((x / w + 1.0) * 615.0) as usize, ((y / w + 1.0) * 392.0) as usize);
        let pixel = (y * 1230 + x) * 4;
        let gain = i32::from(with.ldr[pixel]) - i32::from(without.ldr[pixel]);
        assert!(gain > 40, "the flare at {at:?} adds {gain} red at its middle");
    }
}

/// dlc_invasion's two warning lights face each other across a corridor. Each
/// flare is at its light's marker (Reach Sapien 0x1410A2C56), not at the tip of
/// the light's cone 0.1 behind it. The marker is inside the lamp's opaque dome,
/// and up close only the inner share of the square is tested (0x140B93F48), so
/// the dome hides the flare; without the dome it draws around its marker.
#[test]
fn dlc_invasions_warning_lights_flare_at_their_markers() {
    let game = GameId::HaloReach;
    let Some(mut shot) = WorldShot::level(game, r"levels\multi\dlc\dlc_invasion\dlc_invasion", None) else { return };
    // A light's flare runs once the light world has lit it.
    shot.advance_to(0.5);
    for marker in [[31.731_f32, -0.789, -6.731], [31.726, 2.819, -6.738]] {
        let near = |at: [f32; 3], within: f32| (0..3).all(|k| (at[k] - marker[k]).abs() < within);
        let flare = shot.preview.world.sim.effects.flares.iter().map(|flare| flare.input)
            .find(|input| near(input.position, 0.01)).unwrap_or_else(|| panic!("no flare at the marker {marker:?}"));
        // Two units along the light's forward, in the middle of its cone.
        let eye: [f32; 3] = std::array::from_fn(|k| flare.position[k] + 2.0 * flare.forward[k]);
        let to: [f32; 3] = std::array::from_fn(|k| flare.position[k] - eye[k]);
        let mut input = shot.input(view_at(game, eye, to[1].atan2(to[0]), (to[2] / to[0].hypot(to[1])).atan(), [1230, 784]));
        let lamps: HashSet<u32> = shot.frame(&input).visible.set.instances.iter().map(|&(slot, _)| slot)
            .filter(|&slot| shot.preview.world.instances.get(slot).object.is_some())
            .filter(|&slot| {
                let bounds = bounds_of(&shot, slot);
                (0..3).all(|k| bounds.min[k] <= flare.position[k] && flare.position[k] <= bounds.max[k])
            }).collect();
        assert!(!lamps.is_empty(), "the marker {marker:?} is inside its lamp");
        let open = |frame: &mut ViewFrame| leave_out(frame, &|slot| lamps.contains(&slot));
        let [shut_on, open_on] = [shot.draw(&input), shot.draw_changed(&input, open)];
        input.layers.set(Layer::Flares, false);
        let [shut_off, open_off] = [shot.draw(&input), shot.draw_changed(&input, open)];
        assert_eq!(changed(&shut_on, &shut_off), 0, "the dome at {marker:?} hides its flare");
        let (Some(on), Some(off)) = (&open_on.hdr, &open_off.hdr) else { panic!("a Reach frame has a linear picture") };
        let mut sum = [0.0f64; 3];
        for (pixel, (a, b)) in on.as_chunks::<4>().0.iter().zip(off.as_chunks::<4>().0).enumerate() {
            let added = (0..3).map(|k| f64::from(a[k] - b[k])).sum::<f64>();
            for (sum, by) in sum.iter_mut().zip([1.0, (pixel % 1230) as f64, (pixel / 1230) as f64]) {
                *sum += added * by;
            }
        }
        assert!(sum[0] > 0.0, "the flare at {marker:?} draws without its dome");
        let middle = [sum[1] / sum[0], sum[2] / sum[0]];
        assert!((middle[0] - 615.0).hypot(middle[1] - 392.0) < 4.0, "it centers on its marker: {middle:?}");
    }
}

/// The jungle's two flares light the rock beside the path at 3.3 stops of
/// exposure. Sapien's picture from the same place has 48, 20, 11 there; under
/// the whole exposure the boulder was 108, 61, 39.
#[test]
fn jungles_flares_light_the_rock_as_self_illumination() {
    let game = GameId::Halo3;
    let Some(mut shot) = WorldShot::level(game, r"levels\solo\010_jungle\010_jungle", Some(BspSelection::ZoneSet(2))) else { return };
    let size = [1278_u32, 583];
    let mut input = shot.input(view_at(game, [-73.82, 93.02, 5.17], 0.045, -0.26, size));
    // What a decorator covers is its own.
    input.layers.set(Layer::Decorators, false);
    shot.frame(&input);
    shot.advance_to(4.0);
    let picture = draw(&mut shot, &input, "jungle");
    let mut red = 0u32;
    for y in 376..404 {
        for x in 216..244 {
            red += u32::from(picture.ldr[((582 - y) * 1278 + x) * 4]);
        }
    }
    let red = red / (28 * 28);
    assert!((40..60).contains(&red), "the boulder's red is {red}, Sapien's 48");
}

/// ODST's `black` has `albedo` and `stipple` alone, so the lighting pass leaves
/// it out (Sapien `0x1408A6D29`). Drawn there, its packed normal stands in the
/// bloom's picture and the black trim of sc120's overturned truck glows white.
#[test]
fn odsts_black_does_not_glow_on_an_object() {
    let game = GameId::Halo3Odst;
    let Some(mut shot) = WorldShot::level(game, r"levels\atlas\sc120\sc120", Some(BspSelection::ZoneSet(0))) else { return };
    let input = shot.input(view_at(game, [30.72, 150.79, 7.02], 1.15, -0.66, [615, 392]));
    let picture = draw(&mut shot, &input, "sc120_truck");
    let white = picture.ldr.as_chunks::<4>().0.iter().filter(|pixel| pixel[..3].iter().all(|&channel| channel >= 250)).count();
    println!("sc120 truck: {white} white pixels");
    assert!(white < 615 * 392 / 50, "{white} white pixels: the truck glows");
}

/// ODST skips the parts of type 6 as well as the lightmap-only ones (Sapien
/// `0x1408BA090`): sc150's `light_blocker_090_*` slabs wall and roof its city.
/// From outside the level the camera is lost, and the outline has its lines.
#[test]
fn odsts_light_blockers_do_not_draw() {
    let game = GameId::Halo3Odst;
    let Some(mut shot) = WorldShot::level(game, r"levels\atlas\sc150\sc150", Some(BspSelection::ZoneSet(0))) else { return };
    let eye = [16.36, -76.75, 124.67];
    let mut input = shot.input(view_at(game, eye, 1.98, -0.2, [1230, 784]));
    // A new view outside the level remembers no cluster to go on showing.
    input.all_clusters = true;
    let picture = draw(&mut shot, &input, "sc150_outside");
    // The sea right of the towers, about 75 red. A slab before it is about 35.
    for (x, y) in [(850, 350), (850, 400), (900, 375)] {
        let red = picture.ldr[((783 - y) * 1230 + x) * 4];
        assert!(red > 55, "{x},{y}: red {red} is not the sea");
    }

    let level = shot.preview.level.as_ref().expect("a level");
    assert!(blam_sim::structures::structures::camera_lost(level, eye));
    let outline: crate::render::render_debug_commands::OverlayOut = crate::render::render_debug_structure::outside_bsp::geometry_out(level);
    assert!(outline.lines.len() > 1000, "{} lines", outline.lines.len());
}
