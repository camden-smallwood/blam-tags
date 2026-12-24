//! Kit gates of lights, flares, shadows, weather and ripples on whole levels:
//! each is looked at where the level places it, and the frame without it, or
//! with a part of it taken away, shows what it adds.

use std::sync::Arc;

use blam_shade::interface::TextureKind;
use blam_sim::objects::light_definitions::{LightDefinition, LitLight};
use blam_sim::objects::lights_halo1::light::CeLightDefinition;
use blam_sim::objects::object_functions::names::FunctionName;
use blam_sim::render::render_view::View;
use blam_sim::scenario::scenario_zone_state::BspLightingInfo;
use blam_sim::structures::structure_lighting_info_halo4::{Halo4DynamicLight, draws_forward, halo4_dynamic_lights};
use blam_tags::game::GameId;

use super::{draw, opening_input, view_at};
use crate::cache::texture_table::TextureTable;
use crate::harness::gates::compare;
use crate::harness::world_shot::{Picture, WorldShot};
use crate::rasterizer::rasterizer_sampler_state_cache::SamplerState;
use crate::render::render_frame_ids::StageId;
use crate::render::render_instance::DrawableTags;
use crate::render::render_layer_filter::Layer;
use crate::render::render_stages::{StageKind, TextureSlot};
use crate::render::render_transparents_halo1::RIPPLE_TARGET;
use crate::render::views::render_view_frame::{ViewFrame, ViewInput};
use crate::render_methods::render_method_submit::MaterialTexture;

const SIZE: [u32; 2] = [640, 360];
const CE_LEVELS: [&str; 5] = [r"levels\a10\a10", r"levels\a30\a30", r"levels\b30\b30", r"levels\b40\b40", r"levels\test\bloodgulch\bloodgulch"];

/// Pixels that differ at all.
fn changed(a: &Picture, b: &Picture) -> usize {
    compare(&a.ldr, &b.ldr, 0.0).differing
}

/// The red, green and blue of every pixel, added.
fn light_of(picture: &Picture) -> u64 {
    picture.ldr.as_chunks::<4>().0.iter().map(|p| u64::from(p[0]) + u64::from(p[1]) + u64::from(p[2])).sum()
}

fn has_any(frame: &ViewFrame, ids: &[StageId]) -> bool {
    frame.stages.stages.iter().any(|stage| ids.contains(&stage.id))
}

fn first_of(frame: &ViewFrame, id: StageId) -> Option<usize> {
    frame.stages.stages.iter().position(|stage| stage.id == id)
}

fn last_of(frame: &ViewFrame, id: StageId) -> Option<usize> {
    frame.stages.stages.iter().rposition(|stage| stage.id == id)
}

/// The picture of `input` with and without the stages `ids`.
fn with_and_without(shot: &mut WorldShot, input: &ViewInput, ids: &[StageId], case: &str) -> (Picture, Picture) {
    let with = draw(shot, input, case);
    let without = shot.draw_changed(input, |frame| frame.stages.stages.retain(|stage| !ids.contains(&stage.id)));
    (with, without)
}

/// Binds `texture` wherever a draw's overrides bind a texture of one of
/// `names`; how many it bound.
fn bound_instead(frame: &mut ViewFrame, names: &[&str], texture: &MaterialTexture) -> usize {
    let named = |slot: &TextureSlot| matches!(slot, TextureSlot::Name(name) if names.contains(name));
    let mut replaced = 0;
    for stage in &mut frame.stages.stages {
        let StageKind::Draw(draw) = &mut stage.kind else { continue };
        let Some(overrides) = draw.overrides.as_mut() else { continue };
        if !overrides.textures.iter().any(|(_, slot, _)| named(slot)) {
            continue;
        }
        for (_, slot, bound) in &mut Arc::make_mut(overrides).textures {
            if named(slot) {
                *bound = texture.clone();
                replaced += 1;
            }
        }
    }
    replaced
}

/// A camera at `eye` looking along `forward`.
fn looking(game: GameId, eye: [f32; 3], forward: [f32; 3]) -> View {
    let pitch = forward[2].clamp(-1.0, 1.0).asin().clamp(-1.5, 1.5);
    view_at(game, eye, forward[1].atan2(forward[0]), pitch, SIZE)
}

fn turned(game: GameId, eye: [f32; 3], forward: [f32; 3]) -> View {
    looking(game, eye, forward.map(|axis| -axis))
}

/// The centers of the level's structure instances, at most `most` of them
/// spread over the list.
fn structure_centers(shot: &WorldShot, most: usize) -> Vec<[f32; 3]> {
    let world = &shot.preview.world;
    let centers: Vec<[f32; 3]> = world.instances.iter()
        .filter(|(_, instance)| instance.tags.intersects(DrawableTags::STRUCTURE))
        .map(|(_, instance)| world.assets.meshes[instance.mesh.0 as usize].desc.bounds.transformed(&instance.transform).center())
        .collect();
    let step = (centers.len() / most.max(1)).max(1);
    centers.into_iter().step_by(step).take(most).collect()
}

// ------------------------------------------------------------- Halo CE lights

/// The lit Halo CE lights of the world whose definition `keep` keeps: place
/// and reach.
fn ce_lit_lights(shot: &WorldShot, keep: fn(&CeLightDefinition) -> bool) -> Vec<([f32; 3], f32)> {
    let lights = &shot.preview.world.sim.effects.lights;
    lights.iter().filter_map(|row| {
        let Some(LitLight::Halo1(light)) = &row.lit else { return None };
        let Some(LightDefinition::Halo1(definition)) = lights.definition(row.key).map(Arc::as_ref) else { return None };
        (keep(definition) && light.color != [0.0; 3] && light.radius > 0.0).then_some((light.position, light.radius))
    }).collect()
}

/// Every object's integrated light on, as a unit's flashlight.
fn integrated_lights_on(shot: &mut WorldShot) {
    let objects = Arc::make_mut(&mut shot.preview.world.objects);
    let all: Vec<_> = objects.objects().iter().map(|(index, _)| index).collect();
    for index in all {
        for name in ["integrated light power", "integrated light"] {
            objects.set_input(index, FunctionName::of(name), Some(1.0));
        }
    }
}

/// From a little above each lit light of the first kit level that has one,
/// looking down round it: the best count of pixels that the stage `id`
/// brightens. `None` without the kit.
fn ce_light_stage_brightens(id: StageId, flashlights: bool) -> Option<usize> {
    let mut levels = 0;
    let mut best = 0;
    for scenario in CE_LEVELS {
        let Some(mut shot) = WorldShot::level(GameId::HaloCe, scenario, None) else { continue };
        levels += 1;
        if flashlights {
            integrated_lights_on(&mut shot);
        }
        shot.advance_to(0.5);
        let lights = ce_lit_lights(&shot, |definition| definition.dynamic);
        eprintln!("{scenario}: {} lit lights", lights.len());
        for &(position, radius) in lights.iter().take(8) {
            let eye = [position[0], position[1], position[2] + radius * 0.25];
            for yaw in [0.0f32, 1.0, 2.0, 3.0].map(|quarter| quarter * std::f32::consts::FRAC_PI_2) {
                let mut input = shot.input(view_at(GameId::HaloCe, eye, yaw, -1.2, SIZE));
                input.all_clusters = true;
                if !has_any(&shot.frame(&input), &[id]) {
                    continue;
                }
                let (with, without) = with_and_without(&mut shot, &input, &[id], scenario);
                if light_of(&with) > light_of(&without) {
                    best = best.max(changed(&with, &without));
                }
                input.layers.set(Layer::Lights, false);
                assert!(!has_any(&shot.frame(&input), &[id]), "{scenario}: the lights hidden, {id:?} stays");
            }
        }
        if best > 0 {
            return Some(best);
        }
    }
    (levels > 0).then_some(best)
}

/// The dynamic light gate: on the first kit level with a lit dynamic light
/// that reaches structure, a camera by the light looking at what it lights
/// gets the light stage, and the frame without it is darker. The control: the
/// lights hidden, the stage is gone.
#[test]
fn ce_dynamic_lights_add_to_the_structure() {
    let Some(best) = ce_light_stage_brightens(StageId::DynamicLights, false) else { return };
    assert!(best > 20, "no dynamic light brightened the structure (best {best} pixels)");
}

/// The specular gate. At rest every kit light that reaches a specular
/// environment is black (the units' flashlights read `integrated light`,
/// 0 as a level starts, and the game's pass skips a light of no brightness,
/// `0x84D510`), so the units' integrated lights are on. A camera by a lit
/// light looking at what it lights gets the specular stage, and the frame
/// without it is darker.
#[test]
fn ce_specular_lights_highlight_the_structure() {
    let Some(best) = ce_light_stage_brightens(StageId::SpecularLights, true) else { return };
    assert!(best > 8, "no light's specular pass brightened the structure (best {best} pixels)");
}

/// The level flare gate: from the opening place, turned all round, a view
/// that has the flare stages is changed by them (bloodgulch's sky has a sun
/// light). The control: the flares hidden, the stages are gone.
#[test]
fn ce_lens_flares_draw() {
    let mut levels = 0;
    let mut best = 0;
    for scenario in CE_LEVELS {
        let Some(mut shot) = WorldShot::level(GameId::HaloCe, scenario, None) else { continue };
        levels += 1;
        let opening = shot.opening_camera();
        let eye = [opening.position.x, opening.position.y, opening.position.z];
        for step in 0..8 {
            for pitch in [0.1f32, 0.5] {
                let mut input = shot.input(view_at(GameId::HaloCe, eye, step as f32 * std::f32::consts::FRAC_PI_4, pitch, SIZE));
                if !has_any(&shot.frame(&input), &[StageId::Flares]) {
                    continue;
                }
                let (with, without) = with_and_without(&mut shot, &input, &[StageId::FlareCount, StageId::Flares], scenario);
                best = best.max(changed(&with, &without));
                input.layers.set(Layer::Flares, false);
                assert!(!has_any(&shot.frame(&input), &[StageId::FlareCount, StageId::Flares]), "{scenario}: the flares hidden, their stages stay");
            }
        }
    }
    if levels > 0 {
        assert!(best > 20, "no level's lens flare changed the picture (best {best} pixels)");
    }
}

/// The object light flare gate: a lit light of a kit level's object that has
/// a lens flare, looked at from a few units off, draws its flare. That a
/// wall hides one is `rasterizer_occlusion_queries`' own test.
#[test]
fn ce_object_light_flares_draw_and_walls_hide_them() {
    let mut levels = 0;
    let mut best = 0;
    'levels: for scenario in CE_LEVELS {
        let Some(mut shot) = WorldShot::level(GameId::HaloCe, scenario, None) else { continue };
        levels += 1;
        shot.advance_to(0.5);
        let lights = ce_lit_lights(&shot, |definition| definition.flare.is_some());
        eprintln!("{scenario}: {} lit lights with a flare", lights.len());
        for &(position, _) in lights.iter().take(6) {
            for away in [[3.0, 0.0, 0.0], [-3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, -3.0, 0.0], [0.0, 0.0, -3.0]] {
                let eye = [position[0] + away[0], position[1] + away[1], position[2] + away[2]];
                let forward = away.map(|axis: f32| -axis / 3.0);
                let input = shot.input(looking(GameId::HaloCe, eye, forward));
                if !has_any(&shot.frame(&input), &[StageId::Flares]) {
                    continue;
                }
                let (with, without) = with_and_without(&mut shot, &input, &[StageId::FlareCount, StageId::Flares], scenario);
                best = best.max(changed(&with, &without));
                if best > 20 {
                    break 'levels;
                }
            }
        }
    }
    if levels > 0 {
        assert!(best > 20, "no object light's flare changed the picture (best {best} pixels)");
    }
}

/// Every water reads the one ripple picture of its frame, built from the first
/// water the frame draws (`rasterizer_water_build_bumpmap`, MCC `sub_622740`,
/// once a frame from `rasterizer_water_draw`'s first, `sub_623200`). c10 has
/// two waters: each frame that builds the picture builds it from one, and its
/// water and transparent stages read it.
#[test]
fn every_water_reads_the_first_waters_ripples() {
    let scenario = r"levels\c10\c10";
    let Some(mut shot) = WorldShot::level(GameId::HaloCe, scenario, None) else { return };
    let mut sources = std::collections::BTreeSet::new();
    for center in structure_centers(&shot, 40) {
        let mut input = shot.input(view_at(GameId::HaloCe, center, 0.0, -0.4, SIZE));
        input.all_clusters = true;
        let frame = shot.frame(&input);
        let ripples: Vec<_> = frame.stages.stages.iter().filter(|stage| stage.id == StageId::RippleSlope).collect();
        if ripples.is_empty() {
            continue;
        }
        let drawn: std::collections::BTreeSet<u32> = ripples.iter()
            .filter_map(|stage| stage.view.as_ref()?.visible.as_ref())
            .flat_map(|visible| visible.instances.iter().map(|&(slot, _)| slot))
            .collect();
        assert_eq!(drawn.len(), 1, "{scenario}: one water's ripples a frame, not {drawn:?}");
        sources.extend(drawn);
        let last = last_of(&frame, StageId::RippleSlope).expect("the picture");
        for (at, stage) in frame.stages.stages.iter().enumerate() {
            if matches!(stage.id, StageId::Water | StageId::StructureTransparent) {
                assert!(last < at, "{scenario}: the picture is built before {:?}", stage.id);
                assert!(stage.reads.iter().any(|(target, _)| *target == RIPPLE_TARGET), "{scenario}: {:?} reads the picture", stage.id);
            }
        }
    }
    eprintln!("{scenario}: ripples built from {sources:?}");
    assert!(!sources.is_empty(), "{scenario}: no view built a ripple picture");
}

// ------------------------------------------------------------- Halo 2 weather

/// From the centers of the level's structure, the first view whose frame has
/// the stages `ids`: those stages change the picture, and they draw before the
/// transparents, plates before particles.
fn h2_weather_draws(scenario: &str, ids: &[StageId]) {
    let Some(mut shot) = WorldShot::level(GameId::Halo2, scenario, None) else { return };
    shot.advance_to(2.0);
    let mut seen = 0;
    let mut best = 0;
    for center in structure_centers(&shot, 40) {
        for pitch in [0.0f32, -0.3] {
            let input = shot.input(view_at(GameId::Halo2, center, 0.0, pitch, SIZE));
            let frame = shot.frame(&input);
            if !has_any(&frame, ids) {
                continue;
            }
            seen += 1;
            let transparents = first_of(&frame, StageId::Transparents);
            for &id in ids {
                if let (Some(last), Some(transparents)) = (last_of(&frame, id), transparents) {
                    assert!(last < transparents, "{scenario}: {id:?} draws before the transparents");
                }
            }
            if let (Some(plates), Some(particles)) = (first_of(&frame, StageId::WeatherPlates), first_of(&frame, StageId::Weather)) {
                assert!(plates < particles, "{scenario}: the plates draw before the particles");
            }
            let (with, without) = with_and_without(&mut shot, &input, ids, scenario);
            best = best.max(changed(&with, &without));
            if best > 20 {
                return;
            }
        }
    }
    assert!(seen > 0, "{scenario}: no view of its structure has {ids:?}");
    panic!("{scenario}: {ids:?} changed at most {best} pixels in {seen} views");
}

#[test]
fn sentinelwalls_06a_draws_its_snow() {
    h2_weather_draws(r"scenarios\solo\06a_sentinelwalls\06a_sentinelwalls", &[StageId::Weather]);
}

#[test]
fn deltacliffs_08a_draws_its_rain() {
    h2_weather_draws(r"scenarios\solo\08a_deltacliffs\08a_deltacliffs", &[StageId::Weather]);
}

/// 06a's `snow_heavy` and `snow_light` plates.
#[test]
fn sentinelwalls_06a_draws_its_weather_plates() {
    h2_weather_draws(r"scenarios\solo\06a_sentinelwalls\06a_sentinelwalls", &[StageId::WeatherPlates]);
}

/// 08a's `dcr_rain_heavy` plates.
#[test]
fn deltacliffs_08a_draws_its_weather_plates() {
    h2_weather_draws(r"scenarios\solo\08a_deltacliffs\08a_deltacliffs", &[StageId::WeatherPlates]);
}

// ------------------------------------------------------------- Halo 4 lights

/// The level's Dynamic lights that `keep` keeps.
fn halo4_lights(shot: &WorldShot, keep: impl Fn(&Halo4DynamicLight) -> bool) -> Vec<Halo4DynamicLight> {
    let level = shot.preview.level.as_ref().expect("a level's load has its level");
    level.bsps.iter().flat_map(|bsp| match &bsp.lighting_info {
        BspLightingInfo::Halo4(info) => halo4_dynamic_lights(bsp.index, info),
        BspLightingInfo::None | BspLightingInfo::Reach(_) => Vec::new(),
    }).filter(|light| keep(light)).collect()
}

/// From just behind each of up to six of `lights`, looking along it, the
/// pixels `change` makes in the frame; the control, the camera turned round,
/// changes at most 4. The best count.
fn halo4_light_gate(
    shot: &mut WorldShot, scenario: &str, lights: &[Halo4DynamicLight], change: &dyn Fn(&mut WorldShot, &ViewInput) -> Picture,
) -> usize {
    let mut best = 0;
    let step = (lights.len() / 6).max(1);
    for light in lights.iter().step_by(step).take(6) {
        let (p, d) = (light.position, light.forward);
        let eye = [p[0] - d[0] * 0.5, p[1] - d[1] * 0.5, p[2] - d[2] * 0.5];
        let pair = |shot: &mut WorldShot, view: View| {
            let input = shot.input(view);
            let with = draw(shot, &input, scenario);
            changed(&with, &change(shot, &input))
        };
        let seen = pair(shot, looking(GameId::Halo4, eye, d));
        let control = pair(shot, turned(GameId::Halo4, eye, d));
        eprintln!("{scenario}: light at {p:?} facing {d:?}: {seen} pixels; turned round {control}");
        assert!(control <= 4, "{scenario}: a light whose pool is out of view changed {control} pixels");
        best = best.max(seen);
    }
    best
}

/// `ca_warhouse`'s screen-space spots throw their gobos: from just behind each,
/// the picture with its gobo differs from the one with the gobo bound white.
#[test]
fn warhouse_gobos_change_the_picture() {
    let scenario = r"levels\multi\ca_warhouse\ca_warhouse";
    let Some(mut shot) = WorldShot::level(GameId::Halo4, scenario, None) else { return };
    let lights = halo4_lights(&shot, |light| light.definition.gobo.is_some() && light.screen_space);
    assert!(!lights.is_empty(), "{scenario}: no screen-space spot names a gobo");
    let white = TextureTable::constant(TextureKind::D2, [255; 4], SamplerState::LINEAR_CLAMP);
    let best = halo4_light_gate(&mut shot, scenario, &lights, &|shot, input| {
        shot.draw_changed(input, |frame| {
            bound_instead(frame, &["gobo_samplerTexture", "ps_dynamic_light_texture"], &white);
        })
    });
    assert!(best >= 100, "no camera saw a gobo change the picture (best {best} pixels)");
}

/// `ca_rattler`'s forward spot (an artistic spot that is not screen-space,
/// `RenderSpotlight`) changes the picture against the frame without it.
#[test]
fn rattler_forward_spots_change_the_picture() {
    let scenario = r"levels\dlc\ca_rattler\ca_rattler";
    let Some(mut shot) = WorldShot::level(GameId::Halo4, scenario, None) else { return };
    let lights = halo4_lights(&shot, draws_forward);
    assert!(!lights.is_empty(), "{scenario}: no forward spot");
    let forward = [StageId::ForwardLights, StageId::ForwardLightsSubtract];
    let best = halo4_light_gate(&mut shot, scenario, &lights, &|shot, input| {
        shot.draw_changed(input, |frame| frame.stages.stages.retain(|stage| !forward.contains(&stage.id)))
    });
    assert!(best >= 100, "no camera saw a forward spot change the picture (best {best} pixels)");
}

/// `ca_canyon`'s shadowed screen-space spots draw their maps: from just behind
/// each, the frame with its map differs from the one whose map is one value
/// everywhere.
#[test]
fn canyon_light_shadows_change_the_picture() {
    let scenario = r"levels\multi\ca_canyon\ca_canyon";
    let Some(mut shot) = WorldShot::level(GameId::Halo4, scenario, None) else { return };
    let lights = halo4_lights(&shot, |light| light.definition.shadows && light.screen_space);
    assert!(!lights.is_empty(), "{scenario}: no shadowed screen-space spot");
    let flat = TextureTable::constant(TextureKind::D2, [255; 4], SamplerState::point_clamp());
    let best = halo4_light_gate(&mut shot, scenario, &lights, &|shot, input| {
        shot.draw_changed(input, |frame| {
            bound_instead(frame, &["ps_shadow_depth_map_texture"], &flat);
        })
    });
    assert!(best >= 100, "no camera saw a lamp's shadow change the picture (best {best} pixels)");
}

// ------------------------------------------------------------- Halo 4 object shadows

const OBJECT_SHADOW: [StageId; 4] = [StageId::ShadowMap, StageId::ShadowBlurAcross, StageId::ShadowBlurDown, StageId::ShadowApply];

/// Views of `ca_gore_valley`'s shadow casters, from four units off and three
/// above.
fn gore_valley_caster_views(shot: &WorldShot) -> Vec<View> {
    let world = &shot.preview.world;
    let casters: Vec<[f32; 3]> = world.instances.iter()
        .filter(|(_, instance)| instance.object.is_some() && instance.tags.intersects(DrawableTags::SHADOW_CASTER))
        .map(|(_, instance)| world.assets.meshes[instance.mesh.0 as usize].desc.bounds.transformed(&instance.transform).center())
        .collect();
    let step = (casters.len() / 8).max(1);
    casters.into_iter().step_by(step).take(8).map(|[x, y, z]| view_at(GameId::Halo4, [x - 4.0, y, z + 3.0], 0.0, -0.6, SIZE)).collect()
}

/// `ca_gore_valley`'s crates and vehicles cast object shadows: a view at a
/// caster draws its map, blurs and apply between the mask's clear and the
/// static lighting.
#[test]
fn gore_valley_dresses_its_object_shadows() {
    let scenario = r"levels\multi\ca_gore_valley\ca_gore_valley";
    let Some(mut shot) = WorldShot::level(GameId::Halo4, scenario, None) else { return };
    let mut seen = 0;
    for view in gore_valley_caster_views(&shot) {
        let input = shot.input(view);
        let frame = shot.frame(&input);
        let (Some(map), Some(apply)) = (first_of(&frame, StageId::ShadowMap), last_of(&frame, StageId::ShadowApply)) else { continue };
        seen += 1;
        let clear = first_of(&frame, StageId::ShadowMaskClear).expect("the mask's clear");
        let lit = first_of(&frame, StageId::StaticLighting).expect("the static lighting");
        assert!(clear < map && map < apply && apply < lit, "{scenario}: clear {clear}, map {map}, apply {apply}, lighting {lit}");
        let blur = first_of(&frame, StageId::ShadowBlurAcross).or_else(|| first_of(&frame, StageId::ShadowBlurDown));
        assert!(blur.is_none_or(|blur| map < blur && blur < apply), "{scenario}: the blurs between the map and the apply");
    }
    assert!(seen > 0, "{scenario}: no view of a caster draws its shadow");
}

/// Cameras framing `ca_gore_valley`'s casters see their shadows change the
/// picture. The control: from high above looking at the sky, nothing.
#[test]
fn gore_valley_object_shadows_change_the_picture() {
    let scenario = r"levels\multi\ca_gore_valley\ca_gore_valley";
    let Some(mut shot) = WorldShot::level(GameId::Halo4, scenario, None) else { return };
    let mut best = 0;
    for view in gore_valley_caster_views(&shot) {
        let input = shot.input(view);
        if !has_any(&shot.frame(&input), &OBJECT_SHADOW) {
            continue;
        }
        let (with, without) = with_and_without(&mut shot, &input, &OBJECT_SHADOW, scenario);
        best = best.max(changed(&with, &without));
        let [x, y, z] = view.position;
        let sky = shot.input(view_at(GameId::Halo4, [x, y, z + 200.0], 0.0, 1.4, SIZE));
        let (with, without) = with_and_without(&mut shot, &sky, &OBJECT_SHADOW, scenario);
        let control = changed(&with, &without);
        assert!(control <= 4, "{scenario}: object shadows changed the sky by {control} pixels");
    }
    assert!(best >= 100, "no camera saw an object shadow change the picture (best {best} pixels)");
}

// ------------------------------------------------------------- start stills

/// A picture's brightness from its red, green and blue as the app shows them
/// (opaque): the mean, unless a quarter of it is white or the mean near white
/// (saturated), or the mean is near black (blank).
fn sane(luma: &[u8]) -> Result<f32, String> {
    let mean = luma.iter().map(|&l| f32::from(l)).sum::<f32>() / luma.len() as f32;
    let saturated = luma.iter().filter(|&&l| l >= 250).count() as f32 / luma.len() as f32;
    if saturated >= 0.25 || mean >= 230.0 {
        return Err(format!("saturated: {:.0}% of pixels at luma 250 or more, mean {mean:.1}", saturated * 100.0));
    }
    if mean <= 1.0 {
        return Err(format!("blank: mean {mean:.2}"));
    }
    Ok(mean)
}

fn luma(picture: &Picture) -> Vec<u8> {
    picture.ldr.as_chunks::<4>().0.iter()
        .map(|p| (0.2126 * f32::from(p[0]) + 0.7152 * f32::from(p[1]) + 0.0722 * f32::from(p[2])).round() as u8)
        .collect()
}

/// Each level's opening picture, as the app opens it, is neither white nor
/// black. The controls: an all-white and an all-black picture fail.
#[test]
fn level_start_stills_are_not_saturated() {
    assert!(sane(&[255; 1000]).is_err(), "control: a white picture fails");
    assert!(sane(&[0; 1000]).is_err(), "control: a black picture fails");
    let levels = [
        (GameId::Halo2, r"scenarios\solo\03a_oldmombasa\03a_oldmombasa"),
        (GameId::Halo2, r"scenarios\solo\06a_sentinelwalls\06a_sentinelwalls"),
        (GameId::HaloCe, r"levels\a30\a30"),
        (GameId::Halo3, r"levels\multi\guardian\guardian"),
        (GameId::HaloReach, r"levels\multi\30_settlement\30_settlement"),
        (GameId::Halo4, r"levels\multi\z11_valhalla\z11_valhalla"),
        (GameId::Halo2Amp, r"levels\sway\ca_relic\ca_relic"),
    ];
    let mut failures = Vec::new();
    for (game, scenario) in levels {
        let Some(mut shot) = WorldShot::level(game, scenario, None) else { continue };
        let input = opening_input(&shot);
        let picture = draw(&mut shot, &input, scenario);
        let shown = sane(&luma(&picture));
        eprintln!("{game:?} {scenario}: {shown:?}");
        if let Err(why) = shown {
            failures.push(format!("{scenario}: {why}"));
        }
    }
    assert!(failures.is_empty(), "start stills not sane: {failures:#?}");
}

/// The Halo 2 object flare gate: a flare that hangs on a kit level's object,
/// looked at from a few units out along its own forward and round it, changes
/// the picture. A level whose object flares no eye sees is not judged; one of
/// the levels must see one.
#[test]
fn halo2_object_flares_draw() {
    const H2_LEVELS: [&str; 4] = [
        r"scenarios\multi\turf\turf",
        r"scenarios\multi\elongation\elongation",
        r"scenarios\solo\06b_floodzone\06b_floodzone",
        r"scenarios\solo\03a_oldmombasa\03a_oldmombasa",
    ];
    let mut levels = 0;
    let mut best = 0;
    'levels: for scenario in H2_LEVELS {
        let Some(mut shot) = WorldShot::level(GameId::Halo2, scenario, None) else { continue };
        levels += 1;
        shot.advance_to(0.5);
        let flares: Vec<([f32; 3], [f32; 3])> =
            shot.preview.world.sim.effects.flares.iter().filter(|flare| flare.object.is_some()).map(|flare| (flare.input.position, flare.input.forward)).collect();
        eprintln!("{scenario}: {} object flares", flares.len());
        for &(position, forward) in flares.iter().take(8) {
            for direction in [forward, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]] {
                for distance in [2.0f32, 4.0] {
                    let eye = std::array::from_fn(|axis| position[axis] + direction[axis] * distance);
                    let input = shot.input(looking(GameId::Halo2, eye, direction.map(|axis| -axis)));
                    if !has_any(&shot.frame(&input), &[StageId::Flares]) {
                        continue;
                    }
                    let (with, without) = with_and_without(&mut shot, &input, &[StageId::FlareCount, StageId::Flares], scenario);
                    best = best.max(changed(&with, &without));
                    if best > 20 {
                        break 'levels;
                    }
                }
            }
        }
    }
    if levels > 0 {
        assert!(best > 20, "no Halo 2 object's flare changed the picture (best {best} pixels)");
    }
}
