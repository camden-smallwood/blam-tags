//! The Halo 3 and ODST layer recipe. Layer order also breaks draw-sort ties.

use blam_sim::decorators::decorator_bake::{PlacedDecorators, PlacedSet, baked_light, decorator_patch_bake};
use blam_sim::decorators::decorator_placement_reach::scatter;
use blam_sim::decorators::decorator_rules::DecoratorRules;
use blam_sim::decorators::decorator_set_patch::DECORATOR_SET_GROUP;
use blam_sim::decorators::decorator_tag_definitions::DecoratorSetDefinition;
use blam_tags::game::GameId;
use blam_tags_definitions::runtime::TagReference;

use crate::decorators::decorator_layer::DecoratorLayer;
use crate::decorators::decorators::Halo3DecoratorPass;
use crate::effects::decals::{DecalLayer, Halo3DecalRules};
use crate::effects::effect_scenery::{EffectFeatures, effect_features};
use crate::effects::weather::Halo3Weather;
use crate::main::preview_load::{GameLoad, LayerOutput, LayerOutputs, LayerSpec, LoadCx, LoadError, SceneBase, ScenePart};
use crate::objects::antennas::antenna_layer;
use crate::render::render_flares::FlareFeature;
use crate::render::render_game_frame::GameFrame;
use crate::render::render_lights::Halo3Lights;
use crate::render::render_object_layer::ObjectLayer;
use crate::render::render_objects_halo3::Halo3ModelRules;
use crate::render::render_patchy_fog::PatchyFog;
use crate::render::render_scene::Scene;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_structure::{Halo3StructureRules, StructureDresser};
use crate::render::render_water::WaterFeature;
use crate::render::render_world::WorldKind;
use crate::render::views::render_player_view::{Halo3Frame, Halo3Layers};

pub static HALO3_LOAD: Halo3Load = Halo3Load;

pub struct Halo3Load;

const STRUCTURE: &str = "structure";
const OBJECTS: &str = "objects";
const SKIES: &str = "skies";
const WATER: &str = "water";
const DECALS: &str = "decals";
const DECORATORS: &str = "decorators";
const PATCHY_FOG: &str = "patchy fog";
const ANTENNAS: &str = "antennas";
const EFFECTS: &str = "effects";
const WEATHER: &str = "weather";
const FLARES: &str = "flares";
const LIGHTS: &str = "lights";

static LEVEL_LAYERS: [LayerSpec; 12] = [
    LayerSpec { name: STRUCTURE, needs: &[], build: structure },
    LayerSpec { name: OBJECTS, needs: &[], build: |cx| objects(cx, false) },
    LayerSpec { name: SKIES, needs: &[], build: |cx| objects(cx, true) },
    LayerSpec { name: WATER, needs: &[], build: |cx| layer(|sink| WaterFeature::load(cx, sink)) },
    LayerSpec { name: DECALS, needs: &[STRUCTURE], build: decals },
    LayerSpec { name: DECORATORS, needs: &[], build: decorators },
    LayerSpec { name: PATCHY_FOG, needs: &[], build: |cx| layer(|sink| PatchyFog::load(cx, sink)) },
    LayerSpec { name: ANTENNAS, needs: &[], build: |cx| layer(|sink| Ok(antenna_layer(cx, sink))) },
    LayerSpec { name: EFFECTS, needs: &[], build: effects },
    LayerSpec { name: WEATHER, needs: &[], build: |cx| layer(|sink| Halo3Weather::load(cx, sink)) },
    LayerSpec { name: FLARES, needs: &[], build: |cx| layer(|sink| FlareFeature::load(cx, sink)) },
    LayerSpec { name: LIGHTS, needs: &[], build: |cx| layer(|sink| Halo3Lights::load(cx, sink)) },
];

static OBJECT_LAYERS: [LayerSpec; 6] = [
    LayerSpec { name: OBJECTS, needs: &[], build: |cx| objects(cx, false) },
    LayerSpec { name: ANTENNAS, needs: &[], build: |cx| layer(|sink| Ok(antenna_layer(cx, sink))) },
    LayerSpec { name: EFFECTS, needs: &[], build: effects },
    LayerSpec { name: FLARES, needs: &[], build: |cx| layer(|sink| FlareFeature::load(cx, sink)) },
    LayerSpec { name: LIGHTS, needs: &[], build: |cx| layer(|sink| Halo3Lights::load(cx, sink)) },
    LayerSpec { name: DECORATORS, needs: &[], build: decorators },
];

pub(super) fn is_odst(cx: &LoadCx<'_>) -> bool {
    cx.game == Some(GameId::Halo3Odst)
}

impl GameLoad for Halo3Load {
    fn layers(&self, kind: WorldKind) -> &'static [LayerSpec] {
        match kind {
            WorldKind::Level => &LEVEL_LAYERS,
            WorldKind::Object => &OBJECT_LAYERS,
        }
    }

    fn finish(&self, cx: &LoadCx<'_>, scene: &mut Scene, mut outputs: LayerOutputs) -> Result<Box<dyn GameFrame>, LoadError> {
        let layers = Halo3Layers {
            structure: outputs.take(STRUCTURE),
            objects: outputs.take(OBJECTS),
            skies: outputs.take(SKIES),
            water: outputs.take(WATER),
            decals: outputs.take(DECALS),
            decorators: outputs.take(DECORATORS),
            patchy_fog: outputs.take(PATCHY_FOG),
            antennas: outputs.take(ANTENNAS),
            effects: outputs.take::<Effects>(EFFECTS).map(|effects| effects.0),
            weather: outputs.take(WEATHER),
            flares: outputs.take(FLARES),
            lights: outputs.take(LIGHTS),
        };
        Ok(Box::new(Halo3Frame::new(cx, scene, layers)?))
    }
}

fn layer<T: LayerOutput>(build: impl FnOnce(&mut SceneSink) -> Result<Option<T>, LoadError>) -> Result<ScenePart, LoadError> {
    let mut sink = SceneSink::default();
    let output = build(&mut sink)?;
    Ok(sink.into_part(output.map(|output| Box::new(output) as Box<dyn LayerOutput>)))
}

fn structure(cx: &LoadCx<'_>) -> Result<ScenePart, LoadError> {
    layer(|sink| StructureDresser { rules: Halo3StructureRules { odst: is_odst(cx) } }.dress(cx, sink).map(Some))
}

fn objects(cx: &LoadCx<'_>, sky: bool) -> Result<ScenePart, LoadError> {
    if opened_decorator_set(cx).is_some() {
        return Ok(SceneSink::default().into_part(None));
    }
    let (sink, output) = ObjectLayer::build(cx, Halo3ModelRules { odst: is_odst(cx) }, sky)?;
    Ok(sink.into_part(Some(Box::new(output))))
}

fn decals(cx: &LoadCx<'_>) -> Result<ScenePart, LoadError> {
    layer(|sink| cx.level.map(|level| DecalLayer::build(cx, sink, Halo3DecalRules { odst: is_odst(cx) }, &level.assembly.decals)).transpose())
}

fn decorators(cx: &LoadCx<'_>) -> Result<ScenePart, LoadError> {
    let odst = is_odst(cx);
    let patch = opened_decorator_set(cx).map(|tag| decorator_patch(cx, tag, odst));
    layer(|sink| {
        let placed = cx.level.map(|level| &level.assembly.decorators).or(patch.as_ref());
        placed.map(|placed| DecoratorLayer::build(cx, sink, Halo3DecoratorPass { odst }, placed)).transpose()
    })
}

fn opened_decorator_set(cx: &LoadCx<'_>) -> Option<TagReference> {
    let material = cx.object?.mesh.as_deref()?.materials.first()?;
    let group = u32::from_be_bytes(DECORATOR_SET_GROUP);
    (material.shader_group == group).then(|| TagReference { group: Some(group), path: material.shader_path.clone() })
}

fn decorator_patch(cx: &LoadCx<'_>, tag: TagReference, odst: bool) -> PlacedDecorators {
    let definition = cx.tags.noted(cx.tags.runtime::<DecoratorSetDefinition>(&tag, &()));
    let placements = definition.as_deref().map(|set| scatter(set, *cx.decorators)).unwrap_or_default();
    let light = baked_light().map(|channel| channel * cx.decorators.light);
    let rules = if odst { &DecoratorRules::ODST } else { &DecoratorRules::HALO3 };
    decorator_patch_bake(PlacedSet { tag: Some(tag), definition }, &placements, rules, light)
}

struct Effects(EffectFeatures);

impl LayerOutput for Effects {
    fn rebase(&mut self, at: SceneBase) {
        let EffectFeatures { particles, trails, cheap, distortion, .. } = &mut self.0;
        if let Some(particles) = particles {
            particles.rebase(at);
        }
        if let Some(trails) = trails {
            trails.rebase(at);
        }
        if let Some(cheap) = cheap {
            cheap.rebase(at);
        }
        if let Some(distortion) = distortion {
            distortion.rebase(at);
        }
    }
}

fn effects(cx: &LoadCx<'_>) -> Result<ScenePart, LoadError> {
    layer(|sink| effect_features(cx, sink).map(|features| Some(Effects(features))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::world_shot::WorldShot;
    use crate::render::render_layer_filter::Layer;
    use blam_sim::game::game_rules::GameRules;
    use blam_sim::render::render_cameras::{default_horizontal_fov_degrees, game_vertical_fov};

    #[test]
    fn both_games_share_the_level_and_object_recipes() {
        use crate::render::views::{Look, game_load};
        for kind in [WorldKind::Level, WorldKind::Object] {
            let halo3 = game_load(Some(GameId::Halo3), Look::Game).layers(kind);
            let odst = game_load(Some(GameId::Halo3Odst), Look::Game).layers(kind);
            assert!(std::ptr::eq(halo3, odst));
            for (at, layer) in halo3.iter().enumerate() {
                let before = &halo3[..at];
                assert!(before.iter().all(|other| other.name != layer.name));
                assert!(layer.needs.iter().all(|need| before.iter().any(|other| other.name == *need)));
            }
        }
    }

    #[test]
    fn riverworld_man_cannon_shafts_draw_as_the_camera_pitches_up() {
        let game = GameId::Halo3;
        let Some(mut shot) = WorldShot::level(game, r"levels\multi\riverworld\riverworld", None) else { return };
        let size = [1230, 784];
        let mut camera = shot.opening_camera();
        camera.position.x = 81.73;
        camera.position.y = -144.22;
        camera.position.z = 3.91;
        camera.fov_y = game_vertical_fov(game, default_horizontal_fov_degrees(game), size[0] as f32 / size[1] as f32);
        let rules = GameRules::of(Some(game)).camera;
        let mut particle_pixels = |yaw, pitch| {
            camera.yaw = yaw;
            camera.pitch = pitch;
            let mut input = shot.input(camera.view(rules, size));
            let with = shot.draw(&input);
            input.layers = input.layers.without(Layer::Particles);
            let without = shot.draw(&input);
            with.ldr.chunks_exact(4).zip(without.ldr.chunks_exact(4)).filter(|(a, b)| {
                a[..3].iter().zip(&b[..3]).map(|(&a, &b)| u32::from(a.abs_diff(b))).sum::<u32>() > 30
            }).count()
        };
        let low = particle_pixels(1.63, -0.22);
        let high = particle_pixels(1.63, -0.13);
        let behind = particle_pixels(1.63 + std::f32::consts::PI, -0.13);
        assert!(low > 20_000, "lower pitch: {low}");
        assert!(high > 20_000, "higher pitch: {high}");
        assert!(behind < 2_000, "turned around: {behind}");
    }
}
