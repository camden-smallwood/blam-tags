//! [`HALO4_LOAD`] and [`H2A_LOAD`]: the parts of a Halo 4 or Halo 2 Anniversary
//! multiplayer world, each built beside the others, and the frame over all of
//! them.
//!
//! The order of the lists is part of the picture: of two rows that sort alike,
//! the one of the earlier layer draws first.

use blam_sim::decorators::decorator_bake::{PlacedDecorators, PlacedSet, baked_light, decorator_patch_bake};
use blam_sim::decorators::decorator_placement_reach::shown_placements;
use blam_sim::decorators::decorator_set_patch::DECORATOR_SET_GROUP;
use blam_sim::decorators::decorator_tag_definitions::DecoratorSetDefinition;
use blam_tags_definitions::runtime::TagReference;

use crate::decorators::decorator_layer::DecoratorLayer;
use crate::decorators::decorators_halo4::H4DecoratorPass;
use crate::effects::decals::DecalLayer;
use crate::effects::decals_halo4::H4DecalRules;
use crate::effects::effect_feed::EffectLayer;
use crate::effects::effect_scenery::{EffectFeatures, effect_features};
use crate::main::preview_load::{GameLoad, LayerOutput, LayerOutputs, LayerSpec, LoadCx, LoadError, SceneBase, ScenePart};
use crate::objects::antennas::antenna_layer;
use crate::render::render_flares::FlareFeature;
use crate::render::render_game_frame::GameFrame;
use crate::render::render_light_cones_halo4::H4LightCones;
use crate::render::render_lights_halo4::forward::H4ForwardLights;
use crate::render::render_lights_halo4::screen::H4ScreenLights;
use crate::render::render_object_imposters::ObjectImposters;
use crate::render::render_object_layer::ObjectLayer;
use crate::render::render_objects_halo4::H4ModelRules;
use crate::render::render_patchy_fog_halo4::H4PatchyDraw;
use crate::render::render_scene::Scene;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_structure::{StructureDresser, StructureLayer};
use crate::render::render_structure_halo4::H4StructureRules;
use crate::render::render_water::WaterFeature;
use crate::render::render_world::WorldKind;
use crate::render::views::render_player_view_halo4::{Halo4Frame, Halo4Layers};
use crate::sky_atm::light_shafts_halo4::H4LightShafts;
use crate::sky_atm::screen_fog::ScreenFog;
use crate::structures::structure_instance_imposters::{ImposterRules, InstanceImposters};

/// The loader of Halo 4.
pub static HALO4_LOAD: Halo4Load = Halo4Load;
/// The loader of Halo 2 Anniversary's multiplayer: the same parts, whose rules
/// know the game.
pub static H2A_LOAD: Halo4Load = Halo4Load;

pub struct Halo4Load;

const STRUCTURE: &str = "structure";
const OBJECTS: &str = "objects";
const SKIES: &str = "skies";
const OBJECT_IMPOSTERS: &str = "object imposters";
const FLARES: &str = "flares";
const LIGHTS: &str = "lights";
const WATER: &str = "water";
const SCREEN_FOG: &str = "screen fog";
const DECORATORS: &str = "decorators";
const DECALS: &str = "decals";
const INSTANCE_IMPOSTERS: &str = "instance imposters";
const LIGHT_CONES: &str = "light cones";
const ANTENNAS: &str = "antennas";
const EFFECTS: &str = "effects";
const PATCHY_FOG: &str = "patchy fog";
const SHAFTS: &str = "shafts";

static LEVEL_LAYERS: [LayerSpec; 16] = [
    LayerSpec { name: STRUCTURE, needs: &[], build: structure },
    LayerSpec { name: OBJECTS, needs: &[], build: |cx| objects(cx, false) },
    LayerSpec { name: SKIES, needs: &[], build: |cx| objects(cx, true) },
    LayerSpec { name: OBJECT_IMPOSTERS, needs: &[], build: object_imposters },
    LayerSpec { name: FLARES, needs: &[], build: |cx| layer(|sink| FlareFeature::load(cx, sink)) },
    LayerSpec { name: LIGHTS, needs: &[], build: lights },
    LayerSpec { name: WATER, needs: &[], build: |cx| layer(|sink| WaterFeature::load(cx, sink)) },
    LayerSpec { name: SCREEN_FOG, needs: &[], build: |cx| layer(|sink| ScreenFog::load(cx, sink)) },
    LayerSpec { name: DECORATORS, needs: &[], build: decorators },
    LayerSpec { name: DECALS, needs: &[STRUCTURE], build: decals },
    LayerSpec { name: INSTANCE_IMPOSTERS, needs: &[STRUCTURE], build: instance_imposters },
    LayerSpec { name: LIGHT_CONES, needs: &[], build: |cx| layer(|sink| H4LightCones::load(cx, sink)) },
    LayerSpec { name: ANTENNAS, needs: &[], build: |cx| layer(|sink| Ok(antenna_layer(cx, sink))) },
    LayerSpec { name: EFFECTS, needs: &[], build: effects },
    LayerSpec { name: PATCHY_FOG, needs: &[], build: |cx| layer(|sink| H4PatchyDraw::load(cx, sink)) },
    LayerSpec { name: SHAFTS, needs: &[], build: |cx| layer(|sink| H4LightShafts::load(cx, sink)) },
];

static OBJECT_LAYERS: [LayerSpec; 7] = [
    LayerSpec { name: OBJECTS, needs: &[], build: |cx| objects(cx, false) },
    LayerSpec { name: OBJECT_IMPOSTERS, needs: &[], build: object_imposters },
    LayerSpec { name: ANTENNAS, needs: &[], build: |cx| layer(|sink| Ok(antenna_layer(cx, sink))) },
    LayerSpec { name: EFFECTS, needs: &[], build: effects },
    LayerSpec { name: FLARES, needs: &[], build: |cx| layer(|sink| FlareFeature::load(cx, sink)) },
    LayerSpec { name: LIGHTS, needs: &[], build: lights },
    LayerSpec { name: DECORATORS, needs: &[], build: decorators },
];

impl GameLoad for Halo4Load {
    fn layers(&self, kind: WorldKind) -> &'static [LayerSpec] {
        match kind {
            WorldKind::Level => &LEVEL_LAYERS,
            WorldKind::Object => &OBJECT_LAYERS,
        }
    }

    fn finish(&self, cx: &LoadCx<'_>, scene: &mut Scene, mut outputs: LayerOutputs) -> Result<Box<dyn GameFrame>, LoadError> {
        let Lights { mut screen, mut forward } = outputs.take(LIGHTS).unwrap_or_default();
        if let Some(lights) = &mut screen {
            // Keep forward spots in the same additive/subtractive ordering
            // as screen lights. Both layers now have their final scene IDs.
            if let Some(spots) = forward.take() {
                lights.set_forward(&spots, cx.effects);
            }
            lights.finish_casters(cx, scene)?;
        }
        let layers = Halo4Layers {
            structure: outputs.take(STRUCTURE),
            objects: outputs.take(OBJECTS),
            skies: outputs.take(SKIES),
            object_imposters: outputs.take(OBJECT_IMPOSTERS),
            flares: outputs.take(FLARES),
            screen_lights: screen,
            forward_lights: forward,
            water: outputs.take(WATER),
            screen_fog: outputs.take(SCREEN_FOG),
            decorators: outputs.take(DECORATORS),
            decals: outputs.take(DECALS),
            instance_imposters: outputs.take(INSTANCE_IMPOSTERS),
            light_cones: outputs.take(LIGHT_CONES),
            antennas: outputs.take::<EffectLayer>(ANTENNAS),
            effects: outputs.take::<Effects>(EFFECTS).map(|effects| effects.0),
            patchy_fog: outputs.take(PATCHY_FOG),
            shafts: outputs.take(SHAFTS),
        };
        Ok(Box::new(Halo4Frame::new(cx, scene, layers)?))
    }
}

/// A part from what one feature puts into an empty scene. `None`: the world has
/// nothing of it.
fn layer<T: LayerOutput>(build: impl FnOnce(&mut SceneSink) -> Result<Option<T>, LoadError>) -> Result<ScenePart, LoadError> {
    let mut sink = SceneSink::default();
    let output = build(&mut sink)?;
    Ok(sink.into_part(output.map(|output| Box::new(output) as Box<dyn LayerOutput>)))
}

fn structure(cx: &LoadCx<'_>) -> Result<ScenePart, LoadError> {
    let rules = H4StructureRules { game: cx.known_game()? };
    layer(|sink| StructureDresser { rules }.dress(cx, sink).map(Some))
}

/// Placed objects, or with `sky` the scenario's skies and what hangs on them.
/// An opened decorator set is no object: its layer draws it.
fn objects(cx: &LoadCx<'_>, sky: bool) -> Result<ScenePart, LoadError> {
    if opened_decorator_set(cx).is_some() {
        return layer::<ObjectLayer<H4ModelRules>>(|_| Ok(None));
    }
    let (sink, output) = ObjectLayer::build(cx, H4ModelRules { game: cx.known_game()? }, sky)?;
    Ok(sink.into_part(Some(Box::new(output))))
}

/// The level's sets, or the one opened alone. Halo 2 Anniversary draws none in
/// a level: its frame has no call for them (Sapien 0x140BEC5C0, tag_test
/// 0x1408F6A60).
fn decorators(cx: &LoadCx<'_>) -> Result<ScenePart, LoadError> {
    let pass = H4DecoratorPass { game: cx.known_game()? };
    let patch = opened_decorator_set(cx).map(|set| decorator_patch(cx, set));
    let level = cx.level.filter(|_| cx.tags.rules().decorators.placed);
    layer(|sink| {
        let placed = level.map(|level| &level.assembly.decorators).or(patch.as_ref());
        placed.map(|placed| DecoratorLayer::build(cx, sink, pass, placed)).transpose()
    })
}

/// The decorator set that was opened: the only material of its patch names it.
fn opened_decorator_set(cx: &LoadCx<'_>) -> Option<TagReference> {
    let material = cx.object?.mesh.as_deref()?.materials.first()?;
    let of_a_set = material.shader_group == u32::from_be_bytes(DECORATOR_SET_GROUP);
    of_a_set.then(|| TagReference { group: Some(material.shader_group), path: material.shader_path.clone() })
}

/// The set strewn over a patch of ground, packed as in a level, so that a page
/// and a level draw it alike.
fn decorator_patch(cx: &LoadCx<'_>, tag: TagReference) -> PlacedDecorators {
    let definition = cx.tags.noted(cx.tags.runtime::<DecoratorSetDefinition>(&tag, &()));
    let placements = definition.as_deref().map(|set| shown_placements(set, *cx.decorators)).unwrap_or_default();
    let light = baked_light().map(|channel| channel * cx.decorators.light);
    decorator_patch_bake(PlacedSet { tag: Some(tag), definition }, &placements, cx.tags.rules().decorators, light)
}

fn decals(cx: &LoadCx<'_>) -> Result<ScenePart, LoadError> {
    let rules = H4DecalRules { game: cx.known_game()? };
    layer(|sink| cx.level.map(|level| DecalLayer::build(cx, sink, rules, &level.assembly.decals)).transpose())
}

/// Each piece gives way to its own stand-in by its own distance (Halo 4 Sapien
/// 0x140B44CA0), which the level's throttle scales. The baked light is laid
/// without exposure, and rain is nothing these games know.
fn imposter_rules(cx: &LoadCx<'_>) -> Result<ImposterRules, LoadError> {
    Ok(ImposterRules {
        game: cx.known_game()?,
        per_piece: true,
        exposure_stops: false,
        wetness: false,
        lod_modifier: cx.level.and_then(|level| level.throttles.set.instance_lod_scale).unwrap_or(1.0),
    })
}

fn instance_imposters(cx: &LoadCx<'_>) -> Result<ScenePart, LoadError> {
    let rules = imposter_rules(cx)?;
    layer(|sink| cx.output::<StructureLayer>(STRUCTURE).map(|structure| InstanceImposters::build(cx, sink, rules, structure)).transpose())
}

fn object_imposters(cx: &LoadCx<'_>) -> Result<ScenePart, LoadError> {
    let rules = imposter_rules(cx)?;
    layer(|sink| ObjectImposters::build(cx, sink, rules))
}

/// Lights over the finished picture, and spotlights that draw what they touch
/// again. Both name rows of one part.
#[derive(Default)]
struct Lights {
    screen: Option<H4ScreenLights>,
    forward: Option<H4ForwardLights>,
}

impl LayerOutput for Lights {
    fn rebase(&mut self, at: SceneBase) {
        if let Some(screen) = &mut self.screen {
            screen.rebase(at);
        }
        if let Some(forward) = &mut self.forward {
            forward.rebase(at);
        }
    }
}

fn lights(cx: &LoadCx<'_>) -> Result<ScenePart, LoadError> {
    layer(|sink| Ok(Some(Lights { screen: H4ScreenLights::load(cx, sink)?, forward: H4ForwardLights::load(cx, sink)? })))
}

/// Particles, trails, cheap particles and distortion name rows of one part.
struct Effects(EffectFeatures);

impl LayerOutput for Effects {
    fn rebase(&mut self, at: SceneBase) {
        let EffectFeatures { particles, trails, cheap, distortion, native_particles, native_trails } = &mut self.0;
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
        if let Some(particles) = native_particles {
            particles.rebase(at);
        }
        if let Some(trails) = native_trails {
            trails.rebase(at);
        }
    }
}

fn effects(cx: &LoadCx<'_>) -> Result<ScenePart, LoadError> {
    layer(|sink| effect_features(cx, sink).map(|features| Some(Effects(features))))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A layer is merged after those it reads, or their ids would not be known.
    #[test]
    fn a_layer_stands_after_what_it_needs() {
        for kind in [WorldKind::Level, WorldKind::Object] {
            let layers = HALO4_LOAD.layers(kind);
            for (at, layer) in layers.iter().enumerate() {
                let before: Vec<_> = layers[..at].iter().map(|layer| layer.name).collect();
                assert!(!before.contains(&layer.name), "{} is listed twice", layer.name);
                assert!(layer.needs.iter().all(|needed| before.contains(needed)), "{} reads a later layer", layer.name);
            }
        }
    }
}
