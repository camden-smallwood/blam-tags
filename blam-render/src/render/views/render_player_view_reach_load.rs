//! [`REACH_LOAD`]: the parts of a Halo: Reach world, each built beside the
//! others, and the frame over all of them.
//!
//! The order of the lists is part of the picture: of two rows that sort alike,
//! the one of the earlier layer draws first.

use blam_sim::decorators::decorator_bake::{PlacedDecorators, PlacedSet, baked_light, decorator_patch_bake};
use blam_sim::decorators::decorator_placement_reach::shown_placements;
use blam_sim::decorators::decorator_rules::DecoratorRules;
use blam_sim::decorators::decorator_set_patch::DECORATOR_SET_GROUP;
use blam_sim::decorators::decorator_tag_definitions::DecoratorSetDefinition;
use blam_tags::game::GameId;
use blam_tags_definitions::runtime::TagReference;

use crate::decorators::decorator_layer::DecoratorLayer;
use crate::decorators::decorators_reach::ReachDecoratorPass;
use crate::effects::decals::{DecalLayer, ReachDecalRules};
use crate::effects::decals_reach::EffectDecalLayer;
use crate::effects::effect_feed::EffectLayer;
use crate::effects::effect_scenery::{EffectFeatures, effect_features};
use crate::effects::rain_reach::ReachRain;
use crate::main::preview_load::{GameLoad, LayerOutput, LayerOutputs, LayerSpec, LoadCx, LoadError, SceneBase, ScenePart};
use crate::objects::antennas::antenna_layer;
use crate::render::render_flares::FlareFeature;
use crate::render::render_game_frame::GameFrame;
use crate::render::render_lights_reach::ReachLights;
use crate::render::render_object_imposters::ObjectImposters;
use crate::render::render_object_layer::ObjectLayer;
use crate::render::render_objects_reach::ReachModelRules;
use crate::render::render_patchy_fog::PatchyFog;
use crate::render::render_planar_fog_reach::ReachPlanarFogs;
use crate::render::render_scene::Scene;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_structure::{StructureLayer, structure_lod_modifier};
use crate::render::render_visibility_reach::hidden_groups;
use crate::render::render_structure_reach::reach_structure;
use crate::render::render_water::WaterFeature;
use crate::render::render_world::WorldKind;
use crate::render::views::render_player_view_reach::{ReachFrame, ReachLayers};
use crate::sky_atm::screen_fog::ScreenFog;
use crate::structures::structure_instance_imposters::{ImposterRules, InstanceImposters};

/// The loader of Halo: Reach.
pub static REACH_LOAD: ReachLoad = ReachLoad;

pub struct ReachLoad;

const STRUCTURE: &str = "structure";
const OBJECTS: &str = "objects";
const SKIES: &str = "skies";
const SCREEN_FOG: &str = "screen fog";
const PLANAR_FOG: &str = "planar fog";
const PATCHY_FOG: &str = "patchy fog";
const DECORATORS: &str = "decorators";
const INSTANCE_IMPOSTERS: &str = "instance imposters";
const OBJECT_IMPOSTERS: &str = "object imposters";
const DECALS: &str = "decals";
const EFFECT_DECALS: &str = "effect decals";
const WATER: &str = "water";
const RAIN: &str = "rain";
const ANTENNAS: &str = "antennas";
const EFFECTS: &str = "effects";
const FLARES: &str = "flares";
const LIGHTS: &str = "lights";

static LEVEL_LAYERS: [LayerSpec; 17] = [
    LayerSpec { name: STRUCTURE, needs: &[], build: structure },
    LayerSpec { name: OBJECTS, needs: &[], build: |cx| objects(cx, false) },
    LayerSpec { name: SKIES, needs: &[], build: |cx| objects(cx, true) },
    LayerSpec { name: SCREEN_FOG, needs: &[], build: |cx| layer(|sink| ScreenFog::load(cx, sink)) },
    LayerSpec { name: PLANAR_FOG, needs: &[], build: |cx| layer(|sink| ReachPlanarFogs::load(cx, sink)) },
    LayerSpec { name: PATCHY_FOG, needs: &[], build: |cx| layer(|sink| PatchyFog::load(cx, sink)) },
    LayerSpec { name: DECORATORS, needs: &[], build: decorators },
    LayerSpec { name: INSTANCE_IMPOSTERS, needs: &[STRUCTURE], build: instance_imposters },
    LayerSpec { name: OBJECT_IMPOSTERS, needs: &[], build: object_imposters },
    LayerSpec { name: DECALS, needs: &[STRUCTURE], build: decals },
    LayerSpec { name: EFFECT_DECALS, needs: &[], build: |cx| layer(|sink| EffectDecalLayer::build(cx, sink)) },
    LayerSpec { name: WATER, needs: &[], build: |cx| layer(|sink| WaterFeature::load(cx, sink)) },
    LayerSpec { name: RAIN, needs: &[], build: |cx| layer(|sink| ReachRain::load(cx, sink)) },
    LayerSpec { name: ANTENNAS, needs: &[], build: |cx| layer(|sink| Ok(antenna_layer(cx, sink))) },
    LayerSpec { name: EFFECTS, needs: &[], build: effects },
    LayerSpec { name: FLARES, needs: &[], build: |cx| layer(|sink| FlareFeature::load(cx, sink)) },
    LayerSpec { name: LIGHTS, needs: &[], build: |cx| layer(|sink| ReachLights::load(cx, sink)) },
];

static OBJECT_LAYERS: [LayerSpec; 7] = [
    LayerSpec { name: OBJECTS, needs: &[], build: |cx| objects(cx, false) },
    LayerSpec { name: OBJECT_IMPOSTERS, needs: &[], build: object_imposters },
    LayerSpec { name: ANTENNAS, needs: &[], build: |cx| layer(|sink| Ok(antenna_layer(cx, sink))) },
    LayerSpec { name: EFFECTS, needs: &[], build: effects },
    LayerSpec { name: FLARES, needs: &[], build: |cx| layer(|sink| FlareFeature::load(cx, sink)) },
    LayerSpec { name: LIGHTS, needs: &[], build: |cx| layer(|sink| ReachLights::load(cx, sink)) },
    LayerSpec { name: DECORATORS, needs: &[], build: decorators },
];

impl GameLoad for ReachLoad {
    fn layers(&self, kind: WorldKind) -> &'static [LayerSpec] {
        match kind {
            WorldKind::Level => &LEVEL_LAYERS,
            WorldKind::Object => &OBJECT_LAYERS,
        }
    }

    fn finish(&self, cx: &LoadCx<'_>, scene: &mut Scene, mut outputs: LayerOutputs) -> Result<Box<dyn GameFrame>, LoadError> {
        let layers = ReachLayers {
            structure: outputs.take(STRUCTURE),
            objects: outputs.take(OBJECTS),
            skies: outputs.take(SKIES),
            screen_fog: outputs.take(SCREEN_FOG),
            planar_fog: outputs.take(PLANAR_FOG),
            patchy_fog: outputs.take(PATCHY_FOG),
            decorators: outputs.take(DECORATORS),
            instance_imposters: outputs.take(INSTANCE_IMPOSTERS),
            object_imposters: outputs.take(OBJECT_IMPOSTERS),
            decals: outputs.take(DECALS),
            effect_decals: outputs.take(EFFECT_DECALS),
            water: outputs.take(WATER),
            rain: outputs.take(RAIN),
            antennas: outputs.take::<EffectLayer>(ANTENNAS),
            effects: outputs.take::<Effects>(EFFECTS).map(|effects| effects.0),
            flares: outputs.take(FLARES),
            lights: outputs.take(LIGHTS),
        };
        Ok(Box::new(ReachFrame::new(cx, scene, layers)?))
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
    layer(|sink| reach_structure(cx, sink).map(Some))
}

/// Placed objects, or with `sky` the scenario's skies and what hangs on them.
/// An opened decorator set is no object: its layer draws it.
fn objects(cx: &LoadCx<'_>, sky: bool) -> Result<ScenePart, LoadError> {
    if opened_decorator_set(cx).is_some() {
        return layer::<ObjectLayer<ReachModelRules>>(|_| Ok(None));
    }
    let (sink, output) = ObjectLayer::build(cx, ReachModelRules { world: cx.kind }, sky)?;
    Ok(sink.into_part(Some(Box::new(output))))
}

/// The level's sets, or the one opened alone.
fn decorators(cx: &LoadCx<'_>) -> Result<ScenePart, LoadError> {
    let patch = opened_decorator_set(cx).map(|set| decorator_patch(cx, set));
    layer(|sink| {
        let placed = cx.level.map(|level| &level.assembly.decorators).or(patch.as_ref());
        placed.map(|placed| DecoratorLayer::build(cx, sink, ReachDecoratorPass, placed)).transpose()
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
    decorator_patch_bake(PlacedSet { tag: Some(tag), definition }, &placements, &DecoratorRules::REACH, light)
}

fn decals(cx: &LoadCx<'_>) -> Result<ScenePart, LoadError> {
    layer(|sink| cx.level.map(|level| DecalLayer::build(cx, sink, ReachDecalRules, &level.assembly.decals)).transpose())
}

/// Reach's stand-ins: one page for a whole piece, exposed with the view, wet in
/// the rain. The level's throttle scales their distances with everybody's.
fn imposter_rules(cx: &LoadCx<'_>) -> ImposterRules {
    ImposterRules {
        game: GameId::HaloReach,
        per_piece: false,
        exposure_stops: true,
        wetness: true,
        lod_modifier: cx.level.map_or(1.0, structure_lod_modifier),
        hidden_groups: cx.level.map_or(0, |level| hidden_groups(&level.throttles.set.flags)),
    }
}

fn instance_imposters(cx: &LoadCx<'_>) -> Result<ScenePart, LoadError> {
    layer(|sink| cx.output::<StructureLayer>(STRUCTURE).map(|structure| InstanceImposters::build(cx, sink, imposter_rules(cx), structure)).transpose())
}

fn object_imposters(cx: &LoadCx<'_>) -> Result<ScenePart, LoadError> {
    layer(|sink| ObjectImposters::build(cx, sink, imposter_rules(cx)))
}

/// Particles, trails, cheap particles and distortion name rows of one part.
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

    /// A layer is merged after those it reads, or their ids would not be known.
    #[test]
    fn a_layer_stands_after_what_it_needs() {
        for kind in [WorldKind::Level, WorldKind::Object] {
            let layers = REACH_LOAD.layers(kind);
            for (at, layer) in layers.iter().enumerate() {
                let before: Vec<_> = layers[..at].iter().map(|layer| layer.name).collect();
                assert!(!before.contains(&layer.name), "{} is listed twice", layer.name);
                assert!(layer.needs.iter().all(|needed| before.contains(needed)), "{} reads a later layer", layer.name);
            }
        }
    }
}
