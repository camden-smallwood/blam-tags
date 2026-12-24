//! [`HALO2_LOAD`]: the parts of a Halo 2 world, each built beside the others,
//! and the frame over all of them. A level and an object shown alone have the
//! same frame; what a page does not have is not there.
//!
//! The order of the lists is part of the picture: of two rows that sort alike,
//! the one of the earlier layer draws first.

use std::collections::BTreeMap;
use std::sync::Arc;

use blam_sim::scenario::scenario_constants::BspIndex;
use blam_sim::structures::structures_halo2::H2Probes;
use blam_tags::game::GameId;

use crate::decorators::decorators_halo2::Halo2DecoratorLayer;
use crate::effects::decals_halo2::Halo2DecalLayer;
use crate::effects::effect_feed::EffectLayer;
use crate::effects::effect_scenery::effect_features;
use crate::main::preview_load::{GameLoad, LayerOutput, LayerOutputs, LayerSpec, LoadCx, LoadError, ScenePart};
use crate::objects::antennas::antenna_layer;
use crate::render::render_debug::OverlayFeature;
use crate::render::render_flares::FlareFeature;
use crate::render::render_game_frame::GameFrame;
use crate::render::render_layer_filter::Layer;
use crate::render::render_lightmap_shadows_halo2::Halo2Shadows;
use crate::render::render_lights_halo2::Halo2Lights;
use crate::render::render_object_layer::ObjectLayer;
use crate::render::render_objects_halo2::H2ModelRules;
use crate::render::render_patchy_fog_halo2::Halo2Fog;
use crate::render::render_scene::Scene;
use crate::render::render_scene_patch::{LevelEditor, WorldEditor};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_shields::{Halo2ShieldRules, ShieldLayer};
use crate::render::render_structure::StructureDresser;
use crate::render::render_structure_halo2::H2StructureRules;
use crate::render::render_sun_glow::SunGlow;
use crate::render::render_water_halo2::Halo2Water;
use crate::render::render_weather_halo2::Halo2Weather;
use crate::render::render_world::WorldKind;
use crate::render::screen_picture_end::PictureEnd;
use crate::render::screen_postprocess_halo2::{BlobQuad, Halo2Bloom, depth_digits_pass};
use crate::render_methods::render_method_submit::MaterialPasses;
use crate::render::views::render_player_view_halo2::{FrameParts, Halo2Features, Halo2Frame};

/// The loader of Halo 2.
pub static HALO2_LOAD: Halo2Load = Halo2Load;

pub struct Halo2Load;

const STRUCTURE: &str = "structure";
const SKIES: &str = "skies";
const OBJECTS: &str = "objects";
const LIGHTS: &str = "lights";
const DECALS: &str = "decals";
const DECORATORS: &str = "decorators";
const WATER: &str = "water";
const ANTENNAS: &str = "antennas";
const EFFECTS: &str = "effects";
const WEATHER: &str = "weather";
const FOG: &str = "fog";
const FLARES: &str = "flares";

static LEVEL_LAYERS: [LayerSpec; 12] = [
    LayerSpec { name: STRUCTURE, needs: &[], build: structure },
    LayerSpec { name: SKIES, needs: &[], build: |cx| objects(cx, true) },
    LayerSpec { name: OBJECTS, needs: &[], build: |cx| objects(cx, false) },
    LayerSpec { name: LIGHTS, needs: &[], build: |cx| layer(|sink| Halo2Lights::load(cx, sink)) },
    LayerSpec { name: DECALS, needs: &[STRUCTURE], build: |cx| layer(|sink| Halo2DecalLayer::build(cx, sink)) },
    LayerSpec { name: DECORATORS, needs: &[], build: |cx| layer(|sink| Halo2DecoratorLayer::build(cx, sink)) },
    LayerSpec { name: WATER, needs: &[], build: |cx| layer(|sink| Halo2Water::load(cx, sink)) },
    LayerSpec { name: ANTENNAS, needs: &[], build: |cx| layer(|sink| Ok(antenna_layer(cx, sink))) },
    LayerSpec { name: EFFECTS, needs: &[], build: |cx| layer(|sink| effects(cx, sink)) },
    LayerSpec { name: WEATHER, needs: &[], build: |cx| layer(|sink| Halo2Weather::load(cx, sink)) },
    LayerSpec { name: FOG, needs: &[], build: |cx| layer(|sink| Halo2Fog::load(cx, sink)) },
    LayerSpec { name: FLARES, needs: &[], build: |cx| layer(|sink| FlareFeature::load(cx, sink)) },
];

/// No object of Halo 2 has a stand-in image for the distance.
static OBJECT_LAYERS: [LayerSpec; 6] = [
    LayerSpec { name: OBJECTS, needs: &[], build: |cx| objects(cx, false) },
    LayerSpec { name: ANTENNAS, needs: &[], build: |cx| layer(|sink| Ok(antenna_layer(cx, sink))) },
    LayerSpec { name: EFFECTS, needs: &[], build: |cx| layer(|sink| effects(cx, sink)) },
    LayerSpec { name: FLARES, needs: &[], build: |cx| layer(|sink| FlareFeature::load(cx, sink)) },
    LayerSpec { name: LIGHTS, needs: &[], build: |cx| layer(|sink| Halo2Lights::load(cx, sink)) },
    LayerSpec { name: DECORATORS, needs: &[], build: |cx| layer(|sink| Halo2DecoratorLayer::build(cx, sink)) },
];

impl GameLoad for Halo2Load {
    fn layers(&self, kind: WorldKind) -> &'static [LayerSpec] {
        match kind {
            WorldKind::Level => &LEVEL_LAYERS,
            WorldKind::Object => &OBJECT_LAYERS,
        }
    }

    fn finish(&self, cx: &LoadCx<'_>, scene: &mut Scene, mut outputs: LayerOutputs) -> Result<Box<dyn GameFrame>, LoadError> {
        let mut objects = outputs.take::<ObjectLayer<H2ModelRules>>(OBJECTS);
        let mut skies = outputs.take::<ObjectLayer<H2ModelRules>>(SKIES);

        // Shadows and the end of the picture draw what the layers made, so
        // their rows come after all of them.
        let (shields, shadows, bloom, sun_glow, end, depth_digits) = SceneSink::over(scene, |sink| {
            let shields = objects.as_ref().map(|objects| ShieldLayer::build(cx, sink, &Halo2ShieldRules, objects)).transpose()?;
            let shadows = Halo2Shadows::load(cx, sink)?;
            let bloom = Halo2Bloom::load(cx, sink)?;
            let sun_glow = SunGlow::load(cx, sink)?;
            let end = PictureEnd::load(cx, sink)?;
            let pass: Arc<dyn MaterialPasses> = depth_digits_pass().map_err(LoadError::Failed)?;
            let layer = match cx.kind {
                WorldKind::Level => Layer::Fog,
                WorldKind::Object => Layer::Objects,
            };
            let depth_digits = BlobQuad::new(sink, layer, vec![pass]);
            Ok((shields, shadows, bloom, sun_glow, end, depth_digits))
        })?;

        let mut features = Halo2Features::default();
        features.push(Some(Layer::Sky), skies.as_mut().and_then(|layer| layer.cloth.take()));
        features.push(Some(Layer::Objects), objects.as_mut().and_then(|layer| layer.cloth.take()));
        features.push(Some(Layer::Decals), outputs.take::<Halo2DecalLayer>(DECALS));
        features.push(Some(Layer::Decorators), outputs.take::<Halo2DecoratorLayer>(DECORATORS));
        features.push(Some(Layer::Shadows), shadows);
        features.push(Some(Layer::Lights), outputs.take::<Halo2Lights>(LIGHTS));
        features.push(Some(Layer::Fog), outputs.take::<Halo2Fog>(FOG));
        features.push(Some(Layer::Water), outputs.take::<Halo2Water>(WATER));
        features.push(Some(Layer::Objects), outputs.take::<EffectLayer>(ANTENNAS));
        features.push(Some(Layer::Particles), outputs.take::<EffectLayer>(EFFECTS));
        features.push(Some(Layer::Weather), outputs.take::<Halo2Weather>(WEATHER));
        features.push(Some(Layer::Flares), outputs.take::<FlareFeature>(FLARES));
        features.push(Some(Layer::Flares), sun_glow);
        features.push(Some(Layer::Post), bloom);
        // It draws while everything can be hidden: without it there is no
        // picture.
        features.push(None, Some(end));
        features.push(None, Some(OverlayFeature));

        let editor = objects.as_ref().map(|objects| Box::new(LevelEditor::new(GameId::Halo2, objects, None)) as Box<dyn WorldEditor>);
        let assembly = cx.level.map(|level| Arc::clone(&level.assembly));
        let parts = FrameParts { assembly, probes: probes(cx), objects, skies, shields, features, editor, depth_digits };
        Ok(Box::new(Halo2Frame::new(parts, scene, cx.states, cx.tags)))
    }
}

/// The light probes of every BSP that has a lightmap.
fn probes(cx: &LoadCx<'_>) -> BTreeMap<BspIndex, Arc<H2Probes>> {
    let bsps = cx.level.iter().flat_map(|level| &level.bsps);
    bsps.filter_map(|bsp| Some((bsp.index, Arc::clone(&bsp.lightmap.as_ref()?.halo2_probes)))).collect()
}

/// A part from what one feature puts into an empty scene. `None`: the world has
/// nothing of it.
fn layer<T: LayerOutput>(build: impl FnOnce(&mut SceneSink) -> Result<Option<T>, LoadError>) -> Result<ScenePart, LoadError> {
    let mut sink = SceneSink::default();
    let output = build(&mut sink)?;
    Ok(sink.into_part(output.map(|output| Box::new(output) as Box<dyn LayerOutput>)))
}

fn structure(cx: &LoadCx<'_>) -> Result<ScenePart, LoadError> {
    layer(|sink| StructureDresser { rules: H2StructureRules }.dress(cx, sink).map(Some))
}

/// Placed objects, or with `sky` the scenario's skies and what hangs on them.
fn objects(cx: &LoadCx<'_>, sky: bool) -> Result<ScenePart, LoadError> {
    let (sink, output) = ObjectLayer::build(cx, H2ModelRules::new(sky), sky)?;
    Ok(sink.into_part(Some(Box::new(output))))
}

/// Particles, contrails and light volumes are all quads of one layer here, which
/// distort the picture where they draw.
fn effects(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<EffectLayer>, LoadError> {
    effect_features(cx, sink).map(|features| features.particles)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A layer is merged after those it reads, or their ids would not be known.
    #[test]
    fn a_layer_stands_after_what_it_needs() {
        for kind in [WorldKind::Level, WorldKind::Object] {
            let layers = HALO2_LOAD.layers(kind);
            for (at, layer) in layers.iter().enumerate() {
                let before: Vec<_> = layers[..at].iter().map(|layer| layer.name).collect();
                assert!(!before.contains(&layer.name), "{} is listed twice", layer.name);
                assert!(layer.needs.iter().all(|needed| before.contains(needed)), "{} reads a later layer", layer.name);
            }
        }
    }
}
