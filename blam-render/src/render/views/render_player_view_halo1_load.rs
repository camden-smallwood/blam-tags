//! The independent scene layers and common Halo CE frame for a level or tag.

use std::sync::Arc;

use blam_tags::game::GameId;

use crate::effects::decals_halo1::CeDecalLayer;
use crate::effects::effect_feed::EffectLayer;
use crate::effects::effect_scenery_halo1::CeEffects;
use crate::effects::weather_particle_systems_halo1::CeWeather;
use crate::main::preview_load::{GameLoad, LayerOutput, LayerOutputs, LayerSpec, LoadCx, LoadError, ScenePart};
use crate::objects::antennas::antenna_layer;
use crate::render::render_debug::OverlayFeature;
use crate::render::render_flares::FlareFeature;
use crate::render::render_fog_halo1::CeFogScreen;
use crate::render::render_game_frame::GameFrame;
use crate::render::render_layer_filter::Layer;
use crate::render::render_lightmap_shadows_halo1::Halo1Shadows;
use crate::render::render_lights_halo1::Halo1Lights;
use crate::render::render_object_layer::ObjectLayer;
use crate::render::render_objects_halo1::{CeModelRules, share_sort_points};
use crate::render::render_scene::Scene;
use crate::render::render_scene_patch::{LevelEditor, WorldEditor};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_shields::{Halo1ShieldRules, ShieldLayer};
use crate::render::render_structure::StructureLayer;
use crate::render::render_structure_halo1::{
    CeReflections, CeStructure, CeStructureFog, CeTransparents, CeWater, structure as dress_structure,
};
use crate::render::render_structure_halo1::surfaces::SurfaceGeometry;
use crate::render::render_sun_glow::SunGlow;
use crate::render::render_transparents_halo1::CeRipplePicture;
use crate::render::render_world::WorldKind;
use crate::render::views::render_player_view_halo1::{ColorCorrection, FrameParts, Halo1Features, Halo1Frame};
use crate::structures::structure_detail_objects_halo1::CeDetailObjects;

pub static HALO1_LOAD: Halo1Load = Halo1Load;

pub struct Halo1Load;

const STRUCTURE: &str = "structure";
const SKIES: &str = "skies";
const OBJECTS: &str = "objects";
const DECALS: &str = "decals";
const DETAIL: &str = "detail objects";
const FOG: &str = "fog";
const RIPPLES: &str = "ripples";
const ANTENNAS: &str = "antennas";
const EFFECTS: &str = "effects";
const WEATHER: &str = "weather";
const FLARES: &str = "flares";

static LEVEL_LAYERS: [LayerSpec; 11] = [
    LayerSpec { name: STRUCTURE, needs: &[], build: structure },
    LayerSpec { name: SKIES, needs: &[], build: |cx| objects(cx, true) },
    LayerSpec { name: OBJECTS, needs: &[], build: |cx| objects(cx, false) },
    LayerSpec { name: DECALS, needs: &[], build: |cx| layer(|sink| CeDecalLayer::build(cx, sink)) },
    LayerSpec { name: DETAIL, needs: &[], build: |cx| layer(|sink| CeDetailObjects::build(cx, sink)) },
    LayerSpec { name: FOG, needs: &[], build: |cx| layer(|sink| CeFogScreen::load(cx, sink)) },
    LayerSpec { name: RIPPLES, needs: &[], build: |cx| layer(|sink| CeRipplePicture::load(cx, sink)) },
    LayerSpec { name: ANTENNAS, needs: &[], build: |cx| layer(|sink| Ok(antenna_layer(cx, sink))) },
    LayerSpec { name: EFFECTS, needs: &[], build: |cx| layer(|sink| CeEffects::load(cx, sink)) },
    LayerSpec { name: WEATHER, needs: &[], build: |cx| layer(|sink| CeWeather::load(cx, sink)) },
    LayerSpec { name: FLARES, needs: &[], build: |cx| layer(|sink| FlareFeature::load(cx, sink)) },
];

static OBJECT_LAYERS: [LayerSpec; 6] = [
    LayerSpec { name: OBJECTS, needs: &[], build: |cx| objects(cx, false) },
    LayerSpec { name: DETAIL, needs: &[], build: |cx| layer(|sink| CeDetailObjects::build(cx, sink)) },
    LayerSpec { name: RIPPLES, needs: &[], build: |cx| layer(|sink| CeRipplePicture::load(cx, sink)) },
    LayerSpec { name: ANTENNAS, needs: &[], build: |cx| layer(|sink| Ok(antenna_layer(cx, sink))) },
    LayerSpec { name: EFFECTS, needs: &[], build: |cx| layer(|sink| CeEffects::load(cx, sink)) },
    LayerSpec { name: FLARES, needs: &[], build: |cx| layer(|sink| FlareFeature::load(cx, sink)) },
];

impl GameLoad for Halo1Load {
    fn layers(&self, kind: WorldKind) -> &'static [LayerSpec] {
        match kind {
            WorldKind::Level => &LEVEL_LAYERS,
            WorldKind::Object => &OBJECT_LAYERS,
        }
    }

    fn finish(&self, cx: &LoadCx<'_>, scene: &mut Scene, mut outputs: LayerOutputs) -> Result<Box<dyn GameFrame>, LoadError> {
        let mut objects = outputs.take::<ObjectLayer<CeModelRules>>(OBJECTS);
        let mut skies = outputs.take::<ObjectLayer<CeModelRules>>(SKIES);
        let structure = outputs.take::<StructureLayer>(STRUCTURE);
        let surfaces = cx.level.zip(structure.as_ref()).map(|(level, structure)| Arc::new(SurfaceGeometry::of(level, scene, structure)));
        if let Some(layer) = &objects {
            share_sort_points(cx, scene, layer);
        }
        let (shadows, lights, shields, sun, color_correction) = SceneSink::over(scene, |sink| {
            let shadows = Halo1Shadows::load(cx, sink, surfaces.as_ref())?;
            let lights = Halo1Lights::load(cx, sink, surfaces.as_ref())?;
            let shields = objects.as_ref().map(|objects| ShieldLayer::build(cx, sink, &Halo1ShieldRules, objects)).transpose()?;
            let sun = SunGlow::load(cx, sink)?;
            let color_correction = ColorCorrection::load(cx, sink)?;
            Ok((shadows, lights, shields, sun, color_correction))
        })?;

        let mut features = Halo1Features::default();
        features.push(Some(Layer::Structure), surfaces.as_ref().map(|_| CeStructure));
        for layer in [&mut skies, &mut objects].into_iter().flatten() {
            features.push(Some(Layer::Objects), layer.cloth.take());
        }
        features.push(Some(Layer::Decals), outputs.take::<CeDecalLayer>(DECALS));
        features.push(Some(Layer::DetailObjects), outputs.take::<CeDetailObjects>(DETAIL));
        features.push(Some(Layer::Shadows), shadows);
        features.push(Some(Layer::Lights), lights);
        features.push(Some(Layer::Structure), surfaces.as_ref().map(|_| CeReflections));
        features.push(Some(Layer::Fog), surfaces.as_ref().map(|_| CeStructureFog));
        // Sky and model shaders also consume the ripple chain when the
        // structure's water pass is hidden. Its source follows visibility.
        features.push(None, outputs.take::<CeRipplePicture>(RIPPLES));
        features.push(Some(Layer::Water), Some(CeWater));
        features.push(Some(Layer::Objects), shields);
        features.push(Some(Layer::Objects), outputs.take::<EffectLayer>(ANTENNAS));
        features.push(Some(Layer::Transparents), Some(CeTransparents));
        features.push(Some(Layer::Particles), outputs.take::<CeEffects>(EFFECTS));
        features.push(Some(Layer::Weather), outputs.take::<CeWeather>(WEATHER));
        features.push(Some(Layer::Fog), outputs.take::<CeFogScreen>(FOG));
        features.push(Some(Layer::Flares), outputs.take::<FlareFeature>(FLARES));
        features.push(Some(Layer::Flares), sun);
        features.push(None, Some(OverlayFeature));

        let editor = objects.as_ref().map(|layer| Arc::new(LevelEditor::new(GameId::HaloCe, layer, None)) as Arc<dyn WorldEditor>);
        let parts = FrameParts { level: cx.level.cloned(), surfaces, objects, skies, features, editor, color_correction };
        Ok(Box::new(Halo1Frame::new(cx, scene, parts)))
    }
}

fn layer<T: LayerOutput>(build: impl FnOnce(&mut SceneSink) -> Result<Option<T>, LoadError>) -> Result<ScenePart, LoadError> {
    let mut sink = SceneSink::default();
    let output = build(&mut sink)?;
    Ok(sink.into_part(output.map(|output| Box::new(output) as Box<dyn LayerOutput>)))
}

fn structure(cx: &LoadCx<'_>) -> Result<ScenePart, LoadError> {
    layer(|sink| dress_structure(cx, sink).map(Some))
}

fn objects(cx: &LoadCx<'_>, sky: bool) -> Result<ScenePart, LoadError> {
    let (sink, objects) = ObjectLayer::build(cx, CeModelRules::of(cx, sky)?, sky)?;
    Ok(sink.into_part(Some(Box::new(objects))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_level_loads_the_structure() {
        assert_eq!(HALO1_LOAD.layers(WorldKind::Level)[0].name, STRUCTURE);
        assert!(!HALO1_LOAD.layers(WorldKind::Object).iter().any(|layer| layer.name == STRUCTURE));
        for kind in [WorldKind::Level, WorldKind::Object] {
            let layers = HALO1_LOAD.layers(kind);
            for (at, layer) in layers.iter().enumerate() {
                let before = &layers[..at];
                assert!(!before.iter().any(|earlier| earlier.name == layer.name));
                assert!(layer.needs.iter().all(|needed| before.iter().any(|earlier| earlier.name == *needed)));
            }
        }
    }
}
