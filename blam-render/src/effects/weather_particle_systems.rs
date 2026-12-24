//! Halo 3 and ODST weather effects, stepped at the view.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError, Weak};

use blam_shade::interface::TextureKind;
use blam_sim::effects::effects::definition::EffectDefinition;
use blam_sim::effects::particles::sim::ParticleWorld;
use blam_sim::effects::surroundings::Surroundings;
use blam_sim::effects::weather_particle_systems::{TileLens, WeatherOcclusion, WeatherTile};
use blam_sim::render::camera_fx_settings::ExposureStops;
use blam_sim::render::render_view::{View, view_frame_of};
use blam_sim::scenario::scenario_zone_state::LoadedLevel;
use blam_sim::sky_atm::atmosphere::setting_weights;
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;

use crate::effects::effect_feed::{
    DefinitionId, DrawSlot, EffectFeed, EffectRecords, EffectStage, EffectStageDraw, EffectView, EffectViewTerms,
    ParticleFog, RecordKind, stage_with_effects,
};
use crate::effects::particle_emitter_material::{ParticleMaterial, ParticleReads};
use crate::effects::particle_system::ParticleSetFeed;
use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::render_methods::material_build::guarded_result;
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo3Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, ViewContext};
use crate::render::render_instance::{DrawableTags, Instance, InstanceLighting, PartChoice, PickId};
use crate::render::render_layer_filter::Layer;
use crate::render::render_quad_batches::{quad_indices, quad_mesh};
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{TargetRef, TargetSet};
use crate::render::render_transparents::{TRANSPARENT_ENTRY, transparents_stage};
use crate::render::render_world::SimWorld;
use crate::render::views::game_views::{Halo3Game, Halo3View, Halo3ViewState};
use crate::render_methods::render_method_submit::{MaterialEntry, MaterialTexture};

use super::weather::WeatherDraw;

#[derive(Default)]
pub(super) struct Halo3WeatherState {
    populations: Vec<Option<Population>>,
}

struct Population {
    sim: SimWorld,
    wall_time: f64,
    local_time: f64,
    active: bool,
    snapshot: Option<Arc<EffectStage>>,
}

#[derive(Default)]
struct Snapshots {
    next: u32,
    stages: HashMap<u32, Weak<EffectStage>>,
}

pub struct Halo3Weather {
    game: GameId,
    level: LoadedLevel,
    effects: Vec<Option<Arc<EffectDefinition>>>,
    looks: HashMap<DefinitionId, u32>,
    materials: Vec<Arc<ParticleMaterial>>,
    snapshots: Mutex<Snapshots>,
}

impl Halo3Weather {
    pub fn load(cx: &LoadCx<'_>, sink: &mut SceneSink) -> Result<Option<Self>, LoadError> {
        let Some(game @ (GameId::Halo3 | GameId::Halo3Odst)) = cx.game else { return Ok(None) };
        let Some(level) = cx.level else { return Ok(None) };
        let Some(atmosphere) = level.assembly.halo3().and_then(|own| own.atmosphere.as_deref()) else { return Ok(None) };
        let effects = cx.map(&atmosphere.weather_effects, |row| {
            Ok(row.as_ref().and_then(|tag| cx.tags.noted(cx.tags.runtime::<EffectDefinition>(tag, &()))))
        })?;
        let mut looks = HashMap::new();
        let mut materials = Vec::new();
        let mut needs_shelter = false;
        let build = cx.materials()?;
        let read = ParticleReads { depth: true, behind: false, fog: true };
        for effect in effects.iter().filter_map(Option::as_deref) {
            let population = ParticleWorld::weather(effect, game);
            for definition in population.definitions() {
                needs_shelter |= definition.weather_occluded();
                let look = &definition.look;
                let key = DefinitionId::of(look);
                if looks.contains_key(&key) {
                    continue;
                }
                let made = guarded_result(cx.tags, None, || ParticleMaterial::of(&look.shader, Some(look), game, read).map(|material| {
                    (material.slot() == DrawSlot::Transparent).then(|| material.with_textures(build))
                }));
                let material = match made {
                    Ok(Some(material)) => Arc::new(material),
                    Ok(_) => continue,
                    Err(error) => {
                        cx.note(error);
                        continue;
                    }
                };
                let id = sink.material(MaterialEntry { passes: material.clone(), origin: None, wants_scope_camera: false });
                let mesh = sink.mesh(quad_mesh(id));
                let instance = sink.instance(Instance {
                    mesh, transform: IDENTITY_TRANSFORM, lighting: InstanceLighting::None, cubemap: None, fade: Default::default(),
                    cluster: None, tags: DrawableTags::PARTICLES, pick: PickId::NONE, object: None, parts: PartChoice::None, layer: Layer::Weather,
                });
                looks.insert(key, instance);
                materials.push(material);
            }
        }
        if looks.is_empty() {
            return Ok(None);
        }
        if needs_shelter && let Some(around) = cx.effects.surroundings() {
            // The first query builds the collision roof table. Do it while
            // loading, before a view can first encounter an occluded system.
            around.sheltered([0.0; 3]);
        }
        Ok(Some(Self { game, level: level.clone(), effects, looks, materials, snapshots: Mutex::default() }))
    }

    fn snapshot(&self, population: &Population, cx: &ViewContext<'_>, fog: &Halo3View, weight: f32) -> Option<Arc<EffectStage>> {
        let terms = Arc::new(EffectViewTerms {
            exposure: ExposureStops { stops: cx.exposure.stops, ..Default::default() },
            fog: ParticleFog::Halo3(fog.fog),
            scale: cx.input.view.observer_scale,
            studio_lighting: None,
        });
        let view = EffectView { view: &cx.input.view, time: cx.time as f32, terms: &terms, sim: &population.sim, objects: cx.world.objects };
        let world = &population.sim.effects.particles;
        let instances: HashMap<_, _> = world.parts().filter_map(|part| {
            let instance = *self.looks.get(&DefinitionId::of(&part.definition.look))?;
            Some((DefinitionId::of(part.definition), instance))
        }).collect();
        let mut records = EffectRecords::default();
        ParticleSetFeed::new(self.game).gather(&view, &|part| instances.contains_key(&part.look), &mut records);
        if records.draws.is_empty() {
            return None;
        }
        for particle in &mut records.particles {
            particle.color[3] *= weight;
        }
        for corner in &mut records.corners {
            corner.color[3] *= weight;
        }
        let (first_particle, detail_base, storage) = records.particle_storage()?;
        let mut draws = Vec::new();
        let mut indices = Vec::new();
        for (ordinal, draw) in records.draws.iter().enumerate() {
            let Some(&instance) = instances.get(&draw.look) else { continue };
            let start = u32::try_from(indices.len()).ok()?;
            let end = draw.base.checked_add(draw.count)?;
            match draw.kind {
                RecordKind::Corners => indices.extend(draw.base..end),
                RecordKind::Particles => indices.extend(quad_indices(first_particle.checked_add(draw.base)?..first_particle.checked_add(end)?)),
            }
            let submission = EffectStageDraw::new(instance, start..u32::try_from(indices.len()).ok()?, draw.sort);
            draws.push(match records.particle_properties(ordinal) {
                Some(properties) => submission.with_particle(properties, detail_base),
                None => submission,
            });
        }
        Some(Arc::new(EffectStage::new(draws, indices, storage, terms, &cx.input.view)))
    }
}

impl LayerOutput for Halo3Weather {
    fn rebase(&mut self, at: SceneBase) {
        for instance in self.looks.values_mut() {
            *instance += at.instance;
        }
    }
}

fn active_rows(weights: &[(u16, f32)]) -> impl Iterator<Item = (usize, f32)> + '_ {
    weights.iter().copied().filter(|&(_, weight)| weight > 0.0).map(|(row, weight)| (usize::from(row), weight))
}

fn follow_camera(world: &mut ParticleWorld, view: &View, around: &dyn Surroundings) {
    let frame = view_frame_of(view);
    let lens = TileLens::of(view);
    let tiled: Vec<_> = world.parts().filter_map(|part| Some((part.key, part.definition.tile?, part.definition.weather_occluded()))).collect();
    for (key, [near, far], occluded) in tiled {
        let tile = WeatherTile::new(frame.eye, frame.forward, frame.up, [near, far], lens);
        world.move_particles(key, |point| tile.wrap(point));
        if occluded {
            let projection = WeatherOcclusion::halo3(frame.eye, far);
            world.shelter_particles(key, |point| projection.sheltered(around, point));
        }
    }
}

impl FrameFeature<Halo3Game> for Halo3Weather {
    fn view(&self, cx: &ViewContext<'_>, state: &mut Halo3ViewState, out: &mut Halo3View) {
        let Some(around) = cx.sim.effects.surroundings() else { return };
        let populations = &mut state.light.weather.gen3.populations;
        populations.resize_with(self.effects.len(), || None);
        let weights = setting_weights(&self.level, cx.input.view.position, cx.visible.and_then(|visible| visible.start));
        let shown = cx.input.layers.shown(Layer::Weather);
        for (index, slot) in populations.iter_mut().enumerate() {
            let active = shown && active_rows(&weights.weather).any(|(row, _)| index == row);
            if !active && let Some(population) = slot {
                population.active = false;
                population.snapshot = None;
            }
        }
        if !shown {
            return;
        }
        let mut finished = Vec::new();
        for (row, weight) in active_rows(&weights.weather) {
            let Some(effect) = self.effects.get(row).and_then(Option::as_deref) else { continue };
            let population = populations[row].get_or_insert_with(|| {
                let mut sim = SimWorld::default();
                sim.effects.particles = ParticleWorld::weather(effect, self.game);
                Population { sim, wall_time: cx.time, local_time: 0.0, active: false, snapshot: None }
            });
            let delta = cx.time - population.wall_time;
            if delta < 0.0 {
                population.local_time = 0.0;
                population.sim.effects.particles = ParticleWorld::weather(effect, self.game);
            } else if population.active {
                population.local_time += delta;
            }
            population.active = true;
            population.wall_time = cx.time;
            population.sim.effects.particles.step_weather(&cx.input.view, around, population.local_time);
            follow_camera(&mut population.sim.effects.particles, &cx.input.view, around);
            population.snapshot = self.snapshot(population, cx, out, weight);
            if let Some(stage) = &population.snapshot {
                finished.push((weight, Arc::downgrade(stage)));
            }
        }
        let mut snapshots = self.snapshots.lock().unwrap_or_else(PoisonError::into_inner);
        snapshots.stages.retain(|_, stage| stage.strong_count() > 0);
        for (weight, stage) in finished {
            let set = snapshots.next;
            snapshots.next = snapshots.next.wrapping_add(1);
            snapshots.stages.insert(set, stage);
            out.weather.feeds.push(WeatherDraw::System { set, weight });
        }
    }

    fn stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) {
        let Some(view) = cx.game.halo3() else { return };
        let snapshots = self.snapshots.lock().unwrap_or_else(PoisonError::into_inner);
        let mut visible = view.weather.feeds.iter().filter_map(|feed| {
            let WeatherDraw::System { set, .. } = feed else { return None };
            snapshots.stages.get(set).and_then(Weak::upgrade)
        }).peekable();
        if visible.peek().is_none() {
            return;
        }
        let targets = TargetSet { color: vec![TargetRef::Hdr, TargetRef::Frame(TargetId::Dark)], depth: Some(TargetRef::Depth), inputs: vec![] };
        let stage = visible.fold(transparents_stage(StageId::Weather, targets, TRANSPARENT_ENTRY), stage_with_effects);
        out.push(Halo3Slot::Transparents, stage);
    }

    fn images(&self, _: &FrameContext<'_>, visit: &mut dyn FnMut(MaterialTexture, TextureKind)) {
        for material in &self.materials {
            material.visit_images(visit);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weather_keeps_palette_order_and_omits_zero_share_rows() {
        let weights = [(2, 0.0), (4, 0.25), (7, -1.0), (8, 0.75)];
        assert_eq!(active_rows(&weights).collect::<Vec<_>>(), [(4, 0.25), (8, 0.75)]);
    }
}
