//! Halo 3 and ODST weather effects, stepped at the view.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError, Weak};

use blam_sim::effects::effects::definition::EffectDefinition;
use blam_sim::effects::particles::sim::ParticleWorld;
use blam_sim::effects::surroundings::Surroundings;
use blam_sim::effects::weather_particle_systems::{TileLens, WeatherOcclusion, WeatherTile};
use blam_sim::render::camera_fx_settings::ExposureStops;
use blam_sim::render::render_view::{View, view_frame_of};
use blam_sim::scenario::scenario_zone_state::LoadedLevel;
use blam_sim::sky_atm::atmosphere::{setting_weights, settings_in_clusters};
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_tags::game::GameId;

use crate::effects::effect_feed::{DefinitionId, EffectStage, EffectViewTerms, ParticleFog, stage_with_effects};
use crate::effects::particle_render_method::{ParticleDraw, ParticleDraws, ParticleGather, PreparedParticle, route_of};
use crate::gpu_particle::particle_emitter_gpu_halo4::{EffectBatch, EffectRoute};
use crate::main::preview_load::{LayerOutput, LoadCx, LoadError, SceneBase};
use crate::render::render_frame_ids::{StageId, TargetId};
use crate::render::render_frame_slots::Halo3Slot;
use crate::render::render_game_frame::{FrameContext, FrameFeature, StageList, ViewContext};
use crate::render::render_layer_filter::Layer;
use crate::render::render_scene_sink::SceneSink;
use crate::render::render_stages::{StageDesc, TargetRef, TargetSet};
use crate::render::render_transparents::{TRANSPARENT_ENTRY, transparents_stage};
use crate::render::render_view_features::FeatureGame;
use crate::render::render_world::SimWorld;
use crate::render::views::game_views::{Halo3Game, Halo3View, Halo3ViewState};

use super::weather::WeatherDraw;

#[derive(Default)]
pub(super) struct Halo3WeatherState {
    populations: Vec<Option<Population>>,
    /// The cluster that `in_pvs` was made for.
    start: Option<ClusterReference>,
    /// The settings that a cluster of the camera's stored PVS row names; `None`
    /// before the camera was in a cluster, and where there is no PVS.
    in_pvs: Option<Vec<bool>>,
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
    looks: HashMap<DefinitionId, ParticleDraw>,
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
        let build = cx.materials()?;
        for effect in effects.iter().filter_map(Option::as_deref) {
            let population = ParticleWorld::weather(effect, game);
            for definition in population.definitions() {
                let look = &definition.look;
                let key = DefinitionId::of(look);
                // Weather draws among the transparents alone.
                if looks.contains_key(&key) || route_of(&look.shader) != EffectRoute::Sorted {
                    continue;
                }
                match PreparedParticle::of(build, game, look) {
                    Ok(prepared) => {
                        looks.insert(key, prepared.placed(sink, Layer::Weather));
                    }
                    Err(why) => cx.note(format!("weather particle shader: {why}")),
                }
            }
        }
        if looks.is_empty() {
            return Ok(None);
        }
        Ok(Some(Self { game, level: level.clone(), effects, looks, snapshots: Mutex::default() }))
    }

    fn snapshot(&self, population: &Population, cx: &ViewContext<'_>, fog: &Halo3View, weight: f32) -> Option<Arc<EffectStage>> {
        let terms = Arc::new(EffectViewTerms {
            exposure: ExposureStops { stops: cx.exposure.stops, ..Default::default() },
            fog: ParticleFog::Halo3(fog.fog),
            vertex_fog: None,
            studio_lighting: None,
        });
        let world = &population.sim.effects.particles;
        let mut gather = ParticleGather::new(&cx.input.view, &terms);
        let mut draws = ParticleDraws::default();
        for part in world.parts() {
            if let Some(look) = self.looks.get(&DefinitionId::of(&part.definition.look)) {
                gather.add(world, &part, look, weight, &mut draws);
            }
        }
        let storage = gather.storage();
        draws.stage(storage, terms)
    }
}

impl LayerOutput for Halo3Weather {
    fn rebase(&mut self, at: SceneBase) {
        for look in self.looks.values_mut() {
            look.instance += at.instance;
        }
    }
}

/// Whether the weather of a setting exists: while a cluster of the camera's PVS
/// names it. `c_atmosphere_fog_interface::change_pvs` (Halo 3 Sapien
/// `0x14068CB30`, ODST `0x1406C7CC0`) alone makes and deletes it, and never asks
/// for its share: a setting with a share that no cluster names has no weather.
fn exists(in_pvs: Option<&[bool]>, setting: usize) -> bool {
    in_pvs.is_none_or(|named| named.get(setting).copied().unwrap_or(false))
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
        let Halo3WeatherState { populations, start: known, in_pvs } = &mut state.light.weather.gen3;
        populations.resize_with(self.effects.len(), || None);
        let start = cx.visible.and_then(|visible| visible.start);
        if let Some(from) = start.filter(|_| start != *known) {
            *known = start;
            *in_pvs = self.level.portals.pvs_row(from).map(|row| settings_in_clusters(&self.level, &row, self.effects.len()));
        }
        let weights = setting_weights(&self.level, cx.input.view.position, start);
        let shown = cx.input.layers.shown(Layer::Weather);
        for (index, slot) in populations.iter_mut().enumerate() {
            let falls = active_rows(&weights.weather).any(|(row, _)| index == row);
            // One that comes back is made anew, and has fallen for a while by
            // the time its share rises from nothing.
            if !exists(in_pvs.as_deref(), index) {
                *slot = None;
            }
            if !(shown && falls) && let Some(population) = slot {
                population.active = false;
                population.snapshot = None;
            }
        }
        if !shown {
            return;
        }
        let mut finished = Vec::new();
        for (row, weight) in active_rows(&weights.weather) {
            let Some(effect) = self.effects.get(row).and_then(Option::as_deref).filter(|_| exists(in_pvs.as_deref(), row)) else { continue };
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
        out.push(Halo3Slot::Transparents, visible.fold(weather_stage(), stage_with_effects));
    }

    /// Every look: the camera's cluster chooses which of them fall.
    fn warm_stages(&self, cx: &FrameContext<'_>, out: &mut StageList<Halo3Game>) {
        let (batch, storage) = EffectBatch::warm(self.looks.values().map(|look| look.instance));
        if let Some(effects) = batch.stage_with(storage, Arc::new(Halo3Game::effect_terms(cx))) {
            out.push(Halo3Slot::Transparents, stage_with_effects(weather_stage(), effects));
        }
    }
}

fn weather_stage() -> StageDesc {
    let targets = TargetSet { color: vec![TargetRef::Hdr, TargetRef::Frame(TargetId::Dark)], depth: Some(TargetRef::Depth), inputs: vec![] };
    transparents_stage(StageId::Weather, targets, TRANSPARENT_ENTRY)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weather_keeps_palette_order_and_omits_zero_share_rows() {
        let weights = [(2, 0.0), (4, 0.25), (7, -1.0), (8, 0.75)];
        assert_eq!(active_rows(&weights).collect::<Vec<_>>(), [(4, 0.25), (8, 0.75)]);
    }

    #[test]
    fn weather_exists_while_a_cluster_in_the_pvs_names_it() {
        let in_pvs = Some(&[true, false][..]);
        assert!(exists(in_pvs, 0), "it waits behind the next portal");
        assert!(!exists(in_pvs, 1), "its share of the air does not ask");
        assert!(!exists(in_pvs, 7));
        assert!(exists(None, 1), "no PVS tells");
    }
}
