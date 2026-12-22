//! The shared simulation for the effects of a level or an object preview.

use super::cheap_particles_reach::CheapParticleWorld;
use super::classic_effects::ClassicEffectWorld;
use super::decals_halo2::request_decals_halo2;
use super::effects::definition::{EffectPartKind, RunnableDefinitions};
use super::effects::projectiles::ProjectileWorld;
use super::effects::started::{PlacedEffect, StartedEffects};
use super::flare_world::FlareWorld;
use super::leaves_halo3::LeavesWorld;
use super::light_volumes::{LightVolumeDefinition, VolumeWorld};
use super::liquid_halo2::LiquidWorld;
use super::particle_systems_halo1::CeParticleSystemDefinition;
use super::particles::{ParticleSystemDefinition, ParticleWorld, collision_heap::ParticleHeap};
use super::ripples::RippleWorld;
use super::screen_effect::{ScreenEffectDefinition, ScreenEffectWorld};
use super::surroundings::Surroundings;
use super::tracers_halo4::TracerWorld;
use super::trail_world::{TrailDefinition, TrailWorld};
use crate::objects::antennas::AntennaWorld;
use crate::objects::cloth::ClothWorld;
use crate::objects::light_world::LightWorld;
use crate::objects::object_attachments::{Carried, CarriedThings};
use crate::objects::object_functions::names::{FunctionValue, FunctionsAt};
use crate::objects::object_placement::{LevelObjects, ObjectIndex};
use crate::objects::object_states::{ObjectMoment, ObjectStates};
use crate::objects::widgets_halo1::WidgetDefinition;
use crate::render::rasterizer_performance_throttles::LevelThrottles;
use crate::scenario::scenario_constants::BspIndex;
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::tag_files::Tags;
use blam_tags::math::real_math::BoundingSphere;
use blam_tags_definitions::runtime::TagReference;
use std::{collections::BTreeSet, sync::Arc};

#[derive(Clone, Copy)]
pub struct CarriedNow<'a> {
    pub object: Option<ObjectIndex>,
    pub frame: [f32; 12],
    pub functions: FunctionsAt<'a>,
    pub change_color: Option<[f32; 3]>,
    pub scales: [FunctionValue; 2],
    pub time: f64,
    pub age: f32,
    pub made_by_effect: bool,
}

/// Stable for the lifetime of a part, shared by simulation and drawing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PartKey {
    pub run: u32,
    pub slot: u32,
}

pub struct RunningPart<'a, D> {
    pub key: PartKey,
    pub definition: &'a Arc<D>,
    pub now: CarriedNow<'a>,
    pub cluster: Option<ClusterReference>,
    pub bounds: BoundingSphere,
}

#[derive(Debug, Clone)]
pub struct DecalRequest {
    pub decal: TagReference,
    pub origin: [f32; 3],
    pub direction: [f32; 3],
    pub up: [f32; 3],
    pub scale: f32,
    pub seed: u32,
    pub bsp: Option<BspIndex>,
    pub time: f64,
}

pub(crate) struct WorldStep<'a> {
    pub states: &'a ObjectStates,
    pub started: &'a StartedEffects,
    pub around: &'a dyn Surroundings,
    pub moment: ObjectMoment<'a>,
    pub throttles: &'a LevelThrottles,
    pub heap: &'a ParticleHeap,
}

/// One simulation for all views, with separate state for each family of parts.
#[derive(Default)]
pub struct EffectWorld {
    pub started: StartedEffects,
    pub lights: LightWorld,
    pub flares: FlareWorld,
    pub particles: ParticleWorld,
    pub trails: TrailWorld,
    pub volumes: VolumeWorld,
    pub tracers: TracerWorld,
    pub cheap: CheapParticleWorld,
    pub classic: ClassicEffectWorld,
    pub liquids: LiquidWorld,
    pub leaves: LeavesWorld,
    pub ripples: RippleWorld,
    pub screens: ScreenEffectWorld,
    pub projectiles: ProjectileWorld,
    pub antennas: AntennaWorld,
    pub cloths: ClothWorld,
    around: Option<Arc<dyn Surroundings>>,
    throttles: LevelThrottles,
    carried: CarriedThings,
    global_screen: Option<Arc<ScreenEffectDefinition>>,
    runnable: Arc<RunnableDefinitions>,
    decals: Vec<DecalRequest>,
}

impl EffectWorld {
    pub fn new(objects: &LevelObjects, carried: CarriedThings, placed: &[PlacedEffect], around: Arc<dyn Surroundings>, tags: &Tags) -> Self {
        let mut started = StartedEffects::new(objects, &carried, placed, tags);
        started.set_surroundings(Arc::clone(&around));
        let runnable = runnable(&carried, &started, None);
        let cheap = CheapParticleWorld::new(carried.cheap_emitters.clone(), &runnable.cheap_emitters, tags);
        let runnable = Arc::new(RunnableDefinitions { cheap_library: cheap.library().cloned(), ..runnable });
        Self {
            started,
            lights: LightWorld::new(carried.lights.clone(), carried.cheap_lights.clone()),
            flares: FlareWorld::new(carried.flares.clone()),
            particles: ParticleWorld::new(tags),
            trails: TrailWorld::new(&carried),
            volumes: VolumeWorld::new(&carried),
            tracers: TracerWorld::new(&carried),
            cheap,
            classic: ClassicEffectWorld::new(carried.particle_systems.clone(), carried.widgets.clone()),
            liquids: LiquidWorld::new(&carried),
            leaves: LeavesWorld::new(carried.leaves.clone()),
            ripples: RippleWorld::new(objects.game),
            screens: ScreenEffectWorld::new(carried.screen_effects.clone(), objects.game),
            antennas: AntennaWorld::new(carried.antennas.clone()),
            cloths: ClothWorld::new(carried.cloths.clone()),
            around: Some(around),
            carried,
            runnable,
            ..Self::default()
        }
    }

    pub fn step(&mut self, states: &ObjectStates, heap: &mut ParticleHeap, moment: &ObjectMoment<'_>) {
        let Some(around) = self.around.as_deref() else { return };
        self.started.step(states, moment);
        self.projectiles.step(&mut self.started, states, around, moment);
        let cx = WorldStep { states, started: &self.started, around, moment: *moment, throttles: &self.throttles, heap };
        self.lights.step(&cx);
        self.flares.step(&cx, &self.lights, &self.projectiles);
        self.trails.follow(self.particles.trail_carriers());
        self.trails.step(&cx);
        self.particles.step(&cx);
        self.volumes.step(&cx);
        self.tracers.step(&cx);
        self.cheap.step(&cx);
        self.classic.step(&cx);
        self.liquids.step(&cx);
        self.leaves.step(&cx);
        self.ripples.step(&cx);
        self.screens.step(&cx);
        self.antennas.step(&cx);
        self.cloths.step(&cx);
        request_decals_halo2(&cx, &mut self.decals);
        self.decals.extend(self.classic.take_decals());
        self.classic.start_effects(&mut self.started);
    }

    pub fn moves(&self) -> bool {
        self.started.moves()
            || self.projectiles.moves()
            || self.lights.moves()
            || self.flares.moves()
            || self.trails.moves()
            || self.particles.moves()
            || self.volumes.moves()
            || self.tracers.moves()
            || self.cheap.moves()
            || self.classic.moves()
            || self.liquids.moves()
            || self.leaves.moves()
            || self.ripples.moves()
            || self.screens.moves()
            || self.antennas.moves()
            || self.cloths.moves()
    }

    pub fn take_decals(&mut self) -> Vec<DecalRequest> {
        std::mem::take(&mut self.decals)
    }

    pub fn replace_objects(&mut self, objects: &LevelObjects, family: &[ObjectIndex], tags: &Tags) {
        if self.around.is_none() || family.is_empty() {
            return;
        }
        let carried = CarriedThings::of(objects, family, tags);
        self.started.replace(objects, family, &carried, tags);
        self.trails.replace_objects(family, &carried);
        self.volumes.replace_objects(family, &carried);
        self.tracers.replace_objects(family, &carried);
        self.liquids.replace_objects(family, &carried);

        // Keep the definitions still worn by unaffected objects. The live
        // worlds get only the edited rows, so their other clocks are preserved.
        macro_rules! replace {
            ($field:ident) => {
                self.carried.$field.retain(|part| !family.contains(&part.at.object));
                self.carried.$field.extend(carried.$field.iter().cloned());
            };
        }
        replace!(lights);
        replace!(cheap_lights);
        replace!(flares);
        replace!(trails);
        replace!(volumes);
        replace!(tracers);
        replace!(cheap_emitters);
        replace!(particle_systems);
        replace!(widgets);
        replace!(liquids);
        replace!(leaves);
        replace!(screen_effects);
        replace!(antennas);

        let runnable = runnable(&self.carried, &self.started, self.global_screen.as_ref());
        self.lights.replace(family, carried.lights, carried.cheap_lights);
        self.flares.replace(family, carried.flares);
        self.particles.remove(family);
        self.cheap.replace(family, carried.cheap_emitters, &runnable.cheap_emitters, tags);
        self.classic.replace(family, carried.particle_systems, carried.widgets);
        self.leaves.replace(family, carried.leaves);
        self.screens.replace(family, carried.screen_effects);
        self.antennas.replace(family, carried.antennas);
        self.cloths.replace(family, carried.cloths);
        self.runnable = Arc::new(RunnableDefinitions { cheap_library: self.cheap.library().cloned(), ..runnable });
    }

    pub fn runnable(&self) -> &Arc<RunnableDefinitions> {
        &self.runnable
    }

    /// Install the scenario's area effect before discovering screen materials.
    pub fn set_global_screen(&mut self, effect: Option<Arc<ScreenEffectDefinition>>) {
        self.screens.set_global(effect.clone());
        self.global_screen = effect;
        let runnable = runnable(&self.carried, &self.started, self.global_screen.as_ref());
        self.runnable = Arc::new(RunnableDefinitions { cheap_library: self.cheap.library().cloned(), ..runnable });
    }

    /// Camera-relative effects use the same collision snapshot and roof map
    /// as the world's emitters, including after placement edits.
    pub fn surroundings(&self) -> Option<&dyn Surroundings> {
        self.around.as_deref()
    }

    pub fn set_surroundings(&mut self, around: Arc<dyn Surroundings>) {
        if self.around.is_some() {
            self.started.set_surroundings(Arc::clone(&around));
            self.around = Some(around);
            self.lights.relist();
        }
    }

    pub fn set_throttles(&mut self, throttles: &LevelThrottles) {
        self.throttles = throttles.clone();
    }
}

fn runnable(carried: &CarriedThings, started: &StartedEffects, global_screen: Option<&Arc<ScreenEffectDefinition>>) -> RunnableDefinitions {
    fn definitions<D>(carried: &[Carried<D>]) -> Vec<Arc<D>> {
        carried.iter().map(|part| Arc::clone(&part.definition)).collect()
    }
    fn ce_system(out: &mut RunnableDefinitions, system: &CeParticleSystemDefinition) {
        out.ce_looks.extend(system.types.iter().flat_map(|row| &row.particle_states).map(|state| Arc::clone(&state.look)));
    }
    let mut out = RunnableDefinitions {
        trails: carried.trails.iter().flat_map(|trail| TrailDefinition::elements(&trail.definition)).cloned().collect(),
        volumes: carried.volumes.iter().flat_map(|volume| LightVolumeDefinition::elements(&volume.definition)).cloned().collect(),
        tracers: definitions(&carried.tracers),
        liquids: definitions(&carried.liquids),
        leaves: definitions(&carried.leaves),
        cheap_emitters: definitions(&carried.cheap_emitters),
        antennas: definitions(&carried.antennas),
        flares: definitions(&carried.flares),
        lights: definitions(&carried.lights),
        cheap_lights: definitions(&carried.cheap_lights),
        screens: definitions(&carried.screen_effects),
        ..RunnableDefinitions::default()
    };
    out.screens.extend(global_screen.cloned());
    for system in &carried.particle_systems {
        ce_system(&mut out, &system.definition);
    }
    for widget in &carried.widgets {
        let look = match &*widget.definition {
            WidgetDefinition::Glow(glow) => &glow.look,
            WidgetDefinition::LightVolume(volume) => &volume.look,
            WidgetDefinition::Lightning(lightning) => &lightning.look,
        };
        out.ce_looks.push(Arc::clone(look));
    }
    for effect in started.opened() {
        for event in &effect.events {
            out.ce_looks.extend(event.ce_particles.iter().map(|part| Arc::clone(&part.particle.look)));
            for part in &event.parts {
                match &part.kind {
                    EffectPartKind::Particles(definition) => {
                        for system in ParticleSystemDefinition::with_children(definition) {
                            out.trails.extend(system.carried.iter().flat_map(TrailDefinition::elements).cloned());
                            out.particles.push(Arc::clone(system));
                        }
                    }
                    EffectPartKind::Trail(definition) => out.trails.extend(TrailDefinition::elements(definition).cloned()),
                    EffectPartKind::Volume(definition) => out.volumes.extend(LightVolumeDefinition::elements(definition).cloned()),
                    EffectPartKind::Tracer(definition) => out.tracers.push(Arc::clone(definition)),
                    EffectPartKind::Liquid(definition) => out.liquids.push(Arc::clone(definition)),
                    EffectPartKind::CheapEmitter(definition) => out.cheap_emitters.push(Arc::clone(definition)),
                    EffectPartKind::Flare(definition) => out.flares.push(Arc::clone(definition)),
                    EffectPartKind::Light(definition) => out.lights.push(Arc::clone(definition)),
                    EffectPartKind::CheapLight(definition) => out.cheap_lights.push(Arc::clone(definition)),
                    EffectPartKind::ScreenEffect(definition) => out.screens.push(Arc::clone(definition)),
                    EffectPartKind::Shield(definition) => out.shields.push(Arc::clone(definition)),
                    EffectPartKind::Ripple(definition) => out.ripples.push(Arc::clone(definition)),
                    EffectPartKind::CeSystem(definition) => ce_system(&mut out, definition),
                    EffectPartKind::Decal(reference) => out.decals.push(reference.clone()),
                    EffectPartKind::Camo(_) | EffectPartKind::Projectile(_) | EffectPartKind::Effect(_) | EffectPartKind::Sound(_)
                    | EffectPartKind::Object(_) | EffectPartKind::Other(_) => {}
                }
            }
        }
    }
    out.flares.extend(out.lights.iter().filter_map(|light| light.flare().cloned()));
    macro_rules! unique {
        ($($field:ident),+ $(,)?) => {$(
            let mut seen = BTreeSet::new();
            out.$field.retain(|definition| seen.insert(Arc::as_ptr(definition)));
        )+};
    }
    unique!(particles, trails, volumes, tracers, liquids, leaves, cheap_emitters, antennas, flares, lights, cheap_lights, screens, shields, ripples, ce_looks);
    let mut decals = BTreeSet::new();
    out.decals.retain(|decal| decals.insert((decal.group, decal.path.clone())));
    out
}
