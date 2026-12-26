//! The shared simulation for the effects of a level or an object preview.

use super::cheap_particles_reach::CheapParticleWorld;
use super::classic_effects::ClassicEffectWorld;
use super::decals_halo2::request_decals_halo2;
use super::decals_reach::request_decals_reach;
use super::effects::definition::{EffectPartKind, RunnableDefinitions};
use super::effects::projectiles::ProjectileWorld;
use super::effect_lightprobe::{EffectLight, effect_light};
use super::effects::started::{EffectHost, PlacedEffect, RunId, StartedEffect, StartedEffects};
use super::flare_world::FlareWorld;
use super::leaves_halo3::LeavesWorld;
use super::light_volumes::{LightVolumeDefinition, VolumeWorld};
use super::liquid_halo2::LiquidWorld;
use super::particle_systems_halo1::CeParticleSystemDefinition;
use super::particles::{ParticleSystemDefinition, ParticleWorld, collision_heap::ParticleHeap};
use super::ripples::RippleWorld;
use super::screen_effect::{ScreenEffectDefinition, ScreenEffectWorld};
use super::effect_globals::EffectPriority;
use super::surroundings::Surroundings;
use super::tracers_halo4::TracerWorld;
use super::trail_world::{TrailDefinition, TrailWorld};
use crate::objects::antennas::AntennaWorld;
use crate::objects::cloth::ClothWorld;
use crate::objects::light_world::LightWorld;
use crate::objects::object_attachments::{Carried, CarriedThings};
use crate::objects::object_functions::names::{FunctionValue, FunctionsAt};
use crate::objects::object_placement::{LevelObject, LevelObjects, ObjectIndex, ObjectOrigin};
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

/// Where a running part stands, as an effect's location holds it. Every gen3
/// game's `effect_update` hides an effect whose location is outside every BSP
/// (its bsp byte 0xFF: Halo 3 Sapien 0x1404FB345, ODST 0x140562F85, Reach
/// 0x1405C4B35, Halo 4 0x14064E1D0) unless it penetrates walls or a cinematic
/// runs (Reach 0x140474F90 reads `cinematic_in_progress`, byte 5 of the
/// cinematic globals at TLS 0x568: "field of view is only active during a
/// cinematic" warns when it is clear, 0x140467459), which an editing view never
/// has.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PartLocation {
    /// Not looked up: an attachment of an object with no cluster, or an effect
    /// on a sky object. Nothing for the PVS to test.
    #[default]
    Unknown,
    /// Looked up, and in no cluster of any BSP.
    Outside,
    Cluster(ClusterReference),
}

impl PartLocation {
    /// What a lookup at a point found: none is outside every BSP.
    pub fn found(cluster: Option<ClusterReference>) -> Self {
        cluster.map_or(Self::Outside, Self::Cluster)
    }

    /// What is known of a place that may never have been looked up (an
    /// object's cluster): none is unknown.
    pub fn known(cluster: Option<ClusterReference>) -> Self {
        cluster.map_or(Self::Unknown, Self::Cluster)
    }

    pub fn cluster(self) -> Option<ClusterReference> {
        match self {
            Self::Cluster(cluster) => Some(cluster),
            Self::Unknown | Self::Outside => None,
        }
    }
}

pub struct RunningPart<'a, D> {
    pub key: PartKey,
    pub definition: &'a Arc<D>,
    pub now: CarriedNow<'a>,
    pub location: PartLocation,
    pub bounds: BoundingSphere,
    /// Part of an effect that is [`EffectFlags::through_walls`](super::effects::definition::EffectFlags::through_walls);
    /// a particle system outside every BSP only if it is
    /// [`EffectFlags::outside_bsps`](super::effects::definition::EffectFlags::outside_bsps).
    pub through_walls: bool,
}

impl<D> RunningPart<'_, D> {
    /// Its cluster, where it stands in one.
    pub fn cluster(&self) -> Option<ClusterReference> {
        self.location.cluster()
    }

    /// The location whose PVS decides whether a view draws it; unknown for a
    /// part of an effect that can be seen through walls, which only the
    /// frustum tests, outside or not.
    pub fn pvs_location(&self) -> PartLocation {
        if self.through_walls { PartLocation::Unknown } else { self.location }
    }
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
    /// The object of the effect that made it: a view that hides its type
    /// leaves it out.
    pub owner: Option<ObjectIndex>,
    /// Reach: what the budgets of `effect_globals` leave it.
    pub priority: EffectPriority,
    /// Reach: how far along its cast an object stands in the way.
    pub object_ahead: Option<f32>,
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
    /// By object: the permutations its things were hung on; `None` for a sky
    /// object.
    hung_on: Vec<Option<Arc<[Option<u16>]>>>,
    /// What the running effects' camo parts add to objects this step, in the
    /// game's order ([`Self::effect_camo`]).
    camo: Vec<CamoAdd>,
}

/// One camo part's active camo and shadow bytes added to one object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CamoAdd {
    object: ObjectIndex,
    amounts: [i32; 2],
}

/// The running effect that started part `key`; none for an attachment or what
/// follows a particle, whose keys have the top bit (`trail_world`'s and the
/// cheap particles'), else an effect's run is its `RunId`.
pub(crate) fn started_by(started: &StartedEffects, key: PartKey) -> Option<&StartedEffect> {
    (key.run & 0x8000_0000 == 0).then(|| started.get(RunId(key.run))).flatten()
}

/// What adds to a byte do, each held to 0..255 in turn: together one add held
/// between two bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ByteAdds {
    add: i32,
    low: i32,
    high: i32,
}

impl ByteAdds {
    /// No add: every byte stays.
    pub const NONE: Self = Self { add: 0, low: 0, high: 255 };

    /// These, then `amount` held to 0..255.
    #[must_use]
    pub fn then(self, amount: i32) -> Self {
        Self { add: self.add + amount, low: (self.low + amount).clamp(0, 255), high: (self.high + amount).clamp(0, 255) }
    }

    pub fn apply(self, byte: u8) -> u8 {
        (i32::from(byte) + self.add).clamp(self.low, self.high) as u8
    }
}

impl Default for ByteAdds {
    fn default() -> Self {
        Self::NONE
    }
}

/// What every running effect's camo part (`cmoe`) adds to its object, and
/// down its children where it asks: `effects_submit_cheap_attachments`
/// (Reach Sapien 0x1405C8A5D..0x1405C8C21; the 360's 0x82EA9570), Halo 4's
/// `EffectsSubmitCamoAttachment` (Sapien 0x1406483C0) and Halo 2
/// Anniversary's (0x1406462B0) evaluate
/// the part at its event's age (`s_camo_effect_definition::evaluate`,
/// [`CamoEffectDefinition::evaluate`](crate::render::render_active_camo_reach::CamoEffectDefinition::evaluate))
/// with the effect's object's functions, and, unless both bytes are 0, adds
/// them to the object's and, with `also apply to object children`, each
/// descendant's.
fn camo_adds(states: &ObjectStates, started: &StartedEffects, out: &mut Vec<CamoAdd>) {
    out.clear();
    let time = states.time();
    let objects = states.objects();
    for part in started.parts() {
        let EffectPartKind::Camo(definition) = &part.part.kind else { continue };
        let Some(age) = part.age(time) else { continue };
        let EffectHost::Object(at) = &part.run.host else { continue };
        if started.hides(part.run, states) {
            continue;
        }
        let (active, shadow) = definition.evaluate(age, time as f32, states.functions(at.object));
        if active == 0 && shadow == 0 {
            continue;
        }
        add_camo(objects, at.object, [active, shadow], definition.children, out);
    }
}

/// `amounts` added to `object`, then, with `children`, to each of its
/// descendants (Reach Sapien 0x1405C8C16 pushes an object's children).
fn add_camo(objects: &LevelObjects, object: ObjectIndex, amounts: [i32; 2], children: bool, out: &mut Vec<CamoAdd>) {
    let mut stack = vec![object];
    while let Some(object) = stack.pop() {
        out.push(CamoAdd { object, amounts });
        if children {
            stack.extend(objects.iter().filter(|(child, row)| row.parent == Some(object) && *child != object).map(|(child, _)| child));
        }
    }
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
            hung_on: hung_on(objects),
            ..Self::default()
        }
    }

    /// The sheets `carried` holds and nothing else: what runs in a world
    /// drawn without game shaders, whose sheets are drawn all the same. No
    /// effect starts, no light or other thing is hung.
    pub fn cloth_only(carried: CarriedThings, around: Arc<dyn Surroundings>) -> Self {
        let cloths = CarriedThings { cloths: carried.cloths, ..CarriedThings::default() };
        Self { cloths: ClothWorld::new(cloths.cloths.clone()), around: Some(around), carried: cloths, ..Self::default() }
    }

    pub fn step(&mut self, states: &ObjectStates, heap: &mut ParticleHeap, moment: &ObjectMoment<'_>) {
        if self.around.is_none() {
            return;
        }
        self.follow_permutations(states);
        let Some(around) = self.around.as_deref() else { return };
        // What nobody took: an object of its own has nothing to lay decals on.
        self.decals.clear();
        self.started.step(states, moment);
        camo_adds(states, &self.started, &mut self.camo);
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
        request_decals_reach(&cx, &mut self.decals);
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

    /// `object`'s active camo and shadow bytes, `own` its own, after what the
    /// running effects' camo parts add (`camo_adds`): each add held to 0..255
    /// in turn (Reach Sapien 0x1405C8BA1..0x1405C8BE7).
    pub fn effect_camo(&self, object: ObjectIndex, own: [u8; 2]) -> [u8; 2] {
        let adds = self.camo_bytes(object);
        [adds[0].apply(own[0]), adds[1].apply(own[1])]
    }

    /// `object`'s active camouflage, 0 to 1, `own` its own, after what the
    /// running effects' camo parts add to its byte ([`Self::effect_camo`]).
    /// Unchanged when none adds.
    pub fn effect_camo_amount(&self, object: ObjectIndex, own: f32) -> f32 {
        let adds = self.camo_bytes(object)[0];
        if adds == ByteAdds::NONE {
            return own;
        }
        f32::from(adds.apply((own.clamp(0.0, 1.0) * 255.0) as u8)) / 255.0
    }

    /// What the running effects' camo parts do to `object`'s active camo and
    /// shadow bytes, for a reader that has its own bytes only later (Reach's
    /// shadow byte: [`ShadowCandidate::camo`](crate::render::render_lightmap_shadows::ShadowCandidate::camo)).
    pub fn camo_bytes(&self, object: ObjectIndex) -> [ByteAdds; 2] {
        let mut adds = [ByteAdds::NONE; 2];
        for add in self.camo.iter().filter(|add| add.object == object) {
            for (bytes, amount) in adds.iter_mut().zip(add.amounts) {
                *bytes = bytes.then(amount);
            }
        }
        adds
    }

    /// The light of the lightprobe of the effect that started `key`, `at`
    /// where its part is ([`effect_light`]): the default sample for a part no
    /// effect started. None in a game without effect lightprobes.
    pub fn effect_light(&self, states: &ObjectStates, key: PartKey, at: [f32; 3]) -> Option<EffectLight> {
        let around = self.around.as_deref()?;
        effect_light(states, around, started_by(&self.started, key), at)
    }

    pub fn take_decals(&mut self) -> Vec<DecalRequest> {
        std::mem::take(&mut self.decals)
    }

    pub fn replace_objects(&mut self, objects: &LevelObjects, family: &[ObjectIndex], tags: &Tags) {
        if self.around.is_none() || family.is_empty() {
            return;
        }
        let carried = CarriedThings::of(objects, family, tags);
        self.carried.hung.extend(&carried.hung);
        self.hung_on.resize(objects.objects.len(), None);
        for object in family {
            if let Some(slot) = self.hung_on.get_mut(object.at()) {
                *slot = objects.objects.get(object.at()).and_then(hung_on_of);
            }
        }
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

    /// What objects hang on themselves follows the permutations they draw: one
    /// whose permutations changed since its things were hung (a region picked,
    /// another variant) hangs them again on the markers those draw, and the
    /// effects of its attachments find theirs anew, as
    /// `object_set_region_permutation` has `object_model_state_changed` do
    /// (Halo 3 Sapien 0x140957050, 0x14094EA00). A kind whose places are
    /// those of before runs on untouched; what effects made stays. Sounds keep
    /// their places: 0x14094EA00 refreshes the attachments' effects alone
    /// (type 2, 0x14094EAC7). A sheet is neither made nor dropped by a pick:
    /// it is made with its object (widgets 0x1409EF6D0) and finds its pins
    /// under the drawn permutations each time it runs (`ClothWorld`).
    fn follow_permutations(&mut self, states: &ObjectStates) {
        let mut changed = Vec::new();
        for (at, hung_on) in self.hung_on.iter_mut().enumerate().take(states.len()) {
            let Some(hung_on) = hung_on else { continue };
            let object = ObjectIndex(at as u32);
            let drawn = &states.row(object).permutations;
            if Arc::ptr_eq(hung_on, drawn) {
                continue;
            }
            if **hung_on != **drawn {
                changed.push(object);
            }
            *hung_on = Arc::clone(drawn);
        }
        if changed.is_empty() {
            return;
        }
        let drawn = |object: ObjectIndex| (object.at() < states.len()).then(|| &*states.row(object).permutations);
        let fresh = self.carried.hung.place_on(states.objects(), &changed, drawn);
        let changed = &changed[..];
        macro_rules! follow {
            ($($field:ident),+ => $rehang:expr) => {
                if $(!same_places(&self.carried.$field, &fresh.$field, changed))||+ {
                    $(
                        self.carried.$field.retain(|thing| !changed.contains(&thing.at.object));
                        self.carried.$field.extend(fresh.$field.iter().cloned());
                    )+
                    $rehang;
                }
            };
        }
        follow!(lights, cheap_lights => self.lights.rehang(changed, fresh.lights.clone(), fresh.cheap_lights.clone()));
        follow!(flares => self.flares.replace(changed, fresh.flares.clone()));
        follow!(trails => self.trails.rehang(changed, &fresh.trails));
        follow!(volumes => self.volumes.rehang(changed, fresh.volumes.clone()));
        follow!(tracers => self.tracers.rehang(changed, fresh.tracers.clone()));
        follow!(cheap_emitters => self.cheap.rehang(changed, fresh.cheap_emitters.clone()));
        follow!(particle_systems, widgets => self.classic.rehang(changed, fresh.particle_systems.clone(), fresh.widgets.clone()));
        follow!(liquids => self.liquids.rehang(changed, fresh.liquids.clone()));
        follow!(leaves => self.leaves.replace(changed, fresh.leaves.clone()));
        follow!(screen_effects => self.screens.rehang(changed, fresh.screen_effects.clone()));
        follow!(antennas => self.antennas.replace(changed, fresh.antennas.clone()));
        self.started.follow(states, changed);
    }

    /// What objects carry now, by kind, as [`Self::step`] last hung it.
    pub fn carried(&self) -> &CarriedThings {
        &self.carried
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
    let widget_look = |widget: &WidgetDefinition| {
        let look = match widget {
            WidgetDefinition::Glow(glow) => &glow.look,
            WidgetDefinition::LightVolume(volume) => &volume.look,
            WidgetDefinition::Lightning(lightning) => &lightning.look,
        };
        Arc::clone(look)
    };
    out.ce_widgets.extend(carried.widgets.iter().map(|widget| widget_look(&widget.definition)));
    // What hangs on a marker that the permutations drawn now lack can hang
    // once another is picked.
    let hangable = carried.hung.hangable();
    out.trails.extend(hangable.trails.iter().flat_map(TrailDefinition::elements).cloned());
    out.volumes.extend(hangable.volumes.iter().flat_map(LightVolumeDefinition::elements).cloned());
    out.tracers.extend(hangable.tracers);
    out.liquids.extend(hangable.liquids);
    out.leaves.extend(hangable.leaves);
    out.cheap_emitters.extend(hangable.cheap_emitters);
    out.antennas.extend(hangable.antennas);
    out.flares.extend(hangable.flares);
    out.lights.extend(hangable.lights);
    out.cheap_lights.extend(hangable.cheap_lights);
    out.screens.extend(hangable.screen_effects);
    for system in &hangable.particle_systems {
        ce_system(&mut out, system);
    }
    out.ce_widgets.extend(hangable.widgets.iter().map(|widget| widget_look(widget)));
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
    unique!(particles, trails, volumes, tracers, liquids, leaves, cheap_emitters, antennas, flares, lights, cheap_lights, screens, shields, ripples, ce_looks, ce_widgets);
    let mut decals = BTreeSet::new();
    out.decals.retain(|decal| decals.insert((decal.group, decal.path.clone())));
    out
}

/// By object, the permutations it draws as `objects` has it: what the things it
/// hangs on itself are hung on there.
fn hung_on(objects: &LevelObjects) -> Vec<Option<Arc<[Option<u16>]>>> {
    objects.objects.iter().map(hung_on_of).collect()
}

/// `None` for a sky object: what it hangs is the level's, and follows no pick.
fn hung_on_of(object: &LevelObject) -> Option<Arc<[Option<u16>]>> {
    (!matches!(object.origin, ObjectOrigin::Sky { .. })).then(|| Arc::clone(&object.permutations))
}

/// Whether the things of `changed` in `old` are those of `new`: the same
/// definitions, from the same sources, at the same places, in that order.
fn same_places<D>(old: &[Carried<D>], new: &[Carried<D>], changed: &[ObjectIndex]) -> bool {
    let mut old = old.iter().filter(|thing| changed.contains(&thing.at.object));
    let mut new = new.iter();
    loop {
        match (old.next(), new.next()) {
            (None, None) => return true,
            (Some(old), Some(new)) if Arc::ptr_eq(&old.definition, &new.definition) && old.at == new.at && old.source == new.source => {}
            _ => return false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::surroundings::GridSurroundings;
    use crate::game::world_clock::WorldClock;
    use crate::tag_files::object_load::{ObjectLoadSettings, load_object};
    use crate::tag_files::test_kits;
    use blam_tags::game::GameId;

    /// Halo CE draws a widget once, with the object that wears it (0x5E72C0):
    /// its look isn't among those the particles are drawn with.
    #[test]
    fn a_widget_is_not_listed_with_the_particles() {
        use crate::effects::classic_effects::CeSpriteLook;
        use crate::effects::sort_bias::SortBias;
        use crate::objects::object_attachments::{CarriedSource, Scales};
        use crate::objects::object_definitions::AttachmentPolicy;
        use crate::objects::object_functions::names::FunctionName;
        use crate::objects::object_markers::{Follow, MarkerAt};
        use crate::objects::widgets_halo1::CeLightningDefinition;
        use crate::render::render_blend_halo1::FramebufferBlend;
        use crate::tag_files::tag_options_halo1::FadeMode;
        let look = Arc::new(CeSpriteLook {
            bitmap: TagReference::default(),
            blend: FramebufferBlend::Add,
            nonlinear_tint: false,
            clamp: false,
            point_sampled: false,
            fades: FadeMode::None,
            sort: SortBias::default(),
            secondary: None,
        });
        let bolt = CeLightningDefinition {
            markers: Vec::new(),
            count: 1,
            jitter_source: None,
            thickness_source: None,
            tint_source: None,
            brightness_source: None,
            look: Arc::clone(&look),
            image: 0,
        };
        let worn = Carried {
            definition: Arc::new(WidgetDefinition::Lightning(bolt)),
            at: MarkerAt { object: ObjectIndex(0), marker: None, node: 0, local: blam_tags::math::matrix_math::IDENTITY_TRANSFORM, follow: Follow::Node },
            scales: Scales { primary: FunctionName::NONE, secondary: FunctionName::NONE },
            change_color: None,
            source: CarriedSource::Attachment { index: 0 },
            policy: AttachmentPolicy::default(),
        };
        let carried = CarriedThings { widgets: vec![worn], ..CarriedThings::default() };
        let listed = runnable(&carried, &StartedEffects::default(), None);
        assert!(listed.ce_looks.is_empty());
        assert!(matches!(&listed.ce_widgets[..], [only] if Arc::ptr_eq(only, &look)));
    }

    /// With `BLAM_TEST_H3EK`: the outskirts hog light carries a light and
    /// nothing else, and that light runs in the world of its effects.
    #[test]
    fn a_halo_3_light_alone_counts_as_an_effect() {
        let Some(kit) = test_kits::kit(GameId::Halo3) else { return };
        let tags = kit.tags();
        let path = r"objects\levels\solo\030_outskirts\hog_light\hog_light";
        let tag = TagReference { group: Some(u32::from_be_bytes(*b"scen")), path: path.to_owned() };
        let settings = ObjectLoadSettings { game_shaders: true, ..ObjectLoadSettings::default() };
        let loaded = load_object(&tag, &settings, &tags).unwrap_or_else(|error| panic!("{path}: {error}"));
        assert_eq!(loaded.carried.lights.len(), 1);
        let mut world = EffectWorld::new(&loaded.objects, (*loaded.carried).clone(), &[], Arc::new(GridSurroundings::default()), &tags);
        let states = ObjectStates::new(Arc::clone(&loaded.objects), &loaded.clips);
        let mut clock = WorldClock::for_game(GameId::Halo3);
        let step = clock.advance_ticks(1);
        let moment = ObjectMoment { time: clock.seconds(), dt: step.seconds() as f32, step, eyes: &[] };
        world.step(&states, &mut ParticleHeap::default(), &moment);
        let lights: Vec<_> = world.lights.iter().map(|light| light.tag.path.as_str()).collect();
        assert_eq!(lights, [path]);
    }
}

#[cfg(test)]
mod camo_tests {
    use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;

    use super::*;
    use crate::objects::object_placement::test_placed_object;

    /// The bytes take each add in turn and are held to 0..255 (Reach Sapien
    /// 0x1405C8BAB and 0x1405C8BD2); `also apply to object children` reaches
    /// every object under the effect's, and without it only the effect's own
    /// (the control).
    #[test]
    fn camo_amounts_accumulate_clamped_down_the_children() {
        // 0 ← 1 ← 2, and 3 alone.
        let parents = [None, Some(0), Some(1), None];
        let objects = LevelObjects {
            objects: parents
                .iter()
                .map(|parent| {
                    let mut object = test_placed_object(0, "", IDENTITY_TRANSFORM);
                    object.parent = parent.map(ObjectIndex);
                    object
                })
                .collect(),
            ..LevelObjects::default()
        };
        let mut world = EffectWorld::default();
        add_camo(&objects, ObjectIndex(0), [200, 10], true, &mut world.camo);
        add_camo(&objects, ObjectIndex(0), [100, -20], true, &mut world.camo);
        assert_eq!(world.effect_camo(ObjectIndex(2), [0, 0]), [255, 0], "held at both ends, down to the grandchild");
        assert_eq!(world.effect_camo(ObjectIndex(2), [0, 30]), [255, 20], "added to its own");
        assert_eq!(world.effect_camo(ObjectIndex(3), [7, 7]), [7, 7], "not a child");
        let mut own = EffectWorld::default();
        add_camo(&objects, ObjectIndex(0), [200, 10], false, &mut own.camo);
        assert_eq!([0, 1].map(|at| own.effect_camo(ObjectIndex(at), [0, 0])), [[200, 10], [0, 0]], "control: no children without the flag");
    }

    /// The adds taken together give every byte what taking them one by one,
    /// each held to 0..255, gives.
    #[test]
    fn byte_adds_together_are_the_adds_one_by_one() {
        let runs: [&[i32]; 5] = [&[], &[200, 100], &[-20, 30], &[300, -280, 10], &[-255, 255, -1]];
        for run in runs {
            let together = run.iter().fold(ByteAdds::NONE, |adds, amount| adds.then(*amount));
            for byte in [0u8, 1, 10, 30, 128, 254, 255] {
                let one_by_one = run.iter().fold(i32::from(byte), |byte, amount| (byte + amount).clamp(0, 255));
                assert_eq!(i32::from(together.apply(byte)), one_by_one, "{run:?} on {byte}");
            }
        }
        assert_eq!(ByteAdds::NONE.apply(77), 77);
    }

    /// A camo part's add reaches the amount the readers draw by; without one
    /// the own amount stays as it is, not cut to a byte.
    #[test]
    fn an_effects_camo_part_camouflages_its_object() {
        let objects = LevelObjects { objects: vec![test_placed_object(0, "", IDENTITY_TRANSFORM)], ..LevelObjects::default() };
        let mut world = EffectWorld::default();
        assert_eq!(world.effect_camo_amount(ObjectIndex(0), 0.3), 0.3, "control: nothing adds");
        add_camo(&objects, ObjectIndex(0), [255, 0], false, &mut world.camo);
        assert_eq!(world.effect_camo_amount(ObjectIndex(0), 0.0), 1.0);
        add_camo(&objects, ObjectIndex(0), [-155, 0], false, &mut world.camo);
        assert_eq!(world.effect_camo_amount(ObjectIndex(0), 0.0), 100.0 / 255.0);
    }
}

#[cfg(test)]
mod pvs_cluster_tests {
    use super::*;

    fn part(definition: &Arc<()>, location: PartLocation, through_walls: bool) -> RunningPart<'_, ()> {
        let now = CarriedNow {
            object: None,
            frame: [0.0; 12],
            functions: FunctionsAt::EMPTY,
            change_color: None,
            scales: [FunctionValue::ON; 2],
            time: 0.0,
            age: 0.0,
            made_by_effect: true,
        };
        RunningPart { key: PartKey { run: 0, slot: 0 }, definition, now, location, bounds: BoundingSphere::default(), through_walls }
    }

    /// A part of an effect that can penetrate walls gives the PVS nothing to
    /// test, inside a cluster or outside every BSP, as `effect_update` keeps
    /// such an effect visible before it looks at its location (Reach Sapien
    /// 0x1405C4B27); another part keeps its own.
    #[test]
    fn a_part_seen_through_walls_has_no_pvs_cluster() {
        let definition = Arc::new(());
        let four = PartLocation::Cluster(ClusterReference { bsp: 0, cluster: 4 });
        assert_eq!(part(&definition, four, false).pvs_location(), four);
        assert_eq!(part(&definition, four, true).pvs_location(), PartLocation::Unknown);
        assert_eq!(part(&definition, four, true).cluster(), Some(ClusterReference { bsp: 0, cluster: 4 }), "its own cluster stays for the rest");
        assert_eq!(part(&definition, PartLocation::Outside, false).pvs_location(), PartLocation::Outside);
        assert_eq!(part(&definition, PartLocation::Outside, true).pvs_location(), PartLocation::Unknown);
    }

    /// A lookup that finds no cluster is outside every BSP; an object that has
    /// none is not known to be anywhere.
    #[test]
    fn a_lookup_finds_outside_where_an_object_knows_nothing() {
        assert_eq!(PartLocation::found(None), PartLocation::Outside);
        assert_eq!(PartLocation::known(None), PartLocation::Unknown);
        let four = ClusterReference { bsp: 0, cluster: 4 };
        assert_eq!(PartLocation::found(Some(four)), PartLocation::Cluster(four));
        assert_eq!(PartLocation::known(Some(four)).cluster(), Some(four));
    }
}
