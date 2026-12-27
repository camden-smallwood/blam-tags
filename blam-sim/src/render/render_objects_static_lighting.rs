//! Object lighting in a level: one light per root object, which its children
//! copy (Ares `render/render_objects_static_lighting.cpp`
//! `object_update_cached_render_lighting` `:821`, G `0x18028B678` ✓).
//!
//! [`ObjectLighter`] is what seven games share: which objects are lit, in
//! which order, and what their rays meet. A game's own part is its
//! `GameLighting`: which sources it asks, how it samples the level, and how
//! its light mixes. Here is Halo 3's and ODST's.
//!
//! # Order
//!
//! A ray from an object may meet another one and takes that one's light, so
//! the other has to be lit first. The games light objects as they collect
//! them from each cluster's list, the last created first (Ares
//! `visibility_collection_objects.cpp:143`, `reference_list_add`), and what
//! was not lit yet when a ray met it fails that ray until the object is lit
//! again. `settle` gives what stands after that: the ground first. Of
//! objects that wait for each other the last created goes without, as in the
//! first pass of the games.
//!
//! # Halo 3 and ODST
//!
//! The first that answers counts (`lights_prepare_for_object_static_new`,
//! Ares `objects/object_lights.cpp:178`, G `0x1803AE77C` ✓):
//!
//! 1. model flag `model use sky lighting`: the sky probe;
//! 2. model flag `model use airprobe lighting`: the air probe blend;
//! 3. the placement's `light airprobe name`: that air probe (`all`: the
//!    blend);
//! 4. the object's stored probe: scenery the `Lbsp`'s `scenery probes`, a
//!    machine its `device machine probes[i].probes[0]` (MCC reads the
//!    per-BSP tag, G `0x1803AE77C`, `0x18022B708`);
//! 5. rays onto the structure and one lightmap texel
//!    ([`crate::geometry::geometry_sampling::sample`]), or the light of the
//!    scenery, machine or giant a ray meets before it;
//! 6. the air probe blend; 7. the sky probe;
//! 8. the default sample, with no dominant light.
//!
//! Not modelled: cinematic lighting, first-person objects, and the object
//! header flag that skips the stored probe (taken as clear).

// SH terms are indexed by channel and term.
#![allow(clippy::needless_range_loop)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use blam_tags::TagStruct;
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::{affine_inverse, compose, transform_point, transform_vector};
use blam_tags::math::real_math::{Aabb, BoundingSphere, cross, distance, dot, length, lerp, plus, plus_scaled, scaled, unit_or_unchanged, unit_or_up};
use blam_tags::math::{RealPoint3d, RealVector3d};
use blam_tags_definitions::runtime::TagReference;

use crate::effects::surroundings::{PointLightSampler, SurroundingLight};
use crate::game::game_rules::GameRules;
use crate::geometry::geometry_definitions::second_order_rotation;
use crate::geometry::geometry_sampling::{
    DEFAULT_LIGHTPROBE, LevelSampling, SampleOutcome, Sh9Light, default_sky_lightprobe, geometry_test_flags, level_airprobes, level_sampling_load, sample, sample_air_probes,
    sampled_bsps, sh_eval_direction,
};
use crate::geometry::lightprobe_definitions::Sh9Rgb;
use crate::models::render_model_markers::RenderModelPreviewNode;
use crate::objects::object_definitions::{ObjectDefinition, ObjectModel};
use crate::objects::object_lighting_flags::ObjectLightingFlags;
use crate::objects::object_placement::{LevelObject, LevelObjects, ObjectIndex, ObjectKinds, ObjectOrigin, ObjectType};
use crate::objects::object_rules::{MeasuredFrom, MountainRule};
use crate::objects::object_states::{ObjectLight, ObjectState, ObjectStates};
use crate::objects::placed_state::Life;
use crate::physics::box_bvh::BoxBvh;
use crate::physics::collision_bsp::{CollisionBspModel, CollisionTestFlags};
use crate::physics::collision_models::CollisionModel;
use crate::physics::collisions::{LeafLocator, LevelCollision};
use crate::render::chocolate_mountain_definitions::{ChocolateMountain, halo3_lighting_scale, halo3_mountain_scale};
use crate::render::render_objects_static_lighting_halo1::{DEFAULT_OBJECT_LIGHTING, Halo1LightingSource, Halo1ObjectLight, Halo1ObjectLighter};
use crate::render::render_objects_static_lighting_halo2::{self as halo2, Halo2ObjectLighter};
use crate::render::render_objects_static_lighting_halo4::{self as halo4, Halo4Lighter};
use crate::render::render_objects_static_lighting_odst::odst_sideways_stretch;
use crate::render::render_objects_static_lighting_reach::{self as reach, ReachLighter};
use crate::scenario::par_map::par_map;
use crate::scenario::scenario::Placement;
use crate::scenario::scenario_constants::BspMask;
use crate::scenario::scenario_lightmap::ObjectProbe;
use crate::scenario::scenario_zone_sets::BspSelection;
use crate::scenario::scenario_zone_state::Level;
use crate::tag_files::Tags;

// ---------------------------------------------------------------------------
// What differs between the games, as numbers

/// How a game lights its objects (`GameRules::objects.lighting`).
#[derive(Debug, Clone, Copy)]
pub struct LightingRules {
    /// The length of the ray straight down: Halo CE and 2 in world units,
    /// Halo 3 on in radii of the object, 0.4 at least.
    pub down_ray: f32,
    /// The rays of an object that searches the cardinal directions.
    pub sideways: &'static [[f32; 3]],
    /// How far above the middle the ray down starts, in radii.
    pub lift: f32,
    pub measured_from: MeasuredFrom,
    /// The sources in the order they are asked. [`LightSourceStep::Sideways`]
    /// after [`LightSourceStep::Ray`]: an object that searches the cardinal
    /// directions casts those rays alone.
    pub order: &'static [LightSourceStep],
    /// A dead biped lies: its first ray goes down the world, not down itself.
    pub dead_biped_rays: bool,
    /// An `object is always on the ceiling` looks up.
    pub ceiling_ray: bool,
    /// By `vehicle_type`: the vehicles that look down and up.
    pub flying_types: u32,
    pub rays_meet_objects: bool,
    /// The surface a ray hit throws light back at the object.
    pub bounce: bool,
    /// Bipeds and vehicles mix in the BSP's `authored light probe`.
    pub authored_probe: bool,
    pub mountain: MountainRule,
    pub blend: LightBlend,
}

impl LightingRules {
    /// Cardinal rays replace ordinary rays when they follow the ordinary
    /// source in the game's order. When asked first, they are an extra try.
    pub(crate) fn ordinary_rays(&self, searches_cardinal: bool) -> bool {
        if !searches_cardinal {
            return true;
        }
        let ray = self.order.iter().position(|step| *step == LightSourceStep::Ray);
        let sideways = self.order.iter().position(|step| *step == LightSourceStep::Sideways);
        !ray.zip(sideways).is_some_and(|(ray, sideways)| ray < sideways)
    }
}

/// One source of an object's light.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LightSourceStep {
    /// The probe the lightmap stores for this object.
    Stored,
    AirProbe,
    Ray,
    Sideways,
    /// The default the object's cluster or BSP names (Halo CE).
    Cluster,
    Sky,
    Default,
}

/// The share of the way that [`ObjectLighter::blend`] goes in one step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LightBlend {
    /// Halo 2: the sample counts at once, as for an object that comes back into
    /// view (0x819A58). Its step for one that moves by itself goes by a speed,
    /// which an edit does not give.
    AtOnce,
    /// Halo CE: at most 0.03 a component in one step, whatever the speed
    /// (Sapien 0x5E7960).
    Halo1,
    /// Halo 3 (Ares `render_objects_static_lighting.cpp:1108`) and ODST.
    Halo3,
    /// Reach (0x140B77C30).
    Reach,
    /// Halo 4 (0x140BD66F0).
    Halo4,
    /// Halo 2 Anniversary: 0.35, whatever the speed and the radius
    /// (0x14274DE48).
    Halo2A,
}

impl LightBlend {
    /// The share for an object of `radius` at `speed` units a second.
    fn share(self, speed: f32, radius: f32) -> f32 {
        let radius = if radius <= 0.0001 { 1.0 } else { radius };
        // From a walk to a fast vehicle.
        let hurry = ((speed - 0.15) / 29.85).clamp(0.0, 1.0) / radius;
        match self {
            Self::AtOnce | Self::Halo1 => 1.0,
            Self::Halo3 => (0.2 * hurry.min(1.0)).max(0.08),
            Self::Reach => {
                let v = (speed / radius).clamp(0.1, 5.0);
                (0.2 * v).max(0.1 / v) / 2.0
            }
            Self::Halo4 => {
                let v = hurry.clamp(0.1, 1.0);
                (0.1 * v).max(0.1 / v).min(1.0)
            }
            Self::Halo2A => 0.35,
        }
    }

    /// [`ObjectLighter::cubemap_step`].
    fn cubemap_step(self, reached: bool, speed: f32, radius: f32) -> f32 {
        match self {
            // Halo 3 Sapien 0x140815588 and, with the light there, 0x140815692;
            // ODST 0x1408B1568 and 0x1408B1672.
            Self::Halo3 if reached => 1.0,
            // Reach's fade stops with the light's (0x140B77C30).
            Self::Reach if reached => 0.0,
            Self::Halo3 | Self::Reach => self.share(speed, radius) * 0.5,
            // They fade no cubemap.
            Self::AtOnce | Self::Halo1 | Self::Halo4 | Self::Halo2A => 1.0,
        }
    }

    /// [`ObjectLighter::sample_due`].
    fn sample_due(self, moved: f32, frames: u32, radius: f32) -> bool {
        match self {
            // A large object in view is sampled in every frame (0x5E7960).
            Self::Halo1 => moved > 0.0,
            // Halo 2 has a distance alone (0x8196F0); its six frames between
            // samples are for its blend to hide.
            Self::AtOnce => moved > 0.05,
            // Halo 4 S 0x140BD6120, SA 0x140BD5630.
            Self::Halo3 | Self::Reach | Self::Halo4 | Self::Halo2A => {
                frames >= 6 && moved > 0.05f32.max(0.05f32.max(0.2 / frames as f32) * radius)
            }
        }
    }
}

/// The kinds of object a light ray meets. Halo 3, ODST and Reach OR objects,
/// scenery, machines and giants (`| 0x2181`, halo3.dll 0x180228A76, Reach
/// 0x14052A320) into the test; Halo 4 and Halo 2 Anniversary vehicles too;
/// Halo 2 meets every kind and its own arm sorts them out.
fn met_kinds(game: GameId) -> ObjectKinds {
    let still = ObjectKinds::SCENERY.union(ObjectKinds::of(ObjectType::Machine)).union(ObjectKinds::of(ObjectType::Giant));
    match game {
        GameId::HaloCe | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => ObjectKinds::NONE,
        GameId::Halo2 => ObjectKinds(u32::MAX),
        GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach => still,
        GameId::Halo4 | GameId::Halo2Amp => still.union(ObjectKinds::VEHICLES),
    }
}

// ---------------------------------------------------------------------------
// The lighter

/// What lights the objects of one level, kept with it: an edit samples again
/// without reading a tag.
pub struct ObjectLighter {
    level: Level,
    rules: LightingRules,
    definitions: LightDefinitions,
    /// `None`: a game whose levels have no light of objects.
    lighting: Option<Box<dyn GameLighting>>,
}

impl std::fmt::Debug for ObjectLighter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ObjectLighter").field("scenario", &self.level.scenario.path).field("rules", &self.rules).finish_non_exhaustive()
    }
}

/// One game's part of [`ObjectLighter`]. It holds its samplers and reads no
/// tag once it is made.
pub(crate) trait GameLighting: Send + Sync {
    /// The light of a root object. `Err` names an object whose light a ray
    /// asked for and which has none yet; the same question comes again when it
    /// has.
    fn light(&self, scene: &LightingScene<'_>, object: ObjectIndex) -> Result<ObjectLight, Unlit>;

    /// The light of an object that hangs on another: its root's, in the terms
    /// of its own kind and definition.
    fn child(&self, scene: &LightingScene<'_>, object: ObjectIndex, root_light: &ObjectLight) -> ObjectLight {
        let _ = (scene, object);
        root_light.clone()
    }

    /// The light of a point in the open.
    fn point(&self, level: &Level, at: [f32; 3]) -> SurroundingLight;

    /// The light of a point in the open from the placed air probes alone: an
    /// effect that is `lightprobe only sample airprobes` (Halo 4 and Halo 2
    /// Anniversary). A game without the flag samples as [`Self::point`].
    fn air_point(&self, level: &Level, at: [f32; 3]) -> SurroundingLight {
        self.point(level, at)
    }

    /// Before the objects of a level just loaded are lit.
    fn before_all(&self, scene: &LightingScene<'_>) {
        let _ = scene;
    }
}

/// The object whose light has to be known first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Unlit(pub(crate) ObjectIndex);

impl ObjectLighter {
    /// Reads what lights the objects of `level`: the lightmaps and materials
    /// its rays sample, and of every placed definition and the children of its
    /// variants what a ray meets of them.
    pub fn new(level: &Level, collision: Arc<LevelCollision>, tags: &Tags) -> Self {
        let mut level = level.clone();
        level.collision = collision;
        let game = level.scenario.game;
        let lighting: Option<Box<dyn GameLighting>> = match game {
            GameId::HaloCe => Some(Box::new(Halo1ObjectLighter::new(&level, Arc::clone(&level.collision), tags))),
            GameId::Halo2 => Some(Box::new(Halo2ObjectLighter::new(&level, Arc::clone(&level.collision), tags))),
            GameId::Halo3 | GameId::Halo3Odst => Some(Box::new(Halo3Lighter::new(&level, tags))),
            GameId::HaloReach => Some(Box::new(ReachLighter::new(&level, tags))),
            GameId::Halo4 | GameId::Halo2Amp => Some(Box::new(Halo4Lighter::new(&level, tags))),
            GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
        };
        let definitions = if lighting.is_some() { LightDefinitions::read(&level, tags) } else { LightDefinitions::default() };
        Self { rules: GameRules::of(Some(game)).objects.lighting, level, definitions, lighting }
    }

    /// Lights every object but the skies: the roots in parallel, one that a
    /// ray meets before the one that meets it, then what hangs on them.
    pub fn light_all(&self, states: &mut ObjectStates) {
        let Some(lighting) = self.lighting.as_deref() else { return };
        let objects = Arc::clone(states.objects());
        let lights = {
            let states = &*states;
            let stands: Vec<Stand<'_>> = objects.iter().map(|(object, _)| Stand::now(states.row(object))).collect();
            let definitions = self.definitions.of(&objects);
            let targets = RayTargets::new(&objects, &stands, &definitions);
            let scene = self.scene(&objects, &stands, &definitions, &targets, states.time());
            lighting.before_all(&scene);
            let roots = objects.iter().filter(|(object, entry)| entry.root == *object && !is_sky(entry)).map(|(object, _)| object);
            let mut lights = settle(lighting, &scene, roots.collect(), 0);
            for (object, entry) in objects.iter().filter(|(object, entry)| entry.root != *object && !is_sky(entry)) {
                if let Some(Some(root_light)) = lights.get(entry.root.at()) {
                    lights[object.at()] = Some(lighting.child(&scene, object, root_light));
                }
            }
            lights
        };
        for ((object, _), light) in objects.iter().zip(lights) {
            if let Some(light) = light {
                states.set_light(object, light);
            }
        }
    }

    /// The light `object` has at `transform`, everything else where `objects`
    /// has it. What hangs on another object has its root's.
    pub fn light_one(&self, objects: &LevelObjects, object: ObjectIndex, transform: &[f32; 12]) -> ObjectLight {
        let (Some(lighting), Some(entry)) = (self.lighting.as_deref(), objects.get(object)) else { return ObjectLight::None };
        if is_sky(entry) {
            return ObjectLight::None;
        }
        // The object's family goes where it goes.
        let moved = compose(transform, &affine_inverse(&entry.transform));
        let mut stands: Vec<Stand<'_>> = objects.iter().map(|(_, entry)| Stand::at_rest(entry)).collect();
        for member in objects.family(object) {
            if let Some(stand) = stands.get_mut(member.at()) {
                stand.transform = if member == object { *transform } else { compose(&moved, &stand.transform) };
            }
        }
        let definitions = self.definitions.of(objects);
        let targets = RayTargets::new(objects, &stands, &definitions);
        let scene = self.scene(objects, &stands, &definitions, &targets, 0.0);
        let mut lights = settle(lighting, &scene, vec![entry.root], 1);
        let light = lights.get_mut(entry.root.at()).and_then(Option::take).unwrap_or_default();
        if entry.root == object { light } else { lighting.child(&scene, object, &light) }
    }

    fn scene<'a>(
        &'a self,
        objects: &'a LevelObjects,
        stands: &'a [Stand<'a>],
        definitions: &'a [Option<&'a LightDefinition>],
        targets: &'a RayTargets<'a>,
        time: f64,
    ) -> LightingScene<'a> {
        LightingScene { level: &self.level, rules: &self.rules, time, objects, stands, definitions, targets, lights: &[], refused: &[] }
    }

    /// Whether an object that is being moved is sampled again: its center is
    /// `moved` from the last sampled point, `frames` drawn frames ago. The
    /// games' longer intervals for small and far objects only save time.
    pub fn sample_due(&self, moved: f32, frames: u32, radius: f32) -> bool {
        self.rules.blend.sample_due(moved, frames, radius)
    }

    /// What one drawn frame adds to the weight of the cubemap an object fades
    /// to. `reached`: before the frame the shown light was near its sample.
    pub fn cubemap_step(&self, reached: bool, speed: f32, radius: f32) -> f32 {
        self.rules.blend.cubemap_step(reached, speed, radius)
    }

    /// `root`'s light on an object that hangs on it and shows `own`: what is
    /// its own by its kind and definition stays (`GameLighting::child`).
    pub fn inherited(own: &ObjectLight, root: &ObjectLight) -> ObjectLight {
        match (own, root) {
            (ObjectLight::Halo1(own), ObjectLight::Halo1(root)) => {
                ObjectLight::Halo1(Arc::new(Halo1ObjectLight { casts_shadow: own.casts_shadow, ..**root }))
            }
            (ObjectLight::Halo3(own), ObjectLight::Halo3(root)) if own.mountain_min_luminance != root.mountain_min_luminance => {
                ObjectLight::Halo3(Arc::new(Halo3ObjectLight { mountain_min_luminance: own.mountain_min_luminance, source: LightingSource::Parent, ..**root }))
            }
            _ => root.clone(),
        }
    }

    /// One step, for one drawn frame, from the light an object shows toward
    /// its newest sample, and whether it is there: then the caller stops.
    /// `speed` in units a second is 0 in a drag. An object that was not lit or
    /// not drawn in the frame before takes its sample as it is.
    pub fn blend(&self, shown: &ObjectLight, sampled: &ObjectLight, speed: f32, radius: f32) -> (ObjectLight, bool) {
        let share = self.rules.blend.share(speed, radius);
        if self.rules.blend == LightBlend::AtOnce {
            return (sampled.clone(), true);
        }
        let step = match (shown, sampled) {
            (ObjectLight::Halo1(shown), ObjectLight::Halo1(sampled)) => shown.toward(sampled).map(|light| ObjectLight::Halo1(Arc::new(light))),
            (ObjectLight::Halo3(shown), ObjectLight::Halo3(sampled)) => shown.toward(sampled, share).map(|light| ObjectLight::Halo3(Arc::new(light))),
            (ObjectLight::Reach(shown), ObjectLight::Reach(sampled)) => shown.toward(sampled, share).map(|light| ObjectLight::Reach(Arc::new(light))),
            (ObjectLight::Halo4(shown), ObjectLight::Halo4(sampled)) => shown.toward(sampled, share).map(|light| ObjectLight::Halo4(Arc::new(light))),
            // Nothing to come from.
            (ObjectLight::None | ObjectLight::Halo1(_) | ObjectLight::Halo2(_) | ObjectLight::Halo3(_) | ObjectLight::Reach(_) | ObjectLight::Halo4(_), _) => {
                return (sampled.clone(), true);
            }
        };
        match step {
            Some(light) => (light, false),
            None => (shown.clone(), true),
        }
    }

    /// The light of a point in the open, for particles, contrails and weather.
    pub fn points(self: &Arc<Self>) -> Arc<dyn PointLightSampler> {
        Arc::new(PointLight(Arc::clone(self)))
    }
}

/// [`ObjectLighter::points`].
#[derive(Debug)]
struct PointLight(Arc<ObjectLighter>);

impl PointLightSampler for PointLight {
    fn at(&self, point: [f32; 3]) -> SurroundingLight {
        match &self.0.lighting {
            Some(lighting) => lighting.point(&self.0.level, point),
            None => surrounding_light(&Sh9Light::default_sample(), DEFAULT_SAMPLE_DIFFUSE),
        }
    }

    fn air_at(&self, point: [f32; 3]) -> SurroundingLight {
        match &self.0.lighting {
            Some(lighting) => lighting.air_point(&self.0.level, point),
            None => surrounding_light(&Sh9Light::default_sample(), DEFAULT_SAMPLE_DIFFUSE),
        }
    }
}

/// The light of an object opened alone: the game's default probe turned about
/// the vertical by `angle`, Halo CE's and Halo 2's default lighting. The
/// default lobes of Halo 4 and Halo 2 Anniversary stand upright, so no turn
/// changes them. `None` for a game that has none of its own.
pub fn studio_light(game: GameId, angle: f32) -> ObjectLight {
    match game {
        GameId::HaloCe => ObjectLight::Halo1(Arc::new(Halo1ObjectLight {
            lighting: DEFAULT_OBJECT_LIGHTING,
            source: Halo1LightingSource::NoBsp,
            casts_shadow: false,
        })),
        GameId::Halo2 => ObjectLight::Halo2(Arc::new(halo2::studio_light())),
        GameId::Halo3 | GameId::Halo3Odst => {
            let probe = turned_probe(angle);
            let ([x, y, z, _], [r, g, b, _], contrast) = dominant_light(&probe);
            // Keep the authored mean as an isotropic studio fill. The kit's
            // PRT shaders divide by RAVI at the normal; a directional fill
            // can drive that denominator down while the separate key is on.
            let fill = DEFAULT_PROBE.map(|channel| {
                let mut terms = [0.0; 9];
                terms[0] = channel[0];
                terms
            });
            let sample = Sh9Light { sh: Sh9Rgb(fill), dominant_direction: [x, y, z], dominant_intensity: [r, g, b], contrast };
            ObjectLight::Halo3(Arc::new(Halo3ObjectLight::new(sample)))
        }
        GameId::HaloReach => ObjectLight::Reach(Arc::new(reach::studio_light(angle))),
        GameId::Halo4 | GameId::Halo2Amp => ObjectLight::Halo4(Arc::new(halo4::studio_light())),
        GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => ObjectLight::None,
    }
}

// ---------------------------------------------------------------------------
// The order

fn is_sky(object: &LevelObject) -> bool {
    match object.origin {
        ObjectOrigin::Sky { .. } => true,
        ObjectOrigin::Placed { .. } | ObjectOrigin::VariantChild { .. } | ObjectOrigin::Held { .. } | ObjectOrigin::Made | ObjectOrigin::Opened => false,
    }
}

/// An object whose light is still asked for.
struct Waiting {
    object: ObjectIndex,
    /// Whose light it goes without: they wait for its own.
    refused: Vec<ObjectIndex>,
}

/// The lights of `wanted` and of what their rays meet, per object of the
/// scene; `None` for every other. The result depends on neither `threads` nor
/// the order of `wanted`.
fn settle(lighting: &dyn GameLighting, scene: &LightingScene<'_>, wanted: Vec<ObjectIndex>, threads: usize) -> Vec<Option<ObjectLight>> {
    let mut lights: Vec<Option<ObjectLight>> = vec![None; scene.objects.objects.len()];
    let mut waiting: Vec<Waiting> = wanted.into_iter().map(|object| Waiting { object, refused: Vec::new() }).collect();
    while !waiting.is_empty() {
        let known: &[Option<ObjectLight>] = &lights;
        let answers = par_map(&waiting, threads, |entry| lighting.light(&LightingScene { lights: known, refused: &entry.refused, ..*scene }, entry.object));
        let mut waits: BTreeMap<ObjectIndex, ObjectIndex> = BTreeMap::new();
        let mut still = Vec::new();
        for (entry, answer) in waiting.into_iter().zip(answers) {
            match answer {
                Ok(light) => {
                    if let Some(slot) = lights.get_mut(entry.object.at()) {
                        *slot = Some(light);
                    }
                }
                Err(Unlit(on)) => {
                    waits.insert(entry.object, on);
                    still.push(entry);
                }
            }
        }
        // An object lit by itself asks for others that nobody wanted.
        let unasked: BTreeSet<ObjectIndex> =
            waits.values().copied().filter(|on| !waits.contains_key(on) && lights.get(on.at()).is_some_and(Option::is_none)).collect();
        for last in last_of_each_ring(&waits) {
            if let (Some(entry), Some(&on)) = (still.iter_mut().find(|entry| entry.object == last), waits.get(&last)) {
                entry.refused.push(on);
            }
        }
        still.extend(unasked.into_iter().map(|object| Waiting { object, refused: Vec::new() }));
        waiting = still;
    }
    lights
}

/// Of every ring of objects that wait for each other, the last created.
/// `waits`: who waits for whom.
fn last_of_each_ring(waits: &BTreeMap<ObjectIndex, ObjectIndex>) -> Vec<ObjectIndex> {
    let mut walk_of: BTreeMap<ObjectIndex, usize> = BTreeMap::new();
    let mut found = Vec::new();
    for (walk, &start) in waits.keys().enumerate() {
        let mut at = start;
        // To the end of the chain, or to where a walk has been.
        while let Some(&next) = waits.get(&at)
            && !walk_of.contains_key(&at)
        {
            walk_of.insert(at, walk);
            at = next;
        }
        if walk_of.get(&at) != Some(&walk) {
            continue;
        }
        let (mut last, mut on) = (at, at);
        while let Some(&next) = waits.get(&on) {
            last = last.max(next);
            on = next;
            if on == at {
                break;
            }
        }
        found.push(last);
    }
    found
}

// ---------------------------------------------------------------------------
// What a game's part is given

/// How an object stands while the light is worked out.
#[derive(Clone, Copy)]
pub(crate) struct Stand<'a> {
    transform: [f32; 12],
    velocity: [f32; 3],
    /// Skinning rows, three a node.
    pose: Option<&'a [[f32; 4]]>,
    permutations: &'a [Option<u16>],
    instances: u128,
    dead: bool,
    shown: bool,
}

impl<'a> Stand<'a> {
    fn now(row: &'a ObjectState) -> Self {
        Self {
            transform: row.transform,
            velocity: row.velocity,
            pose: row.pose.as_deref(),
            permutations: &row.permutations,
            instances: row.instances,
            dead: row.placed.life == Life::PlacedDead,
            shown: row.shown,
        }
    }

    fn at_rest(object: &'a LevelObject) -> Self {
        Self {
            transform: object.transform,
            velocity: [0.0; 3],
            pose: object.pose.as_deref(),
            permutations: &object.permutations,
            instances: object.instances,
            dead: object.placed.life == Life::PlacedDead,
            shown: true,
        }
    }

    /// Where node `index` of `nodes` stands in the world. An object whose
    /// model has no such node: where the object stands.
    fn node_in_world(&self, nodes: &[RenderModelPreviewNode], index: usize) -> [f32; 12] {
        let Some(node) = nodes.get(index) else { return self.transform };
        let at_rest = affine_inverse(&of_rows(&node.inverse_bind));
        compose(&self.skin_in_world(index), &at_rest)
    }

    /// Takes a rest-pose vertex on `index` to the world.
    fn skin_in_world(&self, index: usize) -> [f32; 12] {
        let row = index * 3;
        match self.pose.and_then(|rows| rows.get(row..row + 3)) {
            Some(&[a, b, c]) => compose(&self.transform, &of_rows(&[a, b, c])),
            Some(_) | None => self.transform,
        }
    }
}

/// Three rows as a transform (forward, left, up, position).
fn of_rows(rows: &[[f32; 4]; 3]) -> [f32; 12] {
    std::array::from_fn(|at| rows[at % 3][at / 3])
}

/// Everything a game's part may ask while it lights one object.
#[derive(Clone, Copy)]
pub(crate) struct LightingScene<'a> {
    pub(crate) level: &'a Level,
    pub(crate) rules: &'a LightingRules,
    /// Of the game's clock, in seconds.
    pub(crate) time: f64,
    pub(crate) objects: &'a LevelObjects,
    stands: &'a [Stand<'a>],
    /// Per definition of `objects`.
    definitions: &'a [Option<&'a LightDefinition>],
    targets: &'a RayTargets<'a>,
    /// Per object; `None` until it is known.
    lights: &'a [Option<ObjectLight>],
    refused: &'a [ObjectIndex],
}

/// An object to be lit.
pub(crate) struct Subject<'a> {
    pub(crate) object: ObjectIndex,
    pub(crate) kind: ObjectType,
    pub(crate) transform: [f32; 12],
    pub(crate) velocity: [f32; 3],
    /// The sphere its light is sampled from.
    pub(crate) sphere: BoundingSphere,
    pub(crate) dead: bool,
    /// Vehicles by their type, bipeds and creatures by their physics.
    pub(crate) flying: bool,
    pub(crate) flags: ObjectLightingFlags,
    pub(crate) has_model: bool,
    /// The scenario's row it was made from.
    pub(crate) placement: Option<&'a Placement>,
}

impl Subject<'_> {
    pub(crate) fn center(&self) -> RealPoint3d {
        point_of(self.sphere.center)
    }

    /// Its own up axis, of length 1.
    pub(crate) fn up(&self) -> [f32; 3] {
        let [_, _, _, _, _, _, x, y, z, ..] = self.transform;
        unit_or_up([x, y, z])
    }
}

/// What a light ray meets first.
pub(crate) enum Met<'a> {
    /// No object before the level: the ray samples the level.
    Level,
    /// An object that has no light to give: the ray fails.
    Dark,
    Light {
        light: &'a ObjectLight,
        /// Inside a ship, how much of its light comes in.
        share: Option<f32>,
        /// Where along the ray the object stands, 0 to 1.
        t: f32,
    },
}

/// An object in a ray's way.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MetObject {
    pub(crate) object: ObjectIndex,
    /// The collision node, used by Halo 2 to map the hit back to the render mesh.
    pub(crate) node: u16,
    /// Along the ray, 0 to 1.
    pub(crate) t: f32,
    /// The hit is on a material that takes the light inside of the object.
    interior: bool,
}

type RestGeometryAtHit<'a> = ([f32; 12], &'a [Option<u16>], u128);

impl<'a> LightingScene<'a> {
    pub(crate) fn rest_geometry_at_hit(&self, met: &MetObject) -> Option<RestGeometryAtHit<'a>> {
        let stand = self.stands.get(met.object.at())?;
        let from_world = affine_inverse(&stand.skin_in_world(usize::from(met.node)));
        Some((from_world, stand.permutations, stand.instances))
    }

    /// `object` as it is lit. `None` for an index the table does not have.
    pub(crate) fn subject(&self, object: ObjectIndex) -> Option<Subject<'a>> {
        let (objects, level) = (self.objects, self.level);
        let entry = objects.get(object)?;
        let stand = self.stands.get(object.at())?;
        let definition = objects.definition_of(object);
        let flags = definition.map(|definition| definition.lighting).unwrap_or_default();
        let origin = [stand.transform[9], stand.transform[10], stand.transform[11]];
        let sphere = definition.map_or(BoundingSphere { center: origin, radius: 0.0 }, |definition| definition.lighting_bounds.world(&stand.transform));
        let flies = entry.definition.and_then(|at| self.definitions.get(at as usize).copied().flatten()).is_some_and(|own| own.flies);
        Some(Subject {
            object,
            kind: entry.kind,
            transform: stand.transform,
            velocity: stand.velocity,
            sphere,
            dead: stand.dead,
            flying: flags.flying || flies,
            flags,
            has_model: definition.is_some_and(|definition| definition.model.is_some()),
            placement: match entry.origin {
                // The placement index can change after an insertion or deletion.
                // The creation index is stable, and only initial rows have
                // authored probes in this level's sampler.
                ObjectOrigin::Placed { created, .. } => level.objects.get(created as usize)
                    .and_then(|created| level.scenario.placements.get(created.placement as usize))
                    .map(|placement| &**placement),
                ObjectOrigin::VariantChild { .. } | ObjectOrigin::Held { .. } | ObjectOrigin::Sky { .. } | ObjectOrigin::Made | ObjectOrigin::Opened => None,
            },
        })
    }

    /// The nearest object in the way of `ray`, whatever the level has in
    /// between. The asking object is passed through.
    pub(crate) fn met_object(&self, asking: ObjectIndex, ray: &LightRay) -> Option<MetObject> {
        if self.rules.rays_meet_objects { self.targets.meet(asking, ray) } else { None }
    }

    /// The light `met` has now: its root's. `None` where there is none to be
    /// had: the asking object's own, or one that waits for the asking one.
    pub(crate) fn light_of(&self, met: ObjectIndex, asking: ObjectIndex) -> Result<Option<&'a ObjectLight>, Unlit> {
        let root = self.objects.get(met).map_or(met, |entry| entry.root);
        if root == asking || self.refused.contains(&root) {
            return Ok(None);
        }
        match self.lights.get(root.at()) {
            Some(Some(ObjectLight::None)) | None => Ok(None),
            Some(Some(light)) => Ok(Some(light)),
            Some(None) => Err(Unlit(root)),
        }
    }

    /// What `ray` meets first. `structure`: how far along it the level is hit,
    /// asked only where an object is in the way
    /// (`c_geometry_sampler::sample`, halo3.dll 0x18022BD70, copies the met
    /// object's cached light; an object without one fails the ray).
    pub(crate) fn meets(&self, subject: &Subject<'_>, ray: &LightRay, structure: impl FnOnce() -> Option<f32>) -> Result<Met<'a>, Unlit> {
        // `sample enviroment lighting only ignore object lighting`.
        if subject.flags.environment_only {
            return Ok(Met::Level);
        }
        let Some(met) = self.met_object(subject.object, ray) else { return Ok(Met::Level) };
        if structure().is_some_and(|t| t <= met.t) {
            return Ok(Met::Level);
        }
        let Some(light) = self.light_of(met.object, subject.object)? else { return Ok(Met::Dark) };
        Ok(Met::Light { light, share: met.interior.then(|| self.share_inside(met.object, ray.start)).flatten(), t: met.t })
    }

    /// How much of the light around `object` comes to `at` inside of it
    /// (`get_volume_sample_at_location`): its model's `volume samples` within
    /// a unit of the point, the nearer the heavier, never less than a tenth.
    /// The point is taken to the first node of the object's root. `None`: the
    /// model stores none.
    fn share_inside(&self, object: ObjectIndex, at: [f32; 3]) -> Option<f32> {
        let entry = self.objects.get(object)?;
        let samples = &self.definitions.get(entry.definition? as usize).copied().flatten()?.blocker.as_ref()?.samples;
        if samples.is_empty() {
            return None;
        }
        let nodes = self.objects.definition_of(entry.root).and_then(|root| root.model.as_ref()).map_or(&[][..], |model| &model.nodes[..]);
        let root = self.stands.get(entry.root.at())?.node_in_world(nodes, 0);
        Some(volume_share(samples, transform_point(&affine_inverse(&root), at)))
    }
}

/// Whether a source answers, in the game's order: the first that does.
pub(crate) fn first_light<T>(order: &[LightSourceStep], mut ask: impl FnMut(LightSourceStep) -> Result<Option<T>, Unlit>) -> Result<Option<T>, Unlit> {
    for &step in order {
        if let Some(light) = ask(step)? {
            return Ok(Some(light));
        }
    }
    Ok(None)
}

pub(crate) fn point_of([x, y, z]: [f32; 3]) -> RealPoint3d {
    RealPoint3d { x, y, z }
}

// ---------------------------------------------------------------------------
// Rays

/// One light ray: it ends at `start + along`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct LightRay {
    pub(crate) start: [f32; 3],
    pub(crate) along: [f32; 3],
}

impl LightRay {
    pub(crate) fn point(&self) -> RealPoint3d {
        point_of(self.start)
    }

    pub(crate) fn vector(&self) -> RealVector3d {
        let [i, j, k] = self.along;
        RealVector3d { i, j, k }
    }
}

/// What the rays of one object depend on.
pub(crate) struct RayPlan {
    pub(crate) kind: ObjectType,
    pub(crate) center: [f32; 3],
    pub(crate) radius: f32,
    /// The object's own up, of length 1.
    pub(crate) up: [f32; 3],
    pub(crate) dead: bool,
    pub(crate) flying: bool,
    /// It hangs from a ceiling.
    pub(crate) ceiling: bool,
    /// A vehicle over 2 units in radius starts near its middle (the scenario's
    /// `big vehicle use center point for light sampling`).
    pub(crate) big_from_center: bool,
    /// The part of itself by which the ray along the object's own down starts
    /// behind the middle.
    pub(crate) behind: f32,
}

impl RayPlan {
    /// The rays in order (`lights_distant_lighting_at_point_new`, Ares
    /// `object_lights.cpp:455`, G `0x1803AEC3C` ✓). With `r` the radius, 0.05
    /// at least, and `R` the same, 0.4 at least: on the ceiling up 3R from
    /// below the middle; flying down and up 2R; a dead biped down 10R, then
    /// along its own down 3R and 4R; scenery or a biped along its own down 3R
    /// and 4R, then down 10R; anything else down 10R. The rays down start `r`
    /// above the middle; a dead biped's second one a tenth of `R` above it
    /// along the world's up.
    pub(crate) fn rays(&self, rules: &LightingRules) -> Vec<LightRay> {
        const UP: [f32; 3] = [0.0, 0.0, 1.0];
        let r = self.radius.max(0.05);
        let reach = r.max(0.4);
        let ray = |offset: [f32; 3], along: [f32; 3]| LightRay { start: plus(self.center, offset), along };
        let lift = if self.kind == ObjectType::Vehicle && r > 2.0 && self.big_from_center { r * 0.1 } else { r * rules.lift };
        let down = ray(scaled(UP, lift), scaled(UP, -reach * rules.down_ray));
        let along_itself = scaled(self.up, -reach * 3.0);
        let from_above_itself = ray(scaled(self.up, r), scaled(self.up, -reach * 4.0));
        if self.ceiling {
            vec![ray(scaled(UP, r * -0.1), scaled(UP, reach * 3.0))]
        } else if self.flying {
            vec![ray([0.0; 3], scaled(UP, reach * -2.0)), ray([0.0; 3], scaled(UP, reach * 2.0))]
        } else if self.kind == ObjectType::Biped && self.dead && rules.dead_biped_rays {
            vec![down, ray(scaled(UP, reach * 0.1), along_itself), from_above_itself]
        } else if matches!(self.kind, ObjectType::Scenery | ObjectType::Biped) {
            vec![ray(scaled(along_itself, -self.behind), along_itself), from_above_itself, down]
        } else {
            vec![down]
        }
    }
}

/// The rays of an object that searches the cardinal directions
/// (`lightmap_sample_raycast_sideways`, Ares `object_lights.cpp:162`), each
/// `stretch` times as long and started `behind` of itself back.
pub(crate) fn sideways_rays(rules: &LightingRules, center: [f32; 3], stretch: f32, behind: f32) -> Vec<LightRay> {
    let ray = |v: &[f32; 3]| {
        let along = scaled(*v, stretch);
        LightRay { start: plus_scaled(center, along, -behind), along }
    };
    rules.sideways.iter().map(ray).collect()
}

/// What a light ray can meet of the objects of a scene.
pub(crate) struct RayTargets<'a> {
    /// Ascending by object.
    placed: Vec<PlacedBsp<'a>>,
    /// Over `placed`.
    bvh: BoxBvh,
}

/// One collision BSP of one object, where it stands.
struct PlacedBsp<'a> {
    object: ObjectIndex,
    node: u16,
    blocker: &'a Blocker,
    bsp: &'a CollisionBspModel,
    from_world: [f32; 12],
}

impl<'a> RayTargets<'a> {
    fn new(objects: &'a LevelObjects, stands: &[Stand<'a>], definitions: &[Option<&'a LightDefinition>]) -> Self {
        let mut placed = Vec::new();
        let mut boxes = Vec::new();
        for ((object, entry), stand) in objects.iter().zip(stands) {
            let in_the_world = match entry.origin {
                ObjectOrigin::Placed { .. } | ObjectOrigin::VariantChild { .. } | ObjectOrigin::Opened => true,
                ObjectOrigin::Held { .. } | ObjectOrigin::Sky { .. } | ObjectOrigin::Made => false,
            };
            let definition = entry.definition.and_then(|at| definitions.get(at as usize).copied().flatten());
            let Some(blocker) = definition.and_then(|definition| definition.blocker.as_ref()).filter(|_| in_the_world && stand.shown) else { continue };
            for (node, at) in blocker.drawn(stand.permutations) {
                let (Some(bsp), Some(bounds)) = (blocker.collision.bsps.get(at), blocker.boxes.get(at)) else { continue };
                if usize::from(node) >= blocker.model.nodes.len() {
                    continue;
                }
                let to_world = stand.node_in_world(&blocker.model.nodes, usize::from(node));
                placed.push(PlacedBsp { object, node, blocker, bsp, from_world: affine_inverse(&to_world) });
                boxes.push(bounds.transformed(&to_world));
            }
        }
        Self { placed, bvh: BoxBvh::build(&boxes) }
    }

    /// The nearest object a ray meets but `asking`, front faces alone; of two
    /// at one distance the later one, as `collision_test_vector` keeps it.
    fn meet(&self, asking: ObjectIndex, ray: &LightRay) -> Option<MetObject> {
        // Room for rounding: the box of a floor has no height.
        const PADDING: f32 = 1e-3;
        let flags = CollisionTestFlags::new(CollisionTestFlags::FRONT_FACING | CollisionTestFlags::IGNORE_INVISIBLE);
        let mut near = Vec::new();
        self.bvh.segment(ray.start, ray.along, PADDING, &mut near);
        let mut best: Option<MetObject> = None;
        for placed in near.into_iter().filter_map(|at| self.placed.get(at as usize)).filter(|placed| placed.object != asking) {
            let [i, j, k] = transform_vector(&placed.from_world, ray.along);
            let start = point_of(transform_point(&placed.from_world, ray.start));
            let reach = best.map_or(1.0, |best| best.t);
            let Some(hit) = placed.bsp.test_vector(start, RealVector3d { i, j, k }, reach, flags).filter(|hit| hit.t <= reach) else { continue };
            if best.is_some_and(|other| hit.t == other.t && placed.object < other.object) {
                continue;
            }
            let material = placed.bsp.surfaces.get(hit.surface as usize).and_then(|surface| usize::try_from(surface.material).ok());
            let interior = material.is_some_and(|material| placed.blocker.interior.get(material) == Some(&true));
            best = Some(MetObject { object: placed.object, node: placed.node, t: hit.t, interior });
        }
        best
    }
}

// ---------------------------------------------------------------------------
// What the rays need of the definitions

/// What object lighting reads of the definitions of a level's objects beyond
/// their [`ObjectDefinition`], by group and tag path. `None`: it did not load.
#[derive(Default)]
struct LightDefinitions(BTreeMap<DefinitionName, Option<LightDefinition>>);

/// A definition's group and its path in small letters.
type DefinitionName = (u32, String);

fn definition_name(tag: &TagReference) -> DefinitionName {
    (tag.group.unwrap_or_default(), tag.path.to_ascii_lowercase())
}

pub(crate) struct LightDefinition {
    /// A biped or creature whose `physics` flags say `flying`.
    flies: bool,
    /// `None`: a light ray passes through it.
    blocker: Option<Blocker>,
}

/// What a ray meets of an object.
struct Blocker {
    collision: Arc<CollisionModel>,
    model: Arc<ObjectModel>,
    /// Around each BSP of `collision`, in its node's space.
    boxes: Vec<Aabb>,
    /// Per material of the collision model: `rad xfer interior`.
    interior: Vec<bool>,
    /// Empty where no material is an interior.
    samples: Vec<VolumeSample>,
}

impl LightDefinitions {
    /// The definitions of every placed object and of all that their variants
    /// make.
    fn read(level: &Level, tags: &Tags) -> Self {
        let game = level.scenario.game;
        let rules = GameRules::of(Some(game)).objects.lighting;
        let met = if rules.rays_meet_objects { met_kinds(game) } else { ObjectKinds::NONE };
        let interiors = interior_materials(game, tags);
        let read = |tag: &TagReference| {
            let definition = tags.noted(tags.runtime::<ObjectDefinition>(tag, &()))?;
            let own = LightDefinition {
                flies: rules.flying_types != 0 && flies(&definition, tags),
                blocker: if met.contains(definition.kind) { Blocker::read(&definition, &interiors, tags) } else { None },
            };
            let children: Vec<TagReference> = definition.variant_objects.iter().flatten().map(|made| made.child.clone()).collect();
            Some((own, children))
        };
        let mut known = BTreeMap::new();
        let placed = level.objects.iter().filter_map(|created| level.scenario.placements.get(created.placement as usize)?.definition.clone());
        let mut wave: BTreeMap<DefinitionName, TagReference> = placed.map(|tag| (definition_name(&tag), tag)).collect();
        while !wave.is_empty() {
            let asked: Vec<(DefinitionName, TagReference)> = wave.into_iter().collect();
            let answers = par_map(&asked, 0, |(_, tag)| read(tag));
            let mut children = Vec::new();
            for ((name, _), answer) in asked.into_iter().zip(answers) {
                let (own, made) = answer.unzip();
                known.insert(name, own);
                children.extend(made.unwrap_or_default());
            }
            wave = children.into_iter().filter(|tag| tag.group.is_some() && !tag.path.is_empty()).map(|tag| (definition_name(&tag), tag)).collect();
            wave.retain(|name, _| !known.contains_key(name));
        }
        Self(known)
    }

    /// Per definition of `objects`. One that no object of the level had when
    /// it was loaded is not met by rays.
    fn of(&self, objects: &LevelObjects) -> Vec<Option<&LightDefinition>> {
        objects.definitions.iter().map(|definition| self.0.get(&definition_name(&definition.tag))?.as_ref()).collect()
    }
}

/// Whether a biped or creature flies by its character physics: the games look
/// at the physics mode it is in (Halo 3 Ares `object_lights.cpp:338`, Reach
/// 0x1410EBC40, 0x14119B12A), which at rest is what its definition starts in.
fn flies(definition: &ObjectDefinition, tags: &Tags) -> bool {
    matches!(definition.kind, ObjectType::Biped | ObjectType::Creature)
        && tags.noted(tags.tag(&definition.tag)).is_some_and(|tag| tag.root().descend("physics").is_some_and(|physics| physics.has_flag("flags", "flying")))
}

impl Blocker {
    /// `None`: the definition has no collision model, or one that is not its
    /// render model's.
    fn read(definition: &ObjectDefinition, interiors: &BTreeSet<String>, tags: &Tags) -> Option<Self> {
        let reference = definition.collision.as_ref()?;
        let model = definition.model.clone()?;
        let collision = tags.noted(tags.runtime::<CollisionModel>(reference, &()))?;
        if !collision.fits(&model) {
            return None;
        }
        let boxes = collision.bsps.iter().map(|bsp| Aabb::from_points(bsp.vertices.iter().map(|v| [v.x, v.y, v.z]))).collect();
        let interior: Vec<bool> = if interiors.is_empty() {
            Vec::new()
        } else {
            let materials = tags.noted(tags.skim(reference)).map(|tag| {
                let root = tag.root();
                root.elements("materials").iter().map(|material| interiors.contains(&material.string_id("name").to_ascii_lowercase())).collect()
            });
            materials.unwrap_or_default()
        };
        let samples = if interior.contains(&true) { volume_samples(&model.render_model, tags) } else { Vec::new() };
        Some(Self { collision, model, boxes, interior, samples })
    }

    /// The BSPs that stand for what the object draws, each with its node: in
    /// the collision region with the name of a drawn region the permutation
    /// with the name of the drawn one, else the first.
    fn drawn(&self, permutations: &[Option<u16>]) -> Vec<(u16, usize)> {
        let mut out = Vec::new();
        for (region, drawn) in self.model.regions.iter().zip(permutations) {
            let Some(drawn) = drawn.and_then(|at| region.permutations.get(usize::from(at))) else { continue };
            let Some(own) = self.collision.regions.iter().find(|own| own.name.eq_ignore_ascii_case(&region.name)) else { continue };
            let named = own.permutations.iter().find(|(name, _)| name.eq_ignore_ascii_case(&drawn.name));
            if let Some((_, bsps)) = named.or_else(|| own.permutations.first()) {
                out.extend(bsps.iter().map(|&(node, bsp)| (node, bsp as usize)));
            }
        }
        out
    }
}

/// The globals' materials flagged `rad xfer interior`, in small letters: on
/// them a ray that meets a ship takes the light of its inside. Halo 3, ODST
/// and Reach read the flag.
fn interior_materials(game: GameId, tags: &Tags) -> BTreeSet<String> {
    match game {
        GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach => {
            let Some(globals) = tags.noted(tags.skim((b"matg", r"globals\globals"))) else { return BTreeSet::new() };
            let root = globals.root();
            let materials = root.elements("materials");
            materials.iter().filter(|material| material.has_flag("flags", "rad xfer interior")).map(|material| material.string_id("name").to_ascii_lowercase()).collect()
        }
        GameId::HaloCe | GameId::Halo2 | GameId::Halo2Amp | GameId::Halo4 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => BTreeSet::new(),
    }
}

/// How much of the light around a model comes to one place inside of it.
#[derive(Debug, Clone, Copy, PartialEq)]
struct VolumeSample {
    /// In the model's space.
    position: [f32; 3],
    /// The first element of the `radiance transfer matrix`.
    transfer: f32,
}

/// The `volume samples` of a render model (pelican, phantom, scarab).
fn volume_samples(render_model: &TagReference, tags: &Tags) -> Vec<VolumeSample> {
    let read = |root: TagStruct<'_>| -> Vec<VolumeSample> {
        let rows = root.elements("volume samples");
        rows.iter()
            .map(|row| VolumeSample {
                position: row.read_vec3("position").to_array(),
                transfer: row.elements("radiance transfer matrix").first().map_or(0.0, |element| element.real("element")),
            })
            .collect()
    };
    let Some(skim) = tags.noted(tags.skim(render_model)) else { return Vec::new() };
    let is_read = skim.root().field("volume samples").and_then(|field| field.as_block()).is_none_or(|block| block.is_read());
    if is_read {
        return read(skim.root());
    }
    tags.noted(tags.tag(render_model)).map(|tag| read(tag.root())).unwrap_or_default()
}

/// The mean of the samples around `at`, weighed by `exp(-5 d)`, those within
/// one unit; 3.545 is `2 √π`, which makes a full first SH term 1.
fn volume_share(samples: &[VolumeSample], at: [f32; 3]) -> f32 {
    let (mut sum, mut weights) = (0.0f32, 0.0f32);
    for sample in samples {
        let weight = (-5.0 * distance(at, sample.position)).exp();
        if weight > (-5.0f32).exp() {
            sum += weight * sample.transfer;
            weights += weight;
        }
    }
    if weights > 0.0 { (sum / weights * 3.545).clamp(0.1, 1.0) } else { 0.1 }
}

// ---------------------------------------------------------------------------
// Where the stored lights are

/// The zone set's BSPs, for the air probes.
pub(crate) fn zone_set_bsps(level: &Level) -> BspMask {
    match level.selection {
        BspSelection::ZoneSet(z) => level.scenario.zone_sets.get(z as usize).map_or(level.active, |s| s.bsps),
        BspSelection::SingleBsp(_) => level.active,
    }
}

/// Whether a stored probe is this placement's: unique id, type and, when
/// both are set, origin BSP (`object_new`, Ares `objects.cpp:2340`; ODST's
/// match `0x140ACE210` takes the origin BSP when the source is `structure`).
fn probe_matches(probe: &ObjectProbe, p: &Placement, type_name: &str) -> bool {
    probe.unique_id as u32 == p.unique_id
        && probe.object_type.as_deref().is_none_or(|t| t == type_name)
        && match (probe.origin_bsp, p.origin_bsp) {
            (Some(a), Some(b)) => a == u16::from(b),
            _ => true,
        }
}

/// The chocolate mountain of a level, which brightens objects by their kind.
/// `overridable`: Halo 3 and ODST take the zone set's `chocalate mountain
/// override` over the scenario's own (Halo 3 Sapien `0x1407FFC90`).
pub(crate) fn level_mountain(level: &Level, overridable: bool, tags: &Tags) -> Option<Arc<ChocolateMountain>> {
    let of_zone_set = match level.selection {
        BspSelection::ZoneSet(z) if overridable => tags.noted(tags.skim(("scenario", level.scenario.path.as_str()))).and_then(|scenario| {
            let root = scenario.root();
            let row = root.elements("zone sets").get(usize::from(z))?.index("chocalate mountain override")?;
            let mountain = root.elements("chocalate mountains").get(row)?.reference("chocalate mountain")?;
            Some(TagReference { group: Some(mountain.group), path: mountain.name.to_owned() })
        }),
        BspSelection::ZoneSet(_) | BspSelection::SingleBsp(_) => None,
    };
    let reference = of_zone_set.or_else(|| level.scenario.settings.chocolate_mountain.clone())?;
    tags.noted(tags.runtime::<ChocolateMountain>(&reference, &()))
}

// ---------------------------------------------------------------------------
// Halo CE

/// The rays meet the structure alone, so no object waits for another.
impl GameLighting for Halo1ObjectLighter {
    fn light(&self, scene: &LightingScene<'_>, object: ObjectIndex) -> Result<ObjectLight, Unlit> {
        let transform = scene.subject(object).map(|subject| subject.transform);
        Ok(transform.map_or(ObjectLight::None, |transform| ObjectLight::Halo1(Arc::new(self.light(scene.objects, object, &transform)))))
    }

    /// The root's lighting; whether it casts a shadow is its own.
    fn child(&self, scene: &LightingScene<'_>, object: ObjectIndex, root_light: &ObjectLight) -> ObjectLight {
        let (ObjectLight::Halo1(root), Some(subject)) = (root_light, scene.subject(object)) else { return root_light.clone() };
        let own = self.light(scene.objects, object, &subject.transform);
        ObjectLight::Halo1(Arc::new(Halo1ObjectLight { lighting: root.lighting, source: root.source, ..own }))
    }

    fn point(&self, _level: &Level, at: [f32; 3]) -> SurroundingLight {
        self.point_light(at)
    }
}

// ---------------------------------------------------------------------------
// Halo 3 and ODST

/// Which rule lit an object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LightingSource {
    /// Its root's light, in the terms of its own kind.
    Parent,
    Sky,
    AirProbes,
    NamedAirProbe,
    SceneryProbe,
    MachineProbe,
    /// A lightmap texel, or the light of an object a ray met.
    Ray,
    /// Nothing succeeded: the default sample.
    Default,
}

/// `c_geometry_sampler::m_default_lightprobe_sample`'s `m_diffuse` (Ares
/// `geometry_sampling.cpp:220`): 0.
const DEFAULT_SAMPLE_DIFFUSE: [f32; 3] = [0.0; 3];

/// A stored or air probe's sample diffuse: `convert_probe_to_lighting_sample`
/// (Ares `object_lights.cpp:639`) and `sample_air_probes` /
/// `sample_one_air_probe` (`geometry_sampling.cpp:1415`, `:1488`) zero it.
const PROBE_SAMPLE_DIFFUSE: [f32; 3] = [0.0; 3];

/// How far `effect_lightprobe_update_from_effect` raises an effect that hangs
/// on no object before it samples the light below
/// (`point_from_line3d(p, up, 0.2)`).
pub(crate) const POINT_RAISE: f32 = 0.2;

/// A sample, the rule that gave it and the color of the surface it comes from
/// (`s_geometry_sample::m_diffuse`), which an effect on the object hands its
/// particles with `tint from diffuse texture`
/// (`effect_lightprobe_get_diffuse_tint`).
#[derive(Debug, Clone, Copy)]
struct Sampled {
    light: Sh9Light,
    source: LightingSource,
    diffuse: [f32; 3],
}

impl Sampled {
    fn of_probe(light: Sh9Light, source: LightingSource) -> Self {
        Self { light, source, diffuse: PROBE_SAMPLE_DIFFUSE }
    }

    fn default_sample() -> Self {
        Self { light: Sh9Light::default_sample(), source: LightingSource::Default, diffuse: DEFAULT_SAMPLE_DIFFUSE }
    }
}

/// Halo 3's and ODST's part of [`ObjectLighter`].
struct Halo3Lighter {
    game: GameId,
    sampling: LevelSampling,
    mountain: Option<Arc<ChocolateMountain>>,
}

impl Halo3Lighter {
    fn new(level: &Level, tags: &Tags) -> Self {
        Self {
            game: level.scenario.game,
            sampling: level_sampling_load(sampled_bsps(level), tags),
            mountain: level_mountain(level, true, tags),
        }
    }

    /// The least luminance the level's chocolate mountain gives `kind`.
    fn min_luminance(&self, kind: ObjectType) -> f32 {
        self.mountain.as_ref().and_then(|mountain| mountain.for_type(self.game, kind)).map_or(0.0, |data| data.min_luminance)
    }

    fn sampled(&self, scene: &LightingScene<'_>, subject: &Subject<'_>) -> Result<Sampled, Unlit> {
        let (level, flags) = (scene.level, &subject.flags);
        let center = subject.center();
        if flags.sky_lighting {
            return Ok(self.sky(level, center).unwrap_or_else(Sampled::default_sample));
        }
        let air_probes = || sample_air_probes(level, zone_set_bsps(level), center).map(|light| Sampled::of_probe(light, LightingSource::AirProbes));
        if flags.air_probes_first
            && let Some(light) = air_probes()
        {
            return Ok(light);
        }
        // The lightmap's own answers count only where the scenario has one.
        let mut stored = subject.placement.filter(|_| level.scenario.settings.lightmap.is_some());
        if let Some((placement, name)) = stored.and_then(|placement| Some((placement, placement.light_airprobe.as_deref()?))) {
            let named = match name {
                // Without one in reach it still has no probe of its own.
                "all" => {
                    stored = None;
                    air_probes()
                }
                name => named_airprobe(level, placement, center, name).map(|light| Sampled::of_probe(light, LightingSource::NamedAirProbe)),
            };
            if let Some(light) = named {
                return Ok(light);
            }
        }
        let found = first_light(scene.rules.order, |step| {
            Ok(match step {
                LightSourceStep::Stored => stored.and_then(|placement| stored_probe(level, placement, center)),
                LightSourceStep::Ray if scene.rules.ordinary_rays(flags.search_cardinal) => self.cast(scene, subject, &self.plan(level, subject).rays(scene.rules))?,
                LightSourceStep::Sideways if flags.search_cardinal => {
                    let stretch = if self.game == GameId::Halo3Odst { odst_sideways_stretch(subject.sphere.radius) } else { 1.0 };
                    self.cast(scene, subject, &sideways_rays(scene.rules, subject.sphere.center, stretch, 0.001))?
                }
                LightSourceStep::AirProbe => air_probes(),
                LightSourceStep::Sky => self.sky(level, center),
                LightSourceStep::Default => Some(Sampled::default_sample()),
                LightSourceStep::Ray | LightSourceStep::Sideways | LightSourceStep::Cluster => None,
            })
        })?;
        Ok(found.unwrap_or_else(Sampled::default_sample))
    }

    fn plan(&self, level: &Level, subject: &Subject<'_>) -> RayPlan {
        RayPlan {
            kind: subject.kind,
            center: subject.sphere.center,
            radius: subject.sphere.radius,
            up: subject.up(),
            dead: subject.dead,
            flying: subject.flying,
            ceiling: false,
            big_from_center: level.scenario.settings.flags.big_vehicle_center_point,
            behind: 0.01,
        }
    }

    /// The first ray that samples (`lights_distant_lighting_at_point_new`).
    fn cast(&self, scene: &LightingScene<'_>, subject: &Subject<'_>, rays: &[LightRay]) -> Result<Option<Sampled>, Unlit> {
        let level = scene.level;
        for ray in rays {
            let (start, along) = (ray.point(), ray.vector());
            let structure = || level.collision.test_vector(level.active, start, along, geometry_test_flags(&self.sampling)).map(|hit| hit.t);
            match scene.meets(subject, ray, structure)? {
                Met::Level => {
                    let (outcome, s) = sample(level, &self.sampling, start, along, true, true);
                    if outcome == SampleOutcome::Success {
                        return Ok(Some(Sampled { light: s.light, source: LightingSource::Ray, diffuse: s.diffuse }));
                    }
                }
                Met::Dark => {}
                Met::Light { light, share, .. } => {
                    let ObjectLight::Halo3(light) = light else { continue };
                    let (light, diffuse) = match share {
                        // The copy leaves the diffuse unwritten.
                        None => (light.sample, DEFAULT_SAMPLE_DIFFUSE),
                        Some(share) => (Sh9Light::from_sh(Sh9Rgb(light.sample.sh.0.map(|channel| channel.map(|term| term * share)))), [0.5; 3]),
                    };
                    return Ok(Some(Sampled { light, source: LightingSource::Ray, diffuse }));
                }
            }
        }
        Ok(None)
    }

    /// The probe of the sky visible from the object's cluster, its dominant
    /// light derived; else, when the level has a sky, the default sky probe
    /// with contrast 10 (`lights_sky_lighing_at_point_new`, Ares
    /// `object_lights.cpp:688`, G `0x1803AF450` ✓). The diffuse is 0 for the
    /// visible sky's probe and 1 for the default one (`:732`, `:758`).
    fn sky(&self, level: &Level, center: RealPoint3d) -> Option<Sampled> {
        if let Some(cluster) = level.collision.cluster_at(level.active, center)
            && let Some(sky) = level.portals.visible_sky(cluster).and_then(|s| usize::try_from(s).ok())
            && let Some(probe) = self.sampling.skies.get(sky).and_then(|s| s.probe)
        {
            return Some(Sampled { light: Sh9Light::from_sh(probe), source: LightingSource::Sky, diffuse: [0.0; 3] });
        }
        let light = || Sh9Light { contrast: 10.0, ..default_sky_lightprobe(&self.sampling) };
        (!level.scenario.skies.is_empty()).then(|| Sampled { light: light(), source: LightingSource::Sky, diffuse: [1.0; 3] })
    }
}

impl GameLighting for Halo3Lighter {
    fn light(&self, scene: &LightingScene<'_>, object: ObjectIndex) -> Result<ObjectLight, Unlit> {
        let Some(subject) = scene.subject(object) else { return Ok(ObjectLight::None) };
        let sampled = self.sampled(scene, &subject)?;
        Ok(ObjectLight::Halo3(Arc::new(Halo3ObjectLight {
            mountain_min_luminance: self.min_luminance(subject.kind),
            source: sampled.source,
            diffuse: sampled.diffuse,
            ..Halo3ObjectLight::new(sampled.light)
        })))
    }

    /// The chocolate mountain goes by the drawn object's own kind.
    fn child(&self, scene: &LightingScene<'_>, object: ObjectIndex, root_light: &ObjectLight) -> ObjectLight {
        let (ObjectLight::Halo3(light), Some(entry)) = (root_light, scene.objects.get(object)) else { return root_light.clone() };
        let mountain_min_luminance = self.min_luminance(entry.kind);
        if mountain_min_luminance == light.mountain_min_luminance {
            return root_light.clone();
        }
        ObjectLight::Halo3(Arc::new(Halo3ObjectLight { mountain_min_luminance, source: LightingSource::Parent, ..**light }))
    }

    fn point(&self, level: &Level, at: [f32; 3]) -> SurroundingLight {
        let start = point_of(plus(at, [0.0, 0.0, POINT_RAISE]));
        let (outcome, s) = sample(level, &self.sampling, start, RealVector3d { i: 0.0, j: 0.0, k: -1.0 }, true, true);
        if outcome == SampleOutcome::Success {
            return surrounding_light(&s.light, s.diffuse);
        }
        match sample_air_probes(level, zone_set_bsps(level), start) {
            Some(light) => surrounding_light(&light, PROBE_SAMPLE_DIFFUSE),
            None => surrounding_light(&Sh9Light::default_sample(), DEFAULT_SAMPLE_DIFFUSE),
        }
    }
}

/// A sample as particles take it. The ambient is the probe's mean over all
/// directions: its first term times `1 / (2 √π)`.
fn surrounding_light(light: &Sh9Light, diffuse: [f32; 3]) -> SurroundingLight {
    particle_light(ravi_constants(light, 1.0), diffuse)
}

fn particle_light(probe: [[f32; 4]; 10], diffuse: [f32; 3]) -> SurroundingLight {
    SurroundingLight { diffuse, ambient: std::array::from_fn(|channel| probe[0][channel] * 0.282_094_8), probe, intensity: None, color: None }
}

/// The BSP an object is in, for its `Lbsp`: the one holding its position,
/// else its first BSP.
fn object_bsp(level: &Level, p: &Placement, center: RealPoint3d) -> Option<u8> {
    level.collision.leaf_at(level.active, center).map(|(b, _)| b).or(p.origin_bsp).or_else(|| level.active.iter().next())
}

/// A named air probe: in the object's BSP's `Lbsp`, else in any BSP's
/// (`object_new`); its own dominant light, contrast 10
/// (`sample_one_air_probe`, Ares `:1465`).
fn named_airprobe(level: &Level, p: &Placement, center: RealPoint3d, name: &str) -> Option<Sh9Light> {
    let own = object_bsp(level, p, center);
    let mut in_own = level.bsps.iter().filter(|b| Some(b.index) == own).filter_map(|b| b.lightmap.as_ref()).flat_map(|l| l.airprobes.iter());
    let found = in_own.find(|a| a.name == name).or_else(|| level_airprobes(level).find(|a| a.name == name))?;
    found.probe.as_ref().and_then(Sh9Light::from_stored_probe)
}

/// The object's stored probe in its BSP's `Lbsp` (Ares `:254–330`; MCC the
/// per-BSP tag): scenery the `scenery probes`, a machine the first probe of
/// its `device machine probes` entry.
fn stored_probe(level: &Level, p: &Placement, center: RealPoint3d) -> Option<Sampled> {
    let bsp = object_bsp(level, p, center)?;
    let lightmap = level.bsps.iter().find(|b| b.index == bsp)?.lightmap.as_ref()?;
    match p.kind {
        ObjectType::Scenery => {
            let probe = lightmap.scenery_probes.iter().find(|s| probe_matches(s, p, "scenery"))?;
            Some(Sampled::of_probe(Sh9Light::from_stored_probe(probe.probe.as_ref()?)?, LightingSource::SceneryProbe))
        }
        ObjectType::Machine => {
            let probe = lightmap.machine_probes.iter().find(|s| probe_matches(s, p, "machine"))?;
            let (_, first) = probe.positioned.first()?;
            Some(Sampled::of_probe(Sh9Light::from_stored_probe(first)?, LightingSource::MachineProbe))
        }
        _ => None,
    }
}

/// The ten lighting constants of one draw, `p/v_lighting_constant_0..9`
/// (`calculate_and_set_ravi_constants_internal`, Ares
/// `render/lighting_interface.cpp:292`, G `0x180298CC4` ✓): 0 = `(r0, g0, b0,
/// 0)`; 1–3 = `(c3, c1, −c2, 0)` for c = r, g, b; 4–6 = `(−c4, c5, c7, 0)`;
/// 7–9 = `(−c8, c8, −√3·c6, √3·c6)`; each × `scale`.
pub fn ravi_constants(l: &Sh9Light, scale: f32) -> [[f32; 4]; 10] {
    let [r, g, b] = &l.sh.0;
    let s3 = 3f32.sqrt();
    let mut out = [[0.0f32; 4]; 10];
    out[0] = [r[0], g[0], b[0], 0.0];
    for (k, c) in [r, g, b].into_iter().enumerate() {
        out[1 + k] = [c[3], c[1], -c[2], 0.0];
        out[4 + k] = [-c[4], c[5], c[7], 0.0];
        out[7 + k] = [-c[8], c[8], -s3 * c[6], s3 * c[6]];
    }
    out.map(|v| v.map(|x| x * scale))
}

// ---------------------------------------------------------------------------
// A placed object's light

/// One object's lighting, as its draws read it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Halo3ObjectLight {
    pub sample: Sh9Light,
    /// `p/v_lighting_constant_0..9` at scale 1; a draw under the chocolate
    /// mountain takes [`Self::constants_at`].
    pub constants: [[f32; 4]; 10],
    /// The drawn object's type's `min luminance` in the level's
    /// [`ChocolateMountain`]; 0 (off) without one. The object's own type, its
    /// ultimate parent's light (H3 Sapien `0x140815750`).
    pub mountain_min_luminance: f32,
    /// The direction the shadow falls: `normalize(−dominant)`, `(0, 0, −1)`
    /// under 0.01, then `k = min(−|k|, −0.1)` (`object_refresh_lighting`,
    /// Ares `render_objects_static_lighting.cpp:1313`, G `0x18028C2C4`).
    pub shadow_direction: [f32; 3],
    /// Which rule gave the sample.
    pub source: LightingSource,
    /// The color of the surface the sample comes from, which particles with
    /// `tint from diffuse texture` take
    /// (`effect_lightprobe_get_diffuse_tint`): the hit's albedo for a ray, 0
    /// for a probe and the visible sky, 1 for the default sky probe.
    pub diffuse: [f32; 3],
}

impl Halo3ObjectLight {
    pub(crate) fn for_particles(&self) -> SurroundingLight {
        particle_light(self.constants, self.diffuse)
    }

    /// The light of a sample that no rule chose, on a kind of object that no
    /// chocolate mountain brightens.
    pub fn new(sample: Sh9Light) -> Self {
        let d = sample.dominant_direction;
        let shadow = if length(d) < 0.01 { [0.0, 0.0, -1.0] } else { unit_or_unchanged(d.map(|v| -v)) };
        Self {
            sample,
            constants: ravi_constants(&sample, 1.0),
            shadow_direction: sent_down(shadow),
            mountain_min_luminance: 0.0,
            source: LightingSource::Default,
            diffuse: DEFAULT_SAMPLE_DIFFUSE,
        }
    }

    /// The ravi constants a draw sets from a view of render exposure `e`
    /// (`m_render_exposure`): scaled by the chocolate mountain
    /// ([`halo3_lighting_scale`]) when this light's minimum is above 0, else
    /// [`Self::constants`].
    pub fn constants_at(&self, render_exposure: f32) -> [[f32; 4]; 10] {
        let scale = halo3_lighting_scale(halo3_mountain_scale(self.mountain_min_luminance, render_exposure), &self.sample);
        if scale == 1.0 { self.constants } else { ravi_constants(&self.sample, scale) }
    }

    /// One step toward `sampled` by `share` (Ares
    /// `render_objects_static_lighting.cpp:1108`): each channel of the probe
    /// in length and direction, the lights by [`turn`], the shadow a tenth as
    /// fast. `None` where the two are alike to a twentieth.
    fn toward(&self, sampled: &Self, share: f32) -> Option<Self> {
        let (from, to) = (&self.sample, &sampled.sample);
        let away = |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(a, b)| (a - b).abs()).sum() };
        let probe: f32 = from.sh.0.iter().zip(&to.sh.0).map(|(a, b)| away(a, b)).sum();
        let lights = away(&from.dominant_intensity, &to.dominant_intensity) + away(&from.dominant_direction, &to.dominant_direction);
        if probe + lights < 0.05 * to.sh.0.iter().map(size_of_terms).sum::<f32>() {
            return None;
        }
        let sample = Sh9Light {
            sh: Sh9Rgb(std::array::from_fn(|c| terms_toward(&from.sh.0[c], &to.sh.0[c], share))),
            dominant_direction: turn(from.dominant_direction, to.dominant_direction, share),
            dominant_intensity: std::array::from_fn(|c| lerp(from.dominant_intensity[c], to.dominant_intensity[c], share)),
            contrast: lerp(from.contrast, to.contrast, share),
        };
        let shadow = turn(self.shadow_direction, sampled.shadow_direction, 0.1 * share);
        Some(Self { sample, constants: ravi_constants(&sample, 1.0), shadow_direction: sent_down(shadow), ..*sampled })
    }
}

/// A shadow never falls upward, nor level.
fn sent_down([x, y, z]: [f32; 3]) -> [f32; 3] {
    [x, y, (-z.abs()).min(-0.1)]
}

fn size_of_terms(terms: &[f32; 9]) -> f32 {
    terms.iter().map(|term| term * term).sum::<f32>().sqrt().max(0.000_01)
}

/// One channel's nine terms on their way to `to`: the direction linear, the
/// length by its logarithm, halfway at once where the two are far apart.
fn terms_toward(from: &[f32; 9], to: &[f32; 9], share: f32) -> [f32; 9] {
    let (had, wanted) = (size_of_terms(from), size_of_terms(to));
    let (ln_had, ln_wanted) = (had.ln(), wanted.ln());
    let size = if (ln_had - ln_wanted).abs() >= 5.0 { ((ln_had + ln_wanted) / 2.0).exp() } else { lerp(ln_had, ln_wanted, share).exp() };
    std::array::from_fn(|t| (from[t] / had * (1.0 - share) + to[t] / wanted * share) * size)
}

/// `from` turned toward `to` by `share` of the angle between them, its length
/// brought nearer by at most `share` (`interpolate_vector`, Ares
/// `render_objects_static_lighting.cpp:1538`). Two that are parallel, or one
/// without a length, go by at most `share` in each component.
pub(crate) fn turn(from: [f32; 3], to: [f32; 3], share: f32) -> [f32; 3] {
    const SMALL: f32 = 0.0001;
    let [had, wanted] = [from, to].map(|v| length(v).clamp(SMALL, 10.0));
    let (a, b) = (scaled(from, 1.0 / had), scaled(to, 1.0 / wanted));
    let along = dot(a, b);
    if along.abs() >= 1.0 - SMALL || had <= SMALL || wanted <= SMALL {
        return std::array::from_fn(|k| from[k] + (to[k] - from[k]).clamp(-share, share));
    }
    let angle = along.acos() * share;
    let axis = unit_or_unchanged(cross(a, b));
    let turned = plus(scaled(a, angle.cos()), scaled(cross(axis, a), angle.sin()));
    scaled(turned, had + (wanted - had).clamp(-share, share))
}

// ---------------------------------------------------------------------------
// The default probe of an object with no level around it, turned to follow the
// camera, its dominant light and the lighting constants the passes read. The
// basis is `geometry_sampling::sh_eval_direction`, the game's computed one
// (halo3.dll `sub_18026A5B0`).

/// The default SH in Halo 3 Sapien `0x14082C900` and ODST Sapien
/// `0x1408B9587`, used to derive the studio key and fill.
pub const DEFAULT_PROBE: [[f32; 9]; 3] = DEFAULT_LIGHTPROBE;

/// `setup_default_lighting`'s light straight down, in white.
pub const DOMINANT_DIRECTION: [f32; 4] = [0.0, 0.0, -1.0, 1.0];

pub const DOMINANT_INTENSITY: [f32; 4] = [1.0, 1.0, 1.0, 1.0];

/// `calculate_and_set_ravi_constants_internal`.
pub fn lighting_constants(probe: &[[f32; 9]; 3]) -> [[f32; 4]; 10] {
    let [r, g, b] = probe;
    let root = 3f32.sqrt();
    [
        [r[0], g[0], b[0], 0.0],
        [r[3], r[1], -r[2], 0.0],
        [g[3], g[1], -g[2], 0.0],
        [b[3], b[1], -b[2], 0.0],
        [-r[4], r[5], r[7], 0.0],
        [-g[4], g[5], g[7], 0.0],
        [-b[4], b[5], b[7], 0.0],
        [-r[8], r[8], -(r[6] * root), r[6] * root],
        [-g[8], g[8], -(g[6] * root), g[6] * root],
        [-b[8], b[8], -(b[6] * root), b[6] * root],
    ]
}

/// `calculate_dominant_light_from_lightprobe`: the probe's first order, by
/// luminance, and how much of the probe lies along it.
pub fn dominant_light(
    probe: &[[f32; 9]; 3],
) -> ([f32; 4], [f32; 4], f32) {
    let [r, g, b] = probe;
    let weighted = |at: usize| 0.212_656 * r[at] + 0.715_158 * g[at] + 0.072_185_6 * b[at];
    let toward = [-weighted(3), -weighted(1), weighted(2)];
    let length = toward
        .iter()
        .map(|value| value * value)
        .sum::<f32>()
        .sqrt()
        .max(1e-6);
    let [x, y, z] = toward.map(|value| value / length);
    let eval = sh_eval_direction([x, y, z]);
    let denominator = eval
        .iter()
        .map(|value| value * value)
        .sum::<f32>()
        .max(0.0001);
    let intensity = probe.map(|channel| {
        let sum: f32 = eval.iter().zip(&channel).map(|(a, b)| a * b).sum();
        sum.max(0.0) / denominator
    });
    // How much of the green the one light leaves unexplained.
    let (error, most) = eval
        .iter()
        .zip(&probe[1])
        .fold((0.0, 0.0), |(error, most), (a, b)| {
            let difference = intensity[1] * a - b;
            (error + difference * difference, most + b * b * 2.0)
        });
    let contrast = if most > 0.0001 {
        (1.0 - error / most).powi(4) * 10.0
    } else {
        10.0
    };
    (
        [x, y, z, 1.0],
        [intensity[0], intensity[1], intensity[2], 1.0],
        contrast,
    )
}

pub fn gen3_shadow_alpha(contrast: f32) -> f32 {
    (contrast.clamp(2.0, 8.0) - 2.0) / 6.0
}

/// The default probe turned about the vertical by `angle`, the sky staying up.
pub fn turned_probe(angle: f32) -> [[f32; 9]; 3] {
    let (sin, cos) = angle.sin_cos();
    let second = second_order_rotation([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]]);
    DEFAULT_PROBE.map(|mut channel| {
        let (x, y) = (channel[3], channel[1]);
        (channel[3], channel[1]) = (cos * x - sin * y, sin * x + cos * y);
        let stored: [f32; 5] = std::array::from_fn(|at| channel[4 + at]);
        for (value, row) in channel[4..].iter_mut().zip(&second) {
            *value = row.iter().zip(&stored).map(|(a, b)| a * b).sum();
        }
        channel
    })
}

/// Which way, about the vertical, the default probe is brightest.
pub fn probe_heading() -> f32 {
    let mean = |at: usize| DEFAULT_PROBE.iter().map(|channel| channel[at]).sum::<f32>() / 3.0;
    (-mean(1)).atan2(-mean(3))
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::math::RealEulerAngles3d;
    use blam_tags::math::matrix_math::euler_basis;

    #[test]
    fn studio_prt_fill_keeps_only_the_verified_probe_mean_and_turns_the_key() {
        let probe = |game, angle| {
            let ObjectLight::Halo3(light) = studio_light(game, angle) else { panic!("Halo 3 family studio light") };
            light
        };
        for game in [GameId::Halo3, GameId::Halo3Odst] {
            let front = probe(game, 0.0);
            let angle = std::f32::consts::FRAC_PI_2;
            let side = probe(game, angle);
            let rows = front.constants_at(1.0);
            assert_eq!(rows, side.constants_at(1.0));
            assert_eq!(rows[0], [1.89376, 2.13512, 2.25851, 0.0]);
            assert!(rows[1..].iter().flatten().all(|&term| term == 0.0));
            let ([x, y, z, _], [r, g, b, _], contrast) = dominant_light(&turned_probe(angle));
            assert_eq!((side.sample.dominant_direction, side.sample.dominant_intensity, side.sample.contrast), ([x, y, z], [r, g, b], contrast));
            assert_ne!(front.sample.dominant_direction, side.sample.dominant_direction);
        }
    }

    #[test]
    fn ravi_constants_pack_the_probe() {
        let mut probe = [[0.0f32; 9]; 3];
        for (c, channel) in probe.iter_mut().enumerate() {
            for (t, v) in channel.iter_mut().enumerate() {
                *v = (c * 10 + t) as f32;
            }
        }
        let k = ravi_constants(&Sh9Light { sh: Sh9Rgb(probe), ..Sh9Light::default() }, 1.0);
        assert_eq!(k[0], [0.0, 10.0, 20.0, 0.0]);
        assert_eq!(k[1], [3.0, 1.0, -2.0, 0.0]);
        assert_eq!(k[3], [23.0, 21.0, -22.0, 0.0]);
        assert_eq!(k[4], [-4.0, 5.0, 7.0, 0.0]);
        assert!((k[7][3] - 6.0 * 3f32.sqrt()).abs() < 1e-5);
    }

    /// Reach places by the same basis: `matrix4x3_rotation_from_angles` in
    /// Reach MCC `reach_tag_test.exe` (0x1401BB470: `(matrix, yaw, pitch,
    /// roll)`, scale 1 at +0, forward +4, left +16, up +28, position 0),
    /// written out as the decompiled stores, agrees with `euler_basis` on
    /// forge_halo's `forge_falls_close01_falls` placement (yaw −0.806, pitch
    /// 0.160, roll −0.164). The control: the yaw and roll swapped (another
    /// Euler order) disagrees.
    #[test]
    fn reach_places_by_the_same_basis() {
        let reach = |yaw: f32, pitch: f32, roll: f32| -> [[f32; 3]; 3] {
            let (v5, v6) = (roll.cos(), roll.sin());
            let (v7, v8) = (pitch.cos(), pitch.sin());
            let (v9, v10) = (yaw.cos(), yaw.sin());
            [
                [v9 * v7, v10 * v5 - v8 * v6 * v9, v8 * v5 * v9 + v10 * v6],
                [-(v10 * v7), v8 * v6 * v10 + v9 * v5, v9 * v6 - v8 * v5 * v10],
                [-v8, -(v7 * v6), v7 * v5],
            ]
        };
        let (yaw, pitch, roll) = (-0.806_445_7, 0.159_634_52, -0.164_299_32);
        let ours = euler_basis(RealEulerAngles3d { yaw, pitch, roll });
        let near = |a: [[f32; 3]; 3], b: [[f32; 3]; 3]| a.iter().flatten().zip(b.iter().flatten()).all(|(x, y)| (x - y).abs() < 1e-6);
        assert!(near(ours, reach(yaw, pitch, roll)), "{ours:?}");
        assert!(!near(ours, reach(roll, pitch, yaw)), "control: another order disagrees");
    }

    #[test]
    fn scenery_rays_go_down_the_object_first() {
        let rules = GameRules::of(Some(GameId::Halo3)).objects.lighting;
        let plan = |kind, radius| RayPlan {
            kind,
            center: [0.0; 3],
            radius,
            up: [0.0, 0.0, 1.0],
            dead: false,
            flying: false,
            ceiling: false,
            big_from_center: true,
            behind: 0.01,
        };
        let rays = plan(ObjectType::Scenery, 1.0).rays(&rules);
        assert_eq!(rays.len(), 3);
        assert_eq!(rays[0].along, [0.0, 0.0, -3.0]);
        assert_eq!(rays[2].along, [0.0, 0.0, -10.0]);
        // Anything else casts one ray from above.
        assert_eq!(plan(ObjectType::Weapon, 1.0).rays(&rules), [LightRay { start: [0.0, 0.0, 1.0], along: [0.0, 0.0, -10.0] }]);
        // A big vehicle from near its middle, a flying one down and up.
        assert!((plan(ObjectType::Vehicle, 3.0).rays(&rules)[0].start[2] - 0.3).abs() < 1e-6);
        let flying = RayPlan { flying: true, ..plan(ObjectType::Vehicle, 1.0) }.rays(&rules);
        assert_eq!([flying[0].along[2], flying[1].along[2]], [-2.0, 2.0]);
        assert_eq!(sideways_rays(&rules, [0.0; 3], 1.0, 0.001).len(), 9);
    }

    #[test]
    fn cardinal_rays_can_precede_or_replace_ordinary_rays() {
        let rules = GameRules::of(Some(GameId::Halo3)).objects.lighting;
        let replaces = LightingRules { order: &[LightSourceStep::Ray, LightSourceStep::Sideways], ..rules };
        let precedes = LightingRules { order: &[LightSourceStep::Sideways, LightSourceStep::Ray], ..rules };
        assert!(replaces.ordinary_rays(false));
        assert!(!replaces.ordinary_rays(true));
        assert!(precedes.ordinary_rays(true));
    }

    /// A biped that lies on its side looks down the world first; its second
    /// ray starts a tenth of its reach above the middle, along the world.
    #[test]
    fn a_dead_biped_looks_down_the_world_first() {
        let rules = GameRules::of(Some(GameId::Halo3)).objects.lighting;
        let plan = RayPlan {
            kind: ObjectType::Biped,
            center: [0.0, 0.0, 5.0],
            radius: 1.0,
            up: [1.0, 0.0, 0.0],
            dead: true,
            flying: false,
            ceiling: false,
            big_from_center: false,
            behind: 0.01,
        };
        let rays = plan.rays(&rules);
        assert_eq!(rays[0].along, [0.0, 0.0, -10.0]);
        assert_eq!((rays[1].start, rays[1].along), ([0.0, 0.0, 5.1], [-3.0, 0.0, 0.0]));
        assert_eq!((rays[2].start, rays[2].along), ([1.0, 0.0, 5.0], [-4.0, 0.0, 0.0]));
        assert_eq!(RayPlan { dead: false, ..plan }.rays(&rules)[0].along, [-3.0, 0.0, 0.0], "control: alive, along itself first");
    }

    /// Two objects that wait for each other, a third that waits for them, and
    /// a chain that ends at an object nobody asked: only the last created of
    /// the ring goes without.
    #[test]
    fn a_ring_is_broken_at_its_last_created_object() {
        let waits = |pairs: &[(u32, u32)]| pairs.iter().map(|&(who, on)| (ObjectIndex(who), ObjectIndex(on))).collect::<BTreeMap<_, _>>();
        assert_eq!(last_of_each_ring(&waits(&[(1, 4), (4, 1), (7, 1), (8, 9)])), [ObjectIndex(4)]);
        assert_eq!(last_of_each_ring(&waits(&[(0, 2), (2, 3), (3, 2), (5, 6), (6, 5)])), [ObjectIndex(3), ObjectIndex(6)]);
        assert!(last_of_each_ring(&waits(&[(1, 2), (2, 3)])).is_empty());
    }

    /// A still object: Halo 3 goes 8 hundredths of the way, Halo 4 all of it,
    /// Halo 2 Anniversary the same share at any speed.
    #[test]
    fn the_share_of_a_step_is_the_games() {
        let share = |blend: LightBlend, speed| blend.share(speed, 1.0);
        assert_eq!([LightBlend::AtOnce, LightBlend::Halo3, LightBlend::Halo2A].map(|blend| share(blend, 0.0)), [1.0, 0.08, 0.35]);
        assert_eq!(share(LightBlend::Halo2A, 20.0), 0.35);
        assert!((share(LightBlend::Halo3, 40.0) - 0.2).abs() < 1e-6);
        assert!((share(LightBlend::Halo4, 0.0) - 1.0).abs() < 1e-6 && (share(LightBlend::Halo4, 40.0) - 0.1).abs() < 1e-6);
        assert!((share(LightBlend::Reach, 0.0) - 0.5).abs() < 1e-6 && (share(LightBlend::Reach, 5.0) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn a_moved_object_is_sampled_again_by_its_games_rule() {
        assert!(!LightBlend::Halo1.sample_due(0.0, 9, 1.1) && LightBlend::Halo1.sample_due(0.01, 1, 1.1));
        assert!(!LightBlend::AtOnce.sample_due(0.05, 9, 1.1) && LightBlend::AtOnce.sample_due(0.06, 1, 1.1));
        for blend in [LightBlend::Halo3, LightBlend::Reach, LightBlend::Halo4, LightBlend::Halo2A] {
            assert!(!blend.sample_due(9.0, 5, 0.5));
            assert!(!blend.sample_due(0.05, 6, 0.5) && blend.sample_due(0.06, 6, 0.5));
            // A large object has to move a share of its size.
            assert!(!blend.sample_due(0.33, 6, 10.0) && blend.sample_due(0.51, 6, 10.0));
        }
    }

    #[test]
    fn a_direction_turns_by_its_share_of_the_angle() {
        let half = turn([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.5);
        let eighth = std::f32::consts::FRAC_1_SQRT_2;
        assert!((half[0] - eighth).abs() < 1e-5 && (half[1] - eighth).abs() < 1e-5 && half[2].abs() < 1e-6, "{half:?}");
        assert_eq!(turn([0.0, 0.0, -1.0], [0.0, 0.0, -0.8], 0.1), [0.0, 0.0, -0.9], "parallel: a tenth at most");
    }

    /// The light walks to its sample and then stands still; the shadow stays
    /// sent down.
    #[test]
    fn a_halo3_light_reaches_its_sample() {
        let sample = |scale: f32, dominant_direction| Sh9Light {
            sh: Sh9Rgb(DEFAULT_PROBE.map(|channel| channel.map(|term| term * scale))),
            dominant_direction,
            dominant_intensity: [scale; 3],
            contrast: 5.0,
        };
        let sampled = Halo3ObjectLight::new(sample(2.0, [0.0, -0.6, 0.8]));
        let mut shown = Halo3ObjectLight::new(sample(0.5, [0.0, 0.0, 1.0]));
        let mut steps = 0;
        while let Some(next) = shown.toward(&sampled, 0.08) {
            assert!(next.shadow_direction[2] <= -0.1);
            shown = next;
            steps += 1;
            assert!(steps < 1000, "it never arrives");
        }
        assert!(steps > 10);
        assert!((shown.sample.sh.0[0][0] - sampled.sample.sh.0[0][0]).abs() < 0.2);
    }

    /// Inside a ship: the nearer sample counts more, none within a unit is the
    /// least there is.
    #[test]
    fn the_light_inside_a_ship_is_a_share_of_the_one_outside() {
        let samples = [VolumeSample { position: [0.0; 3], transfer: 0.1 }, VolumeSample { position: [0.5, 0.0, 0.0], transfer: 0.2 }];
        let near_first = volume_share(&samples, [0.1, 0.0, 0.0]);
        let near_second = volume_share(&samples, [0.4, 0.0, 0.0]);
        assert!(0.3545 < near_first && near_first < near_second && near_second < 0.709, "{near_first} {near_second}");
        assert_eq!(volume_share(&samples, [9.0, 0.0, 0.0]), 0.1);
        assert_eq!(volume_share(&[VolumeSample { position: [0.0; 3], transfer: 5.0 }], [0.0; 3]), 1.0);
    }

    /// A turned node carries its own rest frame: the skinning rows are over
    /// the object, not over the node.
    #[test]
    fn a_posed_node_stands_where_its_rows_put_it() {
        // The node rests at (0, 0, 2); its rows lift it by one.
        let node = RenderModelPreviewNode { inverse_bind: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -2.0]], ..Default::default() };
        let rows = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]];
        let transform = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 10.0, 0.0, 0.0];
        let stand = Stand { transform, velocity: [0.0; 3], pose: Some(&rows), permutations: &[], instances: 0, dead: false, shown: true };
        assert_eq!(transform_point(&stand.node_in_world(std::slice::from_ref(&node), 0), [0.0; 3]), [10.0, 0.0, 3.0]);
        let still = Stand { pose: None, ..stand };
        assert_eq!(transform_point(&still.node_in_world(&[node], 0), [0.0; 3]), [10.0, 0.0, 2.0], "control: at rest");
    }

    #[test]
    fn the_constants_follow_the_engine_packing() {
        let mut l = Sh9Light::default();
        for t in 0..9 {
            l.sh.0[0][t] = t as f32;
        }
        let c = ravi_constants(&l, 2.0);
        assert_eq!(c[0], [0.0, 0.0, 0.0, 0.0]);
        assert_eq!(c[1], [6.0, 2.0, -4.0, 0.0]);
        assert_eq!(c[4], [-8.0, 10.0, 14.0, 0.0]);
        assert_eq!(c[7][0], -16.0);
    }

    /// `scenario` of `game`'s kit loaded, its objects lit; `None` skips.
    fn lit_level(game: GameId, scenario: &str) -> Option<(Tags, crate::scenario::scenario_zone_state::LoadedLevel, ObjectStates)> {
        use crate::animations::clip_poses::ObjectClips;
        use crate::scenario::scenario_zone_state::{LevelInputs, LoadedLevel};
        let tags = crate::tag_files::test_kits::kit(game)?.tags();
        if !tags.exists(("scenario", scenario)) {
            eprintln!("skipping: {}'s kit has no {scenario}", game.as_str());
            return None;
        }
        let inputs = LevelInputs { scenario, selection: None, creation: Default::default(), previous: None, threads: 4 };
        let loaded = LoadedLevel::load(&tags, &inputs).unwrap_or_else(|error| panic!("{scenario}: {error}"));
        let mut states = ObjectStates::new(Arc::clone(&loaded.objects), &ObjectClips::new(&tags));
        loaded.lighter.light_all(&mut states);
        Some((tags, loaded, states))
    }

    /// Halo 3 (guardian) and ODST (riverworld): the level's chocolate mountain
    /// is read, and every lit object carries its own type's `min luminance`
    /// (ODST by its own type enum, H3 Sapien `0x1407FFC90`, ODST
    /// `0x140889830`); a dim light under a positive minimum is raised at draw.
    /// Control: bunkerworld names no chocolate mountain, so no object is.
    #[test]
    #[allow(clippy::needless_range_loop, reason = "the index reads parallel arrays")]
    fn halo3_and_odst_objects_take_their_types_minimum() {
        for (game, scenario) in [(GameId::Halo3, r"levels\multi\guardian\guardian"), (GameId::Halo3Odst, r"levels\multi\riverworld\riverworld")] {
            let Some((tags, loaded, states)) = lit_level(game, scenario) else { continue };
            let mountain = level_mountain(&loaded.level, true, &tags).unwrap_or_else(|| panic!("{scenario}: no chocolate mountain"));
            assert!(!mountain.per_type.is_empty(), "{scenario}");
            let (mut lit, mut positive) = (0, 0);
            for (index, entry) in loaded.objects.iter() {
                let ObjectLight::Halo3(light) = &states.row(index).light else { continue };
                lit += 1;
                let want = mountain.for_type(game, entry.kind).map_or(0.0, |data| data.min_luminance);
                assert_eq!(light.mountain_min_luminance, want, "{scenario}: {:?}", entry.kind);
                if want > 0.0 {
                    positive += 1;
                    let mut sample = light.sample;
                    sample.sh.0 = [[0.0; 9]; 3];
                    for c in 0..3 {
                        sample.sh.0[c][0] = 0.001;
                    }
                    let dim = Halo3ObjectLight { mountain_min_luminance: want, ..Halo3ObjectLight::new(sample) };
                    assert!(dim.constants_at(1.0)[0][0] > dim.constants[0][0], "{scenario}: a dim {:?} is raised", entry.kind);
                } else {
                    assert_eq!(light.constants_at(1.0), light.constants, "{scenario}: {:?} with no minimum is unchanged", entry.kind);
                }
            }
            assert!(lit > 0, "{scenario}: no object was lit");
            eprintln!("{scenario}: {positive} of {lit} lit objects under a positive minimum");
        }
        let Some((tags, loaded, states)) = lit_level(GameId::Halo3, r"levels\dlc\bunkerworld\bunkerworld") else { return };
        assert!(level_mountain(&loaded.level, true, &tags).is_none(), "control: bunkerworld names none");
        for (index, _) in loaded.objects.iter() {
            if let ObjectLight::Halo3(light) = &states.row(index).light {
                assert!(light.mountain_min_luminance == 0.0 && light.constants_at(1.0) == light.constants);
            }
        }
    }
}
