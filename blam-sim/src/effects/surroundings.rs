//! What a simulation touches: the surfaces, water, wind, light and roofs
//! around a point, in world space.
//!
//! Particles, trails, leaves, cloth, antennas, projectiles and flags ask one
//! [`Surroundings`] and know nothing of levels. A level answers with
//! [`LevelSurroundings`], which knows which of these questions each game asks of
//! what; an object opened alone stands on a [`GridSurroundings`].

use std::collections::HashSet;
use std::sync::{Arc, LazyLock};

use blam_tags::game::GameId;
use blam_tags::math::real_math::length;
use blam_tags::math::{RealPoint3d, RealVector3d};

use crate::objects::light_locations::{LightListing, LightSearch};
use crate::objects::object_placement::{ObjectIndex, ObjectKinds, ObjectType};
use crate::objects::object_states::ObjectLight;
use crate::physics::collision_bsp::CollisionTestFlags;
use crate::physics::collisions::{LeafLocator, LevelCollision, LevelHit, ObjectColliders, ObjectHit, PastFamily, level_unobstructed_point};
use crate::physics::havok_environment_halo4::LAYER_PARTICLE;
use crate::physics::point_physics::Medium;
use crate::physics::water_physics::WaterVolumes;
use crate::render::render_objects_static_lighting::studio_light;
use crate::render_methods::render_method_forms::{FinishedRenderMethod, MethodPlace};
use crate::scenario::scenario_constants::{BspIndex, BspMask};
use crate::scenario::scenario_zone_state::Level;
use crate::structures::structure_bsp_constants::ClusterReference;
use crate::tag_files::Tags;
use blam_tags_definitions::runtime::TagReference;

/// The world around a point, world space, for everything that is simulated. Implemented by [`LevelSurroundings`] (level, all games) and
/// [`GridSurroundings`] (object preview: a floor at the lower of 0 and the model's lowest point). No `None` anywhere: a preview has air, no wind.
pub trait Surroundings: Send + Sync + std::fmt::Debug {
    /// The nearest thing of `test` on the way from `from` over `step`.
    fn first_hit(&self, from: [f32; 3], step: [f32; 3], test: &SurfaceTest) -> Option<SurfaceHit>;
    /// Halo 3's swarm cast uses front-facing structure and instances, including
    /// invisible surfaces. A preview only has the visible grid floor.
    fn halo3_swarm_normal(&self, from: [f32; 3], step: [f32; 3]) -> Option<[f32; 3]> {
        let test = SurfaceTest {
            structure: true,
            media: false,
            objects: ObjectKinds::NONE,
            layer: None,
            ignore: None,
            two_sided: false,
        };
        self.first_hit(from, step, &test).map(|hit| hit.normal)
    }
    /// What a jetwash of object `carrier` blows on; it passes through that and
    /// all that hangs on it. A preview only has its floor.
    fn jetwash_hit(&self, from: [f32; 3], step: [f32; 3], carrier: ObjectIndex) -> Option<SurfaceHit> {
        let test = SurfaceTest {
            structure: true,
            media: false,
            objects: ObjectKinds::NONE,
            layer: None,
            ignore: Some(carrier),
            two_sided: false,
        };
        self.first_hit(from, step, &test)
    }
    /// Move the center of a sphere clear of nearby level geometry.
    fn unobstructed_point(&self, point: [f32; 3], _radius: f32) -> [f32; 3] {
        point
    }
    /// What a point moves in at `at`: what its drag and buoyancy go by, and
    /// what kills it that dies in air or in water.
    fn medium(&self, at: [f32; 3]) -> Medium;
    /// The flow of the water at `at`, zero outside one and where water stands. Who moves a point adds
    /// [`Self::wind`] to it: Halo CE's water has no flow of its own, the wind moves a point there too.
    fn current(&self, at: [f32; 3]) -> [f32; 3];
    /// The game's wind at `at`: LEVEL's `LevelWind::at(cluster, point, time, use_)` in every game. Its state and its variance table are LEVEL's.
    fn wind(&self, at: [f32; 3], time: f64, use_: WindUse) -> [f32; 3];
    fn cluster(&self, at: [f32; 3]) -> Option<ClusterReference>;
    /// Light a particle is made with (Halo CE diffuse and ambient; Halo 2 lightmap; later an air probe).
    fn light(&self, at: [f32; 3]) -> SurroundingLight;
    /// [`Self::light`] from the placed air probes alone, for an effect that is
    /// `lightprobe only sample airprobes` (Halo 4 and Halo 2 Anniversary).
    /// Surroundings without air probes answer as [`Self::light`].
    fn air_light(&self, at: [f32; 3]) -> SurroundingLight {
        self.light(at)
    }
    /// Whether a roof no higher than `top` lies over `at`.
    fn sheltered(&self, at: [f32; 3], top: f32) -> bool;
    /// Where a light is listed: its cluster by the game's rule and every cluster its bounds reach from there. `None`: nowhere (never drawn), and in a preview, which has no clusters.
    fn light_listing(&self, search: &LightSearch) -> Option<LightListing>;
    /// Whether `at` is under water: what a part that is only made in air, or
    /// only in water, asks. [`Self::medium`]'s answer but in Halo CE, whose
    /// water slows a point only where a weather palette entry gives it a
    /// current (0x8719D0 against 0x5E65B0).
    fn underwater(&self, at: [f32; 3]) -> bool {
        self.medium(at) == Medium::Water
    }
}

/// Flags 3 and 4 of Halo CE's `point physics`; both false elsewhere.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WindUse {
    /// Without the wind's local variation.
    pub simple: bool,
    /// Slowed by the wind's damping.
    pub damped: bool,
}

/// What a cast meets.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceTest {
    /// The BSPs and their instanced geometry.
    pub structure: bool,
    /// The surface of water.
    pub media: bool,
    pub objects: ObjectKinds,
    /// The Havok layer the ray belongs to, where the game casts through Havok
    /// (Halo 4 and Halo 2 Anniversary: a swarm's 27). `None`: a particle's.
    pub layer: Option<u8>,
    /// The object the ray passes through: whose effect it is.
    pub ignore: Option<ObjectIndex>,
    /// Surfaces count from behind, too.
    pub two_sided: bool,
}

/// What a simulation meets, whatever it is made of; `From<&LevelHit>` and `From<&ObjectHit>` fill it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceHit {
    pub point: [f32; 3],
    /// Unit, in the world.
    pub normal: [f32; 3],
    /// How far from the start. A `From` cannot know how long the cast was and
    /// gives the fraction of it; [`Surroundings::first_hit`] gives world units.
    pub distance: f32,
    pub bsp: Option<BspIndex>,
    pub instance: Option<u16>,
    pub object: Option<ObjectIndex>,
    /// The surface in the BSP's collision, or in the instance's definition's;
    /// -1 where there is none.
    pub surface: i32,
    /// Halo 4 and Halo 2 Anniversary: the triangle of the Havok shape.
    pub triangle: Option<u32>,
    pub weights: [f32; 3],
    /// The surface's index among the BSP's collision materials.
    pub material: Option<u16>,
    /// The surface of water.
    pub media: bool,
}

impl SurfaceHit {
    /// A hit on nothing with a number: a floor, a water's surface.
    fn plain(point: [f32; 3], normal: [f32; 3], distance: f32) -> Self {
        Self {
            point,
            normal,
            distance,
            bsp: None,
            instance: None,
            object: None,
            surface: -1,
            triangle: None,
            weights: [0.0; 3],
            material: None,
            media: false,
        }
    }
}

impl From<&LevelHit> for SurfaceHit {
    fn from(hit: &LevelHit) -> Self {
        let point = [hit.point.x, hit.point.y, hit.point.z];
        let normal = [hit.normal.i, hit.normal.j, hit.normal.k];
        Self {
            bsp: Some(hit.bsp),
            instance: hit.instance,
            surface: i32::try_from(hit.surface).unwrap_or(-1),
            triangle: hit.havok.as_ref().map(|havok| havok.triangle),
            material: hit.havok.as_ref().map(|havok| havok.material),
            ..Self::plain(point, normal, hit.t)
        }
    }
}

impl From<&ObjectHit> for SurfaceHit {
    fn from(hit: &ObjectHit) -> Self {
        Self { object: Some(hit.object), ..Self::plain(hit.point, hit.normal, hit.t) }
    }
}

/// The light at a point, for whatever is lit where it is made: Halo CE and 2
/// read `diffuse` and `ambient`, the later games `probe`, the ten constants a
/// particle's shader takes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurroundingLight {
    pub diffuse: [f32; 3],
    pub ambient: [f32; 3],
    pub probe: [[f32; 4]; 10],
    /// `s_lightmap_sample::get_intensity(…, true)` of the sample, what an
    /// effect lightprobe hands a cheap particle emitter (Reach and Halo 4 only,
    /// [`crate::effects::effect_lightprobe`]). `None`: the game's default
    /// sample, or a game without one.
    pub intensity: Option<f32>,
    /// The sample's colour that `get_intensity` weighs (Halo 4 Sapien
    /// 0x140C51440 with the analytic light), what a tracer tinted from the
    /// lightmap takes ([`crate::render::render_exposure::lightmap_tint_rgbe`]).
    /// `None`: as [`Self::intensity`].
    pub color: Option<[f32; 3]>,
}

/// Light at a point in the open; implemented beside each game's object lighting.
pub trait PointLightSampler: Send + Sync + std::fmt::Debug {
    fn at(&self, point: [f32; 3]) -> SurroundingLight;
    /// From the placed air probes alone ([`Surroundings::air_light`]).
    fn air_at(&self, point: [f32; 3]) -> SurroundingLight {
        self.at(point)
    }
}

/// How a game casts a particle's ray through a level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CastRules {
    /// Bits of [`CollisionTestFlags`].
    flags: u32,
    /// Water is a plane of the cluster's fog and one cast with the structure:
    /// the nearest counts. Else it is asked where no structure was met.
    fog_water: bool,
    jetwash: JetwashCast,
}

/// What a jetwash's ray meets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JetwashCast {
    /// Reach's `collision_test_vector` with 0x10000: the structure before all
    /// else (0x140454BA0), then an instance or an object in front.
    StructureFirst,
    /// Halo 4's and Halo 2 Anniversary's `PhysicsRayCast` (0x1404FF2C0,
    /// 0x1404FD450) in the particles' layer: the nearest thing of the structure
    /// and of the objects with a fixed body.
    Nearest,
}

impl CastRules {
    const LATER: Self =
        Self { flags: CollisionTestFlags::FRONT_FACING | CollisionTestFlags::IGNORE_INVISIBLE, fog_water: false, jetwash: JetwashCast::StructureFirst };

    fn of(game: Option<GameId>) -> Self {
        match game {
            // Halo CE `point_physics_update` (0x5A59D0): `0x21`, front faces and
            // structure; invisible surfaces are met. Halo 2's collider
            // (0x53DF20) hands 0x503440 the same.
            Some(GameId::HaloCe | GameId::Halo2) => Self { flags: CollisionTestFlags::FRONT_FACING, fog_water: true, jetwash: JetwashCast::StructureFirst },
            // `0x4809` (`collision_test_flags_build`): front faces, invisible
            // surfaces skipped; `water_physics_test_vector` after it.
            Some(GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest) | None => Self::LATER,
            Some(GameId::Halo4 | GameId::Halo2Amp) => Self { jetwash: JetwashCast::Nearest, ..Self::LATER },
        }
    }
}

/// The active BSPs and their instanced geometry, borrowed for suspension
/// casts. No water, object colliders, or effect state is needed.
pub struct StructureGround<'a> {
    collision: &'a LevelCollision,
    active: BspMask,
    casts: CastRules,
}

impl<'a> StructureGround<'a> {
    pub(crate) fn new(collision: &'a LevelCollision, active: BspMask, game: Option<GameId>) -> Self {
        Self { collision, active, casts: CastRules::of(game) }
    }

    pub fn of_level(level: &'a Level, game: Option<GameId>) -> Self {
        Self::new(&level.collision, level.active, game)
    }

    pub(crate) fn hit_point(&self, from: [f32; 3], step: [f32; 3]) -> Option<[f32; 3]> {
        self.cast(from, step, None, false).map(|hit| hit.point.to_array())
    }

    pub(crate) fn cluster(&self, [x, y, z]: [f32; 3]) -> Option<ClusterReference> {
        self.collision.cluster_at(self.active, RealPoint3d { x, y, z })
    }

    fn cast(&self, from: [f32; 3], step: [f32; 3], layer: Option<u8>, two_sided: bool) -> Option<LevelHit> {
        let back = if two_sided { CollisionTestFlags::BACK_FACING } else { 0 };
        // Only where the level's collision is Havok's does a ray have a layer.
        let layer = self.collision.havok_filter.is_some().then(|| layer.unwrap_or(LAYER_PARTICLE));
        self.collision.test_vector_layer(
            self.active,
            RealPoint3d { x: from[0], y: from[1], z: from[2] },
            RealVector3d { i: step[0], j: step[1], k: step[2] },
            CollisionTestFlags::new(self.casts.flags | back),
            layer,
        )
    }
}

/// A level's surroundings. Everything is shared: a clone is a few counts.
#[derive(Clone)]
pub struct LevelSurroundings {
    level: Arc<Level>,
    casts: CastRules,
    collision: Arc<LevelCollision>,
    water: Arc<WaterVolumes>,
    objects: Arc<dyn ObjectColliders>,
    light: Arc<dyn PointLightSampler>,
    /// Of [`open_materials`].
    open: Arc<HashSet<(BspIndex, u16)>>,
}

impl std::fmt::Debug for LevelSurroundings {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("LevelSurroundings").field("scenario", &self.level.scenario.path).field("casts", &self.casts).finish_non_exhaustive()
    }
}

/// How far under a roof something is before it is out of the rain: a drop at
/// rest lies on the ground the game's map holds.
const COVERING_DISTANCE: f32 = 0.1;

/// How far under a surface the ray to the next one starts.
const PAST_A_SURFACE: f32 = 0.001;

/// Surfaces that hide nothing one ray goes through before it is given up.
const OPEN_SURFACES: usize = 32;

/// The collision materials that are not in Halo 3's and ODST's map of roofs,
/// which draws the structure's opaque parts (ODST Sapien 0x14087F570): those
/// without a render method (0x1408BA090), as the seams where two BSPs meet are,
/// and those that blend (0x14087FE70). The other games ask no such map.
fn open_materials(level: &Level, tags: &Tags) -> HashSet<(BspIndex, u16)> {
    if !matches!(tags.game(), Some(GameId::Halo3 | GameId::Halo3Odst)) {
        return HashSet::new();
    }
    let open = |shader: Option<&TagReference>| {
        let Some(shader) = shader else { return true };
        let method = tags.runtime::<FinishedRenderMethod>(shader, &MethodPlace::Tag);
        method.is_ok_and(|method| method.option("blend_mode").is_some_and(|mode| mode != "opaque"))
    };
    let materials = level.bsps.iter().flat_map(|bsp| bsp.structure.collision_materials.iter().zip(0..).map(|(material, index)| (bsp.index, index, material)));
    materials.filter(|(_, _, material)| open(material.render_method.as_ref())).map(|(bsp, index, _)| (bsp, index)).collect()
}

impl LevelSurroundings {
    /// `light`: the game's sampler, `ObjectLighter::points`. The BSPs are those of the level's zone set.
    pub fn new(level: &Level, collision: Arc<LevelCollision>, water: Arc<WaterVolumes>, objects: Arc<dyn ObjectColliders>, light: Arc<dyn PointLightSampler>, tags: &Tags) -> Self {
        let open = Arc::new(open_materials(level, tags));
        Self { level: Arc::new(level.clone()), casts: CastRules::of(tags.game()), collision, water, objects, light, open }
    }

    /// The same level with its objects somewhere else, after an edit.
    pub fn with_objects(&self, objects: Arc<dyn ObjectColliders>) -> Self {
        Self { objects, ..self.clone() }
    }

    fn ground(&self) -> StructureGround<'_> {
        StructureGround { collision: &self.collision, active: self.level.active, casts: self.casts }
    }

    /// Structure and water, whichever the game lets count. `distance` is the
    /// fraction of the step.
    fn level_hit(&self, from: [f32; 3], step: [f32; 3], test: &SurfaceTest) -> Option<SurfaceHit> {
        let solid = if test.structure { self.structure_hit(from, step, test) } else { None };
        if !test.media {
            return solid;
        }
        if self.casts.fog_water {
            return match (solid, self.fog_water_hit(from, step)) {
                (Some(solid), Some(water)) => Some(if water.distance < solid.distance { water } else { solid }),
                (solid, water) => solid.or(water),
            };
        }
        solid.or_else(|| {
            let hit = self.water.test_vector(from, step)?;
            Some(SurfaceHit { media: true, ..SurfaceHit::plain(hit.point, hit.normal, hit.t) })
        })
    }

    fn structure_hit(&self, from: [f32; 3], step: [f32; 3], test: &SurfaceTest) -> Option<SurfaceHit> {
        let hit = self.ground().cast(from, step, test.layer, test.two_sided)?;
        let found = SurfaceHit::from(&hit);
        Some(SurfaceHit { material: found.material.or_else(|| self.material_of(&hit)), ..found })
    }

    /// The collision material of a surface of the structure or of an instance.
    fn material_of(&self, hit: &LevelHit) -> Option<u16> {
        let bsp = self.collision.bsp(hit.bsp)?;
        let surface = hit.surface as usize;
        let material = match hit.instance {
            None => bsp.structure.surfaces.get(surface)?.material,
            Some(instance) => {
                let instances = &bsp.instances.instances;
                let at = instances.binary_search_by_key(&instance, |instance| instance.instance).ok()?;
                let definition = bsp.instances.definitions.get(usize::from(instances[at].definition))?.as_ref()?;
                definition.surfaces.get(surface)?.material
            }
        };
        u16::try_from(material).ok()
    }

    /// The water planes of the clusters the two ends of the step are in
    /// (Halo 2 0x503440: those of the clusters the ray passes).
    fn fog_water_hit(&self, from: [f32; 3], step: [f32; 3]) -> Option<SurfaceHit> {
        let start = self.cluster(from);
        let end = self.cluster(std::array::from_fn(|axis| from[axis] + step[axis])).filter(|&end| Some(end) != start);
        let mut nearest: Option<(f32, [f32; 3])> = None;
        for cluster in [start, end].into_iter().flatten() {
            if let Some((t, normal)) = self.level.media.first_hit(cluster, from, step)
                && nearest.is_none_or(|(best, _)| t < best)
            {
                nearest = Some((t, normal));
            }
        }
        let (t, normal) = nearest?;
        let point = std::array::from_fn(|axis| from[axis] + step[axis] * t);
        Some(SurfaceHit { media: true, ..SurfaceHit::plain(point, normal, t) })
    }
}

/// The nearer of what a cast met in the level and among the objects; the level
/// at the same distance (`collision_test_vector` keeps the smallest fraction,
/// the level is asked first).
fn nearer(level: Option<SurfaceHit>, object: Option<SurfaceHit>) -> Option<SurfaceHit> {
    match (level, object) {
        (Some(level), Some(object)) => Some(if level.distance <= object.distance { level } else { object }),
        (level, object) => level.or(object),
    }
}

/// The objects a Reach jetwash blows on: 0x2985, a bit for each type past the
/// first, which lets objects count at all (Sapien 0x140013B00, 0x140454BA0).
const JETWASH_OBJECTS: ObjectKinds = ObjectKinds::VEHICLES.union(FIXED_JETWASH_OBJECTS);

/// Those of Halo 4 and Halo 2 Anniversary: 0x5185, the same types (0x1400272C0,
/// 0x140027220), but no vehicle, whose body is never in the structure's layer
/// (0x1405BA220).
const FIXED_JETWASH_OBJECTS: ObjectKinds = ObjectKinds::SCENERY
    .union(ObjectKinds::of(ObjectType::Machine))
    .union(ObjectKinds::of(ObjectType::Crate))
    .union(ObjectKinds::of(ObjectType::Giant));

/// The surfaces a Reach jetwash blows on (0x16809, Sapien 0x140013C10,
/// 0x1400136A0): front faces, neither two-sided nor invisible ones.
const JETWASH_SURFACES: u32 = CollisionTestFlags::FRONT_FACING | CollisionTestFlags::IGNORE_TWO_SIDED | CollisionTestFlags::IGNORE_INVISIBLE;

/// What a jetwash of `carrier` blows on; `distance` is the fraction of the step.
///
/// All three games pass through what hangs on `carrier` at any depth (Reach
/// 0x140457E50, Halo 4 0x1404FEE80, Halo 2 Anniversary 0x1404FD010). Riders of
/// certain seats and what hangs on some equipment, which they do meet, are not
/// told apart.
fn jetwash_cast(ground: &StructureGround<'_>, objects: &dyn ObjectColliders, (from, step): ([f32; 3], [f32; 3]), carrier: ObjectIndex) -> Option<SurfaceHit> {
    let past = |kinds, fixed_only| objects.test_vector_past(from, step, PastFamily { kinds, head: carrier, fixed_only });
    let (level, object) = match ground.casts.jetwash {
        // Of an instance and an object Reach takes the first in its lists, and
        // this the nearest.
        JetwashCast::StructureFirst => {
            let start = RealPoint3d { x: from[0], y: from[1], z: from[2] };
            let along = RealVector3d { i: step[0], j: step[1], k: step[2] };
            let flags = CollisionTestFlags::new(JETWASH_SURFACES);
            if let Some(structure) = ground.collision.structure_hit(ground.active, start, along, flags) {
                return Some(SurfaceHit::from(&structure));
            }
            (ground.collision.instance_hit(ground.active, start, along, flags), past(JETWASH_OBJECTS, false))
        }
        JetwashCast::Nearest => (ground.cast(from, step, Some(LAYER_PARTICLE), false), past(FIXED_JETWASH_OBJECTS, true)),
    };
    nearer(level.as_ref().map(SurfaceHit::from), object.as_ref().map(SurfaceHit::from))
}

impl Surroundings for LevelSurroundings {
    fn first_hit(&self, from: [f32; 3], step: [f32; 3], test: &SurfaceTest) -> Option<SurfaceHit> {
        let level = if test.structure || test.media { self.level_hit(from, step, test) } else { None };
        let object = if test.objects.is_empty() { None } else { self.objects.test_vector_ignoring(from, step, test.objects, test.ignore) };
        let hit = nearer(level, object.as_ref().map(SurfaceHit::from))?;
        Some(SurfaceHit { distance: hit.distance * length(step), ..hit })
    }

    fn jetwash_hit(&self, from: [f32; 3], step: [f32; 3], carrier: ObjectIndex) -> Option<SurfaceHit> {
        let hit = jetwash_cast(&self.ground(), &*self.objects, (from, step), carrier)?;
        Some(SurfaceHit { distance: hit.distance * length(step), ..hit })
    }

    fn halo3_swarm_normal(&self, [x, y, z]: [f32; 3], [i, j, k]: [f32; 3]) -> Option<[f32; 3]> {
        let hit = self.collision.halo3_swarm_hit(self.level.active, RealPoint3d { x, y, z }, RealVector3d { i, j, k })?;
        Some(hit.normal.to_array())
    }

    fn unobstructed_point(&self, point: [f32; 3], radius: f32) -> [f32; 3] {
        level_unobstructed_point(&self.collision, self.level.active, point, radius).0
    }

    fn medium(&self, at: [f32; 3]) -> Medium {
        let wet = if self.casts.fog_water { self.level.media.water_current(self.cluster(at), at) } else { self.water.test_point(at).is_some() };
        if wet { Medium::Water } else { Medium::Air }
    }

    fn current(&self, at: [f32; 3]) -> [f32; 3] {
        // Fog that is water has no flow of its own.
        if self.casts.fog_water {
            return [0.0; 3];
        }
        self.water.test_point(at).and_then(|volume| self.water.instances.get(volume)).map_or([0.0; 3], |volume| volume.velocity)
    }

    fn wind(&self, at: [f32; 3], time: f64, use_: WindUse) -> [f32; 3] {
        self.level.wind.at(self.cluster(at), at, time, use_)
    }

    fn cluster(&self, at: [f32; 3]) -> Option<ClusterReference> {
        self.level.cluster_at(at)
    }

    fn light(&self, at: [f32; 3]) -> SurroundingLight {
        self.light.at(at)
    }

    fn air_light(&self, at: [f32; 3]) -> SurroundingLight {
        self.light.air_at(at)
    }

    fn sheltered(&self, at: [f32; 3], top: f32) -> bool {
        // The game draws the structure from `top` down, both faces of it, and
        // what lies below the first surface is dry (ODST Sapien 0x1408CA950).
        // The ray is that map at the drop's own place.
        let [x, y, bottom] = [at[0], at[1], at[2] + COVERING_DISTANCE];
        let faces = CollisionTestFlags::FRONT_FACING | CollisionTestFlags::BACK_FACING | CollisionTestFlags::IGNORE_INVISIBLE;
        let mut from = top;
        for _ in 0..OPEN_SURFACES {
            let down = RealVector3d { i: 0.0, j: 0.0, k: bottom - from };
            if down.k >= 0.0 {
                return false;
            }
            let hit = self.collision.test_vector(self.level.active, RealPoint3d { x, y, z: from }, down, CollisionTestFlags::new(faces));
            let Some(hit) = hit else { return false };
            if self.material_of(&hit).is_some_and(|material| !self.open.contains(&(hit.bsp, material))) {
                return true;
            }
            from = hit.point.z.min(from) - PAST_A_SURFACE;
        }
        false
    }

    fn light_listing(&self, search: &LightSearch) -> Option<LightListing> {
        LightListing::of_level(&self.level, search)
    }

    fn underwater(&self, at: [f32; 3]) -> bool {
        if self.casts.fog_water { self.level.media.in_water(self.cluster(at), at) } else { self.water.test_point(at).is_some() }
    }
}

/// Object preview: a floor, air, no wind, no clusters, the games' default light.
#[derive(Debug, Clone, Default)]
pub struct GridSurroundings {
    /// The height of the floor.
    pub floor: f32,
}

/// What Halo CE and 2 light a particle with where no level gives a light.
const PREVIEW_LIGHT: [f32; 3] = [0.5; 3];

/// `c_geometry_sampler`'s default sample, as the constants of the games from
/// Halo 3 on. The later ones, whose particles read their probe otherwise, take
/// their own default for it.
static PREVIEW_PROBE: LazyLock<[[f32; 4]; 10]> = LazyLock::new(|| match studio_light(GameId::Halo3, 0.0) {
    ObjectLight::Halo3(light) => light.constants,
    ObjectLight::None | ObjectLight::Halo1(_) | ObjectLight::Halo2(_) | ObjectLight::Reach(_) | ObjectLight::Halo4(_) => [[0.0; 4]; 10],
});

impl Surroundings for GridSurroundings {
    /// The floor is structure, met from above. What already is below it and
    /// falls on stays where it is.
    fn first_hit(&self, from: [f32; 3], step: [f32; 3], test: &SurfaceTest) -> Option<SurfaceHit> {
        if !test.structure || step[2] >= 0.0 || from[2] + step[2] >= self.floor {
            return None;
        }
        let t = ((self.floor - from[2]) / step[2]).clamp(0.0, 1.0);
        let point = std::array::from_fn(|axis| from[axis] + step[axis] * t);
        Some(SurfaceHit::plain(point, [0.0, 0.0, 1.0], t * length(step)))
    }

    fn medium(&self, _: [f32; 3]) -> Medium {
        Medium::Air
    }

    fn current(&self, _: [f32; 3]) -> [f32; 3] {
        [0.0; 3]
    }

    fn wind(&self, _: [f32; 3], _: f64, _: WindUse) -> [f32; 3] {
        [0.0; 3]
    }

    fn cluster(&self, _: [f32; 3]) -> Option<ClusterReference> {
        None
    }

    fn light(&self, _: [f32; 3]) -> SurroundingLight {
        SurroundingLight { diffuse: PREVIEW_LIGHT, ambient: PREVIEW_LIGHT, probe: *PREVIEW_PROBE, intensity: None, color: None }
    }

    fn sheltered(&self, _: [f32; 3], _: f32) -> bool {
        false
    }

    fn light_listing(&self, _: &LightSearch) -> Option<LightListing> {
        None
    }
}

/// A level's wind and nothing else to meet: what the sheets objects wear blow
/// in when the level is drawn without game shaders, where nothing else runs.
/// It reads the level's clusters and wind ([`LevelSurroundings::wind`] alone),
/// and builds no object colliders, water or roofs, which nothing there asks.
/// Everything else answers as an object preview without a floor.
pub struct WindSurroundings {
    level: Arc<Level>,
}

impl WindSurroundings {
    pub fn new(level: &Level) -> Self {
        Self { level: Arc::new(level.clone()) }
    }
}

impl std::fmt::Debug for WindSurroundings {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("WindSurroundings").field("scenario", &self.level.scenario.path).finish_non_exhaustive()
    }
}

impl Surroundings for WindSurroundings {
    fn first_hit(&self, _: [f32; 3], _: [f32; 3], _: &SurfaceTest) -> Option<SurfaceHit> {
        None
    }

    fn medium(&self, _: [f32; 3]) -> Medium {
        Medium::Air
    }

    fn current(&self, _: [f32; 3]) -> [f32; 3] {
        [0.0; 3]
    }

    fn wind(&self, at: [f32; 3], time: f64, use_: WindUse) -> [f32; 3] {
        self.level.wind.at(self.cluster(at), at, time, use_)
    }

    fn cluster(&self, at: [f32; 3]) -> Option<ClusterReference> {
        self.level.cluster_at(at)
    }

    fn light(&self, at: [f32; 3]) -> SurroundingLight {
        GridSurroundings::default().light(at)
    }

    fn sheltered(&self, _: [f32; 3], _: f32) -> bool {
        false
    }

    fn light_listing(&self, _: &LightSearch) -> Option<LightListing> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const STRUCTURE: SurfaceTest = SurfaceTest { structure: true, media: false, objects: ObjectKinds::NONE, layer: None, ignore: None, two_sided: false };

    #[test]
    fn a_previews_floor_is_met_from_above_alone() {
        let grid = GridSurroundings { floor: -1.0 };
        let hit = grid.first_hit([1.0, 0.0, 1.0], [0.0, 0.0, -4.0], &STRUCTURE);
        assert_eq!(hit.map(|hit| (hit.point, hit.normal, hit.distance)), Some(([1.0, 0.0, -1.0], [0.0, 0.0, 1.0], 2.0)));
        assert_eq!(grid.first_hit([0.0, 0.0, 1.0], [0.0, 0.0, -1.5], &STRUCTURE), None, "short of it");
        assert_eq!(grid.first_hit([0.0, 0.0, -2.0], [0.0, 0.0, 4.0], &STRUCTURE), None, "from below");
        assert_eq!(grid.first_hit([0.0, 0.0, 1.0], [0.0, 0.0, -4.0], &SurfaceTest { structure: false, ..STRUCTURE }), None);
        let below = grid.first_hit([0.0, 0.0, -2.0], [0.0, 0.0, -1.0], &STRUCTURE);
        assert_eq!(below.map(|hit| hit.point), Some([0.0, 0.0, -2.0]));
    }

    #[test]
    fn structure_ground_preserves_the_games_facing_and_visibility_rules() {
        use crate::physics::collision_bsp::{CollisionSurface, tests::floor};
        use crate::physics::collisions::BspCollision;

        let mut floor = floor();
        floor.surfaces[0].flags |= CollisionSurface::INVISIBLE;
        let mut collision = LevelCollision::new();
        collision.insert(0, Arc::new(BspCollision { structure: Arc::new(floor), ..BspCollision::default() }));
        let active = BspMask::EMPTY.with(0);
        let halo2 = StructureGround::new(&collision, active, Some(GameId::Halo2));
        let halo3 = StructureGround::new(&collision, active, Some(GameId::Halo3));
        let from = [0.5, 0.5, 1.0];
        let down = [0.0, 0.0, -2.0];
        assert_eq!(halo2.hit_point(from, down), Some([0.5, 0.5, 0.0]));
        assert_eq!(halo3.hit_point(from, down), None);
        assert_eq!(halo2.hit_point([0.5, 0.5, -1.0], [0.0, 0.0, 2.0]), None);
    }

    /// A Reach jetwash blows on the structure even behind a nearer object, on
    /// objects where there is no structure, and never on a biped or its own
    /// object. In Halo 4 and Halo 2 Anniversary the nearer counts, a vehicle
    /// never.
    #[test]
    fn a_jetwash_blows_on_the_structure_first_or_on_the_nearest() {
        use crate::physics::collision_bsp::tests::floor;
        use crate::physics::collisions::BspCollision;

        /// An object of one type halfway along every ray.
        #[derive(Debug)]
        struct Halfway(ObjectType);
        const OBJECT: ObjectIndex = ObjectIndex(5);
        impl ObjectColliders for Halfway {
            fn test_vector_ignoring(&self, p: [f32; 3], v: [f32; 3], kinds: ObjectKinds, ignore: Option<ObjectIndex>) -> Option<ObjectHit> {
                let point = std::array::from_fn(|axis| p[axis] + v[axis] * 0.5);
                (kinds.contains(self.0) && ignore != Some(OBJECT)).then_some(ObjectHit { t: 0.5, point, normal: [0.0, 0.0, 1.0], object: OBJECT })
            }
        }

        let mut level = LevelCollision::new();
        level.insert(0, Arc::new(BspCollision { structure: Arc::new(floor()), ..BspCollision::default() }));
        let open = LevelCollision::new();
        let active = BspMask::EMPTY.with(0);
        let ray = ([0.5, 0.5, 3.0], [0.0, 0.0, -4.0]);
        let met_in = |game: GameId, collision: &LevelCollision, kind: ObjectType, own: ObjectIndex| {
            jetwash_cast(&StructureGround::new(collision, active, Some(game)), &Halfway(kind), ray, own).map(|hit| (hit.point[2], hit.object))
        };
        let met = |collision: &LevelCollision, kind: ObjectType, own: ObjectIndex| met_in(GameId::HaloReach, collision, kind, own);
        let other = ObjectIndex(1);
        assert_eq!(met(&level, ObjectType::Crate, other), Some((0.0, None)), "the floor behind the crate");
        for kind in [ObjectType::Vehicle, ObjectType::Scenery, ObjectType::Machine, ObjectType::Crate, ObjectType::Giant] {
            assert_eq!(met(&open, kind, other), Some((1.0, Some(OBJECT))), "{kind:?}");
        }
        assert_eq!(met(&open, ObjectType::Biped, other), None);
        assert_eq!(met(&open, ObjectType::Vehicle, OBJECT), None, "its own object");
        for game in [GameId::Halo4, GameId::Halo2Amp] {
            assert_eq!(met_in(game, &level, ObjectType::Crate, other), Some((1.0, Some(OBJECT))), "{game:?}: the crate before the floor");
            assert_eq!(met_in(game, &level, ObjectType::Vehicle, other), Some((0.0, None)), "{game:?}: no vehicle");
            assert_eq!(met_in(game, &level, ObjectType::Crate, OBJECT), Some((0.0, None)), "{game:?}: its own object");
        }
    }

    /// With `BLAM_TEST_H3EK`: what sheets blow in without game shaders is the
    /// level's own wind, by the cluster of each point, and nothing to meet:
    /// a ray down through the level's floor hits nothing, since no collider is
    /// built for it.
    #[test]
    fn a_levels_wind_alone_blows_and_meets_nothing() {
        use crate::scenario::scenario_zone_state::LevelInputs;
        use crate::tag_files::test_kits;

        let Some(kit) = test_kits::kit(GameId::Halo3) else { return };
        let inputs = LevelInputs { scenario: r"levels\multi\riverworld\riverworld", selection: None, creation: Default::default(), previous: None, threads: 1 };
        let level = Level::load(&kit.tags(), &inputs).unwrap_or_else(|error| panic!("riverworld: {error}"));
        let around = WindSurroundings::new(&level);
        let inside: Vec<[f32; 3]> = level.objects.iter()
            .filter_map(|object| level.scenario.placements.get(object.placement as usize))
            .map(|placed| placed.position.to_array())
            .filter(|&at| level.cluster_at(at).is_some())
            .take(8)
            .collect();
        assert!(!inside.is_empty(), "riverworld has objects in its clusters");
        for at in inside {
            assert_eq!(around.cluster(at), level.cluster_at(at));
            for time in [0.0, 1.5, 7.25] {
                assert_eq!(around.wind(at, time, WindUse::default()), level.wind.at(level.cluster_at(at), at, time, WindUse::default()), "{at:?} at {time}");
            }
            let down = SurfaceTest { objects: ObjectKinds::SCENERY.union(ObjectKinds::VEHICLES), media: true, two_sided: true, ..STRUCTURE };
            assert!(around.first_hit([at[0], at[1], at[2] + 1.0], [0.0, 0.0, -100.0], &down).is_none(), "nothing is met at {at:?}");
            assert!(around.medium(at) == Medium::Air);
        }
    }

    /// The nearer hit counts, the level's at the same distance.
    #[test]
    fn the_level_wins_a_tie_with_an_object() {
        let at = |distance: f32, object: Option<u32>| SurfaceHit { object: object.map(ObjectIndex), ..SurfaceHit::plain([0.0; 3], [0.0, 0.0, 1.0], distance) };
        let object_of = |hit: Option<SurfaceHit>| hit.map(|hit| hit.object);
        assert_eq!(object_of(nearer(Some(at(0.5, None)), Some(at(0.5, Some(3))))), Some(None));
        assert_eq!(object_of(nearer(Some(at(0.5, None)), Some(at(0.4, Some(3))))), Some(Some(ObjectIndex(3))));
        assert_eq!(object_of(nearer(None, Some(at(0.9, Some(3))))), Some(Some(ObjectIndex(3))));
        assert_eq!(nearer(None, None), None);
    }
}
