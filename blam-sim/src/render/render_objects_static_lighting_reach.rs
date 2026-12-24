//! Reach object lighting: an object's dual vMF sample, the light it names by
//! its `analytical light index` and the bounce of the ground
//! (`lights_prepare_for_object_static_new`, X `0x82BD0740`, M `0x140E589E0`,
//! Sapien `0x14119AAE0`; stored probes `sample_object_lighting_from_probes`, X
//! `0x82B42198`; rays `lights_distant_lighting_at_point_new`, X `0x82BD1760`,
//! Sapien `0x141199EF0`; 2-reach §2).
//!
//! The first that answers counts:
//!
//! 1. model flag `model use sky lighting`: the sky;
//! 2. the placement's `light airprobe name`: `all` blends the nearest, another
//!    name takes the nearest probe of that name;
//! 3. model flag `model use airprobe lighting first`: the blend;
//! 4. the stored probe: `scenery probes` and `device machine probes` (its first
//!    alone) by the placement's unique id;
//! 5. the rays: the lightmap below, or the light of the scenery, machine or
//!    giant that stands in the way. An air probe nearer to the object than what
//!    the ray hit takes the place of its light;
//! 6. the air probes at any distance; 7. the sky; 8. nothing, which is black.
//!
//! `locked precomputed probes` keeps a named air probe for an object that has
//! moved in play. An object is lit here where it stands at rest, so its named
//! probe counts with and without that flag. The scenario's own `airprobes`
//! (reference `0xFE`) hold no light in loose tags.

use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::math::real_math::{distance, length, lerp, minus, plus, scaled, unit_or_unchanged, unit_or_up};
use blam_tags::math::{RealPoint3d, RealVector3d};

use crate::effects::surroundings::SurroundingLight;
use crate::geometry::geometry_sampling::{LevelSampling, level_sampling_load, sampled_bsps};
use crate::geometry::geometry_sampling_reach::{
    ReachSampleOutcome, ReachSampling, reach_sample, reach_sample_air_probes, reach_sampling_load, reach_sky_lighting_at_point,
};
use crate::objects::object_placement::{ObjectIndex, ObjectType};
use crate::objects::object_states::ObjectLight;
use crate::physics::collision_bsp::CollisionTestFlags;
use crate::render::chocolate_mountain_definitions::{ChocolateMountain, MountainData};
use crate::render::chocolate_mountain_definitions_reach::{reach_mountain, reach_scaled_vmf};
use crate::render::lighting_interface_reach::gel_sky;
use crate::render::render_exposure::{DEFAULT_DUAL_VMF, DEFAULT_LIGHT_COLOR, DEFAULT_LIGHT_DIRECTION, ProbeParticleLight, pack_probe_lighting, probe_particle_light};
use crate::render::render_objects_static_lighting::{
    GameLighting, LightRay, LightSourceStep, LightingScene, Met, POINT_RAISE, RayPlan, Subject, Unlit, first_light, level_mountain, point_of, sideways_rays, turn,
};
use crate::render::render_objects_static_lighting_odst::odst_sideways_stretch;
use crate::scenario::scenario::Placement;
use crate::scenario::scenario_constants::BspMask;
use crate::scenario::scenario_lightmap_reach::{VmfTerms, construct_analytical_light_from_dualvmf, reach_probe};
use crate::scenario::scenario_zone_state::{BspLightingInfo, Level};
use crate::structures::structure_lighting_info_reach::{AnalyticalLightIndex, uber_light};
use crate::tag_files::Tags;

/// Which rule lit an object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReachLightingSource {
    /// Its root's (`object_update_cached_render_lighting`, X `0x827504C0`),
    /// under the mountain of its own kind.
    Parent,
    Sky,
    /// One named airprobe.
    NamedAirProbe,
    /// The blend of the nearest air probes, asked for by itself or nearer than
    /// what a ray hit.
    AirProbes,
    SceneryProbe,
    MachineProbe,
    /// The lightmap, or the light of an object a ray met.
    Ray,
    /// Nothing at all: no sky, no lightmap.
    Default,
}

/// One object's light, with what its index names looked up. A view makes the
/// constants of a draw from it ([`Self::for_view`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReachObjectLight {
    pub terms: VmfTerms,
    pub analytical_light_index: i32,
    pub source: ReachLightingSource,
    /// The bounce light `(direction, color)` of a ray hit
    /// ([`reach_bounce_light`]); `None` for every other source, whose
    /// record's bounce is zero.
    pub bounce: Option<([f32; 3], [f32; 3])>,
    /// The light [`Self::analytical_light_index`] names, as `(direction toward
    /// it, color)`: a lamp's direction is taken from the middle of the object
    /// (record +108). `None` for none, and where the sample's mask lets nothing
    /// of it through.
    pub analytical: Option<([f32; 3], [f32; 3])>,
    /// The scenario sky whose cloud gel dims [`Self::analytical`].
    pub gel_sky: Option<u8>,
    /// What the level's chocolate mountain has for the drawn object's own kind;
    /// [`MountainData::REACH_NONE`] without an element, by which the game
    /// adjusts an object too.
    pub mountain: MountainData,
}

/// `render_bounce_light_intensity` (Reach MCC haloreach.dll `0x180B42DA4`,
/// Sapien `0x1421BC680`): 10.
pub const RENDER_BOUNCE_LIGHT_INTENSITY: f32 = 10.0;

/// The bounce light of a structure hit (`c_geometry_sampler::sample`, Reach
/// MCC haloreach.dll `0x18020C3B8` at `0x18020C99D`, Sapien `0x14052A320`):
/// only when an albedo channel is above 0, `(−n, 10 · albedo · max(0,
/// n·terms[0].xyz) · terms[1].rgb / π)`, `n` the test's surface normal
/// ([`crate::geometry::geometry_sampling_reach::ReachSample::surface_normal`]).
/// The game adds `max(0, n·record[+96]) · terms[0].w · record[+108]`, the
/// record's second light, which the sampler leaves zero.
pub fn reach_bounce_light(terms: &VmfTerms, surface_normal: [f32; 3], albedo: [f32; 3]) -> Option<([f32; 3], [f32; 3])> {
    if !albedo.iter().any(|&a| a > 0.0) {
        return None;
    }
    let n = surface_normal;
    let t = (n[0] * terms[0][0] + n[1] * terms[0][1] + n[2] * terms[0][2]).max(0.0);
    let color = std::array::from_fn(|c| RENDER_BOUNCE_LIGHT_INTENSITY * albedo[c] * t * terms[1][c] / std::f32::consts::PI);
    Some((n.map(|v| -v), color))
}

/// What a source answers, before its light index is looked up.
#[derive(Debug, Clone, Copy)]
struct Sampled {
    terms: VmfTerms,
    index: i32,
    source: ReachLightingSource,
    bounce: Option<([f32; 3], [f32; 3])>,
}

impl Sampled {
    /// Nothing answered.
    const BLACK: Self = Self { terms: [[0.0; 4]; 4], index: 0, source: ReachLightingSource::Default, bounce: None };

    fn of((terms, index): (VmfTerms, i32), source: ReachLightingSource) -> Self {
        Self { terms, index, source, bounce: None }
    }
}

/// Reach's part of [`ObjectLighter`](crate::render::render_objects_static_lighting::ObjectLighter).
pub(crate) struct ReachLighter {
    mappings: LevelSampling,
    sampling: ReachSampling,
    mountain: Option<Arc<ChocolateMountain>>,
}

/// How the light's rays meet the level (`c_geometry_sampler::sample`), for
/// what stands before it.
const LEVEL_RAY: u32 = CollisionTestFlags::FRONT_FACING
    | CollisionTestFlags::IGNORE_INVISIBLE
    | CollisionTestFlags::RENDER_ONLY_BSPS
    | CollisionTestFlags::SKIP_INSTANCES_WITHOUT_COLLISION;

impl ReachLighter {
    pub(crate) fn new(level: &Level, tags: &Tags) -> Self {
        Self {
            mappings: level_sampling_load(sampled_bsps(level), tags),
            sampling: reach_sampling_load(sampled_bsps(level), tags),
            mountain: level_mountain(level, false, tags),
        }
    }

    fn mountain_of(&self, kind: ObjectType) -> MountainData {
        self.mountain.as_ref().and_then(|mountain| mountain.for_type(GameId::HaloReach, kind)).unwrap_or(MountainData::REACH_NONE)
    }

    /// The light an `analytical light index` names, as it shines on `at`
    /// (`c_lighting_interface::get_lightmap_analytical_light`, X `0x826df298`,
    /// M `0x14087D370`): the sun of a sky or a light of the BSP's lighting info.
    fn analytical_light(&self, level: &Level, index: i32, at: [f32; 3]) -> Option<([f32; 3], [f32; 3])> {
        match AnalyticalLightIndex::from_raw(index) {
            AnalyticalLightIndex::None => None,
            AnalyticalLightIndex::Sky(sky) => self.sampling.sky(usize::from(sky)).sun,
            AnalyticalLightIndex::Uber { bsp, instance } => {
                let BspLightingInfo::Reach(info) = &level.bsp(bsp)?.lighting_info else { return None };
                let (vector, color, directional) = uber_light(info, instance)?;
                let toward = if directional { vector } else { unit_or_up(minus(vector, at)) };
                Some((toward, color))
            }
        }
    }

    fn sky(&self, level: &Level, at: RealPoint3d) -> Option<Sampled> {
        reach_sky_lighting_at_point(level, &self.sampling, at).map(|found| Sampled::of(found, ReachLightingSource::Sky))
    }

    /// The blend of the air probes less than `nearer_than` from `at`.
    fn air_probes(&self, at: [f32; 3], nearer_than: f32) -> Option<Sampled> {
        reach_sample_air_probes(&self.sampling, at, nearer_than).map(|found| Sampled::of(found, ReachLightingSource::AirProbes))
    }

    fn sampled(&self, scene: &LightingScene<'_>, subject: &Subject<'_>) -> Result<Sampled, Unlit> {
        let (level, flags) = (scene.level, &subject.flags);
        let center = subject.sphere.center;
        if flags.sky_lighting {
            return Ok(self.sky(level, subject.center()).unwrap_or(Sampled::BLACK));
        }
        if let Some(name) = subject.placement.and_then(|placement| placement.light_airprobe.as_deref()) {
            let named = match name {
                "all" => self.air_probes(center, f32::INFINITY),
                name => named_airprobe(level, subject.center(), name),
            };
            if let Some(light) = named {
                return Ok(light);
            }
        }
        if flags.air_probes_first
            && let Some(light) = self.air_probes(center, f32::INFINITY)
        {
            return Ok(light);
        }
        let found = first_light(scene.rules.order, |step| {
            Ok(match step {
                LightSourceStep::Stored => {
                    let bsps = scene.objects.get(subject.object).map_or(BspMask::EMPTY, |object| object.bsps);
                    subject.placement.and_then(|placement| stored_probe(level, placement, bsps))
                }
                LightSourceStep::Ray if scene.rules.ordinary_rays(flags.search_cardinal) => self.cast(scene, subject, &plan(scene, subject).rays(scene.rules))?,
                LightSourceStep::Sideways if flags.search_cardinal => {
                    self.cast(scene, subject, &sideways_rays(scene.rules, center, odst_sideways_stretch(subject.sphere.radius), 0.0))?
                }
                LightSourceStep::AirProbe => self.air_probes(center, f32::INFINITY),
                LightSourceStep::Sky => self.sky(level, subject.center()),
                LightSourceStep::Default => Some(Sampled::BLACK),
                LightSourceStep::Ray | LightSourceStep::Sideways | LightSourceStep::Cluster => None,
            })
        })?;
        Ok(found.unwrap_or(Sampled::BLACK))
    }

    /// A successful sample ends the ray batch (Sapien `0x14119A8BA` clears
    /// the loop's continuation flag). An air probe nearer than that hit
    /// replaces the sample (`0x14119B3AB`, `0x141199DC0`).
    fn cast(&self, scene: &LightingScene<'_>, subject: &Subject<'_>, rays: &[LightRay]) -> Result<Option<Sampled>, Unlit> {
        for ray in rays {
            if let Some((light, away)) = self.hit(scene, subject, ray)? {
                return Ok(Some(self.air_probes(subject.sphere.center, away).unwrap_or(light)));
            }
        }
        Ok(None)
    }

    /// The light where `ray` ends, and how far along it that is.
    fn hit(&self, scene: &LightingScene<'_>, subject: &Subject<'_>, ray: &LightRay) -> Result<Option<(Sampled, f32)>, Unlit> {
        let level = scene.level;
        let (start, along) = (ray.point(), ray.vector());
        let structure = || level.collision.test_vector(level.active, start, along, CollisionTestFlags::new(LEVEL_RAY)).map(|hit| hit.t);
        Ok(match scene.meets(subject, ray, structure)? {
            Met::Level => {
                let (outcome, sample) = reach_sample(level, &self.mappings, &self.sampling, start, along);
                let Some(sample) = sample else { return Ok(None) };
                let bounce = match outcome {
                    ReachSampleOutcome::Success if scene.rules.bounce => reach_bounce_light(&sample.terms, sample.surface_normal, sample.albedo),
                    // A BSP without a lightmap answers with its sky's light,
                    // which bounces off nothing.
                    ReachSampleOutcome::Success | ReachSampleOutcome::NoLightmapForBsp => None,
                    ReachSampleOutcome::NoHit | ReachSampleOutcome::HitButFailure | ReachSampleOutcome::NoLightmaps => return Ok(None),
                };
                let away = distance(ray.start, [sample.point.x, sample.point.y, sample.point.z]);
                Some((Sampled { bounce, ..Sampled::of((sample.terms, sample.analytical_light_index), ReachLightingSource::Ray) }, away))
            }
            Met::Dark => None,
            Met::Light { light, share, t } => {
                let ObjectLight::Reach(light) = light else { return Ok(None) };
                let mut terms = light.terms;
                if let Some(share) = share {
                    for color in [1, 3] {
                        for channel in &mut terms[color][..3] {
                            *channel *= share;
                        }
                    }
                }
                Some((Sampled { terms, index: light.analytical_light_index, source: ReachLightingSource::Ray, bounce: light.bounce }, t * length(ray.along)))
            }
        })
    }
}

impl GameLighting for ReachLighter {
    fn light(&self, scene: &LightingScene<'_>, object: ObjectIndex) -> Result<ObjectLight, Unlit> {
        let Some(subject) = scene.subject(object) else { return Ok(ObjectLight::None) };
        let Sampled { terms, index, source, bounce } = self.sampled(scene, &subject)?;
        // A sample whose mask is 0 has its light cleared.
        let analytical = if terms[0][3] > 0.0 { self.analytical_light(scene.level, index, subject.sphere.center) } else { None };
        Ok(ObjectLight::Reach(Arc::new(ReachObjectLight {
            terms,
            analytical_light_index: index,
            source,
            bounce,
            analytical,
            gel_sky: gel_sky(index, self.sampling.skies.len()),
            mountain: self.mountain_of(subject.kind),
        })))
    }

    /// The chocolate mountain goes by the drawn object's own kind.
    fn child(&self, scene: &LightingScene<'_>, object: ObjectIndex, root_light: &ObjectLight) -> ObjectLight {
        let (ObjectLight::Reach(light), Some(entry)) = (root_light, scene.objects.get(object)) else { return root_light.clone() };
        let mountain = self.mountain_of(entry.kind);
        if mountain == light.mountain {
            return root_light.clone();
        }
        ObjectLight::Reach(Arc::new(ReachObjectLight { mountain, source: ReachLightingSource::Parent, ..**light }))
    }

    /// The lightmap below the point, else the air probes, else the default
    /// sample (`effect_lightprobe_update_from_effect`, X `0x82ED2688`).
    fn point(&self, level: &Level, at: [f32; 3]) -> SurroundingLight {
        let start = plus(at, [0.0, 0.0, POINT_RAISE]);
        let (outcome, sample) = reach_sample(level, &self.mappings, &self.sampling, point_of(start), RealVector3d { i: 0.0, j: 0.0, k: -1.0 });
        let below = match outcome {
            ReachSampleOutcome::Success | ReachSampleOutcome::NoLightmapForBsp => sample.map(|sample| (sample.terms, sample.analytical_light_index, sample.albedo)),
            ReachSampleOutcome::NoHit | ReachSampleOutcome::HitButFailure | ReachSampleOutcome::NoLightmaps => None,
        };
        let found = below.or_else(|| reach_sample_air_probes(&self.sampling, start, f32::INFINITY).map(|(terms, index)| (terms, index, [0.0; 3])));
        let (light, diffuse) = match found {
            Some((terms, index, diffuse)) => {
                let (toward, color) = self.analytical_light(level, index, start).unwrap_or(([0.0, 0.0, 1.0], [0.0; 3]));
                (ProbeParticleLight::of_sample(&terms, toward, color), diffuse)
            }
            None => (probe_particle_light(), [0.0; 3]),
        };
        SurroundingLight { diffuse, ambient: light.ambient, probe: pack_probe_lighting(&light), intensity: Some(light.intensity()), color: None }
    }
}

/// What the rays of `subject` depend on. They start at its middle itself.
fn plan(scene: &LightingScene<'_>, subject: &Subject<'_>) -> RayPlan {
    RayPlan {
        kind: subject.kind,
        center: subject.sphere.center,
        radius: subject.sphere.radius,
        up: subject.up(),
        dead: subject.dead,
        flying: subject.flying,
        ceiling: scene.rules.ceiling_ray && subject.flags.always_on_ceiling,
        big_from_center: scene.level.scenario.settings.flags.big_vehicle_center_point,
        behind: 0.0,
    }
}

/// The nearest air probe of that name over every BSP.
fn named_airprobe(level: &Level, at: RealPoint3d, name: &str) -> Option<Sampled> {
    let probes = level.bsps.iter().filter_map(|bsp| bsp.lightmap.as_ref()).flat_map(|lightmap| lightmap.airprobes.iter());
    let lit = probes.filter(|probe| probe.name == name).filter_map(|probe| Some((probe.position.distance_to(at), reach_probe(probe.probe.as_ref()?)?)));
    lit.min_by(|a, b| a.0.total_cmp(&b.0)).map(|(_, found)| Sampled::of(found, ReachLightingSource::NamedAirProbe))
}

/// The probe that a lightmap of the object's BSPs stores for it, by its unique
/// id: scenery's, or the first of a machine's.
fn stored_probe(level: &Level, placement: &Placement, bsps: BspMask) -> Option<Sampled> {
    let mut lightmaps = level.bsps.iter().filter(|bsp| bsps.contains(bsp.index)).filter_map(|bsp| bsp.lightmap.as_ref());
    match placement.kind {
        ObjectType::Scenery => lightmaps.find_map(|lightmap| {
            let own = lightmap.scenery_probes.iter().find(|probe| probe.unique_id as u32 == placement.unique_id)?;
            Some(Sampled::of(reach_probe(own.probe.as_ref()?)?, ReachLightingSource::SceneryProbe))
        }),
        ObjectType::Machine => lightmaps.find_map(|lightmap| {
            let own = lightmap.machine_probes.iter().find(|probe| probe.unique_id as u32 == placement.unique_id)?;
            let (_, first) = own.positioned.first()?;
            Some(Sampled::of(reach_probe(first)?, ReachLightingSource::MachineProbe))
        }),
        _ => None,
    }
}

// ------------------------------------------------- the pass's lighting

/// What `setup_object_lighting_for_pass` (the 360's 0x826DD650) gives an
/// object's static lighting pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReachObjectLighting {
    pub dual_vmf: [[f32; 4]; 4],
    pub direction: [f32; 3],
    pub intensity: [f32; 3],
    /// `k_ps_bounce_light_direction` and `k_ps_bounce_light_intensity` as a
    /// draw sets them (`0x180292B0C`); `None` binds zero.
    pub bounce: Option<([f32; 4], [f32; 3])>,
    /// The scenario sky whose cloud gel this light reads (a sky light's
    /// `(u8)id % count`, `crate::render::lighting_interface_reach::gel_sky`); `None` reads
    /// no gel (white).
    pub gel_sky: Option<u8>,
}

impl ReachObjectLight {
    /// The light as a draw of its object sets it (haloreach.dll `0x180291FF8`,
    /// `0x180292B0C`), from a view of render exposure `render_exposure` that
    /// weather leaves `weather_sun_scale` of the sun (`dim_point_light`), at
    /// LOD distance `distance`: the pass's light ([`reach_pass_light`]), what
    /// the chocolate mountain makes of it ([`reach_mountain`]), the lobes'
    /// colors by its scale, and the bounce as `(direction, 1 / max(z, 0.001))`
    /// and its color by scale and weather.
    pub fn for_view(&self, distance: f32, weather_sun_scale: f32, render_exposure: f32) -> ReachObjectLighting {
        let light = reach_pass_light(&self.terms, self.analytical);
        let analytical = self.analytical.map_or([0.0; 3], |(_, color)| color);
        let ([x, y, z], bounce) = self.bounce.unwrap_or(([0.0, 0.0, 1.0], [0.0; 3]));
        let adjusted = reach_mountain(self.mountain, distance, render_exposure, light.dual_vmf, analytical, bounce);
        ReachObjectLighting {
            dual_vmf: reach_scaled_vmf(adjusted.dual_vmf, adjusted.scale),
            bounce: Some(([x, y, z, 1.0 / z.max(0.001)], scaled(adjusted.bounce, adjusted.scale * weather_sun_scale))),
            gel_sky: self.gel_sky,
            ..light
        }
    }

    /// One step toward `sampled` by `share`: the numbers straight, the
    /// directions by [`turn`]. `None` where the two are alike to a twentieth.
    pub(crate) fn toward(&self, sampled: &Self, share: f32) -> Option<Self> {
        let away = |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(a, b)| (a - b).abs()).sum() };
        // A light that only one of the two has comes from, or goes to, black.
        let black = |light: Option<([f32; 3], [f32; 3])>| light.map(|(direction, _)| (direction, [0.0; 3]));
        let lights = self.analytical.or(black(sampled.analytical)).zip(sampled.analytical.or(black(self.analytical)));
        let size: f32 = sampled.terms.iter().map(|row| row.iter().map(|term| term * term).sum::<f32>().sqrt()).sum();
        let apart: f32 = self.terms.iter().zip(&sampled.terms).map(|(a, b)| away(a, b)).sum();
        let lights_apart = lights.map_or(0.0, |((d0, c0), (d1, c1))| away(&d0, &d1) + away(&c0, &c1));
        if apart + lights_apart <= 0.05 * size.max(0.000_01) {
            return None;
        }
        let terms = std::array::from_fn(|row| {
            let (from, to) = (self.terms[row], sampled.terms[row]);
            let mut mixed: [f32; 4] = std::array::from_fn(|k| lerp(from[k], to[k], share));
            // Rows 0 and 2 are the lobes' directions.
            if row % 2 == 0 {
                let [x, y, z] = turn([from[0], from[1], from[2]], [to[0], to[1], to[2]], share);
                mixed = [x, y, z, mixed[3]];
            }
            mixed
        });
        let analytical = lights.map(|((d0, c0), (d1, c1))| (turn(d0, d1, share), std::array::from_fn(|k| lerp(c0[k], c1[k], share))));
        Some(Self { terms, analytical, ..*sampled })
    }
}

/// The default sample's light, its lobes and its light turned about the
/// vertical by `angle`: an object with no level around it, which no mountain
/// changes.
pub(crate) fn studio_light(angle: f32) -> ReachObjectLight {
    let mut terms = DEFAULT_DUAL_VMF;
    for lobe in [0, 2] {
        let [x, y, z] = turned([terms[lobe][0], terms[lobe][1], terms[lobe][2]], angle);
        terms[lobe][..3].copy_from_slice(&[x, y, z]);
    }
    ReachObjectLight {
        terms,
        analytical_light_index: 0,
        source: ReachLightingSource::Default,
        bounce: None,
        analytical: Some((turned(DEFAULT_LIGHT_DIRECTION, angle), DEFAULT_LIGHT_COLOR)),
        gel_sky: None,
        mountain: MountainData::REACH_NONE,
    }
}

/// `studio_light` as a pass reads it: the preview's own, for a light that
/// follows the camera.
pub fn reach_default_object_lighting(angle: f32) -> ReachObjectLighting {
    let light = studio_light(angle);
    reach_pass_light(&light.terms, light.analytical)
}

/// Turn a direction about the vertical.
fn turned(direction: [f32; 3], angle: f32) -> [f32; 3] {
    let (sin, cos) = angle.sin_cos();
    [
        cos * direction[0] - sin * direction[1],
        sin * direction[0] + cos * direction[1],
        direction[2],
    ]
}

/// `s_lightmap_sample::calculate_shadow_direction` of the default sample,
/// turned about the vertical by `angle`: away from the brightness-weighted
/// sum of the light and both lobes, taken before the light is folded in.
pub fn reach_shadow_direction_at(angle: f32) -> [f32; 3] {
    let brightness = |color: [f32; 3]| 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2];
    let lobe = |row: usize| {
        turned(
            [
                DEFAULT_DUAL_VMF[row][0],
                DEFAULT_DUAL_VMF[row][1],
                DEFAULT_DUAL_VMF[row][2],
            ],
            angle,
        )
    };
    let color = |row: usize| {
        [
            DEFAULT_DUAL_VMF[row][0],
            DEFAULT_DUAL_VMF[row][1],
            DEFAULT_DUAL_VMF[row][2],
        ]
    };
    let light = turned(DEFAULT_LIGHT_DIRECTION, angle);
    let (first, second) = (lobe(0), lobe(2));
    let weights = [
        DEFAULT_DUAL_VMF[0][3] * brightness(DEFAULT_LIGHT_COLOR),
        brightness(color(1)),
        brightness(color(3)),
    ];
    let sum: [f32; 3] = std::array::from_fn(|axis| {
        light[axis] * weights[0] + first[axis] * weights[1] + second[axis] * weights[2]
    });
    unit_or_unchanged(sum).map(|value| -value)
}

/// Which way, about the vertical, the default light comes from.
pub fn light_heading() -> f32 {
    DEFAULT_LIGHT_DIRECTION[1].atan2(DEFAULT_LIGHT_DIRECTION[0])
}

/// The light a Reach pass reads from a sample's terms and analytical light: the
/// analytical light blended toward the vMF lobes
/// ([`construct_analytical_light_from_dualvmf`]), its share
/// written in the second lobe's w (`terms[11]`) and the vMF's own mask full,
/// as [`reach_default_object_lighting`] hands them to the pass. A
/// light that names no analytical light blends toward black (the share is
/// then 0 unless the vMF is dark).
pub fn reach_pass_light(terms: &VmfTerms, analytical: Option<([f32; 3], [f32; 3])>) -> ReachObjectLighting {
    let (direction, color) = analytical.unwrap_or(([0.0, 0.0, 1.0], [0.0; 3]));
    let (share, direction, intensity) = construct_analytical_light_from_dualvmf(terms, direction, color);
    let mut dual_vmf = *terms;
    dual_vmf[0][3] = 1.0;
    dual_vmf[2][3] = share;
    ReachObjectLighting { dual_vmf, direction, intensity, bounce: None, gel_sky: None }
}

/// A level instance's analytical light as the structure path sets it
/// (`c_lighting_interface::set_lightmap_analytical_light_constants`, MCC
/// `0x14087DB80`, called from
/// `update_cluster_instance_stream_and_determine_lighting_attributes` with
/// scale 1): the record's light as it is, its color times the scale times
/// the view's weather sun scale (view `+0x114`, `1 − Σw(1 − s)/Σw` over the
/// weather settings: 1 with none, the preview's dry view), its direction the
/// light's own; NOT the object rule's blend toward the vMF lobes
/// ([`reach_pass_light`]). Index 0 (`light` `None`) binds the zero intensity
/// the game writes (`(0, 0, 0, 9876)`). The sky light's (0xFFBEEF00) cloud
/// gel terms only place the gel. `base`'s dual vMF is kept: these draws read
/// their lightmap's, not these constants. `weather_sun_scale` is the view's
/// `dim_point_light`; an omni uber light's "direction" is its position
/// (`convert_uber_light_to_analytical_light`).
pub fn level_analytical_light(base: &ReachObjectLighting, light: Option<([f32; 3], [f32; 3])>, weather_sun_scale: f32) -> ReachObjectLighting {
    match light {
        Some((direction, color)) => {
            ReachObjectLighting { dual_vmf: base.dual_vmf, direction, intensity: scaled(color, weather_sun_scale), bounce: None, gel_sky: None }
        }
        None => ReachObjectLighting { dual_vmf: base.dual_vmf, direction: base.direction, intensity: [0.0; 3], bounce: None, gel_sky: None },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::game_rules::GameRules;

    /// A sample with a bright lobe from above, a dim one from the side and a
    /// light of its own: the game's default one (MCC 0x14201E920), whatever
    /// the preview's becomes.
    const LOBES: VmfTerms = [
        [-0.045971, -0.25616, 0.965541, 1.0],
        [1.754306, 1.543852, 2.033247, 0.294311],
        [-0.174406, -0.984354, 0.025111, 1.0],
        [0.289907, 0.122187, 0.0, 0.996935],
    ];
    #[allow(clippy::approx_constant, reason = "a sampled direction, not 1/√2; the constant's bits differ")]
    const TOWARD: [f32; 3] = [-0.122788, -0.696364, 0.707107];
    const COLOR: [f32; 3] = [4.659558, 3.947189, 3.600812];

    fn sum(color: [f32; 3]) -> f32 {
        color[0] + color[1] + color[2]
    }

    fn close(a: [f32; 3], b: [f32; 3]) -> bool {
        a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-4)
    }

    /// An object's light with a lamp or sun of its own and a bounce.
    fn lit(mountain: MountainData) -> ReachObjectLight {
        ReachObjectLight {
            bounce: Some(([0.0, 0.0, -1.0], [0.5, 0.25, 0.125])),
            terms: LOBES,
            analytical: Some((TOWARD, COLOR)),
            mountain,
            ..studio_light(0.0)
        }
    }

    /// The bounce: `10 · albedo · max(0, n·d) · color / π` along `−n`; none
    /// for a black albedo (the control), zero for a lobe below the surface.
    #[test]
    fn the_bounce_follows_the_hit_albedo_and_dominant_lobe() {
        let mut terms = [[0.0; 4]; 4];
        terms[0] = [0.0, 0.0, 1.0, 1.0];
        terms[1] = [1.0, 2.0, 3.0, 0.5];
        let (dir, color) = reach_bounce_light(&terms, [0.0, 0.0, 1.0], [0.5, 0.5, 0.25]).expect("a lit albedo bounces");
        assert_eq!(dir, [-0.0, -0.0, -1.0]);
        let k = 10.0 / std::f32::consts::PI;
        assert!((color[0] - 0.5 * k).abs() < 1e-5 && (color[1] - 1.0 * k).abs() < 1e-5 && (color[2] - 0.75 * k).abs() < 1e-5, "{color:?}");
        assert_eq!(reach_bounce_light(&terms, [0.0, 0.0, 1.0], [0.0; 3]), None, "control: black albedo");
        let (_, below) = reach_bounce_light(&terms, [0.0, 0.0, -1.0], [1.0; 3]).unwrap();
        assert_eq!(below, [0.0; 3], "the lobe behind the surface gives none");
    }

    #[test]
    fn the_ray_table_follows_the_object_kind() {
        let rules = GameRules::of(Some(GameId::HaloReach)).objects.lighting;
        let plan = |kind, radius| RayPlan {
            kind,
            center: [0.0; 3],
            radius,
            up: [0.0, 0.0, 1.0],
            dead: false,
            flying: false,
            ceiling: false,
            big_from_center: false,
            behind: 0.0,
        };
        // Scenery: three rays, the last down the world 10R from up · r.
        let rays = plan(ObjectType::Scenery, 1.0).rays(&rules);
        assert_eq!(rays.len(), 3);
        assert_eq!(rays[0].start, [0.0; 3], "from the middle itself");
        assert_eq!(rays[2], LightRay { start: [0.0, 0.0, 1.0], along: [0.0, 0.0, -10.0] });
        // A crate: one ray; R = max(r, 0.4) with r at least 0.05.
        assert_eq!(plan(ObjectType::Crate, 0.0).rays(&rules), [LightRay { start: [0.0, 0.0, 0.05], along: [0.0, 0.0, -4.0] }]);
        // A big vehicle starts at 0.1r only under the scenario's flag.
        let big = RayPlan { big_from_center: true, ..plan(ObjectType::Vehicle, 3.0) }.rays(&rules);
        assert!((big[0].start[2] - 0.3).abs() < 1e-6);
        assert_eq!(plan(ObjectType::Vehicle, 3.0).rays(&rules)[0].start[2], 3.0, "control: without the flag");
        // Ceiling objects cast one ray up; flying ones down and up 2R.
        let ceiling = RayPlan { ceiling: true, ..plan(ObjectType::Scenery, 1.0) }.rays(&rules);
        assert_eq!(ceiling, [LightRay { start: [0.0, 0.0, -0.1], along: [0.0, 0.0, 3.0] }]);
        assert_eq!(RayPlan { flying: true, ..plan(ObjectType::Vehicle, 1.0) }.rays(&rules).len(), 2);
        // The sideways ones grow with the object and start at its middle.
        let sideways = sideways_rays(&rules, [0.0; 3], odst_sideways_stretch(2.0), 0.0);
        assert_eq!((sideways.len(), sideways[4].start, sideways[4].along), (9, [0.0; 3], [0.0, 0.0, -80.0]));
    }

    #[test]
    fn the_default_light_takes_most_of_the_vmf_and_turns_toward_its_lobes() {
        let lighting = reach_pass_light(&LOBES, Some((TOWARD, COLOR)));
        assert!((lighting.dual_vmf[2][3] - 0.680047).abs() < 1e-5, "{}", lighting.dual_vmf[2][3]);
        assert_eq!(lighting.dual_vmf[0][3], 1.0);
        assert!(close(lighting.direction, [-0.104348, -0.590215, 0.800473]), "{:?}", lighting.direction);
        assert!(close(lighting.intensity, [3.696396, 3.145597, 3.052588]), "{:?}", lighting.intensity);
        assert!(!close(lighting.direction, TOWARD), "the lobes move it");
    }

    #[test]
    fn the_default_shadow_falls_down_and_turns_with_the_light() {
        let direction = reach_shadow_direction_at(0.0);
        assert!(direction[2] < 0.0 && (length(direction) - 1.0).abs() < 1e-5, "{direction:?}");
        assert!(!close(reach_shadow_direction_at(1.0), direction), "it turns with the light");
        assert!((reach_shadow_direction_at(1.0)[2] - direction[2]).abs() < 1e-5, "about the vertical");
    }

    #[test]
    fn a_light_brighter_than_the_mask_allows_takes_only_the_mask() {
        let mut vmf = LOBES;
        vmf[0][3] = 0.25;
        let (share, _, _) = construct_analytical_light_from_dualvmf(&vmf, TOWARD, COLOR);
        assert_eq!(share, 0.25);
        let (share, direction, color) = construct_analytical_light_from_dualvmf(&LOBES, [0.0, 0.0, 1.0], [0.0; 3]);
        assert_eq!(share, 0.0, "no light, none of the share");
        let [first, second] = [1, 3].map(|row: usize| sum([LOBES[row][0], LOBES[row][1], LOBES[row][2]]));
        assert!(close(color, std::array::from_fn(|at| (LOBES[1][at] * first + LOBES[3][at] * second) / (first + second))));
        assert!(direction[2] > 0.0);
    }

    #[test]
    fn turning_moves_the_lobes_and_the_light_together_and_keeps_the_sky() {
        let still = reach_default_object_lighting(0.0);
        let turned = reach_default_object_lighting(std::f32::consts::FRAC_PI_2);
        assert!((still.direction[2] - turned.direction[2]).abs() < 1e-5);
        assert!(close(turned.direction, [-still.direction[1], still.direction[0], still.direction[2]]), "{:?}", turned.direction);
        assert!(close(turned.intensity, still.intensity));
        assert_eq!(turned.dual_vmf[1], still.dual_vmf[1]);
    }

    /// The numbers this sample works out to by hand.
    #[test]
    fn a_lit_particle_takes_the_samples_bright_dark_and_ambient() {
        let light = ProbeParticleLight::of_sample(&LOBES, TOWARD, COLOR);
        assert!(close(light.direction, TOWARD), "{:?}", light.direction);
        assert!(close(light.bright, [1.739811, 1.439954, 1.336653]), "{:?}", light.bright);
        assert!(close(light.dark, [0.486346, 0.385685, 0.456724]), "{:?}", light.dark);
        assert!(close(light.ambient, [1.066938, 0.893373, 0.896688]), "{:?}", light.ambient);
        // e = 23/255: red, over one, holds at one under it, and the rest come
        // back as they were.
        let tint = light.lightmap_tint();
        assert!(close(tint, [1.064515, 0.893373, 0.896688]), "{tint:?}");
        let objects = reach_pass_light(&LOBES, Some((TOWARD, COLOR))).direction;
        assert!(!close(light.direction, objects), "the light as sampled, not as objects get it");
    }

    /// A lightmapped level instance takes its record's light as
    /// `set_lightmap_analytical_light_constants` sets it (the light's own
    /// direction, its color × 1), and index 0 binds zero intensity. Control:
    /// the object rule (`reach_pass_light`) blends the same sun toward the
    /// sky's vMF lobe, so its direction and color differ.
    #[test]
    fn level_instances_take_their_records_analytical_light() {
        let terms: VmfTerms = [[0.0, 0.0, 1.0, 1.0], [1.2, 1.6, 1.9, 1.0], [0.0, 0.0, 1.0, 0.0], [0.1, 0.1, 0.1, 0.0]];
        let sun = ([0.47768, -0.56928, 0.66913], [3.0, 2.8235, 2.5294]);
        let sky = reach_pass_light(&terms, Some(sun));
        let lit = level_analytical_light(&sky, Some(sun), 1.0);
        assert_eq!((lit.direction, lit.intensity), sun, "the light as it is");
        assert_eq!(lit.dual_vmf, sky.dual_vmf);
        assert_eq!(level_analytical_light(&sky, Some(sun), 0.5).intensity, sun.1.map(|c| c * 0.5), "the weather's sun scale");
        let none = level_analytical_light(&sky, None, 1.0);
        assert_eq!(none.intensity, [0.0; 3], "index 0: no analytical light");
        assert!(sky.direction != sun.0 && sky.intensity != sun.1, "control: the object rule blends toward the lobe: {sky:?}");
    }

    /// The pass light keeps the terms' lobes, fills the mask, and writes the
    /// analytical share in the second lobe's w; a bright sun takes a larger
    /// share than none (the control: with no analytical light the share is
    /// 0 and the light is the vMF's own mean).
    #[test]
    fn the_pass_light_blends_the_sun_toward_the_lobes() {
        let terms: VmfTerms = [[0.0, 0.0, 1.0, 0.5], [0.2, 0.2, 0.2, 1.0], [0.0, 1.0, 0.0, 0.0], [0.1, 0.1, 0.1, 0.0]];
        let sun = reach_pass_light(&terms, Some(([1.0, 0.0, 0.0], [4.0, 4.0, 4.0])));
        assert_eq!(sun.dual_vmf[1], terms[1]);
        assert_eq!(sun.dual_vmf[0][3], 1.0);
        assert!(sun.dual_vmf[2][3] > 0.0 && sun.dual_vmf[2][3] <= 0.5, "the share, at most the mask");
        let none = reach_pass_light(&terms, None);
        assert_eq!(none.dual_vmf[2][3], 0.0);
        assert!(sun.direction[0] > none.direction[0], "the sun pulls the light toward +x");
    }

    /// A view's exposure and weather reach the light: a mountain's least
    /// luminance brightens the lobes in a dark view and not in a bright one,
    /// the weather dims the bounce alone, and the light of an object opened
    /// alone is the pass's own.
    #[test]
    fn a_view_adjusts_the_light_of_its_objects() {
        let plain = lit(MountainData { bounce_to_ambient: 0.0, ..MountainData::REACH_NONE }).for_view(5.0, 1.0, 1.0);
        let pass = reach_pass_light(&LOBES, Some((TOWARD, COLOR)));
        assert_eq!((plain.dual_vmf, plain.direction, plain.intensity), (pass.dual_vmf, pass.direction, pass.intensity));
        assert_eq!(plain.bounce, Some(([0.0, 0.0, -1.0, 1.0 / 0.001], [0.5, 0.25, 0.125])));

        let brightened = lit(MountainData { min_luminance: 2.0, ..MountainData::REACH_NONE });
        let scale = |exposure: f32| brightened.for_view(5.0, 1.0, exposure).dual_vmf[1][0] / LOBES[1][0];
        assert!(scale(0.1) > scale(0.2) && scale(0.2) > 1.0, "{} {}", scale(0.1), scale(0.2));
        assert_eq!(scale(1000.0), 1.0, "control: a bright view needs none");

        let rain = lit(MountainData::REACH_NONE).for_view(5.0, 0.5, 1.0);
        let dry = lit(MountainData::REACH_NONE).for_view(5.0, 1.0, 1.0);
        assert_eq!(rain.bounce.map(|(_, color)| color), dry.bounce.map(|(_, color)| color.map(|c| c * 0.5)));
        assert_eq!(rain.intensity, dry.intensity);

        let alone = studio_light(0.7).for_view(5.0, 1.0, 1.0);
        let shown = reach_default_object_lighting(0.7);
        assert_eq!((alone.dual_vmf, alone.direction, alone.intensity), (shown.dual_vmf, shown.direction, shown.intensity));
    }

    /// The light walks to its sample and then stands still; what counts in
    /// whole pieces is the sample's from the first step.
    #[test]
    fn a_reach_light_reaches_its_sample() {
        let sampled = ReachObjectLight { analytical_light_index: 7, source: ReachLightingSource::Ray, ..lit(MountainData::REACH_NONE) };
        let mut shown = ReachObjectLight { terms: [[0.0, 0.0, 1.0, 0.0], [0.1; 4], [0.0, 0.0, 1.0, 0.0], [0.1; 4]], analytical: None, ..studio_light(0.0) };
        let mut steps = 0;
        while let Some(next) = shown.toward(&sampled, 0.5) {
            assert_eq!((next.analytical_light_index, next.source), (7, ReachLightingSource::Ray));
            shown = next;
            steps += 1;
            assert!(steps < 200, "it never arrives");
        }
        assert!(steps > 2, "{steps}");
        assert!((shown.terms[1][0] - LOBES[1][0]).abs() < 0.3, "{:?}", shown.terms);
        assert!(shown.analytical.is_some_and(|(_, color)| (color[0] - COLOR[0]).abs() < 0.3));
        assert!(sampled.toward(&sampled, 0.5).is_none());
    }

    /// forge_halo: an object lit by a ray onto the lightmapped structure
    /// carries a bounce from the surface it hit (`c_geometry_sampler::sample`,
    /// Sapien `0x14052A320`): along the surface's −normal as the test
    /// interpolates it, not normalized, which for the ground
    /// most of them stand on points down. Objects lit by anything else carry
    /// none (the control).
    #[test]
    fn reach_ray_lit_objects_carry_a_bounce() {
        use crate::animations::clip_poses::ObjectClips;
        use crate::objects::object_states::ObjectStates;
        use crate::scenario::scenario_zone_state::{LevelInputs, LoadedLevel};
        let scenario = r"levels\multi\forge_halo\forge_halo";
        let Some(kit) = crate::tag_files::test_kits::kit(GameId::HaloReach) else { return };
        let tags = kit.tags();
        if !tags.exists(("scenario", scenario)) {
            eprintln!("skipping: the Reach kit has no {scenario}");
            return;
        }
        let inputs = LevelInputs { scenario, selection: None, creation: Default::default(), previous: None, threads: 4 };
        let loaded = LoadedLevel::load(&tags, &inputs).unwrap_or_else(|error| panic!("{scenario}: {error}"));
        let mut states = ObjectStates::new(Arc::clone(&loaded.objects), &ObjectClips::new(&tags));
        loaded.lighter.light_all(&mut states);
        let (mut lit, mut down, mut others) = (0, 0, 0);
        for (index, _) in loaded.objects.iter() {
            let ObjectLight::Reach(light) = &states.row(index).light else { continue };
            match (light.source, light.bounce) {
                (ReachLightingSource::Ray, Some((direction, color))) if color.iter().any(|&c| c > 0.0) => {
                    lit += 1;
                    // The hit triangle's vertex normals interpolated and left
                    // unnormalized (Ares `geometry_sampling.cpp:1076`, haloreach.dll
                    // 0x18020C3B8): a blend of unit vectors, no longer than 1.
                    let reach = length(direction);
                    assert!(reach > 0.0 && reach <= 1.0 + 1e-3, "a surface normal: {direction:?}");
                    down += usize::from(direction[2] < 0.0);
                }
                (ReachLightingSource::Ray, _) => {}
                (source, bounce) => {
                    others += 1;
                    assert_eq!(bounce, None, "control: {source:?} carries no bounce");
                }
            }
        }
        eprintln!("forge_halo: {lit} ray-lit objects with a lit bounce, {down} of them from below; {others} others");
        assert!(lit > 0, "some ray-lit object bounces");
        assert!(down * 2 > lit, "most bounce off the ground: {down} of {lit}");
    }
}
