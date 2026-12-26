//! Particle systems as their effect's tag holds them, after the load's own step:
//! what they draw, how they emit, what their particles start and when a view
//! sees them.

use std::sync::Arc;

use blam_tags::TagStruct;
use blam_tags::game::GameId;
use blam_tags::math::real_math::distance;
use blam_tags_definitions::runtime::TagReference;

use crate::effects::effects::times::ONE_TICK;
use crate::effects::particles::emitter::{Emitter, EmitterScales, ParticleTrigger, particle_radius};
use crate::effects::particles::look::ParticleLook;
use crate::effects::particles::property::LodScaling;
use crate::effects::particles::rules::{POSTPROCESS_EPSILON, ParticleRules, any_flag};
use crate::effects::particles::sim::SystemSeeding;
use crate::effects::particles_halo2::read_h2_system_parts;
use crate::effects::sort_bias::SortBias;
use crate::effects::trail_world::TrailDefinition;
use crate::render::render_view::View;
use crate::effects::effect_world::PartLocation;
use crate::tag_files::Tags;

/// A `particle system` of an effect's event, or one of Halo 2's `attached
/// particle systems`, as `c_particle_system_definition::postprocess` leaves it.
/// It knows no place, no owner and no seed.
#[derive(Debug, Clone)]
pub struct ParticleSystemDefinition {
    pub look: Arc<ParticleLook>,
    pub emitters: Vec<Arc<Emitter>>,
    /// What its particles start, and when.
    pub children: Vec<(ParticleTrigger, Arc<ParticleSystemDefinition>)>,
    /// The contrails that follow its particles.
    pub carried: Vec<Arc<TrailDefinition>>,
    /// `coordinate system`: particles left where they were made.
    pub world: bool,
    pub sort: SortBias,
    /// Reach's classification inputs, even with its low-resolution render
    /// targets disabled. A marked emitter is still queued in a sort bucket.
    pub reach_resolution: Option<ReachParticleResolution>,
    /// The near fade: one over its range, and where it starts
    /// (`Self::near_fade`).
    pub near_range: f32,
    pub near_cutoff: f32,
    /// `camera offset` (Halo 4 and Halo 2 Anniversary): how far each particle
    /// is drawn from its place, away from the camera; negative is toward it
    /// (`particle.fxh`, `ProcessVertexAndState`).
    pub camera_offset: f32,
    /// `far fade range` and `far fade cutoff` (`far_fade`).
    pub far_fade: [f32; 2],
    /// In, out, feather in, feather out; none where its level of detail is 1
    /// wherever the camera is.
    pub lod: Option<[f32; 4]>,
    /// How it takes the throttle's distance scale.
    pub lod_scaling: LodScaling,
    /// How its random seeds are drawn.
    pub seeding: SystemSeeding,
    /// What it does off the screen.
    pub offscreen: Offscreen,
    /// `expensive visibility`: drawn wherever the view sees it, not by its
    /// cluster (Halo 2, [`Self::walk_location`]).
    pub expensive_visibility: bool,
    /// Its particles drawn newest first ([`ParticleRules::draws_newest_first`]
    /// without `render in spawn order`).
    pub newest_first: bool,
    pub die_with_effect: bool,
    /// Started by `effect_new_weather` ([`Self::weather`]).
    pub weather: bool,
    /// A weather system's tile (`c_particle_emitter_gpu::frame_advance`:
    /// a camera-attached system's particles wrap into the box
    /// `effect_setup_tiling_constants` lays from its `LOD in distance` to
    /// its `LOD out distance`), the two distances as baked.
    pub tile: Option<[f32; 2]>,
    /// `gpu occlusion (weather only)`: a weather system's particles hide
    /// under the geometry seen from above (`c_particle_emitter_gpu::
    /// frame_advance`'s `collision`).
    pub gpu_occlusion: bool,
    /// Its game's rules.
    pub(crate) rules: &'static ParticleRules,
    /// `don't render system`: it still runs, for what its particles start.
    pub(crate) hidden: bool,
    /// Halo 4's `use world orientation` (flag bit 15, 0x140A5D77E): it stands at
    /// its marker along the world's axes.
    pub(crate) world_axes: bool,
    /// When it runs, for one a particle starts.
    pub(crate) play: ChildPlay,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReachParticleResolution {
    pub multiplier: f32,
    pub overdraw: f32,
}

impl ReachParticleResolution {
    /// Reach Sapien 0x140968160: the reference is 1.3613569 radians (78°),
    /// already divided out of `observer_scale`. The distance is radial, not
    /// the signed depth used by the transparent sorter.
    pub fn bucketed(self, center: [f32; 3], view: &View) -> bool {
        if self.overdraw <= 0.0 || view.observer_scale <= 0.0 {
            return false;
        }
        let scale = view.observer_scale.recip();
        scale * scale * self.overdraw / distance(center, view.position) > self.multiplier
    }
}

/// When a system that a particle starts runs, in seconds since. Its effect plays
/// through once.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ChildPlay {
    /// Where its event begins, and how long that lasts.
    begins: f32,
    duration: f32,
    /// Where the effect is through.
    pub over: f32,
}

impl ChildPlay {
    /// One that the particle times (Halo 2's `attached particle systems`).
    pub const LASTING: Self = Self { begins: 0.0, duration: f32::MAX, over: f32::MAX };

    /// Of each event of `effect`, each bound's middle where the tag gives two:
    /// what a particle starts takes no rolls.
    fn of_events(effect: TagStruct<'_>, events: &[TagStruct<'_>]) -> Vec<Self> {
        let lengths: Vec<[f32; 2]> = events
            .iter()
            .map(|event| {
                let middle = |name: &str| {
                    let [lower, upper] = event.bounds(name);
                    (lower + upper) * 0.5
                };
                // The load baked one that can be 0 where the game does (Halo 2,
                // Halo 4); Halo 3's and ODST's pass in no time
                // (`EffectRules::bakes_event_durations`), and `age` sees one
                // that came and went within the step.
                [middle("delay bounds"), middle("duration bounds").max(0.0)]
            })
            .collect();
        let whole = lengths.iter().map(|[delay, duration]| delay + duration);
        if any_flag(effect, "flags", &["run events in parallel"]) {
            let over = whole.fold(0.0, f32::max);
            return lengths.iter().map(|&[begins, duration]| Self { begins, duration, over }).collect();
        }
        let over = whole.sum();
        let mut before = 0.0;
        lengths
            .iter()
            .map(|&[delay, duration]| {
                let begins = before + delay;
                before = begins + duration;
                Self { begins, duration, over }
            })
            .collect()
    }

    /// The event's age `since` its start, 0 to 1, or none while it does not run.
    /// One that came and went within the step of `dt` is seen half a tick in: a
    /// step can be longer than an event.
    pub fn age(&self, since: f32, dt: f32) -> Option<f32> {
        let inside = if (self.begins..self.begins + self.duration).contains(&since) {
            since - self.begins
        } else if since - dt < self.begins && self.begins <= since {
            ONE_TICK * 0.5
        } else {
            return None;
        };
        // An event of a tick is seen at 0.
        Some(if self.duration <= ONE_TICK { 0.0 } else { (inside / self.duration).min(1.0) })
    }
}

/// A system's off-screen flags, as `c_particle_location::pulse` and
/// `c_particle_emitter::frame_advance` read them (Ares
/// `particle_location.cpp:373`, `particle_emitter.cpp:313`; Halo 4 X
/// 0x82A95EF0).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Offscreen {
    /// `particles continue as usual when offscreen` (bit 1): it pulses off
    /// the screen. In Halo 2, `cinematics`: its particles stay off the screen,
    /// which others lose after a frame (0x7F04B0, 0x7EE770).
    pub continues: bool,
    /// `particles freeze when offscreen` (bit 0): off the screen it neither
    /// advances nor releases.
    pub freezes: bool,
    /// Halo 4's `continue when offscreen ignores .performance_throttles
    /// tag` (bit 22): a throttle's `disable particles continue offscreen`
    /// leaves it continuing.
    pub ignores_throttles: bool,
    /// `lod same in splitscreen` (bit 3): its LOD distance is not scaled by
    /// `x_distance_lod_scale` (`c_particle_system_definition::
    /// calc_lod_amount`, Ares `particle_system_definitions.cpp:480`).
    /// Halo 3 and ODST MCC do not read it (respectively [`LodScaling::Band`]
    /// and [`LodScaling::ScaledDistance`]).
    pub lod_unscaled: bool,
    /// Whether the pulse rule of Halo 3 on releases its particles at all (false
    /// for Halo 2's systems, which it never reaches).
    pub releases: bool,
}

impl Offscreen {
    /// Whether it pulses off the screen under the level's throttle
    /// (`none_offscreen`: its `disable particles continue offscreen`; Halo 4
    /// 0x1409C1250).
    pub(crate) fn goes_on(self, none_offscreen: bool) -> bool {
        self.continues && (self.ignores_throttles || !none_offscreen)
    }
}

/// A system's `lod always 1.0`, and what older layouts label it.
const LOD_ALWAYS_ONE: [&str; 3] = ["lod always 1.0", "ignore lod (render always)", "lod always 1"];

/// A system's `particles freeze when offscreen` (bit 0).
const FREEZE_WHEN_OFFSCREEN: &str = "particles freeze when offscreen";

/// A system's `particles die when effect ends`, and its older label.
const DIE_WITH_EFFECT: [&str; 2] = ["particles die when effect ends", "die when orphaned"];

/// An event's `particles die when effect ends`, and its other label.
const EVENT_DIE_WITH_EFFECT: [&str; 2] = ["particles die when effect ends", "particles die when event ends"];

impl Offscreen {
    fn read(system: TagStruct<'_>, rules: &ParticleRules) -> Self {
        let flagged = |option: &str| any_flag(system, "flags", &[option]);
        Self {
            // Halo 2 tests bit 1 of its own flags.
            continues: flagged(if rules.halo2_layout { "cinematics" } else { "particles continue as usual when offscreen" }),
            freezes: !rules.halo2_layout && flagged(FREEZE_WHEN_OFFSCREEN),
            ignores_throttles: rules.halo2_layout || flagged("continue when offscreen ignores .performance_throttles tag"),
            lod_unscaled: rules.halo2_layout || flagged("lod same in splitscreen"),
            releases: !rules.halo2_layout,
        }
    }
}

/// A system's `far fade range` and `far fade cutoff` as Halo 4's
/// `c_particle_system_definition::postprocess_block_proc` (X 0x83825B20; MCC
/// Sapien 0x140A53360, Halo 2 Anniversary's 0x140A51C40)
/// leaves them for `SetMaterialRenderState`'s
/// `vsRenderState.fade.farRange_farCutoff`: the range at least 1e-4, a
/// cutoff under 1e-4 taken as 10000 (no fade).
fn far_fade(range: f32, cutoff: f32) -> [f32; 2] {
    #[allow(clippy::excessive_precision, reason = "the float as the engine binary stores it")]
    const EPSILON: f32 = 0.000_099_999_997;
    [range.max(EPSILON), if cutoff < EPSILON { 10_000.0 } else { cutoff }]
}

/// What a postprocess leaves of a size scale: under 1e-4 is taken as 1
/// (`c_particle_system_definition::postprocess_block_proc` of a system's `size
/// scale`, Halo 4's `effect_postprocess` of an effect's `global size scale`).
fn size_scale(holder: TagStruct<'_>, field: &str) -> f32 {
    let scale = holder.real_or(field, 1.0);
    if scale < POSTPROCESS_EPSILON { 1.0 } else { scale }
}

/// Whether a system or a part that a particle's effect holds is made: in the
/// open air, in third person, with violence. A particle knows nothing of water,
/// and the load deleted what is `disabled for debugging` where its game does.
fn is_made(element: TagStruct<'_>, environment: &str, violence: &str) -> bool {
    matches!(&*element.option(environment), "" | "any environment" | "air only")
        && element.option(violence) != "nonviolent mode only"
        && element.option("camera mode") != "only in first person"
        && !any_flag(element, "flags", &["disabled for debugging"])
}

impl ParticleSystemDefinition {
    /// `system` of an effect's `event`. `effect_size`: the effect's finished
    /// `global size scale`, 1 before Halo 4 (`effect_datum::GetSizeScale`, X
    /// 0x82F119F0; its creation scale is 1 for every effect of a level or a
    /// preview). None without a particle or an emitter that reads.
    pub(crate) fn read(system: TagStruct<'_>, event: TagStruct<'_>, effect_size: f32, tags: &Tags) -> Option<Self> {
        let deepest = tags.rules().effects.deepest;
        Self::read_at(tags, system, Some(event), effect_size, ChildPlay::LASTING, deepest)
    }

    /// `deeper`: how many effects may still start one inside another.
    fn read_at(tags: &Tags, system: TagStruct<'_>, event: Option<TagStruct<'_>>, effect_size: f32, play: ChildPlay, deeper: u8) -> Option<Self> {
        let rules = tags.rules().particles;
        let (look, emitters) = if rules.halo2_layout {
            read_h2_system_parts(tags, system)?
        } else {
            let look = tags.noted(tags.runtime::<ParticleLook>(system.reference("particle")?, &()))?;
            // `c_particle_system::GetSizeScale` (X 0x834ED3A8).
            let scales = EmitterScales {
                effect: effect_size,
                system: size_scale(system, "size scale") * effect_size,
                particle: particle_radius(&look),
            };
            let emitters = system.elements("emitters");
            let emitters: Vec<_> =
                emitters.into_iter().filter_map(|emitter| Emitter::read(tags, rules, (system, emitter), &look, scales)).map(Arc::new).collect();
            (look, emitters)
        };
        if emitters.is_empty() {
            return None;
        }
        let (children, carried) = Self::started_by(tags, &look, deeper);
        let flagged = |options: &[&str]| any_flag(system, "flags", options);
        let lod = (rules.halo2_layout || !flagged(&LOD_ALWAYS_ONE)).then(|| {
            let raw = ["LOD in distance", "LOD out distance", "LOD feather in delta", "LOD feather out delta"].map(|field| system.real(field));
            let any_camera = system.option("camera mode") == "independent of camera mode";
            // Each emitter's rate by the game's own end of its range
            // (`LodRate`).
            let rate = rules.lod_defaults.rate;
            rules.lod_defaults.baked(raw, any_camera, emitters.iter().map(|emitter| rate.of(&emitter.rate)))
        });
        let near_range = system.real("near fade range");
        Some(Self {
            children,
            carried,
            world: system.option("coordinate system") == "world",
            sort: SortBias::steps(i32::try_from(system.int("sort bias")).unwrap_or(0)),
            reach_resolution: (tags.game() == Some(GameId::HaloReach) && flagged(&["dynamic particle resolution"])).then(|| ReachParticleResolution {
                multiplier: system.real("dynamic resolution multiplier"),
                overdraw: system.real("runtime overdraw"),
            }),
            // Reach's postprocess takes it of `max(range, ε)`, so a range of
            // nothing fades over a hair.
            near_range: if rules.later_look { near_range.max(POSTPROCESS_EPSILON) } else { near_range }.recip(),
            near_cutoff: system.real(if flagged(&["override near fade (use with caution)"]) { "near fade override" } else { "near fade cutoff" }),
            camera_offset: system.real("camera offset"),
            far_fade: far_fade(system.real("far fade range"), system.real("far fade cutoff")),
            lod,
            lod_scaling: rules.lod_scaling,
            seeding: if rules.system_streams {
                SystemSeeding::Stream { synchronized: flagged(&["use synchronized random seed"]) }
            } else {
                SystemSeeding::Indexed
            },
            offscreen: Offscreen::read(system, rules),
            expensive_visibility: flagged(&["expensive visibility"]),
            newest_first: rules.draws_newest_first && !flagged(&["render in spawn order"]),
            die_with_effect: flagged(&DIE_WITH_EFFECT)
                || rules.orphan_flags && (flagged(&[FREEZE_WHEN_OFFSCREEN]) || event.is_some_and(|event| any_flag(event, "flags", &EVENT_DIE_WITH_EFFECT))),
            weather: false,
            tile: None,
            gpu_occlusion: flagged(&["gpu occlusion (weather only)"]),
            rules,
            hidden: flagged(&["don't render system"]),
            world_axes: flagged(&["use world orientation"]),
            play,
            look,
            emitters,
        })
    }

    /// The systems and the contrails that `look`'s particles start. The effects
    /// are read as tags: an effect's form holds none of another effect.
    #[allow(clippy::type_complexity, reason = "the two lists of a definition")]
    fn started_by(tags: &Tags, look: &ParticleLook, deeper: u8) -> (Vec<(ParticleTrigger, Arc<Self>)>, Vec<Arc<TrailDefinition>>) {
        let (mut children, mut carried) = (Vec::new(), Vec::new());
        let Some(deeper) = deeper.checked_sub(1) else { return (children, carried) };
        // Reach works out where such an effect would start and hands it to a
        // function that does nothing (Sapien 0x140929CF0, 0x1405C1420).
        if tags.rules().effects.particles_run_effects {
            for (trigger, effect) in &look.attachments {
                Self::started_by_effect(tags, (*trigger, effect), deeper, &mut children, &mut carried);
            }
        }
        if let Some(particle) = look.carried_systems.as_ref().and_then(|particle| tags.noted(tags.tag(particle))) {
            for system in particle.root().elements("attached particle systems") {
                if is_made(system, "environment", "disposition")
                    && let Some(child) = Self::read_at(tags, system, None, 1.0, ChildPlay::LASTING, deeper)
                {
                    children.push((ParticleTrigger::Carried, Arc::new(child)));
                }
            }
        }
        (children, carried)
    }

    fn started_by_effect(
        tags: &Tags,
        (trigger, effect): (ParticleTrigger, &TagReference),
        deeper: u8,
        children: &mut Vec<(ParticleTrigger, Arc<Self>)>,
        carried: &mut Vec<Arc<TrailDefinition>>,
    ) {
        let Some(effect) = tags.noted(tags.tag(effect)) else { return };
        let root = effect.root();
        let events = root.elements("events");
        let effect_size = size_scale(root, "global size scale");
        for (event, play) in events.iter().zip(ChildPlay::of_events(root, &events)) {
            for system in event.elements("particle systems") {
                if is_made(system, "environment", "disposition")
                    && let Some(child) = Self::read_at(tags, system, Some(*event), effect_size, play, deeper)
                {
                    children.push((trigger, Arc::new(child)));
                }
            }
            // A contrail follows a particle from its birth on.
            if trigger != ParticleTrigger::Birth {
                continue;
            }
            for part in event.elements("parts") {
                let Some(contrail) = part.reference("type").filter(|kind| kind.group == u32::from_be_bytes(*b"cntl")) else { continue };
                if is_made(part, "create in", "violence mode") {
                    carried.extend(tags.noted(tags.runtime::<TrailDefinition>(contrail, &())));
                }
            }
        }
    }

    /// `definition` and everything that its particles, and theirs, start.
    pub fn with_children(definition: &Arc<Self>) -> Vec<&Arc<Self>> {
        let mut all = vec![definition];
        let mut at = 0;
        while let Some(next) = all.get(at).copied() {
            all.extend(next.children.iter().map(|(_, child)| child));
            at += 1;
        }
        all
    }

    /// Where a view's portals test a part of it that stands at `location`.
    /// Nothing for an `expensive visibility` system: Halo 2's Sapien
    /// (0x786680) tests its sphere against the whole view (0x7F07D0), not
    /// against its cluster's region (0x6737D0, 0x790190). One outside the map
    /// is passed over either way (0x786D30).
    pub fn walk_location(&self, location: PartLocation) -> PartLocation {
        if self.expensive_visibility && location != PartLocation::Outside { PartLocation::Unknown } else { location }
    }

    /// A weather effect's system (`effect_new_weather` sets
    /// `_system_is_weather_bit`): its level of detail is its cluster's
    /// atmosphere effect weight, not its distance (`c_particle_location::
    /// calc_lod_amount`, Ares `effects/particle_location.cpp:302`). `None`
    /// is a level of detail of 1: the level draws a weather set only while
    /// the camera's cluster names its setting.
    ///
    /// Its tile is its baked LOD's in and out distances
    /// (`c_particle_emitter_gpu::frame_advance` passes
    /// `m_lod_in_distance` and `m_lod_out_distance` to
    /// `effect_setup_tiling_constants`; Ares `gpu_particle/particle_block.cpp:851`).
    /// Only a `world` system's particles are wrapped here: a `local` one's
    /// live in its location's frame, which this port does not tile.
    pub fn weather(mut self) -> Self {
        self.weather = true;
        self.tile = self.lod.filter(|_| self.world).map(|[near, far, _, _]| [near, far]);
        self.lod = None;
        self
    }

    /// Whether, started as weather, its particles hide under the geometry
    /// seen from above (`gpu occlusion (weather only)`; the game tests only
    /// a weather system's: `get_is_weather() && get_gpu_occlusion()`).
    pub fn weather_occluded(&self) -> bool {
        self.weather && self.gpu_occlusion
    }

    /// The near fade as `view` draws it: alpha times `saturate(range · (depth −
    /// cutoff))`. ODST multiplies both by one over the observer's scale
    /// (0x1408BE76C); Halo 3's twin has a constant 1 there (0x1408316D3).
    pub(crate) fn near_fade(&self, view: &View) -> [f32; 2] {
        let by = if self.rules.near_fade_by_view { view.observer_scale.max(0.0001).recip() } else { 1.0 };
        [self.near_range * by, self.near_cutoff * by]
    }

    /// `calc_lod_amount` from `at` for one view, the distance times the
    /// observer's own scale (Halo 2 0x784510, Halo 3 0x1406E45D0, ODST
    /// 0x1406E2F20, Reach 0x140932D90, Halo 4 0x1409C0890). `distance_scale` is the
    /// throttle's `x_distance_lod_scale`. A view draws where it is above 0; what
    /// properties read is the last step's, the greatest of all its views.
    pub(crate) fn lod_from(&self, at: [f32; 3], view: &View, distance_scale: f32) -> f32 {
        let distance = blam_tags::math::real_math::distance(at, view.position) * view.observer_scale;
        self.lod_scaling.lod_amount(self.lod, distance, distance_scale, self.offscreen.lod_unscaled)
    }
}

#[cfg(any(test, feature = "test-support"))]
impl ParticleSystemDefinition {
    /// A system of `emitters` in the world with nothing else set, which draws
    /// nothing worth seeing: what a test steps without a tag.
    pub fn for_test(rules: &'static ParticleRules, emitters: Vec<Emitter>) -> Self {
        Self {
            look: Arc::new(ParticleLook::for_test()),
            emitters: emitters.into_iter().map(Arc::new).collect(),
            children: Vec::new(),
            carried: Vec::new(),
            world: true,
            sort: SortBias::default(),
            reach_resolution: None,
            near_range: 1.0,
            near_cutoff: 0.0,
            camera_offset: 0.0,
            far_fade: far_fade(0.0, 0.0),
            lod: None,
            lod_scaling: rules.lod_scaling,
            seeding: if rules.system_streams { SystemSeeding::Stream { synchronized: false } } else { SystemSeeding::Indexed },
            offscreen: Offscreen { continues: false, freezes: false, ignores_throttles: false, lod_unscaled: false, releases: !rules.halo2_layout },
            expensive_visibility: false,
            newest_first: rules.draws_newest_first,
            die_with_effect: false,
            weather: false,
            tile: None,
            gpu_occlusion: false,
            rules,
            hidden: false,
            world_axes: false,
            play: ChildPlay::LASTING,
        }
    }
}

#[cfg(test)]
mod reach_resolution_tests {
    use super::*;

    #[test]
    fn reach_uses_radial_distance_and_the_squared_observer_fov() {
        let resolution = ReachParticleResolution { multiplier: 2.0, overdraw: 10.0 };
        let mut camera = View::default();
        assert!(resolution.bucketed([0.0, 4.0, 0.0], &camera));
        assert!(!resolution.bucketed([0.0, 5.0, 0.0], &camera), "the comparison is strict");
        camera.observer_scale = 0.5;
        assert!(resolution.bucketed([0.0, 19.0, 0.0], &camera));
        assert!(!resolution.bucketed([0.0, 20.0, 0.0], &camera));
        assert!(!ReachParticleResolution { overdraw: 0.0, ..resolution }.bucketed([0.0; 3], &camera));
    }
}

#[cfg(test)]
mod expensive_visibility_tests {
    use super::*;
    use crate::structures::structure_bsp_constants::ClusterReference;

    #[test]
    fn an_expensive_system_leaves_the_cluster_test() {
        let cluster = PartLocation::Cluster(ClusterReference { bsp: 0, cluster: 7 });
        let plain = ParticleSystemDefinition::for_test(&ParticleRules::HALO2, vec![Emitter::for_test()]);
        assert_eq!(plain.walk_location(cluster), cluster);
        assert_eq!(plain.walk_location(PartLocation::Outside), PartLocation::Outside);
        let expensive = ParticleSystemDefinition { expensive_visibility: true, ..plain };
        assert_eq!(expensive.walk_location(cluster), PartLocation::Unknown);
        assert_eq!(expensive.walk_location(PartLocation::Outside), PartLocation::Outside, "0x786D30 asks for a cluster first");
    }
}

#[cfg(test)]
mod odst_lod_tests;

#[cfg(test)]
mod kit_tests;
