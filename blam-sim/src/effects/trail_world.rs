//! The running trails of a world: contrails of every game, and the beams of
//! Halo 3, ODST and Reach. They hang on objects as attachments, are parts of
//! effects, and follow particles and projectiles; a level and the preview of
//! one object run them alike, in world space.
//!
//! Two engines, kept apart because the games' math has nothing in common: the
//! contrail of Halo CE and Halo 2 lets points go by the clock
//! ([`contrails_common`](crate::effects::contrails_common)), the later one lets
//! profiles go as it moves ([`strips`](crate::effects::strips)).

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::sync::Arc;

use blam_tags::TagLoadError;
use blam_tags::game::GameId;
use blam_tags::math::matrix_math::translation;
use blam_tags::math::real_math::{Aabb, BoundingSphere, length, minus};

use crate::effects::contrails_common::{ClassicTrail, ClassicTrailDefinition, ContrailStep, LineMarker};
use crate::effects::contrails_halo1::read_contrail_halo1;
use crate::effects::contrails_halo2::read_contrail_halo2;
use crate::effects::effect_world::{CarriedNow, PartKey, PartLocation, RunningPart, WorldStep, started_by};
use crate::effects::effects::definition::EffectPartKind;
use crate::effects::effect_lightprobe::{effect_light, halo3_effect_tint};
use crate::effects::effects::started::EffectHost;
use crate::effects::strips::StripFrame;
use crate::effects::strips::field::{RunningStrip, StripMoment};
use crate::effects::strips::load::{H2BeamDefinition, StripDefinition, StripKind, read_strips};
use crate::game::game_clock::{SimClock, StepPolicy};
use crate::math::random_math::Random;
use crate::objects::object_attachments::{Carried, CarriedSource, CarriedThings, Scales};
use crate::objects::object_functions::names::{FunctionName, FunctionValue, FunctionsAt};
use crate::objects::object_markers::MarkerAt;
use crate::objects::object_placement::ObjectIndex;
use crate::render::render_exposure::probe_of_lighting;
use crate::render::render_view::View;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};

/// A `contrail`, a `contrail_system` or a `beam_system`.
#[derive(Debug)]
#[allow(clippy::large_enum_variant, reason = "there is one for each tag, always behind an `Arc`")]
pub enum TrailDefinition {
    /// Halo CE and Halo 2.
    Classic(ClassicTrailDefinition),
    /// Halo 3, ODST and Reach. The first element of its tag, which holds the
    /// others ([`TrailDefinition::elements`]).
    Strip(StripDefinition),
    /// Halo 2 beams are inline effect parts instead of independent tags.
    Halo2Beam(H2BeamDefinition),
}

impl RuntimeTag for TrailDefinition {
    type Params = ();
    const LAYER: u8 = layer::EFFECT_PART;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        match &cx.key().group.to_be_bytes() {
            b"beam" => read_strips(cx, true).map(Self::Strip),
            b"cntl" => read_strips(cx, false).map(Self::Strip),
            // `cont`, which only two games have.
            _ => match cx.game() {
                Some(GameId::HaloCe) => read_contrail_halo1(cx).map(Self::Classic),
                Some(
                    GameId::Halo2
                    | GameId::Halo2Amp
                    | GameId::Halo3
                    | GameId::Halo3Odst
                    | GameId::HaloReach
                    | GameId::Halo4
                    | GameId::CampaignEvolved
                    | GameId::Halo5
                    | GameId::HaloCeSpeartest,
                )
                | None => read_contrail_halo2(cx).map(Self::Classic),
            },
        }
    }

    fn heap_bytes(&self) -> usize {
        match self {
            Self::Classic(contrail) => contrail.heap_bytes(),
            Self::Strip(strip) => strip.heap_bytes(),
            Self::Halo2Beam(_) => 6 * 96,
        }
    }
}

impl TrailDefinition {
    /// Every trail the tag of `definition` stands for: itself, and a system's
    /// further elements. Each runs as a part of its own.
    pub fn elements(definition: &Arc<Self>) -> impl Iterator<Item = &Arc<Self>> {
        let others: &[Arc<Self>] = match &**definition {
            Self::Classic(_) | Self::Halo2Beam(_) => &[],
            Self::Strip(strip) => &strip.others,
        };
        std::iter::once(definition).chain(others)
    }
}

/// One segment of a ribbon: corners as place, u and v, two at the newer point
/// and two at the older, and the image of the tag's bitmap at both.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrailQuad {
    pub corners: [[f32; 5]; 4],
    pub colors: [[f32; 4]; 4],
    pub image: [u16; 2],
}

impl TrailQuad {
    /// A contrail's quads by marker: each marker's line is drawn and sorted
    /// alone (CE Sapien `0x6745E0`, halo2_tag_test `0x6D2220`). Within one, a
    /// quad starts where the last ended.
    pub fn lines(quads: &[Self]) -> impl Iterator<Item = &[Self]> {
        quads.chunk_by(|quad, next| quad.corners[1] == next.corners[0])
    }
}

/// A particle that carries trails, for [`TrailWorld::follow`].
pub(crate) struct TrailCarrier<'a> {
    /// The particle's system and its number in it, which no other particle of
    /// the system ever has.
    pub system: PartKey,
    pub particle: u32,
    pub trails: &'a [Arc<TrailDefinition>],
    pub place: [f32; 3],
}

/// What a trail hangs on, and goes by.
enum Source {
    /// A shown object's attachment: always there, by its scale. `further`: the
    /// attachment's other markers, each a line of the one contrail.
    Attachment { first: Carried<TrailDefinition>, further: Vec<MarkerAt> },
    /// Part of a running effect: it runs while its event does.
    Event,
    /// A particle, while it lives.
    Particle,
}

/// [`CarriedNow`] as of the last step, in its own hands: the objects' rows are
/// written in place only as long as nobody holds them.
#[derive(Clone, Copy)]
struct Held {
    object: Option<ObjectIndex>,
    frame: [f32; 12],
    /// Of its object's functions the two it is scaled by, which are all a trail
    /// asks for.
    functions: [(FunctionName, f32); 2],
    change_color: Option<[f32; 3]>,
    scales: [FunctionValue; 2],
    time: f64,
    age: f32,
    made_by_effect: bool,
}

impl Held {
    fn of(now: &CarriedNow<'_>, names: Scales) -> Self {
        let CarriedNow { object, frame, functions: _, change_color, scales, time, age, made_by_effect } = *now;
        let functions = [(names.primary, scales[0].or_zero()), (names.secondary, scales[1].or_zero())];
        Self { object, frame, functions, change_color, scales, time, age, made_by_effect }
    }

    /// On a particle at `place`, which names no function.
    fn at(place: [f32; 3]) -> Self {
        Self {
            object: None,
            frame: translation(place),
            functions: [(FunctionName::NONE, 1.0); 2],
            change_color: None,
            scales: [FunctionValue::ON; 2],
            time: 0.0,
            age: 0.0,
            made_by_effect: true,
        }
    }

    fn now(&self) -> CarriedNow<'_> {
        let Self { object, frame, ref functions, change_color, scales, time, age, made_by_effect } = *self;
        CarriedNow { object, frame, functions: FunctionsAt::fixed(functions), change_color, scales, time, age, made_by_effect }
    }

    fn place(&self) -> [f32; 3] {
        place_of(&self.frame)
    }
}

/// Where a frame stands.
fn place_of(frame: &[f32; 12]) -> [f32; 3] {
    [frame[9], frame[10], frame[11]]
}

/// What a trail keeps from step to step.
enum Running {
    Classic(ClassicTrail),
    Strip(RunningStrip),
    Halo2Beam,
}

/// One contrail with its lines, or one beam.
struct TrailRun {
    definition: Arc<TrailDefinition>,
    source: Source,
    seed: u32,
    running: Running,
    clock: SimClock,
    held: Held,
    /// How far its event is, 0 to 1; none while the event doesn't run.
    progress: Option<f32>,
    /// Where a beam runs to (`secondary location (beams)`).
    end: Option<[f32; 3]>,
    /// What drove it is gone: it lets nothing go any more, and what is left of
    /// it fades.
    lost: bool,
    location: PartLocation,
    /// It has stood in a cluster.
    entered: bool,
    bounds: BoundingSphere,
    /// Its effect can be seen through walls.
    through_walls: bool,
    /// The first lightmap tint sampled for it, by [`halo3_effect_tint`].
    sampled_tint: Option<[f32; 3]>,
}

/// The tint a contrail tinted from the lightmap gives the profiles it lays
/// down now, its effect lightprobe's: Halo 3 Sapien 0x1406E20F5 to 0x1406E2126
/// and ODST 0x140771945 to 0x140771976 ([`halo3_effect_tint`]); Reach's rgbe
/// tint (`effect_lightprobe_get_lightmap_tint_rgbe`, Sapien 0x14092B0B0, stored
/// per profile at 0x14092FFA3 and 0x140931390; a part no effect started reads
/// the default sample). None for any other trail.
fn contrail_tint(cx: &WorldStep<'_>, key: PartKey, run: &mut TrailRun) -> Option<[f32; 3]> {
    let TrailDefinition::Strip(strip) = &*run.definition else { return None };
    let StripKind::Contrail(contrail) = &strip.kind else { return None };
    if !contrail.tint_from_lightmap {
        return None;
    }
    let started = started_by(cx.started, key);
    if !strip.look.own_terms {
        return Some(halo3_effect_tint(cx.states, cx.around, started, run.held.object, run.held.place(), &mut run.sampled_tint));
    }
    effect_light(cx.states, cx.around, started, run.held.place()).map(|light| probe_of_lighting(&light.lighting).lightmap_tint())
}

impl TrailRun {
    fn new(definition: &Arc<TrailDefinition>, source: Source, held: Held, seed: u32) -> Self {
        // The clock's first step makes it anew, with all its lines.
        let running = match &**definition {
            TrailDefinition::Classic(contrail) => Running::Classic(ClassicTrail::new(contrail, 1, seed)),
            TrailDefinition::Strip(strip) => Running::Strip(RunningStrip::new(strip, seed)),
            TrailDefinition::Halo2Beam(_) => Running::Halo2Beam,
        };
        Self {
            definition: Arc::clone(definition),
            source,
            seed,
            running,
            clock: SimClock::default(),
            held,
            progress: None,
            end: None,
            lost: false,
            location: PartLocation::Unknown,
            entered: false,
            bounds: BoundingSphere::default(),
            through_walls: false,
            sampled_tint: None,
        }
    }

    fn moment(&self) -> StripMoment<'_> {
        StripMoment { now: self.held.now(), progress: self.progress, end: self.end }
    }

    /// Brings it to the time of `cx`, as `held` and `progress` say; a
    /// contrail's new profiles keep `tint` ([`contrail_tint`]).
    fn step(&mut self, cx: &WorldStep<'_>, tint: Option<[f32; 3]>) {
        let time = cx.moment.time;
        self.held.time = time;
        let Self { definition, source, seed, running, clock, held, progress, end, bounds, .. } = self;
        let moment = StripMoment { now: held.now(), progress: *progress, end: *end };
        match (&**definition, running) {
            (TrailDefinition::Classic(contrail), Running::Classic(trail)) => {
                let mut markers = vec![LineMarker::of(&held.frame)];
                let pre_roll = match source {
                    Source::Attachment { further, .. } => {
                        markers.extend(further.iter().map(|at| LineMarker::of(&cx.states.marker(at))));
                        contrail.rules.pre_roll
                    }
                    // No longer than what drives it has run.
                    Source::Event | Source::Particle => contrail.rules.pre_roll.min(held.age),
                };
                let [scale, _] = held.scales;
                let scale = FunctionValue { on: scale.on && progress.is_some(), ..scale };
                let running = RefCell::new(&mut *trail);
                clock.advance(
                    time,
                    0,
                    &contrail.rules.step,
                    pre_roll,
                    &mut || **running.borrow_mut() = ClassicTrail::new(contrail, markers.len(), *seed),
                    &mut |time, dt| running.borrow_mut().step(contrail, &ContrailStep { markers: &markers, scale, around: cx.around, time, dt }),
                );
                *bounds = if trail.is_spent() {
                    BoundingSphere { center: held.place(), radius: 0.0 }
                } else {
                    let center = Aabb::from_points(trail.points(contrail).map(|(place, _)| place)).center();
                    let radius = trail.points(contrail).map(|(place, half)| length(minus(place, center)) + half).fold(0.0, f32::max);
                    BoundingSphere { center, radius }
                };
            }
            (TrailDefinition::Strip(strip), Running::Strip(running)) => {
                let shared = RefCell::new(&mut *running);
                clock.advance(
                    time,
                    0,
                    &StepPolicy::PerFrame,
                    0.0,
                    &mut || **shared.borrow_mut() = RunningStrip::new(strip, *seed),
                    &mut |_, dt| shared.borrow_mut().step(strip, &moment, tint, dt),
                );
                *bounds = running.bounds(strip, &moment);
            }
            (TrailDefinition::Halo2Beam(beam), Running::Halo2Beam) => {
                let radius = progress.map_or(0.0, |age| beam.radius(age));
                *bounds = BoundingSphere { center: held.place(), radius };
            }
            // `new` gives each its own.
            (TrailDefinition::Classic(_), Running::Strip(_) | Running::Halo2Beam)
            | (TrailDefinition::Strip(_), Running::Classic(_) | Running::Halo2Beam)
            | (TrailDefinition::Halo2Beam(_), Running::Classic(_) | Running::Strip(_)) => {}
        }
    }

    /// The location whose PVS row decides whether a view draws it.
    fn pvs_location(&self) -> PartLocation {
        let contrail = matches!(&*self.definition, TrailDefinition::Strip(strip) if !strip.is_beam());
        trail_pvs_location(contrail && self.entered, self.location)
    }

    /// Whether nothing of it will be drawn again.
    fn is_over(&self) -> bool {
        self.lost
            && match &self.running {
                Running::Classic(trail) => trail.is_spent(),
                Running::Strip(strip) => strip.is_spent(),
                Running::Halo2Beam => true,
            }
    }

    /// Whether there is anything of it to draw.
    fn shows(&self) -> bool {
        match (&*self.definition, &self.running) {
            (TrailDefinition::Classic(contrail), Running::Classic(trail)) => contrail.is_drawn() && !trail.is_spent(),
            (TrailDefinition::Strip(strip), Running::Strip(running)) => (strip.is_beam() && self.progress.is_some()) || !running.is_spent(),
            (TrailDefinition::Halo2Beam(_), Running::Halo2Beam) => self.progress.is_some(),
            (TrailDefinition::Classic(_), Running::Strip(_) | Running::Halo2Beam)
            | (TrailDefinition::Strip(_), Running::Classic(_) | Running::Halo2Beam)
            | (TrailDefinition::Halo2Beam(_), Running::Classic(_) | Running::Strip(_)) => false,
        }
    }

    /// Whether it looks different from step to step though nothing it hangs on
    /// moves.
    fn moves(&self) -> bool {
        match (&*self.definition, &self.running) {
            (TrailDefinition::Classic(contrail), Running::Classic(trail)) => contrail.is_drawn() && trail.moves(),
            (TrailDefinition::Strip(strip), Running::Strip(running)) => {
                (strip.is_beam() && self.progress.is_some() && strip.animates()) || !running.is_spent()
            }
            (TrailDefinition::Halo2Beam(_), Running::Halo2Beam) => self.progress.is_some(),
            (TrailDefinition::Classic(_), Running::Strip(_) | Running::Halo2Beam)
            | (TrailDefinition::Strip(_), Running::Classic(_) | Running::Halo2Beam)
            | (TrailDefinition::Halo2Beam(_), Running::Classic(_) | Running::Strip(_)) => false,
        }
    }
}

/// `c_contrail_system::submit_all` (Halo 3 Sapien 0x1406E3970, Reach
/// 0x1409325F0) queues every contrail that has profiles, wherever its effect
/// stands by now and whichever way the view looks: what a projectile left in
/// sight stays when it goes round a corner. Only a contrail that never was in
/// a cluster has none (Reach's request passes over an effect without a
/// location).
fn trail_pvs_location(entered_contrail: bool, location: PartLocation) -> PartLocation {
    if entered_contrail { PartLocation::Unknown } else { location }
}

/// The first `PartKey::run` of what no effect started: attachments by their
/// object, then what follows particles by the number each is given.
const ATTACHMENTS: u32 = 0x8000_0000;
const FOLLOWERS: u32 = 0xC000_0000;

/// The key of element `element` of a part of an effect. A tag holds 16
/// (`k_max_beam`, `k_max_contrail`), and the part's own number leaves the
/// highest four bits free.
fn element_key(part: PartKey, element: u32) -> PartKey {
    PartKey { slot: part.slot | (element << 28), ..part }
}

/// All running trails of a world. Halo CE's and Halo 2's draw [`TrailQuad`]s,
/// the later ones corners.
#[derive(Default)]
pub struct TrailWorld {
    runs: BTreeMap<PartKey, TrailRun>,
    /// Particles that carry trails and still live, and the number each was
    /// given.
    particles: BTreeMap<(PartKey, u32), u32>,
    /// The next particle's number.
    next: u32,
}

impl TrailWorld {
    /// With the trails that objects hang on themselves.
    pub(crate) fn new(carried: &CarriedThings) -> Self {
        let mut world = Self::default();
        world.hang(&carried.trails);
        world
    }

    /// The trails on `family` end, and those it carries now start. What its
    /// effects make comes with them.
    pub(crate) fn replace_objects(&mut self, family: &[ObjectIndex], carried: &CarriedThings) {
        self.runs.retain(|_, run| {
            let object = match &run.source {
                Source::Attachment { first, .. } => Some(first.at.object),
                Source::Event | Source::Particle => run.held.object,
            };
            object.is_none_or(|object| !family.contains(&object))
        });
        self.hang(&carried.trails);
    }

    /// What `family` hangs on itself is now `trails`: it draws other
    /// permutations. What its effects and particles made stays.
    pub(crate) fn rehang(&mut self, family: &[ObjectIndex], trails: &[Carried<TrailDefinition>]) {
        self.runs.retain(|_, run| match &run.source {
            Source::Attachment { first, .. } => !family.contains(&first.at.object),
            Source::Event | Source::Particle => true,
        });
        self.hang(trails);
    }

    fn hang(&mut self, trails: &[Carried<TrailDefinition>]) {
        let mut slots: BTreeMap<ObjectIndex, u32> = BTreeMap::new();
        let mut last: Option<PartKey> = None;
        for trail in trails {
            let CarriedSource::Attachment { index } = trail.source else { continue };
            // The markers of one attachment follow each other. A contrail of
            // Halo CE and Halo 2 has a line at each; a later trail is there
            // once for each.
            if let Some(key) = last
                && let Some(TrailRun { source: Source::Attachment { first, further }, running: Running::Classic(_), .. }) = self.runs.get_mut(&key)
                && (first.at.object, first.source) == (trail.at.object, trail.source)
            {
                further.push(trail.at);
                continue;
            }
            let object = trail.at.object;
            let marker = trail.at.marker.unwrap_or(u16::MAX);
            for definition in TrailDefinition::elements(&trail.definition) {
                let slot = slots.entry(object).or_default();
                let key = PartKey { run: ATTACHMENTS | object.0, slot: *slot };
                // From what the object calls it: an edit of one object changes
                // no other's trails.
                let seed = Random::seeded(&[object.0, u32::from(index), u32::from(marker), *slot]).0;
                let source = Source::Attachment { first: trail.clone(), further: Vec::new() };
                self.runs.insert(key, TrailRun::new(definition, source, Held::at([0.0; 3]), seed));
                last = Some(key);
                *slot += 1;
            }
        }
    }

    /// Where every particle that carries trails is now, before each
    /// [`Self::step`]. The trail of one that is missing fades where it is.
    pub(crate) fn follow<'a>(&mut self, particles: impl Iterator<Item = TrailCarrier<'a>>) {
        let known = std::mem::take(&mut self.particles);
        for run in self.runs.values_mut().filter(|run| matches!(run.source, Source::Particle)) {
            (run.lost, run.progress) = (true, None);
        }
        for carrier in particles {
            let id = (carrier.system, carrier.particle);
            let number = known.get(&id).copied().unwrap_or_else(|| {
                self.next += 1;
                self.next - 1
            });
            self.particles.insert(id, number);
            for (slot, definition) in (0..).zip(carrier.trails.iter().flat_map(TrailDefinition::elements)) {
                let run = self.runs.entry(PartKey { run: FOLLOWERS | number, slot }).or_insert_with(|| {
                    let seed = Random::seeded(&[carrier.system.run, carrier.system.slot, carrier.particle, slot]).0;
                    TrailRun::new(definition, Source::Particle, Held::at(carrier.place), seed)
                });
                run.held.frame = translation(carrier.place);
                (run.lost, run.progress) = (false, Some(0.0));
            }
        }
    }

    /// The trails that running effects make: new ones start, and those whose
    /// event or effect is over are told.
    fn hear(&mut self, cx: &WorldStep<'_>) {
        for run in self.runs.values_mut().filter(|run| matches!(run.source, Source::Event)) {
            (run.lost, run.progress) = (true, None);
        }
        let time = cx.moment.time;
        for part in cx.started.parts() {
            let EffectPartKind::Trail(definition) = &part.part.kind else { continue };
            let progress = part.age(time);
            let mut held = Held::of(&cx.started.now(&part, cx.states), part.run.scales);
            held.frame = part.left.unwrap_or(held.frame);
            let end = part.end.map(|end| place_of(&cx.started.frame(part.run, &end, cx.states)));
            let location = match &part.run.host {
                EffectHost::Object(at) => cx.started.strip_location(at.object, cx.states),
                EffectHost::World { cluster: Some(cluster), .. } => PartLocation::Cluster(*cluster),
                EffectHost::World { cluster: None, .. } | EffectHost::Flight { .. } => PartLocation::found(cx.around.cluster(held.place())),
            };
            for (element, definition) in (0..).zip(TrailDefinition::elements(definition)) {
                let key = element_key(part.key, element);
                let run = match self.runs.entry(key) {
                    Entry::Occupied(run) => run.into_mut(),
                    Entry::Vacant(place) if progress.is_some() => {
                        let seed = Random::seeded(&[key.run, key.slot]).0;
                        place.insert(TrailRun::new(definition, Source::Event, held, seed))
                    }
                    Entry::Vacant(_) => continue,
                };
                (run.held, run.progress, run.end, run.location) = (held, progress, end, location);
                run.through_walls = part.run.definition.flags.through_walls;
                run.lost = part.run.ended.is_some_and(|ended| ended <= time);
            }
        }
    }

    pub(crate) fn step(&mut self, cx: &WorldStep<'_>) {
        self.hear(cx);
        self.runs.retain(|key, run| {
            match &run.source {
                Source::Attachment { first, .. } => {
                    let row = cx.states.row(first.at.object);
                    run.held = Held::of(&cx.states.now(first), first.scales);
                    run.progress = row.shown.then_some(0.0);
                    run.location = PartLocation::known(row.cluster);
                }
                Source::Event => {}
                Source::Particle => run.location = PartLocation::found(cx.around.cluster(run.held.place())),
            }
            run.entered |= run.location.cluster().is_some();
            let tint = contrail_tint(cx, *key, run);
            run.step(cx, tint);
            !run.is_over()
        });
    }

    /// Whether a view that stands still shows anything of them that changes.
    pub fn moves(&self) -> bool {
        self.runs.values().any(TrailRun::moves)
    }

    /// Every trail there is something of to draw, by key.
    pub fn parts(&self) -> impl Iterator<Item = RunningPart<'_, TrailDefinition>> {
        self.runs.iter().filter(|(_, run)| run.shows()).map(|(key, run)| RunningPart {
            key: *key,
            definition: &run.definition,
            now: run.held.now(),
            location: run.pvs_location(),
            bounds: run.bounds,
            through_walls: run.through_walls,
        })
    }

    /// Halo 3, ODST and Reach: what the vertex shader of part `key` reads.
    /// `lighting`: the lighting constants of the effect's sample, Halo 3's and
    /// ODST's `ravi_constants` or Reach's packed light probe.
    pub fn frame(&self, key: PartKey, lighting: &[[f32; 4]; 10]) -> Option<StripFrame> {
        let run = self.runs.get(&key)?;
        match (&*run.definition, &run.running) {
            (TrailDefinition::Strip(strip), Running::Strip(running)) => running.frame(strip, &run.moment(), lighting),
            _ => None,
        }
    }

    /// Halo CE and Halo 2: the ribbon quads of part `key`, put after what
    /// `out` holds.
    pub fn quads(&self, key: PartKey, view: &View, out: &mut Vec<TrailQuad>) {
        let Some(run) = self.runs.get(&key) else { return };
        if let (TrailDefinition::Classic(contrail), Running::Classic(trail)) = (&*run.definition, &run.running) {
            trail.quads(contrail, run.held.change_color, view.position, out);
        } else if let TrailDefinition::Halo2Beam(beam) = &*run.definition {
            out.extend(beam.quad(&run.moment(), view));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::animations::clip_poses::ObjectClips;
    use crate::effects::effects::started::StartedEffects;
    use crate::effects::particles::collision_heap::ParticleHeap;
    use crate::effects::surroundings::GridSurroundings;
    use crate::game::world_clock::WorldClock;
    use crate::objects::object_states::{ObjectMoment, ObjectStates};
    use crate::render::rasterizer_performance_throttles::LevelThrottles;
    use crate::structures::structure_bsp_constants::ClusterReference;
    use crate::tag_files::test_kits;

    /// A contrail that has been in the level is the PVS's no more, where its
    /// effect has gone on to; the controls, a beam and a contrail that never
    /// was in a cluster, go by where they stand.
    #[test]
    fn a_contrail_outlasts_its_effects_cluster() {
        for stands in [PartLocation::Cluster(ClusterReference { bsp: 0, cluster: 3 }), PartLocation::Outside] {
            assert_eq!(trail_pvs_location(true, stands), PartLocation::Unknown);
            assert_eq!(trail_pvs_location(false, stands), stands);
        }
    }

    /// With `BLAM_TEST_H3EK`: a contrail a particle carries (the battle rifle
    /// bullet's) lays itself along where its particle went, is still there
    /// once the particle is gone, and is dropped when nothing of it is left.
    #[test]
    fn a_carried_contrail_trails_its_particle_and_fades_after_it_dies() {
        let Some(kit) = test_kits::kit(GameId::Halo3) else { return };
        let tags = kit.tags();
        let path = r"objects\weapons\rifle\battle_rifle\fx\projectile";
        let contrail = tags.runtime::<TrailDefinition>((b"cntl", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
        let trails = [contrail];
        let states = ObjectStates::new(Arc::default(), &ObjectClips::new(&tags));
        let started = StartedEffects::default();
        let around = GridSurroundings { floor: -1.0e6 };
        let (throttles, heap) = (LevelThrottles::default(), ParticleHeap::default());
        let mut clock = WorldClock::for_game(GameId::Halo3);
        let mut world = TrailWorld::default();
        let system = PartKey { run: 0, slot: 0 };
        let mut step = |world: &mut TrailWorld, place: Option<[f32; 3]>| {
            world.follow(place.map(|place| TrailCarrier { system, particle: 7, trails: &trails, place }).into_iter());
            let step = clock.advance_ticks(1);
            let moment = ObjectMoment { time: clock.seconds(), dt: step.seconds() as f32, step, eyes: &[] };
            world.step(&WorldStep { states: &states, started: &started, around: &around, moment, throttles: &throttles, heap: &heap });
        };
        for tick in 0..30 {
            step(&mut world, Some([tick as f32 * 0.5, 0.0, 1.0]));
        }
        let shown = |world: &TrailWorld| world.parts().map(|part| part.bounds).collect::<Vec<_>>();
        let along = shown(&world);
        assert_eq!(along.len(), 1, "a moving particle leaves a trail");
        assert!(along[0].radius > 0.5, "along where it went: {:?}", along[0]);
        step(&mut world, None);
        assert_eq!(shown(&world).len(), 1, "it outlives its particle");
        for _ in 0..30 * 60 {
            step(&mut world, None);
        }
        assert!(shown(&world).is_empty(), "it fades");
        assert!(world.runs.is_empty(), "nothing is left to run");
    }

    /// With `BLAM_TEST_H3EK`: an object's own trails are listed before the
    /// ones its particles carry, whichever came first: creation order, the
    /// only order the game has for exact ties. Control: what was hung and
    /// what followed are both there.
    #[test]
    fn kit_h3_object_lists_its_own_strips_before_the_carried_ones() {
        use crate::objects::object_definitions::AttachmentPolicy;
        use crate::objects::object_markers::Follow;
        use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;

        let Some(kit) = test_kits::kit(GameId::Halo3) else { return };
        let tags = kit.tags();
        let path = r"objects\weapons\rifle\battle_rifle\fx\projectile";
        let contrail = tags.runtime::<TrailDefinition>((b"cntl", path), &()).unwrap_or_else(|error| panic!("{path}: {error}"));
        let trails = [Arc::clone(&contrail)];
        let mut world = TrailWorld::default();
        // The particle's first.
        world.follow(std::iter::once(TrailCarrier { system: PartKey { run: 0, slot: 0 }, particle: 7, trails: &trails, place: [0.0; 3] }));
        let own = Carried {
            definition: contrail,
            at: MarkerAt { object: ObjectIndex(5), marker: None, node: 0, local: IDENTITY_TRANSFORM, follow: Follow::Node },
            scales: Scales { primary: FunctionName::NONE, secondary: FunctionName::NONE },
            change_color: None,
            source: CarriedSource::Attachment { index: 0 },
            policy: AttachmentPolicy::default(),
        };
        world.hang(std::slice::from_ref(&own));
        let kinds: Vec<bool> = world.runs.values().map(|run| matches!(run.source, Source::Particle)).collect();
        let first_carried = kinds.iter().position(|&carried| carried).unwrap_or(kinds.len());
        assert!(first_carried > 0 && first_carried < kinds.len(), "both kinds: {kinds:?}");
        assert!(kinds[first_carried..].iter().all(|&carried| carried), "an own trail after a carried one: {kinds:?}");
    }
}
