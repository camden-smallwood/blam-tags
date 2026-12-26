//! "The emitter is off the screen": an effect whose origin the camera does not
//! see, and which shows in the picture all the same.
//!
//! One level runs twice under one clock. The reference has no eyes, so that no
//! view gates its effects; its clusters are active for the same camera. The
//! other is watched by the camera, as the app steps it. Cameras are set so that
//! an effect's origin lies just past an edge of the view, or behind the eye,
//! and what the reference shows of it lies in the picture and in clusters the
//! camera sees. What the reference shows there and the watched world has not,
//! or does not hand to the card, is a case; [`Verdict`] says whose doing it is.
//!
//! What no view gates in the simulation (contrails, beams, light volumes,
//! tracers, liquids, leaves, flares) is compared with itself: what stands in
//! the picture is to be drawn.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt::Write as _;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use blam_sim::effects::classic_effects::{BigSprites, settle_groups};
use blam_sim::effects::effect_world::{PartKey, PartLocation};
use blam_sim::effects::effects::started::{EffectHost, RunId, StartedEffects};
use blam_sim::effects::flare_world::FlareSourceKind;
use blam_sim::effects::particles::sim::{EmitterCensus, seen_from_cluster};
use blam_sim::render::render_view::View;
use blam_sim::scenario::scenario_zone_sets::BspSelection;
use blam_sim::objects::object_placement::ObjectIndex;
use blam_sim::structures::cluster_partitions::{engine_point, object_clusters_in_sphere};
use blam_sim::structures::structure_bsp_constants::ClusterReference;
use blam_sim::tag_files::Tags;
use blam_sim::tag_files::test_kits::kit;
use blam_tags::game::GameId;

use super::view_at;
use crate::harness::drawn_parts::{DrawnKind, DrawnParts, drawn_by, last_limit};
use crate::harness::world_shot::WorldShot;
use crate::render::render_visibility::{LevelVisibility, Walk, WalkLimit};

const SIZE: [u32; 2] = [1280, 720];
/// The worlds go in steps of 1/30 s.
const STEP: u64 = 2;
const SAMPLES: usize = 3;
/// From how many particles, over the samples, an effect counts as shown, and
/// from how many as thinned out when half of them are missing.
const SHOWN: usize = 3;
const MANY: usize = 60;
/// The longest wait for an effect to fill up under a camera, in seconds.
const LONGEST_WAIT: f64 = 8.0;
/// For how many seconds a camera looks away.
const AWAY: f64 = 2.0;
/// Below as many particles as this, thinned by the level of detail, none at
/// all can be the draw of the emitter's own random numbers.
const CHANCE: f32 = 12.0;
/// How many particles the total of an emitter needs before it says anything.
const LASTING: f32 = 60.0;

/// Whose doing it is that the picture lacks something.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Verdict {
    Ours,
    /// The emitter's sphere, by the radius the tag gives it and its location's,
    /// is outside the view's planes. `c_particle_emitter::submit` draws nothing
    /// of it then, with `continue` or without (Halo 3 Sapien 0x1407A2020, test
    /// at 0x1407A2204), and without `continue` it makes nothing either.
    Game,
    /// The effect's location is not in the camera cluster's PVS
    /// ([`kept_by_stored_pvs`](crate::effects::effect_feed::kept_by_stored_pvs)
    /// has the addresses). Halo 2: no portal shows its system's sphere in the
    /// cluster it stands in, and its tag does not ask for `expensive
    /// visibility`, the test against the whole view (Sapien 0x786680).
    Pvs,
    /// Halo 2 empties a location that no view saw for more than a frame
    /// (0x7F04B0), Halo CE a particle that none drew (0x673AF0).
    Unseen,
    /// Its level of detail is 0 at this distance.
    Distance,
    /// It lives longer than the camera has stood here, or makes its particles
    /// at its start alone: what was lost while its sphere was out of view, or it
    /// was too far away, is not back yet.
    Refill,
    /// It emits here too, so few that these pictures can have none ([`CHANCE`]).
    Few,
    /// No camera had it drawn, the one with its origin in the picture neither:
    /// no gate of the view, but a material that did not load.
    NeverDrawn,
}

/// One emitter, strip, volume or flare, the same in both worlds.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct SourceId {
    kind: DrawnKind,
    /// The effect's tag, or the flare's.
    effect: String,
    /// The object and marker it hangs on, or its place.
    host: String,
    slot: u32,
    path: Vec<u16>,
    emitter: usize,
}

/// A [`SourceId`] wherever it stands.
type LookId = (DrawnKind, String, Vec<u16>, usize);

impl SourceId {
    fn look(&self) -> LookId {
        (self.kind, self.effect.clone(), self.path.clone(), self.emitter)
    }
}

/// A source as one world has it.
struct Row {
    id: SourceId,
    key: PartKey,
    origin: [f32; 3],
    location: PartLocation,
    places: Vec<[f32; 3]>,
    /// Of a particle system.
    emitter: Option<EmitterCensus>,
    /// Halo CE: its particles die when no view draws them.
    dies_unseen: bool,
}

/// The effect of a part and what it hangs on. What an object carries itself,
/// and what follows a particle, is of no effect.
fn name_of(started: &StartedEffects, key: PartKey) -> (String, String) {
    let run = (key.run & 0x8000_0000 == 0).then(|| started.get(RunId(key.run))).flatten();
    let Some(run) = run else { return ("(attachment)".to_owned(), format!("{:x}", key.run)) };
    let host = match &run.host {
        EffectHost::Object(at) => format!("object {} marker {}", at.object.0, at.marker.map_or(-1, i32::from)),
        EffectHost::World { frame, .. } => format!("{:.1} {:.1} {:.1}", frame[9], frame[10], frame[11]),
        EffectHost::Flight { .. } => "in flight".to_owned(),
    };
    (run.definition.tag.path.clone(), host)
}

fn frame_place(frame: &[f32; 12]) -> [f32; 3] {
    [frame[9], frame[10], frame[11]]
}

fn middle(corners: &[[f32; 3]]) -> [f32; 3] {
    let share = 1.0 / corners.len().max(1) as f32;
    corners.iter().fold([0.0; 3], |sum, corner| std::array::from_fn(|axis| sum[axis] + corner[axis] * share))
}

fn away(a: [f32; 3], b: [f32; 3]) -> f32 {
    (0..3).map(|axis| (a[axis] - b[axis]).powi(2)).sum::<f32>().sqrt()
}

/// Everything of `shot`'s effects that has a picture, seen from `view`.
fn rows(shot: &WorldShot, view: &View) -> Vec<Row> {
    let effects = &shot.preview.world.sim.effects;
    let started = &effects.started;
    let mut out = Vec::new();
    for mut emitter in effects.particles.census(started, view) {
        let (effect, host) = name_of(started, PartKey { run: emitter.run.0, slot: 0 });
        out.push(Row {
            id: SourceId { kind: DrawnKind::Particles, effect, host, slot: emitter.root.slot, path: emitter.path.clone(), emitter: emitter.emitter },
            key: emitter.key,
            origin: emitter.origin,
            location: emitter.location,
            places: std::mem::take(&mut emitter.places),
            emitter: Some(emitter),
            dies_unseen: false,
        });
    }
    let mut add = |kind, key: PartKey, origin, location, places: Vec<[f32; 3]>| {
        if !places.is_empty() {
            let (effect, host) = name_of(started, key);
            let id = SourceId { kind, effect, host, slot: key.slot, path: Vec::new(), emitter: 0 };
            out.push(Row { id, key, origin, location, places, emitter: None, dies_unseen: false });
        }
    };
    for part in effects.trails.parts() {
        let places = match effects.trails.frame(part.key, &[[0.0; 4]; 10]) {
            Some(frame) => frame.profiles.iter().filter(|profile| profile.size > 0.0 && profile.color[3] > 0.0).map(|profile| profile.place).collect(),
            None => {
                let mut quads = Vec::new();
                effects.trails.quads(part.key, view, &mut quads);
                quads.iter().map(|quad| middle(&quad.corners.map(|[x, y, z, ..]| [x, y, z]))).collect()
            }
        };
        add(DrawnKind::Trail, part.key, frame_place(&part.now.frame), part.pvs_location(), places);
    }
    for part in effects.volumes.parts() {
        let places = match effects.volumes.frame(part.key, view) {
            Some(frame) => frame.states.iter().filter(|state| state.thickness > 0.0 && state.color[3] > 0.0).map(|state| state.position).collect(),
            None => {
                let mut quads = Vec::new();
                effects.volumes.quads(part.key, view, 0.0, &mut quads);
                quads.iter().map(|quad| middle(&quad.corners.map(|(place, _)| place))).collect()
            }
        };
        add(DrawnKind::Volume, part.key, frame_place(&part.now.frame), part.pvs_location(), places);
    }
    for part in effects.liquids.parts() {
        let mut quads = Vec::new();
        effects.liquids.quads(part.key, view, &mut quads);
        let places = quads.iter().map(|quad| middle(&quad.corners.map(|(place, _)| place))).collect();
        add(DrawnKind::Liquid, part.key, frame_place(&part.now.frame), part.pvs_location(), places);
    }
    for part in effects.tracers.parts() {
        let frame = effects.tracers.frame(part.key, view);
        let shown = frame.iter().flat_map(|frame| &frame.elements).flat_map(|element| element.rows.iter().flatten());
        let places = shown.filter(|profile| profile.size > 0.0 && profile.color[3] > 0.0).map(|profile| profile.position).collect();
        add(DrawnKind::Tracer, part.key, frame_place(&part.now.frame), part.pvs_location(), places);
    }
    for part in effects.leaves.parts() {
        let mut corners = Vec::new();
        for look in 0..part.definition.looks.len() {
            effects.leaves.vertices(part.key, look, &mut corners);
        }
        add(DrawnKind::Leaves, part.key, part.bounds.center, part.pvs_location(), corners.iter().map(|corner| corner.place).collect());
    }
    for flare in effects.flares.iter().filter(|flare| flare.source != FlareSourceKind::Light && !flare.first_person_only) {
        let location = flare.cluster.map_or(PartLocation::Unknown, PartLocation::Cluster);
        add(DrawnKind::Flare, flare.key, flare.input.position, location, vec![flare.input.position]);
    }
    let mut sprites = Vec::new();
    effects.classic.quads(view, &mut sprites);
    let mut widgets = Vec::new();
    effects.classic.widget_quads(view, &mut widgets);
    // Halo CE draws eleven sprites that fill the view, and no more.
    let mut big = BigSprites::default();
    widgets.retain(|sprite| !effects.classic.is_glow(sprite) || big.draws(view, sprite));
    settle_groups(view, &mut sprites, &mut big);
    sprites.append(&mut widgets);
    let mut groups: BTreeMap<(PartKey, bool), Vec<[f32; 3]>> = BTreeMap::new();
    for sprite in sprites.iter().filter(|sprite| !sprite.first_person && sprite.color[3] > 0.0) {
        let dies = sprite.shader.is_some_and(|shader| shader.dies_unseen());
        groups.entry((sprite.key, dies)).or_default().push(middle(&sprite.corners.map(|[x, y, z, ..]| [x, y, z])));
    }
    for ((key, dies_unseen), places) in groups {
        let (effect, host) = name_of(started, key);
        // No sprite tells its effect's place: the one farthest from the middle
        // stands for it.
        let center = middle(&places);
        let origin = places.iter().copied().max_by(|a, b| away(*a, center).total_cmp(&away(*b, center))).unwrap_or(center);
        // A system that something made is numbered as it comes, so another in
        // each world: what made it stands for it.
        let slot = if key.slot & 0x8000_0000 == 0 { key.slot } else { u32::MAX };
        let id = SourceId { kind: DrawnKind::Sprite, effect, host, slot, path: Vec::new(), emitter: usize::from(dies_unseen) };
        out.push(Row { id, key, origin, location: PartLocation::Unknown, places, emitter: None, dies_unseen });
    }
    out
}

/// What a camera can see of the level, worked out beside the frame.
struct Sight {
    planes: Vec<[f32; 4]>,
    level: Option<(Arc<LevelVisibility>, Option<Walk>)>,
    /// From Halo 3 on: the stored PVS row that chooses effects.
    pvs: Option<Vec<ClusterReference>>,
}

impl Sight {
    /// `limit`: how far the view's fog lets the walk see.
    fn of(shot: &WorldShot, view: &View, limit: WalkLimit) -> Self {
        let assets = &shot.preview.world.assets;
        let level = assets.visibility.as_ref().map(|level| (Arc::clone(level), level.walk_from(view, limit)));
        let by_pvs = !matches!(assets.game, Some(GameId::HaloCe | GameId::Halo2));
        let pvs = level.as_ref().filter(|_| by_pvs).and_then(|(level, _)| level.activation_row(level.cluster_of(view.position)?));
        Self { planes: view.frustum(), level, pvs }
    }

    /// How far `place` is outside the view's planes; below 0 inside.
    fn past(&self, place: [f32; 3]) -> f32 {
        past(&self.planes, place)
    }

    /// Whether `place` is in the picture and in what the portals leave open.
    /// What stands in front of it is not asked.
    fn sees(&self, place: [f32; 3]) -> bool {
        if self.past(place) > 0.0 {
            return false;
        }
        let Some((level, walk)) = &self.level else { return true };
        let (Some(walk), Some(cluster)) = (walk, level.cluster_of(place)) else { return false };
        walk.region.test_sphere(cluster, engine_point(place), 0.0)
    }

    /// [`Verdict::Pvs`] of Halo 2.
    fn portals_hide(&self, own: &EmitterCensus) -> bool {
        let walk = self.level.as_ref().and_then(|(_, walk)| walk.as_ref()).filter(|_| own.halo2);
        walk.zip(own.sphere).is_some_and(|(walk, sphere)| seen_from_cluster(&walk.region, own.location, &sphere) == Some(false))
    }

    /// [`Verdict::Pvs`] of what hangs on an object in Halo 2: the view queues it
    /// only with an object it collected (Sapien 0x8210B0), which is one that a
    /// portal shows in a cluster its root's sphere reaches (0x671700).
    fn carrier_hidden(&self, shot: &WorldShot, key: PartKey) -> bool {
        let objects = &shot.preview.world.objects;
        let object = ObjectIndex(key.run & 0x3FFF_FFFF);
        if objects.objects().game != GameId::Halo2 || key.run & 0x8000_0000 == 0 {
            return false;
        }
        let Some((level, Some(walk))) = &self.level else { return false };
        let Some(root) = objects.objects().get(object).map(|row| row.root) else { return false };
        let Some(start) = objects.row(root).cluster else { return true };
        let sphere = objects.attached_sphere(root);
        !object_clusters_in_sphere(&level.portals, start, sphere, false, usize::MAX)
            .into_iter()
            .any(|cluster| walk.region.test_sphere(cluster, engine_point(sphere.center), sphere.radius))
    }

    fn pvs_hides(&self, location: PartLocation) -> bool {
        self.pvs.as_ref().is_some_and(|row| match location {
            PartLocation::Unknown => false,
            PartLocation::Outside => true,
            PartLocation::Cluster(cluster) => !row.contains(&cluster),
        })
    }
}

fn past(planes: &[[f32; 4]], [x, y, z]: [f32; 3]) -> f32 {
    planes.iter().map(|plane| plane[0] * x + plane[1] * y + plane[2] * z - plane[3]).fold(f32::NEG_INFINITY, f32::max)
}

/// Where a camera has an effect's origin.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Edge {
    Above,
    Below,
    Left,
    Right,
    Behind,
    /// The control: in the picture.
    Inside,
}

impl Edge {
    const ALL: [Self; 6] = [Self::Above, Self::Behind, Self::Inside, Self::Left, Self::Below, Self::Right];
}

#[derive(Clone, Copy)]
struct Camera {
    at: [f32; 3],
    yaw: f32,
    pitch: f32,
}

impl Camera {
    fn view(self, game: GameId) -> View {
        view_at(game, self.at, self.yaw, self.pitch, SIZE)
    }
}

/// What stands at one place of one effect.
struct Target {
    kind: DrawnKind,
    effect: String,
    origin: [f32; 3],
    /// What the reference showed of it.
    places: Vec<[f32; 3]>,
    /// The smallest sphere of its emitters by the tag; none has one but
    /// particles from Halo 3 on.
    radius: Option<f32>,
    life: f32,
    emitters: BTreeSet<(Vec<u16>, usize)>,
}

/// What the samples of one camera add up to for a source.
struct Tally {
    row: Row,
    expected: usize,
    held: usize,
    drawn: usize,
    watched: Option<EmitterCensus>,
}

/// When a camera was looked through.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// It has stood still.
    Still,
    /// It has just turned back from two seconds of looking away.
    Back,
    /// It has stood still again.
    Again,
}

struct Case {
    verdict: Verdict,
    gate: &'static str,
    id: SourceId,
    line: String,
}

struct Sweep {
    game: GameId,
    level: String,
    tags: Tags,
    reference: WorldShot,
    watched: WorldShot,
    cases: Vec<Case>,
    /// Of an emitter over all cameras that had to show it: the particles the
    /// reference had in the picture, thinned as the watched one's are, and those
    /// drawn. Chance evens out here, a gate does not.
    totals: BTreeMap<(LookId, u32), [f32; 2]>,
    /// What a camera had drawn at least once.
    drawn: HashSet<LookId>,
    cameras: usize,
    /// Of them, those with an origin out of the picture.
    outside: usize,
    /// The effects cameras were found for.
    reached: BTreeSet<String>,
    unreached: usize,
}

struct Limits<'a> {
    /// Parts of the effects' names; empty: all.
    effects: &'a [&'a str],
    /// Only those with two emitters at one place.
    paired: bool,
    /// Effects at most, and places of each.
    most: usize,
    placements: usize,
    edges: &'a [Edge],
    /// Where the sweep of a level stops.
    time: Option<Duration>,
}

impl Sweep {
    fn open(game: GameId, scenario: &str, selection: Option<BspSelection>) -> Option<Self> {
        let reference = WorldShot::level(game, scenario, selection)?;
        let watched = WorldShot::level(game, scenario, selection)?;
        let tags = kit(game)?.tags();
        Some(Self {
            game,
            level: scenario.to_owned(),
            tags,
            reference,
            watched,
            cases: Vec::new(),
            totals: BTreeMap::new(),
            drawn: HashSet::new(),
            cameras: 0,
            outside: 0,
            reached: BTreeSet::new(),
            unreached: 0,
        })
    }

    fn step(&mut self, view: View, seconds: f64) {
        for _ in 0..(seconds * 60.0 / STEP as f64).ceil() as u64 {
            self.reference.step_under(view, STEP, false);
            self.watched.step_under(view, STEP, true);
        }
    }

    /// `bounding radius estimate` and `bounding radius override` as the effect
    /// tag has them. Not for what a particle started, whose tag is another.
    fn stored_radii(&self, effect: &str, emitter: &EmitterCensus) -> Option<[f32; 2]> {
        let (event, part) = emitter.part.filter(|_| emitter.path.is_empty())?;
        let tag = self.tags.raw((b"effe", effect)).ok()?;
        let system = tag.root().elements("events").into_iter().nth(event)?.elements("particle systems").into_iter().nth(usize::from(part))?;
        let emitters = system.elements("emitters");
        // The loaded system leaves out emitters it can't read.
        let stored = emitters.get(emitter.emitter).filter(|_| emitters.len() == emitter.emitters)?;
        Some([stored.real("bounding radius estimate"), stored.real("bounding radius override")])
    }

    /// The radius the game gives an emitter: the tag's override where it is not
    /// 0, read here from the tag, else the worked one.
    fn game_radius(&self, effect: &str, emitter: &EmitterCensus) -> f32 {
        self.stored_radii(effect, emitter).map(|[_, stands_in]| stands_in).filter(|&radius| radius != 0.0).unwrap_or(emitter.radius)
    }

    /// Everything the level shows with every cluster active, by its place.
    fn targets(&mut self) -> Vec<Target> {
        let camera = self.reference.opening_camera();
        let [x, y, z] = [camera.position.x, camera.position.y, camera.position.z];
        let view = view_at(self.game, [x, y, z], camera.yaw, camera.pitch, SIZE);
        self.reference.preview.world.every_cluster = true;
        let mut found: BTreeMap<(DrawnKind, String, [i32; 3]), Target> = BTreeMap::new();
        for _ in 0..4 {
            self.step(view, 0.5);
            for row in rows(&self.reference, &view).into_iter().filter(|row| !row.places.is_empty()) {
                let halved = row.origin.map(|axis| (axis * 2.0).round() as i32);
                let radius = row.emitter.as_ref().filter(|emitter| !emitter.halo2).map(|emitter| self.game_radius(&row.id.effect, emitter));
                let target = found.entry((row.id.kind, row.id.effect.clone(), halved)).or_insert_with(|| Target {
                    kind: row.id.kind,
                    effect: row.id.effect.clone(),
                    origin: row.origin,
                    places: Vec::new(),
                    radius,
                    life: 0.0,
                    emitters: BTreeSet::new(),
                });
                target.radius = target.radius.into_iter().chain(radius).reduce(f32::min);
                target.life = row.emitter.as_ref().map_or(target.life, |emitter| target.life.max(emitter.life));
                target.places.extend(row.places);
                target.emitters.insert((row.id.path, row.id.emitter));
            }
        }
        self.reference.preview.world.every_cluster = false;
        found.into_values().collect()
    }

    /// A camera with the origin of `target` at `edge` and what it shows in the
    /// picture. Of those, the one whose origin is farthest out of the picture
    /// where the game still draws it: the first to lose it when a sphere is too
    /// small.
    fn camera(&self, target: &Target, edge: Edge) -> Option<Camera> {
        const DISTANCES: [f32; 6] = [0.5, 1.0, 2.0, 4.0, 8.0, 14.0];
        const MARGINS: &[f32] = &[0.04, 0.15, 0.35];
        const PITCHES: [f32; 5] = [-0.6, -0.25, 0.0, 0.25, 0.6];
        const YAWS: usize = 8;
        let places: Vec<[f32; 3]> = target.places.iter().step_by(target.places.len() / 96 + 1).copied().collect();
        let enough = places.len().min(3).max(places.len() / 10);
        let reach = target.radius.map(|radius| radius * 0.9);
        let mut tries: Vec<((u8, f32, usize), Camera)> = Vec::new();
        for (yaw, pitch) in (0..YAWS).flat_map(|turn| PITCHES.map(|pitch| (turn as f32 * std::f32::consts::TAU / YAWS as f32, pitch))) {
            // Only the eye's place differs between the tries of one direction.
            let view = view_at(self.game, [0.0; 3], yaw, pitch, SIZE);
            let planes = view.frustum();
            let row = |at: usize| [view.view[0][at], view.view[1][at], view.view[2][at]];
            let across = |row: [f32; 3], scale: f32| row.map(|axis| axis * scale.signum());
            let right = across(row(0), view.projection[0][0]);
            let up = across(row(1), view.projection[1][1]);
            let half = [0, 1].map(|axis| view.projection[axis][axis].abs().max(1e-3).recip().atan());
            let margins: &[f32] = if matches!(edge, Edge::Behind | Edge::Inside) { &MARGINS[..1] } else { MARGINS };
            for (&distance, &margin) in DISTANCES.iter().flat_map(|distance| margins.iter().map(move |margin| (distance, margin))) {
                let toward = |side: [f32; 3], sign: f32, half: f32| -> [f32; 3] {
                    let (sin, cos) = (half + margin).sin_cos();
                    std::array::from_fn(|axis| view.forward[axis] * cos + side[axis] * sign * sin)
                };
                let direction = match edge {
                    Edge::Above => toward(up, 1.0, half[1]),
                    Edge::Below => toward(up, -1.0, half[1]),
                    Edge::Left => toward(right, -1.0, half[0]),
                    Edge::Right => toward(right, 1.0, half[0]),
                    Edge::Behind => view.forward.map(|axis| -axis),
                    Edge::Inside => view.forward,
                };
                let at: [f32; 3] = std::array::from_fn(|axis| target.origin[axis] - direction[axis] * distance);
                let from = |place: [f32; 3]| past(&planes, std::array::from_fn(|axis| place[axis] - at[axis]));
                let out = from(target.origin);
                if (out > 0.0) == (edge == Edge::Inside) {
                    continue;
                }
                let shown = places.iter().filter(|place| from(**place) <= 0.0).count();
                if shown < enough {
                    continue;
                }
                let order = match reach {
                    _ if edge == Edge::Inside => (0, 0.0),
                    Some(reach) if out <= reach => (0, -out),
                    Some(_) => (1, out),
                    None => (0, 0.0),
                };
                tries.push(((order.0, order.1, places.len() - shown), Camera { at, yaw, pitch }));
            }
        }
        tries.sort_by(|((group, out, hidden), _), ((others, other, more), _)| group.cmp(others).then(out.total_cmp(other)).then(hidden.cmp(more)));
        // The eye stands in the level, and its portals show the places too.
        tries.into_iter().take(400).map(|(_, camera)| camera).find(|camera| {
            let sight = Sight::of(&self.reference, &camera.view(self.game), WalkLimit::default());
            let stands = sight.level.as_ref().is_none_or(|(level, _)| level.cluster_of(camera.at).is_some());
            stands && places.iter().filter(|place| sight.sees(**place)).count() >= enough
        })
    }

    /// `samples` pictures of both worlds, 0.2 s apart.
    fn look(&mut self, view: View, samples: usize) -> (Sight, BTreeMap<SourceId, Tally>) {
        let input = self.watched.input(view);
        self.watched.frame(&input);
        let sight = Sight::of(&self.watched, &view, last_limit());
        let mut tallies: BTreeMap<SourceId, Tally> = BTreeMap::new();
        for sample in 0..samples {
            if sample > 0 {
                self.step(view, 0.2);
            }
            let seen = |row: &Row| row.places.iter().filter(|place| sight.sees(**place)).count();
            for mut row in rows(&self.reference, &view) {
                if !matches!(row.id.kind, DrawnKind::Particles | DrawnKind::Sprite) {
                    continue;
                }
                let count = seen(&row);
                if count > 0 {
                    row.places.clear();
                    let id = row.id.clone();
                    tallies.entry(id).or_insert_with(|| Tally { row, expected: 0, held: 0, drawn: 0, watched: None }).expected += count;
                }
            }
            let input = self.watched.input(view);
            let (_, drawn): (_, DrawnParts) = drawn_by(|| self.watched.frame(&input));
            for mut row in rows(&self.watched, &view) {
                let count = seen(&row);
                let itself = !matches!(row.id.kind, DrawnKind::Particles | DrawnKind::Sprite);
                let handed = drawn.contains(&(row.id.kind, row.key)) && row.emitter.as_ref().is_none_or(|emitter| emitter.drawn);
                if handed && count > 0 {
                    self.drawn.insert(row.id.look());
                }
                let watched = row.emitter.clone();
                row.places.clear();
                let tally = if itself && count > 0 {
                    let id = row.id.clone();
                    let tally = tallies.entry(id).or_insert_with(|| Tally { row, expected: 0, held: 0, drawn: 0, watched: None });
                    tally.expected += count;
                    tally
                } else if let Some(tally) = tallies.get_mut(&row.id) {
                    tally
                } else {
                    continue;
                };
                tally.held += count;
                tally.drawn += if handed { count } else { 0 };
                let fuller = |known: &EmitterCensus| watched.as_ref().is_some_and(|own| own.held > known.held);
                if tally.watched.as_ref().is_none_or(fuller) {
                    tally.watched = watched;
                }
            }
        }
        (sight, tallies)
    }

    /// Looks through `view` and keeps what is missing. `stood`: for how many
    /// seconds the camera has been here, and since it last looked away.
    fn compare(&mut self, (camera, edge): (Camera, Edge), view: View, phase: Phase, stood: [f64; 2]) {
        let (sight, tallies) = self.look(view, if phase == Phase::Back { 1 } else { SAMPLES });
        for (id, tally) in tallies {
            let Tally { row, expected, held, drawn, watched } = &tally;
            let (expected, held, drawn) = (*expected, *held, *drawn);
            // One that thins out by its level of detail has fewer in the game.
            let whole = watched.as_ref().is_none_or(|own| own.lod >= 0.999);
            let missing = expected >= SHOWN && drawn == 0 || whole && expected >= MANY && drawn * 2 < expected;
            // Just back, only what goes on or stands still off the screen is
            // to be there: the game empties the rest.
            if phase == Phase::Back && row.emitter.as_ref().is_some_and(|own| own.halo2 || !own.continues && !own.freezes) {
                continue;
            }
            let own = watched.as_ref().or(row.emitter.as_ref());
            // What the watched world has of it but does not draw is a draw gate's.
            let lacks = held * 2 < expected;
            let gate = match watched {
                Some(own) if !lacks && own.view_lod <= 0.0 => "draw: level of detail",
                Some(own) if !lacks && !own.drawn => "draw: sphere",
                _ if !lacks => "draw: part (cluster, PVS, carrier, material)",
                None if row.id.kind == DrawnKind::Particles => "not running",
                None => "not held",
                Some(own) if own.halo2 && own.unseen > 0 && !own.continues => "emptied: unseen",
                Some(own) if own.lod <= 0.0 => "emission: level of detail",
                Some(own) if !own.seen => "emission: off the screen",
                Some(own) if !own.runs => "emission: event over",
                Some(_) => "emission: other (pool, burst, just filling)",
            };
            let radius = own.filter(|own| !own.halo2).map(|own| self.game_radius(&id.effect, own));
            // One that never emitted here does not know its place yet; the
            // reference does. What a particle started is elsewhere in each world.
            let origin = own.filter(|_| !id.path.is_empty()).map_or(row.origin, |own| own.origin);
            let reach = own.zip(radius).map(|(own, radius)| radius + own.location_radius);
            let verdict = if sight.pvs_hides(row.location) || sight.carrier_hidden(&self.watched, row.key) || own.is_some_and(|own| sight.portals_hide(own)) {
                Verdict::Pvs
            } else if reach.is_some_and(|reach| sight.past(origin) > reach) {
                Verdict::Game
            } else if own.is_some_and(|own| own.view_lod <= 0.0) {
                Verdict::Distance
            } else if lacks && (row.dies_unseen || own.is_some_and(|own| own.halo2 && own.unseen > 1 && !own.continues)) {
                Verdict::Unseen
            } else if lacks && own.is_some_and(|own| {
                // What goes on or stands still off the screen loses nothing by
                // a look away, but one that stands still gains nothing either.
                let since = stood[usize::from(!own.continues && !own.freezes)];
                let since = if own.freezes && !own.continues && phase != Phase::Still { since - AWAY } else { since };
                !own.halo2 && (own.burst || f64::from(own.life) > since)
            }) {
                Verdict::Refill
            } else if missing && held == 0 && gate.starts_with("emission: ") && own.is_some_and(|own| own.seen && own.lod > 0.0 && expected as f32 * own.lod < CHANCE) {
                Verdict::Few
            } else {
                Verdict::Ours
            };
            if matches!(verdict, Verdict::Ours | Verdict::Few) && row.emitter.is_some() {
                // The unwatched world makes them all by their level of detail too.
                let total = self.totals.entry((id.look(), id.slot)).or_default();
                *total = [total[0] + expected as f32 * own.map_or(1.0, |own| own.lod), total[1] + drawn as f32];
            }
            if !missing {
                continue;
            }
            let line = self.line((camera, edge), &id, phase, (row, own), [expected, held, drawn], &sight);
            self.cases.push(Case { verdict, gate, id, line });
        }
    }

    /// A case's columns after the verdict and the gate ([`COLUMNS`]).
    fn line(&self, (camera, edge): (Camera, Edge), id: &SourceId, phase: Phase, (row, own): (&Row, Option<&EmitterCensus>), counts: [usize; 3], sight: &Sight) -> String {
        let or_dash = |value: Option<f32>| value.map_or_else(|| "-".to_owned(), |value| format!("{value:.3}"));
        let stored = own.and_then(|own| self.stored_radii(&id.effect, own));
        let system = own.and_then(|own| own.part).map_or_else(|| format!("slot {}", id.slot), |(event, part)| format!("event {event} system {part}"));
        let path: String = id.path.iter().map(|child| format!(" child {child}")).collect();
        let flags = own.map_or_else(String::new, |own| {
            [(own.continues, "continue"), (own.freezes, "freeze"), (own.burst, "burst"), (own.halo2, "halo2")].iter().filter(|(set, _)| *set).map(|(_, name)| *name).collect::<Vec<_>>().join(",")
        });
        let origin = row.origin;
        let [x, y, z] = camera.at;
        let [ox, oy, oz] = origin;
        let [expected, held, drawn] = counts;
        [
            self.game.to_string(), self.level.clone(), id.effect.clone(), format!("{:?}", id.kind), format!("{system}{path}"), id.emitter.to_string(), id.host.clone(),
            format!("{edge:?}"), format!("{phase:?}"), or_dash(own.map(|own| own.radius)), or_dash(own.map(|own| own.location_radius)),
            or_dash(stored.map(|[estimate, _]| estimate)), or_dash(stored.map(|[_, stands_in]| stands_in)), flags,
            or_dash(own.map(|own| own.lod)), format!("{:.2}", away(camera.at, origin)), format!("{:.3}", sight.past(origin)),
            expected.to_string(), held.to_string(), drawn.to_string(), expected.saturating_sub(drawn).to_string(), own.map_or_else(|| "-".to_owned(), |own| own.held.to_string()),
            format!("{x:.3} {y:.3} {z:.3} yaw {:.4} pitch {:.4}", camera.yaw, camera.pitch), format!("{ox:.3} {oy:.3} {oz:.3}"),
        ].join("\t")
    }

    /// Stands still, turns away for two seconds and comes back.
    fn visit(&mut self, camera: Camera, edge: Edge, life: f32) {
        let settle = (f64::from(life) * 1.2 + 0.5).clamp(1.5, LONGEST_WAIT);
        let view = camera.view(self.game);
        self.step(view, settle);
        self.compare((camera, edge), view, Phase::Still, [settle; 2]);
        let turned = Camera { yaw: camera.yaw + std::f32::consts::PI, ..camera };
        self.step(turned.view(self.game), AWAY);
        self.step(view, 0.1);
        self.compare((camera, edge), view, Phase::Back, [settle + AWAY + 0.1, 0.1]);
        let again = settle.min(3.0);
        self.step(view, again);
        self.compare((camera, edge), view, Phase::Again, [settle + AWAY + 0.1 + again, 0.1 + again]);
        self.cameras += 1;
        self.outside += usize::from(edge != Edge::Inside);
    }

    fn run(&mut self, limits: &Limits<'_>) {
        let began = Instant::now();
        let mut tags: BTreeMap<(DrawnKind, String), Vec<Target>> = BTreeMap::new();
        for target in self.targets() {
            let wanted = limits.effects.is_empty() || limits.effects.iter().any(|part| target.effect.contains(part));
            if wanted && (!limits.paired || target.emitters.iter().any(|(_, emitter)| *emitter > 0)) {
                tags.entry((target.kind, target.effect.clone())).or_default().push(target);
            }
        }
        let mut tags: Vec<Vec<Target>> = tags.into_values().take(limits.most).collect();
        for places in &mut tags {
            // The fullest first.
            places.sort_by_key(|target| std::cmp::Reverse(target.places.len()));
            places.truncate(limits.placements);
        }
        // Every effect once before any has a second camera.
        for round in 0..limits.placements * limits.edges.len() {
            for places in &tags {
                let place = round % limits.placements;
                let Some(target) = places.get(place) else { continue };
                let edge = limits.edges[(round / limits.placements + place) % limits.edges.len()];
                if limits.time.is_some_and(|time| began.elapsed() >= time) {
                    self.unreached += 1;
                    continue;
                }
                let Some(camera) = self.camera(target, edge) else { continue };
                self.reached.insert(target.effect.clone());
                self.visit(camera, edge, target.life);
            }
        }
        for case in &mut self.cases {
            if case.verdict == Verdict::Ours && !self.drawn.contains(&case.id.look()) && case.gate.starts_with("draw: part") {
                case.verdict = Verdict::NeverDrawn;
            }
        }
    }

    fn ours(&self) -> impl Iterator<Item = &Case> {
        self.cases.iter().filter(|case| case.verdict == Verdict::Ours)
    }

    /// The emitters that lost most of their particles over all cameras.
    fn lost(&self) -> Vec<String> {
        let lost = self.totals.iter().filter(|(_, [expected, drawn])| *expected >= LASTING && *drawn * 2.0 < *expected);
        lost.map(|((look, slot), [expected, drawn])| format!("{look:?} slot {slot}: {drawn} of {expected:.0}")).collect()
    }

    /// The cases, a line each, and how many of each kind an effect has.
    fn report(&self) -> String {
        let mut out = String::new();
        let mut effects: BTreeMap<(Verdict, &str, &str), usize> = BTreeMap::new();
        for case in &self.cases {
            let _ = writeln!(out, "{:?}\t{}\t{}", case.verdict, case.gate, case.line);
            *effects.entry((case.verdict, case.id.effect.as_str(), case.gate)).or_default() += 1;
        }
        let _ = writeln!(
            out, "# {} {}: {} cameras, {} with the origin out of the picture, {} effects, {} cameras out of time, {} OURS",
            self.game, self.level, self.cameras, self.outside, self.reached.len(), self.unreached, self.ours().count(),
        );
        for lost in self.lost() {
            let _ = writeln!(out, "# LOST\t{lost}");
        }
        for ((verdict, effect, gate), count) in effects {
            let _ = writeln!(out, "# {verdict:?}\t{count}\t{effect}\t{gate}");
        }
        out
    }
}

const COLUMNS: &str = "verdict\tgate\tgame\tlevel\teffect\tkind\tsystem\temitter\thost\torigin at\tphase\tradius used\tlocation radius\tstored estimate\toverride\tflags\tlevel of detail\tdistance\torigin past the planes\texpected\theld\tdrawn\tmissing\tin all\tcamera\torigin";

/// The levels swept when `BLAM_SWEEP_LEVELS` names none.
const SWEPT: [(GameId, &str); 10] = [
    (GameId::HaloCe, r"levels\a30\a30"),
    (GameId::Halo2, r"scenarios\solo\03a_oldmombasa\03a_oldmombasa"),
    (GameId::Halo3, r"levels\multi\s3d_turf\s3d_turf"),
    (GameId::Halo3, r"levels\multi\guardian\guardian"),
    (GameId::Halo3Odst, r"levels\atlas\sc100\sc100"),
    (GameId::HaloReach, r"levels\solo\m10\m10"),
    (GameId::HaloReach, r"levels\multi\30_settlement\30_settlement"),
    (GameId::Halo4, r"environments\solo\m60_rescue\m60_rescue"),
    (GameId::Halo4, r"levels\multi\z11_valhalla\z11_valhalla"),
    (GameId::Halo2Amp, r"levels\sway\ca_zanzibar\ca_zanzibar"),
];

const GAMES: [GameId; 7] = [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp];

fn variable(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|value| !value.is_empty())
}

fn game_named(name: &str) -> GameId {
    GAMES.into_iter().find(|game| game.as_str() == name).unwrap_or_else(|| panic!("no game {name}: {}", GAMES.map(|game| game.as_str()).join(", ")))
}

/// `game:scenario` or `game:scenario@zone set`, `;` between them.
fn levels_named(list: &str) -> Vec<(GameId, String, Option<BspSelection>)> {
    list.split(';').map(str::trim).filter(|level| !level.is_empty()).map(|level| {
        let (game, scenario) = level.split_once(':').unwrap_or_else(|| panic!("{level}: game:scenario"));
        let (scenario, zone) = scenario.split_once('@').map_or((scenario, None), |(scenario, zone)| (scenario, Some(zone)));
        let zone = zone.map(|zone| BspSelection::ZoneSet(zone.parse::<u16>().unwrap_or_else(|why| panic!("{level}: zone set {zone}: {why}"))));
        (game_named(game), scenario.to_owned(), zone)
    }).collect()
}

/// Run by hand, by the environment:
/// - `BLAM_SWEEP_LEVELS`: [`levels_named`]; without it [`SWEPT`].
/// - `BLAM_SWEEP_GAMES`: only these of them, `,` between them.
/// - `BLAM_SWEEP_EFFECTS`: only effects whose name has one of these in it.
/// - `BLAM_SWEEP_PLACES`: places of each effect, 4.
/// - `BLAM_SWEEP_SECONDS`: when a level gets no more cameras, 60.
/// - `BLAM_SWEEP_OUT`: the file, else the scratch folder of the system.
///
/// It fails when a case is [`Verdict::Ours`] or a level panicked, after every
/// level has had its turn. Control: with the override in `bounding_radius`
/// (`blam-sim/src/effects/particles/emitter.rs`) left out, s3d_turf's
/// `dripping_waterpipe_point_bright` is.
#[test]
#[ignore = "sweeps whole levels: run by hand"]
fn no_effect_is_lost_with_its_origin_off_the_screen() {
    let games: Option<Vec<GameId>> = variable("BLAM_SWEEP_GAMES").map(|list| list.split(',').map(|name| game_named(name.trim())).collect());
    let levels = variable("BLAM_SWEEP_LEVELS").map_or_else(|| Vec::from(SWEPT.map(|(game, level)| (game, level.to_owned(), None))), |list| levels_named(&list));
    let effects = variable("BLAM_SWEEP_EFFECTS").unwrap_or_default();
    let effects: Vec<&str> = effects.split(',').map(str::trim).filter(|part| !part.is_empty()).collect();
    let number = |name: &str, usual: usize| variable(name).map_or(usual, |value| value.parse::<usize>().unwrap_or_else(|why| panic!("{name}: {why}")));
    let limits = Limits {
        effects: &effects,
        paired: false,
        most: usize::MAX,
        placements: number("BLAM_SWEEP_PLACES", 4).max(1),
        edges: &Edge::ALL,
        time: Some(Duration::from_secs(number("BLAM_SWEEP_SECONDS", 60) as u64)),
    };
    let file = variable("BLAM_SWEEP_OUT").map_or_else(|| std::env::temp_dir().join("offscreen_sweep.tsv"), PathBuf::from);
    let mut text = format!("{COLUMNS}\n");
    let mut failed = Vec::new();
    for (game, scenario, selection) in levels {
        if games.as_ref().is_some_and(|games| !games.contains(&game)) {
            continue;
        }
        let began = Instant::now();
        let swept = catch_unwind(AssertUnwindSafe(|| {
            let mut sweep = Sweep::open(game, &scenario, selection)?;
            sweep.run(&limits);
            Some((sweep.report(), sweep.ours().count()))
        }));
        let of_level = match swept {
            Ok(Some((report, ours))) => {
                if ours > 0 || report.contains("\n# LOST") {
                    failed.push(format!("{game} {scenario}: {ours} cases"));
                }
                report
            }
            Ok(None) => format!("# {game} {scenario}: skipped\n"),
            Err(why) => {
                let why = why.downcast_ref::<String>().map(String::as_str).or_else(|| why.downcast_ref::<&str>().copied()).unwrap_or("no text");
                failed.push(format!("{game} {scenario}: panicked: {why}"));
                format!("# {game} {scenario}: panicked: {}\n", why.replace('\n', " "))
            }
        };
        for line in of_level.lines().filter(|line| line.starts_with('#')) {
            eprintln!("{line}");
        }
        eprintln!("# {:.0} s", began.elapsed().as_secs_f32());
        text.push_str(&of_level);
        // A crash later on leaves what is known.
        std::fs::write(&file, &text).unwrap_or_else(|why| panic!("{}: {why}", file.display()));
    }
    eprintln!("{}", file.display());
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// Sweeps the effects of a level whose names have one of `effects` in them;
/// each must be found, drawn, and seen with its origin out of the picture.
fn none_is_lost(game: GameId, scenario: &str, effects: &[&str], paired: bool) {
    let Some(mut sweep) = Sweep::open(game, scenario, None) else { return };
    let limits = Limits { effects, paired, most: 2, placements: 4, edges: &[Edge::Above, Edge::Behind, Edge::Inside], time: None };
    sweep.run(&limits);
    for name in effects {
        assert!(sweep.reached.iter().any(|effect| effect.contains(name)), "control: {scenario} has no {name} a camera can see: {:?}", sweep.reached);
        assert!(sweep.drawn.iter().any(|(_, effect, ..)| effect.contains(name)), "control: no camera had {name} drawn");
    }
    assert!(sweep.outside > 0, "control: no camera had an origin out of the picture");
    assert!(sweep.ours().count() == 0 && sweep.lost().is_empty(), "{COLUMNS}\n{}", sweep.report());
}

/// s3d_turf's water falls from pipes above the view: an override of 5 where the
/// worked radius is smaller.
#[test]
fn turfs_pipes_run_with_their_ends_off_the_screen() {
    none_is_lost(GameId::Halo3, r"levels\multi\s3d_turf\s3d_turf", &["dripping_waterpipe_point_bright"], false);
}

/// The crests of m10's waterfalls.
#[test]
fn m10s_waterfalls_fall_with_their_crests_off_the_screen() {
    none_is_lost(GameId::HaloReach, r"levels\solo\m10\m10", &["_crest"], false);
}

/// The drips that m60's structure metadata places.
#[test]
fn m60s_drips_fall_with_their_origin_off_the_screen() {
    none_is_lost(GameId::Halo4, r"environments\solo\m60_rescue\m60_rescue", &["water_drips_single"], false);
}

/// Two emitters at one place: one in view keeps both emitting.
#[test]
fn emitters_that_share_a_place_go_on_with_it_off_the_screen() {
    none_is_lost(GameId::HaloReach, r"levels\solo\m10\m10", &[], true);
}
