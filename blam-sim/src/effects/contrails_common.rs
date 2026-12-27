//! Halo CE's `contrail` and its Halo 2 descendant: the form both tags become,
//! one running contrail with a line of points for each of its markers, and the
//! ribbon between the points. Both games name the fields alike and step alike;
//! what differs is in [`ContrailRules`] and, for how a point is thrown, in
//! `contrails_halo1` and `contrails_halo2`.
//!
//! One contrail holds up to four lines, one per marker (Halo CE `0x5C5250`
//! asks `0x4A42B0` for at most four, Halo 2 `0x738F80` its `0x9CD000`): they
//! share the density, the sequence, the scroll, the time to the next point and
//! the random stream, so every line shows the same frame.

use std::collections::VecDeque;
use std::sync::Arc;

use blam_tags::TagStruct;
use blam_tags::bitmap::BitmapHeader;
use blam_tags::game::GameId;
use blam_tags::math::real_math::{checked_unit, cross, dot, minus, plus};
use blam_tags::render_method::AlphaBlendMode;
use blam_tags_definitions::runtime::TagReference;

use crate::effects::classic_effects::CeSpriteLook;
use crate::effects::contrails_halo1;
use crate::effects::contrails_halo2;
use crate::effects::sort_bias::SortBias;
use crate::effects::surroundings::{Surroundings, WindUse};
use crate::effects::trail_world::TrailQuad;
use crate::game::game_clock::StepPolicy;
use crate::math::function_definitions_halo1::transition_evaluate;
use crate::math::random_math::Random;
use crate::math::random_math_halo1::CeRandom;
use crate::objects::object_functions::names::FunctionValue;
use crate::physics::point_physics::{PhysicsConstants, PointPhysicsDefinition};
use crate::tag_files::runtime_tag::BuildContext;
use crate::tag_files::tag_options_halo1::{CeOption, FadeMode, TransitionFunction};

/// How a game steps its contrails.
#[derive(Debug, Clone, Copy)]
pub struct ContrailRules {
    pub step: StepPolicy,
    /// Seconds run before the first frame, so a contrail that is on at rest
    /// is there at once.
    pub pre_roll: f32,
    /// Points a line holds. The games share a pool of 1,024 among 256
    /// contrails (Halo CE `0x4BB6F0`).
    pub most_points: u16,
    pub most_lines: u8,
    /// Switched on or off after it was made, a contrail lets go one point of
    /// density 0; one that is on when it is made starts with the function's
    /// value.
    pub late_start_empty: bool,
    /// Drawn from Halo CE's generator, and by its rules.
    pub halo1_random: bool,
}

impl ContrailRules {
    /// `game_frame` (`0x4BDE90`) hands `contrails_update` (`0x5C4CF0`) the
    /// ticks that passed, each 1/30 s, and skips it when none did
    /// (`0x4BDF15`). First point `0x4AABC5`, switch `0x5C4D69`.
    pub const HALO1: Self = Self {
        step: StepPolicy::OwedTicks { rate: 30.0, most: 2 },
        pre_roll: 0.0,
        most_points: 256,
        most_lines: 4,
        late_start_empty: true,
        halo1_random: true,
    };
    /// `0x5E73F0` runs `contrails_update` (`0x73A2A0`) once per rendered
    /// frame, by the frame's seconds. First point `0x739710`.
    pub const HALO2: Self = Self {
        step: StepPolicy::PerFrame,
        pre_roll: 4.0,
        most_points: 256,
        most_lines: 4,
        late_start_empty: true,
        halo1_random: false,
    };

    fn physics(&self) -> &'static PhysicsConstants {
        PhysicsConstants::of(if self.halo1_random { GameId::HaloCe } else { GameId::Halo2 })
    }
}

/// A `contrail` tag of Halo CE or Halo 2.
#[derive(Debug, Clone)]
pub struct ClassicTrailDefinition {
    pub tag: TagReference,
    pub rules: &'static ContrailRules,
    pub first_point_unfaded: bool,
    pub last_point_unfaded: bool,
    pub edge_fades_slowly: bool,
    pub scales: ContrailScales,
    /// Points a second.
    pub rate: f32,
    pub velocity: [f32; 2],
    pub cone: f32,
    /// `render type`; none for a number with no name, which draws nothing.
    pub shape: Option<ContrailShape>,
    pub repeats: [f32; 2],
    pub scroll: [f32; 2],
    pub animation_rate: f32,
    pub bitmap: Option<TagReference>,
    /// First image and count of each sequence, in `bitmap`.
    pub sequences: Vec<[usize; 2]>,
    pub first_sequence: i32,
    pub sequence_count: i32,
    pub blend: ContrailBlend,
    pub fade_mode: FadeMode,
    pub sort: SortBias,
    /// At least one.
    pub states: Vec<ContrailState>,
}

/// `render type`: how a contrail lies in space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContrailShape {
    Vertical,
    Horizontal,
    /// Built as [`Self::Horizontal`], but neither game draws it.
    MediaMapped,
    /// Neither game draws it.
    GroundMapped,
    ViewerFacing,
    /// Neither game draws it.
    DoubleMarkerLinked,
}

impl ContrailShape {
    fn read(root: TagStruct<'_>) -> Option<Self> {
        match &*root.option("render type") {
            "vertical orientation" => Some(Self::Vertical),
            "horizontal orientation" => Some(Self::Horizontal),
            "media mapped" => Some(Self::MediaMapped),
            "ground mapped" => Some(Self::GroundMapped),
            "viewer facing" => Some(Self::ViewerFacing),
            "double-marker linked" => Some(Self::DoubleMarkerLinked),
            _ => None,
        }
    }

    /// Both games leave out media and ground mapped by a mask (CE Sapien
    /// `0x6745E0`, halo2_tag_test `0x6D2450`).
    fn is_drawn(self) -> bool {
        match self {
            Self::Vertical | Self::Horizontal | Self::ViewerFacing => true,
            Self::MediaMapped | Self::GroundMapped | Self::DoubleMarkerLinked => false,
        }
    }
}

/// How the ribbon meets the picture behind it.
#[derive(Debug, Clone, PartialEq)]
pub enum ContrailBlend {
    /// The tag holds the same `effect` shader as a sprite's, second map and all
    /// (CE Sapien `0x6746C0` hands it to `0x571C10`).
    Halo1(Arc<CeSpriteLook>),
    /// `own_color`: `dont't inherit object change color`.
    Halo2 { blend: AlphaBlendMode, nonlinear_tint: bool, own_color: bool },
}

/// One of `point states`.
#[derive(Debug, Clone, PartialEq)]
pub struct ContrailState {
    pub duration: [f32; 2],
    pub transition: [f32; 2],
    /// None: the point stays where it was let go.
    pub physics: Option<Arc<PointPhysicsDefinition>>,
    pub width: f32,
    /// Alpha, red, green and blue, lower and upper.
    pub colors: [[f32; 4]; 2],
    pub scaled: StateScales,
}

/// What a point state's `scale flags` scale by the density the point was let
/// go with; ranges as their lower bound and delta.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StateScales {
    pub duration: [bool; 2],
    pub transition: [bool; 2],
    pub width: bool,
    pub color: bool,
}

impl ClassicTrailDefinition {
    /// What both tags name alike. `blend` and `sort` are the game's own.
    pub(super) fn read(
        cx: &BuildContext<'_>,
        root: TagStruct<'_>,
        rules: &'static ContrailRules,
        blend: ContrailBlend,
        sort: SortBias,
    ) -> Self {
        let flag = |option: &str| root.has_flag("flags", option);
        let bitmap = root.reference("bitmap");
        let sequences = bitmap
            .and_then(|bitmap| cx.noted(cx.runtime::<BitmapHeader>(bitmap, &())))
            .map_or_else(Vec::new, |bitmap| sequence_ranges(&bitmap));
        // The load step of both games (Halo CE `0x5A3AF0`, Halo 2 `0x6C5210`).
        let rate = root.real("point generation rate");
        let rate = if rate == 0.0 { 30.0 } else { rate };
        Self {
            tag: TagReference { group: Some(cx.key().group), path: cx.key().name.as_str().to_owned() },
            rules,
            first_point_unfaded: flag("first point unfaded"),
            last_point_unfaded: flag("last point unfaded"),
            edge_fades_slowly: flag("edge effect fades slowly"),
            scales: ContrailScales::read(root),
            rate,
            velocity: root.bounds("point velocity"),
            cone: root.real("point velocity cone angle"),
            shape: ContrailShape::read(root),
            repeats: [root.real("texture repeats u"), root.real("texture repeats v")],
            scroll: [root.real("texture animation u"), root.real("texture animation v")],
            animation_rate: root.real("animation rate"),
            bitmap: bitmap.map(|bitmap| TagReference { group: Some(bitmap.group), path: bitmap.name.to_owned() }),
            sequences,
            first_sequence: root.int("first sequence index") as i32,
            sequence_count: root.int("sequence count") as i32,
            blend,
            // `contrail_fade` fades a number with no name as perpendicular.
            fade_mode: FadeMode::read(root, "framebuffer fade mode").unwrap_or(FadeMode::WhenPerpendicular),
            sort,
            states: root.elements("point states").into_iter().map(|state| ContrailState::read(cx, state)).collect(),
        }
    }

    /// Heap bytes, for the form's budget.
    pub(super) fn heap_bytes(&self) -> usize {
        self.states.capacity() * size_of::<ContrailState>() + self.sequences.capacity() * size_of::<[usize; 2]>()
    }

    /// Whether the game draws it at all.
    pub(super) fn is_drawn(&self) -> bool {
        self.shape.is_some_and(ContrailShape::is_drawn)
    }

    /// Halo CE's scroll and frames always run; Halo 2's only for a tag whose
    /// own texture animation moves (`0x73A2A0`).
    fn moves_texture(&self) -> bool {
        self.rules.halo1_random || self.scroll.iter().any(|speed| *speed > 0.0)
    }
}

impl ContrailState {
    fn read(cx: &BuildContext<'_>, state: TagStruct<'_>) -> Self {
        let color = |name: &str| {
            let [red, green, blue, alpha] = state.argb(name);
            [alpha, red, green, blue]
        };
        Self {
            duration: state.bounds("duration"),
            transition: state.bounds("transition duration"),
            physics: state
                .reference("physics")
                .and_then(|physics| cx.noted(cx.runtime::<PointPhysicsDefinition>(physics, &()))),
            width: state.real("width"),
            colors: [color("color lower bound"), color("color upper bound")],
            scaled: StateScales::read(state),
        }
    }
}

impl StateScales {
    fn read(state: TagStruct<'_>) -> Self {
        let set = |option: &str| state.has_flag("scale flags", option);
        Self {
            duration: [set("duration"), set("duration delta")],
            transition: [set("transition duration"), set("transition duration delta")],
            width: set("width"),
            color: set("color"),
        }
    }
}

/// Each of a bitmap's sequences as its first image and image count.
fn sequence_ranges(bitmap: &BitmapHeader) -> Vec<[usize; 2]> {
    bitmap
        .sequences
        .iter()
        .map(|sequence| [sequence.first_bitmap_index.max(0) as usize, sequence.bitmap_count.max(0) as usize])
        .collect()
}

/// What a contrail's root `scale flags` scale by its function value (its
/// density), by name; ranges as their lower bound and delta.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ContrailScales {
    pub rate: bool,
    pub velocity: [bool; 2],
    pub cone: bool,
    pub animation_rate: bool,
    pub repeats: [bool; 2],
    pub scroll: [bool; 2],
}

impl ContrailScales {
    fn read(root: TagStruct<'_>) -> Self {
        let set = |option: &str| root.has_flag("scale flags", option);
        Self {
            rate: set("point generation rate"),
            velocity: [set("point velocity"), set("point velocity delta")],
            cone: set("point velocity cone angle"),
            animation_rate: set("sequence animation rate"),
            repeats: [set("texture scale u"), set("texture scale v")],
            scroll: [set("texture animation u"), set("texture animation v")],
        }
    }
}

/// `value`, times `scale` when `scaled`: `contrail_scale_value`.
pub(super) fn scaled_by(value: f32, scaled: bool, scale: f32) -> f32 {
    value * if scaled { scale } else { 1.0 }
}

/// `contrail_point_scaled_range`: a range at `random`, its lower bound and
/// its delta each by `scale` where `scaled` says.
pub(super) fn scaled_range(bounds: [f32; 2], scaled: [bool; 2], scale: f32, random: f32) -> f32 {
    scaled_by(bounds[0], scaled[0], scale) + random * scaled_by(bounds[1] - bounds[0], scaled[1], scale)
}

/// Which frame of its bitmap a contrail shows, and how long it has.
#[derive(Debug, Clone, Copy, PartialEq)]
struct ContrailSequence {
    sequence: i32,
    frame: i32,
    frame_time: f32,
}

impl Default for ContrailSequence {
    /// None yet: the first [`Self::next_frame`] picks one.
    fn default() -> Self {
        Self {
            sequence: -1,
            frame: 0,
            frame_time: 0.0,
        }
    }
}

impl ContrailSequence {
    /// `contrail_next_frame`: the next frame of the sequence, or past its
    /// last (or with none yet) frame 0 of a random sequence of the tag's
    /// `first` and `count`; `random` is asked only then.
    fn next_frame(
        &mut self,
        sequences: &[[usize; 2]],
        first: i32,
        count: i32,
        random: impl FnOnce() -> f32,
    ) {
        self.frame_time = 0.0;
        self.frame += 1;
        let frames = usize::try_from(self.sequence)
            .ok()
            .and_then(|at| sequences.get(at))
            .map_or(0, |sequence| sequence[1]);
        if self.sequence < 0 || self.frame < 0 || self.frame as usize >= frames {
            self.sequence = first + (random() * count as f32) as i32;
            self.frame = 0;
        }
    }

    /// `step` seconds at `rate` frames a second: nothing at no rate.
    fn advance(
        &mut self,
        rate: f32,
        step: f32,
        sequences: &[[usize; 2]],
        first: i32,
        count: i32,
        mut random: impl FnMut() -> f32,
    ) {
        if rate <= 0.0 {
            return;
        }
        let mut left = step;
        loop {
            let span = 1.0 / rate - self.frame_time;
            if span > left {
                self.frame_time += left;
                break;
            }
            self.next_frame(sequences, first, count, &mut random);
            // A frame shorter than `left`'s precision would never use it up.
            if left - span == left {
                break;
            }
            left -= span;
            if left <= 0.0 {
                break;
            }
        }
    }

    /// The image of `sequences` it shows: image 0 with no sequence.
    fn image(&self, sequences: &[[usize; 2]]) -> usize {
        usize::try_from(self.sequence)
            .ok()
            .and_then(|at| sequences.get(at))
            .map_or(0, |[first, _]| first + self.frame.max(0) as usize)
    }
}

/// `contrail_compute_new_point_count`: how many points come due over `step`
/// at `rate` a second, `until_next` the time left to the next; at most
/// `most` and one.
fn points_due(until_next: &mut f32, rate: f32, step: f32, most: usize) -> usize {
    let period = if rate != 0.0 { 1.0 / rate } else { f32::MAX };
    let mut count = 0;
    let mut left = step;
    while *until_next <= left {
        left -= *until_next;
        *until_next = period;
        count += 1;
        if left == 0.0 || count > most {
            break;
        }
    }
    *until_next -= left.max(0.0).min(*until_next);
    count
}

/// Where point `added` of the `count` a frame lets go lands: on the way from
/// the line's head (its place, velocity and density) to the new one, the
/// last on the new one; with no head, the new one.
fn spread_point(
    head: Option<([f32; 3], [f32; 3], f32)>,
    new: ([f32; 3], [f32; 3], f32),
    added: usize,
    count: usize,
) -> ([f32; 3], [f32; 3], f32) {
    match head.filter(|_| added < count) {
        Some((from, from_velocity, from_density)) => {
            let t = added as f32 / count as f32;
            let lerp = |from: [f32; 3], to: [f32; 3]| -> [f32; 3] {
                std::array::from_fn(|axis| from[axis] * (1.0 - t) + to[axis] * t)
            };
            (
                lerp(from, new.0),
                lerp(from_velocity, new.1),
                from_density * (1.0 - t) + new.2 * t,
            )
        }
        None => new,
    }
}

/// `contrail_update_points`' trim: the tail lets go only once the point
/// before it is done too, so a done point anchors the tail; a lone done
/// point goes.
fn trim_done_tail<P>(line: &mut VecDeque<P>, done: impl Fn(&P) -> bool) {
    while line.len() > 1 && done(&line[line.len() - 1]) && done(&line[line.len() - 2]) {
        line.pop_back();
    }
    if line.len() == 1 && done(&line[0]) {
        line.clear();
    }
}

/// `contrail_fade`: how much of a point's alpha shows for how its `normal`
/// sits against `to_eye` (the eye from the point), under the tag's
/// `framebuffer fade mode` and `edge effect fades slowly`.
fn contrail_fade(
    mode: FadeMode,
    edge_fades_slowly: bool,
    normal: [f32; 3],
    to_eye: [f32; 3],
) -> f32 {
    if mode == FadeMode::None {
        return 1.0;
    }
    let distance = dot(to_eye, to_eye).sqrt().max(0.0001);
    let mut fade = (dot(normal, to_eye) / distance).abs();
    if edge_fades_slowly {
        fade = transition_evaluate(TransitionFunction::VeryEarly, fade);
    }
    if mode == FadeMode::WhenParallel {
        fade = 1.0 - fade;
    }
    fade
}

/// A `contrail_point_datum`.
#[derive(Debug, Clone, Copy)]
struct Point {
    place: [f32; 3],
    velocity: [f32; 3],
    /// Before the first state until the first update.
    state: i32,
    age: f32,
    inverse: f32,
    /// On the way to the next state, rather than in one.
    moving_on: bool,
    done: bool,
    /// Its first update leaves it where it was let go.
    new: bool,
    density: f32,
}

impl Point {
    fn new(place: [f32; 3], velocity: [f32; 3], density: f32) -> Self {
        Self { place, velocity, state: -1, age: 0.0, inverse: 0.0, moving_on: true, done: false, new: true, density }
    }
}

/// The game's own generator.
#[derive(Debug, Clone, Copy)]
enum ContrailRandom {
    Halo1(CeRandom),
    Halo2(Random),
}

impl ContrailRandom {
    fn of(rules: &ContrailRules, seed: u32) -> Self {
        if rules.halo1_random { Self::Halo1(CeRandom::seeded(seed)) } else { Self::Halo2(Random(seed)) }
    }

    fn unit(&mut self) -> f32 {
        match self {
            Self::Halo1(random) => random.next(),
            Self::Halo2(random) => random.unit(),
        }
    }
}

/// What points move in for one step.
#[derive(Clone, Copy)]
struct PointMotion<'a> {
    around: &'a dyn Surroundings,
    constants: &'a PhysicsConstants,
    time: f64,
    dt: f32,
}

/// `contrail_update_points` for one point: time in a state, then on the way to
/// the next.
fn step_point(point: &mut Point, states: &[ContrailState], motion: PointMotion<'_>, random: &mut ContrailRandom) {
    if point.done {
        return;
    }
    point.age += point.inverse * motion.dt;
    while point.inverse == 0.0 || point.age > 1.0 {
        let seconds = if point.moving_on {
            point.state += 1;
            point.moving_on = false;
            let state = &states[point.state as usize];
            scaled_range(state.duration, state.scaled.duration, point.density, random.unit())
        } else if point.state as usize + 1 >= states.len() {
            point.done = true;
            return;
        } else {
            point.moving_on = true;
            let state = &states[point.state as usize];
            scaled_range(state.transition, state.scaled.transition, point.density, random.unit())
        };
        point.age = 0.0;
        point.inverse = if seconds != 0.0 { seconds.recip() } else { 0.0 };
    }
    let state = &states[point.state as usize];
    if point.new {
        point.new = false;
    } else if let Some(physics) = &state.physics {
        move_point(point, physics, state.width * 0.5, motion);
    }
}

/// Halo CE `0x5C57B0`, which hands each point to the step every particle
/// takes (`0x5A59D0`): pulled toward what flows around it, wind or water, and
/// stopped by the level. Whether it hit changes nothing else: a contrail's
/// point dies by its states alone.
fn move_point(point: &mut Point, physics: &PointPhysicsDefinition, radius: f32, motion: PointMotion<'_>) {
    let PointMotion { around, constants, time, dt } = motion;
    let at = point.place;
    let wind = around.wind(at, time, WindUse { simple: physics.simple_wind, damped: physics.damped_wind });
    let drift = plus(around.current(at), wind);
    physics.update(&mut point.place, &mut point.velocity, radius, around.medium(at), drift, around, constants, dt);
}

/// Width and color (alpha first), blended on the way between two states.
fn point_look(point: &Point, states: &[ContrailState]) -> (f32, [f32; 4]) {
    let at = |state: &ContrailState| {
        let color_by = if state.scaled.color { point.density } else { 1.0 };
        let [low, high] = state.colors;
        let color: [f32; 4] = std::array::from_fn(|channel| low[channel] + (high[channel] - low[channel]) * color_by);
        (scaled_by(state.width, state.scaled.width, point.density), color)
    };
    let (width, color) = at(&states[point.state.max(0) as usize]);
    if !point.moving_on || point.state + 1 >= states.len() as i32 {
        return (width, color);
    }
    let (next_width, next) = at(&states[(point.state + 1) as usize]);
    (
        width + (next_width - width) * point.age,
        std::array::from_fn(|channel| color[channel] + (next[channel] - color[channel]) * point.age),
    )
}

/// Where a line lets its points go now: its marker in the world.
#[derive(Debug, Clone, Copy)]
pub(super) struct LineMarker {
    pub place: [f32; 3],
    pub forward: [f32; 3],
}

impl LineMarker {
    pub(super) fn of(frame: &[f32; 12]) -> Self {
        Self { place: [frame[9], frame[10], frame[11]], forward: [frame[0], frame[1], frame[2]] }
    }
}

/// What one step of a contrail reads.
#[derive(Clone, Copy)]
pub(super) struct ContrailStep<'a> {
    /// One per line, in the lines' order.
    pub markers: &'a [LineMarker],
    /// The function named by the attachment's primary scale.
    pub scale: FunctionValue,
    pub around: &'a dyn Surroundings,
    /// The world clock at the end of the step.
    pub time: f64,
    pub dt: f32,
}

/// A running contrail with all its lines.
#[derive(Debug, Clone)]
pub(super) struct ClassicTrail {
    /// One per marker, each newest point first, as the game links them.
    lines: Vec<VecDeque<Point>>,
    /// Time to the next point; it stands still while the contrail is off.
    until_next: f32,
    /// The function's value of the last step.
    density: f32,
    /// The function's on bit of the last step; none before the first.
    on: Option<bool>,
    sequence: ContrailSequence,
    scroll: [f32; 2],
    random: ContrailRandom,
}

impl ClassicTrail {
    /// `contrail_new`: at frame 0 of a random sequence, no point yet.
    pub(super) fn new(definition: &ClassicTrailDefinition, lines: usize, seed: u32) -> Self {
        let mut random = ContrailRandom::of(definition.rules, seed);
        let mut sequence = ContrailSequence::default();
        sequence.next_frame(&definition.sequences, definition.first_sequence, definition.sequence_count, || random.unit());
        let lines = lines.min(usize::from(definition.rules.most_lines));
        Self { lines: vec![VecDeque::new(); lines], until_next: 0.0, density: 0.0, on: None, sequence, scroll: [0.0; 2], random }
    }

    /// Whether no point is left.
    pub(super) fn is_spent(&self) -> bool {
        self.lines.iter().all(VecDeque::is_empty)
    }

    /// Whether it changes from step to step: it lets points go, or has some.
    pub(super) fn moves(&self) -> bool {
        self.on == Some(true) || !self.is_spent()
    }

    /// `contrails_update` for one contrail.
    pub(super) fn step(&mut self, definition: &ClassicTrailDefinition, step: &ContrailStep<'_>) {
        let (rules, scales, dt) = (definition.rules, &definition.scales, step.dt);
        let FunctionValue { value, on } = step.scale;
        match self.on.replace(on) {
            // `contrail_new` lets go one point if it is made switched on.
            None if on => self.add_points(definition, step.markers, value, 1),
            Some(was) if was != on => {
                let density = if rules.late_start_empty { 0.0 } else { value };
                self.add_points(definition, step.markers, density, 1);
            }
            None | Some(_) => {}
        }
        self.density = value;
        if on {
            let rate = scaled_by(definition.rate, scales.rate, value);
            let due = points_due(&mut self.until_next, rate, dt, usize::from(rules.most_points));
            if due > 0 {
                self.add_points(definition, step.markers, value, due);
            }
        }
        let Self { lines, sequence, scroll, random, .. } = self;
        if definition.moves_texture() {
            sequence.advance(
                scaled_by(definition.animation_rate, scales.animation_rate, value),
                dt,
                &definition.sequences,
                definition.first_sequence,
                definition.sequence_count,
                || random.unit(),
            );
            scroll[0] -= scaled_by(definition.scroll[0], scales.scroll[0], value) * dt;
            scroll[1] += scaled_by(definition.scroll[1], scales.scroll[1], value) * dt;
        }
        let motion = PointMotion { around: step.around, constants: rules.physics(), time: step.time, dt };
        for line in lines {
            for point in line.iter_mut() {
                step_point(point, &definition.states, motion, random);
            }
            trim_done_tail(line, |point| point.done);
        }
    }

    /// `contrail_add_points` (Halo CE `0x5C5250`, Halo 2 `0x738F80`): `count`
    /// new points on every line, thrown round its marker's forward and spread
    /// from the line's head to the marker. A line with no head takes one,
    /// however many are due.
    fn add_points(&mut self, definition: &ClassicTrailDefinition, markers: &[LineMarker], density: f32, count: usize) {
        let Self { lines, random, .. } = self;
        // Halo CE draws one speed for the whole call.
        let speed = match random {
            ContrailRandom::Halo1(random) => contrails_halo1::point_speed(definition, density, random),
            ContrailRandom::Halo2(_) => 0.0,
        };
        for (line, marker) in lines.iter_mut().zip(markers) {
            let head = line.front().map(|point| (point.place, point.velocity, point.density));
            let count = if head.is_none() { 1 } else { count };
            for added in 1..=count {
                // A full pool refuses the point.
                if line.len() >= usize::from(definition.rules.most_points) {
                    break;
                }
                let velocity = match random {
                    ContrailRandom::Halo1(random) => {
                        contrails_halo1::point_direction(definition, marker.forward, density, random).map(|axis| axis * speed)
                    }
                    ContrailRandom::Halo2(random) => contrails_halo2::point_velocity(definition, marker.forward, density, random),
                };
                let (place, velocity, density) = spread_point(head, (marker.place, velocity, density), added, count);
                line.push_front(Point::new(place, velocity, density));
            }
        }
    }

    /// Each point's place and half its width now.
    pub(super) fn points(&self, definition: &ClassicTrailDefinition) -> impl Iterator<Item = ([f32; 3], f32)> {
        self.lines.iter().flatten().map(|point| (point.place, point_look(point, &definition.states).0 * 0.5))
    }

    /// `render_contrail` (Halo CE) and the vertex builder (Halo 2
    /// halo2_tag_test `0x6D15E0`): a quad between each two points of each
    /// line. `tint`: the object's change color the attachment names.
    pub(super) fn quads(&self, definition: &ClassicTrailDefinition, tint: Option<[f32; 3]>, eye: [f32; 3], out: &mut Vec<TrailQuad>) {
        let Some(shape) = definition.shape.filter(|shape| shape.is_drawn()) else { return };
        // Which side of the ribbon a segment's first corners lie on, which
        // decides the way its quad is split; Halo CE holds the whole color to
        // 0 to 1, Halo 2 its alpha alone. Halo 2 leaves the head of a line of
        // two points its alpha.
        let (first_side, tint, holds_color, head_clears_from) = match definition.blend {
            ContrailBlend::Halo1(_) => (-1.0, tint, true, 2),
            ContrailBlend::Halo2 { own_color, .. } => (1.0, tint.filter(|_| !own_color), false, 3),
        };
        let tint = tint.unwrap_or([1.0; 3]);
        let [repeats_u, repeats_v] = [0, 1].map(|at| scaled_by(definition.repeats[at], definition.scales.repeats[at], self.density));
        let image = u16::try_from(self.sequence.image(&definition.sequences)).unwrap_or(u16::MAX);
        for line in &self.lines {
            if line.len() < 2 {
                continue;
            }
            let last = line.len() - 1;
            let clears_head = !definition.first_point_unfaded && line.len() >= head_clears_from;
            let pair = |at: usize| -> ([[f32; 5]; 2], [f32; 4]) {
                let point = &line[at];
                let (width, [alpha, red, green, blue]) = point_look(point, &definition.states);
                let (across, normal) = ribbon_axes(shape, line[at.saturating_sub(1)].place, line[at.max(1)].place, eye);
                let fade = contrail_fade(definition.fade_mode, definition.edge_fades_slowly, normal, minus(eye, point.place));
                // The head's pair and the tail's go clear unless flagged
                // unfaded.
                let is_clear = (at == 0 && clears_head) || (at == last && !definition.last_point_unfaded);
                let alpha = if is_clear { 0.0 } else { (alpha * fade).clamp(0.0, 1.0) };
                let mut color = [red * tint[0], green * tint[1], blue * tint[2], alpha];
                if holds_color {
                    color = color.map(|channel| channel.clamp(0.0, 1.0));
                }
                let u = self.scroll[0] - at as f32 * repeats_u;
                let corner = |side: f32| -> [f32; 5] {
                    let [x, y, z] = std::array::from_fn(|axis| point.place[axis] + across[axis] * (width * 0.5) * side);
                    // The far edge of the texture is on the minus side.
                    let v = if side < 0.0 { repeats_v + self.scroll[1] } else { self.scroll[1] };
                    [x, y, z, u, v]
                };
                ([corner(first_side), corner(-first_side)], color)
            };
            // Each interior pair is worked out once, carried from one quad to
            // the next.
            let mut near = pair(0);
            for at in 1..=last {
                let far = pair(at);
                let ([top, bottom], [next_top, next_bottom]) = (near.0, far.0);
                out.push(TrailQuad {
                    corners: [top, next_top, bottom, next_bottom],
                    colors: [near.1, far.1, near.1, far.1],
                    image: [image; 2],
                });
                near = far;
            }
        }
    }
}

/// Which way the ribbon lies across a point of a line, and the normal
/// [`contrail_fade`] takes. It runs from the `newer` of two places to the
/// `older`: from the point before to the point itself, and from the head to its
/// older neighbor.
pub(crate) fn ribbon_axes(shape: ContrailShape, newer: [f32; 3], older: [f32; 3], eye: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    const UP: [f32; 3] = [0.0, 0.0, 1.0];
    let along = minus(older, newer);
    let unit = |vector: [f32; 3]| checked_unit(vector).unwrap_or(UP);
    let flat = || unit([-along[1], along[0], 0.0]);
    match shape {
        ContrailShape::Vertical => (UP, flat()),
        ContrailShape::Horizontal | ContrailShape::MediaMapped => (flat(), UP),
        ContrailShape::ViewerFacing => {
            let across = unit(cross(minus(eye, newer), along));
            (across, unit(cross(across, along)))
        }
        // Not drawn: `quads` leaves them out before it asks.
        ContrailShape::GroundMapped | ContrailShape::DoubleMarkerLinked => (UP, UP),
    }
}

#[cfg(test)]
mod tests {
    use crate::effects::contrails_common::*;

    /// A done tail goes only behind another done point, so an
    /// oldest done point whose neighbor still runs keeps the line whole.
    #[test]
    fn a_done_tail_goes_only_behind_another_done_point() {
        // Newest first.
        let mut line = VecDeque::from([false, false, true]);
        trim_done_tail(&mut line, |done| *done);
        assert_eq!(line.len(), 3, "the oldest is done, the middle not: all three kept");
        let mut line = VecDeque::from([false, true, true, true]);
        trim_done_tail(&mut line, |done| *done);
        assert_eq!(line, VecDeque::from([false, true]));
        let mut line = VecDeque::from([true]);
        trim_done_tail(&mut line, |done| *done);
        assert!(line.is_empty());
    }

    /// A frame's points spread from the head to the marker,
    /// the last on the marker; with no head, the marker.
    #[test]
    fn a_frames_points_spread_from_the_head_to_the_marker() {
        let head = Some(([0.0; 3], [0.0; 3], 0.0));
        let new = ([1.0, 0.0, 0.0], [2.0, 0.0, 0.0], 1.0);
        assert_eq!(spread_point(head, new, 1, 2), ([0.5, 0.0, 0.0], [1.0, 0.0, 0.0], 0.5));
        assert_eq!(spread_point(head, new, 2, 2), new);
        assert_eq!(spread_point(None, new, 1, 2), new);
    }

    /// A countdown lets one point go a period, and keeps what is left over.
    #[test]
    fn points_come_due_one_a_period() {
        let mut until_next = 0.0;
        assert_eq!(points_due(&mut until_next, 4.0, 0.375, 256), 2);
        assert_eq!(until_next, 0.125);
        assert_eq!(points_due(&mut until_next, 4.0, 0.375, 256), 2);
        let mut until_next = 0.0;
        assert_eq!(points_due(&mut until_next, 0.0, 1.0, 256), 1, "the first, then never");
        assert_eq!(points_due(&mut until_next, 0.0, 1.0, 256), 0);
    }

    /// `contrail_fade`: none fades nothing; perpendicular fades a point seen
    /// edge on, parallel one seen face on.
    #[test]
    fn a_fade_follows_its_mode() {
        let normal = [0.0, 0.0, 1.0];
        let face_on = [0.0, 0.0, 5.0];
        let edge_on = [5.0, 0.0, 0.0];
        assert_eq!(contrail_fade(FadeMode::None, false, normal, edge_on), 1.0);
        assert_eq!(contrail_fade(FadeMode::WhenPerpendicular, false, normal, face_on), 1.0);
        assert_eq!(contrail_fade(FadeMode::WhenPerpendicular, false, normal, edge_on), 0.0);
        assert_eq!(contrail_fade(FadeMode::WhenParallel, false, normal, face_on), 0.0);
        assert_eq!(contrail_fade(FadeMode::WhenParallel, false, normal, edge_on), 1.0);
    }

    /// A sequence picks a random one of the tag's range at frame 0, steps a
    /// frame a period, and picks again past its last.
    #[test]
    fn a_sequence_steps_and_picks_again_past_its_last() {
        let sequences = [[0, 2], [2, 3]];
        let mut at = ContrailSequence::default();
        at.next_frame(&sequences, 1, 1, || 0.0);
        assert_eq!((at.sequence, at.frame), (1, 0));
        assert_eq!(at.image(&sequences), 2);
        at.advance(10.0, 0.25, &sequences, 1, 1, || 0.0);
        assert_eq!((at.sequence, at.frame), (1, 2));
        assert_eq!(at.image(&sequences), 4);
        at.advance(10.0, 0.1, &sequences, 0, 1, || 0.0);
        assert_eq!((at.sequence, at.frame), (0, 0), "past its last, a new pick");
        at.advance(0.0, 10.0, &sequences, 0, 1, || 0.0);
        assert_eq!((at.sequence, at.frame), (0, 0), "no rate, no step");
    }

    use crate::effects::surroundings::GridSurroundings;

    /// A Halo 2 state whose color runs from clear black to white.
    fn state(duration: f32, transition: f32) -> ContrailState {
        ContrailState {
            duration: [duration; 2],
            transition: [transition; 2],
            physics: None,
            width: 0.1,
            colors: [[0.0; 4], [1.0; 4]],
            scaled: StateScales::default(),
        }
    }

    /// A Halo 2 contrail drawn viewer facing, let go at `rate`.
    fn halo2(rate: f32, states: Vec<ContrailState>) -> ClassicTrailDefinition {
        ClassicTrailDefinition {
            tag: Default::default(),
            rules: &ContrailRules::HALO2,
            first_point_unfaded: false,
            last_point_unfaded: false,
            edge_fades_slowly: false,
            scales: ContrailScales::default(),
            rate,
            velocity: [0.0; 2],
            cone: 0.0,
            shape: Some(ContrailShape::ViewerFacing),
            repeats: [1.0; 2],
            scroll: [0.0; 2],
            animation_rate: 0.0,
            bitmap: None,
            sequences: Vec::new(),
            first_sequence: 0,
            sequence_count: 0,
            blend: ContrailBlend::Halo2 { blend: AlphaBlendMode::AlphaBlend, nonlinear_tint: false, own_color: false },
            fade_mode: FadeMode::None,
            sort: SortBias::default(),
            states,
        }
    }

    const MARKER: LineMarker = LineMarker { place: [0.0, 0.0, 1.0], forward: [1.0, 0.0, 0.0] };
    const EYE: [f32; 3] = [0.0, -10.0, 0.0];

    /// `steps` steps of `dt` with the contrail's function at `value`, on or not.
    fn run(trail: &mut ClassicTrail, definition: &ClassicTrailDefinition, value: f32, on: bool, steps: usize, dt: f32) {
        let around = GridSurroundings::default();
        for _ in 0..steps {
            let scale = FunctionValue { value, on };
            trail.step(definition, &ContrailStep { markers: &[MARKER], scale, around: &around, time: 0.0, dt });
        }
    }

    fn point_count(trail: &ClassicTrail, definition: &ClassicTrailDefinition) -> usize {
        trail.points(definition).count()
    }

    /// A trail of one line holding a point at `head` and one at `tail`, both in
    /// their first state.
    fn two_points(definition: &ClassicTrailDefinition, head: [f32; 3], tail: [f32; 3]) -> ClassicTrail {
        let point = |place| Point { state: 0, moving_on: false, new: false, inverse: 1.0, ..Point::new(place, [0.0; 3], 1.0) };
        let mut trail = ClassicTrail::new(definition, 1, 1);
        trail.lines = vec![VecDeque::from([point(head), point(tail)])];
        trail.density = 1.0;
        trail
    }

    /// Held at the pool's limit, a contrail owes nothing for what the limit
    /// refused: switched off it lets go its one point of no density and then
    /// nothing, and its points all finish.
    #[test]
    fn a_saturated_contrail_turned_off_spawns_no_backlog() {
        let most = usize::from(ContrailRules::HALO2.most_points);
        let definition = halo2(10_000.0, vec![state(0.5, 0.0), state(0.0, 0.0)]);
        let mut trail = ClassicTrail::new(&definition, 1, 1);
        run(&mut trail, &definition, 1.0, true, 20, 1.0 / 60.0);
        assert_eq!(point_count(&trail, &definition), most, "the pool is full");
        run(&mut trail, &definition, 1.0, false, 120, 1.0 / 60.0);
        assert!(trail.is_spent(), "{} points left after it was turned off", point_count(&trail, &definition));
        assert!(!trail.moves());
        // Back on, one frame lets go the point of the switch and a frame's
        // worth at the rate, not what the cap refused or the time it was off.
        run(&mut trail, &definition, 1.0, true, 1, 1.0 / 60.0);
        let back = point_count(&trail, &definition);
        assert!(back <= 1 + 170, "{back} points in the first frame back on");
    }

    /// A quad between each two points of a line; the head's corners and the
    /// tail's go clear, their neighbors keep their alpha; an object's change
    /// color tints red, green and blue; a render type neither game draws gives
    /// none.
    #[test]
    fn a_ribbon_is_a_quad_between_each_two_points_its_ends_faded() {
        let definition = halo2(10.0, vec![state(100.0, 0.0), state(0.0, 0.0)]);
        let mut trail = ClassicTrail::new(&definition, 1, 1);
        run(&mut trail, &definition, 1.0, true, 20, 0.1);
        let count = point_count(&trail, &definition);
        assert!(count > 2, "{count}");
        let mut quads = Vec::new();
        trail.quads(&definition, None, EYE, &mut quads);
        assert_eq!(quads.len(), count - 1);
        let head = &quads[0];
        assert_eq!([head.colors[0][3], head.colors[2][3]], [0.0, 0.0], "the head's corners");
        assert!(head.colors[1][3] > 0.0, "the next point's corners keep theirs");
        let tail = quads.last().unwrap();
        assert_eq!([tail.colors[1][3], tail.colors[3][3]], [0.0, 0.0], "the tail's corners");
        assert!(tail.colors[0][3] > 0.0);

        let mut tinted = Vec::new();
        trail.quads(&definition, Some([0.5, 0.25, 0.0]), EYE, &mut tinted);
        let middle = count / 2;
        let [red, green, blue, alpha] = quads[middle].colors[0];
        assert_eq!(tinted[middle].colors[0], [red * 0.5, green * 0.25, blue * 0.0, alpha]);
        let own = ClassicTrailDefinition { blend: ContrailBlend::Halo2 { blend: AlphaBlendMode::AlphaBlend, nonlinear_tint: false, own_color: true }, ..definition.clone() };
        let mut untinted = Vec::new();
        trail.quads(&own, Some([0.5, 0.25, 0.0]), EYE, &mut untinted);
        assert_eq!(untinted, quads, "`dont't inherit object change color`");

        for shape in [None, Some(ContrailShape::GroundMapped), Some(ContrailShape::DoubleMarkerLinked)] {
            let mut none = Vec::new();
            trail.quads(&ClassicTrailDefinition { shape, ..definition.clone() }, None, EYE, &mut none);
            assert!(none.is_empty(), "{shape:?}");
        }
    }

    /// Two points: the tail goes clear and the head does not (`0x6D15E0`);
    /// `last point unfaded` keeps the tail too.
    #[test]
    fn a_two_point_halo2_contrail_fades_its_tail_alone() {
        let mut definition = halo2(1.0, vec![state(100.0, 0.0), state(0.0, 0.0)]);
        definition.shape = Some(ContrailShape::Vertical);
        let trail = two_points(&definition, [0.0; 3], [1.0, 0.0, 0.0]);
        let mut quads = Vec::new();
        trail.quads(&definition, None, EYE, &mut quads);
        assert_eq!(quads.len(), 1);
        let [head, tail, other_head, other_tail] = quads[0].colors.map(|color| color[3]);
        assert!(head > 0.0 && other_head > 0.0, "{:?}", quads[0].colors);
        assert_eq!([tail, other_tail], [0.0; 2]);
        definition.last_point_unfaded = true;
        let mut quads = Vec::new();
        trail.quads(&definition, None, EYE, &mut quads);
        assert!(quads[0].colors.iter().all(|color| color[3] > 0.0), "{:?}", quads[0].colors);
    }

    /// Across a horizontal ribbon is along turned a quarter anticlockwise about
    /// z, across a vertical one is up, across a viewer-facing one the eye
    /// crossed with along; media mapped lies as horizontal. The side across
    /// points to takes v at the scroll, the other v at the repeats.
    #[test]
    fn a_ribbon_lies_across_as_the_vertex_builder_lays_it() {
        // Newest first: along runs from the head at the origin to +x.
        let line = VecDeque::from([Point::new([0.0; 3], [0.0; 3], 1.0), Point::new([1.0, 0.0, 0.0], [0.0; 3], 1.0)]);
        let eye = EYE;
        assert_eq!(ribbon_axes(ContrailShape::Horizontal, line[0].place, line[1].place, eye), ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]));
        assert_eq!(ribbon_axes(ContrailShape::MediaMapped, line[0].place, line[1].place, eye), ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]));
        assert_eq!(ribbon_axes(ContrailShape::Vertical, line[0].place, line[1].place, eye), ([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]));
        // to the eye (0, -10, 0) crossed with (1, 0, 0) is (0, 0, 10).
        assert_eq!(ribbon_axes(ContrailShape::ViewerFacing, line[0].place, line[1].place, eye).0, [0.0, 0.0, 1.0]);

        let mut definition = halo2(1.0, vec![state(100.0, 0.0), state(0.0, 0.0)]);
        definition.shape = Some(ContrailShape::Horizontal);
        let trail = two_points(&definition, [0.0; 3], [1.0, 0.0, 0.0]);
        let mut quads = Vec::new();
        trail.quads(&definition, None, eye, &mut quads);
        let [top, _, bottom, _] = quads[0].corners;
        assert!(top[1] > 0.0 && top[4] == 0.0, "+across takes v = 0: {top:?}");
        assert!(bottom[1] < 0.0 && bottom[4] == 1.0, "-across takes v = repeats: {bottom:?}");
    }

    /// The scroll runs u down and v up by the animation rates, and the repeats
    /// grow by the function value, each only where the root `scale flags` say;
    /// a Halo 2 tag whose own animation is nothing does not scroll.
    #[test]
    fn a_contrail_scrolls_and_repeats_by_its_scale_flags() {
        let mut definition = halo2(1.0, vec![state(100.0, 0.0), state(0.0, 0.0)]);
        definition.scroll = [2.0, 4.0];
        definition.scales.scroll = [true, false];
        definition.repeats = [3.0, 1.0];
        definition.scales.repeats = [true, false];
        definition.shape = Some(ContrailShape::Vertical);
        let mut trail = ClassicTrail::new(&definition, 1, 1);
        run(&mut trail, &definition, 0.5, true, 10, 0.1);
        let [u, v] = trail.scroll;
        assert!((u + 1.0).abs() < 1e-4, "u less 2 times 0.5 a second: {u}");
        assert!((v - 4.0).abs() < 1e-4, "v plus 4 a second, unscaled: {v}");
        let mut quads = Vec::new();
        trail.quads(&definition, None, EYE, &mut quads);
        let [top, next_top, ..] = quads[0].corners;
        assert!((top[3] - u).abs() < 1e-4 && (top[4] - v).abs() < 1e-4, "{top:?}");
        assert!((top[3] - next_top[3] - 1.5).abs() < 1e-4, "u repeats 3 times 0.5 a point");

        let still = ClassicTrailDefinition { scroll: [0.0; 2], ..definition };
        let mut trail = ClassicTrail::new(&still, 1, 1);
        run(&mut trail, &still, 0.5, true, 10, 0.1);
        assert_eq!(trail.scroll, [0.0; 2]);
    }

    /// `point generation rate` grows by the function value only where its
    /// scale flag is set.
    #[test]
    fn a_contrail_lets_go_at_its_scaled_rate() {
        let points_at = |scaled: bool| {
            let mut definition = halo2(10.0, vec![state(100.0, 0.0), state(0.0, 0.0)]);
            definition.scales.rate = scaled;
            let mut trail = ClassicTrail::new(&definition, 1, 1);
            run(&mut trail, &definition, 0.5, true, 40, 0.1);
            point_count(&trail, &definition)
        };
        let (scaled, unscaled) = (points_at(true), points_at(false));
        assert!((20..=23).contains(&scaled), "5 a second over 4 s: {scaled}");
        assert!((40..=44).contains(&unscaled), "10 a second over 4 s: {unscaled}");
    }

    fn motion(around: &GridSurroundings) -> PointMotion<'_> {
        PointMotion { around, constants: PhysicsConstants::of(GameId::Halo2), time: 0.0, dt: 0.1 }
    }

    /// Weightless and without friction: it keeps its velocity.
    fn coasting() -> Arc<PointPhysicsDefinition> {
        Arc::new(PointPhysicsDefinition {
            mass_over_radius_cubed: 1.0,
            air_buoyancy: 0.0,
            water_buoyancy: 0.0,
            air_friction: 0.0,
            water_friction: 0.0,
            surface_friction: 0.0,
            elasticity: 0.0,
            no_gravity: true,
            collides_with_structure: false,
            collides_with_objects: false,
            collides_with_water_surface: false,
            simple_wind: false,
            damped_wind: false,
        })
    }

    /// `contrail_update_points` leaves a new point where it was let go in its
    /// first update, and moves it from the next.
    #[test]
    fn a_first_update_leaves_a_point_where_it_was_let_go() {
        let moving = ContrailState { physics: Some(coasting()), ..state(1.0, 1.0) };
        let states = [moving, state(0.0, 0.0)];
        let around = GridSurroundings::default();
        let mut random = ContrailRandom::of(&ContrailRules::HALO2, 1);
        let mut point = Point::new([0.0; 3], [1.0, 0.0, 0.0], 0.5);
        step_point(&mut point, &states, motion(&around), &mut random);
        assert_eq!(point.place, [0.0; 3]);
        step_point(&mut point, &states, motion(&around), &mut random);
        assert!(point.place[0] > 0.0, "{:?}", point.place);
    }

    /// A state without `physics` leaves its point where it was let go.
    #[test]
    fn what_has_no_physics_stays_where_it_was_let_go() {
        let states = [state(1.0, 1.0), state(0.0, 0.0)];
        let around = GridSurroundings::default();
        let mut random = ContrailRandom::of(&ContrailRules::HALO2, 1);
        let mut point = Point::new([0.0; 3], [1.0, 0.0, 0.0], 0.5);
        for _ in 0..3 {
            step_point(&mut point, &states, motion(&around), &mut random);
        }
        assert_eq!(point.place, [0.0; 3]);
    }

    /// `contrail_point_scaled_range`: the lower bound and the delta each by the
    /// density only where its own flag says.
    #[test]
    fn a_range_is_scaled_only_where_the_tag_says() {
        assert_eq!(scaled_range([1.0, 3.0], [false, false], 0.5, 0.5), 2.0);
        assert_eq!(scaled_range([1.0, 3.0], [true, false], 0.5, 0.5), 1.5);
        assert_eq!(scaled_range([1.0, 3.0], [false, true], 0.5, 0.5), 1.5);
        assert_eq!(scaled_range([1.0, 3.0], [true, true], 0.5, 0.5), 1.0);
    }

    /// Of the six render types, the two mapped ones and double-marker linked
    /// are not drawn.
    #[test]
    fn a_shape_comes_from_its_render_type_and_the_unsupported_have_none() {
        use ContrailShape::*;
        let drawn = [Vertical, Horizontal, MediaMapped, GroundMapped, ViewerFacing, DoubleMarkerLinked].map(ContrailShape::is_drawn);
        assert_eq!(drawn, [true, true, false, false, true, false]);
    }

    /// The color lies between its bounds by the density the point was let go
    /// with only where `color` is flagged; otherwise it is the upper bound.
    #[test]
    fn color_is_scaled_where_the_tag_says() {
        let scaled = ContrailState { scaled: StateScales { color: true, ..Default::default() }, ..state(1.0, 1.0) };
        let point = Point { state: 0, moving_on: false, ..Point::new([0.0; 3], [0.0; 3], 0.5) };
        assert_eq!(point_look(&point, &[scaled.clone(), scaled]).1, [0.5; 4]);
        let plain = state(1.0, 1.0);
        assert_eq!(point_look(&point, &[plain.clone(), plain]).1, [1.0; 4], "the upper bound, without");
    }

    /// A contrail's sequences are each its first image and its count; an empty
    /// sequence's `NONE` first image reads as 0.
    #[test]
    fn ce_contrail_sequences_are_first_image_and_count() {
        use blam_tags::bitmap::BitmapSequence;
        let sequence = |first, count| BitmapSequence { first_bitmap_index: first, bitmap_count: count, ..BitmapSequence::default() };
        let header = BitmapHeader { sequences: vec![sequence(0, 21), sequence(3, 2), sequence(-1, 0)], ..BitmapHeader::default() };
        assert_eq!(sequence_ranges(&header), [[0, 21], [3, 2], [0, 0]]);
    }
}
