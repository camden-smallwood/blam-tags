//! Halo 2's `contrail`: points let go at a marker, each stepping through the
//! tag's `point states`, drawn as a ribbon. Unlike Halo 3's they keep coming
//! from something standing still. Read from halo2symbols.xbe (`contrail_new`
//! 0x1C0020, `contrails_update` 0x1C03D0, the vertex builder 0x14A480,
//! `contrail_fade` 0x14B0F0); what it shares with Halo CE's is in
//! `common::contrail`.

use std::collections::VecDeque;
use std::sync::Arc;

use blam_tags::{TagFieldData, TagFile, TagStruct};

use crate::tag_files::tag_options_halo1::CeOption;
use crate::tag_files::tag_options_halo1::FadeMode;
use crate::effects::contrails_common::ContrailScales;
use crate::effects::contrails_common::ContrailSequence;
use crate::effects::contrails_common::contrail_fade;
use crate::effects::contrails_common::contrail_frames;
use crate::effects::contrails_common::points_due;
use crate::effects::contrails_common::scaled_by;
use crate::effects::contrails_common::spread_point;
use crate::effects::contrails_common::trim_done_tail;
use crate::tag_files::tag_fields::elements;
use crate::tag_files::tag_fields::has_flag;
use crate::bitmaps::bitmap_images::Image;
use crate::render::render_view::ViewFrame;
use crate::render::render_view::posed_on;
use crate::objects::object_functions::FunctionValues;
use blam_tags::render_method::AlphaBlendMode;
use crate::models::render_model_markers::RenderModelPreviewMarker;
use crate::game::game_clock::SimClock;
use crate::game::game_clock::frame_steps;
use crate::tag_files::tag_loader::TagLoader;
use crate::objects::attachment_markers_halo2::CONTRAIL_MARKERS;
use crate::objects::attachment_markers_halo2::h2_attachments_of;
use crate::objects::attachment_markers_halo2::h2_markers;
use crate::objects::lights_halo2::attachment_value;
use crate::objects::object_attachments::attached;
use crate::objects::object_markers::MarkerFrame;
use blam_tags::math::real_math::checked_unit;
use blam_tags::math::real_math::cross;
use blam_tags::math::real_math::unit_or_up;
use blam_tags::math::real_math::unit_unless_under_micro;
use crate::math::random_math::high16_over_65536;
use crate::math::random_math::lcg_step;

pub const PRE_ROLL: f32 = 4.0;
/// A generous bound; the game's is a shared pool.
pub const MOST_POINTS: usize = 256;
/// `physics_constants_reset`, for the air a point sits in with no level around it.
pub const GRAVITY: f32 = 4.171_259_4;
pub const AIR_DENSITY: f32 = 0.0011;
/// What `point_physics_group_postprocess` turns a density into.
pub const MASS_OF_DENSITY: f32 = 0.001 * 4.188_790_3 * 28_316_846.0;
pub const FRICTION_SCALE: f32 = 10_000.0;

/// A `point_physics`, as it is once loaded.
#[derive(Debug, Clone, Copy)]
pub struct LoadedPointPhysics {
    pub mass: f32,
    pub density: f32,
    pub air_friction: f32,
    pub no_gravity: bool,
}

impl LoadedPointPhysics {
    pub fn read(tag: &TagFile) -> Option<Self> {
        let root = tag.root();
        let density = root.read_real("density")?;
        Some(Self {
            mass: density * MASS_OF_DENSITY,
            density,
            air_friction: root.read_real("air friction")? * FRICTION_SCALE,
            no_gravity: has_flag(root, "flags", "no gravity"),
        })
    }

    /// `point_physics_update` for a point of this radius in still air, which
    /// is all a preview has: no wind, no water, nothing to run into.
    pub fn step(&self, place: &mut [f32; 3], velocity: &mut [f32; 3], radius: f32, dt: f32) {
        let buoyancy = if self.no_gravity {
            0.0
        } else {
            1.0 - 2.0 * self.density / (AIR_DENSITY + self.density)
        };
        let bulk = (AIR_DENSITY * MASS_OF_DENSITY + self.mass) * radius * radius * radius;
        let drag = self.air_friction * radius * radius;
        let slowing = if bulk == 0.0 {
            if drag == 0.0 { 0.0 } else { 1.0 }
        } else {
            (drag * dt / bulk).clamp(0.0, 1.0)
        };
        velocity[2] += GRAVITY * buoyancy * dt;
        for axis in 0..3 {
            velocity[axis] -= velocity[axis] * slowing;
            place[axis] += velocity[axis] * dt;
        }
    }
}

/// One of `point states`.
#[derive(Debug, Clone, Copy)]
pub struct PointState {
    pub duration: [f32; 2],
    pub transition: [f32; 2],
    pub physics: Option<LoadedPointPhysics>,
    pub width: f32,
    /// Alpha, red, green and blue, lower and upper.
    pub colors: [[f32; 4]; 2],
    /// `duration`, `duration delta`, `transition duration`, `transition duration
    /// delta`, `width` and `color`, scaled by what the point was born with.
    pub scaled: [bool; 6],
}

/// A `contrail` tag, shared by every marker it hangs on.
#[derive(Debug, Clone)]
pub struct H2ContrailDef {
    pub rate: f32,
    pub speed: [f32; 2],
    pub cone: f32,
    /// The root `scale flags`: what the attachment's function value scales.
    pub scales: ContrailScales,
    /// `render type`, as the ribbon draws it; none for the types the game
    /// logs as unsupported and draws nothing for.
    pub shape: Option<ContrailShape>,
    /// `texture repeats u` and `v`.
    pub repeats: [f32; 2],
    /// `texture animation u` and `v`.
    pub scroll: [f32; 2],
    pub animation_rate: f32,
    /// The bitmap's sequences, as first image and count.
    pub sequences: Vec<[usize; 2]>,
    pub first_sequence: i32,
    pub sequence_count: i32,
    pub first_point_unfaded: bool,
    pub last_point_unfaded: bool,
    pub edge_fades_slowly: bool,
    pub fade_mode: FadeMode,
    pub blend: AlphaBlendMode,
    /// `dont't inherit object change color`.
    pub own_color: bool,
    pub states: Vec<PointState>,
    /// Every image of its bitmap, by index.
    pub frames: Vec<Option<Arc<Image>>>,
}

/// A `contrail` at a marker of the object.
#[derive(Debug, Clone)]
pub struct H2ContrailAt {
    pub object: u8,
    /// The region and permutation its marker belongs to, if only one.
    pub only_under: Option<(String, String)>,
    pub node: usize,
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub scale_by: String,
    /// The attachment's `change color` channel, which tints every point's
    /// colour; none when it names none or the contrail sets `dont't inherit
    /// object change color`.
    pub change_color: Option<usize>,
    pub def: Arc<H2ContrailDef>,
}

/// Which way a contrail's ribbon lies across its points.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContrailShape {
    Vertical,
    /// `horizontal orientation`, and `media mapped`, which lies the same way.
    Horizontal,
    ViewerFacing,
}

impl ContrailShape {
    /// The shape of the `render type` option `name`.
    pub fn named(name: &str) -> Option<Self> {
        match name {
            "vertical orientation" => Some(Self::Vertical),
            "horizontal orientation" | "media mapped" => Some(Self::Horizontal),
            "viewer facing" => Some(Self::ViewerFacing),
            _ => None,
        }
    }
}

pub fn read_state(reader: &TagLoader, state: TagStruct<'_>) -> Option<PointState> {
    let duration = state.read_real_bounds("duration");
    let transition = state.read_real_bounds("transition duration");
    let color = |name: &str| match state.field(name).and_then(|field| field.value()) {
        Some(TagFieldData::RealArgbColor(color)) => {
            [color.alpha, color.red, color.green, color.blue]
        }
        _ => [0.0; 4],
    };
    let flagged = |wanted: &str| has_flag(state, "scale flags", wanted);
    let physics = state
        .read_tag_ref_path("physics")
        .filter(|path| !path.is_empty());
    let physics = physics.and_then(|path| reader.load(&path, "point_physics", *b"pphy").ok());
    Some(PointState {
        duration: [duration.lower, duration.upper],
        transition: [transition.lower, transition.upper],
        physics: physics.and_then(|tag| LoadedPointPhysics::read(&tag)),
        width: state.read_real("width")?,
        colors: [color("color lower bound"), color("color upper bound")],
        scaled: [
            "duration",
            "duration delta",
            "transition duration",
            "transition duration delta",
            "width",
            "color",
        ]
        .map(flagged),
    })
}

/// What `framebuffer blend function` names. `subtract`, `component min` and
/// the two constant color blends have no blend here, and draw as alpha blend.
pub fn blend_named(name: &str) -> AlphaBlendMode {
    match name {
        "add" => AlphaBlendMode::Additive,
        "multiply" => AlphaBlendMode::Multiply,
        "double multiply" => AlphaBlendMode::DoubleMultiply,
        "alpha-multiply add" => AlphaBlendMode::PreMultipliedAlpha,
        "component max" => AlphaBlendMode::Maximum,
        "none" => AlphaBlendMode::Opaque,
        _ => AlphaBlendMode::AlphaBlend,
    }
}

/// The contrail `path` names, if it has the two states a ribbon needs.
pub fn read_contrail(reader: &TagLoader, path: &str) -> Option<H2ContrailDef> {
    let tag = reader.load(path, "contrail", *b"cont").ok()?;
    let root = tag.root();
    let states: Vec<PointState> = elements(root, "point states")
        .into_iter()
        .filter_map(|state| read_state(reader, state))
        .collect();
    if states.len() < 2 {
        return None;
    }
    let flagged = |wanted: &str| has_flag(root, "flags", wanted);
    let real = |name: &str, otherwise: f32| root.read_real(name).unwrap_or(otherwise);
    let short = |name: &str| root.read_int_any(name).unwrap_or(0) as i32;
    let speed = root.read_real_bounds("point velocity");
    let (sequences, frames) = contrail_frames(reader, root);
    Some(H2ContrailDef {
        rate: real("point generation rate", 0.0),
        speed: [speed.lower, speed.upper],
        cone: real("point velocity cone angle", 0.0),
        scales: ContrailScales::read(root),
        shape: root
            .read_enum_option("render type")
            .as_deref()
            .and_then(ContrailShape::named),
        repeats: [real("texture repeats u", 1.0), real("texture repeats v", 1.0)],
        scroll: [real("texture animation u", 0.0), real("texture animation v", 0.0)],
        animation_rate: real("animation rate", 0.0),
        sequences,
        first_sequence: short("first sequence index"),
        sequence_count: short("sequence count"),
        first_point_unfaded: flagged("first point unfaded"),
        last_point_unfaded: flagged("last point unfaded"),
        edge_fades_slowly: flagged("edge effect fades slowly"),
        // `contrail_fade` fades a number with no name as perpendicular.
        fade_mode: FadeMode::read(root, "framebuffer fade mode")
            .unwrap_or(FadeMode::WhenPerpendicular),
        blend: blend_named(
            &root
                .read_enum_option("framebuffer blend function")
                .unwrap_or_default(),
        ),
        own_color: flagged("dont't inherit object change color"),
        states,
        frames,
    })
}

/// `object_attachment`s of group `cont`, at up to four markers of their
/// name (`contrail_new`), or the object's origin for no name.
pub fn read_h2_contrails(
    reader: &TagLoader,
    object: &TagFile,
    owner: u8,
    markers: &[RenderModelPreviewMarker],
    frame: impl Fn(&RenderModelPreviewMarker) -> (MarkerFrame, usize),
) -> Vec<H2ContrailAt> {
    let mut found = Vec::new();
    for attachment in h2_attachments_of(object, *b"cont") {
        let Some(def) = read_contrail(reader, &attachment.path) else {
            continue;
        };
        let def = Arc::new(def);
        // `contrail_vertex_builder` (halo2_tag_test sub_6D15E0) takes the
        // attachment's change colour unless the contrail opts out.
        let change_color = attachment.change_color.filter(|_| !def.own_color);
        for marker in h2_markers(markers, &attachment.marker, CONTRAIL_MARKERS) {
            let (place, node) = frame(&marker);
            found.push(H2ContrailAt {
                object: owner,
                only_under: marker.only_under,
                node,
                position: place.position,
                forward: place.axes[0],
                scale_by: attachment.scale_by.clone(),
                change_color,
                def: Arc::clone(&def),
            });
        }
    }
    found
}

/// A `contrail_point_datum`.
#[derive(Debug, Clone)]
pub struct Point {
    pub place: [f32; 3],
    pub velocity: [f32; 3],
    /// Before the first state until the first update.
    pub state: i32,
    pub age: f32,
    pub inverse: f32,
    pub moving_on: bool,
    pub done: bool,
    /// The game's first update leaves a new point where it was let go.
    pub new: bool,
    pub scale: f32,
}

impl Point {
    pub fn new(place: [f32; 3], velocity: [f32; 3], scale: f32) -> Self {
        Self {
            place,
            velocity,
            state: -1,
            age: 0.0,
            inverse: 0.0,
            moving_on: true,
            done: false,
            new: true,
            scale,
        }
    }
}

pub fn next_random(random: &mut u32) -> f32 {
    *random = lcg_step(*random);
    high16_over_65536(*random)
}

#[derive(Debug, Clone, Default)]
pub struct RunningContrail {
    /// Newest first, as the game links them: a deque, as a point joins at
    /// the front every spawn.
    pub points: VecDeque<Point>,
    /// Time to the next point: the countdown of `sub_1C0910`, untouched
    /// while the contrail is off.
    pub until_next: f32,
    /// The function's on-bit as last seen; none before `contrail_new`.
    pub on: Option<bool>,
    /// The function value of the last step, which the ribbon's texture
    /// repeats scale by.
    pub value: f32,
    pub sequence: ContrailSequence,
    /// The texture's u and v offsets.
    pub scroll: [f32; 2],
    pub random: u32,
}

/// `contrail_point_scaled_range`, with `flag` the scale flag of the lower bound.
pub fn scaled_range(bounds: [f32; 2], scaled: [bool; 6], flag: usize, scale: f32, random: f32) -> f32 {
    let lower = bounds[0] * if scaled[flag] { scale } else { 1.0 };
    let delta = (bounds[1] - bounds[0]) * if scaled[flag + 1] { scale } else { 1.0 };
    lower + random * delta
}

/// `contrail_update_points`: time in a state, then on the way to the next.
pub fn step_point(point: &mut Point, states: &[PointState], dt: f32, random: &mut u32) {
    if point.done {
        return;
    }
    point.age += point.inverse * dt;
    while point.inverse == 0.0 || point.age > 1.0 {
        let seconds = if point.moving_on {
            point.state += 1;
            point.moving_on = false;
            let state = &states[point.state as usize];
            scaled_range(
                state.duration,
                state.scaled,
                0,
                point.scale,
                next_random(random),
            )
        } else if point.state as usize + 1 >= states.len() {
            point.done = true;
            return;
        } else {
            point.moving_on = true;
            let state = &states[point.state as usize];
            scaled_range(
                state.transition,
                state.scaled,
                2,
                point.scale,
                next_random(random),
            )
        };
        point.age = 0.0;
        point.inverse = if seconds != 0.0 { seconds.recip() } else { 0.0 };
    }
    if point.new {
        point.new = false;
    } else {
        let state = &states[point.state as usize];
        if let Some(physics) = &state.physics {
            physics.step(&mut point.place, &mut point.velocity, state.width * 0.5, dt);
        }
    }
}

/// Width and color, blended on the way between two states.
pub fn point_look(point: &Point, states: &[PointState]) -> (f32, [f32; 4]) {
    let at = |state: &PointState| {
        let color_by = if state.scaled[5] { point.scale } else { 1.0 };
        let [low, high] = state.colors;
        let color: [f32; 4] =
            std::array::from_fn(|channel| low[channel] + (high[channel] - low[channel]) * color_by);
        (
            state.width * if state.scaled[4] { point.scale } else { 1.0 },
            color,
        )
    };
    let (width, color) = at(&states[point.state.max(0) as usize]);
    if !point.moving_on {
        return (width, color);
    }
    let (next_width, next) = at(&states[(point.state + 1) as usize]);
    (
        width + (next_width - width) * point.age,
        std::array::from_fn(|channel| {
            color[channel] + (next[channel] - color[channel]) * point.age
        }),
    )
}

impl H2ContrailAt {
    pub fn scale_name(&self) -> &str {
        &self.scale_by
    }

    /// Every image of its bitmap, by index.
    pub fn frames(&self) -> &[Option<Arc<Image>>] {
        &self.def.frames
    }

    pub fn blend(&self) -> AlphaBlendMode {
        self.def.blend
    }
}

/// One ribbon segment: its corners (place, then u and v) and each corner's
/// colour, as the vertex builder writes one per vertex.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct H2ContrailQuad {
    pub corners: [[f32; 5]; 4],
    pub colors: [[f32; 4]; 4],
}

impl H2ContrailQuad {
    /// One colour for the whole segment: the mean of its corners'.
    #[cfg(any(test, feature = "test-support"))]
    pub fn mean_color(&self) -> [f32; 4] {
        crate::render::render_quads::mean_color(&self.colors)
    }
}

/// `sub_1C09E0`: `count` points let go at the marker `origin`, aimed into
/// the tag's cone round `forward`, spread from the head point to the marker
/// (one only, with no head); `density` is the function value they are born
/// with.
pub fn add_points(
    def: &H2ContrailDef,
    running: &mut RunningContrail,
    origin: [f32; 3],
    forward: [f32; 3],
    density: f32,
    count: usize,
) {
    let cone = scaled_by(def.cone, def.scales.cone, density);
    let head = running
        .points
        .front()
        .map(|point| (point.place, point.velocity, point.scale));
    let count = if head.is_none() { count.min(1) } else { count };
    for added in 1..=count {
        // A full pool refuses the point; the game's is shared.
        if running.points.len() >= MOST_POINTS {
            break;
        }
        // `random_vector3d_in_cone`, near enough for what is mostly a narrow one.
        let spread = cone * next_random(&mut running.random);
        let turn = next_random(&mut running.random) * std::f32::consts::TAU;
        let side = cross(forward, [0.0, 0.0, 1.0]);
        let side = checked_unit(side).unwrap_or([0.0, 1.0, 0.0]);
        let lift = cross(side, forward);
        let direction: [f32; 3] = std::array::from_fn(|axis| {
            forward[axis] * spread.cos()
                + (side[axis] * turn.cos() + lift[axis] * turn.sin()) * spread.sin()
        });
        // `contrail_scale_random_value`: lower and delta each by their flag.
        let lower = scaled_by(def.speed[0], def.scales.velocity[0], density);
        let delta = scaled_by(def.speed[1] - def.speed[0], def.scales.velocity[1], density);
        let speed = lower + delta * next_random(&mut running.random);
        let velocity = direction.map(|axis| axis * speed);
        let (place, velocity, scale) = spread_point(head, (origin, velocity, density), added, count);
        running.points.push_front(Point::new(place, velocity, scale));
    }
}

/// What a slot keeps of its contrails.
#[derive(Debug, Clone, Default)]
pub struct H2ContrailField {
    pub clock: SimClock,
    pub running: Vec<RunningContrail>,
}

impl H2ContrailField {
    pub fn advance<'v>(
        &mut self,
        contrails: &[H2ContrailAt],
        values: impl Fn(u8) -> Option<&'v FunctionValues>,
        bones: Option<&[[f32; 4]]>,
        time: f32,
        load: u64,
    ) {
        if self.clock.needs_reset(time, load) {
            self.running = contrails
                .iter()
                .enumerate()
                .map(|(at, contrail)| {
                    let mut running = RunningContrail {
                        random: at as u32 * 977 + 1,
                        ..Default::default()
                    };
                    // `contrail_new` starts at frame 0 of a random sequence.
                    let def = &contrail.def;
                    let RunningContrail {
                        sequence, random, ..
                    } = &mut running;
                    sequence.next_frame(&def.sequences, def.first_sequence, def.sequence_count, || {
                        next_random(random)
                    });
                    running
                })
                .collect();
            self.clock.start(time - PRE_ROLL);
        }
        // `game_frame` runs `contrails_update` each frame, by the frame's time.
        let now = self.clock.resume(time, PRE_ROLL);
        // What each contrail spawns at, read once for the frame: it is the frame's function
        // value and the contrail's own name, so every step in the loop below would answer the
        // same question -- and a field that has just reset replays its pre-roll, which is
        // `PRE_ROLL / (1/60)` = 240 steps. `values` scans the objects
        // attached to the frame, so the repetition was a scan per contrail per step.
        let scales: Vec<f32> = contrails
            .iter()
            .map(|contrail| {
                if contrail.scale_by.is_empty() {
                    1.0
                } else {
                    attachment_value(&contrail.scale_by, values(contrail.object))
                }
            })
            .collect();
        for step in frame_steps(now, time) {
            for ((contrail, &value), running) in
                contrails.iter().zip(&scales).zip(&mut self.running)
            {
                let def = &*contrail.def;
                let (origin, forward) =
                    posed_on(contrail.node, contrail.position, contrail.forward, bones);
                // A unit again: a scaled node's rows would throw every point
                // that much faster.
                let forward = unit_unless_under_micro(forward);
                // `object_get_function_value`'s on-bit: the frame carries
                // values alone, so a value above nothing is on.
                let on = value > 0.0;
                running.value = value;
                match running.on {
                    // `contrail_new` lets go one point if it starts on.
                    None => {
                        if on {
                            add_points(def, running, origin, forward, value, 1);
                        }
                    }
                    // Turning on or off lets go one point of no density.
                    Some(was) if was != on => {
                        add_points(def, running, origin, forward, 0.0, 1);
                    }
                    Some(_) => {}
                }
                running.on = Some(on);
                if on {
                    let rate = scaled_by(def.rate, def.scales.rate, value);
                    let due = points_due(&mut running.until_next, rate, step, MOST_POINTS);
                    if due > 0 {
                        add_points(def, running, origin, forward, value, due);
                    }
                }
                // `contrails_update` scrolls and steps the sequence only for a
                // tag whose own texture animation moves (0x1C0536).
                if def.scroll[0] > 0.0 || def.scroll[1] > 0.0 {
                    let scroll = |at: usize| scaled_by(def.scroll[at], def.scales.scroll[at], value);
                    running.scroll[0] -= scroll(0) * step;
                    running.scroll[1] += scroll(1) * step;
                    let rate = scaled_by(def.animation_rate, def.scales.animation_rate, value);
                    let RunningContrail {
                        sequence, random, ..
                    } = &mut *running;
                    sequence.advance(
                        rate,
                        step,
                        &def.sequences,
                        def.first_sequence,
                        def.sequence_count,
                        || next_random(random),
                    );
                }
                let RunningContrail { points, random, .. } = &mut *running;
                for point in points.iter_mut() {
                    step_point(point, &def.states, step, random);
                }
                trim_done_tail(points, |point| point.done);
            }
        }
        self.clock.record(time);
    }

    /// The image of its bitmap contrail `index` shows: image 0 before it runs.
    pub fn image(&self, index: usize, contrail: &H2ContrailAt) -> usize {
        self.running
            .get(index)
            .map_or(0, |running| running.sequence.image(&contrail.def.sequences))
    }

    /// The vertex builder (0x14A480), a quad between each two points into
    /// `quads`, each point's colour tinted by its object's `change_colors`
    /// channel the contrail takes, if any (white otherwise), and faded by
    /// `contrail_fade`.
    pub fn quads(
        &self,
        index: usize,
        contrail: &H2ContrailAt,
        view: &ViewFrame,
        change_colors: &[[f32; 3]; 4],
        quads: &mut Vec<H2ContrailQuad>,
    ) {
        quads.clear();
        let Some(running) = self
            .running
            .get(index)
            .filter(|running| running.points.len() >= 2)
        else {
            return;
        };
        let def = &*contrail.def;
        // The game logs the rest as unsupported, and draws nothing.
        let Some(shape) = def.shape else {
            return;
        };
        let points = &running.points;
        let last = points.len() - 1;
        // After the point's colour lerp, before the alpha fade: red, green
        // and blue by the change colour, alpha untouched.
        let tint = contrail
            .change_color
            .and_then(|channel| change_colors.get(channel))
            .copied()
            .unwrap_or([1.0; 3]);
        let repeats_u = scaled_by(def.repeats[0], def.scales.repeats[0], running.value);
        let repeats_v = scaled_by(def.repeats[1], def.scales.repeats[1], running.value);
        let [u_offset, v_offset] = running.scroll;
        let vertex = |at: usize| {
            let point = &points[at];
            let (width, [alpha, red, green, blue]) = point_look(point, &def.states);
            let (across, normal) = ribbon_axes(shape, points, at, view.eye);
            let to_eye: [f32; 3] = std::array::from_fn(|axis| view.eye[axis] - point.place[axis]);
            let fade = contrail_fade(def.fade_mode, def.edge_fades_slowly, normal, to_eye);
            let alpha = (alpha * fade).clamp(0.0, 1.0);
            // The head's pair and the tail's go clear unless flagged unfaded,
            // however few points there are.
            let ends = (at == 0 && !def.first_point_unfaded) || (at == last && !def.last_point_unfaded);
            let alpha = if ends { 0.0 } else { alpha };
            let across = across.map(|axis| axis * width * 0.5);
            let u = u_offset - at as f32 * repeats_u;
            let place = point.place;
            let side = |sign: f32, v: f32| -> [f32; 5] {
                let [x, y, z] = std::array::from_fn(|axis| place[axis] + across[axis] * sign);
                [x, y, z, u, v]
            };
            (
                side(1.0, v_offset),
                side(-1.0, v_offset + repeats_v),
                [red * tint[0], green * tint[1], blue * tint[2], alpha],
            )
        };
        let mut current = vertex(0);
        for at in 0..last {
            let (top, bottom, near) = current;
            let next = vertex(at + 1);
            current = next;
            let (next_top, next_bottom, far) = next;
            quads.push(H2ContrailQuad {
                corners: [top, next_top, bottom, next_bottom],
                colors: [near, far, near, far],
            });
        }
    }
}

/// Which way the ribbon lies across point `at` of `points` (newest first),
/// and the normal `contrail_fade` takes, by `shape`. `along` runs from the
/// newer point to the older (the head takes its older neighbour); the side
/// `across` points to gets v at the offset.
pub fn ribbon_axes(
    shape: ContrailShape,
    points: &VecDeque<Point>,
    at: usize,
    eye: [f32; 3],
) -> ([f32; 3], [f32; 3]) {
    let (newer, older) = if at == 0 {
        (&points[0], &points[1])
    } else {
        (&points[at - 1], &points[at])
    };
    let along: [f32; 3] = std::array::from_fn(|axis| older.place[axis] - newer.place[axis]);
    let up = [0.0, 0.0, 1.0];
    let flat = checked_unit([-along[1], along[0], 0.0]);
    match shape {
        ContrailShape::Vertical => (up, flat.unwrap_or(up)),
        ContrailShape::Horizontal => (flat.unwrap_or(up), up),
        ContrailShape::ViewerFacing => {
            let to_eye: [f32; 3] = std::array::from_fn(|axis| eye[axis] - newer.place[axis]);
            let across = checked_unit(cross(to_eye, along)).unwrap_or(up);
            (across, unit_or_up(cross(along, across)))
        }
    }
}

attached!(keeps function: H2ContrailAt);

