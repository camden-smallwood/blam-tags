//! Halo CE's `contrail`: what `attachments_new` hangs on a marker through
//! `contrail_new`, points let go by `contrail_add_points` that step through the
//! tag's `point states` (`contrail_update_points`), drawn as a ribbon by
//! `render_contrail` through the `effect` shader. Read from the Xbox 360
//! build's symbols. Halo 2's are its descendant, in `h2::contrails`.

use crate::objects::object_attachments::attachments_of;
use std::sync::Arc;

use blam_tags::bitmap::BitmapDefinition;
use blam_tags::{TagFile, TagStruct};

use crate::effects::contrails_common::ContrailScales;
use crate::effects::contrails_common::ContrailSequence;
use crate::effects::contrails_common::contrail_fade;
use crate::effects::contrails_common::contrail_frames;
use crate::effects::contrails_common::points_due;
use crate::effects::contrails_common::spread_point;
use crate::effects::contrails_common::trim_done_tail;

use crate::tag_files::tag_fields::elements;
use crate::tag_files::tag_fields::function_slot_of;
use crate::tag_files::tag_fields::has_flag;
use crate::bitmaps::bitmap_images::Image;
use crate::render::render_view::ViewFrame;
use crate::render::render_view::posed_on;
use crate::game::game_clock::SimClock;
use crate::game::game_clock::frame_steps;
use crate::tag_files::tag_loader::TagLoader;
use crate::objects::object_markers_halo1::CeObjectMarkers;
use crate::math::random_math_halo1::CeRandom;
use crate::game::game_time_halo1::PRE_ROLL;
use crate::render::render_blend_halo1::FramebufferBlend;
use crate::tag_files::tag_options_halo1::CeOption;
use crate::tag_files::tag_options_halo1::FadeMode;
use crate::tag_files::tag_fields::argb_alpha_first;
use blam_tags::math::real_math::cross;
use blam_tags::math::real_math::dot;
use blam_tags::math::real_math::unit_or_up;
use crate::physics::point_physics::PointPhysics;

/// A generous bound; the game's is a shared pool.
pub const MOST_POINTS: usize = 256;
/// `contrail_new` follows at most this many markers of the name.
pub const MOST_MARKERS: usize = 4;

/// What a point state's `scale flags` scale by what the point was born with.
#[derive(Debug, Clone, Copy, Default)]
pub struct StateScales {
    pub duration: [bool; 2],
    pub transition: [bool; 2],
    pub width: bool,
    pub color: bool,
}

impl StateScales {
    pub fn read(state: TagStruct<'_>) -> Self {
        let set = |option: &str| has_flag(state, "scale flags", option);
        Self {
            duration: [set("duration"), set("duration delta")],
            transition: [set("transition duration"), set("transition duration delta")],
            width: set("width"),
            color: set("color"),
        }
    }
}

/// `render type`: how a contrail lies in space. A number with no name draws
/// nothing, as ground mapped and double-marker linked do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderType {
    Vertical,
    Horizontal,
    MediaMapped,
    GroundMapped,
    ViewerFacing,
    DoubleMarkerLinked,
}

impl RenderType {
    pub fn read(root: TagStruct<'_>) -> Self {
        match root.read_enum_option("render type").as_deref() {
            Some("vertical orientation") => Self::Vertical,
            Some("horizontal orientation") => Self::Horizontal,
            Some("media mapped") => Self::MediaMapped,
            Some("ground mapped") => Self::GroundMapped,
            Some("viewer facing") => Self::ViewerFacing,
            _ => Self::DoubleMarkerLinked,
        }
    }
}


/// One of `point states`.
#[derive(Debug, Clone)]
pub struct PointState {
    pub duration: [f32; 2],
    pub transition: [f32; 2],
    pub physics: Option<PointPhysics>,
    pub width: f32,
    /// Alpha, red, green and blue, lower and upper.
    pub colors: [[f32; 4]; 2],
    pub scaled: StateScales,
}

pub fn read_state(reader: &TagLoader, state: TagStruct<'_>) -> PointState {
    let bounds = |name: &str| {
        let bounds = state.read_real_bounds(name);
        [bounds.lower, bounds.upper]
    };
    let physics = state
        .read_tag_ref_path("physics")
        .filter(|path| !path.is_empty())
        .and_then(|path| reader.load(&path, "point_physics", *b"pphy").ok())
        .map(|tag| PointPhysics::read(&tag));
    let color = |name: &str| argb_alpha_first(state, name);
    PointState {
        duration: bounds("duration"),
        transition: bounds("transition duration"),
        physics,
        width: state.read_real("width").unwrap_or(0.0),
        colors: [color("color lower bound"), color("color upper bound")],
        scaled: StateScales::read(state),
    }
}

/// A `contrail` tag.
#[derive(Debug, Clone)]
pub struct CeContrailDef {
    pub first_point_unfaded: bool,
    pub last_point_unfaded: bool,
    pub edge_fades_slowly: bool,
    pub scale_flags: ContrailScales,
    pub rate: f32,
    pub velocity: [f32; 2],
    pub cone: f32,
    pub render_type: RenderType,
    pub repeats: [f32; 2],
    pub scroll: [f32; 2],
    pub animation_rate: f32,
    pub sequences: Vec<[usize; 2]>,
    pub first_sequence: i32,
    pub sequence_count: i32,
    pub blend: FramebufferBlend,
    pub fade_mode: FadeMode,
    pub nonlinear_tint: bool,
    /// `shader flags`' `sort bias`: sorted a quarter unit nearer.
    pub sort_bias: bool,
    pub states: Vec<PointState>,
    /// Every image of its bitmap, by index.
    pub images: Vec<Option<Arc<Image>>>,
}

/// A contrail at the markers of its attachment's name.
#[derive(Debug, Clone)]
pub struct CeContrailAt {
    pub object: u8,
    pub def: Arc<CeContrailDef>,
    /// `A out`.. of `primary scale` (its density) and `change color`.
    pub primary: Option<usize>,
    pub change_color: Option<usize>,
    /// Node, position and forward of each marker.
    pub markers: Vec<(usize, [f32; 3], [f32; 3])>,
}

impl CeContrailAt {
    /// The same contrail with no primary scale (on at rest), for a test.
    #[cfg(any(test, feature = "test-support"))]
    pub fn without_primary(mut self) -> Self {
        self.primary = None;
        self
    }
}

/// Each of a bitmap's sequences as its first image and image count.
pub fn sequence_ranges(bitmap: &TagFile) -> Vec<[usize; 2]> {
    BitmapDefinition::from_tag(bitmap)
        .sequences
        .iter()
        .map(|sequence| {
            [
                sequence.first_bitmap_index.max(0) as usize,
                sequence.bitmap_count.max(0) as usize,
            ]
        })
        .collect()
}

pub fn read_contrail(reader: &TagLoader, path: &str) -> Option<CeContrailDef> {
    let tag = reader.load(path, "contrail", *b"cont").ok()?;
    let root = tag.root();
    let states: Vec<PointState> = elements(root, "point states")
        .into_iter()
        .map(|state| read_state(reader, state))
        .collect();
    if states.is_empty() {
        return None;
    }
    let real = |name: &str| root.read_real(name).unwrap_or(0.0);
    let velocity = root.read_real_bounds("point velocity");
    let short = |name: &str| root.read_int_any(name).unwrap_or(0) as i32;
    let (sequences, images) = contrail_frames(reader, root);
    let flag = |option: &str| has_flag(root, "flags", option);
    Some(CeContrailDef {
        first_point_unfaded: flag("first point unfaded"),
        last_point_unfaded: flag("last point unfaded"),
        edge_fades_slowly: flag("edge effect fades slowly"),
        scale_flags: ContrailScales::read(root),
        rate: real("point generation rate"),
        velocity: [velocity.lower, velocity.upper],
        cone: real("point velocity cone angle"),
        render_type: RenderType::read(root),
        repeats: [real("texture repeats u"), real("texture repeats v")],
        scroll: [real("texture animation u"), real("texture animation v")],
        animation_rate: real("animation rate"),
        sequences,
        first_sequence: short("first sequence index"),
        sequence_count: short("sequence count"),
        blend: FramebufferBlend::read(root),
        // A number with no name fades as perpendicular.
        fade_mode: FadeMode::read(root, "framebuffer fade mode")
            .unwrap_or(FadeMode::WhenPerpendicular),
        nonlinear_tint: has_flag(root, "shader flags", "nonlinear tint"),
        sort_bias: has_flag(root, "shader flags", "sort bias"),
        states,
        images,
    })
}

/// The contrails among `object`'s attachments.
pub fn read_ce_contrails(
    reader: &TagLoader,
    object: &TagFile,
    owner: u8,
    markers: &CeObjectMarkers,
) -> Vec<CeContrailAt> {
    let group = u32::from_be_bytes(*b"cont");
    let mut found = Vec::new();
    for (path, attachment) in attachments_of(object, group) {
        let Some(def) = read_contrail(reader, &path) else {
            continue;
        };
        let name = attachment.read_string("marker").unwrap_or_default();
        // `contrail_add_points`: the markers found, no name the origin.
        let at: Vec<(usize, [f32; 3], [f32; 3])> = markers
            .get(&name, MOST_MARKERS)
            .found()
            .iter()
            .map(|marker| (marker.node, marker.position, marker.forward()))
            .collect();
        if at.is_empty() {
            continue;
        }
        found.push(CeContrailAt {
            object: owner,
            def: Arc::new(def),
            primary: function_slot_of(attachment, "primary scale"),
            change_color: function_slot_of(attachment, "change color"),
            markers: at,
        });
    }
    found
}

/// A `contrail_point_datum`.
#[derive(Debug, Clone)]
pub struct Point {
    pub place: [f32; 3],
    pub velocity: [f32; 3],
    pub state: i32,
    pub age: f32,
    pub inverse: f32,
    /// On the way to the next state, rather than in one.
    pub moving_on: bool,
    pub done: bool,
    /// Its first update leaves it where it was let go.
    pub new: bool,
    pub density: f32,
}

/// A range at `random`, its lower bound and delta each by `scale` where
/// `scaled` says.
pub fn scaled_range(bounds: [f32; 2], scaled: [bool; 2], scale: f32, random: f32) -> f32 {
    let lower = bounds[0] * if scaled[0] { scale } else { 1.0 };
    let delta = (bounds[1] - bounds[0]) * if scaled[1] { scale } else { 1.0 };
    lower + random * delta
}

/// `contrail_update_points` for one point.
pub fn step_point(
    point: &mut Point,
    states: &[PointState],
    ground: f32,
    dt: f32,
    random: &mut CeRandom,
) {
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
                state.scaled.duration,
                point.density,
                random.next(),
            )
        } else if point.state as usize + 1 >= states.len() {
            point.done = true;
            return;
        } else {
            point.moving_on = true;
            let state = &states[point.state as usize];
            scaled_range(
                state.transition,
                state.scaled.transition,
                point.density,
                random.next(),
            )
        };
        point.age = 0.0;
        point.inverse = if seconds != 0.0 { seconds.recip() } else { 0.0 };
    }
    if point.new {
        point.new = false;
    } else if let Some(physics) = &states[point.state as usize].physics {
        let radius = states[point.state as usize].width * 0.5;
        physics.step(&mut point.place, &mut point.velocity, radius, ground, dt);
    }
}

/// Width and color (alpha first), blended on the way between two states.
pub fn point_look(point: &Point, states: &[PointState]) -> (f32, [f32; 4]) {
    let at = |state: &PointState| {
        let color_by = if state.scaled.color {
            point.density
        } else {
            1.0
        };
        let [low, high] = state.colors;
        let color: [f32; 4] =
            std::array::from_fn(|channel| low[channel] + (high[channel] - low[channel]) * color_by);
        (
            state.width
                * if state.scaled.width {
                    point.density
                } else {
                    1.0
                },
            color,
        )
    };
    let (width, color) = at(&states[point.state.max(0) as usize]);
    if !point.moving_on || point.state + 1 >= states.len() as i32 {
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

#[derive(Debug, Clone)]
pub struct RunningContrail {
    /// Newest first, per marker, as the game links them: a deque, as a point
    /// joins at the front.
    pub points: Vec<std::collections::VecDeque<Point>>,
    /// Time to the next point: `contrail_compute_new_point_count`.
    pub until_next: f32,
    pub density: f32,
    pub on: bool,
    pub sequence: ContrailSequence,
    pub scroll: [f32; 2],
    pub random: CeRandom,
}

/// One ribbon segment: its image, corners (place then u, v) and color.
#[derive(Debug, Clone)]
pub struct CeContrailQuad {
    pub contrail: usize,
    pub image: usize,
    pub corners: [[f32; 5]; 4],
    /// Each corner's color, as `render_contrail` writes one per vertex.
    pub colors: [[f32; 4]; 4],
}

/// What a slot keeps of its contrails.
#[derive(Debug, Clone, Default)]
pub struct CeContrailField {
    pub clock: SimClock,
    pub running: Vec<RunningContrail>,
}

/// `contrail_next_frame` over the tag's range of sequences.
pub fn next_frame(running: &mut RunningContrail, def: &CeContrailDef) {
    let RunningContrail {
        sequence, random, ..
    } = running;
    sequence.next_frame(&def.sequences, def.first_sequence, def.sequence_count, || {
        random.next()
    });
}

impl CeContrailField {
    pub fn advance(
        &mut self,
        contrails: &[CeContrailAt],
        inputs: impl Fn(u8) -> ([f32; 4], [bool; 4]),
        bones: Option<&[[f32; 4]]>,
        ground: f32,
        time: f32,
        load: u64,
    ) {
        if self.clock.needs_reset(time, load) {
            self.running = contrails
                .iter()
                .enumerate()
                .map(|(at, contrail)| {
                    let mut running = RunningContrail {
                        points: vec![std::collections::VecDeque::new(); contrail.markers.len()],
                        until_next: 0.0,
                        density: 0.0,
                        on: false,
                        sequence: ContrailSequence::default(),
                        scroll: [0.0; 2],
                        random: CeRandom::for_slot(at),
                    };
                    next_frame(&mut running, &contrail.def);
                    running
                })
                .collect();
            self.clock.start(time - PRE_ROLL);
        }
        // `game_frame` runs `contrails_update` each frame, by the frame's time.
        let now = self.clock.resume(time, PRE_ROLL);
        for step in frame_steps(now, time) {
            for (contrail, running) in contrails.iter().zip(&mut self.running) {
                let def = &contrail.def;
                // `object_get_function_value`: none is on at one.
                let (density, on) = match contrail.primary {
                    Some(output) => {
                        let (outputs, active) = inputs(contrail.object);
                        (outputs[output], active[output])
                    }
                    None => (1.0, true),
                };
                // Turning on or off lets go one point of no density.
                if on != running.on {
                    running.density = 0.0;
                    add_points(contrail, running, 1, bones);
                }
                running.density = density;
                let mut count = 0;
                running.on = on;
                if on {
                    // `contrail_compute_new_point_count`.
                    let rate = def.rate * if def.scale_flags.rate { density } else { 1.0 };
                    count = points_due(&mut running.until_next, rate, step, MOST_POINTS);
                }
                if count > 0 {
                    add_points(contrail, running, count, bones);
                }
                let rate = def.animation_rate
                    * if def.scale_flags.animation_rate {
                        density
                    } else {
                        1.0
                    };
                {
                    let RunningContrail {
                        sequence, random, ..
                    } = &mut *running;
                    sequence.advance(
                        rate,
                        step,
                        &def.sequences,
                        def.first_sequence,
                        def.sequence_count,
                        || random.next(),
                    );
                }
                let scroll = |speed: f32, scaled: bool| speed * if scaled { density } else { 1.0 };
                running.scroll[0] -= scroll(def.scroll[0], def.scale_flags.scroll[0]) * step;
                running.scroll[1] += scroll(def.scroll[1], def.scale_flags.scroll[1]) * step;
                let RunningContrail { points, random, .. } = running;
                for line in points.iter_mut() {
                    for point in line.iter_mut() {
                        step_point(point, &def.states, ground, step, random);
                    }
                    trim_done_tail(line, |point| point.done);
                }
            }
        }
        self.clock.record(time);
    }

    /// `render_contrail`, a quad between each two points of each marker's line.
    pub fn quads(
        &self,
        contrails: &[CeContrailAt],
        change_colors: impl Fn(u8) -> [[f32; 3]; 4],
        view: &ViewFrame,
    ) -> Vec<CeContrailQuad> {
        let mut quads = Vec::new();
        for (index, (contrail, running)) in contrails.iter().zip(&self.running).enumerate() {
            let def = &contrail.def;
            // Ground mapped and double-marker linked draw nothing.
            if matches!(
                def.render_type,
                RenderType::GroundMapped | RenderType::DoubleMarkerLinked
            ) {
                continue;
            }
            let image = running.sequence.image(&def.sequences);
            let tint = contrail
                .change_color
                .map_or([1.0; 3], |channel| change_colors(contrail.object)[channel]);
            let repeats_u = def.repeats[0]
                * if def.scale_flags.repeats[0] {
                    running.density
                } else {
                    1.0
                };
            let repeats_v = def.repeats[1]
                * if def.scale_flags.repeats[1] {
                    running.density
                } else {
                    1.0
                };
            for points in &running.points {
                if points.len() < 2 {
                    continue;
                }
                let last = points.len() - 1;
                let vertex = |at: usize| {
                    let point = &points[at];
                    let neighbour = if at == 0 { &points[1] } else { &points[at - 1] };
                    let (from, to) = if at == 0 {
                        (point.place, neighbour.place)
                    } else {
                        (neighbour.place, point.place)
                    };
                    let (width, [alpha, red, green, blue]) = point_look(point, &def.states);
                    let half = width * 0.5;
                    let along: [f32; 3] = std::array::from_fn(|axis| to[axis] - from[axis]);
                    // `render_contrail`: the first vertex of each pair (the far
                    // edge of the texture) lies on the minus side of `across`.
                    let (across, normal) = match def.render_type {
                        RenderType::Vertical => {
                            ([0.0, 0.0, 1.0], unit_or_up([-along[1], along[0], 0.0]))
                        }
                        RenderType::Horizontal | RenderType::MediaMapped => {
                            (unit_or_up([-along[1], along[0], 0.0]), [0.0, 0.0, 1.0])
                        }
                        _ => {
                            let to_eye: [f32; 3] =
                                std::array::from_fn(|axis| view.eye[axis] - from[axis]);
                            let across = unit_or_up(cross(to_eye, along));
                            (across, unit_or_up(cross(across, along)))
                        }
                    };
                    let to_eye: [f32; 3] =
                        std::array::from_fn(|axis| view.eye[axis] - point.place[axis]);
                    let fade = contrail_fade(def.fade_mode, def.edge_fades_slowly, normal, to_eye);
                    let unfaded = if at == 0 {
                        def.first_point_unfaded
                    } else {
                        def.last_point_unfaded
                    };
                    let ends = (at == 0 || at == last) && !unfaded;
                    let alpha = if ends {
                        0.0
                    } else {
                        (alpha * fade).clamp(0.0, 1.0)
                    };
                    let u = running.scroll[0] - at as f32 * repeats_u;
                    let place = point.place;
                    let side = |sign: f32, v: f32| -> [f32; 5] {
                        let [x, y, z] =
                            std::array::from_fn(|axis| place[axis] + across[axis] * half * sign);
                        [x, y, z, u, v]
                    };
                    (
                        side(-1.0, repeats_v + running.scroll[1]),
                        side(1.0, running.scroll[1]),
                        [red * tint[0], green * tint[1], blue * tint[2], alpha],
                    )
                };
                // Each interior vertex is worked out once, carried from one
                // quad to the next.
                let mut current = vertex(0);
                for at in 0..last {
                    let (top, bottom, near) = current;
                    let next = vertex(at + 1);
                    current = next;
                    let (next_top, next_bottom, far) = next;
                    let [near, far] =
                        [near, far].map(|color| color.map(|channel| channel.clamp(0.0, 1.0)));
                    let colors = [near, far, near, far];
                    quads.push(CeContrailQuad {
                        contrail: index,
                        image,
                        corners: [top, next_top, bottom, next_bottom],
                        colors,
                    });
                }
            }
        }
        quads
    }
}

impl crate::objects::object_functions::object_functions_halo1::ReadsOutputs for CeContrailAt {
    fn object(&self) -> u8 {
        self.object
    }
    fn outputs_read(&self) -> Vec<usize> {
        self.primary.into_iter().collect()
    }
}

/// `contrail_add_points`: `count` new points at each marker, aimed into the
/// tag's cone round the marker's forward.
pub fn add_points(
    contrail: &CeContrailAt,
    running: &mut RunningContrail,
    count: usize,
    bones: Option<&[[f32; 4]]>,
) {
    let def = &contrail.def;
    let density = running.density;
    let cone = def.cone * if def.scale_flags.cone { density } else { 1.0 };
    for (line, (node, position, forward)) in running.points.iter_mut().zip(&contrail.markers) {
        let (origin, forward) = posed_on(*node, *position, *forward, bones);
        let forward = unit_or_up(forward);
        // `contrail_add_points` spreads what one frame adds along the way
        // from the last head point to the marker; the last lands on it.
        let head = line
            .front()
            .map(|point| (point.place, point.velocity, point.density));
        for added in 1..=count {
            if line.len() >= MOST_POINTS {
                break;
            }
            let speed = scaled_range(
                def.velocity,
                def.scale_flags.velocity,
                density,
                running.random.next(),
            );
            // `seed_random_vector_in_cone3d`.
            let spread = cone * running.random.next();
            let turn = running.random.next() * std::f32::consts::TAU;
            let side = unit_or_up(cross(forward, [0.0, 0.0, 1.0]));
            let side = if dot(side, side) < 0.5 {
                [0.0, 1.0, 0.0]
            } else {
                side
            };
            let lift = cross(side, forward);
            let direction: [f32; 3] = std::array::from_fn(|axis| {
                forward[axis] * spread.cos()
                    + (side[axis] * turn.cos() + lift[axis] * turn.sin()) * spread.sin()
            });
            let velocity = direction.map(|axis| axis * speed);
            let (place, velocity, point_density) =
                spread_point(head, (origin, velocity, density), added, count);
            line.push_front(
                Point {
                    place,
                    velocity,
                    state: -1,
                    age: 0.0,
                    inverse: 0.0,
                    moving_on: true,
                    done: false,
                    new: true,
                    density: point_density,
                },
            );
        }
    }
}

