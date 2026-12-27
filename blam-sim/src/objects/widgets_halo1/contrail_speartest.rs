//! The contrail an object's attachment lets go in the 1999 Halo CE
//! ("Speartest"): a line of points for each of its markers, and a ribbon
//! between them.
//!
//! Read from `blambeta.exe`: the load steps (0x418750, 0x418700), a tick
//! (0x418A80), the new points (0x418D80), a point's tick (0x419210) and the draw
//! (0x463DB0). It is the later game's contrail (`contrails_common`) in whole
//! ticks, with a point's physics in its state, and lets go of no point when it
//! is switched. A preview has no water, no ground and nothing with a velocity of
//! its own.

use std::collections::VecDeque;
use std::sync::Arc;

use blam_tags::TagStruct;
use blam_tags::bitmap::BitmapHeader;
use blam_tags::math::real_math::{plus, scaled};
use blam_tags_definitions::runtime::TagReference;

use super::{AttachedEffect, SpriteAt, speartest_blend};
use crate::effects::classic_effects::{CeSprite, CeSpriteLook};
use crate::effects::contrails_common::{ContrailShape, ribbon_axes};
use crate::effects::sort_bias::SortBias;
use crate::math::random_math_halo1::CeRandom;
use crate::objects::flags_halo1::SPEARTEST_GRAVITY as GRAVITY;
use crate::objects::object_placement::ObjectIndex;
use crate::render::render_blend_halo1::FramebufferBlend;
use crate::tag_files::runtime_tag::BuildContext;
use crate::tag_files::tag_options_halo1::FadeMode;

const TICK: f32 = 1.0 / 30.0;
/// As many as the later game's: no contrail of the kit has a tenth of it.
const MOST_POINTS: usize = 256;
/// How many markers it asks its object for (0x418950).
pub(super) const MOST_LINES: u8 = 4;

/// A number, and whether the contrail's density scales it.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Scaled {
    value: f32,
    scales: bool,
}

impl Scaled {
    fn at(self, density: f32) -> f32 {
        if self.scales { self.value * density } else { self.value }
    }
}

/// A `contrail` tag, and the attachment that lets it go.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeartestContrail {
    /// The tag itself knows none and never plays.
    pub attached: Option<AttachedEffect>,
    pub look: Arc<CeSpriteLook>,
    /// What is added is first multiplied by the alpha, which no
    /// [`FramebufferBlend`] says.
    pub adds_by_alpha: bool,
    /// The first of the bitmap's first sequence; it shows no other.
    pub(super) image: u16,
    shape: ContrailShape,
    first_point_unfaded: bool,
    last_point_unfaded: bool,
    repeats: [Scaled; 2],
    /// A tick.
    scroll: [Scaled; 2],
    /// Points a tick.
    rate: Scaled,
    /// Units a tick along the marker's forward: the least and what chance adds.
    velocity: [Scaled; 2],
    /// The same along each axis of the world.
    error: [Scaled; 2],
    states: Vec<PointState>,
}

#[derive(Debug, Clone, PartialEq)]
struct PointState {
    /// Ticks: the least and what chance adds.
    duration: [Scaled; 2],
    transition: [Scaled; 2],
    gravity: Scaled,
    air_friction: Scaled,
    width: Scaled,
    /// Red, green, blue, alpha.
    color: [Scaled; 4],
}

/// The contrail in `root`. `None`: it is drawn as no contrail of the kit is.
pub(super) fn read(cx: &BuildContext<'_>, root: &TagStruct<'_>) -> Option<SpeartestContrail> {
    let mode = root.read_enum_option("render mode").unwrap_or_default();
    // The game's table 0x4BF314 has the alpha and one for it.
    let adds_by_alpha = mode.contains("unknown_alpha14");
    let blend = if adds_by_alpha { Some(FramebufferBlend::Add) } else { speartest_blend(&mode) };
    let shape = match &*root.option("render type") {
        "vertical orientation" => Some(ContrailShape::Vertical),
        "horizontal orientation" => Some(ContrailShape::Horizontal),
        "viewer facing" => Some(ContrailShape::ViewerFacing),
        _ => None,
    };
    let (Some(blend), Some(shape)) = (blend, shape) else {
        cx.note(format!("{}: a contrail of its render type and mode is not shown", cx.key().name));
        return None;
    };
    // One without a bitmap has the color of its points alone.
    let bitmap = root.reference("bitmap").map(|at| TagReference { group: Some(at.group), path: at.name.to_owned() });
    let image = match &bitmap {
        Some(bitmap) => {
            let header = cx.noted(cx.runtime::<BitmapHeader>(bitmap, &()))?;
            header.sequences.first().and_then(|sequence| u16::try_from(sequence.first_bitmap_index).ok()).unwrap_or(0)
        }
        None => 0,
    };
    let field = |name: &str, unit: f32| Scaled { value: root.real(name) * unit, scales: root.has_flag("flags", &format!("{name} scales")) };
    let repeat = |axis: &str| Scaled {
        value: root.real(&format!("texture repeats {axis}")),
        scales: root.has_flag("flags", &format!("texture scale {axis} scales")),
    };
    let rate = field("point generation rate", TICK);
    let states: Vec<_> = root.elements("point states").iter().map(PointState::read).collect();
    if states.is_empty() {
        return None;
    }
    let look = CeSpriteLook {
        bitmap: bitmap.unwrap_or_default(), blend, nonlinear_tint: false, clamp: root.has_flag("render flags", "clamped"),
        point_sampled: root.has_flag("render flags", "unfiltered"), fades: FadeMode::None, sort: SortBias::default(), secondary: None,
    };
    Some(SpeartestContrail {
        attached: None,
        // A look of its own where it does not say how it blends.
        look: if adds_by_alpha { Arc::new(look) } else { look.shared() },
        adds_by_alpha,
        image,
        shape,
        first_point_unfaded: root.has_flag("flags", "first point unfaded"),
        last_point_unfaded: root.has_flag("flags", "last point unfaded"),
        repeats: ["u", "v"].map(repeat),
        scroll: ["u", "v"].map(|axis| field(&format!("texture animation {axis}"), TICK)),
        rate: if rate.value < 0.0 { Scaled { value: 1.0, ..rate } } else { rate },
        velocity: ["point velocity", "point velocity delta"].map(|name| field(name, TICK)),
        error: ["point velocity error", "point velocity error delta"].map(|name| field(name, TICK)),
        states,
    })
}

impl SpeartestContrail {
    pub(super) fn heap_bytes(&self) -> usize {
        self.states.capacity() * size_of::<PointState>()
    }
}

impl PointState {
    fn read(state: &TagStruct<'_>) -> Self {
        let set = |option: &str| state.has_flag("scale flags", option);
        let ticks = |name: &str| Scaled { value: state.real(name) / TICK, scales: set(name) };
        let color = state.argb("color");
        let channels = ["color red", "color green", "color blue", "color alpha"];
        Self {
            duration: ["duration", "duration delta"].map(ticks),
            transition: ["transition duration", "transition duration delta"].map(ticks),
            gravity: Scaled { value: state.real("gravity scale"), scales: set("gravity") },
            air_friction: Scaled { value: state.real("air friction"), scales: set("air friction") },
            width: Scaled { value: state.real("width"), scales: set("width") },
            color: std::array::from_fn(|channel| Scaled { value: color[channel], scales: set(channels[channel]) }),
        }
    }
}

#[derive(Debug, Clone)]
struct Point {
    position: [f32; 3],
    /// Units a tick.
    velocity: [f32; 3],
    /// Of the contrail when it was let go.
    density: f32,
    /// `None` until its first tick.
    state: Option<usize>,
    /// On its way to the next state.
    leaving: bool,
    age: i32,
    length: i32,
    done: bool,
}

impl Point {
    fn tick(&mut self, states: &[PointState], random: &mut CeRandom) {
        let first = self.state.is_none();
        if !self.done {
            self.age += 1;
            while self.length <= 0 || self.age > self.length {
                let at = match self.state {
                    None => 0,
                    Some(at) if self.leaving => at + 1,
                    Some(at) if at + 1 < states.len() => {
                        self.leaving = true;
                        self.lasts(states[at].transition, random);
                        continue;
                    }
                    Some(_) => {
                        self.done = true;
                        break;
                    }
                };
                (self.state, self.leaving) = (Some(at), false);
                self.lasts(states[at].duration, random);
            }
        }
        if !first {
            let friction = self.between(states, |state| state.air_friction);
            self.velocity = scaled(self.velocity, 1.0 - friction);
            self.velocity[2] -= GRAVITY * self.between(states, |state| state.gravity);
            self.position = plus(self.position, self.velocity);
        }
    }

    fn lasts(&mut self, [least, more]: [Scaled; 2], random: &mut CeRandom) {
        (self.age, self.length) = (0, (random.next() * more.at(self.density) + least.at(self.density)) as i32);
    }

    /// A number of its state, or of the two it is between.
    fn between(&self, states: &[PointState], of: impl Fn(&PointState) -> Scaled) -> f32 {
        let at = self.state.unwrap_or(0);
        let now = of(&states[at]).at(self.density);
        match states.get(at + 1).filter(|_| self.leaving && self.length > 0) {
            Some(next) => now + (of(next).at(self.density) - now) * (self.age as f32 / self.length as f32).min(1.0),
            None => now,
        }
    }
}

/// The lines of one attachment.
#[derive(Debug, Clone, Default)]
pub(super) struct RunningContrail {
    /// One for each marker, each with its newest point first.
    lines: Vec<VecDeque<Point>>,
    /// Ticks to the next point.
    countdown: i32,
    density: f32,
    scroll: [f32; 2],
}

impl RunningContrail {
    pub(super) fn tick(&mut self, contrail: &SpeartestContrail, markers: &[[f32; 12]], object: ObjectIndex, time: f64, random: &mut CeRandom) {
        self.lines.resize_with(markers.len(), VecDeque::new);
        if let Some(density) = contrail.attached.as_ref().and_then(|attached| attached.scale(object, time)) {
            self.density = density;
            self.countdown -= 1;
            if self.countdown <= 0 {
                let rate = contrail.rate.at(density);
                self.countdown = 0;
                if rate > 0.0 {
                    self.add_points(contrail, markers, rate as usize, random);
                    self.countdown = rate.recip() as i32;
                }
            }
        }
        let [u, v] = contrail.scroll.map(|speed| speed.at(self.density));
        self.scroll = [(self.scroll[0] - u) % 1.0, (self.scroll[1] + v) % 1.0];
        for line in &mut self.lines {
            for point in line.iter_mut() {
                point.tick(&contrail.states, random);
            }
            // The oldest is held by the one before it while that still runs.
            let done = |at: usize| line.get(at).is_some_and(|point| point.done);
            if line.len().checked_sub(1).is_some_and(|last| done(last) && (last == 0 || done(last - 1))) {
                line.pop_back();
            }
        }
    }

    /// `due` on each line, on the way from its newest point to its marker.
    fn add_points(&mut self, contrail: &SpeartestContrail, markers: &[[f32; 12]], due: usize, random: &mut CeRandom) {
        let density = self.density;
        let one = |[least, more]: [Scaled; 2], random: &mut CeRandom| random.next() * more.at(density) + least.at(density);
        for (line, marker) in self.lines.iter_mut().zip(markers) {
            let position = [marker[9], marker[10], marker[11]];
            let forward = scaled([marker[0], marker[1], marker[2]], one(contrail.velocity, random));
            let velocity = plus(forward, [(); 3].map(|()| one(contrail.error, random)));
            let head = line.front().map(|point| (point.position, point.velocity, point.density));
            let count = if head.is_some() { due.max(1) } else { 1 };
            for at in 1..=count.min(MOST_POINTS.saturating_sub(line.len())) {
                let share = at as f32 / count as f32;
                let (from, from_velocity, from_density) = head.unwrap_or((position, velocity, density));
                let on_way = |from: [f32; 3], to: [f32; 3]| std::array::from_fn(|axis| from[axis] + (to[axis] - from[axis]) * share);
                line.push_front(Point {
                    position: on_way(from, position), velocity: on_way(from_velocity, velocity), density: from_density + (density - from_density) * share,
                    state: None, leaving: false, age: -1, length: 0, done: false,
                });
            }
        }
    }

    pub(super) fn quads(&self, contrail: &SpeartestContrail, sprite: &SpriteAt<'_>, out: &mut Vec<CeSprite>) {
        let [repeats_u, repeats_v] = contrail.repeats.map(|repeats| repeats.at(self.density));
        for line in self.lines.iter().filter(|line| line.len() > 1) {
            let last = line.len() - 1;
            // Both edges of the ribbon at a point, and its color there.
            let across = |at: usize| {
                let point = &line[at];
                let newer = at.saturating_sub(1);
                let (side, _) = ribbon_axes(contrail.shape, line[newer].position, line[newer + 1].position, sprite.view.eye);
                let half = point.between(&contrail.states, |state| state.width) * 0.5;
                let ends = (at == 0 && !contrail.first_point_unfaded) || (at == last && !contrail.last_point_unfaded);
                let color: [f32; 4] = std::array::from_fn(|channel| point.between(&contrail.states, |state| state.color[channel]).clamp(0.0, 1.0));
                let color = match (ends, contrail.look.blend) {
                    // What is added ends in black (0x4BF35C).
                    (true, FramebufferBlend::Add) => [0.0, 0.0, 0.0, f32::from(u8::from(!contrail.adds_by_alpha))],
                    (true, _) => [color[0], color[1], color[2], 0.0],
                    // And by nothing but its color.
                    (false, FramebufferBlend::Add) if !contrail.adds_by_alpha => [color[0], color[1], color[2], 1.0],
                    (false, _) => color,
                };
                let u = self.scroll[0] - at as f32 * repeats_u;
                let edges = [(-half, self.scroll[1] + repeats_v), (half, self.scroll[1])].map(|(out, v)| {
                    let [x, y, z] = plus(point.position, scaled(side, out));
                    [x, y, z, u, v]
                });
                (edges, color)
            };
            let mut near = across(0);
            for at in 1..=last {
                let far = across(at);
                let quad = sprite.quad([near.0[0], far.0[0], near.0[1], far.0[1]], near.1);
                out.push(CeSprite { right_color: Some(far.1), ..quad });
                near = far;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use blam_tags::game::GameId;
    use blam_tags::math::matrix_math::IDENTITY_TRANSFORM;

    use super::*;
    use crate::effects::classic_effects::Screen;
    use crate::effects::effect_world::PartKey;
    use crate::effects::lens_flares::view_ahead;
    use crate::effects::lens_flares_speartest::Rhythm;
    use crate::objects::widgets_halo1::WidgetDefinition;
    use crate::tag_files::test_kits::{kit, kit_root};

    fn is(value: f32) -> Scaled {
        Scaled { value, scales: false }
    }

    /// A point a tick, each a second in one state and half a second on the way
    /// to another that it leaves at once.
    fn contrail(blend: FramebufferBlend) -> SpeartestContrail {
        let state = |seconds: f32, width: f32| PointState {
            duration: [is(seconds * 30.0), is(0.0)], transition: [is(15.0), is(0.0)], gravity: is(0.0), air_friction: is(0.0), width: is(width),
            color: [1.0, 0.5, 0.25, 0.75].map(is),
        };
        SpeartestContrail {
            attached: Some(AttachedEffect { marker: String::new(), rhythm: Rhythm::ALWAYS, scale: [1.0, 1.0] }),
            look: super::super::blended(TagReference::default(), blend, false), adds_by_alpha: false, image: 0, shape: ContrailShape::Vertical,
            first_point_unfaded: false, last_point_unfaded: false, repeats: [is(2.0), is(1.0)], scroll: [is(0.0); 2], rate: is(1.0),
            velocity: [is(0.0); 2], error: [is(0.0); 2], states: vec![state(1.0, 0.5), state(0.0, 1.5)],
        }
    }

    /// `ticks` of it on a marker that goes a unit a tick along x.
    fn run(contrail: &SpeartestContrail, ticks: u32) -> RunningContrail {
        let (mut running, mut random) = (RunningContrail::default(), CeRandom::for_slot(1));
        for tick in 0..ticks {
            let mut marker = IDENTITY_TRANSFORM;
            marker[9] = tick as f32;
            running.tick(contrail, &[marker], ObjectIndex(0), f64::from(tick) / 30.0, &mut random);
        }
        running
    }

    fn drawn(contrail: &SpeartestContrail, running: &RunningContrail) -> Vec<CeSprite> {
        let screen = Screen::of(&view_ahead());
        let sprite = SpriteAt {
            view: &screen.frame, look: &contrail.look, image: 0, key: PartKey { run: 0, slot: 0 }, center: [0.0; 3], cluster: None, object: None,
        };
        let mut out = Vec::new();
        running.quads(contrail, &sprite, &mut out);
        out
    }

    #[test]
    fn a_moving_marker_leaves_points_that_go_again() {
        let on = contrail(FramebufferBlend::Add);
        assert_eq!(run(&on, 5).lines[0].iter().map(|point| point.position[0]).collect::<Vec<_>>(), [4.0, 3.0, 2.0, 1.0, 0.0]);
        // 31 ticks in its state and 16 on its way: all later ones are as long.
        let [short, long] = [100, 200].map(|ticks| run(&on, ticks).lines[0].len());
        assert_eq!(short, long);
        assert!((46..=49).contains(&long), "{long}");
        // Controls: no attachment, one that is off, no rate.
        let off = Rhythm::OFF;
        for still in [
            SpeartestContrail { attached: None, ..on.clone() },
            SpeartestContrail { attached: Some(AttachedEffect { marker: String::new(), rhythm: off, scale: [1.0; 2] }), ..on.clone() },
            SpeartestContrail { rate: is(0.0), ..on.clone() },
            SpeartestContrail { rate: Scaled { value: 1.0, scales: true }, attached: Some(AttachedEffect { marker: String::new(), rhythm: Rhythm::ALWAYS, scale: [0.0, 1.0] }), ..on },
        ] {
            assert!(run(&still, 20).lines[0].is_empty());
        }
    }

    #[test]
    fn a_rate_is_kept_in_whole_ticks() {
        let on = contrail(FramebufferBlend::Add);
        let half = SpeartestContrail { rate: is(0.5), ..on.clone() };
        assert_eq!(run(&half, 6).lines[0].iter().map(|point| point.position[0]).collect::<Vec<_>>(), [4.0, 2.0, 0.0]);
        // Two a tick, one of them half way; the first tick has one.
        let twice = SpeartestContrail { rate: is(2.0), ..on };
        assert_eq!(run(&twice, 3).lines[0].iter().map(|point| point.position[0]).collect::<Vec<_>>(), [2.0, 1.5, 1.0, 0.5, 0.0]);
    }

    #[test]
    fn a_ribbon_widens_and_its_ends_fade() {
        for blend in [FramebufferBlend::Add, FramebufferBlend::AlphaBlend] {
            let on = contrail(blend);
            let quads = drawn(&on, &run(&on, 45));
            assert_eq!(quads.len(), 44);
            let wide = |quad: &CeSprite| (quad.corners[0][2] - quad.corners[2][2]).abs();
            assert!((wide(&quads[3]) - 0.5).abs() < 1e-5 && wide(&quads[43]) > 1.0, "{} {}", wide(&quads[3]), wide(&quads[43]));
            // Twice over the texture for each point.
            assert!((quads[3].corners[0][3] - quads[3].corners[1][3] - 2.0).abs() < 1e-5);
            let (first, last) = (quads[0].color, quads[43].right_color.expect("the far end's"));
            match blend {
                FramebufferBlend::Add => assert_eq!([first, last], [[0.0, 0.0, 0.0, 1.0]; 2]),
                _ => assert!(first[3] == 0.0 && last[3] == 0.0 && first[0] == 1.0),
            }
            let middle = quads[3].color;
            assert!((middle[1] - 0.5).abs() < 1e-5 && (middle[3] - if blend == FramebufferBlend::Add { 1.0 } else { 0.75 }).abs() < 1e-5, "{middle:?}");
            let unfaded = SpeartestContrail { first_point_unfaded: true, ..on };
            assert_eq!(drawn(&unfaded, &run(&unfaded, 45))[0].color, middle);
        }
        // A marker that stands still leaves a ribbon without a length.
        let on = contrail(FramebufferBlend::Add);
        let (mut still, mut random) = (RunningContrail::default(), CeRandom::for_slot(1));
        for _ in 0..9 {
            still.tick(&on, &[IDENTITY_TRANSFORM], ObjectIndex(0), 0.0, &mut random);
        }
        assert!(drawn(&on, &still).iter().all(|quad| quad.corners[0][..3] == quad.corners[1][..3]));
    }

    /// Every contrail of the kit is read, with or without a bitmap.
    #[test]
    fn the_kits_contrails_are_read() {
        let Some((root, kit)) = kit_root(GameId::HaloCeSpeartest).zip(kit(GameId::HaloCeSpeartest)) else { return };
        let Ok(files) = std::fs::read_dir(root.join("contrails")) else { return };
        let tags = kit.tags();
        let (mut plain, mut by_alpha) = (0, Vec::new());
        for file in files {
            let name = file.expect("a file").file_name().into_string().expect("a name");
            if name.starts_with('.') {
                continue;
            }
            let widget = tags.runtime::<WidgetDefinition>(&TagReference { group: Some(u32::from_be_bytes(*b"cont")), path: name.clone() }, &());
            let Ok(WidgetDefinition::Contrail(contrail)) = widget.as_deref() else { panic!("{name}: {:?}", widget.err()) };
            // What is added takes no alpha, and the energy ball's has none.
            let colors = if contrail.look.blend == FramebufferBlend::Add && !contrail.adds_by_alpha { 0..3 } else { 3..4 };
            let shows = |state: &PointState| state.width.value > 0.0 && state.color[colors.clone()].iter().any(|channel| channel.value > 0.0);
            assert!(contrail.rate.value > 0.0 && contrail.states.iter().any(shows), "{name}: {contrail:?}");
            assert!(contrail.states.iter().any(|state| [state.duration, state.transition].as_flattened().iter().any(|ticks| ticks.value > 0.0)), "{name} lasts");
            plain += usize::from(contrail.look.bitmap.path.is_empty());
            by_alpha.extend(contrail.adds_by_alpha.then_some(name));
        }
        eprintln!("{plain} without a bitmap; added by alpha: {by_alpha:?}");
    }
}
