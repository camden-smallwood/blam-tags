//! Glow widgets: their markers, particles and field.

use std::sync::Arc;

use blam_tags::{TagStruct, math::real_math::{cross, dot, nonzero_unit}};
use blam_tags::bitmap::{BitmapHeader, speartest_sprite_scale};
use blam_tags::game::GameId;
use crate::effects::classic_effects::{CeSprite, CeSpriteLook, Screen};
use crate::game::game_rules::HALO1_TICK_RATE;
use crate::math::random_math_halo1::CeRandom;
use crate::objects::antennas::reference;
use crate::tag_files::runtime_tag::BuildContext;
use crate::tag_files::tag_fields::function_slot;
use super::{SpriteAt, additive};

/// `object_get_marker_by_name`'s most, which a glow asks for.
pub const MOST_MARKERS: usize = 5;

/// A marker posed for this frame: place, forward and up.
#[derive(Debug, Clone, Copy, Default)]
pub struct PosedMarker {
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
}

/// A value an `attachment` may drive: the tag's value, then the multipliers
/// the function lerps between.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Driven {
    pub source: Option<usize>,
    pub value: f32,
    pub low: f32,
    pub high: f32,
}

impl Driven {
    /// `object_get_function_value`, lerped as `glow_update` does.
    pub fn value(&self, outputs: &[f32; 4]) -> f32 {
        match self.source {
            Some(slot) => ((self.high - self.low) * outputs[slot] + self.low) * self.value,
            None => self.value,
        }
    }
}

/// A `glow` (`glw!`): particles spiralling along a chain of up to five
/// markers of one name, and particles shed from them. Read from the Xbox 360
/// build's `glow_new`, `glow_update` and `glow_render`; tool's postprocess
/// (`sub_525190`) only moves the `attachment`s down by one.
#[derive(Debug, Clone, PartialEq)]
pub struct CeGlowDefinition {
    /// `object_get_marker_by_name` with room for five.
    pub marker: String,
    pub most_markers: u8,
    pub particle_count: usize,
    pub boundary: Option<Boundary>,
    pub normal_distribution: Option<NormalDistribution>,
    pub trailing_distribution: Option<TrailingDistribution>,
    pub flags: GlowFlags,
    pub rotation: Driven,
    pub translation: Driven,
    /// Distance bounds, lerped between by the function's multipliers.
    pub distance_source: Option<usize>,
    pub distance: [f32; 2],
    pub distance_multiplier: [f32; 2],
    /// When set, `glow_normal_particle_new` (HCEX 0x8380C4C8) skips the
    /// random size, so a normal particle's size stays 0 (a texel to a pixel):
    /// no `glow_*` function reads the tag's `size attachment multiplier`.
    /// Nor does any read `scale color 0`/`scale color 1`;
    /// `glow_normal_particle_update_color` (0x8380B8A8) lerps the color
    /// bounds by the output instead. Both are the game's, so neither is read
    /// here.
    pub size_source: Option<usize>,
    pub size: [f32; 2],
    pub color_source: Option<usize>,
    /// Red, green and blue of the two bounds.
    pub colors: [[f32; 3]; 2],
    pub color_rate: f32,
    pub fading: f32,
    /// What the way along the chain is divided by at either end, for the share
    /// that is left there: half of `fading`, all of it in the 1999 build, whose
    /// glows jump from half to full (`blambeta.exe` 0x444E50).
    pub fade_width: f32,
    pub generation: f32,
    pub lifetime: f32,
    pub trailing_velocity: f32,
    pub trailing_t: [f32; 2],
    /// `bitmap_dimension`: the first sprite's width in pixels.
    pub dimension: f32,
    /// The first sprite: left, right, top, bottom, its registration point,
    /// and the width of the image it is cut from.
    pub rect: [f32; 4],
    pub registration: [f32; 2],
    pub image_width: f32,
    pub image: u16,
    pub look: Arc<CeSpriteLook>,
}

/// The real bounds field `name`, or 0 to 0 without one.
pub fn read_bounds(root: TagStruct<'_>, name: &str) -> [f32; 2] {
    match root.field(name).and_then(|field| field.value()) {
        Some(blam_tags::TagFieldData::RealBounds(bounds)) => [bounds.lower, bounds.upper],
        _ => [0.0; 2],
    }
}

pub(super) fn read_glow(cx: &BuildContext<'_>, root: TagStruct<'_>) -> Option<CeGlowDefinition> {
    let speartest = cx.game() == Some(GameId::HaloCeSpeartest);
    let marker = root.read_string("attachment marker").unwrap_or_default();
    // `glow_new`: only a bitmap of sprites makes one.
    let bitmap = reference(root, "texture")?;
    let header = cx.noted(cx.runtime::<BitmapHeader>(&bitmap, &()))?;
    let texture = cx.noted(cx.tag(&bitmap))?;
    if speartest {
        // Every glow of the kit is added and faces the screen.
        if root.option("render mode") != "add" || root.option("render orientation") != "normal" {
            cx.note(format!("{}: this kind of glow is not shown for this game", cx.key().name));
            return None;
        }
    } else if !texture.root().field("type").is_some_and(|field| field.enum_is("sprites")) {
        return None;
    }
    let sprite = header.sequences.first()?.sprites.first()?;
    let image = sprite.bitmap_index as u16;
    let (_, info) = header.image(u32::from(image), cx.rules().bitmaps.past_end)?;
    let image_width = f32::from(info.width.max(1));
    let rect = sprite.rect();
    let registration = sprite.registration_point;
    // The 1999 build divides a size by the image and not the sprite (0x444CC0),
    // and its sprites have a scale of their own.
    let dimension = match speartest_sprite_scale(&texture.root()) {
        Some(scale) => image_width / scale,
        None => ((rect[1] - rect[0]) * image_width).trunc(),
    };
    let real = |name: &str| root.read_real(name).unwrap_or(0.0);
    let attachment = |n: usize| {
        function_slot(crate::tag_files::tag_fields::nth_field(
            root,
            "attachment",
            n,
        ))
    };
    let [color_low, color_high] = [root.argb("color_bound_0"), root.argb("color_bound_1")];
    Some(CeGlowDefinition {
        marker,
        most_markers: MOST_MARKERS as u8,
        particle_count: root.read_int_any("number of particles").unwrap_or(0).max(0) as usize,
        boundary: glow_option(
            root,
            "boundary effect",
            &[("bounce", Boundary::Bounce), ("wrap", Boundary::Wrap)],
        ),
        normal_distribution: glow_option(
            root,
            "normal particle distribution",
            &[
                ("distributed randomly", NormalDistribution::Randomly),
                ("normal particles distributed randomly", NormalDistribution::Randomly),
                ("distributed uniformly", NormalDistribution::Uniformly),
            ],
        ),
        trailing_distribution: glow_option(
            root,
            "trailing particle distribution",
            &[
                ("emit vertically", TrailingDistribution::Vertically),
                ("emit normal (up)", TrailingDistribution::Normal),
                ("emit randomly", TrailingDistribution::Randomly),
                ("particles emit vertically", TrailingDistribution::Vertically),
                ("particles emit normal (up)", TrailingDistribution::Normal),
                ("particles emit randomly", TrailingDistribution::Randomly),
            ],
        ),
        flags: GlowFlags::read(root),
        // The first `attachment`, of the particles' own rotation, is read by nothing.
        rotation: Driven {
            source: attachment(1),
            value: real("effect rotational velocity"),
            low: real("effect rot vel mul low"),
            high: real("effect rot vel mul high"),
        },
        translation: Driven {
            source: attachment(2),
            value: real("effect translational velocity"),
            low: real("effect trans vel mul low"),
            high: real("effect trans vel mul high"),
        },
        distance_source: attachment(3),
        distance: [
            real("min distance particle to object"),
            real("max distance particle to object"),
        ],
        distance_multiplier: [
            real("distance to object mul low"),
            real("distance to object mul high"),
        ],
        size_source: attachment(4),
        size: if speartest { [real("particle size lower bound"), real("particle size upper bound")] } else { read_bounds(root, "particle size bounds") },
        color_source: attachment(5),
        colors: [
            [color_low[0], color_low[1], color_low[2]],
            [color_high[0], color_high[1], color_high[2]],
        ],
        color_rate: real("color rate of change"),
        fading: real("fading percentage of glow"),
        fade_width: real("fading percentage of glow") * if speartest { 1.0 } else { 0.5 },
        generation: real("particle generation freq"),
        lifetime: real("lifetime of trailing particles"),
        trailing_velocity: real("velocity of trailing particles"),
        trailing_t: [
            real("trailing particle minimum t"),
            real("trailing particle maximum t"),
        ],
        dimension,
        rect,
        registration,
        image_width,
        image,
        look: additive(bitmap, false),
    })
}

/// A glow's `glow flags`, by name.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlowFlags {
    pub modify_color_by_t: bool,
    pub reverse: bool,
    pub alternate: bool,
    pub trailing_fade: bool,
    pub trailing_shrink: bool,
    pub trailing_slow: bool,
}

impl GlowFlags {
    pub fn read(root: TagStruct<'_>) -> Self {
        let set = |option: &str| root.has_flag("glow flags", option);
        Self {
            modify_color_by_t: set("modify particle color in range"),
            reverse: set("particles move backwards"),
            // Misspelled in the 1999 build.
            alternate: set("particles move in both directions") || set("partices move in both directions"),
            trailing_fade: set("trailing particles fade over time"),
            trailing_shrink: set("trailing particles shrink over time"),
            trailing_slow: set("trailing particles slow over time"),
        }
    }
}

/// `boundary effect`: what a particle does at the end of the object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Boundary {
    Bounce,
    Wrap,
}

/// `normal particle distribution`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NormalDistribution {
    Randomly,
    Uniformly,
}

/// `trailing particle distribution`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrailingDistribution {
    Vertically,
    Normal,
    Randomly,
}

/// The option `field` holds among `names`; none for a number the list does
/// not name, which the glow's switches pass over.
pub fn glow_option<T: Copy>(root: TagStruct<'_>, field: &str, names: &[(&str, T)]) -> Option<T> {
    let held = root.read_enum_option(field)?;
    names
        .iter()
        .find(|(name, _)| *name == held)
        .map(|(_, value)| *value)
}

/// A `glow_particle`.
#[derive(Debug, Clone, Copy, Default)]
pub struct GlowParticle {
    pub trailing: bool,
    /// Flag 1: travelling toward the start.
    pub reverse: bool,
    pub parent: usize,
    pub initial_angle: f32,
    pub color: [f32; 3],
    pub distance: f32,
    pub initial_size: f32,
    pub present_size: f32,
    pub t: f32,
    pub position: [f32; 3],
    pub initial_velocity: [f32; 3],
    pub ticks: i32,
    pub lifetime: i32,
    pub fade: f32,
}

/// A glow as `glow_datum` keeps it.
#[derive(Debug, Clone, Default)]
pub struct RunningGlow {
    pub initialized: bool,
    pub order: [usize; 5],
    pub times: [f32; 5],
    pub total: f32,
    particles: Vec<usize>,
    pub accumulated_ticks: i32,
    pub random: CeRandom,
}

/// `glow_initialize` allocates 512 particle slots for the entire world.
const MOST_GLOW_PARTICLES: usize = 512;

pub(super) struct GlowPool {
    particles: Box<[GlowParticle; MOST_GLOW_PARTICLES]>,
    free: Vec<usize>,
}

impl Default for GlowPool {
    fn default() -> Self {
        Self {
            particles: Box::new([GlowParticle::default(); MOST_GLOW_PARTICLES]),
            free: (0..MOST_GLOW_PARTICLES).rev().collect(),
        }
    }
}

impl GlowPool {
    fn insert(&mut self, particle: GlowParticle) -> Option<usize> {
        let slot = self.free.pop()?;
        self.particles[slot] = particle;
        Some(slot)
    }
}

impl RunningGlow {
    pub(super) fn new(seed: u32) -> Self {
        Self { random: CeRandom::for_slot(seed as usize), ..Self::default() }
    }

    pub(super) fn release(&mut self, pool: &mut GlowPool) {
        pool.free.append(&mut self.particles);
    }

    pub(super) fn prepare(&mut self, glow: &CeGlowDefinition, markers: &[PosedMarker], outputs: &[f32; 4], pool: &mut GlowPool) {
        if self.initialized || markers.len() < 4 {
            return;
        }
        self.initialize(glow, markers, pool);
        self.update_normals(glow, markers, outputs, pool, 0.0);
    }

    fn update_normals(&self, glow: &CeGlowDefinition, markers: &[PosedMarker], outputs: &[f32; 4], pool: &mut GlowPool, dt: f32) {
        let velocity = glow.translation.value(outputs);
        let rotation = if velocity == 0.0 { 0.0 } else { glow.rotation.value(outputs) / velocity };
        for &slot in &self.particles {
            let particle = &mut pool.particles[slot];
            if !particle.trailing {
                self.move_normal(glow, outputs, markers, particle, dt * velocity, rotation);
                self.color_normal(glow, outputs, particle);
                particle.present_size = particle.initial_size;
            }
        }
    }

    pub(super) fn tick(&mut self, glow: &CeGlowDefinition, markers: &[PosedMarker], outputs: &[f32; 4], pool: &mut GlowPool) {
        if markers.is_empty() || (2..4).contains(&markers.len()) {
            return;
        }
        if markers.len() > 1 {
            self.update_normals(glow, markers, outputs, pool, HALO1_TICK_RATE.recip());
        }
        self.accumulated_ticks = self.accumulated_ticks.saturating_add(1);
        self.particles.retain(|&slot| {
            let particle = &mut pool.particles[slot];
            if !particle.trailing {
                return true;
            }
            particle.ticks += 1;
            if particle.ticks > particle.lifetime {
                pool.free.push(slot);
                return false;
            }
            let left = (1.0 - particle.ticks as f32 / particle.lifetime.max(1) as f32).clamp(0.0, 1.0);
            particle.fade = if glow.flags.trailing_fade { left } else { 1.0 };
            particle.present_size = if glow.flags.trailing_shrink { left * particle.initial_size } else { particle.initial_size };
            let velocity = if glow.flags.trailing_slow { particle.initial_velocity.map(|axis| axis * left) } else { particle.initial_velocity };
            particle.position = trailing_step(particle.position, velocity, 1);
            true
        });
        if glow.generation > 0.01 {
            let period = (HALO1_TICK_RATE / glow.generation).max(1.0);
            while self.accumulated_ticks as f32 > period {
                if !pool.free.is_empty() {
                    let mut particle = self.trailing_particle(glow, markers);
                    particle.fade = 1.0;
                    particle.present_size = particle.initial_size;
                    if let Some(slot) = pool.insert(particle) {
                        self.particles.push(slot);
                    }
                }
                self.accumulated_ticks -= period as i32;
            }
        }
    }

    pub(super) fn quads(&self, glow: &CeGlowDefinition, pool: &GlowPool, screen: &Screen, sprite: &SpriteAt<'_>, out: &mut Vec<CeSprite>) {
        let view = &screen.frame;
        let [left, right, top, bottom] = glow.rect;
        let center_uv = [left + glow.registration[0], top + glow.registration[1]];
        for &slot in &self.particles {
            let particle = &pool.particles[slot];
            let scale = if particle.present_size == 0.0 {
                screen.diameter(particle.position, 0.5).recip()
            } else {
                particle.present_size
            };
            let size = glow.image_width * scale;
            if !(size > 0.0 && size.is_finite() && particle.position.iter().all(|axis| axis.is_finite())) {
                continue;
            }
            let corner = |u: f32, v: f32| {
                let x = u - center_uv[0];
                let y = center_uv[1] - v;
                let [a, b, c] = std::array::from_fn(|axis| {
                    particle.position[axis] + (view.right[axis] * x + view.up[axis] * y) * size
                });
                [a, b, c, u, v]
            };
            let [red, green, blue] = particle.color;
            // The sprite's own origin, which the glow's sort point is the mean of.
            out.push(CeSprite {
                center: particle.position,
                ..sprite.quad(
                    [corner(left, bottom), corner(right, bottom), corner(left, top), corner(right, top)],
                    [red, green, blue, particle.fade].map(|channel| channel.clamp(0.0, 1.0)),
                )
            });
        }
    }
}

/// `nonuniform_cubic_spline_vector3d`: Newton's divided differences through
/// four points at four times.
pub fn nonuniform_cubic(f: [[f32; 3]; 4], times: [f32; 4], t: f32) -> [f32; 3] {
    let [t0, t1, t2, t3] = times;
    std::array::from_fn(|axis| {
        let d01 = (f[1][axis] - f[0][axis]) / (t1 - t0);
        let d12 = (f[2][axis] - f[1][axis]) / (t2 - t1);
        let d23 = (f[3][axis] - f[2][axis]) / (t3 - t2);
        let d012 = (d12 - d01) / (t2 - t0);
        let d123 = (d23 - d12) / (t3 - t1);
        let d0123 = (d123 - d012) / (t3 - t0);
        ((d0123 * (t - t2) + d012) * (t - t1) + d01) * (t - t0) + f[0][axis]
    })
}

impl RunningGlow {
    /// `get_particle_world_position`, for four or more markers: the spline
    /// through the four markers nearest `t`, swung about it by the angle.
    /// Two or three markers take a path in the game that reads curves it
    /// never fills in, so those glows are left out.
    pub fn world_position(
        &self,
        markers: &[PosedMarker],
        particle: &mut GlowParticle,
        rotation_per_unit_t: f32,
    ) -> bool {
        let count = markers.len();
        let last = count - 1;
        let t = particle.t;
        let parent = (0..last)
            .find(|&at| self.times[at] <= t && self.times[at + 1] > t)
            .unwrap_or(last);
        particle.parent = parent;
        if count < 4 {
            return false;
        }
        // Within range of the four the window takes; `t` past the ends would
        // read a fifth marker that is not there.
        let segment = (0..last)
            .find(|&at| self.times[at] <= t && t <= self.times[at + 1])
            .unwrap_or(last)
            .min(last - 1);
        let (mut low, mut high) = (segment, segment + 1);
        while high - low + 1 < 4 {
            low = low.saturating_sub(1);
            if high < last {
                high += 1;
            }
        }
        let picked: [PosedMarker; 4] = std::array::from_fn(|at| markers[self.order[low + at]]);
        let times: [f32; 4] = std::array::from_fn(|at| self.times[low + at]);
        let place = nonuniform_cubic(picked.map(|marker| marker.position), times, t);
        let up = nonuniform_cubic(picked.map(|marker| marker.up), times, t);
        let left = nonuniform_cubic(
            picked.map(|marker| cross(marker.up, marker.forward)),
            times,
            t,
        );
        let angle = t * rotation_per_unit_t + particle.initial_angle;
        let (sine, cosine) = angle.sin_cos();
        particle.position = std::array::from_fn(|axis| {
            place[axis] + (left[axis] * cosine + up[axis] * sine) * particle.distance
        });
        true
    }

    /// `glow_update`'s first pass: each marker's next is the one its forward
    /// points at most, and the chain is read back from the one with none.
    /// No more than `room` particles are made, as the shared array allows.
    fn initialize(&mut self, glow: &CeGlowDefinition, markers: &[PosedMarker], pool: &mut GlowPool) {
        let count = markers.len();
        let mut next = [None; 5];
        for (at, marker) in markers.iter().enumerate() {
            let mut best = 0.0;
            for (other, candidate) in markers.iter().enumerate() {
                if other == at {
                    continue;
                }
                let mut toward: [f32; 3] =
                    std::array::from_fn(|axis| candidate.position[axis] - marker.position[axis]);
                let length = dot(toward, toward).sqrt();
                if length.abs() >= 0.0001 {
                    toward = toward.map(|axis| axis / length);
                }
                let facing = dot(marker.forward, toward);
                if facing > best {
                    next[at] = Some(other);
                    best = facing;
                }
            }
        }
        let mut wanted = None;
        for slot in (0..count).rev() {
            let found = (0..count).rev().find(|&at| next[at] == wanted);
            if let Some(found) = found {
                self.order[slot] = found;
            }
            wanted = found;
        }
        self.times[0] = 0.0;
        self.total = 0.0;
        for at in 0..count - 1 {
            let [from, to] = [
                markers[self.order[at]].position,
                markers[self.order[at + 1]].position,
            ];
            let step: [f32; 3] = std::array::from_fn(|axis| to[axis] - from[axis]);
            self.total += dot(step, step).sqrt();
            self.times[at + 1] = self.total;
        }
        // `glow_particles_initialize`.
        let mut forward = true;
        for index in 0..glow.particle_count.min(pool.free.len()) {
            let mut particle = self.normal_particle(glow, index);
            if glow.flags.reverse {
                particle.reverse = true;
            }
            if glow.flags.alternate {
                particle.reverse = !forward;
                forward = !forward;
            }
            if let Some(slot) = pool.insert(particle) {
                self.particles.push(slot);
            }
        }
        self.initialized = true;
        self.accumulated_ticks = 0;
    }

    /// `glow_normal_particle_new`.
    pub fn normal_particle(&mut self, glow: &CeGlowDefinition, index: usize) -> GlowParticle {
        let random = &mut self.random;
        let mut particle = GlowParticle::default();
        if glow.distance_source.is_none() {
            particle.distance = random.range(glow.distance[0], glow.distance[1]);
        }
        if glow.size_source.is_none() {
            particle.initial_size = random.range(glow.size[0], glow.size[1]) / glow.dimension;
        }
        if glow.color_source.is_none() && !glow.flags.modify_color_by_t {
            let at = random.range(0.0, 1.0);
            particle.color = std::array::from_fn(|channel| {
                (glow.colors[1][channel] - glow.colors[0][channel]) * at + glow.colors[0][channel]
            });
        }
        match glow.normal_distribution {
            Some(NormalDistribution::Randomly) => {
                particle.t = random.range(0.0, self.total);
                particle.initial_angle = random.range(0.0, std::f32::consts::TAU);
            }
            Some(NormalDistribution::Uniformly) => {
                particle.t = index as f32 / glow.particle_count as f32 * self.total;
                particle.initial_angle = random.range(0.0, std::f32::consts::TAU);
            }
            None => {}
        }
        particle
    }

    /// `glow_normal_particle_update_position`.
    pub fn move_normal(
        &self,
        glow: &CeGlowDefinition,
        outputs: &[f32; 4],
        markers: &[PosedMarker],
        particle: &mut GlowParticle,
        step: f32,
        rotation: f32,
    ) {
        if let Some(slot) = glow.distance_source {
            let [low, high] = glow.distance_multiplier;
            particle.distance = ((high - low) * outputs[slot] + low)
                * (glow.distance[1] - glow.distance[0])
                + glow.distance[0];
        }
        let total = self.total;
        if particle.reverse {
            particle.t -= step;
            if particle.t < 0.0 && total > 0.0 {
                match glow.boundary {
                    Some(Boundary::Bounce) => {
                        particle.t = bounce(particle.t, total);
                        particle.reverse = false;
                    }
                    Some(Boundary::Wrap) => {
                        particle.t = wrap(particle.t, total);
                    }
                    None => {}
                }
            }
        } else {
            particle.t += step;
            if particle.t > total && total > 0.0 {
                match glow.boundary {
                    Some(Boundary::Bounce) => {
                        particle.t = bounce(particle.t, total);
                        particle.reverse = true;
                    }
                    Some(Boundary::Wrap) => {
                        particle.t = wrap(particle.t, total);
                    }
                    None => {}
                }
            }
        }
        self.world_position(markers, particle, rotation);
    }

    /// `glow_normal_particle_update_color`: its color, then the fade at
    /// either end of the chain.
    pub fn color_normal(&self, glow: &CeGlowDefinition, outputs: &[f32; 4], particle: &mut GlowParticle) {
        let [low, high] = glow.colors;
        if let Some(slot) = glow.color_source {
            particle.color = std::array::from_fn(|channel| {
                (high[channel] - low[channel]) * outputs[slot] + low[channel]
            });
        }
        if glow.flags.modify_color_by_t {
            particle.color = std::array::from_fn(|channel| {
                (high[channel] - low[channel]) * glow.color_rate * particle.t + low[channel]
            });
        }
        let along = particle.t / self.total;
        let edge = glow.fading * 0.5;
        particle.fade = if along < edge {
            along / glow.fade_width
        } else if along <= 1.0 - edge {
            1.0
        } else {
            (1.0 - along) / glow.fade_width
        };
        particle.fade = if particle.fade >= 0.0 {
            particle.fade.min(1.0)
        } else {
            0.0
        };
    }

    /// `glow_trailing_particle_new`.
    pub fn trailing_particle(&mut self, glow: &CeGlowDefinition, markers: &[PosedMarker]) -> GlowParticle {
        let mut particle = GlowParticle {
            trailing: true,
            ..GlowParticle::default()
        };
        if markers.len() <= 1 {
            particle.position = markers[0].position;
        } else {
            particle.t = self.random.range(
                glow.trailing_t[0] * self.total,
                glow.trailing_t[1] * self.total,
            );
            self.world_position(markers, &mut particle, 0.0);
        }
        particle.initial_velocity = match glow.trailing_distribution {
            Some(TrailingDistribution::Vertically) => [0.0, 0.0, 1.0],
            Some(TrailingDistribution::Normal) => markers[particle.parent].up,
            Some(TrailingDistribution::Randomly) => {
                let random = &mut self.random;
                let direction = [
                    random.range(-1.0, 1.0),
                    random.range(-1.0, 1.0),
                    random.range(-1.0, 1.0),
                ];
                nonzero_unit(direction).unwrap_or(direction)
            }
            None => [0.0; 3],
        };
        let speed = trailing_speed(glow.trailing_velocity);
        particle.initial_velocity = particle.initial_velocity.map(|axis| axis * speed);
        particle.initial_size = self.random.range(glow.size[0], glow.size[1]) / glow.dimension;
        particle.lifetime = (glow.lifetime * HALO1_TICK_RATE) as i32;
        let at = self.random.range(0.0, 1.0);
        particle.color = std::array::from_fn(|channel| {
            (glow.colors[1][channel] - glow.colors[0][channel]) * at + glow.colors[0][channel]
        });
        particle
    }
}

/// A trailing particle's speed per game tick, from the tag's
/// `velocity of trailing particles` in world units a second.
pub fn trailing_speed(per_second: f32) -> f32 {
    per_second * (1.0 / HALO1_TICK_RATE)
}

/// Move a trailing particle by its per-tick velocity over `ticks` game ticks.
/// The velocity is per tick (see `trailing_speed`), so it is multiplied by
/// ticks, not by the frame's seconds, which would leave it 30 times too slow.
pub fn trailing_step(position: [f32; 3], velocity: [f32; 3], ticks: i32) -> [f32; 3] {
    std::array::from_fn(|axis| position[axis] + velocity[axis] * ticks as f32)
}

/// `t` folded back into `0.0 .. total`, the way the loops this replaces did by
/// adding or subtracting `total` one step at a time.
///
/// `rem_euclid` is that in one step, and it is the only safe spelling here. The
/// velocity of a trailing particle is a typed number the user can make absurd, and
/// past about 2^24 an `f32` cannot represent `t + total` distinctly from `t`: the
/// loop's condition never became false and the UI thread hung mid-frame.
pub fn wrap(t: f32, total: f32) -> f32 {
    t.rem_euclid(total)
}

/// The same fold, measured from the far end, which is how a bounce turns back.
pub fn bounce(t: f32, total: f32) -> f32 {
    total - wrap(t, total)
}

#[cfg(test)]
mod tests {
    use crate::objects::widgets_halo1::glow::bounce;
    use crate::objects::widgets_halo1::glow::trailing_speed;
    use crate::objects::widgets_halo1::glow::trailing_step;
    use crate::objects::widgets_halo1::glow::wrap;
    use super::{CeGlowDefinition, Driven, GlowFlags, GlowParticle, GlowPool, MOST_GLOW_PARTICLES, RunningGlow, additive};
    use super::super::{CeWidgets, WidgetDefinition};
    use crate::objects::object_attachments::{Carried, CarriedSource, Scales};
    use crate::objects::object_definitions::AttachmentPolicy;
    use crate::objects::object_functions::names::FunctionName;
    use crate::objects::object_markers::{Follow, MarkerAt};
    use crate::objects::object_placement::ObjectIndex;
    use blam_tags::math::matrix_math::translation;
    use blam_tags_definitions::runtime::TagReference;
    use std::sync::Arc;

    /// A glow on one marker that makes no particle.
    fn bare_glow() -> WidgetDefinition {
        let still = Driven { source: None, value: 0.0, low: 0.0, high: 0.0 };
        WidgetDefinition::Glow(CeGlowDefinition {
            marker: String::new(), most_markers: 1, particle_count: 0, boundary: None, normal_distribution: None, trailing_distribution: None,
            flags: GlowFlags {
                modify_color_by_t: false, reverse: false, alternate: false, trailing_fade: false, trailing_shrink: false, trailing_slow: false,
            },
            rotation: still, translation: still, distance_source: None, distance: [0.0; 2], distance_multiplier: [0.0; 2],
            size_source: None, size: [0.0; 2], color_source: None, colors: [[1.0; 3]; 2], color_rate: 0.0, fading: 0.0, fade_width: 0.0, generation: 0.0,
            lifetime: 0.0, trailing_velocity: 0.0, trailing_t: [0.0; 2], dimension: 1.0, rect: [0.0; 4], registration: [0.0; 2], image_width: 1.0,
            image: 0, look: additive(TagReference::default(), false),
        })
    }

    fn worn(definition: &Arc<WidgetDefinition>, object: u32) -> Carried<WidgetDefinition> {
        Carried {
            definition: Arc::clone(definition),
            at: MarkerAt { object: ObjectIndex(object), marker: None, node: 0, local: translation([0.0; 3]), follow: Follow::Node },
            scales: Scales { primary: FunctionName::NONE, secondary: FunctionName::NONE },
            change_color: None,
            source: CarriedSource::Widget { index: 0 },
            policy: AttachmentPolicy::default(),
        }
    }

    /// The draw steps a glow (0x735B70): one of an object that no view draws
    /// stands still, and goes on from there.
    #[test]
    fn a_glow_nobody_draws_stands_still() {
        use crate::animations::clip_poses::ObjectClips;
        use crate::effects::effect_world::WorldStep;
        use crate::effects::effects::started::StartedEffects;
        use crate::effects::particles::collision_heap::ParticleHeap;
        use crate::effects::surroundings::GridSurroundings;
        use crate::game::world_clock::WorldClock;
        use crate::objects::object_placement::{LevelObjects, test_placed_object};
        use crate::objects::object_states::{ObjectMoment, ObjectStates};
        use crate::render::rasterizer_performance_throttles::LevelThrottles;
        use crate::render::render_view::{View, look_along, reversed_projection};
        use blam_tags::game::GameId;

        let tags = crate::tag_files::test_kits::documents(GameId::HaloCe, Vec::new()).tags();
        let objects = LevelObjects { game: GameId::HaloCe, objects: vec![test_placed_object(0, "", translation([10.0, 0.0, 0.0]))], ..LevelObjects::default() };
        let states = ObjectStates::new(Arc::new(objects), &ObjectClips::new(&tags));
        let mut world = CeWidgets::new(vec![worn(&Arc::new(bare_glow()), 0)]);
        let mut clock = WorldClock::for_game(GameId::HaloCe);
        let mut ticks_after = |forward: [f32; 3]| {
            let eyes = [View {
                forward,
                view: look_along([0.0; 3], forward, [0.0, 0.0, 1.0]),
                projection: reversed_projection(std::f32::consts::FRAC_PI_2, 1.0, 0.1, None),
                ..View::default()
            }];
            for _ in 0..3 {
                let step = clock.advance_ticks(1);
                world.step(&WorldStep {
                    states: &states, started: &StartedEffects::default(), around: &GridSurroundings { floor: -1.0e6 },
                    moment: ObjectMoment { time: clock.seconds(), dt: step.seconds() as f32, step, eyes: &eyes },
                    throttles: &LevelThrottles::default(), heap: &ParticleHeap::default(),
                });
            }
            world.parts.values().next().expect("its glow").glow.accumulated_ticks
        };
        let drawn = ticks_after([1.0, 0.0, 0.0]);
        assert!(drawn > 0);
        assert_eq!(ticks_after([-1.0, 0.0, 0.0]), drawn);
        assert_eq!(ticks_after([1.0, 0.0, 0.0]), drawn + 3);
    }

    #[test]
    fn glows_share_the_whole_pool_and_return_their_slots_on_removal() {
        let mut pool = GlowPool::default();
        let mut first = RunningGlow::new(0);
        let mut second = RunningGlow::new(1);
        for _ in 0..MOST_GLOW_PARTICLES / 2 {
            first.particles.extend(pool.insert(GlowParticle::default()));
            second.particles.extend(pool.insert(GlowParticle::default()));
        }
        assert!(pool.insert(GlowParticle::default()).is_none());
        first.release(&mut pool);
        assert_eq!(pool.free.len(), MOST_GLOW_PARTICLES / 2);
        assert_eq!(second.particles.len(), MOST_GLOW_PARTICLES / 2);
    }

    /// A trailing particle covers its tag's velocity in one second of ticks.
    #[test]
    fn a_trailing_particle_covers_its_velocity_in_a_second() {
        let moved = trailing_step([0.0; 3], [trailing_speed(6.0), 0.0, 0.0], 30);
        assert!((moved[0] - 6.0).abs() < 1e-4, "{moved:?}");
    }

    /// The fold has to agree with what the loops produced, and stay on the path.
    #[test]
    fn a_wrapped_parameter_lands_on_the_path() {
        for (t, total, expected) in [
            (0.3, 1.0, 0.3),
            (-0.5, 1.0, 0.5),
            (-1.6, 1.0, 0.4),
            (2.5, 1.0, 0.5),
            (-1.6, 0.5, 0.4),
        ] {
            let got = wrap(t, total);
            assert!((got - expected).abs() < 1e-5, "wrap({t}, {total}) = {got}");
            assert!(got >= 0.0 && got < total, "wrap({t}, {total}) = {got} left the range");
        }
    }

    /// A bounce folds and then measures from the far end, as the loop plus
    /// `t = total - t` did.
    #[test]
    fn a_bounced_parameter_turns_at_the_end() {
        for (t, total, expected) in [
            (-1.6, 1.0, 0.6),
            (-0.5, 1.0, 0.5),
            (1.6, 1.0, 0.4),
            (2.5, 1.0, 0.5),
        ] {
            let got = bounce(t, total);
            assert!((got - expected).abs() < 1e-5, "bounce({t}, {total}) = {got}");
            assert!(got >= 0.0 && got <= total, "bounce({t}, {total}) = {got} left the range");
        }
    }

    /// The case that hung: a velocity big enough that adding the path length to
    /// the parameter no longer changes it. Both answers must come back, in range,
    /// and in no time at all — before, the loop ran for as long as the process did.
    #[test]
    fn an_absurd_velocity_still_settles_on_the_path() {
        for t in [-1e30, 1e30, -3.4e38, 3.4e38] {
            let total = 1.0f32;
            let w = wrap(t, total);
            let b = bounce(t, total);
            assert!(w.is_finite() && b.is_finite(), "{t} did not settle");
            assert!((0.0..total).contains(&w), "wrap({t}) = {w}");
            assert!((0.0..=total).contains(&b), "bounce({t}) = {b}");
        }
    }

    /// With `BLAM_TEST_HCEEK`: a glow draws its first sequence's first sprite,
    /// as wide as the image it is cut from (`glow_new`, Halo CE MCC Sapien
    /// 0x735A30: sprites only, sequence 0's sprite 0 through 0x57C740, its
    /// `dimension` the sprite's share of that image's width, truncated).
    #[test]
    fn ce_glow_takes_the_first_sprite_and_its_pages_width() {
        use blam_tags::game::GameId;
        use crate::objects::widgets_halo1::WidgetDefinition;
        let Some(kit) = crate::tag_files::test_kits::kit(GameId::HaloCe) else { return };
        let tags = kit.tags();
        let glow = tags
            .runtime::<WidgetDefinition>((b"glw!", r"weapons\energy sword\c energy sword glow"), &())
            .unwrap();
        let WidgetDefinition::Glow(glow) = &*glow else { panic!("not a glow: {glow:?}") };
        // `rasterizer\glow sprite`: one sprite filling its 64-texel image.
        assert_eq!(glow.rect, [0.0, 1.0, 0.0, 1.0]);
        assert_eq!(glow.registration, [0.5, 0.515_625]);
        assert_eq!(glow.image, 0);
        assert_eq!(glow.image_width, 64.0);
        assert_eq!(glow.dimension, 64.0);
    }
}
