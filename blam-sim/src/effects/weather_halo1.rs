//! Halo CE's camera-bound weather population and sprite placement.

use std::sync::Arc;

use blam_tags::TagStruct;
use blam_tags::bitmap::BitmapHeader;
use blam_tags::game::GameId;
use blam_tags::math::real_math::dot;
use blam_tags::tag_files::tag_fields::TagFieldData;
use blam_tags_definitions::runtime::{TagReference, fold};

use crate::effects::surroundings::{GridSurroundings, WindUse};
use crate::math::random_math_halo1::CeRandom;
use crate::physics::point_physics::{Medium, PhysicsConstants, PointPhysicsDefinition};
use crate::structures::structure_cluster_palettes::{WeatherPolyhedron, weather_polyhedra_near};
use crate::tag_files::TagLoadError;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag};

/// `data_new("weather particles", 512, …)`, MCC 0x5313C0.
pub const WEATHER_PARTICLE_POOL: usize = 512;

/// One particle type of a `weather_particle_system`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WeatherParticleType {
    pub name: String,
    pub interpolate_in_hsv: bool,
    pub long_hue_path: bool,
    pub random_rotation: bool,
    /// `(fade-in start, fade-in end, fade-out start, fade-out end)`
    /// distances.
    pub fade_distance: [f32; 4],
    /// The same four heights.
    pub fade_height: [f32; 4],
    pub particle_count: (f32, f32),
    pub acceleration_magnitude: (f32, f32),
    /// `acceleration turning rate` (+212).
    pub acceleration_turning_rate: f32,
    /// `acceleration change rate` (+216).
    pub acceleration_change_rate: f32,
    pub point_physics: Option<Arc<PointPhysicsDefinition>>,
    pub particle_radius: (f32, f32),
    pub animation_rate: (f32, f32),
    pub rotation_rate: (f32, f32),
    /// `(a, r, g, b)`.
    pub color_lower: [f32; 4],
    pub color_upper: [f32; 4],
    pub sprite_bitmap: Option<TagReference>,
    /// 0 screen facing, 1 parallel to direction, 2 perpendicular.
    pub render_mode: u8,
    /// 0 from velocity, 1 from acceleration.
    pub render_direction_source: u8,
    pub sort_bias: bool,
    pub nonlinear_tint: bool,
    /// 0 alpha blend … 7 alpha-multiply add.
    pub blend_function: u8,
    /// 0 none, 1 fade when perpendicular, 2 fade when parallel.
    pub fade_mode: u8,
    /// Per sequence of the sprite bitmap, its sprite count, and whether its
    /// `first bitmap index` is −1 (never drawn).
    pub sequences: Vec<(usize, bool)>,
    /// Reciprocal of the largest sprite dimension, in pixels (CE 0x5A4E20).
    pub inverse_sprite_size: f32,
}

impl WeatherParticleType {
    /// The box width: `fade-out end distance`.
    pub fn box_width(&self) -> f32 {
        self.fade_distance[3]
    }

    fn postprocess_fades(&mut self) {
        // 0x5A4E20 raises each boundary to the preceding one; it never reorders them.
        let mut previous = 0.0;
        for boundary in &mut self.fade_distance {
            *boundary = boundary.max(previous);
            previous = *boundary;
        }
        if self.fade_distance[3] == 0.0 {
            self.fade_distance[3] = 1.0;
        }
        if self.fade_height == [0.0; 4] {
            self.fade_height = [f32::MIN, f32::MIN, f32::MAX, f32::MAX];
        }
    }
}

/// A `weather_particle_system` tag.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WeatherSystemDefinition {
    pub tag: TagReference,
    pub types: Vec<WeatherParticleType>,
}

fn option_index(name: Option<String>, options: &[&str]) -> u8 {
    name.map(|n| fold(&n)).and_then(|n| options.iter().position(|o| fold(o) == n)).unwrap_or(0) as u8
}

fn argb(s: &TagStruct<'_>, name: &str) -> [f32; 4] {
    match s.field(name).and_then(|f| f.value()) {
        Some(TagFieldData::RealArgbColor(c)) => [c.alpha, c.red, c.green, c.blue],
        _ => [0.0; 4],
    }
}

impl RuntimeTag for WeatherSystemDefinition {
    type Params = ();
    const LAYER: u8 = 34;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own_raw()?;
        let root = tag.root();
        let types = root.elements("particle types").iter().map(|t| {
            let flags: Vec<String> = t.read_flag_names("flags").unwrap_or_default().iter().map(|(_, n)| fold(n)).collect();
            let shader: Vec<String> = t.read_flag_names("shader flags").unwrap_or_default().iter().map(|(_, n)| fold(n)).collect();
            let real = |name: &str| t.read_real(name).unwrap_or(0.0);
            let bounds = |name: &str| {
                let b = t.read_real_bounds(name);
                (b.lower, b.upper)
            };
            let angles = t.read_angle_bounds("rotation rate");
            let physics = t.reference("physics").and_then(|r| cx.noted(cx.runtime::<PointPhysicsDefinition>(r, &())));
            // This call to point physics never casts for a collision (0x5FD2B0).
            let point_physics = physics.map(|physics| {
                if physics.collides_with_structure || physics.collides_with_objects || physics.collides_with_water_surface {
                    Arc::new(PointPhysicsDefinition {
                        collides_with_structure: false,
                        collides_with_objects: false,
                        collides_with_water_surface: false,
                        ..(*physics).clone()
                    })
                } else {
                    physics
                }
            });
            let bitmap = t.reference("sprite bitmap");
            let header = bitmap.and_then(|r| cx.noted(cx.runtime::<BitmapHeader>(r, &())));
            let mut kind = WeatherParticleType {
                name: t.read_string("name").unwrap_or_default(),
                interpolate_in_hsv: flags.contains(&fold("interpolate colors in hsv")),
                long_hue_path: flags.contains(&fold("... along long hue path")),
                random_rotation: flags.contains(&fold("random rotation")),
                fade_distance: [real("fade-in start distance"), real("fade-in end distance"), real("fade-out start distance"), real("fade-out end distance")],
                fade_height: [real("fade-in start height"), real("fade-in end height"), real("fade-out start height"), real("fade-out end height")],
                particle_count: bounds("particle count"),
                acceleration_magnitude: bounds("acceleration magnitude"),
                acceleration_turning_rate: real("acceleration turning rate"),
                acceleration_change_rate: real("acceleration change rate"),
                point_physics,
                particle_radius: bounds("particle radius"),
                animation_rate: bounds("animation rate"),
                rotation_rate: (angles.lower, angles.upper),
                color_lower: argb(t, "color lower bound"),
                color_upper: argb(t, "color upper bound"),
                sprite_bitmap: bitmap.map(|r| TagReference { group: Some(r.group), path: r.name.to_owned() }),
                render_mode: option_index(t.read_enum_name("render mode"), &["screen facing", "parallel to direction", "perpendicular to direction"]),
                render_direction_source: option_index(t.read_enum_name("render direction source"), &["from velocity", "from acceleration"]),
                sort_bias: shader.contains(&fold("sort bias")),
                nonlinear_tint: shader.contains(&fold("nonlinear tint")),
                blend_function: option_index(
                    t.read_enum_name("framebuffer blend function"),
                    &["alpha blend", "multiply", "double multiply", "add", "subtract", "component min", "component max", "alpha-multiply add"],
                ),
                fade_mode: option_index(t.read_enum_name("framebuffer fade mode"), &["none", "fade when perpendicular", "fade when parallel"]),
                sequences: Vec::new(),
                inverse_sprite_size: 1.0,
            };
            kind.postprocess_fades();
            if let Some(header) = header {
                kind.sequences = header.sequences.iter().map(|s| (s.sprites.len(), s.first_bitmap_index == -1)).collect();
                kind.inverse_sprite_size = inverse_sprite_size(&header);
            }
            kind
        }).collect();
        let tag = TagReference { group: Some(cx.key().group), path: cx.key().name.as_str().to_owned() };
        Ok(Self { tag, types })
    }

    fn heap_bytes(&self) -> usize {
        self.tag.path.capacity()
            + self.types.capacity() * size_of::<WeatherParticleType>()
            + self.types.iter().map(|kind| {
                kind.name.capacity()
                    + kind.sprite_bitmap.as_ref().map_or(0, |r| r.path.capacity())
                    + kind.sequences.capacity() * size_of::<(usize, bool)>()
            }).sum::<usize>()
    }

    fn same(&self, old: &Self) -> bool {
        self == old
    }
}

fn inverse_sprite_size(header: &BitmapHeader) -> f32 {
    let mut largest = 0.0f32;
    for sprite in header.sequences.iter().flat_map(|s| &s.sprites) {
        if let Some(image) = usize::try_from(sprite.bitmap_index).ok().and_then(|i| header.images.get(i)) {
            let [left, right, top, bottom] = sprite.rect();
            largest = largest.max((right - left) * f32::from(image.width)).max((bottom - top) * f32::from(image.height));
        }
    }
    if largest > 0.0 { largest.recip() } else { 1.0 }
}

/// One weather particle, its position local to its box.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeatherParticle {
    /// Each axis wraps into `[0, box width)`.
    pub position: [f32; 3],
    /// 0 when made (`weather_particle_system_new_particle`).
    pub velocity: [f32; 3],
    pub acceleration: [f32; 3],
    /// Its datum's index in the 512 pool: its spin's sign (even +, odd −)
    /// and its drift's seed.
    pub slot: u16,
    pub radius: f32,
    pub animation_rate: f32,
    pub rotation_rate: f32,
    pub rotation: f32,
    pub sequence: usize,
    pub sprite: f32,
    /// `(a, r, g, b)`.
    pub color: [f32; 4],
}

/// One type's particles.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WeatherTypePopulation {
    pub density: f32,
    pub box_width: f32,
    pub particles: Vec<WeatherParticle>,
    target: usize,
}

fn clamp01(v: f32) -> f32 {
    v.clamp(0.0, 1.0)
}

/// The height factor `hin × (1 − hout)` at camera height `z` (§D.1.4).
pub fn weather_height_factor(t: &WeatherParticleType, z: f32) -> f32 {
    let ramp = |a: f32, b: f32| if b != a { clamp01((z - a) / (b - a)) } else if z >= a { 1.0 } else { 0.0 };
    ramp(t.fade_height[0], t.fade_height[1]) * (1.0 - ramp(t.fade_height[2], t.fade_height[3]))
}

/// Draws made when a datum is allocated (MCC 0x52FEA0).
fn spawn(t: &WeatherParticleType, w: f32, slot: u16, rng: &mut CeRandom) -> WeatherParticle {
    let position = [rng.range(0.0, w), rng.range(0.0, w), rng.range(0.0, w)];
    let dir = rng.direction3d();
    let magnitude = rng.range(t.acceleration_magnitude.0, t.acceleration_magnitude.1);
    let radius = rng.range(t.particle_radius.0, t.particle_radius.1);
    let animation_rate = rng.range(t.animation_rate.0, t.animation_rate.1);
    let rotation_rate = rng.range(t.rotation_rate.0, t.rotation_rate.1);
    let rotation = if t.random_rotation { rng.range(0.0, std::f32::consts::TAU) } else { 0.0 };
    let sequence = rng.index(t.sequences.len());
    let sprites = t.sequences.get(sequence).map_or(0, |s| s.0);
    let sprite = rng.range(0.0, sprites as f32);
    let u = rng.range(0.0, 1.0);
    let lower = [t.color_lower[1], t.color_lower[2], t.color_lower[3]];
    // `datum_new` zeroes the particle's color: a hue of exactly 1 leaves it
    // black (tag_test 0x5304C2).
    let mut rgb = [0.0; 3];
    blam_tags::math::color_math::rgb_colors_interpolate_halo1(
        blam_tags::math::color_math::RgbInterpolation { hsv: t.interpolate_in_hsv, long_way: t.long_hue_path },
        lower,
        [t.color_upper[1], t.color_upper[2], t.color_upper[3]],
        u,
        &mut rgb,
    );
    let alpha = rng.range(t.color_lower[0], t.color_upper[0]);
    WeatherParticle {
        position,
        velocity: [0.0; 3],
        acceleration: dir.map(|c| c * magnitude),
        slot,
        radius,
        animation_rate,
        rotation_rate,
        rotation,
        sequence,
        sprite,
        color: [alpha, rgb[0], rgb[1], rgb[2]],
    }
}

/// Each view keeps one pool for its chosen weather system.
#[derive(Debug, Clone)]
pub struct WeatherSimulation {
    pub populations: Vec<WeatherTypePopulation>,
    definition: Arc<WeatherSystemDefinition>,
    rng: CeRandom,
}

impl WeatherSimulation {
    pub fn new(definition: Arc<WeatherSystemDefinition>, seed: u32) -> Self {
        let mut rng = CeRandom::seeded(seed);
        let populations = definition.types.iter().map(|kind| WeatherTypePopulation {
            density: rng.range(kind.particle_count.0, kind.particle_count.1),
            box_width: kind.box_width(),
            particles: Vec::new(),
            target: 0,
        }).collect();
        Self { populations, definition, rng }
    }

    /// The active palette row's frame (0x5FCF80). Resize from the camera even
    /// while paused; run a short frame at its actual duration and never make
    /// up more than a second of a stall.
    pub fn step(&mut self, camera: [f32; 3], elapsed: f32, medium: Medium, wind: &dyn Fn([f32; 3], WindUse) -> [f32; 3]) {
        self.resize(camera[2]);
        let elapsed = elapsed.clamp(0.0, 1.0);
        let steps = (elapsed * 30.0).ceil() as u32;
        if steps == 0 {
            return;
        }
        let dt = elapsed / steps as f32;
        for _ in 0..steps {
            for (kind, population) in self.definition.types.iter().zip(&mut self.populations) {
                weather_population_frame(kind, population, camera, medium, wind, &mut self.rng, dt);
            }
        }
    }

    fn resize(&mut self, eye_height: f32) {
        // Shrink first so a type can reuse slots another type no longer needs.
        let mut used = [false; WEATHER_PARTICLE_POOL];
        let mut remaining = WEATHER_PARTICLE_POOL;
        for (kind, population) in self.definition.types.iter().zip(&mut self.populations) {
            population.target = ((population.density * population.box_width.powi(3) * weather_height_factor(kind, eye_height)) as usize).min(remaining);
            remaining -= population.target;
            // Sapien removes the most recently inserted particles first.
            population.particles.truncate(population.target);
            for particle in &population.particles {
                used[usize::from(particle.slot)] = true;
            }
        }
        let mut free = used.iter().enumerate().filter_map(|(slot, &used)| (!used).then_some(slot as u16));
        for (kind, population) in self.definition.types.iter().zip(&mut self.populations) {
            for slot in free.by_ref().take(population.target - population.particles.len()) {
                population.particles.push(spawn(kind, population.box_width, slot, &mut self.rng));
            }
        }
    }
}
/// A particle placed in the world for one view.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeatherSprite {
    /// Index into the type's particles.
    pub particle: usize,
    pub position: [f32; 3],
    /// The depth fade, `(0, 1]`.
    pub fade: f32,
}

/// One type's particles placed around a camera (§D.1.7): box origin
/// `floor(camera / w) × w`, the box itself then its 26 neighbours (x outer,
/// z inner); each particle in the first box where it passes `side_planes`
/// (inside where `n·p − d < 0`; the frustum's four sides, or none) and the
/// far plane `w` ahead; drawn when its depth is past the fade-in start and
/// short of `min(w, fade-out end)`; not inside any of the first 8 polyhedra
/// within `radius + w` of the camera.
pub fn weather_sprites_for_view(
    t: &WeatherParticleType,
    population: &WeatherTypePopulation,
    camera: [f32; 3],
    forward: [f32; 3],
    side_planes: &[[f32; 4]],
    polyhedra: &[WeatherPolyhedron],
) -> Vec<WeatherSprite> {
    let w = population.box_width;
    if w <= 0.0 {
        return Vec::new();
    }
    let near = weather_polyhedra_near(polyhedra, GameId::HaloCe, camera, w);
    let origin = camera.map(|c| (c / w).floor() * w);
    let mut boxes = vec![origin];
    for i in [-1.0f32, 0.0, 1.0] {
        for j in [-1.0f32, 0.0, 1.0] {
            for k in [-1.0f32, 0.0, 1.0] {
                if (i, j, k) != (0.0, 0.0, 0.0) {
                    boxes.push([origin[0] + i * w, origin[1] + j * w, origin[2] + k * w]);
                }
            }
        }
    }
    let far_d = dot(forward, [camera[0] + forward[0] * w, camera[1] + forward[1] * w, camera[2] + forward[2] * w]);
    let inside = |p: [f32; 3]| dot(forward, p) - far_d < 0.0 && side_planes.iter().all(|q| q[0] * p[0] + q[1] * p[1] + q[2] * p[2] - q[3] < 0.0);
    let [fis, fie, fos, foe] = t.fade_distance;
    let far = w.min(foe);
    let ramp = |v: f32, a: f32, b: f32| if b != a { clamp01((v - a) / (b - a)) } else if v >= a { 1.0 } else { 0.0 };
    let mut out = Vec::new();
    for (index, particle) in population.particles.iter().enumerate() {
        if t.sequences.get(particle.sequence).is_some_and(|&(_, hidden)| hidden) {
            continue;
        }
        let Some(p) = boxes.iter().map(|b| [b[0] + particle.position[0], b[1] + particle.position[1], b[2] + particle.position[2]]).find(|&p| inside(p)) else {
            continue;
        };
        let depth = dot([p[0] - camera[0], p[1] - camera[1], p[2] - camera[2]], forward);
        if depth <= fis || depth >= far {
            continue;
        }
        let fade = ramp(depth, fis, fie) * (1.0 - ramp(depth, fos, far));
        if near.iter().filter_map(|&index| polyhedra.get(index as usize)).any(|h| h.contains(p)) {
            continue;
        }
        out.push(WeatherSprite { particle: index, position: p, fade });
    }
    out
}

/// One frame's sprite, spin and point physics (0x5FCF80 and 0x5FD2B0).
fn weather_population_frame(
    t: &WeatherParticleType,
    population: &mut WeatherTypePopulation,
    camera: [f32; 3],
    medium: Medium,
    wind: &dyn Fn([f32; 3], WindUse) -> [f32; 3],
    rng: &mut CeRandom,
    dt: f32,
) {
    let w = population.box_width;
    if w <= 0.0 {
        return;
    }
    let origin = camera.map(|c| (c / w).floor() * w);
    let constants = PhysicsConstants::of(GameId::HaloCe);
    let no_collision = GridSurroundings::default();
    for particle in &mut population.particles {
        // Sprite and spin.
        let sprites = t.sequences.get(particle.sequence).map_or(0, |s| s.0);
        if sprites > 0 {
            particle.sprite = (particle.sprite + particle.animation_rate * dt) % sprites as f32;
        }
        let sign = if particle.slot & 1 == 0 { 1.0 } else { -1.0 };
        particle.rotation += sign * particle.rotation_rate * dt;
        // The acceleration's walk (0x5FD2B0).
        let (lower, upper) = t.acceleration_magnitude;
        if lower != 0.0 || upper != 0.0 {
            let a = particle.acceleration;
            let mut m = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
            if m.abs() < 0.000_1 {
                m = 0.0;
            } else {
                particle.acceleration = a.map(|c| c / m);
            }
            let change = t.acceleration_change_rate;
            let walked = rng.range(-change, change) + m;
            let magnitude = if lower <= walked { upper.min(walked) } else { lower };
            let turn = t.acceleration_turning_rate;
            let u = rng.direction3d();
            particle.acceleration = std::array::from_fn(|k| (particle.acceleration[k] * (1.0 - turn) + u[k] * turn) * magnitude);
            for k in 0..3 {
                particle.velocity[k] += particle.acceleration[k] * dt;
            }
        }
        if let Some(physics) = &t.point_physics {
            let mut world = std::array::from_fn(|axis| origin[axis] + particle.position[axis]);
            // The selected palette supplies the flow in both media (0x5A59D0);
            // the camera's medium selects the buoyancy and friction.
            let current = wind(world, WindUse { simple: physics.simple_wind, damped: physics.damped_wind });
            physics.update(&mut world, &mut particle.velocity, particle.radius, medium, current, &no_collision, constants, dt);
            particle.position = std::array::from_fn(|axis| world[axis] - origin[axis]);
        }
        // 0x5FD674 looks up a direction using a local copy of the datum index.
        let drift = CeRandom::seeded(u32::from(particle.slot)).direction3d();
        for (position, drift) in particle.position.iter_mut().zip(drift) {
            *position = (*position + drift * 0.001).rem_euclid(w);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snow() -> WeatherParticleType {
        WeatherParticleType {
            fade_distance: [0.0, 1.0, 3.5, 4.5],
            fade_height: [-500.0, -499.0, 500.0, 600.0],
            particle_count: (4.0, 4.0),
            particle_radius: (0.2, 0.3),
            sequences: vec![(5, false)],
            animation_rate: (6.0, 6.0),
            ..WeatherParticleType::default()
        }
    }

    #[test]
    fn weather_fades_are_clamped_without_reordering() {
        let mut kind = WeatherParticleType { fade_distance: [-1.0, 3.0, 2.0, 1.0], ..WeatherParticleType::default() };
        kind.postprocess_fades();
        assert_eq!(kind.fade_distance, [0.0, 3.0, 3.0, 3.0]);
        assert_eq!(weather_height_factor(&kind, -10_000.0), 1.0);
        assert_eq!(weather_height_factor(&kind, 10_000.0), 1.0);
        let mut empty = WeatherParticleType::default();
        empty.postprocess_fades();
        assert_eq!(empty.box_width(), 1.0);
    }

    #[test]
    fn falling_snow_population_tracks_the_eye_even_at_a_paused_clock() {
        let definition = Arc::new(WeatherSystemDefinition { types: vec![snow()], ..WeatherSystemDefinition::default() });
        let mut sim = WeatherSimulation::new(definition, 1);
        let advance = |sim: &mut WeatherSimulation, eye| sim.step([0.0, 0.0, eye], 0.0, Medium::Air, &|_, _| [0.0; 3]);
        advance(&mut sim, 0.0);
        assert_eq!(sim.populations[0].particles.len(), 364);
        let first = sim.populations[0].particles[0];
        advance(&mut sim, 550.0);
        assert_eq!(sim.populations[0].particles.len(), 182);
        assert_eq!(sim.populations[0].particles[0], first);
        advance(&mut sim, 700.0);
        assert!(sim.populations[0].particles.is_empty());
        advance(&mut sim, 0.0);
        assert_eq!(sim.populations[0].particles.len(), 364);
    }

    #[test]
    fn a_short_drawn_frame_advances_and_a_long_seek_is_bounded() {
        let definition = Arc::new(WeatherSystemDefinition { types: vec![snow()], ..WeatherSystemDefinition::default() });
        let mut sim = WeatherSimulation::new(Arc::clone(&definition), 1);
        let wind = |_, _| [0.0; 3];
        sim.step([0.0; 3], 0.0, Medium::Air, &wind);
        let first = sim.populations[0].particles[0];
        sim.step([0.0; 3], 1.0 / 120.0, Medium::Air, &wind);
        let next = sim.populations[0].particles[0];
        let drift = CeRandom::seeded(u32::from(first.slot)).direction3d();
        assert_eq!(next.position, std::array::from_fn(|k| (first.position[k] + drift[k] * 0.001).rem_euclid(4.5)));
        assert!((next.sprite - (first.sprite + 0.05) % 5.0).abs() < 1e-5);
        let mut after_one_second = sim.clone();
        after_one_second.step([0.0; 3], 1.0, Medium::Air, &wind);
        sim.step([0.0; 3], 300.0, Medium::Air, &wind);
        assert_eq!(sim.populations, after_one_second.populations);
    }

    #[test]
    fn two_types_share_the_pool_and_can_reuse_slots() {
        let mut first = snow();
        first.particle_count = (8.0, 8.0);
        let mut second = first.clone();
        second.fade_height = [500.0, 501.0, 1_000.0, 1_001.0];
        let definition = Arc::new(WeatherSystemDefinition { types: vec![first, second], ..WeatherSystemDefinition::default() });
        let mut sim = WeatherSimulation::new(definition, 1);
        let wind = |_, _| [0.0; 3];
        sim.step([0.0; 3], 0.0, Medium::Air, &wind);
        assert_eq!(sim.populations[0].particles.len(), WEATHER_PARTICLE_POOL);
        assert!(sim.populations[1].particles.is_empty());
        sim.step([0.0, 0.0, 1_000.0], 0.0, Medium::Air, &wind);
        assert!(sim.populations[0].particles.is_empty());
        assert_eq!(sim.populations[1].particles.len(), WEATHER_PARTICLE_POOL);
        assert!(sim.populations[1].particles.iter().enumerate().all(|(i, p)| usize::from(p.slot) == i));
    }

    #[test]
    fn the_selected_palette_moves_particles_in_both_media() {
        let mut kind = snow();
        kind.point_physics = Some(Arc::new(PointPhysicsDefinition {
            mass_over_radius_cubed: 10.0,
            air_buoyancy: -1.0,
            water_buoyancy: 1.0,
            air_friction: 1_000.0,
            water_friction: 1_000.0,
            surface_friction: 0.0,
            elasticity: 0.0,
            no_gravity: false,
            collides_with_structure: false,
            collides_with_objects: false,
            collides_with_water_surface: false,
            simple_wind: true,
            damped_wind: true,
        }));
        let definition = Arc::new(WeatherSystemDefinition { types: vec![kind], ..WeatherSystemDefinition::default() });
        let mut air = WeatherSimulation::new(Arc::clone(&definition), 1);
        let mut water = WeatherSimulation::new(definition, 1);
        let wind = |_, use_: WindUse| {
            assert!(use_.simple && use_.damped);
            [0.0, 1.0, 0.0]
        };
        air.step([1.0; 3], 0.001, Medium::Air, &wind);
        water.step([1.0; 3], 0.001, Medium::Water, &wind);
        assert!(air.populations[0].particles.iter().all(|p| p.velocity[1] > 0.0 && p.velocity[2] < 0.0));
        assert!(water.populations[0].particles.iter().all(|p| p.velocity[1] > 0.0 && p.velocity[2] > 0.0));
    }

    #[test]
    fn ce_draw_has_distance_fade_and_respects_weather_polyhedra() {
        let definition = Arc::new(WeatherSystemDefinition { types: vec![snow()], ..WeatherSystemDefinition::default() });
        let mut sim = WeatherSimulation::new(Arc::clone(&definition), 3);
        let eye = [0.1; 3];
        sim.step(eye, 0.0, Medium::Air, &|_, _| [0.0; 3]);
        let draw = |polyhedra: &[WeatherPolyhedron]| weather_sprites_for_view(&definition.types[0], &sim.populations[0], eye, [1.0, 0.0, 0.0], &[], polyhedra);
        let visible = draw(&[]);
        assert!(!visible.is_empty());
        assert!(visible.iter().all(|sprite| (0.0..4.5).contains(&(sprite.position[0] - eye[0])) && sprite.fade > 0.0));
        let shelter = WeatherPolyhedron { center: [0.0; 3], radius: 10.0, planes: vec![[1.0, 0.0, 0.0, -1.0]] };
        assert!(draw(&[shelter]).is_empty());
    }
}

