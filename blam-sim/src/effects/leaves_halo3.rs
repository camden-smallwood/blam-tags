//! Halo 3's and ODST's leaf systems (the widget `leaf_system`): a few leaves
//! let go near a marker of an object, fall, flutter and tumble on the wind that
//! moves cloth. `leaf_system_update` (Sapien 0x1409DF910, 0x1409DE6E0) runs
//! once per rendered frame, `leaf_system_render_opaque` (0x1409DEFA0) draws
//! them lit by their object's light sample (0x140814A70).
//!
//! [`LeavesDefinition`] is the tag, [`LeavesWorld`] every system that runs, in
//! a level and in the preview of one object alike.

use std::collections::BTreeMap;
use std::sync::Arc;

use blam_tags::bitmap::BitmapHeader;
use blam_tags::math::real_math::{BoundingSphere, cross, dot, rotate_about, unit_or_unchanged};
use blam_tags::render_method::AlphaBlendMode;

use crate::effects::effect_world::{PartKey, PartLocation, RunningPart, WorldStep};
use crate::effects::particles::shader::{ParticleCorner, SpriteShader};
use crate::effects::surroundings::{Surroundings, WindUse};
use crate::game::game_clock::{SimClock, StepPolicy};
use crate::game::game_rules::MCC_TICK_RATE;
use crate::math::random_math::Random;
use crate::objects::object_attachments::Carried;
use crate::objects::object_placement::ObjectIndex;
use crate::objects::object_states::{ObjectLight, ObjectStates};
use crate::render_methods::render_method_forms::BitmapUse;
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag};
use crate::tag_files::{TagLoadError, Tags};

/// `k_maximum_leaves_per_system`.
const MOST_LEAVES: usize = 64;
/// `game_tick_rate()`.
const TICK_RATE: f32 = MCC_TICK_RATE;
/// `game_tick_length()`, the most of a frame `leaf_system_update` steps by.
const TICK: f32 = 1.0 / TICK_RATE;
/// The least of a frame it steps by.
const SHORTEST_STEP: f32 = 0.0001;
/// `leaf_system_update_physics`' constants.
const MOST_WIND: f32 = 0.0087;
const WIND_EXCLUSION: f32 = 150.0 * std::f32::consts::PI / 180.0;
const WIND_FRICTION: f32 = 5.0;
const PENDULUM_SLOWDOWN: f32 = 0.2;
/// `k_real_epsilon`, and `_valid_real_epsilon` for a turn worth making.
const EPSILON: f32 = 0.0001;
const SMALLEST_TURN: f32 = 0.001;
const TURNS_PER_SECOND: f32 = 0.003;
/// `C0_constant_scale`: from a light probe's first term to a color.
const PROBE_CONSTANT: f32 = 0.282_095;
/// `leaf_system_render_opaque`'s `width_to_depth_multiplier`.
const DEPTH_OF_WIDTH: f32 = 0.15;
/// The size of a leaf whose type gives no `geometry scale`.
const SMALL_LEAF: f32 = 0.02;
/// How long a new system runs before it shows, at most: leaves come slowly.
const MOST_SETTLE: f32 = 60.0;

const STOPS: [f32; 4] = [-1.0, -0.34, 0.32, 1.0];
/// `k_verts`: a rough disc in y and z.
const VERTICES: [[f32; 2]; 12] = [
    [STOPS[1], STOPS[0]],
    [STOPS[2], STOPS[0]],
    [STOPS[0], STOPS[1]],
    [STOPS[1], STOPS[1]],
    [STOPS[2], STOPS[1]],
    [STOPS[3], STOPS[1]],
    [STOPS[0], STOPS[2]],
    [STOPS[1], STOPS[2]],
    [STOPS[2], STOPS[2]],
    [STOPS[3], STOPS[2]],
    [STOPS[1], STOPS[3]],
    [STOPS[2], STOPS[3]],
];
/// `k_indices`.
const TRIANGLES: [[usize; 3]; 14] = [
    [0, 2, 3],
    [3, 1, 0],
    [3, 4, 1],
    [1, 4, 5],
    [2, 6, 3],
    [3, 6, 7],
    [7, 8, 3],
    [3, 8, 4],
    [4, 8, 5],
    [5, 8, 9],
    [6, 10, 7],
    [7, 10, 8],
    [8, 10, 11],
    [11, 9, 8],
];

fn turned_about(vector: [f32; 3], axis: [f32; 3], angle: f32) -> [f32; 3] {
    let (sin, cos) = angle.sin_cos();
    rotate_about(vector, axis, sin, cos)
}

/// `real_vector3d_exclude_from_pole_by_angle` in `leaf_system_update_physics`.
fn leaf_wind_direction(force: [f32; 3]) -> [f32; 3] {
    let toward = unit_or_unchanged(force);
    let angle = toward[2].clamp(-1.0, 1.0).acos();
    if angle >= WIND_EXCLUSION {
        return force;
    }
    let axis = unit_or_unchanged(cross([0.0, 0.0, 1.0], toward));
    let strength = dot(force, force).sqrt();
    unit_or_unchanged(turned_about(toward, axis, WIND_EXCLUSION - angle)).map(|component| component * strength)
}

/// `matrix3x3_to_quaternion`, normalized, as `c_short_quaternion` stores it.
/// A leaf's orientation lives only here between ticks, always a true rotation.
fn packed(axes: [[f32; 3]; 3]) -> [i16; 4] {
    let m: [f32; 9] = std::array::from_fn(|at| axes[at / 3][at % 3]);
    let trace = m[0] + m[4] + m[8];
    let mut q = [0.0; 4];
    if trace > 0.0 {
        q[3] = (trace + 1.0).sqrt() * 0.5;
        let by = 0.25 / q[3];
        q[0] = (m[5] - m[7]) * by;
        q[1] = (m[6] - m[2]) * by;
        q[2] = (m[1] - m[3]) * by;
    } else {
        let mut i = usize::from(m[4] > m[0]);
        if m[8] > m[i * 4] {
            i = 2;
        }
        let (j, k) = ((i + 1) % 3, (i + 2) % 3);
        let root = ((m[i * 4] - m[j * 4] - m[k * 4]) + 1.0).sqrt() * 0.5;
        let by = 0.25 / root;
        q[i] = root;
        q[3] = (m[3 * j + k] - m[3 * k + j]) * by;
        q[j] = (m[3 * j + i] + m[3 * i + j]) * by;
        q[k] = (m[3 * k + i] + m[3 * i + k]) * by;
    }
    if q[3] < 0.0 {
        q = q.map(|part| -part);
    }
    words_of(q)
}

fn words_of(q: [f32; 4]) -> [i16; 4] {
    let length = q.iter().map(|part| part * part).sum::<f32>().sqrt();
    q.map(|part| (part / length * 32767.0) as i16)
}

/// `c_short_quaternion::get_real_matrix4x3`: `quaternion_to_matrix3x3`'s axes.
fn unpacked(words: [i16; 4]) -> [[f32; 3]; 3] {
    let [x, y, z, w] = words.map(|word| f32::from(word) / 32767.0);
    let length = x * x + y * y + z * z + w * w;
    let scale = if length <= EPSILON { 0.0 } else { 2.0 / length };
    [
        [
            1.0 - (z * z + y * y) * scale,
            (x * y + w * z) * scale,
            (x * z - w * y) * scale,
        ],
        [
            (x * y - w * z) * scale,
            1.0 - (z * z + x * x) * scale,
            (y * z + w * x) * scale,
        ],
        [
            (x * z + w * y) * scale,
            (y * z - w * x) * scale,
            1.0 - (y * y + x * x) * scale,
        ],
    ]
}

/// `normals_interpolate`.
fn normals_between(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let angle = dot(a, b).clamp(-1.0, 1.0).acos();
    let (from, axis, by) = if t <= 0.5 {
        (a, cross(a, b), angle * t)
    } else {
        (b, cross(b, a), angle * (1.0 - t))
    };
    let axis = unit_or_unchanged(axis);
    if axis == [0.0; 3] {
        from
    } else {
        unit_or_unchanged(turned_about(from, axis, by))
    }
}

/// `matrix4x3_multiply(orientation, rotation)`, for a rotation about a world
/// axis: its turn is taken in the orientation's own terms, as the game's is.
fn multiplied(axes: [[f32; 3]; 3], axis: [f32; 3], angle: f32) -> [[f32; 3]; 3] {
    const BASIS: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    BASIS.map(|column| {
        let turned = turned_about(column, axis, angle);
        std::array::from_fn(|at| (0..3).map(|row| axes[row][at] * turned[row]).sum())
    })
}

/// One of a system's `leaf types`.
#[derive(Debug, Clone)]
pub struct LeafType {
    pub frequency: f32,
    pub mass: f32,
    pub scale: [f32; 2],
    pub flitteriness: f32,
    pub swing: f32,
    pub flutter_scale: f32,
    pub flutter_speed: f32,
    pub flutter_phase: f32,
    pub tumble: f32,
    pub rotation: f32,
    pub starting_velocity: f32,
    /// `air friction XY and Z`.
    pub friction: [f32; 2],
    /// `left`, `right`, `top` and `bottom` of its sprite.
    pub bounds: [f32; 4],
    /// Which of [`LeavesDefinition::looks`] its sprite is cut from.
    pub image: usize,
}

/// A `leaf_system` tag.
#[derive(Debug)]
pub struct LeavesDefinition {
    /// Seconds between two leaves, at least and at most.
    pub emission_rate: [f32; 2],
    pub lifetime: f32,
    /// `wind min/max`; both 0 bound nothing.
    pub wind_range: [f32; 2],
    pub wind_scale: f32,
    pub time_scale: f32,
    /// `emissions sphere radius`.
    pub sphere: f32,
    /// `movement cylinder radius`: a box, in fact, as far to every side.
    pub cylinder: f32,
    pub types: Vec<LeafType>,
    /// One look per distinct image the types' sprites are cut from:
    /// `leaf_system_render_opaque` rebinds sampler 0 to the leaf type's own
    /// sprite image whenever the type changes (Ares
    /// `objects/widgets/leaf_system.cpp` 446-497). `None` where the plate has no
    /// such image: its leaves draw nothing.
    pub looks: Vec<Option<Arc<SpriteShader>>>,
}

impl RuntimeTag for LeavesDefinition {
    type Params = ();
    /// Above the bitmap header it asks for and below what hangs it on objects.
    const LAYER: u8 = 34;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let root = tag.root();
        let plate = root.reference("bitmap sprite plate");
        let (key, header) = match plate {
            Some(plate) => (Some(Tags::key(cx, plate)?), Some(cx.runtime::<BitmapHeader>(plate, &())?)),
            None => (None, None),
        };
        // `bitmap sprite index` counts in the plate's first sequence.
        let sprites = header.as_deref().and_then(|header| header.sequences.first()).map_or(&[][..], |sequence| &sequence.sprites[..]);
        // The distinct images the types' sprites are on, in first-use order.
        let mut images: Vec<u16> = Vec::new();
        let types = root.elements("leaf types").into_iter().map(|leaf| {
            // An index outside the sequence draws the first image whole.
            let sprite = usize::try_from(leaf.int("bitmap sprite index")).ok().and_then(|index| sprites.get(index));
            let (number, bounds) = sprite.map_or((0, [0.0, 1.0, 0.0, 1.0]), |sprite| (sprite.bitmap_index.max(0) as u16, sprite.rect()));
            let image = images.iter().position(|&known| known == number).unwrap_or_else(|| {
                images.push(number);
                images.len() - 1
            });
            LeafType {
                frequency: leaf.real("frequency"),
                mass: leaf.real("mass"),
                scale: leaf.bounds("geometry scale"),
                flitteriness: leaf.real("flitteriness"),
                swing: leaf.real("flitteriness swing arm length"),
                flutter_scale: leaf.real("flitteriness scale"),
                flutter_speed: leaf.real("flitteriness speed"),
                flutter_phase: leaf.real("flitteriness leaves phase"),
                tumble: leaf.real("tumble scale"),
                rotation: leaf.real("rotation scale"),
                starting_velocity: leaf.real("starting velocity"),
                friction: leaf.bounds("air friction XY and Z"),
                bounds,
                image,
            }
        });
        let types: Vec<LeafType> = types.collect();
        let looks = images.iter().map(|&number| {
            let there = header.as_deref().is_some_and(|header| usize::from(number) < header.images.len());
            let plate = key.as_ref().filter(|_| there)?;
            let mut look = SpriteShader::alpha_tested(AlphaBlendMode::AlphaBlend, BitmapUse::Tag(plate.clone()));
            for map in look.maps.iter_mut().flatten() {
                map.image = u32::from(number);
            }
            Some(Arc::new(look))
        });
        Ok(Self {
            emission_rate: root.bounds("emission rate"),
            lifetime: root.real("lifetime"),
            wind_range: root.bounds("wind min/max"),
            wind_scale: root.real("wind scale"),
            time_scale: root.real("time scale"),
            sphere: root.real("emissions sphere radius"),
            cylinder: root.real("movement cylinder radius"),
            types,
            looks: looks.collect(),
        })
    }

    fn heap_bytes(&self) -> usize {
        self.types.capacity() * size_of::<LeafType>()
            + self.looks.capacity() * size_of::<Option<Arc<SpriteShader>>>()
            + self.looks.iter().flatten().count() * size_of::<SpriteShader>()
    }
}

impl LeavesDefinition {
    /// How far a corner of the largest leaf is from its place, at most.
    fn largest_leaf(&self) -> f32 {
        let (y, z) = (STOPS[3], STOPS[1]);
        let corner = (y * y + z * z + DEPTH_OF_WIDTH * DEPTH_OF_WIDTH).sqrt();
        self.types.iter().map(|leaf| leaf.scale[0].max(leaf.scale[1])).fold(SMALL_LEAF, f32::max) * corner
    }
}

/// `movement_bounding_box`: the box the leaves of a system stay in, which goes
/// where their marker goes. A leaf's place is three words of it.
#[derive(Debug, Clone, Copy)]
struct LeafBox {
    middle: [f32; 3],
    half: f32,
}

impl LeafBox {
    /// `c_word_quantized_position::set_real_point3d`.
    fn word_position(&self, place: [f32; 3]) -> [u16; 3] {
        let span = self.half * 2.0;
        std::array::from_fn(|axis| {
            let low = self.middle[axis] - self.half;
            if span > 0.0 { (((place[axis] - low) / span).clamp(0.0, 1.0) * 65535.0) as u16 } else { 0 }
        })
    }

    /// `c_word_quantized_position::get_real_point3d`.
    fn place_of(&self, words: [u16; 3]) -> [f32; 3] {
        let span = self.half * 2.0;
        std::array::from_fn(|axis| {
            let low = self.middle[axis] - self.half;
            if span > 0.0 { f32::from(words[axis]) / 65535.0 * span + low } else { low }
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct Leaf {
    /// Words of the [`LeafBox`].
    position: [u16; 3],
    orientation: [i16; 4],
    /// Index in [`LeavesDefinition::types`].
    kind: usize,
    normal: [f32; 3],
    pendulum: [f32; 3],
    velocity: [f32; 3],
    age: f32,
    rotation: u16,
}

/// The leaves of one system.
#[derive(Debug, Clone)]
struct RunningLeaves {
    leaves: [Option<Leaf>; MOST_LEAVES],
    /// Seconds to the next leaf.
    next_emission: f32,
    alive: f32,
    random: Random,
}

impl RunningLeaves {
    fn new(random: Random) -> Self {
        Self { leaves: [None; MOST_LEAVES], next_emission: 0.0, alive: 0.0, random }
    }

    /// One rendered frame of `frame` seconds.
    fn step(&mut self, system: &LeavesDefinition, at: &LeafBox, wind: [f32; 3], frame: f32) {
        let dt = frame.clamp(SHORTEST_STEP, TICK);
        self.emit(system, at, dt);
        self.update(system, at, wind, dt);
        self.clean_up(system, dt);
    }

    /// `leaf_system_emit`.
    fn emit(&mut self, system: &LeavesDefinition, at: &LeafBox, dt: f32) {
        self.next_emission -= dt;
        let total: f32 = system.types.iter().map(|kind| kind.frequency).sum();
        if self.next_emission > 0.0 || total <= 0.0 {
            return;
        }
        let Some(slot) = self.leaves.iter().position(Option::is_none) else {
            return;
        };
        let offset = self.random.direction();
        let reach = system.sphere * self.random.unit();
        let place = std::array::from_fn(|axis| at.middle[axis] + offset[axis] * reach);
        let normal = self.random.direction();
        let pendulum = unit_or_unchanged(cross(normal, [0.0, 0.0, 1.0]));
        let mut pick = self.random.unit() * total;
        let mut kind = 0;
        for (index, leaf) in system.types.iter().enumerate() {
            if pick < leaf.frequency {
                kind = index;
                break;
            }
            pick -= leaf.frequency;
        }
        let leaf_type = &system.types[kind];
        let mut velocity = self.random.direction();
        velocity[2] -= leaf_type.mass.max(0.0);
        velocity[2] = -velocity[2].abs();
        let velocity = unit_or_unchanged(velocity).map(|axis| axis * leaf_type.starting_velocity);
        self.leaves[slot] = Some(Leaf {
            position: at.word_position(place),
            orientation: [0, 0, 0, i16::MAX],
            kind,
            normal,
            pendulum,
            velocity,
            age: 0.0,
            rotation: 0,
        });
        let [low, high] = system.emission_rate;
        self.next_emission = self.random.range(low, high);
    }

    /// `leaf_system_update_physics`.
    fn update(&mut self, system: &LeavesDefinition, at: &LeafBox, wind: [f32; 3], frame: f32) {
        let dt = frame * system.time_scale * frame * TICK_RATE;
        self.alive += dt;
        if dt <= 0.0 {
            return;
        }
        let strength = dot(wind, wind).sqrt() * system.wind_scale;
        let mut force = unit_or_unchanged(wind);
        force[2] = -force[2].abs();
        let direction = force;
        let [low, high] = system.wind_range;
        let strength = if low != 0.0 || high != 0.0 {
            strength.max(low).min(high)
        } else {
            strength
        };
        let force = force.map(|axis| axis * dt * strength * 30.0);
        let force = leaf_wind_direction(force);
        let share = (strength / (system.wind_scale * MOST_WIND).max(EPSILON)).clamp(0.0, 1.0);
        let alive = self.alive;
        for (index, slot) in self.leaves.iter_mut().enumerate() {
            let Some(leaf) = slot else {
                continue;
            };
            let kind = &system.types[leaf.kind];
            let mut axes = unpacked(leaf.orientation);
            let place = at.place_of(leaf.position);
            let facing = unit_or_unchanged(leaf.velocity);
            // `velocity_scale` is still last tick's when the tumble reads it.
            let speed = dot(leaf.velocity, leaf.velocity).sqrt();
            leaf.normal = normals_between(leaf.normal, direction, dt);
            let [flat, fall] = kind.friction;
            for axis in 0..2 {
                leaf.velocity[axis] =
                    WIND_FRICTION * force[axis] * flat / dt + (1.0 - flat) * leaf.velocity[axis];
            }
            leaf.velocity[2] =
                WIND_FRICTION * force[2] * fall / dt + (1.0 - fall) * leaf.velocity[2];
            let flutter = (alive + index as f32 * kind.flutter_phase) * kind.flutter_speed;
            let age_in = (leaf.age / 2.0).clamp(0.0, 1.0);
            let mut pendulum = flutter.sin()
                * (kind.flutter_scale * 10.0)
                * ((1.0 - share) * kind.flitteriness)
                * dt
                * age_in;
            let tumbling = ((share - 0.01).clamp(0.0, 0.99) / 0.99).max(0.02);
            let tumble = 5.0 * kind.tumble * tumbling * dt * speed.clamp(0.0, 1.0);
            let mut drift = [0.0; 3];
            if pendulum.abs() > SMALLEST_TURN {
                let swing_axis = leaf.pendulum;
                if (dot(swing_axis, leaf.normal) - 1.0).abs() < EPSILON {
                    let left = [0.0, 1.0, 0.0];
                    let at_left = (dot(swing_axis, left) - 1.0).abs() < EPSILON;
                    leaf.pendulum = if at_left { [1.0, 0.0, 0.0] } else { left };
                }
                let upward = leaf.normal[2] >= 0.0;
                let mut arm = leaf.normal;
                arm[2] = arm[2].abs();
                arm = arm.map(|axis| axis * kind.swing);
                if arm[2] < PENDULUM_SLOWDOWN {
                    let slowed = arm[2] / PENDULUM_SLOWDOWN;
                    pendulum *= slowed * slowed;
                }
                let pivot: [f32; 3] = std::array::from_fn(|axis| place[axis] + arm[axis]);
                let mut swung = turned_about(arm, swing_axis, pendulum);
                if (swung[2] - 1.0).abs() < EPSILON {
                    swung = turned_about(swung, swing_axis, pendulum);
                }
                let hung: [f32; 3] = std::array::from_fn(|axis| pivot[axis] - swung[axis]);
                drift = std::array::from_fn(|axis| hung[axis] - place[axis]);
                let mut normal =
                    unit_or_unchanged(std::array::from_fn(|axis| pivot[axis] - hung[axis]));
                normal[2] *= if upward { 1.0 } else { -1.0 };
                leaf.normal = normal;
                let desired = normals_between(axes[0], normal, (1.0 - share) * dt);
                let axis = unit_or_unchanged(cross(axes[0], desired));
                if axis != [0.0; 3] {
                    let angle = dot(axes[0], desired).clamp(-1.0, 1.0).acos();
                    axes = multiplied(axes, axis, angle);
                }
            }
            if tumble > 0.0 {
                let across = unit_or_unchanged(cross([0.0, 0.0, 1.0], facing));
                let across = if across == [0.0; 3] {
                    [0.0, 1.0, 0.0]
                } else {
                    across
                };
                axes = multiplied(axes, across, tumble);
            }
            if kind.rotation > 0.0 {
                let step = dt * share * TURNS_PER_SECOND * f32::from(u16::MAX) * kind.rotation;
                leaf.rotation = leaf.rotation.wrapping_add(step as u16);
                let turn = f32::from(leaf.rotation) / f32::from(u16::MAX) * std::f32::consts::TAU;
                axes[1] = turned_about(axes[1], axes[0], turn);
                axes[2] = turned_about(axes[2], axes[0], turn);
            }
            leaf.orientation = packed(axes);
            leaf.velocity[2] -= kind.mass;
            for axis in 0..3 {
                leaf.velocity[axis] += force[axis];
            }
            let moved =
                std::array::from_fn(|axis| place[axis] + leaf.velocity[axis] * dt + drift[axis]);
            leaf.position = at.word_position(moved);
        }
    }

    /// `leaf_system_cleanup`.
    fn clean_up(&mut self, system: &LeavesDefinition, dt: f32) {
        for slot in &mut self.leaves {
            if let Some(leaf) = slot {
                leaf.age += dt;
                if leaf.age >= system.lifetime {
                    *slot = None;
                }
            }
        }
    }
}

/// One system on its object.
struct LeafRun {
    carried: Carried<LeavesDefinition>,
    seed: Random,
    at: LeafBox,
    /// `None` until the next step makes them, which settles them first.
    leaves: Option<RunningLeaves>,
}

/// All running leaf systems of a world.
#[derive(Default)]
pub struct LeavesWorld {
    runs: BTreeMap<PartKey, LeafRun>,
    clock: SimClock,
    /// The objects as of the last step, while anything runs: what the leaves
    /// are lit by.
    states: Option<ObjectStates>,
}

impl LeavesWorld {
    /// With the systems the objects carry.
    pub(crate) fn new(carried: Vec<Carried<LeavesDefinition>>) -> Self {
        let mut world = Self::default();
        world.hang(carried);
        world
    }

    /// The systems on `family` end, and those it carries now start.
    pub(crate) fn replace(&mut self, family: &[ObjectIndex], carried: Vec<Carried<LeavesDefinition>>) {
        self.runs.retain(|_, run| !family.contains(&run.carried.at.object));
        self.hang(carried);
    }

    fn hang(&mut self, carried: Vec<Carried<LeavesDefinition>>) {
        let mut slots: BTreeMap<ObjectIndex, u32> = BTreeMap::new();
        for leaves in carried {
            let object = leaves.at.object;
            let slot = slots.entry(object).or_default();
            let key = PartKey { run: object.0, slot: *slot };
            *slot += 1;
            // From its object and its number there: an edit of one object
            // changes no other's leaves.
            let seed = Random::seeded(&[key.run, key.slot]);
            let at = LeafBox { middle: [0.0; 3], half: leaves.definition.cylinder };
            self.runs.insert(key, LeafRun { carried: leaves, seed, at, leaves: None });
        }
    }

    pub(crate) fn step(&mut self, cx: &WorldStep<'_>) {
        let time = cx.moment.time;
        if !time.is_finite() {
            return;
        }
        if self.clock.last().is_some_and(|last| time < last) {
            for run in self.runs.values_mut() {
                run.leaves = None;
            }
        }
        for run in self.runs.values_mut() {
            let frame = cx.states.marker(&run.carried.at);
            run.at.middle = [frame[9], frame[10], frame[11]];
        }
        let runs = &mut self.runs;
        self.clock.advance(time, 0, &StepPolicy::PerFrame, 0.0, &mut || {}, &mut |time, dt| {
            for LeafRun { carried, at, leaves, .. } in runs.values_mut() {
                if let Some(leaves) = leaves {
                    let wind = cx.around.wind(at.middle, time, WindUse::default());
                    leaves.step(&carried.definition, at, wind, dt);
                }
            }
        });
        self.settle(cx.around, time);
        self.states = (!self.runs.is_empty()).then(|| cx.states.clone());
    }

    /// Runs what is new until its first leaves have come down: they come
    /// slowly, and a view does not open on an empty sky. Use the current
    /// wind without advancing the level's clock.
    fn settle(&mut self, around: &dyn Surroundings, time: f64) {
        for run in self.runs.values_mut().filter(|run| run.leaves.is_none()) {
            let definition = &run.carried.definition;
            let seconds = definition.lifetime.min(MOST_SETTLE);
            let wind = around.wind(run.at.middle, time, WindUse::default());
            let mut leaves = RunningLeaves::new(run.seed);
            for _ in 0..(seconds * TICK_RATE) as u32 {
                leaves.step(definition, &run.at, wind, TICK);
            }
            run.leaves = Some(leaves);
        }
    }

    /// Whether a view that stands still shows anything of them that changes.
    pub fn moves(&self) -> bool {
        self.parts().next().is_some()
    }

    /// The systems of every object that is shown, by key.
    pub fn parts(&self) -> impl Iterator<Item = RunningPart<'_, LeavesDefinition>> {
        self.states.iter().flat_map(move |states| {
            self.runs.iter().filter_map(move |(key, run)| {
                let row = states.row(run.carried.at.object);
                let definition = &run.carried.definition;
                row.shown.then(|| RunningPart {
                    key: *key,
                    definition,
                    now: states.now(&run.carried),
                    location: PartLocation::known(row.cluster),
                    bounds: BoundingSphere { center: run.at.middle, radius: run.at.half * 3f32.sqrt() + definition.largest_leaf() },
                    through_walls: false,
                })
            })
        })
    }

    /// The triangles of part `key`'s leaves whose sprite is on the image of
    /// `look` (an index in [`LeavesDefinition::looks`]), put after what `out`
    /// holds. Their color is the object's light as it falls: whoever draws them
    /// exposes it for the view, as an alpha-blended particle's.
    pub fn vertices(&self, key: PartKey, look: usize, out: &mut Vec<ParticleCorner>) {
        let Some((run, states)) = self.runs.get(&key).zip(self.states.as_ref()) else { return };
        let Some(leaves) = &run.leaves else { return };
        let light = match &states.row(run.carried.at.object).light {
            ObjectLight::Halo3(light) => light.constants[0],
            // Only Halo 3 and ODST have leaves; without a sample they are dark.
            ObjectLight::None | ObjectLight::Halo1(_) | ObjectLight::Halo2(_) | ObjectLight::Reach(_) | ObjectLight::Halo4(_) => [0.0; 4],
        };
        leaves.vertices(&run.carried.definition, &run.at, light, look, out);
    }
}

impl RunningLeaves {
    /// `leaf_system_render_opaque`'s triangles; `light`: the first term of the
    /// light sample.
    fn vertices(&self, system: &LeavesDefinition, at: &LeafBox, light: [f32; 4], look: usize, out: &mut Vec<ParticleCorner>) {
        let [red, green, blue] = [0, 1, 2].map(|channel| light[channel] * PROBE_CONSTANT);
        for (index, leaf) in self.leaves.iter().enumerate() {
            let Some(leaf) = leaf else {
                continue;
            };
            let kind = &system.types[leaf.kind];
            if kind.image != look {
                continue;
            }
            let axes = unpacked(leaf.orientation);
            let place = at.place_of(leaf.position);
            // A leaf's shape is its slot's, the same in every frame.
            let mut random = Random((index as u32).wrapping_mul(2_362_187));
            let [low, high] = kind.scale;
            let size = if low != 0.0 && high != 0.0 { random.range(low, high) } else { SMALL_LEAF };
            // An array, mapped in order: one draw for each corner of the disc.
            let places: [[f32; 3]; VERTICES.len()] = VERTICES.map(|[y, z]| {
                let depth = random.range(-1.0, 1.0) * size * DEPTH_OF_WIDTH;
                std::array::from_fn(|axis| place[axis] + axes[0][axis] * depth + axes[1][axis] * y * size + axes[2][axis] * z * size)
            });
            let [left, right, top, bottom] = kind.bounds;
            for corner in TRIANGLES.iter().flatten() {
                let [y, z] = VERTICES[*corner];
                let uv = [(right - left) * (y + 1.0) * 0.5 + left, (bottom - top) * (z + 1.0) * 0.5 + top];
                out.push(ParticleCorner {
                    place: places[*corner],
                    sprite: uv,
                    next_sprite: uv,
                    billboard: uv,
                    color: [red, green, blue, 1.0],
                    normal: axes[0],
                    ..ParticleCorner::default()
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn system() -> LeavesDefinition {
        LeavesDefinition {
            emission_rate: [0.1, 0.1],
            lifetime: 4.0,
            wind_range: [0.0, 0.0],
            wind_scale: 0.75,
            time_scale: 1.0,
            sphere: 1.0,
            cylinder: 20.0,
            types: vec![LeafType {
                frequency: 1.0,
                mass: 0.22,
                scale: [0.03, 0.04],
                flitteriness: 1.0,
                swing: 0.4,
                flutter_scale: 1.0,
                flutter_speed: 0.3,
                flutter_phase: 30.0,
                tumble: 1.5,
                rotation: 1.0,
                starting_velocity: 0.1,
                friction: [0.2, 0.0],
                bounds: [0.0, 1.0, 0.0, 1.0],
                image: 0,
            }],
            looks: vec![Some(Arc::new(SpriteShader::blank()))],
        }
    }

    fn box_of(system: &LeavesDefinition) -> LeafBox {
        LeafBox { middle: [0.0, 0.0, 10.0], half: system.cylinder }
    }

    fn fresh() -> RunningLeaves {
        RunningLeaves::new(Random(1))
    }

    /// The leaves of `system` after as long as it settles.
    fn run(system: &LeavesDefinition) -> RunningLeaves {
        let mut running = fresh();
        for _ in 0..(system.lifetime * TICK_RATE) as u32 {
            running.step(system, &box_of(system), [0.002, 0.001, 0.001], TICK);
        }
        running
    }

    #[test]
    fn leaves_let_go_near_their_point_and_fall() {
        let system = system();
        let running = run(&system);
        let leaves: Vec<_> = running.leaves.iter().flatten().collect();
        assert!(!leaves.is_empty());
        assert!(leaves.iter().any(|leaf| box_of(&system).place_of(leaf.position)[2] < 10.0), "they have been falling a while");
    }

    #[test]
    fn a_leaf_goes_when_its_lifetime_is_up() {
        let mut system = system();
        system.emission_rate = [1000.0, 1000.0];
        let at = box_of(&system);
        let mut running = fresh();
        running.emit(&system, &at, TICK);
        assert_eq!(running.leaves.iter().flatten().count(), 1);
        running.emit(&system, &at, TICK);
        assert_eq!(running.leaves.iter().flatten().count(), 1, "the next waits its turn");
        running.clean_up(&system, 3.9);
        assert_eq!(running.leaves.iter().flatten().count(), 1);
        running.clean_up(&system, 0.2);
        assert_eq!(running.leaves.iter().flatten().count(), 0);
    }

    /// Any word lands inside the box, so being inside proves nothing: what
    /// shows the physics ran is a leaf come down to its floor.
    #[test]
    fn leaves_fall_to_the_floor_of_a_small_box() {
        let mut system = system();
        system.cylinder = 0.5;
        let running = run(&system);
        assert!(running.leaves.iter().flatten().any(|leaf| leaf.position[2] == 0), "no leaf reached the floor");
    }

    fn fall_after(friction: f32, ticks: usize) -> f32 {
        let mut system = system();
        system.cylinder = f32::MAX / 2.0;
        system.types[0].friction[1] = friction;
        let at = box_of(&system);
        let mut running = fresh();
        running.emit(&system, &at, TICK);
        (0..ticks).for_each(|_| running.update(&system, &at, [0.0; 3], TICK));
        running.leaves[0].map_or(0.0, |leaf| leaf.velocity[2])
    }

    #[test]
    fn only_z_friction_gives_a_leaf_a_terminal_speed() {
        // Both shipped systems have none, so theirs keep gaining to the box's floor.
        assert!(fall_after(0.0, 300) < 2.0 * fall_after(0.0, 150) * 0.99);
        assert!((fall_after(0.5, 300) - fall_after(0.5, 150)).abs() < 1e-3);
    }

    /// The box goes with the marker and takes its leaves along.
    #[test]
    fn leaves_move_with_their_marker() {
        let system = system();
        let running = run(&system);
        let there = LeafBox { middle: [5.0, 0.0, 10.0], ..box_of(&system) };
        for leaf in running.leaves.iter().flatten() {
            let (from, to) = (box_of(&system).place_of(leaf.position), there.place_of(leaf.position));
            assert!((to[0] - from[0] - 5.0).abs() < 1e-3 && (to[2] - from[2]).abs() < 1e-3);
        }
    }

    #[test]
    fn a_leaf_stays_a_rotation_for_its_whole_life() {
        let mut system = system();
        system.emission_rate = [1.0, 2.0];
        system.lifetime = 35.0;
        system.sphere = 3.0;
        let at = box_of(&system);
        let mut running = fresh();
        for tick in 0..2400 {
            running.step(&system, &at, [0.002, 0.001, 0.001], TICK);
            for leaf in running.leaves.iter().flatten() {
                let axes = unpacked(leaf.orientation);
                for axis in axes {
                    assert!((dot(axis, axis) - 1.0).abs() < 1e-3, "tick {tick}: {axes:?}");
                }
                assert!(dot(axes[0], axes[1]).abs() < 1e-3, "tick {tick}: {axes:?}");
            }
        }
    }

    #[test]
    fn a_rotation_survives_its_quaternion_on_every_branch() {
        let turns = [
            ([0.0, 0.0, 1.0], 0.0),
            ([0.0, 0.0, 1.0], 1.0),
            ([1.0, 0.0, 0.0], 3.0),
            ([0.0, 1.0, 0.0], 3.0),
            ([0.0, 0.0, 1.0], 3.0),
            (unit_or_unchanged([1.0, 2.0, 3.0]), 2.5),
        ];
        for (axis, angle) in turns {
            let axes = multiplied([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], axis, angle);
            let back = unpacked(packed(axes));
            for (got, want) in back.iter().flatten().zip(axes.iter().flatten()) {
                assert!((got - want).abs() < 1e-3, "{axis:?} {angle}: {back:?} {axes:?}");
            }
        }
    }

    #[test]
    fn a_skewed_matrix_comes_back_a_rotation() {
        let back = unpacked(packed([[1.0, 0.02, 0.0], [0.0, 1.0, 0.03], [0.01, 0.0, 1.0]]));
        assert!((dot(back[0], back[0]) - 1.0).abs() < 1e-3);
        assert!(dot(back[0], back[1]).abs() < 1e-3);
    }

    #[test]
    fn a_position_is_held_to_the_box_and_truncates_to_a_word() {
        let at = box_of(&system());
        assert_eq!(at.word_position([0.0, 0.0, -500.0])[2], 0);
        assert_eq!(at.word_position([0.0, 0.0, 500.0])[2], u16::MAX);
        let place = at.place_of(at.word_position([1.23456, -3.0, 10.0]));
        assert!(place[0] <= 1.23456 && 1.23456 - place[0] < 40.0 / 65535.0);
    }

    #[test]
    fn a_leaf_is_fourteen_triangles_of_its_sprite_and_stays_in_bounds() {
        let system = system();
        let running = run(&system);
        let count = running.leaves.iter().flatten().count();
        let at = box_of(&system);
        let mut drawn = Vec::new();
        running.vertices(&system, &at, [1.0; 4], 0, &mut drawn);
        assert_eq!(drawn.len(), count * 14 * 3);
        assert!(drawn.iter().all(|corner| corner.sprite.iter().all(|uv| (0.0..=1.0).contains(uv))));
        assert!(drawn.iter().all(|corner| corner.color == [PROBE_CONSTANT, PROBE_CONSTANT, PROBE_CONSTANT, 1.0]));
        let reach = at.half + system.largest_leaf();
        assert!(drawn.iter().all(|corner| (0..3).all(|axis| (corner.place[axis] - at.middle[axis]).abs() <= reach)));
    }

    #[test]
    fn each_leaf_draws_with_its_own_types_image() {
        let mut system = system();
        let mut second = system.types[0].clone();
        second.image = 1;
        system.types.push(second);
        system.looks.push(Some(Arc::new(SpriteShader::blank())));
        let running = run(&system);
        let of_kind = |kind: usize| running.leaves.iter().flatten().filter(|leaf| leaf.kind == kind).count();
        assert!(of_kind(0) > 0 && of_kind(1) > 0, "both kinds fell");
        for look in 0..2 {
            let mut drawn = Vec::new();
            running.vertices(&system, &box_of(&system), [1.0; 4], look, &mut drawn);
            assert_eq!(drawn.len(), of_kind(look) * 14 * 3, "look {look}");
        }
    }

    #[test]
    fn halfway_between_normals_lies_between_them() {
        let middle = normals_between([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], 0.5);
        assert!((middle[0] - middle[1]).abs() < 1e-5 && (dot(middle, middle) - 1.0).abs() < 1e-5);
        assert_eq!(normals_between([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], 0.25), [1.0, 0.0, 0.0]);
    }

    #[test]
    fn a_turned_orientation_stays_square() {
        let axes = multiplied([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], unit_or_unchanged([1.0, 2.0, 3.0]), 0.7);
        assert!((dot(axes[0], axes[0]) - 1.0).abs() < 1e-5);
        assert!(dot(axes[0], axes[1]).abs() < 1e-5);
    }

    /// A leaf type's `bitmap sprite index` counts in the plate's first
    /// sequence, each sprite with its page; an index past that sequence draws
    /// the first image whole, though a later sequence has that many sprites
    /// (the control). The pages are drawn in the order the types first use
    /// them.
    #[test]
    fn h3_leaf_plate_sprites_are_the_first_sequences() {
        use blam_tags::game::GameId;
        use blam_tags::{TagFieldData, TagFile, TagReferenceData};

        use crate::tag_files::test_kits::{definitions_root, documents};

        fn add(tag: &mut TagFile, path: &str) {
            tag.root_mut().field_path_mut(path).unwrap_or_else(|| panic!("{path}")).as_block_mut().expect("a block").add_element();
        }
        fn set(tag: &mut TagFile, path: &str, value: TagFieldData) {
            tag.root_mut().field_path_mut(path).unwrap_or_else(|| panic!("{path}")).set(value).unwrap_or_else(|error| panic!("{path}: {error:?}"));
        }
        let folder = definitions_root().join("halo3_mcc");
        let mut plate = TagFile::new(folder.join("bitmap.json")).expect("the bitmap definition");
        add(&mut plate, "bitmaps");
        add(&mut plate, "bitmaps");
        // A PC plate: its images are the `bitmaps` above, as they are for a
        // plate that holds pixels; one without them is read as an Xbox 360
        // plate, whose images are its `xenon bitmaps` (`image_block`).
        set(&mut plate, "processed pixel data", TagFieldData::Data(vec![0; 16]));
        // The first sequence: two sprites, on pages 0 and 1; the second: three.
        let sprites: [&[(i16, [f32; 4])]; 2] = [
            &[(0, [0.0, 0.5, 0.0, 0.5]), (1, [0.5, 1.0, 0.5, 1.0])],
            &[(0, [0.0, 0.25, 0.0, 0.25]), (0, [0.25, 0.5, 0.0, 0.25]), (1, [0.5, 0.75, 0.0, 0.25])],
        ];
        for (at, sequence) in sprites.iter().enumerate() {
            add(&mut plate, "sequences");
            for (sprite, (page, [left, right, top, bottom])) in sequence.iter().enumerate() {
                add(&mut plate, &format!("sequences[{at}]/sprites"));
                let field = |name: &str| format!("sequences[{at}]/sprites[{sprite}]/{name}");
                set(&mut plate, &field("bitmap index"), TagFieldData::ShortInteger(*page));
                for (name, value) in [("left", left), ("right", right), ("top", top), ("bottom", bottom)] {
                    set(&mut plate, &field(name), TagFieldData::Real(*value));
                }
            }
        }
        let mut leaves = TagFile::new(folder.join("leaf_system.json")).expect("the leaf system definition");
        set(&mut leaves, "bitmap sprite plate", TagFieldData::TagReference(TagReferenceData {
            group_tag_and_name: Some((u32::from_be_bytes(*b"bitm"), r"fx\leaves".to_owned())),
        }));
        for (at, index) in [1, 2, 0].into_iter().enumerate() {
            add(&mut leaves, "leaf types");
            set(&mut leaves, &format!("leaf types[{at}]/bitmap sprite index"), TagFieldData::ShortInteger(index));
        }
        let tags = documents(GameId::Halo3, vec![(b"bitm", r"fx\leaves", plate), (b"lswd", r"fx\leaves", leaves)]).tags();
        let system = tags.runtime::<LeavesDefinition>((b"lswd", r"fx\leaves"), &()).expect("the leaf system");
        let read: Vec<(usize, [f32; 4])> = system.types.iter().map(|leaf| (leaf.image, leaf.bounds)).collect();
        assert_eq!(read, [(0, [0.5, 1.0, 0.5, 1.0]), (1, [0.0, 1.0, 0.0, 1.0]), (1, [0.0, 0.5, 0.0, 0.5])]);
        assert_eq!(system.looks.len(), 2, "pages 1 then 0");
        let pages: Vec<Vec<u32>> = system.looks.iter().flatten().map(|look| look.maps.iter().flatten().map(|map| map.image).collect()).collect();
        assert!(pages.len() == 2 && pages[0].iter().all(|&page| page == 1) && pages[1].iter().all(|&page| page == 0), "{pages:?}");
    }
}
