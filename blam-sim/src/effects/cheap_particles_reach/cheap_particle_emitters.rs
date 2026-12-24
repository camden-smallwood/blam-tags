//! Cheap particle emitters: the tag as `postprocess` leaves it, and the maths
//! of a spawn.

use std::sync::{Arc, LazyLock};

use blam_tags::math::real_math::{clamped_unit, cross, dot};
use blam_tags::tag_function::FunctionType;
use blam_tags::{TagFunction, TagLoadError, TagReferenceAt, TagStruct};

use super::cheap_particle_type_library::{CheapLibrary, CheapTexels};
use super::{PHYSICS, frac};
use crate::game::game_clock::{TimeWrap, game_time_input};
use crate::math::function_definitions::{clamped_function, tag_function_at};
use crate::math::random_math::Random;
use crate::objects::object_functions::names::{FunctionName, FunctionsAt};
use crate::tag_files::runtime_tag::{BuildContext, RuntimeTag, layer};

/// `s_emitter::spawn`'s string id 440: the spawn rate reads the emitter's
/// scale.
static ALPHA: LazyLock<FunctionName> = LazyLock::new(|| FunctionName::of("alpha"));

/// `postprocess`'s textures for an emitter that names none.
const DEFAULT_POSITION: &str = "shaders\\default_bitmaps\\bitmaps\\random_in_sphere";
const DEFAULT_VELOCITY: &str = "shaders\\default_bitmaps\\bitmaps\\random_in_sphere_center_biased";

/// A `cheap_particle_emitter` as its tag has it, before `postprocess`.
struct CheapEmitterTag {
    version: i64,
    spawn_rate: f32,
    function: Option<TagFunction>,
    /// `distance fade start` and `end`.
    fade: [f32; 2],
    types: [String; 4],
    weights: [f32; 4],
    lifetime: [f32; 2],
    position_scale: f32,
    position_flatten: f32,
    directionality: [f32; 2],
    speed: [f32; 2],
    subframe: [f32; 2],
    rotation_randomness: f32,
    scale_modifier: f32,
    /// `lighting contrast`, `offset`, `min` and `max`.
    lighting: [f32; 4],
}

impl CheapEmitterTag {
    fn read(root: TagStruct<'_>) -> Self {
        Self {
            version: root.int("version"),
            spawn_rate: root.real("spawn rate"),
            function: root.descend("spawnrate").and_then(|holder| tag_function_at(&holder, "Mapping")),
            fade: ["distance fade start", "distance fade end"].map(|name| root.real(name)),
            types: ["type 0", "type 1", "type 2", "type 3"].map(|name| root.string_id(name).to_owned()),
            weights: ["weight 0", "weight 1", "weight 2", "weight 3"].map(|name| root.real(name)),
            lifetime: root.bounds("lifetime"),
            position_scale: root.real("position scale"),
            position_flatten: root.real("position flatten"),
            directionality: root.bounds("directionality"),
            speed: root.bounds("speed scale"),
            subframe: root.bounds("subframe offset"),
            rotation_randomness: root.real("rotation randomness"),
            scale_modifier: root.real("particle scale modifier"),
            lighting: ["lighting contrast", "lighting offset", "lighting min", "lighting max"].map(|name| root.real(name)),
        }
    }

    /// `postprocess`'s version upgrade (the 360's 0x832B4430, tool
    /// 0x140DDB990): version 0 fades from 5 to 20 and spawns at a constant
    /// `spawn rate`; up to 1 takes lighting contrast 1, offset 0 and −11 to
    /// 11; up to 2 no rotation randomness and a scale modifier of 1.
    fn upgraded(mut self) -> Self {
        if self.version <= 0 {
            self.fade = [5.0, 20.0];
            // What tool's `c_function_definition_editor` makes of a constant.
            self.function = clamped_function(FunctionType::Constant, self.spawn_rate);
        }
        if self.version <= 1 {
            self.lighting = [1.0, 0.0, -11.0, 11.0];
        }
        if self.version <= 2 {
            self.rotation_randomness = 0.0;
            self.scale_modifier = 1.0;
        }
        self
    }

    /// `postprocess`'s `spawn_params0` to `4`, with the library's type
    /// `names`.
    /// `type_offset` is what the game takes off the first type step (Halo
    /// 4's 128).
    fn spawn_parameters(&self, names: &[String], type_offset: i32) -> [[f32; 4]; 5] {
        let modifier = self.scale_modifier.clamp(0.0, 2.0) * 4.0 * 127.0 / 2.0;
        let inverse = |lifetime: f32| (if lifetime <= 0.0001 { 0.0001 } else { lifetime }).recip();
        let [directionality, speed, subframe] = [self.directionality, self.speed, self.subframe];
        let (shortest, longest) = (inverse(self.lifetime[0]), inverse(self.lifetime[1]));
        let indices = self
            .types
            .each_ref()
            .map(|name| names.iter().position(|known| known == name));
        let (thresholds, steps) = type_thresholds(indices, self.weights, type_offset);
        [
            [
                self.position_scale,
                self.position_flatten,
                self.rotation_randomness.clamp(0.0, 1.0),
                modifier,
            ],
            [
                directionality[0],
                directionality[1] - directionality[0],
                speed[0],
                speed[1] - speed[0],
            ],
            [
                subframe[0],
                subframe[1] - subframe[0],
                shortest,
                longest - shortest,
            ],
            thresholds,
            steps,
        ]
    }
}

/// `postprocess`'s distance fade: the scale and bias `calculate_LOD_scale`
/// (the 360's 0x832B4E68) reads, whole at the nearer bound and nothing at
/// the farther, whichever field holds which.
fn distance_fade([start, end]: [f32; 2]) -> [f32; 2] {
    let range = (end - start).abs();
    let scale = -1.0 / if range <= 0.001 { 0.001 } else { range };
    let farther = if start <= end { end } else { start };
    [scale, -farther * scale]
}

pub(super) fn lod_scale([scale, bias]: [f32; 2], distance: f32) -> f32 {
    (distance * scale + bias).clamp(0.0, 1.0)
}

/// `add_emitter`'s distance from the camera (MCC 0x1403E7E66..0x1403E7EB6):
/// a Manhattan one.
pub(super) fn manhattan(a: [f32; 3], b: [f32; 3]) -> f32 {
    (0..3).map(|axis| (a[axis] - b[axis]).abs()).sum()
}

/// `postprocess`'s `spawn_params3` and `4`: each found type's cumulative
/// threshold and its index step from the last found. The weight a found
/// type adds is the one before it, found or not; with no weight at all,
/// type 0 takes all of it.
fn type_thresholds(
    mut indices: [Option<usize>; 4],
    mut weights: [f32; 4],
    type_offset: i32,
) -> ([f32; 4], [f32; 4]) {
    let mut total = 0.0;
    for (index, weight) in indices.iter().zip(&weights) {
        if index.is_some() {
            total += weight.abs();
        }
    }
    if total == 0.0 {
        indices[0] = Some(0);
        weights[0] = 1.0;
        total = 1.0;
    }
    let first = indices[0].unwrap_or(0);
    let (mut thresholds, mut steps) =
        ([0.0; 4], [first as f32 - type_offset as f32, 0.0, 0.0, 0.0]);
    let mut previous = first as f32;
    for at in 1..4 {
        match indices[at] {
            None => thresholds[at] = thresholds[at - 1],
            Some(index) => {
                thresholds[at] = thresholds[at - 1] + weights[at - 1].abs() / total;
                steps[at] = (index as f32 - previous) as i32 as f32;
                previous = index as f32;
            }
        }
    }
    (thresholds, steps)
}

/// `setup_emitter_spawn_state` (the 360's 0x82DB3308, MCC sub_1403E8F80):
/// the exposure, raised to `lighting min`, then held at `lighting max`, as
/// `spawn_position.w`.
pub(super) fn packed_lighting([contrast, offset, low, high]: [f32; 4], intensity: f32) -> f32 {
    let mut exposure = intensity.log2() * contrast + offset;
    if exposure < low {
        exposure = low;
    }
    if exposure >= high {
        exposure = high;
    }
    exposure * 256.0 / 22.0 + 128.0
}

/// `PackSByte4` (`packed_vector.hlsl`), as MCC stores a particle's
/// parameters: held to −128..127 and truncated, so a lighting of 128 or more
/// is 127.
fn pack_sbyte4(values: [f32; 4]) -> [i8; 4] {
    values.map(|value| value.clamp(-128.0, 127.0) as i32 as i8)
}

/// `cheap_particles_render.hlsl`'s illumination of a packed lighting.
pub(super) fn illumination(lighting: i8) -> f32 {
    (f32::from(lighting) * (22.0 / 256.0) - 11.0).exp2()
}

/// `s_emitter::spawn`'s count: by the frame and the scale, rounded down
/// after `roll`, `real_random_range(0, 1 − 1e-4)`.
pub(super) fn spawn_count(rate: f32, dt: f32, scale: f32, roll: f32) -> usize {
    (rate * dt * scale + roll).floor().max(0.0) as usize
}

/// `generate_random_texture_transform` (the 360's 0x82DB3190, MCC
/// sub_1403E8810): a scale in ±[1, 2)/64 for each of u and v, and an
/// offset, from the generator's draws in the game's order.
fn texture_transform(random: &mut Random) -> [f32; 4] {
    let scale = |random: &mut Random| {
        let flip = (1 - 3 * (random.bits() & 1) as i32) as f32;
        (flip + random.next()) * 0.015625
    };
    let (u, v) = (scale(random), scale(random));
    let (w, z) = (random.next(), random.next());
    [u, v, z, w]
}

/// `setup_emitter_spawn_state`'s `c114`, `c115` and `c116`: the random,
/// position and velocity transforms, each rolled anew, but with `correlate
/// position and velocity` the velocity's is the position's, so both read
/// the same texel.
pub(super) fn spawn_transforms(random: &mut Random, correlate: bool) -> [[f32; 4]; 3] {
    let random_transform = texture_transform(random);
    let position = texture_transform(random);
    let velocity = if correlate {
        position
    } else {
        texture_transform(random)
    };
    [random_transform, position, velocity]
}

/// `add_emitter`'s `randomly rotate emitter about up vector`: a new up of
/// `forward` across a fresh random direction, every frame. Sic: not
/// normalized after, in either build.
pub(super) fn turned_up(forward: [f32; 3], random: &mut Random) -> [f32; 3] {
    let turn = clamped_unit(std::array::from_fn(|_| random.range(-1.0, 1.0)));
    cross(forward, turn)
}

/// One slot of the ring: `position_and_age`, `velocity_and_delta_age` and
/// the packed `particle_parameters` (type, lighting, rotation and scale).
/// MCC keeps velocity and the age's rate as halves, which changes little.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct CheapParticle {
    pub position: [f32; 3],
    /// From 0 to 1 over its life; below 0 at rest, the sign the flag.
    pub age: f32,
    pub velocity: [f32; 3],
    pub delta_age: f32,
    pub parameters: [i8; 4],
}

/// A `cheap_particle_emitter` as `postprocess` leaves it. What it runs by is
/// the world's one library, not its own ([`CheapLibrary::global`]).
#[derive(Debug, Clone)]
pub struct CheapEmitterDefinition {
    pub correlate: bool,
    pub position_local: bool,
    pub velocity_local: bool,
    pub normalize: bool,
    pub rotate_up: bool,
    pub spawn_rate: Arc<TagFunction>,
    /// `spawnrate`'s `Input Variable` and `Range Variable`.
    pub input: FunctionName,
    pub range: FunctionName,
    /// `distance fade start` and `end`, as scale and bias.
    pub lod: [f32; 2],
    pub parameters: [[f32; 4]; 5],
    pub lighting: [f32; 4],
    pub position: Arc<CheapTexels>,
    pub velocity: Arc<CheapTexels>,
}

impl RuntimeTag for CheapEmitterDefinition {
    type Params = ();
    const LAYER: u8 = layer::EFFECT_PART;

    fn build(cx: &BuildContext<'_>, _: &()) -> Result<Self, TagLoadError> {
        let tag = cx.own()?;
        let root = tag.root();
        let emitter = CheapEmitterTag::read(root).upgraded();
        // Its spawn parameters name types of the library it names, which
        // tool's postprocess numbers them by; the game runs them by the
        // global one, which every kit emitter names anyway.
        let library = cx.runtime::<CheapLibrary>(root.reference("global type library").ok_or(TagLoadError::NoReference)?, &())?;
        let map = |field: &str, default: &str| {
            let default = TagReferenceAt { group: u32::from_be_bytes(*b"bitm"), name: default };
            cx.runtime::<CheapTexels>(root.reference(field).unwrap_or(default), &())
        };
        let spawn_rate = root.descend("spawnrate");
        let variable = |name: &str| FunctionName::of(spawn_rate.map_or("", |holder| holder.string_id(name)));
        Ok(Self {
            correlate: root.has_flag("flags", "correlate position and velocity"),
            position_local: root.has_flag("flags", "position texture in local space"),
            velocity_local: root.has_flag("flags", "velocity texture in local space"),
            normalize: root.has_flag("flags", "normalize velocity before scaling"),
            rotate_up: root.has_flag("flags", "randomly rotate emitter about up vector"),
            input: variable("Input Variable"),
            range: variable("Range Variable"),
            lod: distance_fade(emitter.fade),
            parameters: emitter.spawn_parameters(&library.names, library.type_offset),
            lighting: emitter.lighting,
            position: map("position texture", DEFAULT_POSITION)?,
            velocity: map("velocity texture", DEFAULT_VELOCITY)?,
            spawn_rate: Arc::new(emitter.function.ok_or_else(|| TagLoadError::NotUsable {
                file: format!("{}.cheap_particle_emitter", cx.key().name),
                why: "its spawn rate holds no function".into(),
            })?),
        })
    }

    fn heap_bytes(&self) -> usize {
        size_of::<TagFunction>()
    }
}

impl CheapEmitterDefinition {
    /// `s_cheap_particle_emitter::requires_lighting_sample` (the 360's Reach
    /// 0x83082FB8, Halo 4 0x831F4D70): a lighting contrast and a range from
    /// `lighting min` to `max`. Without either the packed lighting is the
    /// same whatever the intensity ([`packed_lighting`]).
    pub fn requires_lighting_sample(&self) -> bool {
        let [contrast, _, low, high] = self.lighting;
        contrast != 0.0 && low != high
    }

    /// How many particles a step of `dt` makes: `s_emitter::spawn`
    /// (the 360's 0x82DB2F68), by the spawn rate at its input and a roll for
    /// its range. The input is the game time, or what the emitter names: a
    /// function of its object, `alpha` the emitter's own scale. Without an
    /// object (`functions` none) it is the time and the roll whatever is named
    /// (MCC 0x1403839A0 reads names only off an object).
    pub(super) fn spawns(&self, functions: Option<FunctionsAt<'_>>, scale: f32, time: f64, dt: f32, random: &mut Random) -> usize {
        let value = |name: FunctionName| functions.filter(|_| !name.is_none()).map(|functions| functions.get(name).or_zero());
        let input = if functions.is_some() && self.input == *ALPHA { Some(scale) } else { value(self.input) };
        let input = input.unwrap_or_else(|| game_time_input(TimeWrap::Seconds7200, time));
        // Rolled whether it is read or not.
        let rolled = random.next();
        let rate = self.spawn_rate.evaluate(input, value(self.range).unwrap_or(rolled));
        spawn_count(rate, dt, scale, random.range(0.0, 1.0 - 1e-4))
    }

    /// `cheap_particles_spawn.hlsl`'s `spawn_particle` at ring slot `index`,
    /// for an emitter submitted as `at`, by the types and random numbers of
    /// `library`, with the frame's random, position and velocity transforms,
    /// `lighting` packed, and the shaders' `dt`.
    pub(super) fn spawn_particle(
        &self,
        library: &CheapLibrary,
        at: &CheapSubmission,
        transforms: &[[f32; 4]; 3],
        lighting: f32,
        index: usize,
        dt: f32,
    ) -> CheapParticle {
        let [placement, speeds, times, thresholds, steps] = self.parameters;
        let (up, forward) = (at.up, at.forward);
        let left = cross(up, forward);
        // `mul(random, transform)`: rows up, left, forward and nothing.
        let local = |random: [f32; 4]| -> [f32; 3] {
            std::array::from_fn(|axis| {
                random[0] * up[axis] + random[1] * left[axis] + random[2] * forward[axis]
            })
        };
        let index_f = index as f32;
        let mut position = self.position.generate(index_f, transforms[1]);
        if self.position_local {
            let [x, y, z] = local(position);
            position = [x, y, z, 0.0];
        }
        let position: [f32; 3] = std::array::from_fn(|axis| position[axis] * placement[0]);
        let along = dot(position, forward) * placement[1];
        let mut position: [f32; 3] =
            std::array::from_fn(|axis| position[axis] - forward[axis] * along + at.position[axis]);
        let random = library.random.generate(index_f, transforms[0]);
        let directionality = speeds[0] + speeds[1] * random[0];
        let speed = speeds[2] + speeds[3] * random[1];
        let mut velocity = self.velocity.generate(index_f, transforms[2]);
        if self.velocity_local {
            let [x, y, z] = local(velocity);
            velocity = [x, y, z, 0.0];
        }
        let mut direction: [f32; 3] = std::array::from_fn(|axis| {
            velocity[axis] + (forward[axis] - velocity[axis]) * directionality
        });
        if self.normalize {
            let length = dot(direction, direction).sqrt();
            direction = direction.map(|axis| axis / length);
        }
        let mut velocity = direction.map(|axis| axis * speed);
        let delta_age = random[2] * times[3] + times[2];
        let kind: f32 = (0..4)
            .filter(|&at| random[3] >= thresholds[at])
            .map(|at| steps[at])
            .sum();
        let physics = library
            .type_index(kind as i32)
            .map_or([0.0; 4], |kind| library.row(kind, PHYSICS));
        let (drag, gravity) = (physics[0], -physics[1]);
        // The subframe offset: an update without collision.
        let subframe = (times[0] + times[1] * random[2]) * dt;
        for axis in 0..3 {
            position[axis] += velocity[axis] * subframe;
        }
        position[2] += gravity * subframe * subframe;
        velocity[2] += gravity * subframe;
        // Sic: a tenth of the subframe, not its share of the life.
        let age = (0.1 * subframe).max(0.0001);
        velocity = velocity.map(|axis| axis - axis * drag * subframe);
        let angle = frac(index_f * 0.2736 + random[3]) * placement[2];
        // `(4 − 4|x|)x`'s sine and cosine, at the modifier's scale.
        let local_dx = [frac(angle + 0.25) * 2.0 - 1.0, frac(angle) * 2.0 - 1.0]
            .map(|x| (placement[3] - placement[3] * x.abs()) * x);
        let parameters = pack_sbyte4([kind, lighting, local_dx[0], local_dx[1]]);
        CheapParticle {
            position,
            age,
            velocity,
            delta_age,
            parameters,
        }
    }
}

/// Where an emitter is submitted this frame, as `add_emitter` keeps it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct CheapSubmission {
    pub position: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    /// The effect's scale by the distance fade.
    pub scale: f32,
    /// What its particles are lit by.
    pub intensity: f32,
}

#[cfg(test)]
#[path = "cheap_particle_emitters_tests.rs"]
mod tests;
