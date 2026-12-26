//! Particle properties: the state inputs, a property's function with its inputs
//! and the two ends it runs between, and how much of a system a distance leaves.

use std::sync::Arc;

use blam_tags::math::real_math::{dot, length};
use blam_tags::tag_function::{BlobFunction, ColorGraphType, FunctionType};
use blam_tags::{TagFieldData, TagFunction, TagStruct};

use crate::effects::particles::rules::{POSTPROCESS_EPSILON, SEEDS, SYSTEM_SEEDS};
use crate::math::function_definitions::{clamped_function, tag_function_at};

/// `game_state_type_enum`, by option name as [`TagStruct::option`] gives it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParticleInput {
    Age,
    SystemAge,
    Random,
    SystemRandom,
    Seed(usize),
    SystemSeed(usize),
    EmissionTime,
    Lod,
    GameTime,
    EffectA,
    EffectB,
    /// The particle's own rotation, as Halo 2 reads it. Halo 3 and ODST's
    /// `update_states_internal` write 0 here instead (MCC halo3.dll
    /// 0x180221B18, ODST 0x1406D46B0), which
    /// [`allocate_seeds`](crate::effects::particles::seeds::allocate_seeds)
    /// makes [`Self::Other`].
    Rotation,
    LocationSeed,
    /// Reach's `particle velocity`, 20: `get_state_value` reads
    /// `length(m_velocity) * 0.1`, the speed in the particle's own frame. It
    /// is an evolving state only, so what is read at a spawn reads 0.
    Velocity,
    /// From Reach on `particle simulation a`, 18, and `b`, 19: what a jetwash
    /// gave the particle as it was made, 0 for any other shape.
    SimulationA,
    SimulationB,
    /// What reads 0: an unknown name, the invalid state (21: Reach MCC
    /// tag_test's state lists, built on the stack at 0x1402A1B10 and
    /// 0x1402A4630, zero its slot, +0x54, and `update_states_internal`
    /// 0x1405CD4D0 never writes it), or one no game writes
    /// (`distance from emitter`, 17: neither state list sets it, and the card's
    /// upload mask 0xFE117B02 leaves it out).
    Other,
}

impl ParticleInput {
    pub fn named(name: &str) -> Self {
        match name {
            "particle age" => Self::Age,
            "system age" | "emitter age" => Self::SystemAge,
            "particle random" => Self::Random,
            "system random" | "emitter random" => Self::SystemRandom,
            "particle correlation 1" | "particle random 1" => Self::Seed(0),
            "particle correlation 2" | "particle random 2" => Self::Seed(1),
            "particle correlation 3" | "particle random 3" => Self::Seed(2),
            "particle correlation 4" | "particle random 4" => Self::Seed(3),
            "system correlation 1" | "emitter correlation 1" | "emitter random 1" => {
                Self::SystemSeed(0)
            }
            "system correlation 2" | "emitter correlation 2" | "emitter random 2" => {
                Self::SystemSeed(1)
            }
            "particle emission time" | "emitter time" | "particle emit time" => Self::EmissionTime,
            "location lod" | "system lod" => Self::Lod,
            "game time" => Self::GameTime,
            "effect a scale" => Self::EffectA,
            "effect b scale" => Self::EffectB,
            "particle rotation" | "physics rotation" => Self::Rotation,
            "location random" => Self::LocationSeed,
            "particle velocity" => Self::Velocity,
            // Reach's `update_states_internal` (the 360's 0x82ED14A0, MCC
            // sub_1405CD4D0; Halo 4 0x1409B60E0, Halo 2 Anniversary
            // 0x1409B46C0) writes them only for a boat hull or jetwash
            // emitter; for others the game reads whatever the slot held, and
            // 0 is the preview's choice.
            "particle simulation a" => Self::SimulationA,
            "particle simulation b" => Self::SimulationB,
            // Among the rest: `distance from emitter`, 17, which no game
            // writes. The card's upload mask 0xFC217B02 leaves it out.
            _ => Self::Other,
        }
    }

    pub fn of(self, state: &ParticleState) -> f32 {
        match self {
            Self::Age => state.age,
            Self::SystemAge => state.system_age,
            Self::Seed(seed) => state.seeds[seed % SEEDS],
            Self::SystemSeed(seed) => state.system_seeds[seed % SYSTEM_SEEDS],
            Self::EmissionTime => state.emission_time,
            Self::Lod => state.lod,
            Self::GameTime => state.game_time,
            Self::EffectA => state.effect_a,
            Self::EffectB => state.effect_b,
            Self::Rotation => state.rotation,
            Self::LocationSeed => state.location_seed,
            Self::Velocity => state.velocity,
            Self::SimulationA => state.simulation[0],
            Self::SimulationB => state.simulation[1],
            Self::Random | Self::SystemRandom | Self::Other => 0.0,
        }
    }

    /// `1 <<` its index in Reach's `particle_state_list.hlsl`, as tool's masks
    /// of used states hold it; none for what the preview reads as 0.
    pub fn state_bit(self) -> u32 {
        let index = match self {
            Self::Age => 0,
            Self::SystemAge => 1,
            Self::Random => 2,
            Self::SystemRandom => 3,
            // Seeds 1 to 4 are states 4 to 7, and 5 to 8 are 22 to 25.
            Self::Seed(seed) if seed < 4 => 4 + seed,
            Self::Seed(seed) => 22 + seed - 4,
            // System seeds 1 and 2 are states 8 and 9, and 3 and 4 are 26 and 27.
            Self::SystemSeed(seed) if seed < 2 => 8 + seed,
            Self::SystemSeed(seed) => 26 + seed - 2,
            Self::EmissionTime => 10,
            Self::Lod => 11,
            Self::GameTime => 12,
            Self::EffectA => 13,
            Self::EffectB => 14,
            Self::Rotation => 15,
            Self::LocationSeed => 16,
            Self::SimulationA => 18,
            Self::SimulationB => 19,
            Self::Velocity => 20,
            Self::Other => return 0,
        };
        1 << index
    }
}

/// `c_particle_state_list`.
#[derive(Debug, Clone, Copy, Default)]
pub struct ParticleState {
    pub age: f32,
    pub system_age: f32,
    pub seeds: [f32; SEEDS],
    pub system_seeds: [f32; SYSTEM_SEEDS],
    pub emission_time: f32,
    pub game_time: f32,
    pub effect_a: f32,
    pub effect_b: f32,
    pub rotation: f32,
    pub location_seed: f32,
    pub lod: f32,
    /// Reach's `particle velocity`.
    pub velocity: f32,
    /// Reach's `particle simulation a` and `b`.
    pub simulation: [f32; 2],
}

/// `c_particle_system_definition::calc_lod_amount`: distances in, out, and how
/// far each fades over. None for `lod always 1.0`. Light volumes and tracers
/// have the same function (Reach's volumes, the 360's 0x82EC77D0).
pub fn lod_amount(lod: Option<[f32; 4]>, distance: f32) -> f32 {
    lod_amount_with(lod, distance, |gap, feather| gap / feather)
}

/// A gap times the inverse a postprocess bakes for its feather: 1 for a
/// feather under [`POSTPROCESS_EPSILON`].
fn baked_inverse_fade(gap: f32, feather: f32) -> f32 {
    let inverse = if feather.abs() < POSTPROCESS_EPSILON { 1.0 } else { feather.recip() };
    gap * inverse
}

fn lod_amount_with(lod: Option<[f32; 4]>, distance: f32, fade: impl Fn(f32, f32) -> f32) -> f32 {
    let Some([near, far, near_feather, far_feather]) = lod else {
        return 1.0;
    };
    if distance <= near || distance >= far {
        0.0
    } else if distance < near + near_feather {
        fade(distance - near, near_feather)
    } else if distance > far - far_feather {
        fade(far - distance, far_feather)
    } else {
        1.0
    }
}

/// How `c_particle_system_definition::calc_lod_amount` takes
/// `c_particle_system::x_distance_lod_scale` (`k`, the performance
/// throttle's 1 / `effect lod distance scale`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LodScaling {
    /// The distance is multiplied by `k`, unless the system is `lod same in
    /// splitscreen` (Ares `particle_system_definitions.cpp:480`; Reach MCC
    /// Sapien `sub_14093CF90`, Halo 4 MCC Sapien `sub_140A53840`: flag bit 3).
    #[default]
    Distance,
    /// ODST MCC scales the whole distance and does not test `lod same in
    /// splitscreen` (Sapien `0x140753A10`, atlas_tag_test `0x14067F900`).
    ScaledDistance,
    /// Halo 3 MCC: `LOD in` stays where it is and only the band above it is
    /// divided by `k` (out at `in + (out - in) / k`, each feather over
    /// `feather / k`); `lod same in splitscreen` is not read (halo3.dll
    /// `c_particle_system__evaluate_lod_fade` 0x180225298, halo3_sapien
    /// `sub_1406CC9F0`). The same as [`Self::Distance`] where `LOD in` is 0.
    Band,
    /// Halo 2: the distance as it comes, times the view's observer scale and
    /// nothing else, with no throttle and no `lod same in splitscreen`
    /// (Sapien 0x786B4E passes `distance · dword_13C24B4`, 0x7F020F
    /// `distance · view+0x50`, to 0x783150); each gap multiplied by the
    /// inverse the postprocess baked (0x782F90 at 0x783100..0x783141: 1 for a
    /// feather under 1e-4) where the later games divide (0x783150 at 0x783192
    /// and 0x7831B7).
    DistanceBakedInverse,
}

impl LodScaling {
    /// `calc_lod_amount` of `lod` ([`lod_amount`]'s four) at `distance`
    /// under `x_distance_lod_scale` `scale`; `unscaled` is the system's
    /// `lod same in splitscreen`.
    pub fn lod_amount(self, lod: Option<[f32; 4]>, distance: f32, scale: f32, unscaled: bool) -> f32 {
        match self {
            Self::Distance => lod_amount(lod, if unscaled { distance } else { distance * scale }),
            // ODST postprocess stores 1 as the inverse of a tiny feather,
            // without changing the distance used for the gate.
            Self::ScaledDistance => lod_amount_with(lod, distance * scale, baked_inverse_fade),
            Self::DistanceBakedInverse => lod_amount_with(lod, distance, baked_inverse_fade),
            Self::Band => {
                let band = lod.map(|[near, far, near_feather, far_feather]| {
                    [near, near + (far - near) / scale, near_feather / scale, far_feather / scale]
                });
                lod_amount(band, distance)
            }
        }
    }
}

/// What a `c_editable_property_base` reads its inputs from: a game state's
/// list (a particle's, or a beam's and contrail's), named by the tag and typed
/// from the moment it is read.
pub trait PropertyInput: Copy {
    type State;
    /// What a property with no input reads: 0.
    const UNSET: Self;
    fn named(name: &str) -> Self;
    fn of(self, state: &Self::State) -> f32;
}

impl PropertyInput for ParticleInput {
    type State = ParticleState;
    const UNSET: Self = Self::Other;

    fn named(name: &str) -> Self {
        Self::named(name)
    }

    fn of(self, state: &ParticleState) -> f32 {
        self.of(state)
    }
}

/// `c_editable_property_base` over inputs `I`, with what `interpolate` runs
/// between: one reader and evaluator for the particles' properties, the
/// beams' and contrails', the light volumes' and Halo 4's tracers'.
#[derive(Debug, Clone)]
pub struct EditableProperty<I> {
    pub input: I,
    pub range: I,
    /// `Output Modifier`: `Plus` adds the modifier's input, `Times` multiplies.
    pub adds: Option<bool>,
    pub modifier: I,
    pub function: Arc<TagFunction>,
    /// `Starting interpolant` and `Ending interpolant`: a place, a direction or
    /// a push. How it runs from one to the other is the reader's to say, by its
    /// game's rules: [`Self::around`] or [`ParticleProperty::vector`].
    pub ends: [[f32; 3]; 2],
    /// What the game multiplies a value by on reading it: Halo 2's rates are
    /// a tick's, and its turns come in degrees. One elsewhere.
    pub scale: f32,
}

/// A particle's property ([`EditableProperty`]).
pub type ParticleProperty = EditableProperty<ParticleInput>;

/// The structs of an emitter whose load step moves opposite ends apart
/// (Halo 3 0x140741770, ODST 0x1407D1E40): a push (`particle self-acceleration`)
/// and a direction given as radius and angles (`relative direction`). Halo 4's
/// and Halo 2 Anniversary's direction is a pair of rotations with a struct of
/// its own (S 0x140A55B90 nudges the push alone).
const NUDGED_STRUCTS: [&str; 2] =
    ["particle_property_real_vector3d_struct_new", "particle_property_real_vector3d_spherical_struct_new"];

/// What moves the second of two opposite ends sideways, of its own length.
const NUDGE: f32 = 0.01;

/// Cosine from which two ends count as opposite, the float as Sapien stores it.
#[allow(clippy::excessive_precision, reason = "the float as the engine binary stores it")]
const OPPOSITE: f32 = -0.999_899_98;

/// The second end of a direction, moved aside where it lies opposite the first
/// (Halo 3 Sapien 0x140741770 for an emitter's, 0x1405BDCB0 for a contrail's):
/// by 0.01 of its length along x, or along y where the end runs more along x
/// than y. Between exact opposites there is no one way around, so the turn of
/// [`EditableProperty::around`] goes by this side.
pub fn nudge_opposite_ends(start: [f32; 3], end: [f32; 3]) -> [f32; 3] {
    let reach = length(end);
    let mut nudged = end;
    // An end of nothing has no way it points: 0 is not below 0.
    if dot(start, end) < OPPOSITE * length(start) * reach {
        let axis = usize::from(end[0].abs() > end[1].abs());
        nudged[axis] += NUDGE * reach;
    }
    nudged
}

/// A property's two ends: points, vectors, or a radius and angles, whichever it
/// has. A radius and angles (`s_editable_vector3d`'s editing format) become the
/// vector the tool's field proc makes of them, radius times the angles'
/// direction (MCC Reach tool 0x140E64FE0, Halo 3 tool 0x140AA28F0), so a radius
/// of 0 is no vector.
fn read_ends(property: TagStruct<'_>) -> [[f32; 3]; 2] {
    let end = |name: &str| -> [f32; 3] {
        if let Some(angled) = property.descend(name) {
            let angles = angled.read_euler2d("Euler angles");
            return editable_vector(angled.real("Radius"), angles.yaw, angles.pitch);
        }
        match property.field(name).and_then(|field| field.value()) {
            Some(TagFieldData::RealPoint3d(point)) => point.to_array(),
            Some(TagFieldData::RealVector3d(vector)) => vector.to_array(),
            Some(TagFieldData::RealPoint2d(point)) => [point.x, point.y, 0.0],
            Some(TagFieldData::RealVector2d(vector)) => [vector.i, vector.j, 0.0],
            _ => [0.0; 3],
        }
    };
    let [start, stop] = ["Starting interpolant", "Ending interpolant"].map(end);
    let stop = if NUDGED_STRUCTS.contains(&property.name()) { nudge_opposite_ends(start, stop) } else { stop };
    [start, stop]
}

/// `vector3d_from_euler_angles2d`, scaled by `radius`.
fn editable_vector(radius: f32, yaw: f32, pitch: f32) -> [f32; 3] {
    let (sin_yaw, cos_yaw) = yaw.sin_cos();
    let (sin_pitch, cos_pitch) = pitch.sin_cos();
    [cos_yaw * cos_pitch, sin_yaw * cos_pitch, sin_pitch].map(|axis| axis * radius)
}

/// `map_to_vector3d_range` (`function_fx.hlsl`): the cosine of the ends'
/// `safe_normalize` (zero for a zero vector), held under `1 - 1e-5`
/// (`_1_minus_epsilon`), then `(sin((1-t)a) from + sin(ta) to) / sin(a)`,
/// unnormalized. The sine is never 0: the cosine is held away from 1, and what
/// is a direction comes here with opposite ends moved apart
/// ([`nudge_opposite_ends`]).
fn slerped([from, to]: [[f32; 3]; 2], t: f32) -> [f32; 3] {
    const ONE_MINUS_EPSILON: f32 = 1.0 - 0.00001;
    let unit = |v: [f32; 3]| {
        let length = length(v);
        if length > 0.0 { v.map(|axis| axis / length) } else { [0.0; 3] }
    };
    let cos = dot(unit(from), unit(to)).min(ONE_MINUS_EPSILON);
    let sin = (1.0 - cos * cos).sqrt();
    let angle = cos.acos();
    let (near, far) = (((1.0 - t) * angle).sin(), (t * angle).sin());
    std::array::from_fn(|axis| (near * from[axis] + far * to[axis]) / sin)
}

impl<I: PropertyInput> EditableProperty<I> {
    /// A property as its tag gives it, the opposite ends of a direction moved
    /// apart, its randoms not yet given seeds.
    pub fn unallocated(property: TagStruct<'_>) -> Option<Self> {
        let input = |field: &str| I::named(&property.option(field));
        let adds = match &*property.option("Output Modifier") {
            "Plus" => Some(true),
            "Times" => Some(false),
            _ => None,
        };
        let function = tag_function_at(&property, "Mapping")?;
        Some(Self {
            input: input("Input Variable"),
            range: input("Range Variable"),
            adds,
            modifier: input("Output Modifier Input"),
            function: Arc::new(function),
            ends: read_ends(property),
            scale: 1.0,
        })
    }

    /// `c_editable_property_base::set_to_default`: `value` whatever it reads,
    /// for what a tag has no property for.
    pub fn fixed(value: f32) -> Option<Self> {
        Some(Self {
            input: I::UNSET,
            range: I::UNSET,
            adds: None,
            modifier: I::UNSET,
            function: Arc::new(clamped_function(FunctionType::Identity, value)?),
            ends: [[0.0; 3]; 2],
            scale: 1.0,
        })
    }

    /// A constant colour (`argb`), for a test: [`Self::fixed`]'s function
    /// has a colour graph of zero stops, so it reads black as a colour.
    #[cfg(any(test, feature = "test-support"))]
    pub fn fixed_color(argb: u32) -> Option<Self> {
        use blam_tags::tag_function::{FunctionEncoding, H2Function};
        let function = H2Function::new_constant_color(argb);
        Some(Self { function: Arc::new(TagFunction::parse_encoded(FunctionEncoding::H2, &function.to_bytes()).ok()?), ..Self::fixed(1.0)? })
    }

    pub fn scalar(&self, state: &I::State) -> f32 {
        self.unscaled(state) * self.scale
    }

    fn unscaled(&self, state: &I::State) -> f32 {
        let value = self.function.as_constant().unwrap_or_else(|| self.function.evaluate(self.input.of(state), self.range.of(state)));
        match self.adds {
            Some(true) => value + self.modifier.of(state),
            Some(false) => value * self.modifier.of(state),
            None => value,
        }
    }

    pub fn color(&self, state: &I::State) -> [f32; 3] {
        let color = self
            .function
            .evaluate_color(self.input.of(state), self.range.of(state));
        [color.red, color.green, color.blue]
    }

    /// `get_interpolated_value` (`map_to_vector3d_range`) for what a
    /// direction is: around, not across.
    pub fn around(&self, state: &I::State) -> [f32; 3] {
        if self.ends == [[0.0; 3]; 2] {
            return [0.0; 3];
        }
        slerped(self.ends, self.scalar(state))
    }

    /// The two ends of its function's range as the header stores them (its +4
    /// and +8), without the property's own scale. A colour function has none:
    /// Halo 3 MCC Sapien's readers give it 0 and 1 (0x140473A60, 0x1404739F0),
    /// as Halo 2's do.
    fn range_ends(&self) -> [f32; 2] {
        match &*self.function {
            TagFunction::Blob(blob) if blob.header().color_graph_type != ColorGraphType::Scalar => [0.0, 1.0],
            TagFunction::Blob(blob) => [blob.header().clamp_range_min(), blob.header().clamp_range_max()],
            TagFunction::H2(h2) => [h2.clamp_range_min(), h2.clamp_range_max()],
        }
    }

    /// The ends of its range that count: the low one alone for a constant.
    fn reached_ends(&self) -> [f32; 2] {
        let [low, high] = self.range_ends();
        [low, if self.function.is_constant() { low } else { high }]
    }

    /// `get_max` as tool works it out (0x140E65CE0, the light volumes' and
    /// tracers' postprocess): the larger end of the function's range, its
    /// low end alone for a constant.
    pub fn range_most(&self) -> f32 {
        let [low, high] = self.reached_ends();
        low.max(high)
    }

    /// `get_min` (Halo 4 X 0x83828AC8): the smaller end of the function's
    /// range, its low end alone for a constant.
    pub fn range_least(&self) -> f32 {
        let [low, high] = self.reached_ends();
        low.min(high)
    }

    /// Halo 2's largest value of a property as `c_particle_location::
    /// frame_advance` reads it for the location's bounding sphere (H2 MCC
    /// tag_test `sub_5D7B60`, `sub_53CA00`): the larger of its mapping's two
    /// range ends (`sub_5D0770`, `sub_5D0710`), with no rule for a constant.
    pub fn h2_range_ends_most(&self) -> f32 {
        let [low, high] = self.range_ends();
        low.max(high)
    }

    /// With a constant 1 for a function whose range is 0 to 0, constant or not:
    /// Halo 2's particle step does so to `alpha` (0x6C608B to 0x6C6112), which
    /// would hide the particle for good.
    pub(crate) fn one_where_nothing(self) -> Self {
        if self.range_ends() == [0.0; 2] { self.always_one() } else { self }
    }

    /// With a constant 1 for an empty function, a constant whose range is 0 to
    /// 0: what Halo 4 and Halo 2 Anniversary give the properties that must not
    /// be nothing (S 0x140A568A0: a particle's and an emitter's alpha, an
    /// emitter's emission rate).
    pub(crate) fn one_where_empty(self) -> Self {
        if self.function.is_constant() { self.one_where_nothing() } else { self }
    }

    fn always_one(self) -> Self {
        Self { function: Arc::new(TagFunction::from(BlobFunction::new_constant(1.0))), ..self }
    }

    /// `get_max` over the mean of `get_min` and it: the ends of the function's
    /// range, not the values its curve reaches. Halo 3 MCC Sapien's light
    /// volume postprocess (0x1405BE778 to 0x1405BE7E0, `get_max` 0x140741EA0,
    /// `get_min` 0x140741F00) and Halo 4's (0x1406D6B12 to 0x1406D6B72,
    /// 0x140A56480, 0x140A564E0) divide with no guard, so a range of 0 to 0
    /// gives the NaN of 0 / 0, as the game stores it.
    pub fn peak_over_mean(&self) -> f32 {
        let (least, most) = (self.range_least(), self.range_most());
        most / ((least + most) * 0.5)
    }
}

impl ParticleProperty {
    /// Halo 4 Sapien 0x140A565A0: replace forbidden inputs with state 21.
    pub(crate) fn only_states(&mut self, allowed: u32) {
        let constrain = |input: &mut ParticleInput| {
            if input.state_bit() & !allowed != 0 {
                *input = ParticleInput::Other;
            }
        };
        if !self.function.is_constant() {
            constrain(&mut self.input);
        }
        if self.function.is_ranged() {
            constrain(&mut self.range);
        }
        if self.adds.is_some() {
            constrain(&mut self.modifier);
        }
    }

    pub(crate) fn white() -> Self {
        Self {
            input: ParticleInput::Other,
            range: ParticleInput::Other,
            modifier: ParticleInput::Other,
            adds: None,
            function: Arc::new(TagFunction::from(BlobFunction::new_constant_color(0xFFFF_FFFF))),
            ends: [[0.0; 3]; 2],
            scale: 1.0,
        }
    }

    /// Reach tool's `used_states`: its input's state, its range's when the
    /// function is ranged, and its modifier's when it has one.
    pub fn used_states(&self) -> u32 {
        let range = if self.function.is_ranged() {
            self.range.state_bit()
        } else {
            0
        };
        let modifier = if self.adds.is_some() {
            self.modifier.state_bit()
        } else {
            0
        };
        self.input.state_bit() | range | modifier
    }

    pub fn fixed_vector(vector: [f32; 3]) -> Option<Self> {
        Some(Self {
            ends: [vector; 2],
            ..Self::fixed(1.0)?
        })
    }

    pub fn scaled(self, scale: f32) -> Self {
        Self { scale, ..self }
    }

    /// `get_interpolated_value` straight across its ends.
    pub fn vector(&self, state: &ParticleState) -> [f32; 3] {
        let t = self.scalar(state);
        std::array::from_fn(|axis| {
            self.ends[0][axis] + (self.ends[1][axis] - self.ends[0][axis]) * t
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Riverworld's throttle (MCC's `effect lod distance scale` 3): `k` = 1/3.
    const K: f32 = 1.0 / 3.0;

    fn both(lod: [f32; 4], distance: f32) -> (f32, f32) {
        (
            LodScaling::Distance.lod_amount(Some(lod), distance, K, false),
            LodScaling::Band.lod_amount(Some(lod), distance, K, false),
        )
    }

    #[test]
    fn halo3_keeps_lod_in_and_stretches_the_band_above_it() {
        // `LOD in` 5: Halo 3 fades in over 5..8 (feather 1 / k); scaling the
        // distance instead moves the near edge out to 15.
        let (distance, band) = both([5.0, 20.0, 1.0, 5.0], 6.0);
        assert_eq!(distance, 0.0, "the old rule: 6 reads as 2, inside LOD in");
        assert!((band - 1.0 / 3.0).abs() < 1e-6, "Halo 3: (6 - 5) / 3, got {band}");
        // Out moves to 5 + 15 · 3 = 50, not 60.
        assert_eq!(both([5.0, 20.0, 1.0, 5.0], 55.0).1, 0.0);
    }

    #[test]
    fn halo3_matches_the_distance_rule_where_lod_in_is_0() {
        // The control: with `LOD in` 0 both rules give the same amounts.
        for distance in [0.5, 1.5, 6.0, 50.0, 59.0, 61.0] {
            let (by_distance, by_band) = both([0.0, 20.0, 1.0, 5.0], distance);
            assert!((by_distance - by_band).abs() < 1e-5, "at {distance}: {by_distance} vs {by_band}");
        }
    }

    #[test]
    fn halo3_ignores_lod_same_in_splitscreen() {
        let lod = Some([5.0, 20.0, 1.0, 5.0]);
        assert_eq!(
            LodScaling::Band.lod_amount(lod, 6.0, K, true),
            LodScaling::Band.lod_amount(lod, 6.0, K, false)
        );
        // The control: the distance rule leaves an unscaled system's distance alone.
        assert_eq!(LodScaling::Distance.lod_amount(lod, 6.0, K, true), lod_amount(lod, 6.0));
    }

    #[test]
    fn odst_scales_the_whole_lod_distance_even_with_lod_same_in_splitscreen() {
        use crate::game::game_rules::GameRules;
        use blam_tags::game::GameId;

        let scaling = GameRules::of(Some(GameId::Halo3Odst)).particles.lod_scaling;
        let lod = Some([8.0, 24.0, 4.0, 4.0]);
        for unscaled in [false, true] {
            for (distance, expected) in [(4.0, 0.0), (5.0, 0.5), (6.0, 1.0), (11.0, 0.5), (12.0, 0.0)] {
                assert_eq!(scaling.lod_amount(lod, distance, 2.0, unscaled), expected);
            }
        }
        assert_eq!(scaling.lod_amount(None, 100.0, 2.0, true), 1.0, "`lod always 1.0`");
    }

    #[test]
    fn odst_uses_the_authored_near_gate_with_the_postprocessed_inverse_feather() {
        use crate::effects::particles::rules::LodDefaults;

        let lod = LodDefaults::ODST.baked([0.0; 4], false, std::iter::empty());
        assert_eq!(lod, [0.0, 20.0, 0.0, 5.0]);
        assert_eq!(LodScaling::ScaledDistance.lod_amount(Some(lod), 0.125, 1.0, false), 1.0);

        let delta = 0.000_05;
        let lod = LodDefaults::ODST.baked([0.0, 20.0, delta, 5.0], false, std::iter::empty());
        assert_eq!(LodScaling::ScaledDistance.lod_amount(Some(lod), delta / 2.0, 1.0, false), delta / 2.0);
    }

    /// Halo 2 multiplies each gap by the inverse its postprocess baked
    /// (Sapien 0x783150 at 0x783192, the inverse from 0x782F90): a feather
    /// under 1e-4 has the inverse 1, so its band fades by the gap alone; a
    /// wider one divides as before.
    #[test]
    fn halo_2_multiplies_by_the_baked_inverse_of_its_feather() {
        use crate::game::game_rules::GameRules;
        use blam_tags::game::GameId;

        let scaling = GameRules::of(Some(GameId::Halo2)).particles.lod_scaling;
        assert_eq!(scaling, LodScaling::DistanceBakedInverse);
        let delta = 0.000_05;
        let tiny = Some([0.0, 30.0, delta, 10.0]);
        assert_eq!(scaling.lod_amount(tiny, delta / 2.0, 1.0, false), delta / 2.0, "the gap times 1");
        assert_eq!(LodScaling::Distance.lod_amount(tiny, delta / 2.0, 1.0, false), 0.5, "the control divides");
        let wide = Some([2.0, 30.0, 4.0, 10.0]);
        assert_eq!(scaling.lod_amount(wide, 3.0, 1.0, false), 0.25);
        assert_eq!(scaling.lod_amount(wide, 25.0, 1.0, false), 0.5);
        assert_eq!(scaling.lod_amount(wide, 2.0, 1.0, false), 0.0);
        assert_eq!(scaling.lod_amount(wide, 30.0, 1.0, false), 0.0);
    }

    /// Halo 2 scales a system's distance by the observer alone: a throttle's
    /// `x_distance_lod_scale` changes nothing (Sapien 0x786B4E and 0x7F020F
    /// multiply the distance by the view's observer scale before 0x783150).
    /// The control: the later games' [`LodScaling::Distance`] fades the same
    /// system out under a throttle of 3.
    #[test]
    fn halo_2_takes_no_throttle_scale() {
        use crate::game::game_rules::GameRules;
        use blam_tags::game::GameId;

        let scaling = GameRules::of(Some(GameId::Halo2)).particles.lod_scaling;
        let lod = Some([2.0, 30.0, 4.0, 10.0]);
        for scale in [1.0, 3.0, 1.0 / 3.0] {
            for unscaled in [false, true] {
                assert_eq!(scaling.lod_amount(lod, 12.0, scale, unscaled), 1.0, "a throttle of {scale}");
                assert_eq!(scaling.lod_amount(lod, 25.0, scale, unscaled), 0.5, "a throttle of {scale}");
            }
        }
        assert_eq!(LodScaling::Distance.lod_amount(lod, 12.0, 3.0, false), 0.0, "the control: 36 is past the far end");
    }

    fn near(left: [f32; 3], right: [f32; 3]) -> bool {
        left.iter().zip(right).all(|(left, right)| (left - right).abs() < 0.01)
    }

    /// `particle self-acceleration` of many emitters: two ends exactly
    /// opposite, which the load moves apart, so the push turns through a side
    /// rather than along one line (or 0 over 0).
    #[test]
    fn opposite_ends_are_moved_apart_and_turn_through_a_side() {
        let half = std::f32::consts::FRAC_1_SQRT_2;
        let up_and_down = nudge_opposite_ends([0.0, 0.0, 10.0], [0.0, 0.0, -10.0]);
        assert!(near(up_and_down, [0.1, 0.0, -10.0]), "{up_and_down:?}");
        let along_x = nudge_opposite_ends([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]);
        assert_eq!(along_x, [-1.0, 0.01, 0.0], "an end along x moves along y");
        let middle = slerped([[1.0, 0.0, 0.0], along_x], 0.5);
        assert!(near(middle, [0.0, 1.0, 0.0]), "{middle:?}");
        // The controls: ends at a right angle, an end of nothing, and one a
        // little out of line stay as they are.
        for end in [[0.0, 1.0, 0.0], [0.0; 3], [-half, half, 0.0]] {
            assert_eq!(nudge_opposite_ends([1.0, 0.0, 0.0], end), end);
        }
    }

    /// `map_to_vector3d_range`: the ends themselves at 0 and 1, whatever their
    /// lengths, and halfway around between.
    #[test]
    fn a_direction_goes_around() {
        let half = std::f32::consts::FRAC_1_SQRT_2;
        let ends = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        assert!(near(slerped(ends, 0.0), ends[0]) && near(slerped(ends, 1.0), ends[1]));
        assert!(near(slerped(ends, 0.5), [half, half, 0.0]));
        assert!(near(slerped([[0.0, 0.0, 2.0]; 2], 0.5), [0.0, 0.0, 2.0]));
        // forge_halo's falls mist: from pitch 180 degrees to a radius of 0.
        let mist = [editable_vector(1.0, 0.0, std::f32::consts::PI), editable_vector(0.0, 0.0, 0.0)];
        assert!(near(slerped(mist, 0.0), [-1.0, 0.0, 0.0]));
    }

    #[test]
    fn halo4_resets_a_forbidden_modifier_without_discarding_the_mapping() {
        let mut property = ParticleProperty::fixed(0.25).expect("a constant property");
        property.adds = Some(true);
        property.modifier = ParticleInput::Age;
        let state = ParticleState { age: 0.5, ..ParticleState::default() };
        assert_eq!(property.scalar(&state), 0.75);
        property.only_states(0xFC21_7B0A);
        assert_eq!(property.modifier, ParticleInput::Other);
        assert_eq!(property.scalar(&state), 0.25);
    }

    /// `effects\generic\sparks\flash_point`: an alpha from 0 to 0 is 1. A
    /// constant 0 is both games' case, a curve with that range Halo 2's alone.
    #[test]
    fn an_empty_function_is_one() {
        let property = |function: BlobFunction| ParticleProperty {
            function: Arc::new(TagFunction::from(function)),
            ..ParticleProperty::fixed(0.0).expect("a constant property")
        };
        let read = |property: ParticleProperty| property.scalar(&ParticleState::default());
        let empty = || property(BlobFunction::new_constant(0.0));
        assert_eq!(read(empty().one_where_empty()), 1.0);
        assert_eq!(read(empty().one_where_nothing()), 1.0);
        assert_eq!(read(empty()), 0.0, "the control");
        let half = || property(BlobFunction::new_constant(0.5));
        assert_eq!(read(half().one_where_empty()), 0.5);
        assert_eq!(read(half().one_where_nothing()), 0.5);
    }

    /// The light volumes' `brightness ratio` where the tag gives none: how
    /// far the function peaks over its mean, and NaN for a function that is
    /// 0 everywhere (Halo 3 MCC Sapien 0x1405BE7A3, 0x1405BE7D1).
    #[test]
    fn a_ratio_nothing_gave_comes_from_how_far_a_function_peaks() {
        use blam_tags::tag_function::{FunctionEncoding, H2Function};
        let ranged = |low: f32, high: f32| {
            let mut function = H2Function::new(FunctionType::Identity);
            function.set_clamp_range(low, high).expect("a clamp range");
            let function = TagFunction::parse_encoded(FunctionEncoding::H2, &function.to_bytes()).expect("a function");
            ParticleProperty { function: Arc::new(function), ..ParticleProperty::fixed(0.0).expect("a constant") }
        };
        assert_eq!(ranged(0.5, 0.5).peak_over_mean(), 1.0);
        assert_eq!(ranged(0.0, 1.0).peak_over_mean(), 2.0);
        assert!(ranged(0.0, 0.0).peak_over_mean().is_nan(), "a function at 0 everywhere: 0 / 0, which the game does not guard");
        // A curve that keeps to the top half of its range of 0 to 1: `get_max`
        // and `get_min` read the range's ends (0x140741EA0, 0x140741F00), so 2,
        // where the values the curve reaches would give 1 / 0.75.
        let curve = |low: f32, high: f32| {
            let mut function = H2Function::new(FunctionType::Exponent);
            function.set_clamp_range(0.0, 1.0).expect("a clamp range");
            function.set_amplitude_range(0, low, high).expect("an amplitude");
            let function = TagFunction::parse_encoded(FunctionEncoding::H2, &function.to_bytes()).expect("a function");
            ParticleProperty { function: Arc::new(function), ..ParticleProperty::fixed(0.0).expect("a constant") }
        };
        assert_eq!(curve(0.5, 1.0).peak_over_mean(), 2.0);
        // A system's LOD takes each emitter's rate the same way (0x1406CC6FB):
        // 1 for a curve that only reaches 0.5.
        assert_eq!(curve(0.0, 0.5).range_most(), 1.0);
    }

    /// An older tag's names (Halo 2's `emitter ...`, `system lod`) read as
    /// the same inputs; a name no game has reads 0.
    #[test]
    fn an_older_tags_names_read_as_the_same_inputs() {
        assert_eq!(ParticleInput::named("emitter age"), ParticleInput::SystemAge);
        assert_eq!(ParticleInput::named("emitter random"), ParticleInput::SystemRandom);
        assert_eq!(ParticleInput::named("emitter correlation 2"), ParticleInput::SystemSeed(1));
        assert_eq!(ParticleInput::named("system lod"), ParticleInput::Lod);
        assert_eq!(ParticleInput::named("no such input"), ParticleInput::Other);
    }

    #[test]
    fn a_scale_multiplies_what_a_property_reads() {
        let state = ParticleState::default();
        let rate = ParticleProperty::fixed(2.0).expect("a constant");
        assert_eq!(rate.scalar(&state), 2.0);
        assert_eq!(rate.scaled(30.0).scalar(&state), 60.0);
    }

    /// Inputs read by either spelling, as the tag's option gives them.
    #[test]
    fn inputs_read_by_either_of_their_names() {
        assert_eq!(ParticleInput::named("system age"), ParticleInput::SystemAge);
        assert_eq!(ParticleInput::named("emitter age"), ParticleInput::SystemAge);
        assert_eq!(ParticleInput::named("particle correlation 3"), ParticleInput::Seed(2));
        assert_eq!(ParticleInput::named("particle random 3"), ParticleInput::Seed(2));
        assert_eq!(ParticleInput::named("no such state"), ParticleInput::Other);
    }

    /// `particle_state_list.hlsl`'s state 20 is a tenth of the speed, read by
    /// name only in Reach's schema; 17 has no writer.
    #[test]
    fn reach_reads_a_tenth_of_the_speed_as_particle_velocity() {
        use crate::effects::particles::sim::Particle;
        assert_eq!(ParticleInput::named("particle velocity"), ParticleInput::Velocity);
        assert_eq!(ParticleInput::named("distance from emitter"), ParticleInput::Other);
        let particle = Particle { velocity: [3.0, 0.0, 4.0], ..Particle::default() };
        let state = particle.state(ParticleState::default());
        assert_eq!(ParticleInput::Velocity.of(&state), 0.5);
        assert_eq!(ParticleInput::Velocity.of(&ParticleState::default()), 0.0, "nothing at a spawn");
    }

    /// `particle simulation a` and `b` are the particle's own for as long as it
    /// lives (states 18 and 19).
    #[test]
    fn a_particle_keeps_what_its_simulation_gave_it() {
        use crate::effects::particles::sim::Particle;
        let inputs = ["particle simulation a", "particle simulation b"].map(ParticleInput::named);
        let state = Particle { simulation: [0.25, 0.75], ..Particle::default() }.state(ParticleState::default());
        assert_eq!(inputs.map(|input| input.of(&state)), [0.25, 0.75]);
        assert_eq!(inputs.map(ParticleInput::state_bit), [1 << 18, 1 << 19]);
    }

    /// With `BLAM_TEST_H3EK`: s3d_turf's vent steam pushes itself between
    /// opposite ends, which the load moves apart, so its self-acceleration is
    /// finite at every input (the regression took the cosine of the ends below
    /// -1, and every particle was NaN from its first frame).
    #[test]
    fn s3d_turf_steam_probe() {
        use crate::effects::particles::system::ParticleSystemDefinition;
        use crate::tag_files::test_kits::kit;
        use blam_tags::game::GameId;
        let Some(kit) = kit(GameId::Halo3) else { return };
        let tags = kit.tags();
        let tag = tags.tag((b"effe", r"levels\multi\s3d_turf\fx\steam_slow_heavy_large\steam_slow_heavy_large")).expect("the steam effect");
        let mut opposite = 0;
        for event in tag.root().elements("events") {
            for system in event.elements("particle systems") {
                let system = ParticleSystemDefinition::read(system, event, 1.0, &tags).expect("a particle system that reads");
                for emitter in &system.emitters {
                    let [start, end] = emitter.acceleration.ends;
                    let unit = |v: [f32; 3]| { let l = length(v); if l > 0.0 { v.map(|a| a / l) } else { v } };
                    if dot(unit(start), unit(end)) < -0.999 {
                        opposite += 1;
                        assert_ne!(end, start.map(|a| -a), "opposite ends are moved apart");
                    }
                    for at in 0..=64 {
                        let t = at as f32 / 64.0;
                        let state = ParticleState { age: t, system_age: t, seeds: [t; SEEDS], system_seeds: [t; SYSTEM_SEEDS], emission_time: t, lod: t, ..ParticleState::default() };
                        let push = emitter.acceleration.around(&state);
                        assert!(push.iter().all(|axis| axis.is_finite()), "{push:?} at {t}");
                    }
                }
            }
        }
        assert!(opposite > 0, "the steam pushes between opposite ends");
    }
}
