//! Particle properties: the state inputs, a property function with its inputs and seeds, and level-of-detail amounts.

use crate::effects::particles::rules::{SEEDS, SYSTEM_SEEDS};
use crate::effects::particles::seeds::SeedAllocator;
use crate::effects::particles::shader::{read_ends, slerped};
use crate::effects::particles::tag_function_at;
use blam_tags::{TagFunction, TagStruct};
use std::sync::Arc;

/// `game_state_type_enum`, by option name as `read_enum_option` gives it,
/// with any `{alias}` already taken off.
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
    /// 0x180221B18, ODST 0x1406D46B0), which [`SeedAllocator::counting`] keeps.
    Rotation,
    LocationSeed,
    /// Reach's `particle velocity`, 20: `get_state_value` reads
    /// `length(m_velocity) * 0.1`, the speed in the particle's own frame. It
    /// is an evolving state only, so what is read at a spawn reads 0.
    Velocity,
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
            // Among the rest: `distance from emitter`, `particle simulation a`
            // and `b`. Reach's `update_states_internal` (the 360's
            // 0x82ED14A0, MCC sub_1405CD4D0) never writes 17, and 18 and 19
            // only for a boat hull or jetwash emitter, which the preview does
            // not run; the card's upload mask 0xFC217B02 leaves all three
            // out, so the game reads whatever the slot held. 0 is the
            // preview's choice.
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
}

/// `c_particle_system_definition::calc_lod_amount`: distances in, out, and how
/// far each fades over. None for `lod always 1.0`.
pub fn lod_amount(lod: Option<[f32; 4]>, distance: f32) -> f32 {
    lod_amount_with(lod, distance, |gap, feather| gap / feather)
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
}

impl LodScaling {
    /// `calc_lod_amount` of `lod` ([`lod_amount`]'s four) at `distance`
    /// under `x_distance_lod_scale` `scale`; `unscaled` is the system's
    /// `lod same in splitscreen`.
    pub fn lod_amount(self, lod: Option<[f32; 4]>, distance: f32, scale: f32, unscaled: bool) -> f32 {
        match self {
            Self::Distance => lod_amount(lod, if unscaled { distance } else { distance * scale }),
            Self::ScaledDistance => lod_amount_with(lod, distance * scale, |gap, feather| {
                // ODST postprocess stores 1 as the inverse of a tiny
                // feather, without changing the distance used for the gate.
                let inverse = if feather.abs() < super::rules::POSTPROCESS_EPSILON { 1.0 } else { feather.recip() };
                gap * inverse
            }),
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
/// list (a particle's, or a beam's and contrail's), by option name.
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
    pub ends: [[f32; 3]; 2],
    /// What the game multiplies a value by on reading it: Halo 2's rates are
    /// a tick's, and its turns come in degrees. One elsewhere.
    pub scale: f32,
}

/// A particle's property ([`EditableProperty`]).
pub type ParticleProperty = EditableProperty<ParticleInput>;

impl<I: PropertyInput> EditableProperty<I> {
    /// A property as its tag gives it, its randoms not yet given seeds.
    pub fn unallocated(property: TagStruct<'_>) -> Option<Self> {
        let input = |field: &str| I::named(&property.read_enum_option(field).unwrap_or_default());
        let adds = match property.read_enum_option("Output Modifier").as_deref() {
            Some("Plus") => Some(true),
            Some("Times") => Some(false),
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
        use blam_tags::tag_function::FunctionType;
        use crate::math::function_definitions::clamped_function;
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

    pub fn scalar(&self, state: &I::State) -> f32 {
        self.unscaled(state) * self.scale
    }

    fn unscaled(&self, state: &I::State) -> f32 {
        let value = self
            .function
            .evaluate(self.input.of(state), self.range.of(state));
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
    /// direction is: around, not across. Opposite ends have no way around,
    /// and it divides by nothing as the shader does.
    pub fn around(&self, state: &I::State) -> [f32; 3] {
        slerped(self.ends, self.scalar(state))
    }

    /// The function at 17 points across its input, at both ends of its
    /// range.
    fn samples(&self) -> impl Iterator<Item = f32> + '_ {
        (0..=16).flat_map(|at| {
            let t = at as f32 / 16.0;
            [self.function.evaluate(t, 0.0), self.function.evaluate(t, 1.0)]
        })
    }

    /// `c_editable_property_base::get_max`, sampled.
    pub fn most(&self) -> f32 {
        self.samples().fold(f32::MIN, f32::max)
    }

    /// `get_max` as tool works it out (0x140E65CE0, the light volumes' and
    /// tracers' postprocess): the larger end of the function's range, its
    /// low end alone for a constant.
    pub fn range_most(&self) -> f32 {
        let (low, high) = match &*self.function {
            TagFunction::Blob(blob) => {
                (blob.header().clamp_range_min(), blob.header().clamp_range_max())
            }
            TagFunction::H2(h2) => (h2.clamp_range_min(), h2.clamp_range_max()),
        };
        low.max(if self.function.is_constant() { low } else { high })
    }

    /// Halo 2's largest value of a property as `c_particle_location::
    /// frame_advance` reads it for the location's bounding sphere (H2 MCC
    /// tag_test `sub_5D7B60`, `sub_53CA00`): the larger of its mapping's two
    /// range ends (`sub_5D0770`, `sub_5D0710`: the function header's +4 and
    /// +8), with no rule for a constant, and not the property's own scale.
    pub fn h2_range_ends_most(&self) -> f32 {
        let (low, high) = match &*self.function {
            TagFunction::Blob(blob) => (blob.header().clamp_range_min(), blob.header().clamp_range_max()),
            TagFunction::H2(h2) => (h2.clamp_range_min(), h2.clamp_range_max()),
        };
        low.max(high)
    }

    /// `get_min` (Halo 4 X 0x83828AC8): the smaller end of the function's
    /// range, its low end alone for a constant.
    pub fn range_least(&self) -> f32 {
        let (low, high) = match &*self.function {
            TagFunction::Blob(blob) => (blob.header().clamp_range_min(), blob.header().clamp_range_max()),
            TagFunction::H2(h2) => (h2.clamp_range_min(), h2.clamp_range_max()),
        };
        low.min(if self.function.is_constant() { low } else { high })
    }

    /// `get_max` over the mean of `get_min` and it, sampled. 1, no peak,
    /// for a function whose mean is nothing (0 everywhere, say), whose ratio
    /// would otherwise be NaN and carry into every profile's alpha.
    pub fn peak_over_mean(&self) -> f32 {
        let (least, most) = self
            .samples()
            .fold((f32::MAX, f32::MIN), |(least, most), value| (least.min(value), most.max(value)));
        let mean = (least + most) * 0.5;
        if mean.abs() < f32::EPSILON {
            return 1.0;
        }
        most / mean
    }
}

impl ParticleProperty {
    /// A property as its tag gives it, its inputs allocated as read: what
    /// Halo 3's and Halo 2's postprocesses do, and Reach's controllers.
    fn read(property: TagStruct<'_>, seeds: &mut SeedAllocator) -> Option<Self> {
        let mut read = Self::unallocated(property)?;
        read.allocate(seeds);
        Some(read)
    }

    /// `c_editable_property_base`'s seeds: none for a constant; else its
    /// input, its range (Reach's only when the function is ranged), and its
    /// modifier when it has one.
    pub fn allocate(&mut self, seeds: &mut SeedAllocator) {
        if let Some(taken) = seeds.taken.as_mut().filter(|taken| taken.marks_each) {
            taken.used |= self.used_states();
        }
        if self.function.as_constant().is_some() {
            return;
        }
        seeds.allocate(&mut self.input);
        if seeds.taken.is_none() || self.function.is_ranged() {
            seeds.allocate(&mut self.range);
        }
        if self.adds.is_some() {
            seeds.allocate(&mut self.modifier);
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

    /// A constant colour (`argb`), for a test: [`Self::fixed`]'s function
    /// has a colour graph of zero stops, so it reads black as a colour.
    #[cfg(any(test, feature = "test-support"))]
    pub fn fixed_color(argb: u32) -> Option<Self> {
        use blam_tags::tag_function::{FunctionEncoding, H2Function};
        let function = H2Function::new_constant_color(argb);
        Some(Self { function: Arc::new(TagFunction::parse_encoded(FunctionEncoding::H2, &function.to_bytes()).ok()?), ..Self::fixed(1.0)? })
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

    pub fn named(
        holder: TagStruct<'_>,
        name: &str,
        seeds: &mut SeedAllocator,
    ) -> Option<Self> {
        Self::read(holder.descend(name)?, seeds)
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
        use blam_tags::game::GameId;
        use crate::game::game_rules::SimRules;

        let scaling = SimRules::of_game(Some(GameId::Halo3Odst)).particles.lod_scaling;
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
        use super::super::rules::odst_baked_lod;

        let lod = odst_baked_lod([0.0; 4], false, std::iter::empty());
        assert_eq!(lod, [0.0, 20.0, 0.0, 5.0]);
        assert_eq!(LodScaling::ScaledDistance.lod_amount(Some(lod), 0.125, 1.0, false), 1.0);

        let delta = 0.000_05;
        let lod = odst_baked_lod([0.0, 20.0, delta, 5.0], false, std::iter::empty());
        assert_eq!(LodScaling::ScaledDistance.lod_amount(Some(lod), delta / 2.0, 1.0, false), delta / 2.0);
    }
}
