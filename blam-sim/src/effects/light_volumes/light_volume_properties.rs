//! A light volume's animated properties: their inputs, states and seeds.

use blam_tags::TagStruct;

use crate::effects::particles::property::{EditableProperty, PropertyInput};
use crate::effects::particles::seeds::{RandomInput, SeedRule, SeededInput, allocate_seeds};
use crate::math::random_math::Random;

/// `c_light_volume::k_random_seed_count`.
pub const SEEDS: usize = 2;

/// `light_volume_state_input_enum`, by option name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gen3VolumeInput {
    Percentile,
    GameTime,
    Age,
    /// `allocate_random_seed` swaps this for a seed before anything reads it.
    Random,
    Seed(usize),
    Lod,
    EffectA,
    EffectB,
    /// `_invalid`, which `c_light_volume_states` leaves at 0.
    Invalid,
}

impl Gen3VolumeInput {
    pub fn named(name: &str) -> Self {
        match name {
            "profile position" => Self::Percentile,
            "game time" => Self::GameTime,
            "light volume age" => Self::Age,
            "light volume random" => Self::Random,
            "light volume correlation 1" => Self::Seed(0),
            "light volume correlation 2" => Self::Seed(1),
            "light volume lod" => Self::Lod,
            "effect a scale" => Self::EffectA,
            "effect b scale" => Self::EffectB,
            _ => Self::Invalid,
        }
    }

    /// `c_light_volume_definition::postprocess`: what the four properties
    /// worked out once per volume cannot read becomes `_invalid`.
    pub fn per_volume(self) -> Self {
        match self {
            Self::Percentile | Self::Random => Self::Invalid,
            Self::GameTime | Self::Age | Self::Seed(_) | Self::Lod | Self::EffectA | Self::EffectB | Self::Invalid => self,
        }
    }

    pub fn of(self, state: &Gen3VolumeState) -> f32 {
        match self {
            Self::Percentile => state.percentile,
            Self::GameTime => state.game_time,
            Self::Age => state.age,
            Self::Seed(seed) => state.seeds.get(seed).copied().unwrap_or(0.0),
            Self::EffectA => state.effect_a,
            Self::EffectB => state.effect_b,
            Self::Lod => state.lod,
            Self::Random | Self::Invalid => 0.0,
        }
    }
}

/// `c_light_volume_states`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Gen3VolumeState {
    pub percentile: f32,
    /// The fraction of the second (Reach 0x1409656C0, Halo 4 0x140A5C890).
    pub game_time: f32,
    pub age: f32,
    pub seeds: [f32; SEEDS],
    /// Reach's state 6, `calc_lod_amount`'s; Halo 3's reads 0, the nearest
    /// of a preview's levels of detail.
    pub lod: f32,
    pub effect_a: f32,
    pub effect_b: f32,
}

impl PropertyInput for Gen3VolumeInput {
    type State = Gen3VolumeState;
    const UNSET: Self = Self::Invalid;

    fn named(name: &str) -> Self {
        Self::named(name)
    }

    fn of(self, state: &Gen3VolumeState) -> f32 {
        self.of(state)
    }
}

/// `allocate_random_seed`: the seed after the highest one taken; when both are,
/// they go round.
impl SeededInput for Gen3VolumeInput {
    const RANDOMS: &'static [RandomInput<Self>] =
        &[RandomInput { random: Self::Random, seeds: &[Self::Seed(0), Self::Seed(1)], reuse: &[Self::Seed(0), Self::Seed(1)] }];
}

/// A light volume's `c_editable_property_base` ([`EditableProperty`]).
pub type Gen3VolumeProperty = EditableProperty<Gen3VolumeInput>;

impl Gen3VolumeProperty {
    fn read(holder: TagStruct<'_>, name: &str) -> Option<Self> {
        Self::unallocated(holder.descend(name)?)
    }

    /// What `postprocess` makes of one of the four properties worked out once
    /// per volume.
    fn per_volume(self) -> Self {
        Self { input: self.input.per_volume(), range: self.range.per_volume(), modifier: self.modifier.per_volume(), ..self }
    }

    /// Whether its value depends on an input that `is_one` of those asked for.
    pub(super) fn reads(&self, is_one: impl Fn(Gen3VolumeInput) -> bool) -> bool {
        is_one(self.input) || (self.function.is_ranged() && is_one(self.range)) || (self.adds.is_some() && is_one(self.modifier))
    }

    /// `get_uses_any_of_these_states` (tool 0x140DD1C30) for every state but
    /// the profile's place: never for a constant; else its input's, its
    /// range's when the function is ranged, and its modifier's when it has one.
    pub(super) fn reads_more_than_its_place(&self) -> bool {
        !self.function.is_constant() && self.reads(|input| input != Gen3VolumeInput::Percentile)
    }

    /// Whether every volume of its tag has the same value of it at the same
    /// place of the row, at any time. Stricter than the postprocess's
    /// question: a constant with a modifier follows the modifier.
    pub(super) fn is_a_row(&self) -> bool {
        !self.reads(|input| match input {
            Gen3VolumeInput::Percentile | Gen3VolumeInput::Random | Gen3VolumeInput::Invalid => false,
            Gen3VolumeInput::GameTime
            | Gen3VolumeInput::Age
            | Gen3VolumeInput::Seed(_)
            | Gen3VolumeInput::Lod
            | Gen3VolumeInput::EffectA
            | Gen3VolumeInput::EffectB => true,
        })
    }
}

/// The volume's own numbers, `real_internal_random_range`'s.
pub(super) fn volume_seeds(mut random: Random) -> [f32; SEEDS] {
    std::array::from_fn(|_| random.unit())
}

/// The eight properties of a `light_volumes` element.
pub(super) struct VolumeProperties {
    pub length: Gen3VolumeProperty,
    pub offset: Gen3VolumeProperty,
    pub density: Gen3VolumeProperty,
    pub profile_length: Gen3VolumeProperty,
    pub thickness: Gen3VolumeProperty,
    pub color: Gen3VolumeProperty,
    pub alpha: Gen3VolumeProperty,
    pub intensity: Gen3VolumeProperty,
}

impl VolumeProperties {
    /// As the tag has them.
    pub fn read(element: TagStruct<'_>) -> Option<Self> {
        let each = |name: &str| Gen3VolumeProperty::read(element, name);
        Some(Self {
            length: each("length")?,
            offset: each("offset")?,
            density: each("profile_density")?,
            profile_length: each("profile_length")?,
            thickness: each("profile_thickness")?,
            color: each("profile_color")?,
            alpha: each("profile_alpha")?,
            intensity: each("profile_intensity")?,
        })
    }

    pub fn all(&self) -> [&Gen3VolumeProperty; 8] {
        [
            &self.length,
            &self.offset,
            &self.density,
            &self.profile_length,
            &self.thickness,
            &self.color,
            &self.alpha,
            &self.intensity,
        ]
    }

    /// `brightness ratio`, as `postprocess` leaves it: with none given, what
    /// the functions themselves make of it. A tag older than the field has none
    /// either.
    pub fn brightness_ratio(&self, element: TagStruct<'_>) -> f32 {
        let given = element.real("brightness ratio");
        if given != 0.0 { given } else { self.alpha.peak_over_mean() * self.intensity.peak_over_mean() }
    }

    /// `postprocess`'s narrowed inputs and seeds. The four worked out once per
    /// volume keep no random, so only the others are given seeds; what the four
    /// name themselves counts as taken.
    pub fn postprocessed(self) -> Self {
        let mut done = Self {
            length: self.length.per_volume(),
            offset: self.offset.per_volume(),
            density: self.density.per_volume(),
            profile_length: self.profile_length.per_volume(),
            ..self
        };
        let mut every = [
            &mut done.length,
            &mut done.offset,
            &mut done.density,
            &mut done.profile_length,
            &mut done.thickness,
            &mut done.color,
            &mut done.alpha,
            &mut done.intensity,
        ];
        allocate_seeds(&mut every, SeedRule::AfterHighest, 0);
        done
    }
}
