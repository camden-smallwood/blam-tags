use blam_sim::decorators::decorator_rules::{DecoratorLodRule, DecoratorRules, InstanceEncoding};

#[derive(Clone, Copy, Debug)]
pub struct DecoratorDrawRules {
    pub placed: bool,
    pub lod: DecoratorLodRule,
    pub encoding: InstanceEncoding,
    pub fade: DecoratorFade,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecoratorFade {
    AlphaTest,
    Stipple,
    Blend,
}

impl DecoratorDrawRules {
    pub const HALO1: Self = Self::of(DecoratorRules::HALO1, DecoratorFade::AlphaTest);
    pub const HALO2: Self = Self { placed: true, ..Self::of(DecoratorRules::HALO2, DecoratorFade::Blend) };
    pub const HALO3: Self = Self::of(DecoratorRules::HALO3, DecoratorFade::AlphaTest);
    pub const ODST: Self = Self::of(DecoratorRules::ODST, DecoratorFade::AlphaTest);
    pub const REACH: Self = Self::of(DecoratorRules::REACH, DecoratorFade::Stipple);
    pub const HALO4: Self = Self::of(DecoratorRules::HALO4, DecoratorFade::Stipple);
    pub const H2A: Self = Self::of(DecoratorRules::H2A, DecoratorFade::Stipple);
    pub const PLAIN: Self = Self::of(DecoratorRules::PLAIN, DecoratorFade::AlphaTest);

    const fn of(rules: DecoratorRules, fade: DecoratorFade) -> Self {
        Self { placed: rules.placed, lod: rules.lod, encoding: rules.encoding, fade }
    }
}
