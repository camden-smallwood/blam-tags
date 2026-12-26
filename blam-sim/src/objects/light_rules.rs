//! What the games' dynamic lights do differently (`GameRules::lights`): where
//! a light is listed, what a light that names no function shines by, which
//! ones are too dark to be made, and the numbers behind the priority options.
//!
//! How a cheap light falls off stands in its definition.

use crate::objects::light_locations::LightLocationRule;

/// One game's lights.
#[derive(Debug, Clone, Copy)]
pub struct LightRules {
    /// In which cluster a light is listed.
    pub location: LightLocationRule,
    /// Whether a light that casts shadows and stands in no cluster is listed in
    /// its owner's, as any other light is. Halo 2, Halo 3, ODST, Halo 4 and
    /// Halo 2 Anniversary leave such a light out.
    pub shadow_lights_fall_back: bool,
    /// What a light attached to an object gets as the input of a color that
    /// names no function. One that an effect's part made goes by its age over
    /// `destroy light after` where that is above 0; its reader divides.
    pub unnamed_color: UnnamedInput,
    /// The same for the intensity.
    pub unnamed_intensity: UnnamedInput,
    /// Whether a named input or range reads the object's function. Halo 4 and
    /// Halo 2 Anniversary look the name up on no object: input 0, range 0.5.
    pub names_are_read: bool,
    /// How dark a light must be not to be made, nor its flare.
    pub dark: DarkLight,
    /// A radius below this makes no light.
    pub least_radius: f32,
    /// What the lights of a weapon do that nobody holds, those of its effects
    /// too.
    pub loose_weapon: LooseWeapon,
    /// The priority of a light close by, by the option of `near priority`. One
    /// row: the game's tags have no such field. None: the game sorts no lights.
    pub near: &'static [f32],
    /// The same far away, by the option of `far priority`.
    pub far: &'static [f32],
    /// The power on the way from one to the other, by the option of
    /// `transition distance`.
    pub power: &'static [f32],
    /// Cheap lights a frame shows at most, the first ones of its list.
    pub cheap_lights: u16,
}

/// What stands in for a function that a light does not name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnnamedInput {
    /// The seconds since the light was made.
    Age,
    One,
    /// The game's clock.
    GameTime,
    /// One color, one intensity.
    NoFunction,
}

/// When a light is too dark to be made.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DarkLight {
    Never,
    /// Neither the diffuse nor the specular color's squared length is above it.
    SquaredLength(f32),
    /// No channel is above it.
    Channel(f32),
    /// The sum of the channels' sizes is not above it.
    Sum(f32),
}

impl DarkLight {
    /// Whether a light of `color` is bright enough for the game to make.
    pub fn lets(self, color: [f32; 3]) -> bool {
        match self {
            Self::Never => true,
            Self::SquaredLength(limit) => color.iter().map(|channel| channel * channel).sum::<f32>() > limit,
            Self::Channel(limit) => color.iter().any(|channel| *channel > limit),
            Self::Sum(limit) => color.iter().map(|channel| channel.abs()).sum::<f32>() > limit,
        }
    }
}

/// The lights of a weapon that nobody holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LooseWeapon {
    Shines,
    AlwaysDark,
    /// Dark but for an attachment that is forced always on.
    UnlessAlwaysOn,
}

impl LightRules {
    /// Halo CE sorts no lights and makes every one that its functions leave on.
    pub const HALO1: Self = Self {
        location: LightLocationRule::Owner,
        shadow_lights_fall_back: true,
        unnamed_color: UnnamedInput::NoFunction,
        unnamed_intensity: UnnamedInput::NoFunction,
        names_are_read: true,
        dark: DarkLight::Never,
        least_radius: 0.0,
        loose_weapon: LooseWeapon::Shines,
        near: &[],
        far: &[],
        power: &[],
        cheap_lights: u16::MAX,
    };

    pub const HALO2: Self = Self {
        location: LightLocationRule::PointThenOwner,
        shadow_lights_fall_back: false,
        // 0x9F7580, the radius with it.
        dark: DarkLight::SquaredLength(0.05),
        least_radius: 0.0001,
        ..Self::HALO1
    };

    pub const HALO3: Self = Self {
        location: LightLocationRule::PointThenOwnerThenContact,
        unnamed_color: UnnamedInput::Age,
        unnamed_intensity: UnnamedInput::Age,
        dark: DarkLight::Channel(0.08),
        least_radius: 0.0,
        // Sapien 0x140968990.
        loose_weapon: LooseWeapon::AlwaysDark,
        // `k_light_priority_near` (Ares `lights.cpp:305`, halo3.dll
        // 0x180F2C820), `k_light_priority_far` (0x180F2C850),
        // `k_light_priority_bias_power` (0x180F2C880).
        near: &[5.0, 20.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, -5.0],
        far: &[0.0, 10.0, 3.0, 2.0, 1.0, 0.5, 0.0, -0.5, -1.0, -2.0, -3.0, -10.0],
        power: &[1.0, 3.0, 1.7, 1.0, 0.6, 0.3],
        ..Self::HALO2
    };

    pub const ODST: Self = Self::HALO3;

    pub const REACH: Self = Self {
        shadow_lights_fall_back: true,
        unnamed_color: UnnamedInput::One,
        // Sapien 0x140D61670.
        dark: DarkLight::Channel(0.01),
        loose_weapon: LooseWeapon::UnlessAlwaysOn,
        // `light_prepare_for_window` (reach_tag_test 0x141A0B8A0, 0x141A0B8D0).
        // Reach's lights have no `transition distance`.
        near: &[4.0, 20.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, -5.0],
        far: &[-0.5, 10.0, 3.0, 2.0, 1.0, 0.5, 0.0, -0.5, -1.0, -2.0, -3.0, -10.0],
        power: &[1.0],
        // Sapien 0x140B71A30: the list takes no more, whatever is nearer.
        cheap_lights: 120,
        ..Self::HALO3
    };

    pub const HALO4: Self = Self {
        location: LightLocationRule::PointThenOwnerThenEnd,
        shadow_lights_fall_back: false,
        unnamed_color: UnnamedInput::NoFunction,
        unnamed_intensity: UnnamedInput::GameTime,
        names_are_read: false,
        // `light_color_too_dark` (X 0x829ECEE8).
        dark: DarkLight::Sum(0.0001),
        // halo4_tag_test 0x140E5EC90: numbers, no fields.
        near: &[5.0],
        far: &[0.0],
        power: &[1.0],
        cheap_lights: u16::MAX,
        ..Self::REACH
    };

    pub const H2A: Self = Self::HALO4;

    /// A game whose lights were not read: each is looked for in every way that
    /// needs nothing of the light, and none is left out.
    pub const PLAIN: Self = Self { location: LightLocationRule::PointThenOwnerThenContact, ..Self::HALO1 };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The priority options index the tables, so a table is as long as the
    /// options it is asked by: 12 and 6, or one row in a game without them.
    #[test]
    fn the_priority_tables_have_a_row_for_every_option() {
        for rules in [LightRules::HALO3, LightRules::ODST, LightRules::REACH] {
            assert_eq!((rules.near.len(), rules.far.len()), (12, 12));
        }
        assert_eq!(LightRules::HALO3.power.len(), 6);
        for rules in [LightRules::HALO4, LightRules::H2A] {
            assert_eq!((rules.near, rules.far, rules.power), (&[5.0][..], &[0.0][..], &[1.0][..]));
        }
    }
}
