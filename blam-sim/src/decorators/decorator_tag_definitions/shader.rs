//! The explicit shader a set's `render shader` chooses, by the option's name.

use blam_tags::TagStruct;
use blam_tags::game::GameId;

use crate::decorators::decorator_lod_reach::has_four_levels;

/// A `render shader` option. Halo 3 and ODST name six; Reach renamed them and
/// added a seventh, and the same position means a different shader: Halo 3's
/// third is `still + no lights`, Reach's `solid mesh + dynamic lights`. Each
/// name is its own variant, so neither is mistaken for the other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecoratorShader {
    /// Halo 3's `decorator_default`.
    WindDynamicLights,
    /// Halo 3's `decorator_no_wind`.
    StillDynamicLights,
    /// Halo 3's `decorator_static`.
    StillNoLights,
    /// Halo 3's `decorator_sun`.
    StillSunLight,
    /// Halo 3's `decorator_wavy`.
    WavyDynamicLights,
    /// Halo 3's `decorator_shaded`.
    ShadedDynamicLights,
    /// Reach's and Halo 4's `decorator_wind_billboard`.
    BillboardWindDynamicLights,
    /// Reach's and Halo 4's `decorator_static_billboard`.
    BillboardDynamicLights,
    /// Reach's and Halo 4's `decorator_mesh`.
    SolidMeshDynamicLights,
    /// Reach's and Halo 4's `decorator_far_object`.
    SolidMesh,
    /// Reach's and Halo 4's `decorator_underwater`.
    UnderwaterDynamicLights,
    /// Reach's and Halo 4's `decorator_volume`.
    VolumetricBillboardDynamicLights,
    /// Reach's and Halo 4's `decorator_wind_volume`.
    VolumetricBillboardWindDynamicLights,
}

/// The options of Halo 3 and ODST, in the order of their layouts.
const HALO3: [(&str, DecoratorShader); 6] = [
    ("wind + dynamic lights", DecoratorShader::WindDynamicLights),
    ("still + dynamic lights", DecoratorShader::StillDynamicLights),
    ("still + no lights", DecoratorShader::StillNoLights),
    ("still + sun light only", DecoratorShader::StillSunLight),
    ("wavy + dynamic lights", DecoratorShader::WavyDynamicLights),
    ("shaded + dynamic lights", DecoratorShader::ShadedDynamicLights),
];

/// The options from Reach on, which are Halo 3's six under other names and a
/// seventh.
const REACH: [(&str, DecoratorShader); 7] = [
    ("billboard + wind + dynamic lights", DecoratorShader::BillboardWindDynamicLights),
    ("billboard + dynamic lights", DecoratorShader::BillboardDynamicLights),
    ("solid mesh + dynamic lights", DecoratorShader::SolidMeshDynamicLights),
    ("solid mesh", DecoratorShader::SolidMesh),
    ("underwater + dynamic lights", DecoratorShader::UnderwaterDynamicLights),
    ("volumetric billboard + dynamic lights", DecoratorShader::VolumetricBillboardDynamicLights),
    ("volumetric billboard + wind + dynamic lights", DecoratorShader::VolumetricBillboardWindDynamicLights),
];

/// The options `game`'s sets have.
fn options(game: Option<GameId>) -> &'static [(&'static str, DecoratorShader)] {
    if has_four_levels(game) { &REACH } else { &HALO3 }
}

impl DecoratorShader {
    /// What `render shader` of `set` names, one of `game`'s own options: a set
    /// Reach saved before it renamed them has Halo 3's names and Reach's
    /// shaders. An older layout has no such field: the load step leaves it 0,
    /// the first option. `None` for a value that is no option.
    pub(super) fn of_set(set: &TagStruct<'_>, game: Option<GameId>) -> Option<Self> {
        let options = options(game);
        let Some(field) = set.field("render shader") else { return Some(Self::first_option(game)) };
        let stored = u32::try_from(field.enum_index()?).ok()?;
        options.iter().find(|(name, _)| field.option_index(name) == Some(stored)).map(|(_, shader)| *shader)
    }

    /// The game's first option.
    pub(super) fn first_option(game: Option<GameId>) -> Self {
        if has_four_levels(game) { Self::BillboardWindDynamicLights } else { Self::WindDynamicLights }
    }

    /// The explicit shader its game's `rasterizer_globals` name for it,
    /// compiled from source: Halo 3's and ODST's `get_decorator_explicit_shader`
    /// returns their table's 47, 70, 71, 72, 73 and 82; Reach's adds 164.
    pub fn source_file(self) -> &'static str {
        match self {
            Self::WindDynamicLights => "decorator_default",
            Self::StillDynamicLights => "decorator_no_wind",
            Self::StillNoLights => "decorator_static",
            Self::StillSunLight => "decorator_sun",
            Self::WavyDynamicLights => "decorator_wavy",
            Self::ShadedDynamicLights => "decorator_shaded",
            Self::BillboardWindDynamicLights => "decorator_wind_billboard",
            Self::BillboardDynamicLights => "decorator_static_billboard",
            Self::SolidMeshDynamicLights => "decorator_mesh",
            Self::SolidMesh => "decorator_far_object",
            Self::UnderwaterDynamicLights => "decorator_underwater",
            Self::VolumetricBillboardDynamicLights => "decorator_volume",
            Self::VolumetricBillboardWindDynamicLights => "decorator_wind_volume",
        }
    }

    /// Whether its shader is built with `DECORATOR_WIND` or `DECORATOR_WAVY`,
    /// which move it on the clock.
    pub fn moves(self) -> bool {
        matches!(
            self,
            Self::WindDynamicLights
                | Self::WavyDynamicLights
                | Self::BillboardWindDynamicLights
                | Self::UnderwaterDynamicLights
                | Self::VolumetricBillboardWindDynamicLights
        )
    }

    /// Whether the wind sways it: its shader is built with `DECORATOR_WIND`.
    pub fn moves_in_the_wind(self) -> bool {
        matches!(
            self,
            Self::WindDynamicLights
                | Self::BillboardWindDynamicLights
                | Self::VolumetricBillboardWindDynamicLights
        )
    }

    /// The option's name.
    pub fn name(self) -> &'static str {
        HALO3.iter().chain(&REACH).find(|(_, shader)| *shader == self).map_or("", |(name, _)| name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each game's first option is the first of its layout, which a set
    /// without the field reads as.
    #[test]
    fn the_first_option_opens_each_games_list() {
        for game in [None, Some(GameId::Halo3), Some(GameId::Halo3Odst), Some(GameId::HaloReach), Some(GameId::Halo4)] {
            let first = DecoratorShader::first_option(game);
            assert_eq!(options(game).first(), Some(&(first.name(), first)), "{game:?}");
        }
    }
}
