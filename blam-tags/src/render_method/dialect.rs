//! Which game's shader dialect a render method speaks.

/// Whose frame a material is lit and drawn in: Halo 3's (and ODST's),
/// Reach's or Halo 4's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gen3Dialect {
    Halo3,
    Reach,
    /// Halo 4's materials: translated from their own sources (blam-shade's
    /// `shader_compiler::material_shader_halo4`), never through a render
    /// method definition's.
    Halo4,
}

/// Whose tool lays out a render method's sources: Halo 3's (and ODST's) or
/// Reach's. Halo 4 has materials, not render methods, so it has none.
/// Halo 3's, the base, where a reader names none
/// ([`RenderMethodDefinition::from_struct`](super::RenderMethodDefinition::from_struct)).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum RenderMethodDialect {
    #[default]
    Halo3,
    Reach,
}

impl From<RenderMethodDialect> for Gen3Dialect {
    fn from(dialect: RenderMethodDialect) -> Self {
        match dialect {
            RenderMethodDialect::Halo3 => Self::Halo3,
            RenderMethodDialect::Reach => Self::Reach,
        }
    }
}
