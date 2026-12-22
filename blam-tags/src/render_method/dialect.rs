//! Which game's shader dialect a render method speaks.

use serde::{Deserialize, Serialize};

/// Whose sources and rules a shader follows: Halo 3's (and ODST's), Reach's
/// or Halo 4's (and Halo 2 Anniversary's). Halo 3's, the base, where a reader
/// names none
/// ([`RenderMethodDefinition::from_struct`](super::RenderMethodDefinition::from_struct)).
/// The rules for the `blend_mode` option stand with the bake: `mode_index`
/// and `resolve`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Gen3Dialect {
    #[default]
    Halo3,
    Reach,
    /// Has materials, no render methods: translated from their own sources,
    /// never through a render method definition's.
    Halo4,
}
