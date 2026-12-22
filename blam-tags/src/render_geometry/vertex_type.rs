//! [`MeshVertexType`] — a stable Rust enum covering every variant
//! the schema's `mesh_vertex_type_definition` enum (and its
//! cross-game cousins) declares.
//!
//! Different games / builds assign different integer indices to the
//! same logical format, but the option *names* are stable. The
//! canonical way to resolve a mesh's vertex type is:
//!
//! 1. Read the integer enum value off the mesh (`mesh.vertex_type`).
//! 2. Look up that value in the layout's enum-option string table
//!    (handled by [`crate::tag_files::tag_groups::TagStruct::read_enum_name`]).
//! 3. Pass the resolved string to `MeshVertexType::from_schema_name`.
//!
//! Step #2 is what makes the resolution robust to per-build index
//! shuffling: we always go through the schema's name table.
//!
//! The vertex types carry no stride: the on-disk vertex buffer
//! descriptor's `stride` field is authoritative, for the PRT stream too.

// One enum per schema option list: these are the `typed_enums`-style types
// `render_model` reads its meshes with, re-exported under the names this
// module has always used. Two copies used to disagree (one aliased "skinned
// compressed" to "skinned uncompressed", which the decoder needs apart; each
// lacked options the other had).
pub use crate::render_model::{MeshVertexType, PrtVertexType as MeshPrtVertexType};

use super::render_geometry::Transfer;
use crate::render_model::PrtVertexType;

impl Transfer {
    /// `None`: the mesh has no transfer data.
    pub fn of(prt: PrtVertexType) -> Option<Self> {
        match prt {
            PrtVertexType::None => None,
            PrtVertexType::Ambient => Some(Self::Ambient),
            PrtVertexType::Linear => Some(Self::Linear),
            PrtVertexType::Quadratic => Some(Self::Quadratic),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::typed_enums::SchemaEnum;

    #[test]
    fn rigid_compressed_round_trips_through_schema_name() {
        let name = MeshVertexType::RigidCompressed.schema_name();
        assert_eq!(name, "rigid compressed");
        assert_eq!(MeshVertexType::from_schema_name(name), Some(MeshVertexType::RigidCompressed));
    }

    #[test]
    fn position_only_vs_position_only_alt_are_distinct() {
        assert_eq!(MeshVertexType::from_schema_name("position only"), Some(MeshVertexType::PositionOnly));
        assert_eq!(MeshVertexType::from_schema_name("position_only"), Some(MeshVertexType::PositionOnlyUnderscore));
    }

    /// Skinned compressed is its own 24-byte format, distinct from skinned
    /// uncompressed, and the union covers every game's options.
    #[test]
    fn skinned_compressed_is_not_an_alias_and_every_option_resolves() {
        assert_eq!(
            MeshVertexType::from_schema_name("skinned compressed"),
            Some(MeshVertexType::SkinnedCompressed)
        );
        assert_eq!(
            MeshVertexType::from_schema_name("skinned uncompressed"),
            Some(MeshVertexType::SkinnedUncompressed)
        );
        for name in ["contrail", "beam", "bink", "unused0", "unused1"] {
            assert!(MeshVertexType::from_schema_name(name).is_some(), "{name}");
        }
    }

    #[test]
    fn unknown_returns_none() {
        assert_eq!(MeshVertexType::from_schema_name("totally fake"), None);
    }
}
