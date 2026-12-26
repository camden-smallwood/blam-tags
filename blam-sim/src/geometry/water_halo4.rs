//! The water of Halo 4 and Halo 2 Anniversary: which parts are water, and the
//! records of a water triangle. Addresses are `halo4_tag_test.exe`'s.
//!
//! # The triangle buffer
//!
//! For a mesh whose `water indices start` is not empty, the render geometry's
//! build (0x1404E3F80, 0x1404E2C60, 0x1404E0DB0) writes one 192-byte
//! `s_water_in_triangle` a triangle over the mesh's first `water indices
//! start` count parts, each asserted `is water surface`. A corner is the raw
//! vertex `raw indices[index start + i]` (`raw indices32` when it holds any)
//! and the `base texcoord` of `raw water vertices[raw water indices[water
//! indices start[part] + i]]`; `wscl` is the raw vertex's `vertex color.x`.
//! The build keeps a box a part, grown by 0.15 in z, that the water renderer
//! culls by.
//!
//! # Which parts draw
//!
//! `c_water_renderer::update_water_structure_part_list` (0x1408A18B0) walks
//! the visible clusters and takes every part of a cluster's mesh whose
//! material is water ([`halo4_material_is_water`]). It tests no part flag; the
//! buffer holds only the parts above, so a water material on another part has
//! no triangles.
//!
//! # The draw
//!
//! `c_water_renderer::render_water` (0x1408A0010) has the compute pass
//! `WaterTessellationCS` read [`water_records_halo4`] and turn each visible
//! triangle into 1, 4, 16 or 64, three `s_water_render_vertex_out` of 64 bytes
//! each. The material's entry 2 then reads them by `SV_VertexID`.

use blam_tags::render_geometry::GeometryBuffer;
use blam_tags_definitions::runtime::TagReference;

use super::water::{ListedParts, MissingCorner, RawVertexValue, WaterCorner, WaterPart, WaterRules, push_floats};
use crate::tag_files::Tags;

pub(super) const HALO4: WaterRules = WaterRules {
    listed: ListedParts::Started,
    missing: MissingCorner::ZeroCorner,
    narrow_indices_only: false,
    clusters_only: true,
    material_decides: true,
    raw: RawVertexValue::Color,
};

/// 48 floats a triangle by component, for a storage buffer
/// (`s_water_in_triangle`, `water_types_dx11.fxh`; the build's offsets
/// 0x1404E0DB0): `pos[3]` at byte 0, `tex[3]` 36, `nml[3]` 60, `tan[3]` 96,
/// `btex[3]` 132, `lmtex[3]` 156, `wscl[3]` 180.
pub fn water_records_halo4(part: &WaterPart) -> GeometryBuffer {
    let mut bytes = Vec::with_capacity(192 * part.triangles.len());
    for triangle in part.triangles.iter() {
        let mut each = |values: fn(&WaterCorner) -> &[f32]| {
            for corner in triangle {
                push_floats(&mut bytes, values(corner));
            }
        };
        each(|corner| &corner.position);
        each(|corner| &corner.texcoord);
        each(|corner| &corner.normal);
        each(|corner| &corner.tangent);
        each(|corner| &corner.base_texcoord[..2]);
        each(|corner| &corner.lightmap_texcoord);
        each(|corner| std::slice::from_ref(&corner.water_scale));
    }
    GeometryBuffer::new(bytes)
}

/// `GetMaterialIsWater` (0x1408AAEE0) for a `material`: the flags of its
/// `material shader` hold `is_water`. A tag that cannot be read is not water,
/// with a note.
pub fn halo4_material_is_water(tags: &Tags, material: &TagReference) -> bool {
    let Some(material) = tags.noted(tags.raw(material)) else { return false };
    let root = material.root();
    let Some(shader) = root.reference("material shader") else { return false };
    tags.noted(tags.raw(shader)).is_some_and(|shader| shader.root().has_flag("flags", "is_water"))
}

#[cfg(test)]
mod tests {
    use super::super::water::tests::{floats, numbered_part};
    use super::*;

    /// The build's byte offsets (0x1404E0DB0). An array of corners would have
    /// corner 1's normal where the second texcoord lies.
    #[test]
    fn the_triangle_record_is_ordered_by_component() {
        let record = floats(&water_records_halo4(&numbered_part()));
        assert_eq!(record.len(), 48);
        assert_eq!(record[..9], [0.0, 1.0, 2.0, 100.0, 101.0, 102.0, 200.0, 201.0, 202.0]);
        assert_eq!(record[36 / 4..60 / 4], [3.0, 4.0, 103.0, 104.0, 203.0, 204.0]);
        assert_eq!(record[60 / 4..60 / 4 + 3], [5.0, 6.0, 7.0]);
        assert_eq!(record[96 / 4..96 / 4 + 3], [8.0, 9.0, 10.0]);
        assert_eq!(record[132 / 4..156 / 4], [16.0, 17.0, 116.0, 117.0, 216.0, 217.0]);
        assert_eq!(record[156 / 4..180 / 4], [14.0, 15.0, 114.0, 115.0, 214.0, 215.0]);
        assert_eq!(record[180 / 4..], [22.0, 122.0, 222.0]);
    }
}
