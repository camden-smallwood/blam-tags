//! Reach's water (Ares `render/render_water.cpp`, `c_water_renderer`): which
//! parts are water, and the record of a water triangle. MCC's Reach draws
//! water instanced instead of tessellating it on the GPU as Halo 3 does.
//!
//! - `c_water_renderer::render_water` 0x140810560, its part function
//!   0x140811200: stream 0 is one 168-byte record a triangle, stream 1 the
//!   renderer's barycentric patch ([`super::water::water_patch`] of 15 rows),
//!   stream 2 is 24 bytes a triangle; `DrawIndexedInstanced(675, index count
//!   / 3)`, vertex type 18 (`water`). [`water_records_reach`] puts streams 0
//!   and 2 behind each other.
//! - In loose tags tool's `create_mesh_water_vertex_buffer` (0x140B168C0,
//!   `geometry/geometry_definitions.cpp`) makes the records: for the mesh's
//!   first `water indices start` count parts, each asserted a water surface,
//!   every index `i` of the part takes the raw vertex at
//!   `raw indices[index start + i]` and the `base texcoord` of the raw water
//!   vertex at `raw water indices[water indices start[part] + i]`.
//!   It refuses a mesh without 16-bit `raw indices` ("more than 64K vertices").

use blam_tags::render_geometry::{VertexFormat, VertexTable};

use super::water::{ListedParts, MissingCorner, RawVertexValue, WaterCorner, WaterPart, WaterRecords, WaterRules, batch_records, element, push_floats, push_mesh_corner};

pub(super) const REACH: WaterRules = WaterRules {
    listed: ListedParts::Started,
    missing: MissingCorner::ZeroHalf,
    narrow_indices_only: true,
    clusters_only: false,
    material_decides: false,
    raw: RawVertexValue::Binormal,
};

/// `s_vertex_type_water_shading` under `PC_WATER_TESSELLATION` (kit
/// `shaders\water\water.hlsl`) without its barycentric weights, which are
/// `TEXCOORD3`.
static RECORD: VertexTable = VertexTable {
    stride: 192,
    elements: &[
        element("POSITION0", VertexFormat::Float32x4, 0),
        element("POSITION1", VertexFormat::Float32x4, 16),
        element("POSITION2", VertexFormat::Float32x4, 32),
        element("POSITION3", VertexFormat::Float32x4, 48),
        element("POSITION4", VertexFormat::Float32x4, 64),
        element("POSITION5", VertexFormat::Float32x4, 80),
        element("POSITION6", VertexFormat::Float32x4, 96),
        element("POSITION7", VertexFormat::Float32x4, 112),
        element("TEXCOORD0", VertexFormat::Float32x4, 128),
        element("TEXCOORD1", VertexFormat::Float32x4, 144),
        element("TEXCOORD2", VertexFormat::Float32x2, 160),
        element("NORMAL0", VertexFormat::Float32x4, 168),
        element("NORMAL1", VertexFormat::Float32x2, 184),
    ],
};

/// 192 bytes a triangle: for each corner position, texcoord, tangent,
/// binormal, lightmap texcoord and the number of its vertex (42 floats), then
/// each corner's `base texcoord` (6 floats).
pub fn water_records_reach(part: &WaterPart) -> WaterRecords {
    water_batch_reach(&part.triangles)
}

/// Pack a borrowed draw batch directly from the assembled water surface.
pub fn water_batch_reach(triangles: &[[WaterCorner; 3]]) -> WaterRecords {
    batch_records(triangles, &RECORD, |triangle, out| {
        for corner in triangle {
            push_mesh_corner(out, corner);
            push_floats(out, &[corner.vertex_index as f32]);
        }
        for corner in triangle {
            push_floats(out, &corner.base_texcoord[..2]);
        }
    })
}

/// Where the water vertex shader puts a patch vertex on a triangle before the
/// waves (`barycentric_interpolate`: corner 1 takes `z`, corner 2 `y`, corner
/// 3 `x`). The origin for a triangle the part does not have.
pub fn reach_water_vertex_position(part: &WaterPart, triangle: usize, barycentric: [f32; 3]) -> [f32; 3] {
    let Some([a, b, c]) = part.triangles.get(triangle) else { return [0.0; 3] };
    let [x, y, z] = barycentric;
    std::array::from_fn(|axis| a.position[axis] * z + b.position[axis] * y + c.position[axis] * x)
}

#[cfg(test)]
mod tests {
    use super::super::water::CORNER_BC;
    use super::super::water::tests::{assert_covers, floats, numbered_part};
    use super::*;

    #[test]
    fn the_record_holds_the_corners_then_their_base_texcoords() {
        let records = water_records_reach(&numbered_part());
        assert_eq!((records.triangles, records.data.bytes().len()), (1, 192));
        assert_covers(records.table);
        let floats = floats(&records.data);
        // Position, texcoord, tangent, binormal, lightmap texcoord, vertex.
        assert_eq!(floats[14..28], [100.0, 101.0, 102.0, 103.0, 104.0, 108.0, 109.0, 110.0, 111.0, 112.0, 113.0, 114.0, 115.0, 123.0]);
        assert_eq!(floats[42..], [16.0, 17.0, 116.0, 117.0, 216.0, 217.0]);
    }

    #[test]
    fn a_patch_corner_lies_on_its_corner() {
        let part = numbered_part();
        for (k, weights) in CORNER_BC.into_iter().enumerate() {
            assert_eq!(reach_water_vertex_position(&part, 0, weights), part.triangles[0][k].position);
        }
        assert_eq!(reach_water_vertex_position(&part, 1, CORNER_BC[0]), [0.0; 3]);
    }
}
