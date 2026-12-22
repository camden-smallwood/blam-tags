//! A Halo 4 level part's lit technique and its vertex records (Ares
//! `render/render_structure`; `render_cluster_mesh_part`, M 0x14088C6F0).

use blam_sim::geometry::geometry_definitions::LevelMesh;
use blam_sim::scenario::scenario_lightmap_halo4::Halo4Entry;

use crate::render_methods::render_method_submit_halo4::{H4_LEVEL_STRIDE, tangent_sign};

/// The technique a lit entry compiles as (`entry_point_enum` names, the
/// kit's `MAKE_TECHNIQUE` names); `None` for `vertex_color_lighting`, which
/// no kit material shader compiles (1-h4 §2.4).
pub fn entry_technique(entry: Halo4Entry) -> Option<&'static str> {
    Some(match entry {
        Halo4Entry::VertexColorLighting => return None,
        Halo4Entry::StaticPerPixel => "static_per_pixel",
        Halo4Entry::StaticPerPixelHybridRefinement => "static_per_pixel_hybrid_refinement",
        Halo4Entry::StaticPerPixelAnalytic => "static_per_pixel_analytic",
        Halo4Entry::StaticPerPixelAnalyticHybridRefinement => "static_per_pixel_analytic_hybrid_refinement",
        Halo4Entry::StaticPerPixelFloatingShadow => "static_per_pixel_floating_shadow",
        Halo4Entry::StaticPerVertex => "static_per_vertex",
        Halo4Entry::StaticProbe => "static_probe",
        Halo4Entry::StaticPerPixelFloatingShadowSimple => "static_per_pixel_floating_shadow_simple",
        Halo4Entry::StaticPerPixelSimple => "static_per_pixel_simple",
        Halo4Entry::StaticPerPixelAo => "static_per_pixel_ao",
        Halo4Entry::StaticPerVertexAo => "static_per_vertex_ao",
    })
}

/// What a level part's lit pass draws: the entry's technique, or for
/// `vertex_color_lighting` (no kit shader compiles it: by the code the part
/// keeps the clear colour) the chosen deviation, `static_probe` under the
/// default lighting (4-h4-digest.md section 4, "the un-lightmapped case").
/// A technique the material's shader lacks falls back the same way, and
/// the flag says so.
pub fn structure_technique(entry: Halo4Entry, has: &mut dyn FnMut(&str) -> bool) -> (&'static str, bool) {
    match entry_technique(entry) {
        Some(technique) if has(technique) => (technique, false),
        _ => ("static_probe", true),
    }
}
/// The w a level vertex's position carries: its raw `vertex color` red,
/// clamped to 0..1. The engine's raw-to-GPU writer (`rasterizer_vertex_write`,
/// midnight X360 `0x83ACD7C0`, `rasterizer_vertex_definitions.cpp`, called by
/// `add_vertex_buffer` from the `per mesh temporary` raw vertices) writes the
/// position register as `(position, saturate(raw[+84]))`, byte 84 being
/// `vertex color`'s first float. The material source reads it as the vertex
/// alpha before the deformer resets w (`deform.fxh` `apply_transform`:
/// `vertexColor = float4(1, 1, 1, vertex.position.w)`), and `VERTEX_ALPHA`
/// materials (`srf_blinn_detail_vertalpha`: z11_valhalla's waterfall) fade
/// their edges by it.
pub fn vertex_alpha(vertex: &blam_tags::render_model::RenderVertex) -> f32 {
    if let Some(w) = vertex_alpha_control::forced() {
        return w;
    }
    vertex.vert_color.i.clamp(0.0, 1.0)
}

/// A test's control: level vertices built with w 1 (every vertex opaque),
/// as before [`vertex_alpha`], on this thread only (a level loads on its
/// caller's thread).
pub mod vertex_alpha_control {
    #[cfg(any(test, feature = "test-support"))]
    thread_local! {
        static FORCED: std::cell::Cell<Option<f32>> = const { std::cell::Cell::new(None) };
    }

    /// The w this thread's level vertices are forced to, if any (a test's
    /// control).
    pub fn forced() -> Option<f32> {
        #[cfg(any(test, feature = "test-support"))]
        return FORCED.with(std::cell::Cell::get);
        #[cfg(not(any(test, feature = "test-support")))]
        None
    }

    /// Build (`true`) or stop building (`false`) this thread's level
    /// vertices with w 1.
    #[cfg(any(test, feature = "test-support"))]
    pub fn set_opaque(opaque: bool) {
        set_forced(opaque.then_some(1.0));
    }

    /// Build this thread's level vertices with w `w` (`None`: their own).
    #[cfg(any(test, feature = "test-support"))]
    pub fn set_forced(w: Option<f32>) {
        FORCED.with(|cell| cell.set(w));
    }
}

/// `mesh`'s vertices as [`h4_level_layout`](crate::render_methods::render_method_submit_halo4::h4_level_layout)
/// records: position with the vertex alpha in w ([`vertex_alpha`]), normal
/// with w 1, the texcoord, the second UV (the raw `texcoord1`, at
/// `TEXCOORD5`: materials read it as `texcoord.zw`; zero under the
/// test control `object_frame::second_uv_control`), the tangent with the
/// handedness in w, and the lightmap UV (`uvs` when an instance has its own,
/// `per_instance_lightmap_texcoords[i]`, else the mesh's).
pub fn level_vertices(mesh: &LevelMesh, uvs: Option<&[blam_tags::math::RealPoint2d]>) -> Vec<u8> {
    use crate::rasterizer::rasterizer_vertex_definitions::world_texcoord;
    // H4 / H2AMP Sapien 0x140C20940 / 0x140C1F5D0: the primary
    // coordinate on world vertices goes through a half2 before the VS.
    let world = mesh.vertex_type == blam_tags::render_model::MeshVertexType::World;
    let mut bytes = Vec::with_capacity(mesh.vertices.len() * H4_LEVEL_STRIDE as usize);
    for (index, v) in mesh.vertices.iter().enumerate() {
        let normal = [v.normal.i, v.normal.j, v.normal.k];
        let tangent = [v.tangent.i, v.tangent.j, v.tangent.k];
        let binormal = [v.binormal.i, v.binormal.j, v.binormal.k];
        let lightmap = uvs.and_then(|uvs| uvs.get(index)).map_or([v.lightmap_texcoord.x, v.lightmap_texcoord.y], |uv| [uv.x, uv.y]);
        let second = if crate::render::views::object_view_halo4::second_uv_control::zero() { [0.0; 2] } else { [v.texcoord1.x, v.texcoord1.y] };
        let base = [v.texcoord.x, v.texcoord.y];
        let base = if world { base.map(world_texcoord) } else { base };
        let values = [
            v.position.x,
            v.position.y,
            v.position.z,
            vertex_alpha(v),
            normal[0],
            normal[1],
            normal[2],
            1.0,
            base[0],
            base[1],
            second[0],
            second[1],
            tangent[0],
            tangent[1],
            tangent[2],
            tangent_sign(normal, tangent, binormal),
            lightmap[0],
            lightmap[1],
        ];
        for value in values {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::render::lighting_interface_halo4::cluster_entry;

    /// A level vertex carries its raw second UV (`RenderVertex::texcoord1`) at
    /// `TEXCOORD5`, offset 40, beside the texcoord at 32. The control: under
    /// `second_uv_control`, zero there, as before.
    #[test]
    fn level_vertices_carry_the_raw_second_uv() {
        use blam_sim::geometry::geometry_definitions::LevelMesh;
        use blam_tags::render_model::RenderVertex;
        use blam_tags::math::RealPoint2d;
        use crate::render::views::object_view_halo4::second_uv_control;
        let vertex = RenderVertex { texcoord: RealPoint2d { x: 0.5001, y: 0.24999 }, texcoord1: RealPoint2d { x: 3.5, y: -0.75 }, ..RenderVertex::default() };
        let mut mesh = LevelMesh { mesh: blam_tags::render_model::RenderMesh { vertices: vec![vertex], ..Default::default() }, ..LevelMesh::default() };
        let float = |bytes: &[u8], at: usize| f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        let bytes = level_vertices(&mesh, None);
        assert_eq!(bytes.len(), H4_LEVEL_STRIDE as usize);
        assert_eq!((float(&bytes, 32), float(&bytes, 36)), (0.5, 0.25), "the texcoord");
        assert_eq!((float(&bytes, 40), float(&bytes, 44)), (3.5, -0.75), "the raw second UV");
        mesh.vertex_type = blam_tags::render_model::MeshVertexType::Rigid;
        let rigid = level_vertices(&mesh, None);
        assert_eq!((float(&rigid, 32), float(&rigid, 36)), (0.5001, 0.24999), "rigid UVs use normalized bounds, not half precision");
        second_uv_control::set_zero(true);
        let control = level_vertices(&mesh, None);
        second_uv_control::set_zero(false);
        assert_eq!((float(&control, 40), float(&control, 44)), (0.0, 0.0), "control: the zero second UV");
    }

    /// Every lit entry names a kit technique but vertex colour lighting,
    /// which takes the deviation; a technique the shader lacks does too (the
    /// control: one it has is kept).
    #[test]
    fn entries_name_techniques_or_take_the_deviation() {
        assert_eq!(entry_technique(Halo4Entry::StaticPerPixelFloatingShadow), Some("static_per_pixel_floating_shadow"));
        assert_eq!(entry_technique(Halo4Entry::VertexColorLighting), None);
        assert_eq!(structure_technique(Halo4Entry::VertexColorLighting, &mut |_| true), ("static_probe", true));
        assert_eq!(structure_technique(Halo4Entry::StaticPerVertex, &mut |t| t == "static_per_vertex"), ("static_per_vertex", false));
        assert_eq!(structure_technique(Halo4Entry::StaticPerVertex, &mut |_| false), ("static_probe", true));
        assert_eq!(cluster_entry(true, false), Halo4Entry::StaticPerPixel);
        assert_eq!(cluster_entry(true, true), Halo4Entry::StaticPerVertex);
        assert_eq!(cluster_entry(false, false), Halo4Entry::VertexColorLighting);
    }
}
