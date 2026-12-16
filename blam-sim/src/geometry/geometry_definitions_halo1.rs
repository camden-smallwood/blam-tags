//! Halo CE level geometry: the uncompressed vertices (56 bytes) and their
//! lightmap stream (20 bytes). No Ares counterpart. Owned by package E-B.
//!
//! A material's `uncompressed vertices` is `count0 × 56` bytes of rendered
//! vertices (position, normal, binormal, tangent: float3 each; texcoord
//! float2) followed by `count1 × 20` bytes of lightmap vertices (incident
//! radiosity float3, lightmap texcoord float2). The game accepts exactly
//! `count0×56 + count0×20` or `count0×56` (MCC
//! `structure_bsp_material_postprocess_vertex_buffers` `0x8905B0`, error
//! "postprocess: structure vertices are %ld bytes but should be %ld or %ld
//! bytes"). The blob keeps little-endian floats inside the otherwise
//! big-endian tag (1-ce §2.2). The compressed blob is not read by MCC.

use blam_tags::math::{RealPoint2d, RealPoint3d, RealVector3d};

use blam_tags::render_model::RenderVertex;

/// Bytes a rendered vertex.
pub const RENDERED_VERTEX_SIZE: usize = 56;
/// Bytes a lightmap vertex.
pub const LIGHTMAP_VERTEX_SIZE: usize = 20;

/// How a material's blob is laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlobLayout {
    /// Rendered and lightmap vertices.
    WithLightmap,
    /// Rendered vertices only.
    RenderedOnly,
    /// A size the game refuses at postprocess.
    Refused,
}

/// The layout the game's postprocess accepts for `count` vertices and a
/// blob of `len` bytes.
pub fn blob_layout(count: usize, len: usize) -> BlobLayout {
    if len == count * (RENDERED_VERTEX_SIZE + LIGHTMAP_VERTEX_SIZE) {
        BlobLayout::WithLightmap
    } else if len == count * RENDERED_VERTEX_SIZE {
        BlobLayout::RenderedOnly
    } else {
        BlobLayout::Refused
    }
}

fn f32_at(blob: &[u8], at: usize) -> f32 {
    f32::from_le_bytes([blob[at], blob[at + 1], blob[at + 2], blob[at + 3]])
}

/// Vertex `v` of a material's blob. The texcoord is as stored (V down, as
/// the game samples it). [`RenderVertex::vert_color`] is the lightmap vertex's
/// incident radiosity vector, not unit length (its squared length is the
/// "radiosity accuracy", 1-ce §3.3); zero with no lightmap stream.
pub fn blob_vertex(blob: &[u8], count: usize, layout: BlobLayout, v: usize) -> RenderVertex {
    let o = v * RENDERED_VERTEX_SIZE;
    let f = |k: usize| f32_at(blob, o + 4 * k);
    let mut out = RenderVertex {
        position: RealPoint3d { x: f(0), y: f(1), z: f(2) },
        normal: RealVector3d { i: f(3), j: f(4), k: f(5) },
        binormal: RealVector3d { i: f(6), j: f(7), k: f(8) },
        tangent: RealVector3d { i: f(9), j: f(10), k: f(11) },
        texcoord: RealPoint2d { x: f(12), y: f(13) },
        ..RenderVertex::default()
    };
    if layout == BlobLayout::WithLightmap {
        let l = count * RENDERED_VERTEX_SIZE + v * LIGHTMAP_VERTEX_SIZE;
        let g = |k: usize| f32_at(blob, l + 4 * k);
        out.vert_color = RealVector3d { i: g(0), j: g(1), k: g(2) };
        out.lightmap_texcoord = RealPoint2d { x: g(3), y: g(4) };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_follow_the_postprocess_rule() {
        assert_eq!(blob_layout(10, 760), BlobLayout::WithLightmap);
        assert_eq!(blob_layout(10, 560), BlobLayout::RenderedOnly);
        // The disagreeing case: any other size is refused.
        assert_eq!(blob_layout(10, 561), BlobLayout::Refused);
    }

    #[test]
    fn a_vertex_reads_little_endian() {
        let mut blob = vec![0u8; 76];
        blob[0..4].copy_from_slice(&86.204f32.to_le_bytes());
        blob[56 + 12..56 + 16].copy_from_slice(&0.811f32.to_le_bytes());
        let v = blob_vertex(&blob, 1, BlobLayout::WithLightmap, 0);
        assert_eq!(v.position.x, 86.204);
        assert_eq!(v.lightmap_texcoord.x, 0.811);
        let v = blob_vertex(&blob, 1, BlobLayout::RenderedOnly, 0);
        assert_eq!(v.lightmap_texcoord.x, 0.0);
    }
}
