//! The dx9 games' per-vertex streams beside a model's vertices: a Halo 2
//! decorator's or Halo CE detail object's placement, as one vertex of the
//! stream. No Ares counterpart.

use crate::models::models::LoadedRenderModel;
use crate::models::render_models::VertexStream;
use crate::models::render_models::VertexStreamKind;

/// One vertex of the stream.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DecoratorStreamVertex {
    /// `POSITION0`: a quad's or detail object's placement, else the vertex
    /// where it lies.
    pub origin: [f32; 3],
    /// `COLOR0`: a sprite's, decal's or detail object's colour, as the game
    /// bakes it.
    pub color: [f32; 4],
    /// Halo 2's `TEXCOORD4`, a quad's corner's offset from its placement; Halo
    /// CE's `COLOR1`, a detail object's frame, type and corner over 255.
    pub offset: [f32; 3],
    /// Halo 2's `TEXCOORD5`: an axis-rotating quad's axis.
    pub axis: [f32; 3],
}

// Its layout: `repr(C)`, thirteen `f32`s at their natural alignment, nothing
// between or after them (the size is checked below).
const _: () = assert!(std::mem::size_of::<DecoratorStreamVertex>() == 13 * 4);

// Halo 2's decorators' and Halo CE's detail objects' placements beside the
// model's vertices: what their vertex shaders read that the model's own
// vertex does not carry.
//
// Halo 2's cache builder writes a quad's corners at its placement, each with
// its offset from it and its axis (`sub_6B1770`: `va_billboard_offset` and
// `va_billboard_axis`), and the vertex shader turns them to the eye. Halo
// CE's detail objects keep their place, colour, and frame, type and corner
// as a second colour (`d3dve_detail_object`). The model's own vertices
// hold the corners baked for Solid and Textured; the shaders' `POSITION0`
// reads the placement from here instead.


/// The stream, on a Halo 2 decorator set's or Halo CE detail object
/// collection's preview.
pub struct DecoratorStream;

impl VertexStream for DecoratorStream {
    fn kind(&self) -> VertexStreamKind {
        VertexStreamKind::Decorator
    }

    fn present(&self, preview: &LoadedRenderModel) -> bool {
        !preview.decorator_stream.is_empty()
    }

    fn pad(&self, preview: &mut LoadedRenderModel, count: usize) {
        if !preview.decorator_stream.is_empty() {
            let padded = preview.decorator_stream.len() + count;
            preview
                .decorator_stream
                .resize(padded, DecoratorStreamVertex::default());
        }
    }
}

/// Halo 2's PRT clusters and weights, beside the model's vertices.
pub struct H2PrtStream;

impl crate::models::render_models::VertexStream for H2PrtStream {
    fn kind(&self) -> crate::models::render_models::VertexStreamKind {
        crate::models::render_models::VertexStreamKind::Dx9Prt
    }

    fn present(&self, preview: &crate::models::models::LoadedRenderModel) -> bool {
        preview.h2.prt.is_some()
    }

    /// Halo 2 lights its PRT clusters model-wide: what is added has none.
    fn pad(&self, preview: &mut crate::models::models::LoadedRenderModel, count: usize) {
        if let Some(prt) = preview.h2.prt.as_mut() {
            prt.pad(count);
        }
    }
}
