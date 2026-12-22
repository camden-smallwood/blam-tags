//! Halo 2's decorators' and Halo CE's detail objects' placements beside the
//! model's vertices: what their vertex shaders read that the model's own
//! vertex does not carry. No Ares counterpart.
//!
//! Halo 2's cache builder writes a quad's corners at its placement, each with
//! its offset from it and its axis (`sub_6B1770`: `va_billboard_offset` and
//! `va_billboard_axis`), and the vertex shader turns them to the eye. Halo
//! CE's detail objects keep their place, color, and frame, type and corner
//! as a second color (`d3dve_detail_object`). The model's own vertices hold
//! the corners baked for Solid and Textured; the shaders' `POSITION0` reads
//! the placement from here instead.

/// One vertex of the stream.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DecoratorStreamVertex {
    /// `POSITION0`: a quad's or detail object's placement, else the vertex
    /// where it lies.
    pub origin: [f32; 3],
    /// `COLOR0`: a sprite's, decal's or detail object's color, as the game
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
