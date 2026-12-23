//! Parse a `render_geometry_api_resource_definition` from the
//! fixed-up control_data bytes of an xsync resource.
//!
//! The on-disk layout (Halo 4 X360 monolithic, BE) is the C++
//! struct memory dump:
//!
//! ```text
//! struct s_render_geometry_api_resource {
//!     tag_block<vertex_buffers_block>        pc_vertex_buffers;   // 12 B
//!     tag_block<index_buffers_block>         pc_index_buffers;    // 12 B
//!     tag_block<render_vertex_buffer_block>  xenon_vertex_buffers;// 12 B
//!     tag_block<render_index_buffer_block>   xenon_index_buffers; // 12 B
//! };  // 48 B
//! ```
//!
//! Each `tag_block` field is `{ count: u32, address: u32, pad: u32 }`
//! (12 bytes). After control fixups, `address` is a
//! [`crate::monolithic::FixupAddress`] pointing into the control
//! data itself (for sub-block element arrays) or the primary /
//! secondary buffer (for raw vertex / index bytes).
//!
//! The xenon variants wrap a `tag_interop` that ultimately resolves
//! to a `render_vertex_buffer_descriptor_struct` / `…_index_…`
//! holding the per-buffer metadata plus the `TagData` reference to
//! the actual bytes. We parse the descriptors here.

use crate::io::Endian;
use crate::io::slice;
use crate::monolithic::{FixupAddress, FixupTier};

/// One vertex buffer descriptor parsed from the resource's control
/// data. Mirrors the schema's
/// `render_vertex_buffer_descriptor_struct` (28 bytes).
#[derive(Debug, Clone, Copy)]
pub struct VertexBufferDescriptor {
    /// Number of vertices in this buffer.
    pub vertex_count: u32,
    /// Engine-internal vertex declaration ID. Different from
    /// `mesh_vertex_type_definition` enum values; encodes the GPU
    /// vertex layout (D3D9 VertexDeclaration index).
    pub declaration: u16,
    /// Bytes per vertex.
    pub stride: u16,
    /// Total byte count of the vertex data (`stride * vertex_count`
    /// plus engine-internal alignment).
    pub data_size: u32,
    /// Where the actual vertex bytes live — almost always
    /// [`FixupTier::Primary`] (offset = byte offset into the primary
    /// cache buffer). Read via
    /// [`crate::monolithic::XSyncState::apply_control_fixups`]'d
    /// control data.
    pub data_address: FixupAddress,
}

/// One index buffer descriptor parsed from the resource's control
/// data. Mirrors `render_index_buffer_descriptor_struct` (28 bytes).
#[derive(Debug, Clone, Copy)]
pub struct IndexBufferDescriptor {
    /// D3D primitive type. `5` = triangle strip, `4` = triangle
    /// list. Matches `D3DPRIMITIVETYPE` on Xenos.
    pub primitive_type: u32,
    /// `0` for `u16` indices, non-zero for `u32` indices.
    pub is_index32: bool,
    /// Total byte count of the index data.
    pub data_size: u32,
    /// Where the index bytes live — almost always
    /// [`FixupTier::Primary`].
    pub data_address: FixupAddress,
}

/// Fully parsed render-geometry API resource. All counts /
/// addresses come from the fixed-up control_data; the actual byte
/// payloads live in `primary_buffer` / `secondary_buffer`.
#[derive(Debug, Clone, Default)]
pub struct RenderGeometryResource {
    /// PC-platform vertex buffers (not used in X360 monolithic
    /// — kept for tags ported from MCC PC). Count is typically zero
    /// on dev builds.
    pub pc_vertex_buffers: Vec<VertexBufferDescriptor>,
    /// PC-platform index buffers (typically empty on X360 monolithic).
    pub pc_index_buffers: Vec<IndexBufferDescriptor>,
    /// Xenon-platform vertex buffers. Populated on X360 monolithic.
    pub xenon_vertex_buffers: Vec<VertexBufferDescriptor>,
    /// Xenon-platform index buffers. Populated on X360 monolithic.
    pub xenon_index_buffers: Vec<IndexBufferDescriptor>,
}

impl RenderGeometryResource {
    /// Resolve only the Xenon descriptors named by one mesh. The PC lists
    /// and the other meshes' descriptor bodies are not consulted.
    pub(super) fn xenon_mesh_buffers(
        control: &[u8],
        root: FixupAddress,
        vertex: usize,
        index: Option<usize>,
    ) -> Option<(VertexBufferDescriptor, Option<IndexBufferDescriptor>)> {
        if root.tier() != FixupTier::Control {
            return None;
        }
        let root = root.offset() as usize;
        let vertices = read_tag_block(control, root + 24)?;
        let vertex = read_xenon_vertex_buffer(control, select_wrapper(control, vertices, vertex)?)?;
        let index = match index {
            Some(index) => {
                let indices = read_tag_block(control, root + 36)?;
                Some(read_xenon_index_buffer(control, select_wrapper(control, indices, index)?)?)
            }
            None => None,
        };
        Some((vertex, index))
    }

    /// Parse the resource definition starting at
    /// `root_address.offset` inside the fixed-up control data.
    /// Returns `None` if any of the structural reads run past the
    /// end of `control_data` — the caller should treat that as a
    /// malformed resource.
    pub fn parse(control_data: &[u8], root_address: FixupAddress) -> Option<Self> {
        if root_address.tier() != FixupTier::Control {
            return None;
        }
        let root = root_address.offset() as usize;
        // 48-byte root struct = 4 × tag_block (12 bytes each).
        let pc_v_block = read_tag_block(control_data, root)?;
        let pc_i_block = read_tag_block(control_data, root + 12)?;
        let xn_v_block = read_tag_block(control_data, root + 24)?;
        let xn_i_block = read_tag_block(control_data, root + 36)?;

        Some(Self {
            pc_vertex_buffers: read_vertex_buffers(control_data, pc_v_block)?,
            pc_index_buffers: read_index_buffers(control_data, pc_i_block)?,
            xenon_vertex_buffers: read_xenon_vertex_buffers(control_data, xn_v_block)?,
            xenon_index_buffers: read_xenon_index_buffers(control_data, xn_i_block)?,
        })
    }

    /// Convenience: pick the best vertex-buffer list for this
    /// platform. Returns `xenon_vertex_buffers` if populated, else
    /// `pc_vertex_buffers`.
    pub fn vertex_buffers(&self) -> &[VertexBufferDescriptor] {
        if !self.xenon_vertex_buffers.is_empty() {
            &self.xenon_vertex_buffers
        } else {
            &self.pc_vertex_buffers
        }
    }

    /// Convenience: pick the best index-buffer list for this
    /// platform.
    pub fn index_buffers(&self) -> &[IndexBufferDescriptor] {
        if !self.xenon_index_buffers.is_empty() {
            &self.xenon_index_buffers
        } else {
            &self.pc_index_buffers
        }
    }
}

//================================================================================
// Sub-parsers
//================================================================================

/// `(count, FixupAddress)` from a 12-byte tag_block field. Returns
/// `None` on truncated input. The trailing 4 bytes (`pad`) are
/// ignored.
fn read_tag_block(bytes: &[u8], at: usize) -> Option<(u32, FixupAddress)> {
    let block = slice::bytes(bytes, at, 12).ok()?;
    Some((read_be_u32(block, 0)?, FixupAddress(read_be_u32(block, 4)?)))
}

fn select_wrapper(control: &[u8], (count, address): (u32, FixupAddress), index: usize) -> Option<usize> {
    if address.tier() != FixupTier::Control || index >= count as usize {
        return None;
    }
    let start = address.offset() as usize;
    let size = (count as usize).checked_mul(12)?;
    slice::bytes(control, start, size).ok()?;
    Some(start + index * 12)
}

/// PC vertex buffers — each element is the schema's
/// `vertex_buffers_block` (16 bytes):
/// `(declaration_type:u8, stride:u8, pad:u16, count:u32,
///   d3d_hw_format:u32, d3d_shader_view:u32)`. There's no data
/// pointer on the PC side — these are metadata mirrors of the
/// xenon list.
fn read_vertex_buffers(
    control: &[u8],
    (count, addr): (u32, FixupAddress),
) -> Option<Vec<VertexBufferDescriptor>> {
    read_elements(control, (count, addr), 16, |off| {
        let element = slice::bytes(control, off, 16).ok()?;
        let decl = slice::u8_at(element, 0).ok()?;
        let stride = slice::u8_at(element, 1).ok()?;
        let cnt = read_be_u32(element, 4)?;
        Some(VertexBufferDescriptor {
            vertex_count: cnt,
            declaration: decl as u16,
            stride: stride as u16,
            data_size: 0,
            data_address: FixupAddress(0),
        })
    })
}

/// Read the `count` elements of `elem_size` bytes a tag block's address
/// names in the control data, `read` getting each element's offset. A null or
/// empty block, or one outside the control tier, reads as no elements; any
/// element `read` refuses fails the whole list.
fn read_elements<T>(
    control: &[u8],
    (count, addr): (u32, FixupAddress),
    elem_size: usize,
    mut read: impl FnMut(usize) -> Option<T>,
) -> Option<Vec<T>> {
    if addr.is_null() || count == 0 {
        return Some(Vec::new());
    }
    if addr.tier() != FixupTier::Control {
        return Some(Vec::new());
    }
    let base = addr.offset() as usize;
    let mut out = Vec::with_capacity(capacity_for(count, control.len(), base, elem_size));
    for i in 0..count as usize {
        out.push(read(base + i * elem_size)?);
    }
    Some(out)
}

/// How many elements of `elem_size` bytes from `base` to reserve room
/// for: the declared count, but never more than the control data could
/// hold, so a corrupt count cannot ask for gigabytes up front.
fn capacity_for(count: u32, control_len: usize, base: usize, elem_size: usize) -> usize {
    (count as usize).min(control_len.saturating_sub(base) / elem_size.max(1))
}

/// PC index buffers — schema's `index_buffers_block` (12 bytes):
/// `(declaration_type:u8, stride:u8, pad:u16, count:u32,
///   d3d_hw_format:u32)`. No data pointer on the PC side.
fn read_index_buffers(
    control: &[u8],
    (count, addr): (u32, FixupAddress),
) -> Option<Vec<IndexBufferDescriptor>> {
    read_elements(control, (count, addr), 12, |off| {
        let element = slice::bytes(control, off, 12).ok()?;
        let stride = slice::u8_at(element, 1).ok()?;
        let cnt = read_be_u32(element, 4)?;
        // The block stores an index count and its stride; the descriptor
        // carries bytes and the index width, as the Xenon one does.
        Some(IndexBufferDescriptor {
            primitive_type: 0,
            is_index32: stride == 4,
            data_size: cnt.saturating_mul(u32::from(stride)),
            data_address: FixupAddress(0),
        })
    })
}

/// Xenon vertex buffers — each element is the schema's
/// `render_vertex_buffer_block` (12 bytes), which is a single
/// `tag_interop` field. After the control_data fixups, the
/// interop's `descriptor` slot points at a
/// `render_vertex_buffer_descriptor_struct` (28 bytes) somewhere
/// else in the control_data; the descriptor's `vertices` TagData
/// then points at the primary/secondary buffer.
fn read_xenon_vertex_buffers(
    control: &[u8],
    (count, addr): (u32, FixupAddress),
) -> Option<Vec<VertexBufferDescriptor>> {
    read_elements(control, (count, addr), 12, |off| read_xenon_vertex_buffer(control, off))
}

fn read_xenon_vertex_buffer(control: &[u8], off: usize) -> Option<VertexBufferDescriptor> {
    let desc_addr = FixupAddress(read_be_u32(control, off)?);
    if desc_addr.tier() != FixupTier::Control {
        // Meshes name these buffers by position, so one that cannot be
        // read still holds its place as an empty buffer.
        return Some(VertexBufferDescriptor {
            vertex_count: 0,
            declaration: 0,
            stride: 0,
            data_size: 0,
            data_address: FixupAddress(0),
        });
    }
    parse_vertex_descriptor(control, desc_addr.offset() as usize)
}

/// Xenon index buffers — same wrapper shape as vertex buffers,
/// pointing at a `render_index_buffer_descriptor_struct` (28
/// bytes).
fn read_xenon_index_buffers(
    control: &[u8],
    (count, addr): (u32, FixupAddress),
) -> Option<Vec<IndexBufferDescriptor>> {
    read_elements(control, (count, addr), 12, |off| read_xenon_index_buffer(control, off))
}

fn read_xenon_index_buffer(control: &[u8], off: usize) -> Option<IndexBufferDescriptor> {
    let desc_addr = FixupAddress(read_be_u32(control, off)?);
    if desc_addr.tier() != FixupTier::Control {
        // Preserve the slot as for vertex buffers.
        return Some(IndexBufferDescriptor {
            primitive_type: 0,
            is_index32: false,
            data_size: 0,
            data_address: FixupAddress(0),
        });
    }
    parse_index_descriptor(control, desc_addr.offset() as usize)
}

/// Parse the 28-byte vertex-buffer descriptor at `at`. Schema
/// fields: `vertex_count:u32, declaration:u16, stride:u16,
/// vertices:TagData (20 bytes)`.
fn parse_vertex_descriptor(control: &[u8], at: usize) -> Option<VertexBufferDescriptor> {
    let descriptor = slice::bytes(control, at, 28).ok()?;
    let vertex_count = read_be_u32(descriptor, 0)?;
    let declaration = slice::u16_at(descriptor, 4, Endian::Be).ok()?;
    let stride = slice::u16_at(descriptor, 6, Endian::Be).ok()?;
    let (data_size, data_address) = read_tag_data(descriptor, 8)?;
    Some(VertexBufferDescriptor {
        vertex_count,
        declaration,
        stride,
        data_size,
        data_address,
    })
}

/// Parse the 28-byte index-buffer descriptor at `at`. Schema
/// fields: `primitive_type:u32, is_index32:u8, pad[3],
/// index_data:TagData (20 bytes)`.
fn parse_index_descriptor(control: &[u8], at: usize) -> Option<IndexBufferDescriptor> {
    let descriptor = slice::bytes(control, at, 28).ok()?;
    let primitive_type = read_be_u32(descriptor, 0)?;
    let is_index32 = slice::u8_at(descriptor, 4).ok()? != 0;
    let (data_size, data_address) = read_tag_data(descriptor, 8)?;
    Some(IndexBufferDescriptor {
        primitive_type,
        is_index32,
        data_size,
        data_address,
    })
}

/// `TagData` on Xenos = 20 bytes:
/// `(size:u32, flags:u32, unused:u32, address:u32, unused:u32)`.
/// Returns `(size, address)`.
fn read_tag_data(bytes: &[u8], at: usize) -> Option<(u32, FixupAddress)> {
    let data = slice::bytes(bytes, at, 20).ok()?;
    let size = read_be_u32(data, 0)?;
    // bytes 4..12 are flags + unused — ignored.
    let address = read_be_u32(data, 12)?;
    Some((size, FixupAddress(address)))
}

/// The big-endian `u32` at `at`, if it is all there.
fn read_be_u32(bytes: &[u8], at: usize) -> Option<u32> {
    slice::u32_at(bytes, at, Endian::Be).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_corrupt_count_reserves_no_more_than_the_control_data_holds() {
        assert_eq!(capacity_for(u32::MAX, 100, 4, 12), 8);
        assert_eq!(capacity_for(3, 100, 4, 12), 3);
        assert_eq!(capacity_for(5, 10, 40, 12), 0);
    }

    /// Two Xenon wrappers whose descriptors are not in the control data
    /// still take two slots, so the meshes after them index the right
    /// buffers.
    #[test]
    fn an_unreadable_xenon_descriptor_keeps_its_place() {
        let mut control = Vec::new();
        for _ in 0..2 {
            control.extend_from_slice(&(2u32 << 29).to_be_bytes());
            control.extend_from_slice(&[0; 8]);
        }
        let list = (2, FixupAddress(1 << 29));
        assert_eq!(read_xenon_vertex_buffers(&control, list).map(|v| v.len()), Some(2));
        assert_eq!(read_xenon_index_buffers(&control, list).map(|v| v.len()), Some(2));
    }

    /// A resource with one buffer in each of its four lists, every list and
    /// descriptor where the root says. 156 bytes; the last four are the index
    /// descriptor's trailing `TagData` word.
    fn resource() -> Vec<u8> {
        const C: u32 = 1 << 29;
        let words = |out: &mut Vec<u8>, words: &[u32]| words.iter().for_each(|w| out.extend_from_slice(&w.to_be_bytes()));
        let mut b = Vec::new();
        words(&mut b, &[1, C | 48, 0, 1, C | 64, 0, 1, C | 76, 0, 1, C | 88, 0]);
        b.extend_from_slice(&[3, 20, 0, 0]); // PC vertex: declaration, stride, pad
        words(&mut b, &[7, 0, 0]); // count, format, view
        b.extend_from_slice(&[0, 2, 0, 0]); // PC index: declaration, stride, pad
        words(&mut b, &[9, 0]); // count, format
        words(&mut b, &[C | 100, 0, 0, C | 128, 0, 0]); // Xenon wrappers
        words(&mut b, &[5]);
        b.extend_from_slice(&[0, 2, 0, 32]); // declaration, stride
        words(&mut b, &[160, 0, 0, (2 << 29) | 16, 0]); // vertices
        words(&mut b, &[3]);
        b.extend_from_slice(&[1, 0, 0, 0]); // 32-bit, pad
        words(&mut b, &[30, 0, 0, 2 << 29, 0]); // indices
        b
    }

    #[test]
    fn a_whole_resource_parses_and_one_cut_at_any_length_is_refused() {
        let bytes = resource();
        assert_eq!(bytes.len(), 156);
        let parsed = RenderGeometryResource::parse(&bytes, FixupAddress(1 << 29)).unwrap();
        assert_eq!((parsed.pc_vertex_buffers[0].vertex_count, parsed.pc_vertex_buffers[0].stride), (7, 20));
        assert_eq!(parsed.pc_index_buffers[0].data_size, 18);
        let vertices = &parsed.xenon_vertex_buffers[0];
        assert_eq!((vertices.vertex_count, vertices.declaration, vertices.stride, vertices.data_size), (5, 2, 32, 160));
        assert_eq!(vertices.data_address.offset(), 16);
        let indices = &parsed.xenon_index_buffers[0];
        assert_eq!((indices.primitive_type, indices.is_index32, indices.data_size), (3, true, 30));
        for length in 0..bytes.len() {
            assert!(RenderGeometryResource::parse(&bytes[..length], FixupAddress(1 << 29)).is_none(), "cut to {length}");
        }
    }

    #[test]
    fn a_pc_index_buffer_carries_bytes_and_width() {
        // declaration, stride 4, pad, count 6, hardware format.
        let mut control = vec![0u8, 4, 0, 0];
        control.extend_from_slice(&6u32.to_be_bytes());
        control.extend_from_slice(&[0; 4]);
        let buffers = read_index_buffers(&control, (1, FixupAddress(1 << 29))).unwrap();
        assert_eq!(buffers[0].data_size, 24);
        assert!(buffers[0].is_index32);
    }
}
