//! The per-frame uniform ring: one buffer, one `write_buffer` a frame,
//! 256-byte aligned dynamic offsets (finding 18). Owned by B-1.
//!
//! A `Queue::write_buffer` per draw costs 1.3–1.6 µs a call, one upload of a
//! 5 MB buffer 0.47 ms (research 3 section 3h), and one bind group with a
//! dynamic offset costs the same as a bind group a draw. So a frame pushes
//! each draw's block here, flushes once, and binds the one buffer at each
//! returned offset. Adjacent draws with identical blocks can share an offset.

use crate::rasterizer::rasterizer::Gpu;

/// Every dynamic offset is a multiple of this. WebGPU caps
/// `min_uniform_buffer_offset_alignment` at 256, so it suits every device
/// and [`FrameUniforms::push`] needs none.
pub const UNIFORM_ALIGNMENT: u32 = 256;

/// The frame's uniforms.
#[derive(Default)]
pub struct FrameUniforms {
    /// This frame's blocks, each at a multiple of [`UNIFORM_ALIGNMENT`].
    staged: Vec<u8>,
    /// The last complete draw block, ending at `staged.len()`.
    last_draw_offset: Option<u32>,
    /// The largest block pushed since the buffer was made: the binding size.
    largest: u64,
    buffer: Option<wgpu::Buffer>,
    /// The binding size bind groups were last told, at the last flush.
    flushed_binding: u64,
    /// Bumped whenever [`Self::flush`] makes a new buffer or the binding
    /// size grows; bind groups made at an older generation must be made
    /// again.
    generation: u64,
}

impl FrameUniforms {
    /// Append `bytes`; their dynamic offset.
    pub fn push(&mut self, bytes: &[u8]) -> u32 {
        self.last_draw_offset = None;
        self.append_parts(&[], bytes, bytes.len())
    }

    /// The header and payload form the complete block read by the draw's
    /// shaders. Reuse the preceding offset only if every byte matches.
    pub(crate) fn push_parts(&mut self, header: &[u8], bytes: &[u8]) -> u32 {
        let len = header.len() + bytes.len();
        if let Some(offset) = self.last_draw_offset
            && self.staged.len() - offset as usize == len
            && !crate::render::render::frame_caches_off("campaign_uniforms")
        {
            let (previous_header, previous_bytes) = self.staged[offset as usize..].split_at(header.len());
            if previous_header == header && previous_bytes == bytes {
                return offset;
            }
        }

        let offset = self.append_parts(header, bytes, len);
        self.last_draw_offset = (len != 0).then_some(offset);
        offset
    }

    fn append_parts(&mut self, header: &[u8], bytes: &[u8], len: usize) -> u32 {
        let offset = self.staged.len().next_multiple_of(UNIFORM_ALIGNMENT as usize);
        self.staged.resize(offset, 0);
        self.staged.extend_from_slice(header);
        self.staged.extend_from_slice(bytes);
        self.largest = self.largest.max(len as u64);
        u32::try_from(offset).expect("a frame's uniforms fit in 4 GiB")
    }

    /// Write the frame's uniforms to the GPU, growing the buffer when they
    /// outgrow it, and start the next frame empty.
    pub fn flush(&mut self, gpu: &Gpu) {
        if self.staged.is_empty() {
            return;
        }
        // The last block's binding may run `largest` bytes past its offset.
        let needed = (self.staged.len() as u64 + self.binding_size()).next_multiple_of(UNIFORM_ALIGNMENT as u64);
        let mut changed = self.binding_size() != self.flushed_binding;
        if self.buffer.as_ref().is_none_or(|buffer| buffer.size() < needed) {
            let size = needed.next_power_of_two().max(64 * 1024);
            self.buffer = Some(gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("frame uniforms"),
                size,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            changed = true;
        }
        if changed {
            self.flushed_binding = self.binding_size();
            self.generation += 1;
        }
        let buffer = self.buffer.as_ref().expect("made above");
        // write_buffer wants a multiple of 4 bytes.
        self.staged.resize(self.staged.len().next_multiple_of(4), 0);
        gpu.queue.write_buffer(buffer, 0, &self.staged);
        self.discard();
    }

    /// A held frame has no commands consuming the staged uniforms. Keep the
    /// capacity and binding size, but never upload that frame on a later tick.
    pub(crate) fn discard(&mut self) {
        self.staged.clear();
        self.last_draw_offset = None;
    }

    /// The buffer the last flush wrote, to bind with dynamic offsets.
    pub fn buffer(&self) -> Option<&wgpu::Buffer> {
        self.buffer.as_ref()
    }

    /// The size to bind at each offset: the largest block pushed, rounded to
    /// 16 bytes (std140 blocks are), at least 16.
    pub fn binding_size(&self) -> u64 {
        self.largest.next_multiple_of(16).max(16)
    }

    /// Bytes pushed this frame, padding included.
    pub fn len(&self) -> usize {
        self.staged.len()
    }

    /// Whether it holds none ([`Self::len`] is zero).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::render::FRAME_PART_OFF;

    /// Offsets are 256-byte aligned, in push order, and the binding size is
    /// the largest block.
    #[test]
    fn split_uniform_blocks_have_one_alignment_and_binding_size() {
        let mut ring = FrameUniforms::default();
        assert_eq!(ring.push_parts(&[3; 96], &[7; 234]), 0);
        assert_eq!(ring.binding_size(), 336);
        assert_eq!(ring.push_parts(&[], &[8; 16]), 512);
        assert_eq!(&ring.staged[96..330], &[7; 234]);
        assert_eq!(&ring.staged[330..512], &[0; 182]);
    }

    #[test]
    fn held_draw_blocks_do_not_carry_into_the_next_frame() {
        let mut ring = FrameUniforms::default();
        ring.push_parts(&[], &[42; 1024]);
        ring.push_parts(&[], &[43; 512]);
        ring.discard();
        assert_eq!(ring.push_parts(&[], &[43; 512]), 0);
        assert_eq!(ring.len(), 512);
        assert_eq!(ring.binding_size(), 1024);
    }

    #[test]
    fn pushes_land_on_aligned_offsets() {
        let mut uniforms = FrameUniforms::default();
        assert_eq!(uniforms.push(&[1; 64]), 0);
        assert_eq!(uniforms.push(&[2; 300]), 256);
        assert_eq!(uniforms.push(&[3; 4]), 768);
        assert_eq!(uniforms.binding_size(), 304);
        assert_eq!(uniforms.len(), 772);
    }

    #[test]
    fn adjacent_draw_blocks_share_only_exact_bytes() {
        let mut ring = FrameUniforms::default();
        let header = [3; 96];
        let other_view = [4; 96];
        let payload = [7; 237];
        let mut other_payload = payload;
        other_payload[236] = 9;

        assert_eq!(ring.push_parts(&header, &payload), 0);
        assert_eq!(ring.push_parts(&header, &payload), 0);
        assert_eq!(ring.len(), 333);
        assert_eq!(ring.push_parts(&other_view, &payload), 512);
        assert_eq!(ring.push_parts(&other_view, &other_payload), 1024);
        assert_eq!(ring.push_parts(&other_view, &other_payload[..236]), 1536);
        assert_eq!(ring.push_parts(&header, &payload), 2048);
        assert_eq!(ring.binding_size(), 336);
        assert_eq!(&ring.staged[2048..], [&header[..], &payload[..]].concat());
    }

    #[test]
    fn disabled_reuse_appends_duplicate_draw_blocks() {
        FRAME_PART_OFF.with(|off| {
            let previous = off.replace(Some("campaign_uniforms"));
            let mut ring = FrameUniforms::default();
            let first = ring.push_parts(&[3; 96], &[7; 237]);
            let second = ring.push_parts(&[3; 96], &[7; 237]);
            off.set(previous);

            assert_eq!((first, second), (0, 512));
            assert_eq!(ring.len(), 845);
            assert_eq!(ring.binding_size(), 336);
            assert_eq!(ring.staged[..333], ring.staged[512..]);
        });
    }

    #[test]
    fn empty_and_raw_blocks_keep_their_append_semantics() {
        let mut ring = FrameUniforms::default();
        assert_eq!(ring.push_parts(&[], &[7; 8]), 0);
        assert_eq!(ring.push_parts(&[], &[]), 256);
        assert_eq!(ring.push_parts(&[], &[7; 8]), 256);
        assert_eq!(ring.push(&[7; 8]), 512);
        assert_eq!(ring.push_parts(&[], &[7; 8]), 768);
    }
}
