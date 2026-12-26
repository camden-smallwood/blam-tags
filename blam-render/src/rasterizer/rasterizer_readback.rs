//! Reading the GPU's results back to the CPU, two ways.
//!
//! [`ReadbackRing`] is for a live view: a frame records its copies, and a
//! later frame takes what has arrived. It never waits on the GPU.
//!
//! [`read_back`] and what builds on it are for shots, snapshots and gates: a
//! copy to a mapped buffer, then a blocking poll. Repeated frames read back
//! the same bytes, from one thread or from eight sharing a device.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_errors::create;
use crate::rasterizer::rasterizer_textures::GpuTexture;

/// A copy that waits for its submission or its map.
const WAITING: u8 = 0;
/// Its buffer is mapped.
const MAPPED: u8 = 1;
/// The map failed (a lost device), or the encoder was dropped unsubmitted.
const GONE: u8 = 2;

/// Collects after which a copy is taken for never submitted: its encoder is
/// kept somewhere but will not reach the queue.
const GIVE_UP_AFTER: u64 = 240;

/// The smallest buffer of a ring: one texel's row, padded to the copy
/// alignment.
const SMALLEST: u64 = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as u64;

/// Tells a ring how the map of one copy ended. The encoder owns it until its
/// commands are submitted; an encoder dropped before drops it too, which
/// ends the copy at once.
struct MapEnd(Arc<AtomicU8>);

impl MapEnd {
    fn done(self, mapped: bool) {
        self.0.store(if mapped { MAPPED } else { GONE }, Ordering::Release);
    }
}

impl Drop for MapEnd {
    fn drop(&mut self) {
        let _ = self.0.compare_exchange(WAITING, GONE, Ordering::Release, Ordering::Relaxed);
    }
}

/// A copy that was recorded.
struct InFlight<T> {
    buffer: wgpu::Buffer,
    /// Bytes to hand out: the buffer is larger.
    len: usize,
    tag: T,
    state: Arc<AtomicU8>,
    /// Collect epoch when this copy was recorded.
    recorded: u64,
}

/// Copies that map themselves after their submission. At most `N` in flight;
/// a copy whose encoder was never submitted is given up after 240 app
/// frames. Values come out in the order they were recorded, each with its
/// tag.
pub struct ReadbackRing<T> {
    label: &'static str,
    /// Copies that may wait at once; further ones are not recorded, so a
    /// stalled GPU skips measurements instead of filling memory.
    limit: usize,
    /// Oldest first.
    copies: VecDeque<InFlight<T>>,
    /// Read and unmapped, for the next copy of their size.
    free: Vec<wgpu::Buffer>,
    epoch: u64,
}

impl<T: Send> ReadbackRing<T> {
    /// A ring of at most `in_flight` copies. It holds no buffer until the
    /// first copy.
    pub fn new(label: &'static str, in_flight: usize) -> Self {
        Self { label, limit: in_flight.max(1), copies: VecDeque::new(), free: Vec::new(), epoch: 0 }
    }

    /// Bytes still allocated, including idle buffers available for reuse.
    pub(crate) fn buffer_bytes(&self) -> u64 {
        self.copies.iter().map(|copy| copy.buffer.size())
            .chain(self.free.iter().map(wgpu::Buffer::size))
            .sum()
    }

    /// Record a copy of the first texel of `texture` into `encoder`, unless
    /// too many already wait. [`Self::collect`] hands out the texel's bytes.
    pub fn copy_texel(&mut self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, texture: &GpuTexture, tag: T) {
        self.copy_texel_at(gpu, encoder, texture, [0; 2], tag);
    }

    /// [`Self::copy_texel`] of the texel `at` (column, row).
    pub(crate) fn copy_texel_at(&mut self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, texture: &GpuTexture, at: [u32; 2], tag: T) {
        let Some(texel) = texture.format.block_copy_size(None) else {
            return;
        };
        if texture.format.block_dimensions() != (1, 1) {
            return;
        }
        let origin = wgpu::Origin3d { x: at[0], y: at[1], z: 0 };
        self.copy(gpu, encoder, u64::from(texel), tag, |encoder, buffer| {
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo { texture: &texture.texture, mip_level: 0, origin, aspect: wgpu::TextureAspect::All },
                wgpu::TexelCopyBufferInfo {
                    buffer,
                    layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT), rows_per_image: None },
                },
                wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            );
        });
    }

    /// Record a copy of the first `size` bytes of `source` into `encoder`,
    /// unless too many already wait. The GPU copies whole words, so a `size`
    /// that is not one needs the rest of its last word in `source`.
    pub fn copy_buffer(&mut self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, source: &wgpu::Buffer, size: u64, tag: T) {
        let Some(aligned_size) = size.checked_next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT) else { return };
        if aligned_size == 0 || aligned_size > source.size() {
            return;
        }
        self.copy(gpu, encoder, size, tag, |encoder, buffer| {
            encoder.copy_buffer_to_buffer(source, 0, buffer, 0, aligned_size);
        });
    }

    fn copy(&mut self, gpu: &Gpu, encoder: &mut wgpu::CommandEncoder, len: u64, tag: T, record: impl FnOnce(&mut wgpu::CommandEncoder, &wgpu::Buffer)) {
        if self.copies.len() >= self.limit {
            return;
        }
        // Sizes in steps of two, so a source that grows a little keeps its
        // buffers, and one that shrank does not keep the large ones: only a
        // buffer of the very step is used again.
        let Some(size) = len.checked_next_power_of_two().map(|size| size.max(SMALLEST)) else { return };
        let buffer = match self.free.iter().position(|buffer| buffer.size() == size) {
            Some(at) => self.free.swap_remove(at),
            None => {
                self.free.clear();
                let Ok(buffer) = create(gpu, || {
                    gpu.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some(self.label),
                        size,
                        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        mapped_at_creation: false,
                    })
                }) else { return };
                buffer
            }
        };
        record(encoder, &buffer);
        let state = Arc::new(AtomicU8::new(WAITING));
        let end = MapEnd(Arc::clone(&state));
        // Mapped when the encoder's commands are submitted, not before.
        encoder.map_buffer_on_submit(&buffer, wgpu::MapMode::Read, .., move |result| end.done(result.is_ok()));
        self.copies.push_back(InFlight { buffer, len: len as usize, tag, state, recorded: self.epoch });
    }

    /// Hand `take` what has arrived since the last call, oldest first. Once
    /// an app frame.
    pub fn collect(&mut self, gpu: &Gpu, mut take: impl FnMut(T, &[u8])) {
        self.epoch += 1;
        if self.copies.is_empty() {
            return;
        }
        let _ = gpu.device.poll(wgpu::PollType::Poll);
        while let Some(front) = self.copies.front() {
            let state = front.state.load(Ordering::Acquire);
            if state == WAITING && self.epoch - front.recorded <= GIVE_UP_AFTER {
                return;
            }
            let Some(copy) = self.copies.pop_front() else { return };
            // Anything but a mapped buffer is let go of, not used again: its
            // map may still come.
            if state != MAPPED {
                continue;
            }
            if let Ok(mapped) = copy.buffer.slice(..).get_mapped_range() {
                take(copy.tag, &mapped[..copy.len]);
            }
            copy.buffer.unmap();
            self.free.push(copy.buffer);
        }
    }
}

/// Why a read-back has no texels: the device did not finish its work or
/// the buffer did not map, as when the device is lost while a snapshot
/// reads its picture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadbackError(pub String);

impl std::fmt::Display for ReadbackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the read-back failed: {}", self.0)
    }
}

impl std::error::Error for ReadbackError {}

/// One subresource's texels, rows unpadded: layer `layer` of mip `mip`, the
/// `aspect` of a depth-stencil format (`DepthOnly` reads `f32` depth).
/// Panics on a block-compressed format, a bug in the caller. A device that
/// fails to finish or to map (a lost device) is an error, not a panic: a
/// snapshot in flight when the GPU resets reports it.
pub fn read_back(gpu: &Gpu, texture: &wgpu::Texture, aspect: wgpu::TextureAspect, layer: u32, mip: u32) -> Result<Vec<u8>, ReadbackError> {
    let format = texture.format();
    let aspect_format = format.aspect_specific_format(aspect).unwrap_or(format);
    let texel = aspect_format.block_copy_size(None).expect("a format with one size per texel");
    assert_eq!(format.block_dimensions(), (1, 1), "read-back of a block-compressed texture");
    let width = (texture.width() >> mip).max(1);
    let height = (texture.height() >> mip).max(1);
    let unpadded = width * texel;
    let padded = unpadded.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("read-back"),
        size: u64::from(padded) * u64::from(height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("read-back") });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo { texture, mip_level: mip, origin: wgpu::Origin3d { x: 0, y: 0, z: layer }, aspect },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded), rows_per_image: None },
        },
        wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
    );
    gpu.queue.submit([encoder.finish()]);

    let (sender, receiver) = std::sync::mpsc::channel();
    buffer.slice(..).map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    gpu.device
        .poll(wgpu::PollType::Wait { submission_index: None, timeout: Some(std::time::Duration::from_secs(30)) })
        .map_err(|error| ReadbackError(format!("the device did not finish its work: {error}")))?;
    // The map's callback runs in some thread's poll: this one's, or another
    // sharing the device that took it from the queue (and may still be
    // running it). Bounded, so a lost device whose map never ends can't
    // hold the caller for good.
    match receiver.recv_timeout(std::time::Duration::from_secs(30)) {
        Ok(Ok(())) => {}
        Ok(Err(error)) => return Err(ReadbackError(format!("the buffer did not map: {error}"))),
        Err(_) => return Err(ReadbackError("the buffer's map never finished".to_owned())),
    }

    let mapped = buffer.slice(..).get_mapped_range().map_err(|error| ReadbackError(format!("the mapped range is not there: {error}")))?;
    let mut out = Vec::with_capacity(unpadded as usize * height as usize);
    for row in mapped.chunks(padded as usize) {
        out.extend_from_slice(&row[..unpadded as usize]);
    }
    drop(mapped);
    buffer.unmap();
    Ok(out)
}

/// An RGBA8 texture's pixels, rows unpadded. A BGRA8 texture comes back
/// swizzled to RGBA.
#[cfg(any(test, feature = "test-support"))]
pub fn read_back_rgba8(gpu: &Gpu, tex: &GpuTexture) -> Vec<u8> {
    use wgpu::TextureFormat as F;
    let mut bytes = read_back(gpu, &tex.texture, wgpu::TextureAspect::All, 0, 0).expect("the texture reads back");
    match tex.format {
        F::Rgba8Unorm | F::Rgba8UnormSrgb => {}
        F::Bgra8Unorm | F::Bgra8UnormSrgb => {
            for pixel in bytes.as_chunks_mut::<4>().0 {
                pixel.swap(0, 2);
            }
        }
        other => panic!("read_back_rgba8 of a {other:?} texture"),
    }
    bytes
}

/// An `Rgba16Float` texture's pixels as half bits, rows unpadded.
#[cfg(any(test, feature = "test-support"))]
pub fn read_back_rgba16f(gpu: &Gpu, tex: &GpuTexture) -> Vec<u16> {
    assert_eq!(tex.format, wgpu::TextureFormat::Rgba16Float, "read_back_rgba16f of a {:?} texture", tex.format);
    let bytes = read_back(gpu, &tex.texture, wgpu::TextureAspect::All, 0, 0).expect("the texture reads back");
    bytes.as_chunks::<2>().0.iter().map(|half| u16::from_le_bytes([half[0], half[1]])).collect()
}

/// An `Rg11b10Ufloat` word as RGBA half bits. Each unsigned lane has the
/// same exponent width and bias as a half. Shifting preserves its bits
/// exactly, including subnormals, infinity and NaN payloads.
#[cfg(any(test, feature = "test-support"))]
pub fn unpack_rg11b10(word: u32) -> [u16; 4] {
    [
        ((word & 0x7ff) << 4) as u16,
        (((word >> 11) & 0x7ff) << 4) as u16,
        ((word >> 22) << 5) as u16,
        0x3c00, // An RGB texture samples with alpha 1.
    ]
}

/// An `Rgba8UnormSrgb` pixel as linear RGBA half bits, as a shader reads it.
#[cfg(any(test, feature = "test-support"))]
pub fn unpack_rgba8_srgb([r, g, b, a]: [u8; 4]) -> [u16; 4] {
    use blam_tags::math::color_math::srgb_to_linear;
    let unit = |byte: u8| f32::from(byte) / 255.0;
    [srgb_to_linear(unit(r)), srgb_to_linear(unit(g)), srgb_to_linear(unit(b)), unit(a)].map(blam_tags::math::floating_point_tools::f32_to_half)
}

/// A scene accumulation texture as linear RGBA half bits, rows unpadded.
#[cfg(any(test, feature = "test-support"))]
pub fn read_back_hdr(gpu: &Gpu, tex: &GpuTexture) -> Vec<u16> {
    match tex.format {
        wgpu::TextureFormat::Rgba16Float => read_back_rgba16f(gpu, tex),
        wgpu::TextureFormat::Rgba8UnormSrgb => read_back_rgba8(gpu, tex).as_chunks::<4>().0.iter().flat_map(|&pixel| unpack_rgba8_srgb(pixel)).collect(),
        wgpu::TextureFormat::Rg11b10Ufloat => {
            let bytes = read_back(gpu, &tex.texture, wgpu::TextureAspect::All, 0, 0).expect("the texture reads back");
            bytes.as_chunks::<4>().0.iter().flat_map(|&word| unpack_rg11b10(u32::from_le_bytes(word))).collect()
        }
        format => panic!("read_back_hdr of a {format:?} texture"),
    }
}

/// A depth texture's depth, as `f32`.
#[cfg(any(test, feature = "test-support"))]
pub fn read_back_depth(gpu: &Gpu, tex: &GpuTexture) -> Vec<f32> {
    let bytes = read_back(gpu, &tex.texture, wgpu::TextureAspect::DepthOnly, 0, 0).expect("the texture reads back");
    bytes.as_chunks::<4>().0.iter().map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]])).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rasterizer::SceneTargets;

    /// Collect until `want` values are there or the ring has nothing left to
    /// wait for. The device is shared, so another test's poll may be the one
    /// that runs a map's callback.
    fn collected(gpu: &Gpu, ring: &mut ReadbackRing<u32>, want: usize) -> Vec<(u32, Vec<u8>)> {
        let mut out = Vec::new();
        for _ in 0..GIVE_UP_AFTER {
            gpu.wait_idle();
            ring.collect(gpu, |tag, bytes| out.push((tag, bytes.to_vec())));
            if out.len() >= want {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        out
    }

    /// Values come out in the order they were recorded, each with its tag
    /// and its own length; what is over the limit is not recorded, and a
    /// read buffer is used again.
    #[test]
    fn a_ring_hands_out_its_copies_in_order_with_their_tags() {
        let Some(gpu) = crate::harness::device::gpu_for("a_ring_hands_out_its_copies_in_order_with_their_tags") else { return };
        let source = |value: u8| gpu.buffer_with_contents("ring source", &[value; 16], wgpu::BufferUsages::COPY_SRC);
        let mut ring = ReadbackRing::new("ring", 2);
        for round in 0..2u8 {
            let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ring") });
            ring.copy_buffer(gpu, &mut encoder, &source(round * 3 + 1), 16, 1);
            ring.copy_buffer(gpu, &mut encoder, &source(round * 3 + 2), 6, 2);
            ring.copy_buffer(gpu, &mut encoder, &source(round * 3 + 3), 16, 3);
            assert_eq!(ring.copies.len(), 2, "two in flight at most");
            gpu.queue.submit([encoder.finish()]);
            assert_eq!(collected(gpu, &mut ring, 2), [(1, vec![round * 3 + 1; 16]), (2, vec![round * 3 + 2; 6])]);
            assert!(ring.copies.is_empty());
            assert_eq!(ring.free.len(), 2, "the same two buffers in every round");
        }
    }

    /// The first texel of a texture, as many bytes as its format has.
    #[test]
    fn a_ring_reads_the_first_texel() {
        let Some(gpu) = crate::harness::device::gpu_for("a_ring_reads_the_first_texel") else { return };
        let texture = texture(gpu);
        let texels: Vec<u8> = (1..=64).collect();
        gpu.queue.write_texture(
            texture.as_image_copy(),
            &texels,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(16), rows_per_image: None },
            wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 },
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let texture = GpuTexture { format: texture.format(), size: [4, 4, 1], mips: 1, texture, view };
        let mut ring = ReadbackRing::new("texel", 4);
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("texel") });
        ring.copy_texel(gpu, &mut encoder, &texture, 7);
        gpu.queue.submit([encoder.finish()]);
        assert_eq!(collected(gpu, &mut ring, 1), [(7, vec![1, 2, 3, 4])]);
    }

    /// An encoder dropped unsubmitted ends its copy at the next collect, and
    /// one that is kept is given up after its number of collects; what comes
    /// behind either still arrives.
    #[test]
    fn a_copy_that_was_never_submitted_does_not_hold_up_the_ring() {
        let Some(gpu) = crate::harness::device::gpu_for("a_copy_that_was_never_submitted_does_not_hold_up_the_ring") else { return };
        let source = gpu.buffer_with_contents("ring source", &[5; 16], wgpu::BufferUsages::COPY_SRC);
        let encoder = || gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ring") });
        let mut ring = ReadbackRing::new("ring", 4);
        let mut dropped = encoder();
        ring.copy_buffer(gpu, &mut dropped, &source, 16, 1);
        drop(dropped);
        let mut submitted = encoder();
        ring.copy_buffer(gpu, &mut submitted, &source, 16, 2);
        gpu.queue.submit([submitted.finish()]);
        assert_eq!(collected(gpu, &mut ring, 1), [(2, vec![5; 16])]);

        let mut kept = encoder();
        ring.copy_buffer(gpu, &mut kept, &source, 16, 3);
        ring.copy_buffer(gpu, &mut kept, &source, 16, 4);
        for _ in 0..GIVE_UP_AFTER {
            ring.collect(gpu, |_, _| panic!("nothing was submitted"));
            assert_eq!(ring.copies.len(), 2);
        }
        ring.collect(gpu, |_, _| panic!("nothing was submitted"));
        assert!(ring.copies.is_empty(), "both copies expired in the same frame");
        drop(kept);
    }

    #[test]
    fn unpack_rg11b10_preserves_lane_bits() {
        let pack = |r: u32, g: u32, b: u32| r | (g << 11) | (b << 22);
        assert_eq!(unpack_rg11b10(0), [0, 0, 0, 0x3c00]);
        assert_eq!(unpack_rg11b10(pack(0x3c0, 0x400, 0x1c0)), [0x3c00, 0x4000, 0x3800, 0x3c00]);
        assert_eq!(unpack_rg11b10(pack(1, 0x3f, 1)), [0x0010, 0x03f0, 0x0020, 0x3c00]);
        assert_eq!(unpack_rg11b10(pack(0x7bf, 0x7bf, 0x3df)), [0x7bf0, 0x7bf0, 0x7be0, 0x3c00]);
        assert_eq!(unpack_rg11b10(pack(0x7c0, 0x7c1, 0x3e1)), [0x7c00, 0x7c10, 0x7c20, 0x3c00]);
    }

    /// An 8-bit sRGB pixel reads back as the light it holds: the ends exact,
    /// the middle code (188) half the light, and the alpha linear.
    #[test]
    fn unpack_rgba8_srgb_decodes_light_and_keeps_alpha() {
        assert_eq!(unpack_rgba8_srgb([0, 255, 0, 255]), [0, 0x3c00, 0, 0x3c00]);
        let [half, _, _, alpha] = unpack_rgba8_srgb([188, 0, 0, 51]).map(blam_tags::math::floating_point_tools::half_to_f32);
        assert!((half - 0.503).abs() < 1e-3 && (alpha - 0.2).abs() < 1e-3, "{half}, {alpha}");
    }

    const HDR_PROBE_SHADER: &str = r"
@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

@fragment fn write_probe(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let column = u32(pos.x);
    if (column == 6u) {
        return vec4<f32>(1.0, 2.0, 0.5, 0.125);
    }
    if (column == 7u) {
        return vec4<f32>(-0.25, -1.0, -2.0, 0.125);
    }
    // Below, at and above a midpoint, first with an even lower code
    // and then with an odd lower code. All inputs are exact f32s.
    let steps = f32(column / 3u) + f32(column % 3u + 1u) * 0.25;
    let rg = 1.0 + steps / 64.0;
    let blue = 1.0 + steps / 32.0;
    return vec4<f32>(rg, rg, blue, 0.125);
}

@fragment fn blend_probe() -> @location(0) vec4<f32> {
    return vec4<f32>(0.625, 0.75, 0.875, 0.125);
}
";

    fn draw_hdr_probe(gpu: &Gpu, target: &GpuTexture, entry: &str, clear: wgpu::Color, blend: Option<wgpu::BlendState>) {
        let device = &gpu.device;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("HDR attachment probe"),
            source: wgpu::ShaderSource::Wgsl(HDR_PROBE_SHADER.into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(entry),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: target.format, blend, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(entry) });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(entry),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(clear), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&pipeline);
            pass.draw(0..3, 0..1);
        }
        gpu.queue.submit([encoder.finish()]);
    }

    #[test]
    fn packed_hdr_writes_report_device_rounding() {
        let Some(gpu) = crate::harness::device::gpu_for("packed_hdr_writes_report_device_rounding") else { return };
        if !gpu.packed_hdr_targets() {
            eprintln!("skipped: {:?} cannot render packed HDR", gpu.info);
            return;
        }
        let targets = SceneTargets::new_with_hdr(gpu, [8, 1], wgpu::TextureFormat::Rg11b10Ufloat);
        assert_eq!(targets.hdr.texture.format(), wgpu::TextureFormat::Rg11b10Ufloat);
        draw_hdr_probe(gpu, &targets.hdr, "write_probe", wgpu::Color::TRANSPARENT, None);
        let raw = read_back(gpu, &targets.hdr.texture, wgpu::TextureAspect::All, 0, 0).expect("packed words");
        let words: Vec<_> = raw.as_chunks::<4>().0.iter().map(|&bytes| u32::from_le_bytes(bytes)).collect();
        assert_eq!(words.len(), 8);
        assert_eq!(words[6], 0x3c0 | (0x400 << 11) | (0x1c0 << 22), "exact RGB codes");
        assert_eq!(words[7], 0, "negative RGB clamps to zero");

        for (lane, (shift, mask, one)) in [(0, 0x7ff, 0x3c0), (11, 0x7ff, 0x3c0), (22, 0x3ff, 0x1e0)].into_iter().enumerate() {
            let mut upper = [false; 6];
            for (i, &word) in words[..6].iter().enumerate() {
                let code = (word >> shift) & mask;
                let lower = one + (i / 3) as u32;
                assert!((lower..=lower + 1).contains(&code), "lane {lane}, sample {i}, word {word:#010x}");
                upper[i] = code == lower + 1;
            }
            let rounding = match upper {
                [false, false, true, false, true, true] => "nearest, ties to even",
                [false, true, true, false, true, true] => "nearest, ties up",
                [false, false, true, false, false, true] => "nearest, ties down",
                [false, false, false, false, false, false] => "towards zero",
                _ => "other",
            };
            eprintln!("{} {:?} packed lane {lane}: {rounding}, upper codes {upper:?}, raw words {words:08x?}", gpu.info.name, gpu.info.backend);
        }

        let rgba = read_back_hdr(gpu, &targets.hdr);
        assert_eq!(rgba.len(), 8 * 4);
        assert!(rgba.as_chunks::<4>().0.iter().all(|pixel| pixel[3] == 0x3c00));
        assert_eq!(&rgba[24..], &[0x3c00, 0x4000, 0x3800, 0x3c00, 0, 0, 0, 0x3c00]);
    }

    #[test]
    fn packed_hdr_blends_with_implicit_destination_alpha() {
        let Some(gpu) = crate::harness::device::gpu_for("packed_hdr_blends_with_implicit_destination_alpha") else { return };
        if !gpu.packed_hdr_targets() {
            eprintln!("skipped: {:?} cannot render packed HDR", gpu.info);
            return;
        }
        let half = SceneTargets::new(gpu, [1, 1]);
        let packed = SceneTargets::new_with_hdr(gpu, [1, 1], wgpu::TextureFormat::Rg11b10Ufloat);
        let clear = wgpu::Color { r: 0.125, g: 0.25, b: 0.5, a: 0.25 };
        let blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::DstAlpha,
                dst_factor: wgpu::BlendFactor::OneMinusDstAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent::REPLACE,
        };
        for target in [&half.hdr, &packed.hdr] {
            draw_hdr_probe(gpu, target, "blend_probe", clear, Some(blend));
        }
        assert_eq!(read_back_hdr(gpu, &half.hdr), [0x3400, 0x3600, 0x38c0, 0x3000], "RGBA16F uses stored destination alpha 0.25");
        assert_eq!(read_back_hdr(gpu, &packed.hdr), [0x3900, 0x3a00, 0x3b00, 0x3c00], "packed RGB uses implicit destination alpha 1");
    }

    fn texture(gpu: &Gpu) -> wgpu::Texture {
        gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("read-back test"),
            size: wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
    }

    /// A snapshot in flight when the device is lost: its read-back is an
    /// error, not a panic, and it comes back at once. The control: on the
    /// same device before the loss the texels read back.
    #[test]
    fn a_read_back_on_a_lost_device_is_an_error() {
        let Some(gpu) = crate::harness::device::own_gpu_for("a_read_back_on_a_lost_device_is_an_error") else { return };
        let before = texture(&gpu);
        gpu.queue.write_texture(
            before.as_image_copy(),
            &[7u8; 64],
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(16), rows_per_image: None },
            wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 },
        );
        assert_eq!(read_back(&gpu, &before, wgpu::TextureAspect::All, 0, 0), Ok(vec![7u8; 64]), "control: it reads back before the loss");
        crate::harness::device::lose_device(&gpu);
        let started = std::time::Instant::now();
        let read = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| read_back(&gpu, &before, wgpu::TextureAspect::All, 0, 0)));
        let took = started.elapsed();
        println!("read-back on the lost device: {read:?} in {took:?}");
        assert!(matches!(read, Ok(Err(_))), "an error, not a panic or texels");
        assert!(took < std::time::Duration::from_secs(5), "it does not wait out the device");
    }
}
