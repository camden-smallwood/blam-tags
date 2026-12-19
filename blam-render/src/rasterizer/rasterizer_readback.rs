//! Reading a texture back to the CPU, for shots and gates. Owned by B-1.
//!
//! A copy to a mapped buffer, then a blocking poll: no `glFinish` analogue
//! is needed, and repeated frames read back the same bytes (research 3
//! section 6: 12 sequential and 12 concurrent processes, 8 threads sharing a
//! device, same hashes).

use crate::rasterizer::rasterizer::Gpu;
#[cfg(any(test, feature = "test-support"))]
use crate::rasterizer::rasterizer_textures::GpuTexture;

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

/// A depth texture's depth, as `f32`.
#[cfg(any(test, feature = "test-support"))]
pub fn read_back_depth(gpu: &Gpu, tex: &GpuTexture) -> Vec<f32> {
    let bytes = read_back(gpu, &tex.texture, wgpu::TextureAspect::DepthOnly, 0, 0).expect("the texture reads back");
    bytes.as_chunks::<4>().0.iter().map(|v| f32::from_le_bytes([v[0], v[1], v[2], v[3]])).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texture(gpu: &Gpu) -> wgpu::Texture {
        gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("read-back test"),
            size: wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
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
