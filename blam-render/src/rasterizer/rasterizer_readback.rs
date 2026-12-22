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
