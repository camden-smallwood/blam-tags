use crate::{harness::device::gpu_for, rasterizer::Gpu};
use blam_tags::bitmap::{BitmapFormat, P8Palette, decode::decode_to_rgba8};

const SIDE: u32 = 256;
// Put the words in a nonzero layer so an incorrect layer fetch cannot pass.
const LAYER: u32 = 1;
const TILE: u32 = 8;
const RESULT_STRIDE: usize = size_of::<[u32; 8]>();

fn upload(gpu: &Gpu, label: &str, format: wgpu::TextureFormat, bytes_per_pixel: u32, bytes: &[u8]) -> wgpu::TextureView {
    let layer_size = wgpu::Extent3d { width: SIDE, height: SIDE, depth_or_array_layers: 1 };
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { depth_or_array_layers: LAYER + 1, ..layer_size },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    gpu.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d { x: 0, y: 0, z: LAYER },
            aspect: wgpu::TextureAspect::All,
        },
        bytes,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(SIDE * bytes_per_pixel), rows_per_image: Some(SIDE) },
        layer_size,
    );
    texture.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

#[test]
fn packed_probe565_matches_expanded_texture_for_every_word() {
    let Some(gpu) = gpu_for("packed_probe565_matches_expanded_texture_for_every_word") else { return };
    let packed: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
    let expanded = decode_to_rgba8(BitmapFormat::R5g6b5, SIDE, SIDE, &packed, P8Palette::Halo2).expect("decode all RGB565 words");
    let packed_view = upload(gpu, "packed probe words", wgpu::TextureFormat::Rg8Unorm, 2, &packed);
    let expanded_view = upload(gpu, "expanded probe colors", wgpu::TextureFormat::Rgba8Unorm, 4, &expanded);

    let expand = super::EXPAND;
    let shader = format!(
        r"#version 450 core
layout(local_size_x = {TILE}, local_size_y = {TILE}) in;
layout(set = 0, binding = 0) uniform texture2DArray packed_probe;
layout(set = 0, binding = 1) uniform texture2DArray expanded_probe;
layout(std430, set = 0, binding = 2) buffer ProbeResults {{
    uvec4 bits[];
}} results;
{expand}
void main() {{
    uvec2 xy = gl_GlobalInvocationID.xy;
    ivec3 pos = ivec3(ivec2(xy), {LAYER});
    uint i = (xy.y * {SIDE}u + xy.x) * 2u;
    results.bits[i] = floatBitsToUint(baboon_probe565(packed_probe, pos, 0));
    results.bits[i + 1u] = floatBitsToUint(texelFetch(expanded_probe, pos, 0));
}}
"
    );
    let label = Some("exhaustive RGB565 probe parity");
    let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label,
        source: wgpu::ShaderSource::Glsl { shader: shader.into(), stage: wgpu::naga::ShaderStage::Compute, defines: &[] },
    });
    let pipeline = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let size = u64::from(SIDE * SIDE) * RESULT_STRIDE as u64;
    let results = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label,
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label,
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let bindings = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&packed_view) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&expanded_view) },
            wgpu::BindGroupEntry { binding: 2, resource: results.as_entire_binding() },
        ],
    });
    let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label, timestamp_writes: None });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bindings, &[]);
        pass.dispatch_workgroups(SIDE / TILE, SIDE / TILE, 1);
    }
    encoder.copy_buffer_to_buffer(&results, 0, &readback, 0, size);
    encoder.map_buffer_on_submit(&readback, wgpu::MapMode::Read, .., |result| result.expect("map probe results"));
    let submission = gpu.queue.submit([encoder.finish()]);
    gpu.device
        .poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: Some(std::time::Duration::from_secs(30)) })
        .expect("probe parity submission completed");

    let mapped = readback.slice(..).get_mapped_range().expect("read probe results");
    assert_eq!(mapped.len() / RESULT_STRIDE, expanded.len() / 4);
    let mut max_rgb_ulps = 0;
    for (word, (result, rgba)) in mapped.as_chunks::<RESULT_STRIDE>().0.iter().zip(expanded.as_chunks::<4>().0).enumerate() {
        let bits: [u32; 8] = bytemuck::pod_read_unaligned(result);
        for (channel, byte) in rgba.iter().copied().enumerate() {
            let packed_bits = bits[channel];
            let expanded_bits = bits[channel + 4];
            for (path, value) in [("packed", packed_bits), ("expanded", expanded_bits)] {
                let value = f32::from_bits(value);
                assert_eq!((value * 255.0).round(), f32::from(byte), "{path} word {word:#06x}, channel {channel}: {value}");
            }
            // UNORM fetch and shader division can round differently. Require
            // exact decoded bytes, at most one float ULP for RGB, and exact 1.0 alpha.
            if channel == 3 {
                assert_eq!(packed_bits, 1.0_f32.to_bits(), "packed alpha for word {word:#06x}");
                assert_eq!(expanded_bits, 1.0_f32.to_bits(), "expanded alpha for word {word:#06x}");
            } else {
                let ulps = packed_bits.abs_diff(expanded_bits);
                assert!(ulps <= 1, "word {word:#06x}, channel {channel}: packed {packed_bits:#010x}, expanded {expanded_bits:#010x}, {ulps} ULPs");
                max_rgb_ulps = max_rgb_ulps.max(ulps);
            }
        }
    }
    drop(mapped);
    readback.unmap();
    eprintln!("{}: RGB565 probe maximum RGB difference: {max_rgb_ulps} ULPs", gpu.adapter_key());
}
