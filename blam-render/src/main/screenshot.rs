//! Ares `main/screenshot` (`screenshot_render`, `screenshot_multiple`): a picture larger than the GPU draws at
//! once drawn in tiles ([`snapshot_tiles`], each through its window of the camera, its kept inside placed with
//! [`place_tile`]), and the matte ([`Matte`], `snapshot_matte.frag` in WGSL): the frame drawn on black and on
//! white made into straight colour and alpha, read back top row first. The renderer's pictures are stored bottom
//! row first (its vertex stages flip clip y), so the matte flips them back.
//!
//! The snapshot's orchestration (what to draw, the egui helpers over it, the clipboard's finish) is the host's
//! (Baboon's `host::snapshot`).

use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_readback::{ReadbackError, read_back};
use crate::rasterizer::rasterizer_render_targets::LDR_FORMAT;


/// The largest tile a snapshot draws, as GL's `TILE_LIMIT`.
pub const TILE_LIMIT: i32 = 4096;

/// The largest side a snapshot draws at once on `gpu`: its 2D texture
/// limit, or [`TILE_LIMIT`]. A larger snapshot is drawn in tiles.
pub fn snapshot_size_limit(gpu: &Gpu) -> i32 {
    i32::try_from(gpu.limits.max_texture_dimension_2d).unwrap_or(i32::MAX).min(TILE_LIMIT)
}

/// One tile of a snapshot, in pixels of the whole image from its
/// bottom-left corner (as GL counts): what is drawn, margin and all, and the
/// inside of it that goes into the image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapshotTile {
    /// `[x, y, width, height]`.
    pub drawn: [i32; 4],
    pub kept: [i32; 4],
}

/// The tiles that cover an image of `size`, none wider or taller than
/// `limit`: GL's `snapshot_tiles` (one, the whole image, when it fits; else
/// a grid whose insides meet edge to edge, each drawn with `margin` more on
/// every side within the image). Whether the image may be made at all is the
/// caller's to say first.
pub fn snapshot_tiles(size: [i32; 2], limit: i32, margin: i32) -> Result<Vec<SnapshotTile>, String> {
    let [width, height] = size;
    if width <= limit && height <= limit {
        let whole = [0, 0, width, height];
        return Ok(vec![SnapshotTile { drawn: whole, kept: whole }]);
    }
    let inside = limit - 2 * margin;
    if inside < 64 {
        return Err(format!("{width} × {height} is too large to draw in tiles of {limit} pixels"));
    }
    let mut tiles = Vec::new();
    let mut y = 0;
    while y < height {
        let kept_height = inside.min(height - y);
        let mut x = 0;
        while x < width {
            let kept_width = inside.min(width - x);
            let (left, bottom) = ((x - margin).max(0), (y - margin).max(0));
            let (right, top) = ((x + kept_width + margin).min(width), (y + kept_height + margin).min(height));
            tiles.push(SnapshotTile { drawn: [left, bottom, right - left, top - bottom], kept: [x, y, kept_width, kept_height] });
            x += kept_width;
        }
        y += kept_height;
    }
    Ok(tiles)
}

/// `tile`'s kept inside, from `image` (the tile drawn, `image_width` pixels wide, top row first), into
/// `rgba`, the whole image's, top row first: GL's `place_tile`.
pub fn place_tile(rgba: &mut [u8], size: [i32; 2], tile: &SnapshotTile, image: &[u8], image_width: usize) {
    let (width, height) = (size[0] as usize, size[1] as usize);
    let [drawn_x, drawn_y, _, drawn_h] = tile.drawn.map(|edge| edge as usize);
    let [kept_x, kept_y, kept_w, kept_h] = tile.kept.map(|edge| edge as usize);
    let drawn_top = drawn_y + drawn_h;
    for row in 0..kept_h {
        let from_bottom = kept_y + kept_h - 1 - row;
        let whole_row = height - 1 - from_bottom;
        let tile_row = drawn_top - 1 - from_bottom;
        let from = (tile_row * image_width + (kept_x - drawn_x)) * 4;
        let to = (whole_row * width + kept_x) * 4;
        rgba[to..to + kept_w * 4].copy_from_slice(&image[from..from + kept_w * 4]);
    }
}

/// The matte, `snapshot_matte.frag`: the frame on black and on white, each
/// pixel `C + T · background`, into straight colour and alpha; rows flipped
/// to top first.
pub const MATTE_WGSL: &str = r#"
@group(0) @binding(0) var black: texture_2d<f32>;
@group(0) @binding(1) var white: texture_2d<f32>;

@vertex
fn vs_matte(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32((i << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(i & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_matte(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let size = vec2<i32>(textureDimensions(black));
    var at = vec2<i32>(frag.xy);
    at.y = size.y - 1 - at.y;
    let c = max(textureLoad(black, at, 0).rgb, vec3<f32>(0.0));
    let t = clamp(textureLoad(white, at, 0).rgb - c, vec3<f32>(0.0), vec3<f32>(1.0));
    let cover = 1.0 - (t.r + t.g + t.b) / 3.0;
    let alpha = clamp(max(cover, max(c.r, max(c.g, c.b))), 0.0, 1.0);
    if (alpha < 0.5 / 255.0) {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(clamp(c / alpha, vec3<f32>(0.0), vec3<f32>(1.0)), alpha);
}
"#;

/// A picture-sized `Rgba8Unorm` texture a snapshot draws into and reads.
pub fn picture_texture(gpu: &Gpu, size: [u32; 2], label: &str) -> wgpu::Texture {
    gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: LDR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

/// A pass onto `view` that loads it (`clear: None`) or clears it to grey
/// `clear` with alpha 0, as GL's `draw_on` clears.
pub fn picture_pass<'e>(encoder: &'e mut wgpu::CommandEncoder, view: &wgpu::TextureView, label: &str, clear: Option<f64>) -> wgpu::RenderPass<'e> {
    let load = match clear {
        Some(value) => wgpu::LoadOp::Clear(wgpu::Color { r: value, g: value, b: value, a: 0.0 }),
        None => wgpu::LoadOp::Load,
    };
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

/// The matte's pipeline.
pub struct Matte {
    pipeline: wgpu::RenderPipeline,
}

impl Matte {
    pub fn new(gpu: &Gpu) -> Self {
        let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("snapshot matte"), source: wgpu::ShaderSource::Wgsl(MATTE_WGSL.into()) });
        let pipeline = gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("snapshot matte"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_matte"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_matte"),
                targets: &[Some(wgpu::ColorTargetState { format: LDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            multiview_mask: None,
            cache: None,
        });
        Self { pipeline }
    }

    /// `black` and `white` (`size`, bottom row first) matted, read back top
    /// row first: `size[0] × size[1]` RGBA bytes. An error when the read-back
    /// fails (the device lost while the snapshot draws).
    pub fn run(&self, gpu: &Gpu, black: &wgpu::Texture, white: &wgpu::Texture, size: [u32; 2]) -> Result<Vec<u8>, ReadbackError> {
        let layout = self.pipeline.get_bind_group_layout(0);
        let black_view = black.create_view(&wgpu::TextureViewDescriptor::default());
        let white_view = white.create_view(&wgpu::TextureViewDescriptor::default());
        let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("snapshot matte"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&black_view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&white_view) },
            ],
        });
        let out = picture_texture(gpu, size, "snapshot matte");
        let out_view = out.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("snapshot matte") });
        {
            let mut pass = picture_pass(&mut encoder, &out_view, "snapshot matte", Some(0.0));
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.draw(0..3, 0..1);
        }
        gpu.queue.submit([encoder.finish()]);
        read_back(gpu, &out, wgpu::TextureAspect::All, 0, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An image that fits is one tile, the whole of it; one that doesn't is
    /// tiled: the kept insides cover every pixel once, each drawn tile holds
    /// its inside and stays within the limit.
    #[test]
    fn tiles_cover_the_image_once_within_the_limit() {
        assert_eq!(snapshot_tiles([1000, 700], 1024, 64).unwrap(), [SnapshotTile { drawn: [0, 0, 1000, 700], kept: [0, 0, 1000, 700] }]);
        let (size, limit, margin) = ([1500, 1000], 512, 32);
        let tiles = snapshot_tiles(size, limit, margin).unwrap();
        assert!(tiles.len() > 1);
        let mut covered = vec![0u8; (size[0] * size[1]) as usize];
        for tile in &tiles {
            let [dx, dy, dw, dh] = tile.drawn;
            let [kx, ky, kw, kh] = tile.kept;
            assert!(dw <= limit && dh <= limit);
            assert!(dx <= kx && dy <= ky && kx + kw <= dx + dw && ky + kh <= dy + dh);
            for y in ky..ky + kh {
                for x in kx..kx + kw {
                    covered[(y * size[0] + x) as usize] += 1;
                }
            }
        }
        assert!(covered.iter().all(|&count| count == 1));
        assert!(snapshot_tiles([5000, 5000], 100, 32).is_err(), "insides under 64 pixels");
    }
}
