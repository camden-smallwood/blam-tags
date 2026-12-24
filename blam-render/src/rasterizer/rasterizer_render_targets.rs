//! The formats of the picture, its light and its depth, and a set of the three
//! for a picture that is drawn outside a view.
//!
//! Depth is reversed: with `Depth32Float`, a far plane at 1e5 and the near
//! plane at 0.01, two surfaces 0.002 apart at 10,000 units resolve, against
//! 4,096 units for standard depth. It needs no feature, only the projection, a
//! `Greater` test and a clear to 0. It must name a 32-bit float format:
//! `Depth24Plus` is 24-bit unorm on DX12 and loses the gain.

use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_textures::GpuTexture;
use crate::render::render_stages::{FrameDesc, HdrFormat};

/// Depth with stencil, 32-bit float (not `Depth24Plus`).
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32FloatStencil8;
/// Depth is reversed: cleared to 0, nearer is greater.
pub const DEPTH_CLEAR: f32 = 0.0;
pub const DEPTH_COMPARE: wgpu::CompareFunction = wgpu::CompareFunction::GreaterEqual;
/// The default scene HDR format.
pub const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// The tone-mapped picture, sRGB-encoded by the last pass's shader.
pub const LDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// [`DEPTH_FORMAT`] where the device has `DEPTH32FLOAT_STENCIL8` (always on
/// DX12 and Metal), else `Depth32Float` without stencil.
pub fn depth_format(gpu: &Gpu) -> wgpu::TextureFormat {
    if gpu.has(wgpu::Features::DEPTH32FLOAT_STENCIL8) { DEPTH_FORMAT } else { wgpu::TextureFormat::Depth32Float }
}

/// The texture format of the picture's light on this device. A frame that has
/// none gets the default: its pipelines never name it.
pub(crate) fn hdr_target_format(gpu: &Gpu, wanted: HdrFormat) -> wgpu::TextureFormat {
    match wanted {
        HdrFormat::Srgb8 => wgpu::TextureFormat::Rgba8UnormSrgb,
        HdrFormat::Packed if gpu.packed_hdr_targets() => wgpu::TextureFormat::Rg11b10Ufloat,
        HdrFormat::Unused | HdrFormat::Wide | HdrFormat::Packed => HDR_FORMAT,
    }
}

/// The targets of one still picture.
pub struct SceneTargets {
    pub size: [u32; 2],
    /// The scene's linear light accumulation, in the format of the frame's
    /// [`HdrFormat`]: Halo 3's and ODST's holds 0..1.
    pub hdr: GpuTexture,
    /// [`depth_format`].
    pub depth: GpuTexture,
    /// `Rgba8Unorm`, sRGB-encoded in the last pass.
    pub ldr: GpuTexture,
}

impl SceneTargets {
    /// Targets of `size` (each side at least 1, at most the device's limit).
    /// All three can be sampled and copied out (read-back, snapshots); the
    /// LDR target can also be viewed as `Rgba8UnormSrgb`.
    pub fn new(gpu: &Gpu, size: [u32; 2]) -> Self {
        Self::new_with_hdr(gpu, size, HDR_FORMAT)
    }

    /// Allocate the exact HDR format requested, without a fallback.
    ///
    /// Panics for anything other than `Rgba16Float`, Halo 3's and ODST's
    /// `Rgba8UnormSrgb` (which every device draws into and blends) or
    /// device-capable `Rg11b10Ufloat`. Use [`Self::for_frame`] to resolve the
    /// frame's preference.
    pub fn new_with_hdr(gpu: &Gpu, size: [u32; 2], hdr: wgpu::TextureFormat) -> Self {
        match hdr {
            HDR_FORMAT | wgpu::TextureFormat::Rgba8UnormSrgb => {}
            wgpu::TextureFormat::Rg11b10Ufloat => {
                assert!(gpu.packed_hdr_targets(), "this device does not support Rg11b10Ufloat HDR targets");
            }
            _ => panic!("unsupported scene HDR format: {hdr:?}"),
        }
        let limit = gpu.limits.max_texture_dimension_2d;
        let size = size.map(|side| side.clamp(1, limit));
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC;
        let hdr = target(gpu, "scene hdr", size, hdr, usage | wgpu::TextureUsages::COPY_DST, &[]);
        let depth = target(gpu, "scene depth", size, depth_format(gpu), usage, &[]);
        let ldr = target(gpu, "scene ldr", size, LDR_FORMAT, usage | wgpu::TextureUsages::COPY_DST, &[
            wgpu::TextureFormat::Rgba8UnormSrgb,
        ]);
        Self { size, hdr, depth, ldr }
    }

    /// Targets in the formats `frame` is drawn in on this device.
    pub fn for_frame(gpu: &Gpu, size: [u32; 2], frame: &FrameDesc) -> Self {
        Self::new_with_hdr(gpu, size, hdr_target_format(gpu, frame.hdr))
    }
}

fn target(
    gpu: &Gpu,
    label: &str,
    size: [u32; 2],
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
    view_formats: &[wgpu::TextureFormat],
) -> GpuTexture {
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: size[0], height: size[1], depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats,
    });
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    GpuTexture { texture, view, format, size: [size[0], size[1], 1], mips: 1 }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Halo 4's and H2A's camouflage depth bias is the integer the game hands
    /// D3D for its 32-bit float depth (`D32_FLOAT_S8X24_UINT`, Halo 4 Sapien
    /// 0x140C26351); it means the same distance only on a 32-bit float depth
    /// of ours. Both of our depth formats are one; `Depth24Plus` (the
    /// control) is not.
    #[test]
    fn the_depth_is_32_bit_float_as_the_games_reversed_depth() {
        let float = |format: wgpu::TextureFormat| format.aspect_specific_format(wgpu::TextureAspect::DepthOnly) == Some(wgpu::TextureFormat::Depth32Float);
        assert!(float(DEPTH_FORMAT));
        assert!(float(wgpu::TextureFormat::Depth32Float));
        assert!(!float(wgpu::TextureFormat::Depth24Plus), "control");
    }
}
