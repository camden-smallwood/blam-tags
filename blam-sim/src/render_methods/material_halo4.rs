//! Halo 4's `material`s as descriptions: the entry points a material's
//! passes come from, its blend mode as a blend state, its baked textures'
//! samplers and images, and the bake itself (blam-tags `material::bake`)
//! with each bitmap's kind looked up once. Choosing and compiling the
//! passes is the renderer's.

use crate::bitmaps::bitmap_images::{Image, Sampler, mcc_sampler_filter, read_gen3_bitmap};
use crate::bitmaps::bitmap_texels::TextureImage;
use crate::render::render_blend::Gen3Blend;
use crate::render_methods::material_resolve::binding::{BitmapCache, SlotBitmap, cached_bitmap};
use crate::tag_files::tag_fields::elements;
use crate::tag_files::tag_loader::TagLoader;
use blam_tags::bitmap::SamplerKind;
use blam_tags::material::{BakedMaterial, Material, MaterialAlphaBlendMode, MaterialShader, bake};
use blam_tags::render_method::{BitmapAddressMode, BitmapFilterMode};
use std::collections::HashMap;
use std::sync::Arc;

/// Entry points (`entry_point_enum`) the passes are taken from.
pub const ENTRY_DEFAULT: usize = 0;

pub const ENTRY_ALBEDO: usize = 1;

pub const ENTRY_STATIC_PROBE: usize = 8;

pub const ENTRY_SINGLE_PASS_SINGLE_PROBE: usize = 23;

/// `alpha_blend_mode_enum` as blend states. Kit objects use
/// opaque, alpha_blend, additive, opaque_alpha_blend, pre_multiplied_alpha,
/// add_src_times_srcalpha, multiply, inv_alpha_blend, alpha_blend_max and
/// maximum (`materials.md` §2.3).
pub fn h4_blend(mode: MaterialAlphaBlendMode) -> Gen3Blend {
    use MaterialAlphaBlendMode as Mode;
    match mode {
        Mode::Additive | Mode::AlphaBlendAdditiveTransparent => Gen3Blend::Additive,
        Mode::Multiply => Gen3Blend::Multiply,
        // `alpha_blend_max` differs only in its alpha's MAX, which is read
        // as coverage. One kit material uses it.
        Mode::AlphaBlend | Mode::AlphaBlendConstant | Mode::AlphaBlendMax => Gen3Blend::AlphaBlend,
        Mode::DoubleMultiply => Gen3Blend::DoubleMultiply,
        Mode::PreMultipliedAlpha => Gen3Blend::PreMultiplied,
        Mode::Maximum => Gen3Blend::Maximum,
        Mode::MultiplyAdd => Gen3Blend::MultiplyAdd,
        Mode::AddSrcTimesDstAlpha => Gen3Blend::AddSrcTimesDstAlpha,
        Mode::AddSrcTimesSrcAlpha => Gen3Blend::AddSrcTimesSrcAlpha,
        Mode::InvAlphaBlend => Gen3Blend::InvAlphaBlend,
        Mode::MotionBlurStatic => Gen3Blend::MotionBlurStatic,
        Mode::MotionBlurInhibit => Gen3Blend::MotionBlurInhibit,
        // `opaque_alpha_blend` counts as opaque (`GetIsOpaque`, X360
        // 0x82A9EA18), and the engine draws it with blending off
        // (0x82BCCEC8). The rest are screen and shadow-mask modes and
        // `minimum`/`revsubtract`, which no object's material uses; effects
        // draw those through `effect_blend`.
        Mode::Opaque
        | Mode::OpaqueAlphaBlend
        | Mode::ApplyShadowIntoShadowMask
        | Mode::OverdrawApply
        | Mode::WetScreenEffect
        | Mode::Minimum
        | Mode::RevSubtract
        | Mode::ForgeLightmap
        | Mode::ForgeLightmapInv
        | Mode::ReplaceAllChannels => Gen3Blend::Opaque,
    }
}

/// `bitmap_filter_mode` as the renderer samples it: the MCC filter table
/// and the throttle's cap ([`mcc_sampler_filter`]; Halo 4 and H2AMP share
/// one table), onto the shared enum's meanings.
fn h4_filter(filter: u8) -> BitmapFilterMode {
    let stored = BitmapFilterMode::from_index(i128::from(filter & 0xF)).unwrap_or_default();
    mcc_sampler_filter(Some(blam_tags::game::GameId::Halo4), stored)
}

fn h4_address(address: u8) -> BitmapAddressMode {
    BitmapAddressMode::from_index(i128::from(address)).unwrap_or_default()
}

/// A postprocess texture's mip range as the sampler's LOD clamps, finest
/// first. Its `level of smallest mipmap to use` (+20, the material's
/// `bitmap min mipmap` under bitmap flag 0x80) is `MaxLOD`, and its `level
/// of largest mipmap to use` (+21, `bitmap max mipmap` under 0x100) is
/// `MinLOD`: the material postprocess (H2AMP tag_test 0x14087FAD0, Halo 4
/// sapien 0x140BFA920) copies parameter +81 to +20 and +82 to +21; the
/// submit (H2AMP sapien 0x140C269C0, Halo 4 0x140C279A0) passes +20 as
/// `SetSamplerTextureWithMipRange`'s `maxMipLevel` and +21 as its
/// `minMipLevel`, which the sampler builder writes to `MaxLOD` and
/// `MinLOD` (H2AMP sapien 0x140C96E60). −1 (NONE) leaves that end open.
fn h4_mips(texture: &blam_tags::material::BakedTexture) -> [Option<u8>; 2] {
    let level = |mip: i8| u8::try_from(mip).ok().map(|mip| mip & 0xF);
    [level(texture.max_mip), level(texture.min_mip)]
}

/// The sampler a baked texture's stored address modes, filter and mip
/// range give it. Not carried: the LOD bias (`2 − 0.25 × sharpen mode`,
/// −1 under a `bitmap sharpen mode` of 12, 0 by default): wgpu samplers
/// have no bias.
pub fn h4_sampler(texture: &blam_tags::material::BakedTexture) -> Sampler {
    Sampler {
        address: [h4_address(texture.address_u), h4_address(texture.address_v)],
        filter: h4_filter(texture.filter),
        mips: h4_mips(texture),
    }
}

/// Whether a bitmap tag exists, and whether its first image is a cube,
/// looked up once into `kinds`.
pub fn bitmap_kind(loader: &TagLoader, path: &str, kinds: &mut HashMap<String, Option<bool>>) -> Option<bool> {
    if let Some(known) = kinds.get(path) {
        return *known;
    }
    let found = loader.load(path, "bitmap", *b"bitm").ok().map(|tag| {
        elements(tag.root(), "bitmaps*")
            .first()
            .and_then(|image| image.field("type"))
            .is_some_and(|kind| kind.enum_is("cube map"))
    });
    kinds.insert(path.to_owned(), found);
    found
}

/// Each of a bitmap's `count` images, in its own slot: an image that does
/// not read is stood in for by `first`, so the images after it keep their
/// places for the frame index (and a texture array its layers).
pub fn bitmap_frames(
    reader: &TagLoader,
    path: &str,
    count: usize,
    kind: SamplerKind,
    first: &Arc<Image>,
) -> Vec<Arc<Image>> {
    (0..count)
        .map(|at| {
            i16::try_from(at)
                .ok()
                .and_then(|at| read_gen3_bitmap(reader, path, at, kind))
                .map_or_else(|| Arc::clone(first), |(image, ..)| image)
        })
        .collect()
}

/// `material` baked over its `shader`, each bitmap's kind looked up once
/// into `kinds`.
pub fn bake_material(
    loader: &TagLoader,
    material: &Material,
    shader: &MaterialShader,
    kinds: &mut HashMap<String, Option<bool>>,
) -> BakedMaterial {
    let lookup = |path: &str| bitmap_kind(loader, path, kinds);
    // The lookup needs the cache mutably; the bake only reads.
    let lookup = std::cell::RefCell::new(lookup);
    bake(material, shader, &|path: &str| (lookup.borrow_mut())(path))
}

/// The baked material's `color_map`, which a slot-drawn material shows,
/// decoded once into `bitmaps`.
pub fn color_map(loader: &TagLoader, baked: &BakedMaterial, bitmaps: &mut BitmapCache) -> Option<TextureImage> {
    let color = baked.textures.iter().find(|texture| texture.parameter == "color_map")?;
    let binding = SlotBitmap {
        path: color.bitmap.clone(),
        image_index: 0,
        repeat_x: true,
        repeat_y: true,
        scale: baked
            .texture_constants
            .get(usize::from(color.sampler))
            .map_or([1.0, 1.0], |xform| [xform[0], xform[1]]),
    };
    cached_bitmap(loader, &binding, bitmaps)
}

/// `rasterizer_globals`' explicit shader `index`: the path its `field`
/// (`explicit vertex shader` or `explicit pixel shader`) names, or why there
/// is none.
pub fn explicit_shader_path(loader: &TagLoader, index: usize, field: &str) -> Result<String, String> {
    let globals = loader
        .load("globals\\rasterizer_globals", "rasterizer_globals", *b"rasg")
        .map_err(|error| error.to_string())?;
    let explicit = elements(globals.root(), "explicit shaders");
    let entry = explicit.get(index).ok_or_else(|| format!("no explicit shader {index}"))?;
    entry
        .read_tag_ref_path(field)
        .filter(|path| !path.is_empty())
        .ok_or_else(|| format!("no {field}"))
}
