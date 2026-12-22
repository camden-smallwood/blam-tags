//! What Halo 4's and Halo 2 Anniversary's `material`s name by number: the entry
//! points their passes come from, their blend modes as blend states, their
//! baked textures' samplers, and `rasterizer_globals`' explicit shaders.

use blam_tags::material::BakedTexture;
use blam_tags::render_method::{AlphaBlendMode, BitmapAddressMode, BitmapFilterMode};

use crate::bitmaps::bitmap_images::Sampler;
use crate::tag_files::Tags;

/// Entry points (`entry_point_enum`) the passes are taken from.
pub const ENTRY_DEFAULT: usize = 0;

pub const ENTRY_ALBEDO: usize = 1;

pub const ENTRY_STATIC_PROBE: usize = 8;

pub const ENTRY_SINGLE_PASS_SINGLE_PROBE: usize = 23;

/// `alpha_blend_mode_enum` as the blend state it draws with. Kit objects use
/// opaque, alpha_blend, additive, opaque_alpha_blend, pre_multiplied_alpha,
/// add_src_times_srcalpha, multiply, inv_alpha_blend, alpha_blend_max and
/// maximum (`materials.md` §2.3).
pub fn h4_blend(mode: AlphaBlendMode) -> AlphaBlendMode {
    use AlphaBlendMode as Mode;
    match mode {
        Mode::Additive | Mode::AlphaBlendAdditiveTransparent => Mode::Additive,
        // `alpha_blend_max` differs only in its alpha's MAX, which is read
        // as coverage. One kit material uses it.
        Mode::AlphaBlend | Mode::AlphaBlendConstant | Mode::AlphaBlendMax => Mode::AlphaBlend,
        // Halo 3's thirteen draw as themselves (Halo 3's table's last entry
        // is no Halo 4 option).
        Mode::Multiply
        | Mode::DoubleMultiply
        | Mode::PreMultipliedAlpha
        | Mode::Maximum
        | Mode::MultiplyAdd
        | Mode::AddSrcTimesDstAlpha
        | Mode::AddSrcTimesSrcAlpha
        | Mode::InvAlphaBlend
        | Mode::MotionBlurStatic
        | Mode::MotionBlurInhibit
        | Mode::AddSrcTimesSrcAlphaAccumAlpha => mode,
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
        | Mode::ReplaceAllChannels => Mode::Opaque,
    }
}

/// The mode as the tag stores it;
/// [`mcc_sampler_filter`](crate::bitmaps::bitmap_images::mcc_sampler_filter)
/// says how the game samples it.
fn h4_filter(filter: u8) -> BitmapFilterMode {
    BitmapFilterMode::from_index(i128::from(filter & 0xF)).unwrap_or_default()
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
fn h4_mips(texture: &BakedTexture) -> [Option<u8>; 2] {
    let level = |mip: i8| u8::try_from(mip).ok().map(|mip| mip & 0xF);
    [level(texture.max_mip), level(texture.min_mip)]
}

/// The sampler a baked texture's stored address modes, filter and mip range
/// give it. Its level-of-detail bias is
/// [`MethodBitmap::lod_bias`](crate::render_methods::render_method_forms::MethodBitmap::lod_bias).
pub fn h4_sampler(texture: &BakedTexture) -> Sampler {
    let across = h4_address(texture.address_u);
    Sampler {
        address: [across, h4_address(texture.address_v)],
        // A material has no mode for a volume's third axis.
        address_w: across,
        filter: h4_filter(texture.filter),
        mips: h4_mips(texture),
    }
}

/// `rasterizer_globals`' explicit shader `index`: the path its `field`
/// (`explicit vertex shader` or `explicit pixel shader`) names, or why there
/// is none.
pub fn explicit_shader_path(tags: &Tags, index: usize, field: &str) -> Result<String, String> {
    let globals = tags.tag((b"rasg", r"globals\rasterizer_globals")).map_err(|error| error.to_string())?;
    let explicit = globals.root().elements("explicit shaders");
    let entry = explicit.get(index).ok_or_else(|| format!("no explicit shader {index}"))?;
    entry
        .read_tag_ref_path(field)
        .filter(|path| !path.is_empty())
        .ok_or_else(|| format!("explicit shader {index} has no {field}"))
}

#[cfg(test)]
mod tests {
    use blam_tags::game::GameId;

    use super::*;
    use crate::render_methods::render_method_forms::{FinishedMaterial, MethodBitmap, MethodPlace};
    use crate::tag_files::test_kits::kit;

    #[test]
    fn blend_modes_take_the_states_their_names_describe() {
        use blam_tags::render_method::AlphaBlendMode as Mode;
        assert_eq!(h4_blend(Mode::Opaque), AlphaBlendMode::Opaque);
        assert_eq!(
            h4_blend(Mode::OpaqueAlphaBlend),
            AlphaBlendMode::Opaque,
            "opaque_alpha_blend counts as opaque"
        );
        assert_eq!(h4_blend(Mode::AlphaBlend), AlphaBlendMode::AlphaBlend);
        assert_eq!(h4_blend(Mode::AlphaBlendMax), AlphaBlendMode::AlphaBlend);
        assert_eq!(
            h4_blend(Mode::AlphaBlendAdditiveTransparent),
            AlphaBlendMode::Additive,
            "alpha_blend_additive_transparent"
        );
        assert_eq!(h4_blend(Mode::AddSrcTimesSrcAlpha), AlphaBlendMode::AddSrcTimesSrcAlpha);
        assert_eq!(h4_blend(Mode::InvAlphaBlend), AlphaBlendMode::InvAlphaBlend);
    }

    /// `ca_zan_water_foam_01`'s color maps set `bitmap min mipmap` 3 (flag
    /// 0x80), clamp in v and filter mode 4. The game samples them with `MaxLOD`
    /// 3 (the `level of smallest mipmap to use` goes to `MaxLOD`: tag_test
    /// 0x14087FAD0, sapien 0x140C269C0, 0x140C96E60). The control,
    /// `ca_zan_water_foam_03`, sets no mip range: both ends open.
    #[test]
    fn h2amp_foam_color_maps_take_their_mip_range_as_lod_clamps() {
        let Some(kit) = kit(GameId::Halo2Amp) else { return };
        let tags = kit.tags();
        let bitmap = |path: &str, name: &str| -> MethodBitmap {
            let material = tags.runtime::<FinishedMaterial>((b"mat ", path), &MethodPlace::Tag).expect("the material reads");
            material.parameter(name).and_then(|parameter| parameter.bitmap.clone()).expect("the texture")
        };
        let foam_01 = r"levels\sway\ca_zanzibar\materials\ca_zan_water_foam_01";
        let ours = bitmap(foam_01, "color_map");
        assert_eq!(ours.sampler.mips, [None, Some(3)], "MaxLOD 3");
        assert_eq!(ours.sampler.address, [BitmapAddressMode::Wrap, BitmapAddressMode::Clamp]);
        assert_eq!(ours.sampler.filter, BitmapFilterMode::Anisotropic2Expensive, "the stored mode");
        assert_eq!(bitmap(foam_01, "color_map2").sampler.mips, [None, Some(3)]);
        // The bias is `2 - 0.25 * mode`: sharpen mode 12 under flag 0x20.
        assert_eq!(ours.lod_bias.at(0), -1.0);
        assert_eq!(bitmap(foam_01, "normal_map").lod_bias.at(0), 0.0, "the control: no sharpen mode of its own");
        let foam_03 = r"levels\sway\ca_zanzibar\materials\ca_zan_water_foam_03";
        assert_eq!(bitmap(foam_03, "color_map").sampler.mips, [None, None], "the control: no range");
    }
}
