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

/// A Halo 4 `material` as its passes are chosen from it: baked over its
/// shader, with what its shader's flags and its own make of it.
pub struct H4MaterialDescription {
    /// The material baked over its shader ([`bake_material`]).
    pub baked: BakedMaterial,
    /// A decal shader's one technique (`techniques_decals.fxh`) writes the
    /// albedo target.
    pub decal: bool,
    pub hologram: bool,
    pub blended_hologram: bool,
    /// A decal the material puts after the lights (`materialFlags` bit 1,
    /// `decal post lighting`); ahead of them otherwise.
    pub after_lighting: bool,
    /// The scene blend: the baked mode's ([`h4_blend`]), but opaque for a
    /// hologram (below).
    pub blend: Gen3Blend,
}

impl H4MaterialDescription {
    /// `material` (rooted at `root`) baked over `shader`, each bitmap's kind
    /// looked up once into `kinds`.
    pub fn describe(
        loader: &TagLoader,
        root: blam_tags::TagStruct<'_>,
        material: &Material,
        shader: &MaterialShader,
        kinds: &mut HashMap<String, Option<bool>>,
    ) -> Self {
        use blam_tags::material::shader_flags;
        let baked = bake_material(loader, material, shader, kinds);
        let decal = shader.flags & shader_flags::IS_DECAL != 0;
        let hologram = shader.flags & shader_flags::IS_HOLOGRAM != 0;
        let blended_hologram = shader.flags & shader_flags::IS_BLENDED_HOLOGRAM != 0;
        // Outside a cinematic `GetHologramTransparentMode` (X360 0x83B2E7B8)
        // returns `g_disableHologramOrderIndependentTransparency`, which is 1, so
        // `handle_object_part` (0x83B2EB80) draws every hologram not on layer 3
        // in pass 0 (opaque, depth written, back faces culled, blended ones
        // clipped at 1, through pass 16's entry, `single_pass_single_probe`), and
        // draws the blended ones whose own blend is not opaque again in pass 2
        // (`RenderHolograms`, 0x829B63C8, "hologram_blended"). The scene blend is
        // forced opaque here because passes 0, 2 and 3 set their own states; the
        // baked mode stays on the submit for passes 2 and 3.
        let blend = if hologram || blended_hologram {
            Gen3Blend::Opaque
        } else {
            h4_blend(baked.alpha_blend_mode)
        };
        let after_lighting = decal && crate::tag_files::tag_fields::has_flag(root, "flags", "decal post lighting");
        Self { baked, decal, hologram, blended_hologram, after_lighting, blend }
    }

    /// Either kind of hologram.
    pub fn any_hologram(&self) -> bool {
        self.hologram || self.blended_hologram
    }

    /// `opaque_alpha_blend` also draws in the transparent pass, through a
    /// single-pass entry under `alpha_blend` (`material_submit_volatile_per_shader`,
    /// X360 0x83B08008), for the edges its opaque pass clipped away; not a
    /// hologram's.
    pub fn draws_fringe(&self) -> bool {
        self.baked.alpha_blend_mode == MaterialAlphaBlendMode::OpaqueAlphaBlend && !self.any_hologram()
    }

    /// How `handle_object_part` clips it: a blended hologram below full
    /// alpha, a plain one as a hologram.
    pub fn hologram_clip(&self) -> Option<crate::render_methods::material_submit_halo4::HologramKind> {
        use crate::render_methods::material_submit_halo4::HologramKind;
        if self.blended_hologram {
            Some(HologramKind::Blended)
        } else {
            self.hologram.then_some(HologramKind::Plain)
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blend_modes_take_the_states_their_names_describe() {
        use blam_tags::material::MaterialAlphaBlendMode as Mode;
        assert_eq!(h4_blend(Mode::Opaque), Gen3Blend::Opaque);
        assert_eq!(
            h4_blend(Mode::OpaqueAlphaBlend),
            Gen3Blend::Opaque,
            "opaque_alpha_blend counts as opaque"
        );
        assert_eq!(h4_blend(Mode::AlphaBlend), Gen3Blend::AlphaBlend);
        assert_eq!(h4_blend(Mode::AlphaBlendMax), Gen3Blend::AlphaBlend);
        assert_eq!(
            h4_blend(Mode::AlphaBlendAdditiveTransparent),
            Gen3Blend::Additive,
            "alpha_blend_additive_transparent"
        );
        assert_eq!(h4_blend(Mode::AddSrcTimesSrcAlpha), Gen3Blend::AddSrcTimesSrcAlpha);
        assert_eq!(h4_blend(Mode::InvAlphaBlend), Gen3Blend::InvAlphaBlend);
    }

    /// ZAN-FOAM: `ca_zan_water_foam_01`'s colour maps set `bitmap min mipmap`
    /// 3 (flag 0x80), clamp in v and filter mode 4. The game samples them with
    /// `MaxLOD` 3 and anisotropy 4 (the `level of smallest mipmap to use`
    /// goes to `MaxLOD`: tag_test 0x14087FAD0 → sapien 0x140C269C0 →
    /// 0x140C96E60). The control, `ca_zan_water_foam_03`, sets no mip range:
    /// both ends open.
    #[test]
    fn h2amp_foam_colour_maps_take_their_mip_range_as_lod_clamps() {
        let Some(source) = crate::tag_files::test_kits::kit_source(blam_tags::game::GameId::Halo2Amp) else { return };
        let reader = crate::tag_files::test_kits::kit_loader(&source);
        let mut kinds = HashMap::new();
        let mut samplers = |path: &str| -> Vec<(String, Sampler, u8)> {
            let tag = reader.load(path, "material", *b"mat ").expect("the material reads");
            let material = Material::from_tag(&tag);
            let shader = reader.load(&material.shader, "material_shader", *b"mats").expect("the material shader reads");
            let shader = MaterialShader::from_tag(&shader);
            let baked = bake_material(&reader, &material, &shader, &mut kinds);
            baked.textures.iter().filter(|t| t.parameter.starts_with("color_map") || t.parameter == "normal_map").map(|t| (t.parameter.clone(), h4_sampler(t), t.mip_bias_mode)).collect()
        };
        let foam_01 = samplers("levels\\sway\\ca_zanzibar\\materials\\ca_zan_water_foam_01");
        let foam_03 = samplers("levels\\sway\\ca_zanzibar\\materials\\ca_zan_water_foam_03");
        println!("foam_01 {foam_01:?}\nfoam_03 {foam_03:?}");
        let color_map = |list: &[(String, Sampler, u8)]| list.iter().find(|(name, _, _)| name == "color_map").map(|(_, s, _)| *s).expect("a color_map");
        let ours = color_map(&foam_01);
        assert_eq!(ours.mips, [None, Some(3)], "foam_01's color_map: MaxLOD 3");
        assert_eq!(ours.address, [BitmapAddressMode::Wrap, BitmapAddressMode::Clamp]);
        assert_eq!(ours.filter, BitmapFilterMode::Anisotropic4Expensive, "filter mode 4 is 4× anisotropic");
        assert!(foam_01.iter().filter(|(name, _, _)| name.starts_with("color_map")).all(|(_, s, _)| s.mips == [None, Some(3)]), "color_map2 sets the same range");
        // The LOD bias (`2 − 0.25 × mode`): sharpen mode 12 under flag 0x20 is
        // −1; the control, the normal map without the flag, keeps mode 8 (none).
        let bias = |list: &[(String, Sampler, u8)], name: &str| list.iter().find(|(known, _, _)| known == name).map(|(_, _, mode)| crate::bitmaps::bitmap_images::LodBias { mode: *mode, by_height: false }.at(0)).expect("the texture");
        assert_eq!(bias(&foam_01, "color_map"), -1.0, "foam_01's color_map sharpens");
        assert_eq!(bias(&foam_01, "normal_map"), 0.0, "control: the normal map sets no sharpen mode");
        assert_eq!(color_map(&foam_03).mips, [None, None], "control: foam_03 sets no range");
    }
}
