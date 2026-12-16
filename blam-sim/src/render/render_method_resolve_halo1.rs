//! What a Halo CE model's material draws as, beside its shader (Ares
//! `render_methods/render_method_definitions.cpp` is Halo 3's counterpart):
//! whether it is an object's overlay, and which image of its bitmaps it draws.

/// How a Halo CE material is drawn, beside its shader.
#[derive(Debug, Clone, Default)]
pub struct CeMaterialLook {
    /// Drawn over the whole model, from no batch of its own: an object's
    /// `modifier shader`.
    pub overlay: bool,
    /// Which image of each bitmap it draws, wrapping at their count.
    pub permutation: usize,
}

/// A Halo CE shader's flags by name. Its root holds a `flags` field per
/// section (the shader's own and its kind's) and sometimes `extra flags`,
/// whose options don't repeat, so a name is asked of each.
#[derive(Clone, Copy)]
pub struct ShaderFlags<'a>(TagStruct<'a>);

impl<'a> ShaderFlags<'a> {
    pub fn of(root: TagStruct<'a>) -> Self {
        Self(root)
    }

    /// Whether the option `name` is set in any of the root's flags.
    pub fn has(&self, name: &str) -> bool {
        has_flag_in_any(self.0, "flags", name) || has_flag_in_any(self.0, "extra flags", name)
    }
}

use crate::bitmaps::bitmap_texels::TextureImage;
use crate::render_methods::material_resolve::binding::{BitmapCache, SlotBitmap, cached_bitmap};
use crate::render_methods::material_resolve::slots::TextureSlot;
use crate::render_methods::material_resolve::textures::{DetailComposition, DetailFunction, MaterialTextures};
use crate::render_methods::render_method_options_halo1::{CeDetailFunction, CeDetailMask};
use crate::tag_files::tag_fields::{has_flag_in_any, scale_or_one};
use crate::tag_files::tag_loader::TagLoader;
use crate::tag_files::tag_options_halo1::CeOption;
use blam_tags::TagStruct;
use std::collections::HashMap;

/// A Halo CE shader's slot maps and how its detail map combines, as
/// `ShaderModel()` in the kit's `fx/model_common.h` does it and
/// `rasterizer_model_draw_{model,environment}_shader_pp` (CE Anniversary
/// X360) feed it.
///
/// - `shader_model`: base, multipurpose and detail maps; the detail map tiles
///   at `(detail map scale, detail map scale · detail map v-scale)` over the
///   base coordinates, which `map u/v-scale` scales; its `detail function`
///   and `detail mask` combine it; alpha test on the base map's alpha unless
///   the shader is `not alpha-tested` or an `alpha-blended decal`.
/// - `shader_environment` on a model draws through the same function with no
///   mask: base map, primary detail map at its scale by the `detail map
///   function`, and — only when `alpha-tested` — the bump map bound in the
///   alpha-test slot, whose alpha is the test.
///
/// Any other group binds no slot. `permutation` picks each bitmap's image
/// ([`halo1_image_index`]); `image_counts` and `bitmaps` are the resolve's
/// caches.
pub fn resolve_halo1_slots(
    loader: &TagLoader,
    root: TagStruct<'_>,
    group: [u8; 4],
    permutation: usize,
    image_counts: &mut HashMap<String, usize>,
    bitmaps: &mut BitmapCache,
) -> MaterialTextures {
    let flags = ShaderFlags::of(root);
    let has = |flag: &str| flags.has(flag);
    // Both scale fields store 0 for "unset" (the cyborg ships `detail map
    // v-scale` 0): `scale_or_one` reads that as 1.
    let mut bind = |path: Option<String>, scale: [f32; 2]| -> Option<TextureImage> {
        let path = path.filter(|path| !path.is_empty())?;
        let image_index = halo1_image_index(loader, &path, permutation, image_counts);
        let binding = SlotBitmap {
            path,
            image_index: i16::try_from(image_index).unwrap_or(i16::MAX),
            repeat_x: true,
            repeat_y: true,
            scale,
        };
        cached_bitmap(loader, &binding, bitmaps)
    };
    let detail_function = |field: &str| match CeDetailFunction::read(root, field).unwrap_or_default() {
        CeDetailFunction::Multiply => DetailFunction::Multiply,
        CeDetailFunction::DoubleBiasedAdd => DetailFunction::BiasedAdd,
        CeDetailFunction::DoubleBiasedMultiply => DetailFunction::BiasedMultiply,
    };

    let mut textures = MaterialTextures::default();
    match &group {
        b"soso" => {
            let ModelShaderScales { map, detail, detail_v } = ModelShaderScales::of(root);
            textures.slots[TextureSlot::Base as usize] = bind(root.read_tag_ref_path("base map"), map);
            textures.slots[TextureSlot::Multipurpose as usize] = bind(root.read_tag_ref_path("multipurpose map"), map);
            textures.slots[TextureSlot::Detail as usize] =
                bind(root.read_tag_ref_path("detail map"), [map[0] * detail, map[1] * detail * detail_v]);
            textures.detail = DetailComposition {
                function: detail_function("detail function"),
                mask: CeDetailMask::read(root, "detail mask").unwrap_or_default().number() as u8,
                xbox_channel_order: has("multipurpose map uses OG Xbox channel order"),
            };
            if !has("not alpha-tested") && !has("alpha-blended decal") {
                let base = textures.slots[TextureSlot::Base as usize].clone();
                textures.slots[TextureSlot::AlphaTest as usize] = base;
            }
        }
        b"senv" => {
            textures.slots[TextureSlot::Base as usize] = bind(root.read_tag_ref_path("base map"), [1.0; 2]);
            textures.slots[TextureSlot::Detail as usize] = bind(
                root.read_tag_ref_path("primary detail map"),
                [scale_or_one(root.read_real("primary detail map scale")); 2],
            );
            textures.detail = DetailComposition {
                function: detail_function("detail map function"),
                ..Default::default()
            };
            if has("alpha-tested") {
                textures.slots[TextureSlot::AlphaTest as usize] = bind(root.read_tag_ref_path("bump map"), [1.0; 2]);
            }
        }
        _ => {}
    }
    textures
}

/// The image a Halo CE permutation picks of a bitmap: `rasterizer_set_texture`
/// wraps it at the bitmap's count.
pub fn halo1_image_index(
    loader: &TagLoader,
    path: &str,
    permutation: usize,
    counts: &mut HashMap<String, usize>,
) -> usize {
    if permutation == 0 {
        return 0;
    }
    permutation % halo1_bitmap_count(loader, path, counts).max(1)
}

/// How many images the bitmap at `path` holds, read once into `counts`; 1
/// for one that won't load.
pub fn halo1_bitmap_count(loader: &TagLoader, path: &str, counts: &mut HashMap<String, usize>) -> usize {
    *counts.entry(path.to_owned()).or_insert_with(|| {
        loader
            .load(path, "bitmap", *b"bitm")
            .ok()
            .and_then(|tag| blam_tags::bitmap::Bitmap::new(&tag).ok().map(|bitmap| bitmap.len()))
            .unwrap_or(1)
    })
}

/// A map's `map u-scale` and `map v-scale` as the shader's postprocess
/// leaves them (MCC `shader_postprocess` 0x5A6780, sapien): a 0 takes the
/// other axis's scale, and both 0 are 1. So for a transparent shader's maps
/// (`shader_transparent_generic_postprocess` 0x5A63F0, chicago's inline case,
/// `shader_transparent_chicago_extended_postprocess` 0x5A6530) and for a
/// `shader_model`'s own pair (`shader_model_postprocess` 0x5A6250, +156 and
/// +160; its detail scales default to 1 each on their own). b30's `waves`
/// detail map stores `(0, 18)`, drawn `(18, 18)`; read as `(1, 18)` it
/// smeared the surf into streaks.
pub fn map_scale(u: f32, v: f32) -> [f32; 2] {
    let u = if u == 0.0 { v } else { u };
    let v = if v == 0.0 { u } else { v };
    if u == 0.0 && v == 0.0 { [1.0, 1.0] } else { [u, v] }
}

/// A `shader_model`'s map scales as `shader_model_postprocess` (MCC
/// 0x5A6250) leaves them: `map u-scale`/`map v-scale` by [`map_scale`]
/// (a 0 takes the other's, both 0 are 1), `detail map scale` and `detail map
/// v-scale` each 0 read as 1 ([`scale_or_one`]).
pub struct ModelShaderScales {
    pub map: [f32; 2],
    pub detail: f32,
    pub detail_v: f32,
}

impl ModelShaderScales {
    pub fn of(root: TagStruct<'_>) -> Self {
        Self {
            map: map_scale(root.read_real("map u-scale").unwrap_or(0.0), root.read_real("map v-scale").unwrap_or(0.0)),
            detail: scale_or_one(root.read_real("detail map scale")),
            detail_v: scale_or_one(root.read_real("detail map v-scale")),
        }
    }
}
