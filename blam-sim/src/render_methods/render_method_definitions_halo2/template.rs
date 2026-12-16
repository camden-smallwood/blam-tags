//! A Halo 2 shader template's defaults as a shader inherits them: what a
//! parameter the shader leaves out draws with, its tiling and which of a
//! shader's scale animations the compiler applies to it, read once per
//! template; and the levels a pass's map stores past its top.

use super::passes::template_takes_animation;
use crate::bitmaps::bitmap_images::{Image, bitmap_stored_levels_lazy};
use crate::bitmaps::bitmap_stored::stored_levels;
use crate::render::pass_animation_dx9::animation_function;
use crate::tag_files::tag_loader::TagLoader;
use blam_tags::TagStruct;
use std::collections::HashMap;
use std::sync::Arc;

/// One Halo 2 template parameter's defaults: what a shader that does not
/// override the parameter draws with.
pub struct H2TemplateParameter {
    /// Empty when the template names none (`lightmap_alphatest_map` in most).
    pub default_bitmap: String,
    /// The tiling a shader inherits; 16 for `detail_map`, as in Halo 3's
    /// option defaults. 0 is how many templates spell "untiled".
    pub bitmap_scale: f32,
    /// Whether the compiler applies a shader's `bitmap scale uniform` /
    /// `bitmap scale x` and `y` here (`passes::template_takes_animation`).
    pub takes_scale: [bool; 2],
}

/// A Halo 2 `shader_template`'s parameters by name, plus whether it alpha
/// tests.
pub struct H2TemplateDefaults {
    pub parameters: HashMap<String, H2TemplateParameter>,
    pub alpha_tested: bool,
}

/// A shader's `parameters` block by name, the first of a name winning.
pub fn h2_shader_parameters<'a>(root: TagStruct<'a>) -> HashMap<String, TagStruct<'a>> {
    let mut parameters = HashMap::new();
    if let Some(block) = root.field("parameters").and_then(|field| field.as_block()) {
        for parameter in block.iter() {
            if let Some(name) = parameter.read_string_id("name") {
                parameters.entry(name).or_insert(parameter);
            }
        }
    }
    parameters
}

/// A parameter's tiling: what the shader authors over the template's
/// default, of what the template's parameter lets the compiler apply
/// (`takes_scale`; nothing when `templated` and the template has no such
/// parameter, everything without a template).
pub fn h2_bitmap_scale(
    authored: Option<&TagStruct<'_>>,
    defaults: Option<&H2TemplateParameter>,
    templated: bool,
) -> [f32; 2] {
    let positive = |scale: f32| (scale.is_finite() && scale > 0.0).then_some(scale);
    let inherited = defaults
        .and_then(|defaults| positive(defaults.bitmap_scale))
        .unwrap_or(1.0);
    let [uniform, axes] = match defaults {
        Some(defaults) => defaults.takes_scale,
        None => [!templated; 2],
    };
    authored
        .and_then(|parameter| h2_scale_animation(parameter, uniform, axes))
        .map(|[x, y]| {
            [
                x.and_then(positive).unwrap_or(inherited),
                y.and_then(positive).unwrap_or(inherited),
            ]
        })
        .unwrap_or([inherited, inherited])
}

/// A Halo 2 parameter's own tiling, per axis, from its animation properties:
/// each function's value at rest. `bitmap scale uniform` sets both axes; the
/// `x`/`y` pair (all `brute_head`'s detail map carries) sets one each. An axis
/// nothing authors is `None`, left to the template's default.
///
/// `uniform` / `axes`: whether the template lets the compiler apply
/// `bitmap scale uniform` / `bitmap scale x` and `y` at all.
pub fn h2_scale_animation(parameter: &TagStruct<'_>, uniform: bool, axes: bool) -> Option<[Option<f32>; 2]> {
    let block = parameter.field("animation properties")?.as_block()?;
    let value_of = |kind: &str| {
        let taken = if kind == "bitmap scale uniform" { uniform } else { axes };
        if !taken {
            return None;
        }
        (0..block.len())
            .filter_map(|index| block.element(index))
            .find(|property| property.read_enum_option("type").as_deref() == Some(kind))
            .and_then(|property| Some(animation_function(&property)?.evaluate(0.0, 0.0)))
            .filter(|value| value.is_finite())
    };
    let uniform = value_of("bitmap scale uniform");
    let axes = [
        value_of("bitmap scale x").or(uniform),
        value_of("bitmap scale y").or(uniform),
    ];
    axes.iter().any(Option::is_some).then_some(axes)
}

/// The template at `path`'s defaults, read once into `cache`.
pub fn cached_h2_template(
    reader: &TagLoader,
    path: &str,
    cache: &mut HashMap<String, Option<Arc<H2TemplateDefaults>>>,
) -> Option<Arc<H2TemplateDefaults>> {
    if let Some(cached) = cache.get(path) {
        return cached.clone();
    }
    let loaded = reader
        .load(path, "shader_template", *b"stem")
        .ok()
        .map(|template| {
            let mut parameters = HashMap::new();
            if let Some(categories) = template
                .root()
                .field("categories")
                .and_then(|f| f.as_block())
            {
                for category in categories.iter() {
                    let Some(block) = category.field("parameters").and_then(|f| f.as_block())
                    else {
                        continue;
                    };
                    for parameter in block.iter() {
                        let Some(name) = parameter.read_string_id("name") else {
                            continue;
                        };
                        parameters.entry(name).or_insert(H2TemplateParameter {
                            default_bitmap: parameter
                                .read_tag_ref_path("default bitmap")
                                .unwrap_or_default(),
                            bitmap_scale: parameter.read_real("bitmap scale").unwrap_or(0.0),
                            takes_scale: ["bitmap scale uniform", "bitmap scale x"].map(|property| template_takes_animation(Some(parameter), property)),
                        });
                    }
                }
            }
            let leaf = blam_tags::paths::name(path);
            Arc::new(H2TemplateDefaults {
                parameters,
                alpha_tested: leaf.contains("alpha_test"),
            })
        });
    cache.insert(path.to_owned(), loaded.clone());
    loaded
}

/// The levels the bitmap at `path` stores past `image`, its decode: what
/// the game samples, since it generates no mips at load (a Halo 2 bitmap's
/// `processed pixel data` holds `mipmap count` levels past the top, and the
/// kit's are whole chains: masterchief's 512² maps 9, `metal_dirty`'s 128²
/// 7, the 64² armor cube 6, the cube's levels lying level-major; a volume's
/// too, SH-GAME: `halo2_tag_test` 0x90AEE0 creates the shields'
/// `plasma_shield_noise` at its `mipmap count` + 1 levels). Empty for a
/// bitmap built without mips (`mipmap count` 0), which the game samples at
/// its one level however small it draws.
///
/// MIP-RULE: `bitmap_stored_levels` reads them (or a flat's decode
/// registered them): a map decoded below its tag's size continues from the
/// level it is, and stored levels that cannot continue `image` (a cube or
/// volume not at its tag's size) or a level that does not decode end the
/// levels, where before both renderers generated a chain. `None` only where
/// the tag does not load.
pub fn h2_stored_mips(
    reader: &TagLoader,
    path: &str,
    image: &Image,
) -> Option<Arc<[Image]>> {
    let tag = reader.load(path, "bitmap", *b"bitm").ok()?;
    Some(
        stored_levels(image)
            .unwrap_or_else(|| bitmap_stored_levels_lazy(reader, path, &tag, 0, image)),
    )
}
