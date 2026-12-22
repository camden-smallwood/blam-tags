//! A gen3 render method's categories and the options chosen in them, typed
//! (Ares `render_methods/render_method_definitions.h`,
//! `c_render_method_definition`'s categories and options).
//!
//! A render method stores one option index per category of its definition,
//! and both the category's place and the option's place differ from one
//! definition to the next (`blend_mode` is category 1 of
//! `particle.render_method_definition` and 7 of `shader`'s). Only the names
//! are stable, so code names a category once ([`RenderMethodCategory`]) and
//! reads its choice by option NAME through the definition
//! ([`RenderMethodOptions`]), never by index.
//!
//! The option lists are the kits' (Halo 3, ODST and Reach
//! `shaders\*.render_method_definition`); an enum holds every option of its
//! category that a definition read here lists, and a name it does not hold
//! reads as `None`. A game whose definition lacks a category reads `None`
//! for it as well.

use blam_tags::render_method::RenderMethodDefinition;

/// A render method definition's category, by the name every definition
/// gives it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RenderMethodCategory {
    Albedo,
    AlphaTest,
    BlackPoint,
    BlendMode,
    BumpMapping,
    DepthFade,
    Fog,
    FrameBlend,
    Lighting,
    RenderPass,
    RenderTargets,
    SelfIllumination,
    SpecializedRendering,
    Specular,
    Warp,
}

impl RenderMethodCategory {
    /// Its name in the definitions' `categories[]`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Albedo => "albedo",
            Self::AlphaTest => "alpha_test",
            Self::BlackPoint => "black_point",
            Self::BlendMode => "blend_mode",
            Self::BumpMapping => "bump_mapping",
            Self::DepthFade => "depth_fade",
            Self::Fog => "fog",
            Self::FrameBlend => "frame_blend",
            Self::Lighting => "lighting",
            Self::RenderPass => "render_pass",
            Self::RenderTargets => "render_targets",
            Self::SelfIllumination => "self_illumination",
            Self::SpecializedRendering => "specialized_rendering",
            Self::Specular => "specular",
            Self::Warp => "warp",
        }
    }
}

/// A category's options, read by name. Implemented by
/// `render_method_options!`.
pub trait RenderMethodOptionName: Copy + PartialEq + 'static {
    /// Each option and its name.
    const NAMED: &'static [(Self, &'static str)];

    /// The option named `name`; `None` for a name the list does not hold.
    fn named(name: &str) -> Option<Self> {
        Self::NAMED.iter().find(|(_, known)| *known == name).map(|(option, _)| *option)
    }

    /// Its name in the definitions.
    fn name(self) -> &'static str {
        Self::NAMED.iter().find(|(option, _)| *option == self).map_or("", |(_, name)| name)
    }
}

/// Declares a fieldless enum of a category's option names and implements
/// [`RenderMethodOptionName`] for it.
macro_rules! render_method_options {
    (
        $(#[$meta:meta])*
        $vis:vis enum $name:ident {
            $($(#[$variant_meta:meta])* $variant:ident = $label:literal),* $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        $vis enum $name {
            $($(#[$variant_meta])* $variant),*
        }

        impl RenderMethodOptionName for $name {
            const NAMED: &'static [(Self, &'static str)] = &[$((Self::$variant, $label)),*];
        }
    };
}

render_method_options! {
    /// The `off` / `on` categories: `fog`, `black_point`, `frame_blend`.
    pub enum OnOff {
        Off = "off",
        On = "on",
    }
}

render_method_options! {
    /// `depth_fade`: Halo 3's and ODST's `off` / `on`, Reach's particle
    /// `low_res` and `palette_shift`, and Reach's light volume `biased`.
    pub enum DepthFadeOption {
        Off = "off",
        On = "on",
        LowRes = "low_res",
        PaletteShift = "palette_shift",
        Biased = "biased",
    }
}

render_method_options! {
    /// A light volume's `albedo` (Reach's `circular` is the only one read
    /// by name; `diffuse_only` the other).
    pub enum LightVolumeAlbedo {
        Circular = "circular",
        DiffuseOnly = "diffuse_only",
    }
}

render_method_options! {
    /// `self_illumination` as particles list it.
    pub enum ParticleSelfIllumination {
        None = "none",
        ConstantColor = "constant_color",
    }
}

render_method_options! {
    /// A particle's `specialized_rendering`: Halo 3's four distortions, of
    /// which ODST and Reach keep the first two.
    pub enum SpecializedRendering {
        None = "none",
        Distortion = "distortion",
        DistortionExpensive = "distortion_expensive",
        DistortionDiffuse = "distortion_diffuse",
        DistortionExpensiveDiffuse = "distortion_expensive_diffuse",
    }
}

impl SpecializedRendering {
    /// Whether it is one of the distortions.
    pub fn is_distortion(self) -> bool {
        self != Self::None
    }
}

render_method_options! {
    /// A particle's `lighting`: Halo 3's and ODST's ravi orders, Reach's own.
    pub enum ParticleLightingOption {
        None = "none",
        PerPixelRaviOrder3 = "per_pixel_ravi_order_3",
        PerVertexRaviOrder0 = "per_vertex_ravi_order_0",
        PerPixelSmooth = "per_pixel_smooth",
        PerVertexAmbient = "per_vertex_ambient",
        SmokeLighting = "smoke_lighting",
    }
}

render_method_options! {
    /// A Halo 3 or ODST particle's `render_targets`: whether its shader has
    /// the dark target's output beside the main one's.
    pub enum RenderTargetsOption {
        LdrAndHdr = "ldr_and_hdr",
        LdrOnly = "ldr_only",
    }
}

render_method_options! {
    /// Reach's particle `warp`.
    pub enum WarpOption {
        None = "none",
        Sphere = "sphere",
    }
}

render_method_options! {
    /// `blend_mode`, as Halo 3's, ODST's and Reach's effect and decal
    /// definitions list it. The blend a choice bakes to is
    /// [`AlphaBlendMode`](blam_tags::render_method::AlphaBlendMode)'s (a prefix
    /// match on the name); this is for reading a choice by name.
    pub enum BlendModeOption {
        Opaque = "opaque",
        Additive = "additive",
        Multiply = "multiply",
        AlphaBlend = "alpha_blend",
        DoubleMultiply = "double_multiply",
        Maximum = "maximum",
        MultiplyAdd = "multiply_add",
        AddSrcTimesDstAlpha = "add_src_times_dstalpha",
        AddSrcTimesSrcAlpha = "add_src_times_srcalpha",
        InvAlphaBlend = "inv_alpha_blend",
        PreMultipliedAlpha = "pre_multiplied_alpha",
    }
}

render_method_options! {
    /// `alpha_test`, across every definition that has it: `none` / `simple`
    /// (`shader`, `custom`, `cortana`, `foliage`), `multiply_map` (`custom`),
    /// Reach foliage's `from_albedo_alpha` / `from_texture`, and `off` / `on`
    /// (`skin`, Reach's `fur_stencil`).
    pub enum AlphaTestOption {
        None = "none",
        Off = "off",
        Simple = "simple",
        On = "on",
        MultiplyMap = "multiply_map",
        FromAlbedoAlpha = "from_albedo_alpha",
        FromTexture = "from_texture",
    }
}

render_method_options! {
    /// A decal's `bump_mapping`.
    pub enum DecalBumpMapping {
        Leave = "leave",
        Standard = "standard",
        StandardMask = "standard_mask",
    }
}

render_method_options! {
    /// A decal's `specular`.
    pub enum DecalSpecular {
        Leave = "leave",
        Modulate = "modulate",
    }
}

render_method_options! {
    /// A decal's `render_pass`.
    pub enum DecalRenderPass {
        PreLighting = "pre_lighting",
        PostLighting = "post_lighting",
        Transparent = "transparent",
    }
}

/// The options a render method chose, read through its definition by name.
#[derive(Clone, Copy)]
pub struct RenderMethodOptions<'a> {
    definition: &'a RenderMethodDefinition,
    options: &'a [usize],
}

impl<'a> RenderMethodOptions<'a> {
    /// `options` (one index per category, as the render method stores them)
    /// under `definition`.
    pub fn new(definition: &'a RenderMethodDefinition, options: &'a [usize]) -> Self {
        Self { definition, options }
    }

    /// The name of the option chosen in `category`; `None` where the
    /// definition has no such category or the index is past its options.
    pub fn name(&self, category: RenderMethodCategory) -> Option<&'a str> {
        self.definition.chosen(category.name(), self.options)
    }

    /// The option chosen in `category`, typed.
    pub fn get<O: RenderMethodOptionName>(&self, category: RenderMethodCategory) -> Option<O> {
        O::named(self.name(category)?)
    }

    /// Whether `category` chose `option`.
    pub fn is<O: RenderMethodOptionName>(&self, category: RenderMethodCategory, option: O) -> bool {
        self.get(category) == Some(option)
    }

    /// Whether an `off` / `on` category is `on`.
    pub fn on(&self, category: RenderMethodCategory) -> bool {
        self.is(category, OnOff::On)
    }

    /// A decal's `specular` option is `modulate`, rather than `leave`.
    pub fn decal_modulates_specular(&self) -> bool {
        self.is(RenderMethodCategory::Specular, DecalSpecular::Modulate)
    }

    /// A decal's `render_pass`: it goes on before the lights or after them.
    pub fn after_lighting(&self) -> bool {
        self.is(RenderMethodCategory::RenderPass, DecalRenderPass::PostLighting)
    }

    /// Whether it alpha-tests: it has an `alpha_test` category whose choice
    /// is not off (`none` or `off`: `calc_alpha_test_off_ps` is empty, every
    /// other choice clips).
    pub fn alpha_tested(&self) -> bool {
        self.name(RenderMethodCategory::AlphaTest).is_some()
            && !matches!(
                self.get(RenderMethodCategory::AlphaTest),
                Some(AlphaTestOption::None | AlphaTestOption::Off)
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::render_method::{RenderMethodDefinitionCategory, RenderMethodDefinitionCategoryOption};

    fn category(name: &str, options: &[&str]) -> RenderMethodDefinitionCategory {
        RenderMethodDefinitionCategory {
            category_name: name.to_owned(),
            options: options
                .iter()
                .map(|name| RenderMethodDefinitionCategoryOption { option_name: (*name).to_owned(), ..Default::default() })
                .collect(),
            ..Default::default()
        }
    }

    fn definition() -> RenderMethodDefinition {
        RenderMethodDefinition {
            name: "shader".to_owned(),
            categories: vec![
                category("albedo", &["default", "detail", "constant"]),
                category("blend_mode", &["opaque", "additive", "multiply", "alpha_blend"]),
            ],
            ..Default::default()
        }
    }

    /// A decal leaves the albedo's specular mask unless its `specular` is
    /// `modulate`; a definition without the category leaves it too.
    #[test]
    fn only_a_decal_set_to_modulate_writes_the_specular_mask() {
        let mut decal = definition();
        decal.categories.push(category("specular", &["leave", "modulate"]));
        assert!(!RenderMethodOptions::new(&decal, &[0, 3, 0]).decal_modulates_specular());
        assert!(RenderMethodOptions::new(&decal, &[0, 3, 1]).decal_modulates_specular());
        assert!(!RenderMethodOptions::new(&definition(), &[0, 3]).decal_modulates_specular());
    }

    /// The choice is found by the category's name wherever it stands, and
    /// by the option's name, whatever its index.
    #[test]
    fn a_choice_reads_by_name_not_by_place() {
        let definition = definition();
        let options = RenderMethodOptions::new(&definition, &[2, 1]);
        assert_eq!(options.name(RenderMethodCategory::Albedo), Some("constant"));
        assert_eq!(options.get(RenderMethodCategory::BlendMode), Some(BlendModeOption::Additive));
        assert_eq!(options.get::<OnOff>(RenderMethodCategory::Fog), None, "no such category");
    }

    /// A particle draws to the main target alone only where its definition
    /// has `render_targets` and it chose `ldr_only`.
    #[test]
    fn only_ldr_only_leaves_the_dark_target_out() {
        let mut particle = definition();
        particle.categories.push(category("render_targets", &["ldr_and_hdr", "ldr_only"]));
        for (definition, choice, wanted) in [(&particle, 0, false), (&particle, 1, true), (&definition(), 1, false)] {
            let options = [0, 1, choice];
            let options = RenderMethodOptions::new(definition, &options);
            assert_eq!(options.is(RenderMethodCategory::RenderTargets, RenderTargetsOption::LdrOnly), wanted, "option {choice}");
        }
    }

    /// Only `none` and `off` keep a material from clipping; an alpha test
    /// option the list does not hold still clips, and no category does not.
    #[test]
    fn every_alpha_test_but_none_and_off_clips() {
        let mut tested = definition();
        tested.categories.push(category("alpha_test", &["none", "simple", "off", "something_new"]));
        let at = |index| RenderMethodOptions::new(&tested, &[0, 0, index]).alpha_tested();
        assert!(!at(0) && at(1) && !at(2) && at(3));
        assert!(!RenderMethodOptions::new(&definition(), &[0, 0]).alpha_tested());
    }
}
