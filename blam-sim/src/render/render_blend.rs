//! `global_render_method`'s blend modes.

use blam_tags::render_method::RenderMethodDefinition;
use blam_tags::render_method::dialect::RenderMethodDialect;
use blam_tags::render_method::{BLEND_MODES, BlendDialect};

/// `global_render_method`'s `blend_mode`, in its option order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gen3Blend {
    Opaque,
    Additive,
    Multiply,
    AlphaBlend,
    DoubleMultiply,
    PreMultiplied,
    Maximum,
    MultiplyAdd,
    AddSrcTimesDstAlpha,
    AddSrcTimesSrcAlpha,
    InvAlphaBlend,
    MotionBlurStatic,
    MotionBlurInhibit,
    AddSrcTimesSrcAlphaAccumAlpha,
}

impl Gen3Blend {
    /// In `BLEND_MODES`' order.
    pub const ALL: [Self; BLEND_MODES.len()] = [
        Self::Opaque,
        Self::Additive,
        Self::Multiply,
        Self::AlphaBlend,
        Self::DoubleMultiply,
        Self::PreMultiplied,
        Self::Maximum,
        Self::MultiplyAdd,
        Self::AddSrcTimesDstAlpha,
        Self::AddSrcTimesSrcAlpha,
        Self::InvAlphaBlend,
        Self::MotionBlurStatic,
        Self::MotionBlurInhibit,
        Self::AddSrcTimesSrcAlphaAccumAlpha,
    ];

    /// How many of Reach's `blend_mode` entries it shares with Halo 3: those
    /// up to `motion_blur_inhibit`. The rest are Reach's own.
    const REACH_SHARED: usize = Self::MotionBlurInhibit as usize + 1;

    /// Reach's `blend_mode` entry `index`. Its own entries (past
    /// `motion_blur_inhibit`) are offered as options by no Reach definition,
    /// so none reach here, and one that did draws opaque.
    pub fn from_reach_index(index: usize) -> Self {
        if index < Self::REACH_SHARED {
            Self::ALL[index]
        } else {
            Self::Opaque
        }
    }
}

/// The blend a render method definition's `blend_mode` choice bakes to.
pub trait RenderMethodDefinitionBlend {
    /// The `blend_mode` category's choice, for a method held in another tag.
    fn blend(&self, options: &[usize]) -> Gen3Blend {
        self.blend_of(options, false)
    }

    /// The `blend_mode` category's choice, as each game's bake reads its name:
    /// a prefix match, case and all, first entry wins, in Halo 3's
    /// `blend_mode_from_string` (a `strncmp` loop) and Reach's
    /// `get_alpha_blend_mode_by_name` (0x141167210) alike, each against its
    /// own table. Without the category Reach blends `shader_glass` and
    /// nothing else.
    fn blend_of(&self, options: &[usize], glass: bool) -> Gen3Blend;
}

impl RenderMethodDefinitionBlend for RenderMethodDefinition {
    fn blend_of(&self, options: &[usize], glass: bool) -> Gen3Blend {
        let chosen = crate::render_methods::render_method_definitions::RenderMethodOptions::new(self, options);
        let Some(name) = chosen.name(crate::render_methods::render_method_definitions::RenderMethodCategory::BlendMode) else {
            return if glass && self.dialect == RenderMethodDialect::Reach {
                Gen3Blend::AlphaBlend
            } else {
                Gen3Blend::Opaque
            };
        };
        match self.dialect {
            RenderMethodDialect::Halo3 => Gen3Blend::ALL[BlendDialect::Halo3.mode_index(name)],
            RenderMethodDialect::Reach => {
                Gen3Blend::from_reach_index(BlendDialect::Reach.mode_index(name))
            }
        }
    }
}

#[cfg(test)]
mod definition_blend_tests {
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
            path: "shaders\\shader".to_owned(),
            dialect: RenderMethodDialect::Reach,
            source_file: "templated\\shader.fx".to_owned(),
            categories: vec![
                category("albedo", &["default", "detail", "constant"]),
                category("blend_mode", &["opaque", "additive", "multiply", "alpha_blend"]),
            ],
            ..Default::default()
        }
    }

    #[test]
    fn reach_reads_blend_names_minding_case_and_blends_glass_without_a_category() {
        let mut reach = definition();
        reach.categories[1].options[1].option_name = "ADDITIVE".to_owned();
        assert_eq!(reach.blend(&[0, 1]), Gen3Blend::Opaque, "Reach minds case");
        assert_eq!(reach.blend(&[0, 3]), Gen3Blend::AlphaBlend);
        // Halo 3's `blend_mode_from_string` is a `strncmp` loop: it minds
        // case too (E08a-14).
        reach.dialect = RenderMethodDialect::Halo3;
        assert_eq!(reach.blend(&[0, 1]), Gen3Blend::Opaque, "Halo 3 minds case too");

        let mut glass = definition();
        glass.categories.truncate(1);
        assert_eq!(glass.blend_of(&[0], true), Gen3Blend::AlphaBlend);
        assert_eq!(glass.blend_of(&[0], false), Gen3Blend::Opaque);
        glass.dialect = RenderMethodDialect::Halo3;
        assert_eq!(glass.blend_of(&[0], true), Gen3Blend::Opaque);
    }
}
