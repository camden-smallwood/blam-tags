//! `global_render_method`'s blend modes.

use blam_tags::render_method::{AlphaBlendMode, Gen3Dialect, RenderMethodDefinition};

use crate::render_methods::render_method_definitions::{RenderMethodCategory, RenderMethodOptions};

/// The blend a render method definition's `blend_mode` choice bakes to.
pub trait RenderMethodDefinitionBlend {
    /// The `blend_mode` category's choice, for a method held in another tag.
    fn blend(&self, options: &[usize]) -> AlphaBlendMode {
        self.blend_of(options, false)
    }

    /// The `blend_mode` category's choice, as each game's bake reads its name:
    /// a prefix match, case and all, first entry wins, in Halo 3's
    /// `blend_mode_from_string` (a `strncmp` loop) and Reach's
    /// `get_alpha_blend_mode_by_name` (0x141167210) alike, each against its
    /// own table. Without the category Reach blends `shader_glass` and
    /// nothing else.
    fn blend_of(&self, options: &[usize], glass: bool) -> AlphaBlendMode;
}

impl RenderMethodDefinitionBlend for RenderMethodDefinition {
    fn blend_of(&self, options: &[usize], glass: bool) -> AlphaBlendMode {
        let chosen = RenderMethodOptions::new(self, options);
        let Some(name) = chosen.name(RenderMethodCategory::BlendMode) else {
            return if glass && self.dialect == Gen3Dialect::Reach {
                AlphaBlendMode::AlphaBlend
            } else {
                AlphaBlendMode::Opaque
            };
        };
        let index = self.dialect.mode_index(name);
        match self.dialect {
            Gen3Dialect::Halo3 => AlphaBlendMode::HALO3_TABLE.get(index).copied().unwrap_or(AlphaBlendMode::Opaque),
            Gen3Dialect::Reach => AlphaBlendMode::from_reach_index(index),
            // Its materials name their mode in a field of their own.
            Gen3Dialect::Halo4 => AlphaBlendMode::Opaque,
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
            dialect: Gen3Dialect::Reach,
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
        assert_eq!(reach.blend(&[0, 1]), AlphaBlendMode::Opaque, "Reach minds case");
        assert_eq!(reach.blend(&[0, 3]), AlphaBlendMode::AlphaBlend);
        // Halo 3's `blend_mode_from_string` is a `strncmp` loop: it minds
        // case too.
        reach.dialect = Gen3Dialect::Halo3;
        assert_eq!(reach.blend(&[0, 1]), AlphaBlendMode::Opaque, "Halo 3 minds case too");

        let mut glass = definition();
        glass.categories.truncate(1);
        assert_eq!(glass.blend_of(&[0], true), AlphaBlendMode::AlphaBlend);
        assert_eq!(glass.blend_of(&[0], false), AlphaBlendMode::Opaque);
        glass.dialect = Gen3Dialect::Halo3;
        assert_eq!(glass.blend_of(&[0], true), AlphaBlendMode::Opaque);
    }
}
