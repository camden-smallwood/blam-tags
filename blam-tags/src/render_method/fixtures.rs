//! Builders the render-method modules' tests share.

use super::types::{
    RenderMethod, RenderMethodDefinition, RenderMethodDefinitionCategory, RenderMethodDefinitionCategoryOption,
};

/// A current-version (9) render method set to `options`, and nothing else.
pub(super) fn method(options: &[i16]) -> RenderMethod {
    RenderMethod { version: 9, options: options.to_vec(), ..Default::default() }
}

/// A definition category `name` whose options are named, and point at the
/// rmop paths, `options`.
pub(super) fn category(name: &str, options: &[&str]) -> RenderMethodDefinitionCategory {
    RenderMethodDefinitionCategory {
        category_name: name.to_owned(),
        options: options
            .iter()
            .map(|option| RenderMethodDefinitionCategoryOption {
                option_name: (*option).to_owned(),
                option_path: (*option).to_owned(),
                ..Default::default()
            })
            .collect(),
        ..Default::default()
    }
}

/// A definition with one category per entry of `options`, the `at`th named
/// `category{at}`.
pub(super) fn definition(options: &[&[&str]]) -> RenderMethodDefinition {
    RenderMethodDefinition {
        categories: options.iter().enumerate().map(|(at, names)| category(&format!("category{at}"), names)).collect(),
        ..Default::default()
    }
}
