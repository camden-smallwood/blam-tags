//! The preprocessor defines every Halo 3 and Reach render method compile
//! takes (Ares `shader_compiler/shader_define.h`), and what a compile reads of
//! a render method definition ([`CompiledDefinition`]).

use std::collections::BTreeMap;

use blam_tags::render_method::{RenderMethodDefinition, RenderMethodSharedStages};

use crate::hlsl::emit::Stage;
use crate::shader_library::{Gen3Dialect, VertexType};

/// What a compile reads of a render method definition, and nothing else of it:
/// its text ([`definition_text`]) stands among the files a pass was made from,
/// so a change of a sort order or an options tag's path makes no new pass.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CompiledDefinition {
    pub source_file: String,
    pub automatic_macros: bool,
    /// The vertex type every pixel stage compiles with, by its index in the
    /// definitions' `vertex type` option.
    pub pixel_vertex_type: usize,
    pub entry_points: Vec<String>,
    pub categories: Vec<CompiledCategory>,
    pub shared: BTreeMap<String, CompiledShared>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CompiledCategory {
    pub name: String,
    pub vertex_function: String,
    pub pixel_function: String,
    pub options: Vec<CompiledOption>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CompiledOption {
    pub name: String,
    pub vertex_function: String,
    pub pixel_function: String,
}

/// [`RenderMethodSharedStages`], as text.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CompiledShared {
    pub shared_pixel: bool,
    pub vertex_two_options: bool,
    pub vertex_category: Option<usize>,
    pub pixel_category: Option<usize>,
}

impl From<&RenderMethodDefinition> for CompiledDefinition {
    fn from(definition: &RenderMethodDefinition) -> Self {
        let shared = |rules: &RenderMethodSharedStages| CompiledShared {
            shared_pixel: rules.shared_pixel,
            vertex_two_options: rules.vertex_two_options,
            vertex_category: rules.vertex_category,
            pixel_category: rules.pixel_category,
        };
        let category = |category: &blam_tags::render_method::RenderMethodDefinitionCategory| CompiledCategory {
            name: category.category_name.clone(),
            vertex_function: category.vertex_function.clone(),
            pixel_function: category.pixel_function.clone(),
            options: category
                .options
                .iter()
                .map(|option| CompiledOption {
                    name: option.option_name.clone(),
                    vertex_function: option.vertex_function.clone(),
                    pixel_function: option.pixel_function.clone(),
                })
                .collect(),
        };
        Self {
            source_file: definition.source_file.clone(),
            automatic_macros: definition.automatic_macros,
            pixel_vertex_type: definition.pixel_vertex_type,
            entry_points: definition.entry_points.clone(),
            categories: definition.categories.iter().map(category).collect(),
            shared: definition.shared.iter().map(|(entry, rules)| (entry.clone(), shared(rules))).collect(),
        }
    }
}

impl CompiledDefinition {
    /// Reads [`definition_text`] back.
    pub fn of_text(text: &str) -> Result<Self, String> {
        serde_json::from_str(text).map_err(|error| error.to_string())
    }

    /// The index of each category's option, given by name in `chosen`. A
    /// category that is not named is at its first option; a name the category
    /// does not have is an error, since the pass would be another one.
    pub fn options_named(&self, chosen: &[(Box<str>, Box<str>)]) -> Result<Vec<usize>, String> {
        self.categories
            .iter()
            .map(|category| {
                let Some((_, wanted)) = chosen.iter().find(|(name, _)| **name == *category.name) else { return Ok(0) };
                let at = category.options.iter().position(|option| option.name == **wanted);
                at.ok_or_else(|| format!("{} has no option {wanted}", category.name))
            })
            .collect()
    }
}

/// `definition` as the text a pass's list of files keeps: what
/// [`ShaderSources`](crate::shader_library::ShaderSources) answers for
/// [`DEFINITION_FIELD`](crate::shader_library::DEFINITION_FIELD). The same
/// definition always gives the same text.
pub fn definition_text(definition: &RenderMethodDefinition) -> Result<String, String> {
    serde_json::to_string(&CompiledDefinition::from(definition)).map_err(|error| error.to_string())
}

/// `sub_140C587A0`: what every shader compiles with. Reach's `sub_141171B10`
/// adds `_standard_vs`, without which every vertex shader body is compiled
/// out, and `disable_register_reorder`.
pub fn base_defines(
    dialect: Gen3Dialect,
    vertex_type: VertexType,
    stage: Stage,
) -> Vec<(String, String)> {
    let (vertex, deform) = vertex_type.hlsl();
    let stage = match stage {
        Stage::Vertex => "VERTEX_SHADER",
        Stage::Pixel => "PIXEL_SHADER",
        Stage::Compute => "COMPUTE_SHADER",
    };
    let mut defines = vec![
        ("vertex_type", vertex),
        ("deform", deform),
        ("SHADER_30", "1"),
        ("pc", "1"),
        ("DX_VERSION", "11"),
        ("PARAM_ALLOC_FIRST_PASS", "1"),
        (stage, "1"),
    ];
    if dialect == Gen3Dialect::Reach {
        defines.extend([("_standard_vs", "1"), ("disable_register_reorder", "1")]);
    }
    defines
        .into_iter()
        .map(|(name, value)| (name.to_owned(), value.to_owned()))
        .collect()
}

/// `sub_140C589E0`: each category's function, as its option's. Reach's
/// `build_options_macro` (0x141171D10) also takes no option at all, which
/// writes no function and no choice but still names every option.
pub fn option_defines(
    definition: &CompiledDefinition,
    options: &[Option<usize>],
) -> Vec<(String, String)> {
    let mut defines = Vec::new();
    for (index, category) in definition.categories.iter().enumerate() {
        let chosen = options.get(index).copied().unwrap_or(Some(0));
        let chosen = chosen.map(|chosen| chosen.min(category.options.len().saturating_sub(1)));
        let option = chosen.and_then(|chosen| category.options.get(chosen));
        if option.is_none() && !(chosen.is_none() && definition.automatic_macros) {
            continue;
        }
        // An empty string id names no function.
        for (name, value) in [
            (
                &category.vertex_function,
                option.map(|option| &option.vertex_function),
            ),
            (
                &category.pixel_function,
                option.map(|option| &option.pixel_function),
            ),
        ] {
            if let Some(value) = value
                && !name.is_empty()
                && !value.is_empty()
            {
                defines.push((name.clone(), value.clone()));
            }
        }
        if definition.automatic_macros {
            let prefix = format!("category_{}", category.name);
            if let Some(option) = option {
                defines.push((prefix.clone(), format!("{prefix}_option_{}", option.name)));
            }
            for (index, option) in category.options.iter().enumerate() {
                defines.push((
                    format!("{prefix}_option_{}", option.name),
                    index.to_string(),
                ));
            }
        }
    }
    defines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_definitions_text_reads_back_and_leaves_out_what_no_compile_reads() {
        let definition = RenderMethodDefinition {
            source_file: "templated\\shader.fx".to_owned(),
            entry_points: vec!["static_sh".to_owned()],
            shared: BTreeMap::from([("static_sh".to_owned(), RenderMethodSharedStages { vertex_category: Some(1), ..Default::default() })]),
            ..Default::default()
        };
        let text = definition_text(&definition).unwrap();
        assert_eq!(CompiledDefinition::of_text(&text).unwrap(), CompiledDefinition::from(&definition));
        let resorted = RenderMethodDefinition { version: 9, global_options_path: "shaders\\other".to_owned(), ..definition };
        assert_eq!(definition_text(&resorted).unwrap(), text);
        assert!(CompiledDefinition::of_text("{").is_err());
    }

    #[test]
    fn an_option_is_found_by_its_name() {
        let option = |name: &str| CompiledOption { name: name.to_owned(), ..Default::default() };
        let category = |name: &str| CompiledCategory { name: name.to_owned(), options: vec![option("off"), option("on")], ..Default::default() };
        let definition = CompiledDefinition { categories: vec![category("fog"), category("tint")], ..Default::default() };
        let named = |category: &str, option: &str| (Box::from(category), Box::from(option));
        assert_eq!(definition.options_named(&[named("tint", "on")]), Ok(vec![0, 1]));
        assert_eq!(definition.options_named(&[named("tint", "On")]), Err("tint has no option On".to_owned()));
    }
}
