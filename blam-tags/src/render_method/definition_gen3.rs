//! A `render_method_definition` as the Halo 3 and Reach tools read it to
//! compile a family's shaders: its categories and options with the functions
//! they name, its entry points, Reach's shared-shader rules, the source file
//! and the vertex type the pixel shaders compile with (Ares
//! `render_methods/render_method_definitions.h`, `c_render_method_definition`).
//!
//! Choosing the defines and stages from this is blam-shade's
//! (`shader_compiler`); the blend a choice bakes to is blam-sim's.

use super::dialect::RenderMethodDialect;
use crate::tag_files::tag_groups::TagStruct;

/// Reach's `shared pixel shader compilation`, and what its tags' layouts
/// label it.
const SHARED_PIXEL: [&str; 2] = [
    "shared pixel shader compilation",
    "shared entry point compilation",
];

/// The `vertex type` options blam-shade's `VERTEX_TYPES` stand for.
const VERTEX_TYPE_OPTIONS: [&str; 3] = ["world", "rigid", "skinned"];

/// tool's name for an entry point, where the tag's enum spells it for people.
pub fn entry_name(dialect: RenderMethodDialect, option: &str) -> &str {
    match (dialect, option) {
        (_, "vertex color lighting") => "static_per_vertex_color",
        (_, "water tessellation") => "water_tessellation",
        (_, "water shading") => "water_shading",
        // Reach tool's `entry_point` table, `off_14290E110`.
        (RenderMethodDialect::Reach, "imposter_static_lighting_sh") => "imposter_static_sh",
        (RenderMethodDialect::Reach, "imposter_static_lighting_prt_ambient") => {
            "imposter_static_prt_ambient"
        }
        (_, other) => other,
    }
}

/// One option of a category, as far as compiling goes.
#[derive(Debug, Clone)]
pub struct Gen3Option {
    pub name: String,
    pub vertex_function: Option<String>,
    pub pixel_function: Option<String>,
}

/// One category, the functions its options stand in for, and its options.
#[derive(Debug, Clone)]
pub struct Gen3Category {
    pub name: String,
    pub vertex_function: Option<String>,
    pub pixel_function: Option<String>,
    pub options: Vec<Gen3Option>,
}

/// What Reach's tool reads of an entry point's first pass to pick the
/// options each stage compiles with (`sub_140342850` builds the shared
/// shaders; `get_compiled_vertex_shader` 0x14119A2A0 and
/// `get_compiled_pixel_shader` 0x14119A170 choose among them).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Gen3SharedStages {
    /// Flag 0x1: the pixel shader is shared, not the material's own.
    pub shared_pixel: bool,
    /// Flag 0x2: the vertex shaders only tell the default option of their
    /// category from any other, so only options 0 and 1 are compiled.
    pub vertex_two_options: bool,
    pub vertex_category: Option<usize>,
    pub pixel_category: Option<usize>,
}

/// A `render_method_definition`, as far as compiling goes.
#[derive(Debug, Clone)]
pub struct Gen3Definition {
    /// The family: `shader`, `terrain`..
    pub name: String,
    /// The tag path it was read from: what tells two definitions of one
    /// file name in different folders apart.
    pub path: String,
    pub dialect: RenderMethodDialect,
    /// The file it compiles, as an `#include` names it: Halo 3's `shader.fx`,
    /// Reach's `templated\shader.fx`.
    pub source_file: String,
    /// `use automatic macros`: categories and options named as defines too.
    pub automatic_macros: bool,
    pub categories: Vec<Gen3Category>,
    pub entry_points: Vec<String>,
    /// Reach's shared-shader rules by entry point; Halo 3 has none, and
    /// compiles both stages with the material's options.
    pub shared: std::collections::BTreeMap<String, Gen3SharedStages>,
    /// The first `vertex_types` entry, which every pixel shader compiles with.
    pub pixel_vertex_type: usize,
}

/// Every element of `holder`'s block `name`, none where it has no such block.
fn elements<'a>(holder: TagStruct<'a>, name: &str) -> Vec<TagStruct<'a>> {
    let block = holder.field(name).and_then(|field| field.as_block());
    (0..block.as_ref().map_or(0, |block| block.len()))
        .filter_map(|index| block.as_ref()?.element(index))
        .collect()
}

/// Whether the flags field `name` has the first of `labels` its layout
/// names set.
fn has_flag(holder: TagStruct<'_>, name: &str, labels: &[&str]) -> bool {
    let Some(field) = holder.field(name) else {
        return false;
    };
    labels
        .iter()
        .find_map(|label| field.flag(label))
        .is_some_and(|flag| flag.is_set())
}

impl Gen3Definition {
    /// The definition rooted at `root`, read from the tag at `path`, for a
    /// game of `dialect`. `None` for a path with no file name.
    pub fn read(root: TagStruct<'_>, path: &str, dialect: RenderMethodDialect) -> Option<Self> {
        let function = |holder: TagStruct<'_>, name: &str| {
            holder.read_string_id(name).filter(|name| !name.is_empty())
        };
        let categories = elements(root, "categories")
            .into_iter()
            .map(|category| Gen3Category {
                name: category.read_string_id("category name").unwrap_or_default(),
                vertex_function: function(category, "vertex function"),
                pixel_function: function(category, "pixel function"),
                options: elements(category, "options")
                    .into_iter()
                    .map(|option| Gen3Option {
                        name: option.read_string_id("option name").unwrap_or_default(),
                        vertex_function: function(option, "vertex function"),
                        pixel_function: function(option, "pixel function"),
                    })
                    .collect(),
            })
            .collect();
        // Reach lists entry points with no passes (glass's and mux's `default`),
        // which tool compiles nothing for and the source has no function for.
        let mut entry_points = Vec::new();
        let mut shared = std::collections::BTreeMap::new();
        for entry in elements(root, "entry_points") {
            let passes = elements(entry, "passes");
            if dialect == RenderMethodDialect::Reach && passes.is_empty() {
                continue;
            }
            let Some(name) = entry.read_enum_option("entry point") else {
                continue;
            };
            let name = entry_name(dialect, &name).to_owned();
            if dialect == RenderMethodDialect::Reach
                && let Some(&first) = passes.first()
            {
                // `sub_140342850` asserts a stage depends on fewer than two.
                let category = |block: &str| {
                    elements(first, block)
                        .first()
                        .and_then(|dependency| dependency.read_int_any("category"))
                        .and_then(|category| usize::try_from(category).ok())
                };
                shared.insert(
                    name.clone(),
                    Gen3SharedStages {
                        shared_pixel: has_flag(first, "flags", &SHARED_PIXEL),
                        vertex_two_options: has_flag(
                            first,
                            "flags",
                            &["shared VS only care non-default option of depended category"],
                        ),
                        vertex_category: category("shared VS category dependencies"),
                        pixel_category: category("category dependencies"),
                    },
                );
            }
            entry_points.push(name);
        }
        let name = path.rsplit('\\').next()?.to_owned();
        // Reach: `c_render_method::postprocess` (tool 0x141165700) compiles
        // `shaders\<location>`; `generate-shared-shaders` (0x140345BD0) falls back on
        // `templated\<name>` when it is empty. Halo 3 has no `location`.
        let source_file = match root.read_string("location") {
            Some(location) if !location.is_empty() => format!("{location}.fx"),
            Some(_) => format!("templated\\{name}.fx"),
            None => format!("{name}.fx"),
        };
        let automatic_macros = has_flag(root, "flags", &["use automatic macros"]);
        let pixel_vertex_type = elements(root, "vertex_types")
            .first()
            .and_then(|first| first.read_enum_option("vertex type"))
            .and_then(|kind| VERTEX_TYPE_OPTIONS.iter().position(|option| *option == kind))
            .unwrap_or(0);
        Some(Self {
            name,
            path: path.to_owned(),
            dialect,
            source_file,
            automatic_macros,
            categories,
            entry_points,
            shared,
            pixel_vertex_type,
        })
    }

    pub fn is_decal(&self) -> bool {
        self.name == "decal"
    }

    /// The name of the option chosen in a category.
    pub fn chosen(&self, category: &str, options: &[usize]) -> Option<&str> {
        let category = self.categories.iter().position(|known| known.name == category)?;
        let option = options.get(category).copied().unwrap_or(0);
        Some(self.categories.get(category)?.options.get(option)?.name.as_str())
    }

    /// A decal's `specular` option is `modulate`, rather than `leave`.
    pub fn decal_modulates_specular(&self, options: &[usize]) -> bool {
        self.chosen("specular", options) == Some("modulate")
    }

    /// A decal's `render_pass`: it goes on before the lights or after them.
    pub fn after_lighting(&self, options: &[usize]) -> bool {
        self.chosen("render_pass", options) == Some("post_lighting")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn category(name: &str, options: &[&str]) -> Gen3Category {
        Gen3Category {
            name: name.to_owned(),
            vertex_function: None,
            pixel_function: None,
            options: options
                .iter()
                .map(|name| Gen3Option { name: (*name).to_owned(), vertex_function: None, pixel_function: None })
                .collect(),
        }
    }

    fn definition() -> Gen3Definition {
        Gen3Definition {
            name: "shader".to_owned(),
            path: "shaders\\shader".to_owned(),
            dialect: RenderMethodDialect::Reach,
            source_file: "templated\\shader.fx".to_owned(),
            automatic_macros: false,
            categories: vec![
                category("albedo", &["default", "detail", "constant"]),
                category("blend_mode", &["opaque", "additive", "multiply", "alpha_blend"]),
            ],
            entry_points: Vec::new(),
            shared: Default::default(),
            pixel_vertex_type: 0,
        }
    }

    /// A decal leaves the albedo's specular mask unless its `specular` is
    /// `modulate`; a definition without the category leaves it too.
    #[test]
    fn only_a_decal_set_to_modulate_writes_the_specular_mask() {
        let mut decal = definition();
        decal.categories.push(category("specular", &["leave", "modulate"]));
        assert!(!decal.decal_modulates_specular(&[0, 3, 0]));
        assert!(decal.decal_modulates_specular(&[0, 3, 1]));
        assert!(!definition().decal_modulates_specular(&[0, 3]));
    }
}
