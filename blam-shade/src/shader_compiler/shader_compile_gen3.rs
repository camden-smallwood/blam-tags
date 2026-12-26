//! What a pass of Halo 3, ODST or Reach is compiled from (Ares
//! `shader_compiler/shader_compiler.cpp`, `c_shader_compilation_interface::
//! compile_shader`; Reach tool's `generate-shared-shaders`, 0x140345BD0): the
//! options each stage reads, its defines, its file and its function; for a
//! render method and for the engine's own shaders.

use super::material_shader_halo4::effect_stage;
use super::shader_compiler_gen3::entry_functions;
use super::shader_define_gen3::{CompiledDefinition, base_defines, option_defines};
use super::{PassRecipe, SCREEN_VERTEX, SCREEN_VERTEX_ENTRY, StageEntry, StageRecipe, StageText, TARGET_VERTEX};
use crate::hlsl::emit::{ScreenCoordinates, Stage};
use crate::shader_library::engine_shaders::{self, ComputeShader, EngineShaderId, EngineVertex};
use crate::shader_library::{Gen3Dialect, ShaderFaultKind, VertexType};

/// Reach and Halo 4 pack a decorator's place in its block into one `uint`.
/// Past 24 bits that is no float.
pub(crate) const PACKED_PLACEMENT: &[&str] = &["POSITION1"];

/// Reach's shield reads the maps that bend its shape by the names of those that
/// color it: the engine binds others to the vertex samplers. With names of
/// their own the linked pass binds each apart. `PIXEL_TEXTURE_AND_SAMPLER` hands
/// its name on unpasted, so the define reaches the declaration and the sample.
const SHIELD_OSCILLATION: [(&str, &str); 2] =
    [("shield_impact_noise_texture1", "shield_oscillation_texture1"), ("shield_impact_noise_texture2", "shield_oscillation_texture2")];

/// The options one stage of `entry` compiles with: the material's own in
/// Halo 3. In Reach a vertex shader is shared by every material of the
/// family, compiled with each option at its default (none, under
/// automatic macros) except the one category it depends on; a shared
/// pixel shader the same.
pub fn stage_options(
    definition: &CompiledDefinition,
    options: &[usize],
    entry: &str,
    stage: Stage,
) -> Vec<Option<usize>> {
    let own = || options.iter().copied().map(Some).collect();
    let Some(rules) = definition.shared.get(entry) else {
        return own();
    };
    let (category, most) = match stage {
        Stage::Vertex => (
            rules.vertex_category,
            if rules.vertex_two_options {
                2
            } else {
                usize::MAX
            },
        ),
        Stage::Pixel if rules.shared_pixel => (rules.pixel_category, usize::MAX),
        Stage::Pixel | Stage::Compute => return own(),
    };
    let default = (!definition.automatic_macros).then_some(0);
    let mut chosen = vec![default; definition.categories.len()];
    if let Some(category) = category.filter(|category| *category < chosen.len()) {
        let count = definition.categories[category].options.len().min(most);
        let option = options.get(category).copied().unwrap_or(0);
        chosen[category] = Some(option.min(count.saturating_sub(1)));
    }
    chosen
}

/// What a [`PassRequest::Method`](crate::shader_library::PassRequest) asks,
/// beside its definition.
pub(crate) struct Method<'a> {
    pub(crate) dialect: Gen3Dialect,
    /// The definition's own name: `water`.
    pub(crate) family: &'a str,
    pub(crate) options: &'a [(Box<str>, Box<str>)],
    pub(crate) entry: &'a str,
    pub(crate) vertex: VertexType,
    pub(crate) own_albedo: bool,
    pub(crate) lod_bias: bool,
}

/// `method`'s pass: `sub_140C587A0`'s defines, then the family's file for each
/// stage.
pub(crate) fn method_recipe(definition: &CompiledDefinition, method: &Method<'_>) -> Result<PassRecipe, ShaderFaultKind> {
    let Method { dialect, family, entry, .. } = *method;
    if !definition.entry_points.iter().any(|known| known == entry) {
        return Err(ShaderFaultKind::NoSuchEntry);
    }
    let options = definition.options_named(method.options).map_err(ShaderFaultKind::Translate)?;
    let (vertex_function, pixel_function) = entry_functions(dialect, entry);
    let stage = |vertex: VertexType, stage: Stage, function: String| {
        let mut defines = base_defines(dialect, vertex, stage);
        defines.push(("entry_point".to_owned(), entry.to_owned()));
        // `sub_140C587A0`: a blended shader has no albedo pass to read back.
        // Reach's sources never read it; its blended shaders go by `blend_type`.
        if method.own_albedo && dialect == Gen3Dialect::Halo3 {
            defines.push(("maybe_calc_albedo".to_owned(), "1".to_owned()));
        }
        defines.extend(option_defines(definition, &stage_options(definition, &options, entry, stage)));
        StageRecipe { text: StageText::Include(definition.source_file.clone()), defines, entry: StageEntry::Function(function), integer_inputs: &[], instance_vertices: vertex.instance_vertices() }
    };
    let vertex = match method.vertex {
        VertexType::Screen => own_triangle(SCREEN_VERTEX),
        // The renderer tessellates water itself; every patch comes as world.
        _ if family == "water" => stage(VertexType::Water, Stage::Vertex, vertex_function),
        vertex => stage(vertex, Stage::Vertex, vertex_function),
    };
    let pixel_type = match definition.pixel_vertex_type {
        1 => VertexType::Rigid,
        2 => VertexType::Skinned,
        _ => VertexType::World,
    };
    Ok(PassRecipe {
        dialect,
        vertex,
        pixel: stage(pixel_type, Stage::Pixel, pixel_function),
        lod_bias: method.lod_bias,
        screen: method_rows(dialect, family),
        turned_dfdy: true,
        loaded: &[],
    })
}

/// Water (`position_ss`) and Reach's light volumes (`m_screencoord`) hand their
/// clip position on, and look the scene up by it.
fn method_rows(dialect: Gen3Dialect, family: &str) -> ScreenCoordinates<'static> {
    match (dialect, family) {
        (Gen3Dialect::Halo3 | Gen3Dialect::Reach, "water") | (Gen3Dialect::Reach, "light_volume") => ScreenCoordinates::SourceRows,
        _ => ScreenCoordinates::Native,
    }
}

/// One of our own triangles over the target.
pub(crate) fn own_triangle(text: &'static str) -> StageRecipe {
    StageRecipe { text: StageText::Own(text), defines: Vec::new(), entry: StageEntry::Function(SCREEN_VERTEX_ENTRY.to_owned()), integer_inputs: &[], instance_vertices: None }
}

/// A shader of the engine: its own file with the base defines, no options.
pub(crate) fn engine_recipe(shader: EngineShaderId, case: u16) -> PassRecipe {
    let row = shader.row();
    let main = StageText::Include(format!("{}.hlsl", row.file));
    // `_ps` off the pixel function: the entry point Reach's files name
    // their functions and settings by.
    let entry_point = row.pixel_entry.strip_suffix("_ps").unwrap_or(row.pixel_entry);
    let extra = row.cases.get(usize::from(case)).copied().unwrap_or_default();
    let stage = |vertex: VertexType, stage: Stage, function: &str| {
        let mut defines = base_defines(row.dialect, vertex, stage);
        if row.dialect == Gen3Dialect::Reach {
            defines.push(("entry_point".to_owned(), entry_point.to_owned()));
        }
        defines.extend(extra.iter().map(|(name, value)| ((*name).to_owned(), (*value).to_owned())));
        StageRecipe { text: main.clone(), defines, entry: StageEntry::Function(function.to_owned()), integer_inputs: &[], instance_vertices: None }
    };
    let (vertex, vertex_type) = match row.vertex {
        EngineVertex::Screen => (own_triangle(TARGET_VERTEX), VertexType::Screen),
        EngineVertex::Own { entry, vertex } => {
            let mut own = stage(vertex, Stage::Vertex, entry);
            if row.dialect == Gen3Dialect::Reach && row.file.starts_with("decorators\\") {
                own.integer_inputs = PACKED_PLACEMENT;
            }
            if matches!(shader, engine_shaders::REACH_SHIELD_IMPACT | engine_shaders::REACH_SHIELD_IMPACT_PROCEDURAL_UV) {
                own.defines.extend(SHIELD_OSCILLATION.map(|(name, value)| (name.to_owned(), value.to_owned())));
            }
            (own, vertex)
        }
    };
    PassRecipe {
        dialect: row.dialect,
        vertex,
        pixel: stage(vertex_type, Stage::Pixel, row.pixel_entry),
        lod_bias: shader.lod_bias(case),
        screen: shader.screen(case),
        turned_dfdy: shader.is_upside_down(case),
        loaded: row.loaded,
    }
}

/// A compute shader of the engine: its own file with the base defines, or
/// Halo 4's effect in the `material_shader` at `path`. The one stage stands in
/// the place of both.
pub(crate) fn compute_recipe(shader: &ComputeShader, path: &str) -> PassRecipe {
    let stage = match shader.dialect {
        Gen3Dialect::Halo3 | Gen3Dialect::Reach => StageRecipe {
            text: StageText::Include(format!("{}.hlsl", shader.file)),
            defines: base_defines(shader.dialect, shader.vertex, Stage::Compute),
            entry: StageEntry::Function(shader.entry.to_owned()),
            integer_inputs: &[],
            instance_vertices: None,
        },
        Gen3Dialect::Halo4 => effect_stage(path, StageEntry::Compute { technique: shader.entry.to_owned() }, &[]),
    };
    PassRecipe {
        dialect: shader.dialect,
        vertex: stage.clone(),
        pixel: stage,
        lod_bias: false,
        screen: ScreenCoordinates::Native,
        turned_dfdy: false,
        loaded: &[],
    }
}

#[cfg(test)]
mod stage_option_tests {
    use super::*;
    use crate::shader_compiler::shader_define_gen3::{CompiledCategory, CompiledOption, CompiledShared};

    fn category(name: &str, options: &[&str]) -> CompiledCategory {
        let option = |name: &&str| CompiledOption {
            name: (*name).to_owned(),
            pixel_function: format!("calc_{name}"),
            ..Default::default()
        };
        CompiledCategory {
            name: name.to_owned(),
            pixel_function: format!("calc_{name}_ps"),
            options: options.iter().map(option).collect(),
            ..Default::default()
        }
    }

    fn definition(automatic_macros: bool, shared: &[(&str, CompiledShared)]) -> CompiledDefinition {
        CompiledDefinition {
            source_file: "templated\\shader.fx".to_owned(),
            automatic_macros,
            categories: vec![
                category("albedo", &["default", "detail", "constant"]),
                category(
                    "blend_mode",
                    &["opaque", "additive", "multiply", "alpha_blend"],
                ),
            ],
            entry_points: shared
                .iter()
                .map(|(entry, _)| (*entry).to_owned())
                .collect(),
            shared: shared
                .iter()
                .map(|(entry, rules)| ((*entry).to_owned(), *rules))
                .collect(),
            ..Default::default()
        }
    }

    #[test]
    fn halo_3_compiles_both_stages_with_the_materials_options() {
        let halo3 = definition(false, &[]);
        assert_eq!(
            stage_options(&halo3, &[2, 3], "static_sh", Stage::Vertex),
            [Some(2), Some(3)]
        );
        assert_eq!(
            stage_options(&halo3, &[2, 3], "static_sh", Stage::Pixel),
            [Some(2), Some(3)]
        );
    }

    #[test]
    fn a_reach_vertex_shader_keeps_only_its_category_and_only_two_of_its_options() {
        let rules = CompiledShared {
            vertex_two_options: true,
            vertex_category: Some(1),
            ..Default::default()
        };
        let reach = definition(false, &[("static_sh", rules)]);
        assert_eq!(
            stage_options(&reach, &[2, 3], "static_sh", Stage::Vertex),
            [Some(0), Some(1)],
            "alpha_blend shares additive's"
        );
        assert_eq!(
            stage_options(&reach, &[2, 0], "static_sh", Stage::Vertex),
            [Some(0), Some(0)]
        );
        assert_eq!(
            stage_options(&reach, &[2, 3], "static_sh", Stage::Pixel),
            [Some(2), Some(3)],
            "the material's own pixel shader"
        );
        let uncapped = definition(
            false,
            &[(
                "static_sh",
                CompiledShared {
                    vertex_two_options: false,
                    ..rules
                },
            )],
        );
        assert_eq!(
            stage_options(&uncapped, &[2, 3], "static_sh", Stage::Vertex),
            [Some(0), Some(3)]
        );
    }

    #[test]
    fn a_shared_pixel_shader_reads_only_its_category_and_automatic_macros_default_to_none() {
        let rules = CompiledShared {
            shared_pixel: true,
            pixel_category: Some(0),
            ..Default::default()
        };
        let reach = definition(true, &[("shadow_generate", rules)]);
        assert_eq!(
            stage_options(&reach, &[2, 3], "shadow_generate", Stage::Pixel),
            [Some(2), None]
        );
        assert_eq!(
            stage_options(&reach, &[2, 3], "shadow_generate", Stage::Vertex),
            [None, None]
        );
    }

    #[test]
    fn no_option_names_every_option_but_chooses_none() {
        let reach = definition(true, &[]);
        let defines = option_defines(&reach, &[None, Some(3)]);
        let has = |name: &str| defines.iter().any(|(known, _)| known == name);
        assert!(
            !has("calc_albedo_ps"),
            "no function without an option: {defines:?}"
        );
        assert!(!has("category_albedo"), "{defines:?}");
        assert!(has("category_albedo_option_detail"), "{defines:?}");
        assert!(defines.contains(&(
            "calc_blend_mode_ps".to_owned(),
            "calc_alpha_blend".to_owned()
        )));
        assert!(defines.contains(&(
            "category_blend_mode".to_owned(),
            "category_blend_mode_option_alpha_blend".to_owned()
        )));
    }

    fn request(definition: &CompiledDefinition, dialect: Gen3Dialect, options: &[(&str, &str)], entry: &str, vertex: VertexType) -> Result<PassRecipe, ShaderFaultKind> {
        let options: Vec<(Box<str>, Box<str>)> = options.iter().map(|(category, option)| (Box::from(*category), Box::from(*option))).collect();
        let method = Method { dialect, family: "shader", options: &options, entry, vertex, own_albedo: true, lod_bias: false };
        method_recipe(definition, &method)
    }

    fn defined<'a>(stage: &'a StageRecipe, name: &str) -> Option<&'a str> {
        stage.defines.iter().find(|(known, _)| known == name).map(|(_, value)| value.as_str())
    }

    #[test]
    fn a_method_compiles_its_own_file_and_its_pixel_stage_for_the_first_vertex_type() {
        let halo3 = CompiledDefinition { entry_points: vec!["static_sh".to_owned()], ..definition(false, &[]) };
        let pass = request(&halo3, Gen3Dialect::Halo3, &[("albedo", "detail")], "static_sh", VertexType::Skinned).unwrap();
        assert_eq!(pass.vertex.text, StageText::Include("templated\\shader.fx".to_owned()));
        assert_eq!(pass.vertex.entry, StageEntry::Function("static_sh_vs".to_owned()));
        assert_eq!(defined(&pass.vertex, "vertex_type"), Some("s_skinned_vertex"));
        assert_eq!(defined(&pass.pixel, "vertex_type"), Some("s_world_vertex"));
        assert_eq!(defined(&pass.pixel, "calc_albedo_ps"), Some("calc_detail"));
        assert_eq!(defined(&pass.pixel, "maybe_calc_albedo"), Some("1"));
        let reach = request(&halo3, Gen3Dialect::Reach, &[], "static_sh", VertexType::Skinned).unwrap();
        assert_eq!(defined(&reach.pixel, "maybe_calc_albedo"), None, "Reach's sources never read it");
    }

    #[test]
    fn a_screen_shader_is_drawn_by_our_triangle() {
        let halo3 = CompiledDefinition { entry_points: vec!["default".to_owned()], ..definition(false, &[]) };
        let pass = request(&halo3, Gen3Dialect::Halo3, &[], "default", VertexType::Screen).unwrap();
        assert_eq!(pass.vertex.text, StageText::Own(SCREEN_VERTEX));
        assert_eq!(pass.pixel.entry, StageEntry::Function("default_ps".to_owned()));
    }

    #[test]
    fn an_entry_the_family_does_not_have_is_no_pass() {
        let reach = definition(false, &[]);
        assert_eq!(request(&reach, Gen3Dialect::Reach, &[], "static_sh", VertexType::World).err(), Some(ShaderFaultKind::NoSuchEntry));
    }

    #[test]
    fn a_decorators_packed_position_stays_a_whole_number() {
        let reach = engine_recipe(engine_shaders::REACH_DECORATOR_MESH, 0);
        assert_eq!((reach.vertex.integer_inputs, reach.pixel.integer_inputs), (PACKED_PLACEMENT, &[] as &[&str]));
        assert_eq!(reach.vertex.text, StageText::Include("decorators\\decorator_mesh.hlsl".to_owned()));
        assert_eq!(engine_recipe(engine_shaders::HALO3_DECORATOR_STATIC, 0).vertex.integer_inputs, &[] as &[&str]);
    }

    #[test]
    fn reachs_shield_moves_by_other_maps_than_it_is_drawn_with() {
        let shield = engine_recipe(engine_shaders::REACH_SHIELD_IMPACT, 0);
        assert_eq!(defined(&shield.vertex, "shield_impact_noise_texture1"), Some("shield_oscillation_texture1"));
        assert_eq!(defined(&shield.pixel, "shield_impact_noise_texture1"), None);
        assert_eq!(defined(&shield.pixel, "entry_point"), Some("default"));
        assert_eq!(defined(&engine_recipe(engine_shaders::HALO3_SHIELD_IMPACT, 0).pixel, "entry_point"), None);
    }
}
