//! Halo 4's explicit shaders as passes (Ares
//! `rasterizer/rasterizer_global_shaders.cpp`): each is a material shader, and
//! a row of the engine's table names a technique in it.

use super::material_shader_halo4::{effect_stage, vertex_pass};
use super::shader_compile_gen3::{PACKED_PLACEMENT, own_triangle};
use super::{PassRecipe, StageEntry, TARGET_VERTEX};
use crate::shader_library::engine_shaders::{EngineShaderId, EngineVertex, TECHNIQUE};
use crate::shader_library::{Gen3Dialect, VertexType};

/// `case` of a Halo 4 row, from the `material_shader` at `path`: the one
/// `rasterizer_globals` names for the row ([`EngineShader::explicit`]).
///
/// [`EngineShader::explicit`]: crate::shader_library::engine_shaders::EngineShader::explicit
pub(crate) fn engine_recipe(shader: EngineShaderId, case: u16, path: &str) -> PassRecipe {
    let row = shader.row();
    let path = path.to_owned();
    let extra = row.cases.get(usize::from(case)).copied().unwrap_or_default();
    let technique = extra.iter().find(|(name, _)| *name == TECHNIQUE).map_or(row.pixel_entry, |(_, technique)| technique).to_owned();
    let defines: Vec<(String, String)> =
        extra.iter().filter(|(name, _)| *name != TECHNIQUE).map(|(name, value)| ((*name).to_owned(), (*value).to_owned())).collect();
    let (vertex, pass) = match row.vertex {
        EngineVertex::Screen => (own_triangle(TARGET_VERTEX), None),
        EngineVertex::Own { vertex, .. } => {
            let pass = vertex_pass(vertex);
            let mut own = effect_stage(&path, StageEntry::Vertex { technique: technique.clone(), pass, from: None }, &defines);
            if vertex == VertexType::Decorator {
                own.integer_inputs = PACKED_PLACEMENT;
            }
            (own, Some(pass))
        }
    };
    PassRecipe {
        dialect: Gen3Dialect::Halo4,
        vertex,
        pixel: effect_stage(&path, StageEntry::Pixel { technique, pass, from: None }, &defines),
        lod_bias: shader.lod_bias(case),
        screen: shader.screen(case),
        turned_dfdy: shader.is_upside_down(case),
        loaded: row.loaded,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shader_compiler::StageText;
    use crate::shader_compiler::shader_include_gen3::include_tag;
    use crate::shader_library::engine_shaders as shaders;

    #[test]
    fn a_case_is_a_technique() {
        let recipe = |shader: EngineShaderId, case| engine_recipe(shader, case, &include_tag(Gen3Dialect::Halo4, shader.row().file));
        let composite = recipe(shaders::HALO4_COMPOSITE, 3);
        assert_eq!(composite.vertex.text, StageText::Own(TARGET_VERTEX));
        assert_eq!(composite.pixel.entry, StageEntry::Pixel { technique: "3".to_owned(), pass: None, from: None });
        // A light brings its own vertex stage, of the same technique.
        let light = recipe(shaders::HALO4_SCREEN_LIGHT, 11);
        let text = StageText::Effect("shaders\\material_shaders\\explicit_shaders\\lighting\\gobo_specular".to_owned());
        assert_eq!((&light.vertex.text, &light.pixel.text), (&text, &text));
        let pass = vertex_pass(VertexType::TinyPosition);
        assert_eq!(light.vertex.entry, StageEntry::Vertex { technique: "11".to_owned(), pass, from: None });
        assert_eq!(light.pixel.entry, StageEntry::Pixel { technique: "11".to_owned(), pass: Some(pass), from: None });
        assert!(!light.pixel.defines.iter().any(|(name, _)| name == TECHNIQUE));
    }

    #[test]
    fn a_row_with_vertices_of_its_own_takes_the_pass_for_them() {
        let decorator = engine_recipe(shaders::HALO4_DECORATOR_MESH, 0, &include_tag(Gen3Dialect::Halo4, shaders::HALO4_DECORATOR_MESH.row().file));
        assert_eq!(decorator.vertex.entry, StageEntry::Vertex { technique: "_default".to_owned(), pass: "decorator", from: None });
        assert_eq!(decorator.vertex.integer_inputs, PACKED_PLACEMENT);
        assert_eq!(engine_recipe(shaders::HALO4_LENS_FLARE, 0, &include_tag(Gen3Dialect::Halo4, shaders::HALO4_LENS_FLARE.row().file)).vertex.integer_inputs, &[] as &[&str]);
    }
}
