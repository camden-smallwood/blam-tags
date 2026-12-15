//! The preprocessor defines every Halo 3 and Reach render method compile
//! takes (Ares `shader_compiler/shader_define.h`). The chosen options' own
//! defines come from the definition, which the load reads.

use super::shader_compiler_gen3::VERTEX_TYPES;
use crate::hlsl::emit::Stage;
use blam_tags::render_method::dialect::RenderMethodDialect;

/// `sub_140C587A0`: what every shader compiles with. Reach's `sub_141171B10`
/// adds `_standard_vs`, without which every vertex shader body is compiled
/// out, and `disable_register_reorder`.
pub fn base_defines(
    dialect: RenderMethodDialect,
    vertex_type: usize,
    stage: Stage,
) -> Vec<(String, String)> {
    let (vertex, deform) = VERTEX_TYPES[vertex_type];
    let stage = match stage {
        Stage::Vertex => "VERTEX_SHADER",
        Stage::Pixel => "PIXEL_SHADER",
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
    if dialect == RenderMethodDialect::Reach {
        defines.extend([("_standard_vs", "1"), ("disable_register_reorder", "1")]);
    }
    defines
        .into_iter()
        .map(|(name, value)| (name.to_owned(), value.to_owned()))
        .collect()
}
