//! The entry points tool compiles a Halo 3 or Reach render method with (Ares
//! `shader_compiler/shader_compiler.h`, `c_shader_compilation_interface::
//! compile_shader`).

use crate::shader_library::Gen3Dialect;

/// The function each stage compiles. Some entry points share one. Reach's
/// are tool's `off_14290DCC0` (vertex) and `off_14290DBD0` (pixel).
pub fn entry_functions(dialect: Gen3Dialect, entry: &str) -> (String, String) {
    let pair = |vertex: &str, pixel: &str| (vertex.to_owned(), pixel.to_owned());
    match (dialect, entry) {
        (_, "static_prt_ambient" | "static_prt_linear" | "static_prt_quadratic") => {
            (format!("{entry}_vs"), "static_prt_ps".to_owned())
        }
        (Gen3Dialect::Halo3, "dynamic_light_cinematic") => {
            pair("dynamic_light_cine_vs", "dynamic_light_cine_ps")
        }
        (Gen3Dialect::Reach, "dynamic_light") => {
            pair("default_dynamic_light_vs", "dynamic_light_ps")
        }
        (Gen3Dialect::Reach, "dynamic_light_cinematic") => {
            pair("default_dynamic_light_vs", "dynamic_light_cine_ps")
        }
        (Gen3Dialect::Reach, "dynamic_light_hq_shadows") => {
            pair("default_dynamic_light_vs", "dynamic_light_hq_shadows_ps")
        }
        (Gen3Dialect::Reach, "dynamic_light_cinematic_hq_shadows") => pair(
            "default_dynamic_light_vs",
            "dynamic_light_cine_hq_shadows_ps",
        ),
        (Gen3Dialect::Reach, "imposter_static_prt_ambient") => {
            pair("imposter_static_prt_ambient_vs", "imposter_static_prt_ps")
        }
        (_, other) => (format!("{other}_vs"), format!("{other}_ps")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reach_lights_with_the_vertex_function_of_every_light() {
        let of = |dialect, entry| entry_functions(dialect, entry);
        assert_eq!(of(Gen3Dialect::Reach, "dynamic_light").0, "default_dynamic_light_vs");
        assert_eq!(of(Gen3Dialect::Halo3, "dynamic_light").0, "dynamic_light_vs");
        assert_eq!(of(Gen3Dialect::Halo3, "static_prt_linear"), ("static_prt_linear_vs".to_owned(), "static_prt_ps".to_owned()));
    }
}
