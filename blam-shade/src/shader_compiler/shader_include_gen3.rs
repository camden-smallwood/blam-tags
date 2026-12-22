//! Where an `#include` is read from (Ares
//! `rasterizer/rasterizer_shader_include.h`).

use crate::shader_library::Gen3Dialect;

/// The tag behind an `#include`. Halo 3 keeps every source in one folder:
/// `global.fx` is `shaders\global_fx`. Reach's `c_tag_d3dx_include`
/// (tool `sub_141219410`) keeps the folder and cuts the last extension:
/// `templated\albedo.fx` is `shaders\templated\albedo`. Halo 4's includes are
/// inside its `material_shader` tags; `file` is that tag's place, under
/// `shaders\material_shaders`.
pub fn include_tag(dialect: Gen3Dialect, file: &str) -> String {
    match dialect {
        Gen3Dialect::Halo3 => {
            let file = file.rsplit(['/', '\\']).next().unwrap_or(file);
            format!("shaders\\{}", file.replace('.', "_"))
        }
        Gen3Dialect::Reach => {
            let path = file.replace('/', "\\");
            format!("shaders\\{}", without_extension(&path))
        }
        Gen3Dialect::Halo4 => format!("shaders\\material_shaders\\{}", file.replace('/', "\\")),
    }
}

/// A tag path without the extension its name ends in, if it has one. A dot in
/// a folder, or one that starts the name, is not an extension.
fn without_extension(path: &str) -> &str {
    let start = path.rfind('\\').map_or(0, |separator| separator + 1);
    match path[start..].rfind('.') {
        Some(dot) if dot > 0 => &path[..start + dot],
        _ => path,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_game_has_its_own_place_for_an_include() {
        assert_eq!(include_tag(Gen3Dialect::Halo3, "global.fx"), "shaders\\global_fx");
        assert_eq!(include_tag(Gen3Dialect::Halo3, "shared/patchy_fog.hlsl"), "shaders\\patchy_fog_hlsl");
        assert_eq!(include_tag(Gen3Dialect::Reach, "templated/albedo.fx"), "shaders\\templated\\albedo");
        assert_eq!(include_tag(Gen3Dialect::Reach, "v1.2\\albedo"), "shaders\\v1.2\\albedo", "a dot in a folder");
        assert_eq!(
            include_tag(Gen3Dialect::Halo4, "explicit_shaders\\copy\\add"),
            "shaders\\material_shaders\\explicit_shaders\\copy\\add"
        );
    }
}
