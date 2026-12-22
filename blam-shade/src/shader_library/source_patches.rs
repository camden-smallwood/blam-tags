//! The changes made to the games' **source**, because Direct3D 11 and naga's
//! back ends differ or because our renderer gives a pass its values another
//! way. There is no other place that changes a shader's text.

use std::borrow::Cow;
use std::sync::Arc;

use super::{Gen3Dialect, ShaderFile, SourceText};
use crate::shader_compiler::material_shader_halo4::normalize_path;
use crate::shader_compiler::shader_include_gen3::include_tag;

/// One change of one file, made when a request reads it, whatever the request
/// is, and before its text is hashed: a changed row makes other passes.
///
/// The file may hold `anchor` `count` times, or not at all (a mod's own
/// version). Anything else means that the row no longer knows the file, and
/// the request answers a fault.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SourcePatch {
    pub dialect: Gen3Dialect,
    /// As the game's source names it in an `#include`.
    pub file: &'static str,
    /// Empty: `replacement` is the whole file, which no kit has.
    pub anchor: &'static str,
    pub replacement: &'static str,
    pub count: u8,
}

/// The light arrays of `lighting_data`, written through a counted index, the
/// first light's: `[0]`, since both functions run before any other light is
/// added. Metal's compiler faults on the write through a counter that naga
/// bounds, on some machines.
const FLOATING_SHADOW: &str = "lighting\\floating_shadow.fxh";
const DYNAMIC_LIGHTING: &str = "entrypoints\\dynamic_lighting.fxh";

pub static SOURCE_PATCHES: &[SourcePatch] = &[
    SourcePatch {
        dialect: Gen3Dialect::Halo4,
        file: FLOATING_SHADOW,
        anchor: "light_direction_specular_scalar[shader_data.lighting_data.light_component_count]",
        replacement: "light_direction_specular_scalar[0]",
        count: 3,
    },
    SourcePatch {
        dialect: Gen3Dialect::Halo4,
        file: FLOATING_SHADOW,
        anchor: "light_intensity_diffuse_scalar[shader_data.lighting_data.light_component_count]",
        replacement: "light_intensity_diffuse_scalar[0]",
        count: 3,
    },
    SourcePatch {
        dialect: Gen3Dialect::Halo4,
        file: DYNAMIC_LIGHTING,
        anchor: "light_direction_specular_scalar[lighting_data.light_component_count]",
        replacement: "light_direction_specular_scalar[0]",
        count: 1,
    },
    SourcePatch {
        dialect: Gen3Dialect::Halo4,
        file: DYNAMIC_LIGHTING,
        anchor: "light_intensity_diffuse_scalar[lighting_data.light_component_count]",
        replacement: "light_intensity_diffuse_scalar[0]",
        count: 1,
    },
    // Halo 3's and ODST's patchy fog: the quad is the fixed (x, y, 1, 1), and
    // this matrix, the draw's own, puts it into the view, so that
    // `View_Projection` stays the one every pass of the view reads.
    SourcePatch {
        dialect: Gen3Dialect::Halo3,
        file: "patchy_fog.hlsl",
        anchor: "struct s_vertex_in",
        replacement: "float4x4 baboon_patchy_world;\nstruct s_vertex_in",
        count: 1,
    },
    SourcePatch {
        dialect: Gen3Dialect::Halo3,
        file: "patchy_fog.hlsl",
        anchor: "vertex_out.position= mul(vertex_in.position, View_Projection);",
        replacement: "vertex_in.position= mul(vertex_in.position, baboon_patchy_world);\n\tvertex_out.position= mul(vertex_in.position, View_Projection);",
        count: 1,
    },
    // Reach's `decorators.hlsl` includes this header, which the include rule
    // cuts to `decorators\decorators`: the decorator source itself. No kit has
    // it. It only sets the alpha test, and Reach's compiled decorator shaders
    // clip at 0.5.
    SourcePatch {
        dialect: Gen3Dialect::Reach,
        file: "decorators\\decorators.h",
        anchor: "",
        replacement: "#define k_decorator_alpha_test_threshold 0.5f\n",
        count: 1,
    },
];

impl SourcePatch {
    /// Whether `file` is the one this row changes.
    pub fn is_of(&self, file: &ShaderFile) -> bool {
        if self.anchor.is_empty() {
            return false;
        }
        match file {
            ShaderFile::Include(name) => {
                self.dialect != Gen3Dialect::Halo4 && name.eq_ignore_ascii_case(&include_tag(self.dialect, self.file))
            }
            ShaderFile::Embedded { file, .. } => {
                let path = normalize_path(file);
                let folder = path.strip_suffix(self.file);
                self.dialect == Gen3Dialect::Halo4 && folder.is_some_and(|folder| folder.is_empty() || folder.ends_with('\\'))
            }
            ShaderFile::Kit(_) | ShaderFile::Tag { .. } => false,
        }
    }
}

/// The text for an `#include` that no kit has a file for.
pub(super) fn whole_file(dialect: Gen3Dialect, name: &str) -> Option<&'static str> {
    let name = name.replace('/', "\\");
    let row = SOURCE_PATCHES.iter().find(|patch| patch.anchor.is_empty() && patch.dialect == dialect && patch.file.eq_ignore_ascii_case(&name));
    row.map(|patch| patch.replacement)
}

/// `source`, the text of `file`, as our passes compile it.
pub(super) fn patched(file: &ShaderFile, source: Arc<SourceText>) -> Result<Arc<SourceText>, String> {
    let mut text = Cow::Borrowed(&*source.text);
    for patch in SOURCE_PATCHES.iter().filter(|patch| patch.is_of(file)) {
        let found = text.matches(patch.anchor).count();
        if found == 0 {
            continue;
        }
        if found != usize::from(patch.count) {
            return Err(format!("{}: {found} times \"{}\", which our change of it expects {} times", patch.file, patch.anchor, patch.count));
        }
        text = Cow::Owned(text.replace(patch.anchor, patch.replacement));
    }
    let changed = match text {
        Cow::Borrowed(_) => None,
        Cow::Owned(text) => Some(Arc::new(SourceText::of(&text))),
    };
    Ok(changed.unwrap_or(source))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source(text: &str) -> Arc<SourceText> {
        Arc::new(SourceText::of(text))
    }

    fn embedded(file: &str) -> ShaderFile {
        ShaderFile::Embedded { shader: "shaders\\a".to_owned(), file: file.to_owned() }
    }

    #[test]
    fn a_patch_finds_its_file_and_no_other() {
        let shadow = &SOURCE_PATCHES[0];
        assert!(shadow.is_of(&embedded("data\\shaders\\material_shaders\\include\\materials\\..\\lighting\\Floating_Shadow.fxh")));
        assert!(!shadow.is_of(&embedded("data\\shaders\\material_shaders\\include\\lighting\\dynamic_lighting.fxh")));
        assert!(!shadow.is_of(&embedded("include\\old_lighting\\floating_shadow.fxh")));
        let fog = &SOURCE_PATCHES[4];
        assert!(fog.is_of(&ShaderFile::Include("shaders\\patchy_fog_hlsl".to_owned())));
        assert!(!fog.is_of(&ShaderFile::Include("shaders\\explicit\\patchy_fog".to_owned())), "Reach's");
        assert!(!fog.is_of(&ShaderFile::Kit("shaders\\patchy_fog_hlsl".to_owned())));
    }

    #[test]
    fn a_patch_is_made_as_often_as_it_says_or_not_at_all() {
        let file = embedded("include\\entrypoints\\dynamic_lighting.fxh");
        let line = SOURCE_PATCHES[2].anchor;
        let raw = source(&format!("a.{line} = 1;"));
        let once = patched(&file, Arc::clone(&raw)).unwrap();
        assert_eq!(&*once.text, "a.light_direction_specular_scalar[0] = 1;");
        assert_ne!(once.hash, raw.hash, "another text, another pass");
        let none = source("a mod's own");
        assert!(Arc::ptr_eq(&patched(&file, Arc::clone(&none)).unwrap(), &none));
        assert!(patched(&file, source(&format!("{line} {line}"))).is_err());
    }

    #[test]
    fn the_first_light_uses_literal_indices_without_removing_later_counted_work() {
        use crate::hlsl::emit::{Stage, TranslateOptions, translate};
        use crate::hlsl::naga_check::naga_check;
        use crate::hlsl::parse::parse;
        use crate::hlsl::pre::tokenize;

        let file = embedded("data\\shaders\\material_shaders\\include\\entrypoints\\dynamic_lighting.fxh");
        let text = source(
            "struct Lighting {
                 float4 light_direction_specular_scalar[4];
                 float4 light_intensity_diffuse_scalar[4];
                 int light_component_count;
             };
             float4 main_ps(float4 position : SV_Position) : SV_Target {
                 Lighting lighting_data;
                 lighting_data.light_component_count = 0;
                 lighting_data.light_direction_specular_scalar[lighting_data.light_component_count] = float4(1, 2, 3, 4);
                 lighting_data.light_intensity_diffuse_scalar[lighting_data.light_component_count] = float4(4, 3, 2, 1);
                 float4 result = float4(0, 0, 0, 0);
                 for (int i = 0; i <= lighting_data.light_component_count; ++i) {
                     result += lighting_data.light_direction_specular_scalar[i] + lighting_data.light_intensity_diffuse_scalar[i];
                 }
                 return result;
             }",
        );
        let patched = patched(&file, text).unwrap();
        assert!(!patched.text.contains("[lighting_data.light_component_count]"));
        let program = parse(&tokenize(&patched.text)).unwrap();
        let stage = translate(&program, "main_ps", Stage::Pixel, &TranslateOptions::default()).unwrap();
        assert!(stage.source.contains("light_direction_specular_scalar[0]"));
        assert!(stage.source.contains("light_intensity_diffuse_scalar[0]"));
        assert!(stage.source.contains("for ("));
        naga_check(&stage.source, Stage::Pixel).unwrap();
    }

    #[test]
    fn the_header_no_kit_has_goes_by_the_name_in_the_include() {
        assert!(whole_file(Gen3Dialect::Reach, "decorators/decorators.h").is_some());
        assert!(whole_file(Gen3Dialect::Reach, "decorators\\decorators.hlsl").is_none());
        assert!(whole_file(Gen3Dialect::Halo3, "decorators\\decorators.h").is_none());
    }
}
