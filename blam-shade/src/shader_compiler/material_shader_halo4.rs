//! Halo 4's material shaders, from the source each tag carries.
//!
//! A `material_shader` embeds every file its offline compile opened, its
//! `.fx` first, under `source shader files` (`data\shaders\material_shaders\..`
//! paths). The `.fx` is a D3DX effect: one `technique11` per entry point, a
//! `_default` pass naming the pixel shader and a pass per vertex kind
//! (`world`, `rigid`, `skinned`, `rigid_boned`, `rigid_blendshaped`,
//! `skinned_blendshaped`) naming its vertex shader. `DX_VERSION=11` is the
//! only define the compile needs; `pc` follows from it in `core.fxh`.

use std::collections::HashMap;
use std::sync::Arc;

use crate::hlsl::emit::{Backend, Stage, TranslateOptions, Translated, translate};
use crate::hlsl::parse::{Program, parse};
use crate::hlsl::pre::{Preprocessor, Token};
use crate::shader_compiler::shader_sources::ShaderSources;

/// A full-screen triangle for an explicit shader's pass (the vertex text of
/// Halo 4's screen-space passes), its texcoord running up the picture as
/// GL's targets do: v is GL's t. Baboon's hologram screen rectangles are
/// handed over in the same terms.
pub const SCREEN_VERTEX: &str = include_str!("screen_halo4.vert");

/// Where an `#include` falls back to when the including file's own folder
/// doesn't hold it.
const INCLUDE_ROOT: &str = "data\\shaders\\material_shaders\\include";

/// A path as the tool wrote it, folded to one spelling: backslashes, `.` and
/// `..` resolved, lowercase (Windows paths ignore case).
pub fn normalize_path(path: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for part in path.split(['\\', '/']) {
        match part {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            part => parts.push(part),
        }
    }
    parts.join("\\").to_ascii_lowercase()
}

/// One `material_shader`'s embedded sources.
#[derive(Debug)]
pub struct H4ShaderSource {
    /// The `.fx` the material shader was compiled from.
    pub main: Arc<str>,
    /// Normalized path to the path as stored and the text.
    files: HashMap<String, (Arc<str>, Arc<str>)>,
}

impl H4ShaderSource {
    /// The `material_shader` at `path`, its embedded files read through
    /// `sources` ([`ShaderSources::material_shader_files`]).
    pub fn read(sources: &impl ShaderSources, path: &str) -> Result<Self, String> {
        let embedded = sources
            .material_shader_files(path)
            .map_err(|error| format!("{path}: {error}"))?;
        let mut files = HashMap::new();
        let mut main = None;
        for (name, data) in embedded {
            // The tool kept the bytes as read: CRLF line ends, a trailing NUL.
            let text: String = String::from_utf8_lossy(&data)
                .chars()
                .filter(|&c| c != '\0' && c != '\r')
                .collect();
            let name: Arc<str> = Arc::from(name);
            main.get_or_insert_with(|| name.clone());
            files.insert(normalize_path(&name), (name, Arc::from(text)));
        }
        let main = main.ok_or_else(|| format!("{path}: no source shader files"))?;
        Ok(Self { main, files })
    }

    /// An `#include`: beside the including file first, then the include root.
    pub fn resolve(&self, name: &str, includer: &str) -> Option<(Arc<str>, Arc<str>)> {
        let folder = includer
            .rsplit_once(['\\', '/'])
            .map_or("", |(folder, _)| folder);
        [
            format!("{folder}\\{name}"),
            format!("{INCLUDE_ROOT}\\{name}"),
        ]
        .iter()
        .find_map(|candidate| self.files.get(&normalize_path(candidate)))
        .map(|(path, text)| (path.clone(), text.clone()))
    }

    /// The whole effect, preprocessed.
    pub fn tokens(&self, defines: &[(&str, &str)]) -> Result<Vec<Token>, String> {
        let (main, text) = self
            .files
            .get(&normalize_path(&self.main))
            .cloned()
            .ok_or("main file missing")?;
        // Each file is read once per effect, so it is split as it is read.
        let mut include = |name: &str, includer: &str| {
            let includer = if includer.is_empty() { &main } else { includer };
            let (path, text) = self.resolve(name, includer)?;
            // Every `material_shader` embeds its own copy of the shared
            // includes: split once a load by their text (LOAD-PERF C).
            Some((path, crate::hlsl::program_memo::memo_lines(&text)))
        };
        Preprocessor::new(defines, &mut include).run(&text)
    }

    /// The whole effect, preprocessed and parsed.
    pub fn program(&self, defines: &[(&str, &str)]) -> Result<Program, String> {
        parse(&self.tokens(defines)?)
    }
}

/// The defines every PC material shader compiles with: the DX11 path, and
/// `BLEND_MODE_<mode>` for each `alpha_blend_mode_enum` option by its index,
/// which effect shaders compare `vs_alpha_blend_mode` and
/// `ps_alpha_blend_mode` against (`blend_modes.fxh`) [inferred: the engine's
/// compile passes them]. Built once from the engine's
/// [`AlphaBlendMode`](blam_tags::render_method::AlphaBlendMode), whose
/// first [`HALO4_COUNT`](blam_tags::render_method::AlphaBlendMode::HALO4_COUNT)
/// options are the definitions' by name and order; its strings live
/// for the process.
pub static H4_DEFINES: std::sync::LazyLock<Vec<(&'static str, &'static str)>> =
    std::sync::LazyLock::new(|| {
        use blam_tags::SchemaEnum;
        use blam_tags::render_method::AlphaBlendMode;
        std::iter::once(("DX_VERSION", "11"))
            .chain(AlphaBlendMode::variants()[..AlphaBlendMode::HALO4_COUNT].iter().map(|&mode| {
                let name: &'static str = format!("BLEND_MODE_{}", mode.schema_name()).leak();
                let index: &'static str = mode.to_index().to_string().leak();
                (name, index)
            }))
            .collect()
    });

/// One stage of a technique's pass, translated.
#[cfg(any(test, feature = "test-support"))]
pub fn translate_pass(
    program: &Program,
    technique: &str,
    pass: &str,
    stage: Stage,
) -> Result<Translated, String> {
    translate_pass_feeding(program, technique, pass, stage, &[])
}

/// [`translate_pass`], with the vertex inputs `integer_inputs` names fed as
/// integers ([`TranslateOptions::integer_inputs`]).
#[cfg(any(test, feature = "test-support"))]
pub fn translate_pass_feeding(
    program: &Program,
    technique: &str,
    pass: &str,
    stage: Stage,
    integer_inputs: &[&str],
) -> Result<Translated, String> {
    translate_pass_for(program, technique, pass, stage, integer_inputs, Backend::Gl410)
}

/// [`translate_pass_feeding`] for `backend`.
#[cfg(any(test, feature = "test-support"))]
pub fn translate_pass_for(
    program: &Program,
    technique: &str,
    pass: &str,
    stage: Stage,
    integer_inputs: &[&str],
    backend: Backend,
) -> Result<Translated, String> {
    pass_stage(program, technique, pass, stage, integer_inputs, backend, false)
}

/// [`translate_pass_for`], or with `reflect_only` its reflection alone.
fn pass_stage(
    program: &Program,
    technique: &str,
    pass: &str,
    stage: Stage,
    integer_inputs: &[&str],
    backend: Backend,
    reflect_only: bool,
) -> Result<Translated, String> {
    let stage_name = match stage {
        Stage::Vertex => "vs",
        Stage::Pixel => "ps",
    };
    // A material technique's pixel shader is its `_default` pass, beside one
    // vertex pass per vertex type; an explicit shader's one pass holds both.
    let pass = match stage {
        Stage::Pixel
            if program
                .pass_function(technique, "_default", stage_name)
                .is_some() =>
        {
            "_default"
        }
        _ => pass,
    };
    let shader = program
        .pass_function(technique, pass, stage_name)
        .ok_or_else(|| format!("no {stage_name} in {technique}/{pass}"))?;
    let options = TranslateOptions { arguments: &shader.arguments, integer_inputs, backend, ..TranslateOptions::default() };
    if reflect_only {
        crate::hlsl::emit::reflect(program, &shader.function, stage, &options)
    } else {
        translate(program, &shader.function, stage, &options)
    }
}

/// One stage of a technique's pass as the wgpu back end reflects it
/// (`emit::reflect`: its uniforms and textures, no text, so no sampler
/// limit): what a material binds by (GL removal P4).
pub fn reflect_pass(program: &Program, technique: &str, pass: &str, stage: Stage) -> Result<Translated, String> {
    pass_stage(program, technique, pass, stage, &[], Backend::Wgpu450, true)
}

/// One stage of `technique`'s pass for `vertex_pass` with the wgpu back end
/// and `states` (the renderer's pick, as `translate_pass_feeding` picks):
/// the pixel stage is the technique's `_default` pass where it has one, else
/// the vertex pass's own; the material samplers' `MipLODBias` (`2 − 0.25 ×
/// mode`, H2AMP sapien 0x140C96E60) is applied.
pub fn technique_stage(program: &Program, technique: &str, vertex_pass: &str, stage: Stage, states: &[(&str, u32)]) -> Result<Translated, String> {
    let stage_name = if stage == Stage::Vertex { "vs" } else { "ps" };
    let pass = if stage == Stage::Pixel && program.pass_function(technique, "_default", stage_name).is_some() { "_default" } else { vertex_pass };
    let shader = program.pass_function(technique, pass, stage_name).ok_or_else(|| format!("no {stage_name} in {technique}/{pass}"))?;
    translate(
        program,
        &shader.function,
        stage,
        &TranslateOptions { arguments: &shader.arguments, backend: Backend::Wgpu450, sampler_states: states, lod_bias: true, ..TranslateOptions::default() },
    )
}

/// Which of an explicit shader's two stages a path names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExplicitStage {
    Vertex,
    Pixel,
}

impl ExplicitStage {
    /// The explicit shader's field naming this stage's `material_shader`.
    pub fn field(self) -> &'static str {
        match self {
            Self::Vertex => "explicit vertex shader",
            Self::Pixel => "explicit pixel shader",
        }
    }
}

/// The `material_shader` at `path` read and parsed with Halo 4's defines,
/// once a level load for every reader on the load's thread (LOAD-PERF C:
/// the object resolve and the wgpu passes parsed each shader apart). The
/// error is [`H4ShaderSource::read`]'s or the parse's, as before.
pub fn h4_parsed(sources: &impl ShaderSources, path: &str) -> Result<std::sync::Arc<Program>, String> {
    use crate::hlsl::program_memo::memo_program;
    let key = sources.loose_root().map(|root| format!("h4|{}|{path}", root.display()));
    memo_program(key, || H4ShaderSource::read(sources, path)?.program(&H4_DEFINES))
}

/// One stage of the `index`th technique's `pass`, for an explicit shader
/// whose techniques go unnamed and are picked by their place
/// (`MAKE_SS_LIGHT_TECHNIQUE`'s sixteen, entry `flags`).
pub fn translate_technique(
    program: &Program,
    index: usize,
    pass: &str,
    stage: Stage,
) -> Result<Translated, String> {
    let stage_name = match stage {
        Stage::Vertex => "vs",
        Stage::Pixel => "ps",
    };
    let technique = program
        .techniques
        .get(index)
        .ok_or_else(|| format!("no technique {index}"))?;
    let (_, shaders) = technique
        .passes
        .iter()
        .find(|(name, _)| &**name == pass)
        .ok_or_else(|| format!("no pass {pass} in technique {index}"))?;
    let shader = shaders
        .iter()
        .find(|shader| &*shader.stage == stage_name)
        .ok_or_else(|| format!("no {stage_name} in technique {index}/{pass}"))?;
    translate(program, &shader.function, stage, &TranslateOptions { arguments: &shader.arguments, ..TranslateOptions::default() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_fold_case_folders_and_parents() {
        assert_eq!(
            normalize_path(
                "data\\shaders\\material_shaders\\include\\parameters\\..\\core\\Core.fxh"
            ),
            "data\\shaders\\material_shaders\\include\\core\\core.fxh"
        );
        assert_eq!(normalize_path("a/./b//c"), "a\\b\\c");
    }

    #[test]
    fn includes_look_beside_the_includer_before_the_root() {
        let file =
            |path: &str, text: &str| (normalize_path(path), (Arc::from(path), Arc::from(text)));
        let source = H4ShaderSource {
            main: Arc::from("data\\shaders\\material_shaders\\materials\\a.fx"),
            files: HashMap::from([
                file("data\\shaders\\material_shaders\\materials\\a.fx", "main"),
                file(
                    "data\\shaders\\material_shaders\\materials\\common.fxh",
                    "beside",
                ),
                file(
                    "data\\shaders\\material_shaders\\include\\common.fxh",
                    "root",
                ),
                file(
                    "data\\shaders\\material_shaders\\include\\core\\core.fxh",
                    "core",
                ),
            ]),
        };
        let materials = "data\\shaders\\material_shaders\\materials\\a.fx";
        assert_eq!(
            &*source.resolve("common.fxh", materials).unwrap().1,
            "beside"
        );
        let core = "data\\shaders\\material_shaders\\include\\core\\core.fxh";
        assert_eq!(&*source.resolve("common.fxh", core).unwrap().1, "root");
        assert_eq!(
            &*source.resolve("core/core.fxh", materials).unwrap().1,
            "core"
        );
        assert!(source.resolve("missing.fxh", materials).is_none());
    }

    /// The effect shaders' `BLEND_MODE_<mode>` defines are the engine enum's
    /// options by name and index, as `vs_alpha_blend_mode` sends them.
    #[test]
    fn every_blend_mode_is_defined_by_its_name_and_index() {
        use blam_tags::SchemaEnum;
        use blam_tags::render_method::AlphaBlendMode as Mode;
        assert_eq!(H4_DEFINES.len(), 1 + Mode::HALO4_COUNT);
        assert_eq!(H4_DEFINES[0], ("DX_VERSION", "11"));
        for &mode in &Mode::variants()[..Mode::HALO4_COUNT] {
            let name = format!("BLEND_MODE_{}", mode.schema_name());
            let index = (mode as u8).to_string();
            assert!(
                H4_DEFINES.iter().any(|&(define, value)| define == name && value == index),
                "{name} = {index}"
            );
        }
        assert!(H4_DEFINES.iter().any(|&(define, value)| define == "BLEND_MODE_alpha_blend_additive_transparent" && value == "24"));
    }
}
