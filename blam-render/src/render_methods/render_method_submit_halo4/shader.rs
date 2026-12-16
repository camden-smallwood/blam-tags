//! A Halo 4 `material_shader` read once for a load's materials: its
//! parameters and its effect, parsed on first use, and the passes its
//! techniques reflect to. Its entry points, blend and sampler options are
//! the engine's (`blam_sim::render_methods::material_halo4`).

use crate::host::RenderLoader;
use blam_shade::shader_compiler::shader_compiler_gen3::Gen3Pass;
use blam_shade::hlsl::parse::Program;
use blam_shade::hlsl::emit::Stage;
use blam_tags::material::MaterialShader;
use blam_shade::hlsl::emit::Translated;
use std::collections::HashMap;
use std::sync::Arc;

/// A material shader read once: its parameters and its parsed effect.
pub struct H4Shader {
    pub(crate) shader: MaterialShader,
    /// The parsed effect, parsed on first use: a translation read back from
    /// disk needs none (TAG-LOAD step 3).
    pub(crate) program: LazyProgram,
    /// Translated passes by technique, kept for every material of the shader.
    passes: HashMap<&'static str, Option<Arc<Gen3Pass>>>,
}

pub(crate) use blam_sim::render_methods::material_halo4::{
    ENTRY_ALBEDO, ENTRY_DEFAULT, ENTRY_SINGLE_PASS_SINGLE_PROBE, ENTRY_STATIC_PROBE, h4_blend, h4_sampler,
};

pub(crate) fn read_shader(reader: &blam_sim::tag_files::tag_loader::TagLoader, path: &str) -> Result<H4Shader, String> {
    let tag = reader
        .load(path, "material_shader", *b"mats")
        .map_err(|error| error.to_string())?;
    Ok(H4Shader {
        shader: MaterialShader::from_tag(&tag),
        program: LazyProgram { host: reader.host().clone(), source: reader.source().clone(), path: path.to_owned(), parsed: std::sync::OnceLock::new() },
        passes: HashMap::new(),
    })
}

/// A `material_shader`'s effect, parsed with Halo 4's defines the first
/// time it is asked for ([`blam_shade::shader_compiler::material_shader_halo4::h4_parsed`]: once a load).
pub struct LazyProgram {
    host: crate::host::Host,
    source: blam_tags::tag_file_backends::TagSource,
    path: String,
    parsed: std::sync::OnceLock<Result<Arc<Program>, String>>,
}

impl LazyProgram {
    /// The parsed effect.
    pub(crate) fn get(&self) -> Result<Arc<Program>, String> {
        self.parsed.get_or_init(|| blam_shade::shader_compiler::material_shader_halo4::h4_parsed(&crate::host::LoaderSources(crate::host::loader(&self.host, &self.source)), &self.path)).clone()
    }

    /// `make`'s translation from this effect, kept on disk between runs
    /// under `what` with the shader file's size and time (TAG-LOAD step 3):
    /// read back, the effect is not parsed.
    pub(crate) fn kept<T: serde::Serialize + serde::de::DeserializeOwned + Clone + Send + 'static>(
        &self,
        what: &str,
        make: impl FnOnce(&Program) -> Result<T, String>,
    ) -> Result<T, String> {
        let kit = self.source.loose_root().map(std::path::Path::to_path_buf);
        let key = kit.as_ref().map(|root| format!("h4 object|{}|{}|{what}", root.display(), self.path));
        let sources: Vec<std::path::PathBuf> =
            kit.as_ref().map(|root| blam_tags::paths::resolve_tag_path(root, &self.path, "material_shader")).into_iter().collect();
        blam_shade::translate::translation_cache::get_or_make_from(key.as_deref(), kit.as_deref(), &sources, || make(&*self.get()?))
    }
}

impl H4Shader {
    /// A technique drawn on the preview's skinned vertices: its wgpu
    /// reflection (uniforms and textures, no text; LOAD-PERF E, GL removal
    /// P4).
    pub(crate) fn pass(&mut self, technique: &'static str) -> Option<Arc<Gen3Pass>> {
        let lazy = &self.program;
        self.passes
            .entry(technique)
            .or_insert_with(|| lazy.pass(technique))
            .clone()
    }
}

impl LazyProgram {
    /// `technique`'s pass ([`H4Shader::pass`]): its reflection.
    pub fn pass(&self, technique: &'static str) -> Option<Arc<Gen3Pass>> {
        use blam_shade::shader_compiler::shader_compiler_gen3::reflection_of;
        let (vertex, pixel) = self.reflected_stages(technique).ok()?;
        Some(Arc::new(reflection_of(vertex, pixel, blam_sim::models::render_models::SKINNING_NODE_LIMIT)))
    }

    /// `technique`'s two stages as the wgpu back end reflects them
    /// ([`reflect_pass`](blam_shade::shader_compiler::material_shader_halo4::reflect_pass): no text, so no
    /// sampler limit), kept on disk.
    fn reflected_stages(&self, technique: &'static str) -> Result<(Translated, Translated), String> {
        self.kept(&format!("pass|{technique}|wgpu reflection"), |program| {
            if !program.techniques.iter().any(|candidate| &*candidate.name == technique) {
                return Err(format!("no technique {technique}"));
            }
            let vertex = blam_shade::shader_compiler::material_shader_halo4::reflect_pass(program, technique, "skinned", Stage::Vertex)?;
            let pixel = match blam_shade::shader_compiler::material_shader_halo4::reflect_pass(program, technique, "_default", Stage::Pixel) {
                Err(_) if technique == "shadow_generate" => empty_stage(),
                other => other?,
            };
            Ok((vertex, pixel))
        })
    }
}

/// A stage that reads nothing: `shadow_generate`'s missing pixel stage.
fn empty_stage() -> Translated {
    Translated { source: String::new(), uniforms: Vec::new(), textures: Vec::new(), attributes: Vec::new(), interface: None, bindings: None }
}

