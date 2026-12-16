//! Halo 4's shaders for the wgpu renderer: a `material_shader`'s techniques
//! and `rasterizer_globals`' explicit shaders, translated from the source each
//! tag carries with the emitter's wgpu back end, and linked so both stages of
//! a pass agree on every binding.
//!
//! A Halo 4 material shader is a D3DX effect (`blam_shade::shader_compiler::material_shader_halo4`): one
//! `technique11` per entry point, a `_default` pass naming the pixel shader
//! and one pass per vertex type naming its vertex shader (`world`, `rigid`,
//! `skinned`, ...). The GL preview translates the `skinned` pass of
//! `albedo`, `static_probe` and `single_pass_single_probe` for objects
//! (`H4Shader::pass`); a level adds the `world` and `rigid` passes of
//! `albedo`, the lit entries (`static_per_pixel`, `static_per_vertex`,
//! `static_probe`, the single-pass twins) and `shadow_generate`
//! (4-h4-digest.md section 4). The pass picking is the GL preview's
//! (`translate_pass_feeding`): the pixel stage is the technique's `_default`
//! pass where it has one, else the vertex pass's own.
//!
//! An explicit shader (`rasterizer_globals.explicit shaders[i]`) names its
//! vertex and pixel `material_shader`s apart; their techniques go unnamed and
//! are picked by place (`MAKE_SS_LIGHT_TECHNIQUE`'s sixteen:
//! `material_shader_halo4::translate_technique`).
//!
//! A stage is kept by [`ShaderId`] (FNV-1a of its text, stage kind first),
//! as S-2 and R-B keep theirs (the Halo 3 base's [`shader_id`]). The
//! explicit shaders' paths ([`h4_explicit_path`]) and their parsed effects,
//! once a load ([`h4_program`]), are here too.

use crate::host::RenderLoader as _;
use std::collections::HashMap;
use std::sync::Arc;

use blam_sim::tag_files::tag_loader::TagLoader;
use crate::rasterizer::rasterizer_shader_definitions::Halo3Stage;
use crate::rasterizer::rasterizer_states::{PassState, ShaderId, VertexLayoutId};
use crate::render_methods::render_method_submit::PassRef;
use blam_shade::hlsl::emit::{LinkedPass, Stage, link};
use blam_shade::hlsl::parse::Program;
use blam_shade::interface::WgpuInterface;
use blam_shade::shader_compiler::material_shader_halo4::{ExplicitStage, h4_parsed, technique_stage};
use blam_tags::tag_file_backends::TagSource;

/// The Halo 3 base's identity of a stage (FNV-1a over its text, the stage
/// kind first): Halo 4's was the same function.
pub use crate::rasterizer::rasterizer_shader_definitions::shader_id;

/// The vertex types a Halo 4 technique has a pass for that the renderer
/// draws: structure clusters (`world`), instances and rigid objects
/// (`rigid`), and every object the preview draws (`skinned`, as the GL
/// preview draws them).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum H4Vertex {
    World,
    Rigid,
    Skinned,
}

impl H4Vertex {
    /// The technique's pass for this vertex type (`core_vertex_types.fxh`'s
    /// names without `s_` and `_vertex`).
    pub fn pass(self) -> &'static str {
        match self {
            Self::World => "world",
            Self::Rigid => "rigid",
            Self::Skinned => "skinned",
        }
    }
}

/// What a technique pass is translated from.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct PassKey {
    shader: String,
    technique: String,
    vertex: H4Vertex,
    layout: VertexLayoutId,
    states: Vec<(String, u32)>,
}

/// What an explicit pass is translated from.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ExplicitKey {
    index: usize,
    technique: usize,
    pass: String,
    layout: VertexLayoutId,
    states: Vec<(String, u32)>,
}

/// A Halo 4 kit's passes for the wgpu renderer, translated on first ask.
pub struct H4Shaders {
    reader: TagLoader,
    programs: HashMap<String, Result<Arc<Program>, Arc<str>>>,
    stages: HashMap<ShaderId, Halo3Stage>,
    passes: HashMap<PassKey, Result<PassRef, Arc<str>>>,
    // Unread outside its Debug report, or kept as the game lays it out
    // (GL removal P5 dead-code sweep).
    #[allow(dead_code)]
    explicit: HashMap<ExplicitKey, Result<PassRef, Arc<str>>>,
}

impl H4Shaders {
    pub fn new(host: &crate::host::Host, source: &TagSource) -> Self {
        Self { reader: crate::host::loader(host, source), programs: HashMap::new(), stages: HashMap::new(), passes: HashMap::new(), explicit: HashMap::new() }
    }

    /// The host its reader was made for.
    pub fn host(&self) -> &crate::host::Host {
        crate::host::RenderLoader::host(&self.reader)
    }

    /// The `material_shader` at `path`, parsed with Halo 4's defines, once.
    pub fn program(&mut self, path: &str) -> Result<Arc<Program>, String> {
        if let Some(known) = self.programs.get(path) {
            return known.clone().map_err(|error| error.to_string());
        }
        let program = h4_parsed(&crate::host::LoaderSources(&self.reader), path)
            .map_err(|error| Arc::<str>::from(format!("{path}: {error}")));
        self.programs.insert(path.to_owned(), program.clone());
        program.map_err(|error| error.to_string())
    }

    /// `make`'s translation from the `material_shader`s at `paths` (each
    /// carries its own sources), kept on disk between runs under `what`
    /// (TAG-LOAD step 3): read back, no shader is parsed.
    pub(crate) fn kept<T: serde::Serialize + serde::de::DeserializeOwned + Clone + Send + 'static>(
        &mut self,
        paths: &[&str],
        what: &str,
        make: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Result<T, String> {
        let kit = self.reader.source().loose_root().map(std::path::Path::to_path_buf);
        let key = kit.as_ref().map(|root| format!("h4|{}|{}|{what}", root.display(), paths.join("|")));
        let sources: Vec<std::path::PathBuf> = kit
            .as_ref()
            .map(|root| paths.iter().map(|path| blam_tags::paths::resolve_tag_path(root, path, "material_shader")).collect())
            .unwrap_or_default();
        blam_shade::translate::translation_cache::get_or_make_from(key.as_deref(), kit.as_deref(), &sources, || make(self))
    }

    /// Whether the shader at `path` has `technique`.
    pub fn has_technique(&mut self, path: &str, technique: &str) -> bool {
        self.program(path).is_ok_and(|program| program.techniques.iter().any(|candidate| &*candidate.name == technique))
    }

    /// A stage a pass names.
    pub fn stage(&self, id: ShaderId) -> Option<&Halo3Stage> {
        self.stages.get(&id)
    }

    /// `technique`'s pass of the shader at `path` on `vertex`, its textures
    /// sharing sampler slots by `states`, keyed by `layout` (the mesh layout
    /// the material feeds it from).
    pub fn technique_pass(&mut self, path: &str, technique: &str, vertex: H4Vertex, layout: VertexLayoutId, states: &[(&str, u32)]) -> Result<PassRef, String> {
        let key = PassKey {
            shader: path.to_owned(),
            technique: technique.to_owned(),
            vertex,
            layout,
            states: states.iter().map(|(name, id)| ((*name).to_owned(), *id)).collect(),
        };
        if let Some(known) = self.passes.get(&key) {
            return known.clone().map_err(|error| error.to_string());
        }
        // Kept on disk between runs (TAG-LOAD step 3): a pass is made from
        // its `material_shader` alone, which carries its sources.
        let kit = self.reader.source().loose_root().map(std::path::Path::to_path_buf);
        let disk_key = kit.as_ref().map(|root| format!("h4 pass|lod bias|{}|{path}|{technique}|{}|{states:?}", root.display(), vertex.pass()));
        let sources: Vec<std::path::PathBuf> =
            kit.as_ref().map(|root| blam_tags::paths::resolve_tag_path(root, path, "material_shader")).into_iter().collect();
        let made = blam_shade::translate::translation_cache::get_or_make_from(disk_key.as_deref(), kit.as_deref(), &sources, || {
            let program = self.program(path)?;
            if !program.techniques.iter().any(|candidate| &*candidate.name == technique) {
                return Err(format!("no technique {technique}"));
            }
            let vertex_stage = technique_stage(&program, technique, vertex.pass(), Stage::Vertex, states)?;
            let pixel_stage = technique_stage(&program, technique, vertex.pass(), Stage::Pixel, states)?;
            link(&vertex_stage, &pixel_stage, states)
        })
        .map(|linked| self.keep(linked, layout))
            .map_err(|error| Arc::<str>::from(format!("{path} {technique} {}: {error}", vertex.pass())));
        self.passes.insert(key, made.clone());
        made.map_err(|error| error.to_string())
    }

    fn keep(&mut self, linked: LinkedPass, layout: VertexLayoutId) -> PassRef {
        let LinkedPass { vertex, pixel, interface } = linked;
        let vertex_id = shader_id(&vertex, Stage::Vertex);
        let pixel_id = shader_id(&pixel, Stage::Pixel);
        self.stages.entry(vertex_id).or_insert_with(|| Halo3Stage { source: Arc::from(vertex), stage: Stage::Vertex });
        self.stages.entry(pixel_id).or_insert_with(|| Halo3Stage { source: Arc::from(pixel), stage: Stage::Pixel });
        PassRef { vertex: vertex_id, fragment: Some(pixel_id), layout, interface: Some(Arc::<WgpuInterface>::new(interface)), state: PassState::default() }
    }
}

/// `rasterizer_globals`' explicit shader `index`: the path its `stage`
/// names, or why there is none.
pub fn h4_explicit_path(
    reader: &TagLoader,
    index: usize,
    stage: ExplicitStage,
) -> Result<String, String> {
    blam_sim::render_methods::material_halo4::explicit_shader_path(reader, index, stage.field())
}

/// The `material_shader` at `path`, parsed with Halo 4's defines: once a
/// load, a failure too, in the load's caches (`caches.h4.programs`,
/// through the reader's `with_resolve_caches`), so explicit shaders the light,
/// shield and flare passes share (or one pass names for both stages) parse
/// once.
pub fn h4_program(reader: &TagLoader, path: &str) -> Result<std::sync::Arc<Program>, String> {
    if let Some(known) = reader.with_resolve_caches(|caches| caches.h4.programs.get(path).cloned()) {
        return known.map_err(|error| error.to_string());
    }
    let program = h4_parsed(&crate::host::LoaderSources(reader), path).map_err(std::sync::Arc::<str>::from);
    reader.with_resolve_caches(|caches| caches.h4.programs.insert(path.to_owned(), program.clone()));
    program.map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::tag_files::test_kits::{kit_root, kit_source, tags_under};
    use blam_tags::game::GameId;
    use blam_tags::tag_file_backends::TagSource;
    use blam_shade::hlsl::emit::Stage;
    use blam_shade::shader_compiler::material_shader_halo4::{H4_DEFINES, H4ShaderSource, translate_pass, translate_technique};
    use blam_shade::hlsl::naga_check::{block_disagreement, naga_check};

    fn validate(shaders: &H4Shaders, pass: &PassRef) -> Result<(), String> {
        let interface = pass.interface.as_deref().ok_or("a pass without an interface")?;
        for id in [Some(pass.vertex), pass.fragment].into_iter().flatten() {
            let stage = shaders.stage(id).ok_or("a pass naming a stage not kept")?;
            let module = naga_check(&stage.source, stage.stage)?;
            if let Some(error) = block_disagreement(&module, interface) {
                return Err(error);
            }
        }
        Ok(())
    }

    const BLINN: &str = "shaders\\material_shaders\\materials\\srf_blinn";

    /// With `BLAM_TEST_H4EK`: `srf_blinn`'s object and level passes translate,
    /// link and validate in naga on every vertex type the renderer draws; one
    /// pass is translated once; another vertex type is another stage; a
    /// technique the shader lacks is refused (the control: the gate's passes
    /// are real techniques, not refusals that agree).
    ///
    /// The level's techniques (`static_per_pixel`, `static_per_vertex`, the
    /// single-pass per-pixel twin) are swept on every vertex type although
    /// objects draw them on none, so a failure on `world` or `rigid` shows
    /// here before a level draws.
    #[test]
    fn halo4_blinn_passes_validate_in_naga() {
        let Some(source) = kit_source(GameId::Halo4) else {
            eprintln!("halo4_blinn_passes_validate_in_naga: kit skipped (no Halo 4 kit)");
            return;
        };
        let mut shaders = H4Shaders::new(&crate::host::test_host(), &source);
        let layout = VertexLayoutId(1);
        // The engine's textures share their two samplers, as the materials
        // bind them (`engine_sampler_groups`).
        let groups = crate::render_methods::render_method_submit_halo4::engine_sampler_groups(0);
        let states: Vec<(&str, u32)> = groups.iter().map(|(name, id)| (name.as_str(), *id)).collect();
        let mut failures = Vec::new();
        let mut passes = 0;
        for technique in ["albedo", "static_probe", "static_per_pixel", "static_per_vertex", "single_pass_single_probe", "single_pass_per_pixel"] {
            for vertex in [H4Vertex::World, H4Vertex::Rigid, H4Vertex::Skinned] {
                match shaders.technique_pass(BLINN, technique, vertex, layout, &states).and_then(|pass| validate(&shaders, &pass)) {
                    Ok(()) => passes += 1,
                    Err(error) => failures.push(format!("{technique} {vertex:?}: {}", error.lines().take(4).collect::<Vec<_>>().join(" "))),
                }
            }
        }
        for failure in &failures {
            eprintln!("NOTE FAIL {failure}");
        }
        eprintln!("NOTE srf_blinn: {passes} passes valid, {} failed", failures.len());
        assert!(failures.is_empty(), "{} srf_blinn passes failed", failures.len());
        let albedo = shaders.technique_pass(BLINN, "albedo", H4Vertex::World, layout, &[]).unwrap();
        let again = shaders.technique_pass(BLINN, "albedo", H4Vertex::World, layout, &[]).unwrap();
        assert_eq!((albedo.vertex, albedo.fragment), (again.vertex, again.fragment));
        let rigid = shaders.technique_pass(BLINN, "albedo", H4Vertex::Rigid, layout, &[]).unwrap();
        assert_ne!(rigid.vertex, albedo.vertex, "another vertex type is another vertex stage");
        assert!(shaders.technique_pass(BLINN, "no_such_technique", H4Vertex::World, layout, &[]).is_err());
        assert!(!shaders.has_technique(BLINN, "no_such_technique"));
        assert!(shaders.has_technique(BLINN, "static_per_pixel"));
    }

    /// Every object material shader in the kit reads its own sources and
    /// translates the passes an object draws. Water (`materials\water`,
    /// level geometry) reads its triangles from a `StructuredBuffer`, which
    /// waits on the effects work.
    #[test]
    fn every_kit_object_material_shader_translates() {
        let Some(source) = kit_source(GameId::Halo4) else {
            return;
        };
        let TagSource::LooseFolder { root, .. } = &source else {
            unreachable!("a kit is a loose folder")
        };
        let folder = root.join("shaders/material_shaders/materials");
        let tags = tags_under(root, &folder, "material_shader");
        assert!(
            tags.len() > 200,
            "the kit's material shaders: {}",
            tags.len()
        );
        let mut failures = Vec::new();
        let mut passes = 0;
        for tag in &tags {
            if tag.contains("\\water\\") {
                continue;
            }
            let program = match H4ShaderSource::read(
                &crate::host::LoaderSources(crate::host::loader(&crate::host::test_host(), &source)),
                tag,
            )
            .and_then(|shader| shader.program(&H4_DEFINES))
            {
                Ok(program) => program,
                Err(error) => {
                    failures.push(format!("{tag}: {error}"));
                    continue;
                }
            };
            for technique in ["albedo", "static_probe", "single_pass_single_probe"] {
                if !program
                    .techniques
                    .iter()
                    .any(|candidate| &*candidate.name == technique)
                {
                    continue;
                }
                for (pass, stage) in [
                    ("_default", Stage::Pixel),
                    ("rigid", Stage::Vertex),
                    ("skinned", Stage::Vertex),
                ] {
                    match translate_pass(&program, technique, pass, stage) {
                        Ok(_) => passes += 1,
                        Err(error) => failures.push(format!("{tag} {technique} {pass}: {error}")),
                    }
                }
            }
        }
        assert!(
            failures.is_empty(),
            "{} failures, first: {:?}",
            failures.len(),
            &failures[..failures.len().min(5)]
        );
        assert!(passes > 1500, "translated passes: {passes}");
    }

    /// The screen-space light shaders (`rasterizer_globals` explicit 187 and
    /// 204) compile their sixteen techniques from `default_ps`'s uniform
    /// switches; each translates, and the switches reach the GLSL as
    /// constants. A shader whose technique asks no switch (`write_depth`,
    /// explicit 17) still translates, and one past the last does not.
    #[test]
    fn the_screen_space_light_techniques_translate_with_their_switches() {
        let Some(source) = kit_source(GameId::Halo4) else {
            return;
        };
        for path in ["gobo_specular", "pointphysicallycorrect"] {
            let path = format!("shaders\\material_shaders\\explicit_shaders\\lighting\\{path}");
            let program = H4ShaderSource::read(
                &crate::host::LoaderSources(crate::host::loader(&crate::host::test_host(), &source)),
                &path,
            )
            .unwrap()
            .program(&H4_DEFINES)
            .unwrap();
            assert_eq!(program.techniques.len(), 16, "{path}");
            for index in 0..16 {
                let pixel = translate_technique(&program, index, "tiny_position", Stage::Pixel)
                    .unwrap_or_else(|error| panic!("{path} {index}: {error}"));
                // `useGobo` is the first switch.
                let gobo = if index & 1 != 0 { "true" } else { "false" };
                assert!(
                    pixel.source.contains(&format!("hlsl_p1 = {gobo};")),
                    "{path} {index}:\n{}",
                    pixel.source
                );
                translate_technique(&program, index, "tiny_position", Stage::Vertex)
                    .unwrap_or_else(|error| panic!("{path} {index} vertex: {error}"));
            }
            assert!(translate_technique(&program, 16, "tiny_position", Stage::Pixel).is_err());
        }
    }

    /// Every effect material shader in the kit (`shaders\\material_shaders\\fx`)
    /// translates its effect passes: particles' `particle` and
    /// `particle_model` vertex shaders, tracers' and light volumes' own,
    /// and the `_default` pixel shader. Their vertex shaders read their
    /// state from a `StructuredBuffer`.
    #[test]
    fn every_kit_effect_material_shader_translates() {
        let Some(root) = kit_root(GameId::Halo4) else {
            return;
        };
        let folder = root.join("shaders/material_shaders/fx");
        let source = TagSource::LooseFolder {
            root,
            game: Some(GameId::Halo4),
            definitions_root: blam_tags::test_kits::definitions_root(),
        };
        let mut failures = Vec::new();
        let mut passes = 0;
        for entry in std::fs::read_dir(&folder).unwrap().flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            let Some(stem) = name.strip_suffix(".material_shader") else {
                continue;
            };
            let path = format!("shaders\\material_shaders\\fx\\{stem}");
            let program = match H4ShaderSource::read(
                &crate::host::LoaderSources(crate::host::loader(&crate::host::test_host(), &source)),
                &path,
            )
            .and_then(|shader| shader.program(&H4_DEFINES))
            {
                Ok(program) => program,
                Err(error) => {
                    failures.push(format!("{stem}: {error}"));
                    continue;
                }
            };
            let Some(technique) = program
                .techniques
                .iter()
                .find(|technique| &*technique.name == "_default")
            else {
                eprintln!(
                    "NOTE {stem}: techniques {:?}",
                    program
                        .techniques
                        .iter()
                        .map(|t| t.name.clone())
                        .collect::<Vec<_>>()
                );
                continue;
            };
            let pass_names: Vec<_> = technique
                .passes
                .iter()
                .map(|(name, _)| name.clone())
                .collect();
            for pass in pass_names {
                let stage = if &*pass == "_default" {
                    Stage::Pixel
                } else {
                    Stage::Vertex
                };
                match translate_pass(&program, "_default", &pass, stage) {
                    Ok(translated) => {
                        passes += 1;
                        if stage == Stage::Vertex && !translated.source.contains("usamplerBuffer") {
                            eprintln!("NOTE {stem}/{pass}: no buffer");
                        }
                    }
                    Err(error) => failures.push(format!("{stem} {pass}: {error}")),
                }
            }
        }
        for failure in &failures {
            eprintln!("NOTE FAIL {failure}");
        }
        assert!(failures.is_empty(), "{} failures", failures.len());
        assert!(passes > 40, "translated passes: {passes}");
    }
}
