//! A Halo 3 or Reach render method's stages compiled from its definition
//! (Ares `shader_compiler/shader_compiler.cpp`, `c_shader_compilation_interface::
//! compile_shader`; Reach tool's `generate-shared-shaders`, 0x140345BD0):
//! the options each stage reads, the defines it compiles with, and the
//! kit's definitions read once. Which passes a renderer keeps is its own.

use super::shader_compiler_gen3::entry_functions;
use super::shader_define_gen3::{base_defines, option_defines};
use super::shader_include_gen3::ShaderIncludes;
use super::shader_sources::ShaderSources;
use crate::hlsl::emit::{Backend, Stage, TranslateOptions, Translated};
use crate::hlsl::program_memo::PrewarmTranslations;
use blam_tags::render_method::RenderMethodDefinition;
use blam_tags::render_method::dialect::RenderMethodDialect;
use std::collections::HashMap;
use std::sync::Arc;

/// The options one stage of `entry` compiles with: the material's own in
/// Halo 3. In Reach a vertex shader is shared by every material of the
/// family, compiled with each option at its default (none, under
/// automatic macros) except the one category it depends on; a shared
/// pixel shader the same.
pub fn stage_options(
    definition: &RenderMethodDefinition,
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
        Stage::Pixel => return own(),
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

/// A kit's sources and render method definitions, each read once, and the
/// stages compiled from them.
pub struct Gen3Compiler<S> {
    /// Its includes, read through its own sources: the definitions below
    /// are read through them too.
    includes: ShaderIncludes<S>,
    definitions: HashMap<String, Option<Arc<RenderMethodDefinition>>>,
}

impl<S: ShaderSources> Gen3Compiler<S> {
    pub fn new(sources: S, dialect: RenderMethodDialect) -> Self {
        Self { includes: ShaderIncludes::new(sources, dialect), definitions: HashMap::new() }
    }

    pub(super) fn use_prewarm(&mut self, batch: Arc<PrewarmTranslations>) {
        self.includes.use_prewarm(batch);
    }

    pub fn dialect(&self) -> RenderMethodDialect {
        self.includes.dialect()
    }

    /// What the includes and definitions are read through.
    pub fn sources(&self) -> &S {
        self.includes.sources()
    }

    /// The definition at `path`, read once.
    pub fn definition(&mut self, path: &str) -> Option<Arc<RenderMethodDefinition>> {
        let sources = self.includes.sources();
        self.definitions
            .entry(path.to_owned())
            .or_insert_with(|| sources.render_method_definition(path).map(Arc::new))
            .clone()
    }

    /// `sub_140C587A0`'s defines, then the family's file for one stage.
    // A stage is all of these: definition, options, entry, vertex type, stage, albedo, target and kind.
    #[allow(clippy::too_many_arguments)]
    fn stage(
        &mut self,
        reflecting: bool,
        definition: &RenderMethodDefinition,
        options: &[usize],
        entry: &str,
        vertex_type: usize,
        stage: Stage,
        own_albedo: bool,
        target: TranslateOptions<'_>,
    ) -> Result<Translated, String> {
        let dialect = self.dialect();
        let mut defines = base_defines(dialect, vertex_type, stage);
        defines.push(("entry_point".to_owned(), entry.to_owned()));
        // `sub_140C587A0`: a blended shader has no albedo pass to read back.
        // Reach's sources never read it; its blended shaders go by `blend_type`.
        if own_albedo && dialect == RenderMethodDialect::Halo3 {
            defines.push(("maybe_calc_albedo".to_owned(), "1".to_owned()));
        }
        defines.extend(option_defines(
            definition,
            &stage_options(definition, options, entry, stage),
        ));
        let main = format!("#include \"{}\"\n", definition.source_file);
        let (vertex, pixel) = entry_functions(dialect, entry);
        self.compile_with(
            reflecting,
            target,
            &defines,
            &main,
            if stage == Stage::Vertex {
                &vertex
            } else {
                &pixel
            },
            stage,
        )
    }

    /// `main` under `defines` and its includes at `entry` as `stage`, with
    /// `target`'s backend and sampler states; with `reflecting`, reflected
    /// (no text) rather than translated.
    pub fn compile_with(
        &mut self,
        reflecting: bool,
        target: TranslateOptions<'_>,
        defines: &[(String, String)],
        main: &str,
        entry: &str,
        stage: Stage,
    ) -> Result<Translated, String> {
        self.includes.compile_for(reflecting, target, defines, main, entry, stage)
    }

    /// An entry point's two stages for `backend`, with `sampler_states`
    /// ([`TranslateOptions::sampler_states`]), as translated.
    // What picks a pass (definition, options, entry, vertex type, albedo) beside the target (backend, sampler states).
    #[allow(clippy::too_many_arguments)]
    pub fn translate_entry_for(
        &mut self,
        backend: Backend,
        sampler_states: &[(&str, u32)],
        definition: &RenderMethodDefinition,
        options: &[usize],
        entry: &str,
        vertex_type: usize,
        own_albedo: bool,
    ) -> Result<(Translated, Translated), String> {
        // Reach's material samplers carry a `MipLODBias` (mode 10 by default,
        // Reach tool 0x1411623C0); Halo 3 and ODST never set one.
        let lod_bias = self.dialect() == RenderMethodDialect::Reach;
        let target = TranslateOptions { backend, sampler_states, lod_bias, ..TranslateOptions::default() };
        self.stages(false, definition, options, entry, vertex_type, own_albedo, target)
    }

    /// An entry point's two stages, the vertex one for `vertex_type` and the
    /// pixel one for the definition's first vertex type; with `reflecting`,
    /// reflected (no text) rather than translated.
    // An entry's stages: the kind, the pass (definition, options, entry, vertex type, albedo) and the target.
    #[allow(clippy::too_many_arguments)]
    pub fn stages(
        &mut self,
        reflecting: bool,
        definition: &RenderMethodDefinition,
        options: &[usize],
        entry: &str,
        vertex_type: usize,
        own_albedo: bool,
        target: TranslateOptions<'_>,
    ) -> Result<(Translated, Translated), String> {
        let vertex = self.stage(
            reflecting,
            definition,
            options,
            entry,
            vertex_type,
            Stage::Vertex,
            own_albedo,
            target,
        )?;
        let pixel_type = definition.pixel_vertex_type;
        let pixel = self.stage(
            reflecting,
            definition,
            options,
            entry,
            pixel_type,
            Stage::Pixel,
            own_albedo,
            target,
        )?;
        Ok((vertex, pixel))
    }
}

#[cfg(test)]
mod stage_option_tests {
    use super::*;
    use blam_tags::render_method::{RenderMethodDefinitionCategory, RenderMethodDefinitionCategoryOption, RenderMethodSharedStages};

    fn category(name: &str, options: &[&str]) -> RenderMethodDefinitionCategory {
        let option = |name: &&str| RenderMethodDefinitionCategoryOption {
            option_name: (*name).to_owned(),
            pixel_function: format!("calc_{name}"),
            ..Default::default()
        };
        RenderMethodDefinitionCategory {
            category_name: name.to_owned(),
            pixel_function: format!("calc_{name}_ps"),
            options: options.iter().map(option).collect(),
            ..Default::default()
        }
    }

    fn definition(automatic_macros: bool, shared: &[(&str, RenderMethodSharedStages)]) -> RenderMethodDefinition {
        RenderMethodDefinition {
            name: "shader".to_owned(),
            path: "shaders\\shader".to_owned(),
            dialect: RenderMethodDialect::Reach,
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
        let rules = RenderMethodSharedStages {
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
                RenderMethodSharedStages {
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
        let rules = RenderMethodSharedStages {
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
}
