//! A kit's render method sources and their includes (Ares
//! `rasterizer/rasterizer_shader_include.h`): where an `#include` is read
//! from, the fixes a few includes take, and each stage's program
//! preprocessed, parsed and translated, kept for the load (the program
//! memo) and between runs (the translation cache).

use std::collections::HashMap;
use std::sync::Arc;

use crate::hlsl::emit::{Stage, TranslateOptions, Translated, reflect, translate};
use crate::hlsl::parse::{Program, parse};
use crate::hlsl::pre::{Lines, Preprocessor};
use crate::hlsl::program_memo::{PrewarmTranslations, memo_translation};
use crate::shader_compiler::shader_sources::ShaderSources;
use blam_tags::render_method::dialect::RenderMethodDialect;

/// The tag behind an `#include`. Halo 3 keeps every source in one folder:
/// `global.fx` is `shaders\global_fx`. Reach's `c_tag_d3dx_include`
/// (tool `sub_141219410`) keeps the folder and cuts the last extension:
/// `templated\albedo.fx` is `shaders\templated\albedo`.
pub fn include_tag(dialect: RenderMethodDialect, name: &str) -> String {
    match dialect {
        RenderMethodDialect::Halo3 => {
            let file = name.rsplit(['/', '\\']).next().unwrap_or(name);
            format!("shaders\\{}", file.replace('.', "_"))
        }
        RenderMethodDialect::Reach => {
            let path = name.replace('/', "\\");
            let stem = without_extension(&path);
            format!("shaders\\{stem}")
        }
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

/// Headers a kit's sources include that the kit has no tag of their own for,
/// with what the game's compiled shaders show they held. Reach's
/// `decorators.hlsl` includes `decorators\decorators.h`, which the include
/// rule above cuts to `decorators\decorators`, the decorator source itself;
/// the header only sets the alpha test, and Reach's compiled decorator
/// shaders clip at 0.5.
const HEADER_SHIMS: [(RenderMethodDialect, &str, &str); 1] = [(
    RenderMethodDialect::Reach,
    "decorators\\decorators.h",
    "#define k_decorator_alpha_test_threshold 0.5f\n",
)];

/// Text a kit's include holds that names the game's own projection, and what
/// the preview's projection puts in its place: `(dialect, include, game's
/// text, preview's text)`.
///
/// Halo 3 MCC's `common.fx` turns the scene depth back into view distance
/// for the soft fade (`apply_soft_fade_on`, `use_soft_z`) with the game's
/// planes written in (`z_to_w_coeffs`: near 1/128, far 10240, reversed).
/// The level's free camera draws reversed depth with no far plane, `near /
/// distance` (Baboon's `reversed_infinite_projection` at `FREE_CAMERA_NEAR`):
/// its own near and a far past any distance make `z_to_w` exact for the
/// depth the level binds as `depth_map` ([`SOFT_FADE_DEPTH`]). Cleared depth
/// (0) reads as past everything, as the game's cleared 0 reads as its far
/// plane.
pub const INCLUDE_PATCHES: [(RenderMethodDialect, &str, &str, &str); 2] = [
    (RenderMethodDialect::Halo3, "common.fx", "zf = 0.007812500f", "zf = 0.0100000f"),
    (RenderMethodDialect::Halo3, "common.fx", "zn = 10240.00000f", "zn = 1.0e30f"),
];

/// The texture the soft fade reads the scene depth from (`common.fx`'s
/// `PARAM_SAMPLER_2D(depth_map)`, as the translation names it).
pub const SOFT_FADE_DEPTH: &str = "UserParameterTexture_depth_map";

/// `text` with every [`INCLUDE_PATCHES`] entry for `name` applied.
pub fn patch_include(dialect: RenderMethodDialect, name: &str, text: &str) -> String {
    INCLUDE_PATCHES
        .iter()
        .filter(|(patched, include, _, _)| *patched == dialect && include.eq_ignore_ascii_case(name))
        .fold(text.to_owned(), |text, (_, _, from, to)| text.replace(from, to))
}

/// A kit's sources, each include read once.
pub struct ShaderIncludes<S> {
    /// What the includes are read through.
    sources: S,
    dialect: RenderMethodDialect,
    /// Each `hlsl_include` read, split into lines once for every compile.
    files: HashMap<String, Option<Arc<Lines>>>,
    prewarm: Option<Arc<PrewarmTranslations>>,
}

impl<S: ShaderSources> ShaderIncludes<S> {
    pub fn new(sources: S, dialect: RenderMethodDialect) -> Self {
        Self { sources, dialect, files: HashMap::new(), prewarm: None }
    }

    pub(super) fn use_prewarm(&mut self, batch: Arc<PrewarmTranslations>) {
        self.prewarm = Some(batch);
    }

    /// What the includes are read through.
    pub fn sources(&self) -> &S {
        &self.sources
    }

    pub fn dialect(&self) -> RenderMethodDialect {
        self.dialect
    }

    fn file(&mut self, name: &str) -> Option<Arc<Lines>> {
        let (sources, dialect) = (&self.sources, self.dialect);
        self.files
            .entry(name.to_owned())
            .or_insert_with(|| {
                let shim = HEADER_SHIMS.iter().find(|(shimmed, header, _)| {
                    *shimmed == dialect && header.eq_ignore_ascii_case(&name.replace('/', "\\"))
                });
                if let Some((_, _, text)) = shim {
                    return Some(Arc::new(Lines::of(text)));
                }
                let data = sources.hlsl_include(&include_tag(dialect, name))?;
                let text = String::from_utf8_lossy(&data);
                Some(Arc::new(Lines::of(&patch_include(
                    dialect,
                    name,
                    text.trim_end_matches('\0'),
                ))))
            })
            .clone()
    }

    /// `main` under `defines` and its includes, translated at `entry` as
    /// `stage` with `target`'s backend and sampler states; with
    /// `reflecting`, reflected ([`reflect`]) rather than translated.
    // A compile is all of these: the target, the program, the entry and stage, and the kind.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_for(
        &mut self,
        reflecting: bool,
        target: TranslateOptions<'_>,
        defines: &[(String, String)],
        main: &str,
        entry: &str,
        stage: Stage,
    ) -> Result<Translated, String> {
        let options = TranslateOptions { backend: target.backend, sampler_states: target.sampler_states, integer_inputs: target.integer_inputs, lod_bias: target.lod_bias, ..TranslateOptions::default() };
        // A stage is a pure function of its program and these options: kept
        // for the load's other readers too (LOAD-PERF E: the material
        // resolve's reflection and the wgpu passes translate the same).
        let key = self.program_key(defines, main).map(|program| {
            let kind = if reflecting { "|reflection" } else { "" };
            let bias = if options.lod_bias { "|lod bias" } else { "" };
            format!("{program}|{entry}|{stage:?}|{:?}|{:?}|{:?}{kind}{bias}", options.backend, options.sampler_states, options.integer_inputs)
        });
        // Kept on disk between runs too (TAG-LOAD step 3).
        let kit = self.sources.loose_root();
        let disk_key = key.clone();
        let prewarm = self.prewarm.clone();
        let make = || {
            crate::translate::translation_cache::get_or_make(disk_key.as_deref(), kit.as_deref(), || {
                let program = self.program(defines, main)?;
                if reflecting { reflect(&program, entry, stage, &options) } else { translate(&program, entry, stage, &options) }
            })
        };
        if let Some(batch) = prewarm {
            batch.translation(key, make)
        } else {
            memo_translation(key, make)
        }
    }

    /// `main` preprocessed with `defines` and its includes, and parsed:
    /// once a load for every reader of the kit on the load's thread
    /// (LOAD-PERF C, [`memo_program`]), as the program is a pure function
    /// of the kit's includes, the dialect, `main` and `defines`.
    ///
    /// [`memo_program`]: crate::hlsl::program_memo::memo_program
    fn program(&mut self, defines: &[(String, String)], main: &str) -> Result<Arc<Program>, String> {
        use crate::hlsl::program_memo::memo_program;
        let key = self.program_key(defines, main);
        memo_program(key, || {
            let borrowed: Vec<_> = defines
                .iter()
                .map(|(name, value)| (name.as_str(), value.as_str()))
                .collect();
            let mut include = |name: &str, _: &str| self.file(name).map(|lines| (Arc::from(name), lines));
            let tokens = Preprocessor::new(&borrowed, &mut include).run(main)?;
            parse(&tokens)
        })
    }

    /// What [`Self::program`] keeps its program by: the kit, the dialect,
    /// `main` and `defines` (`None` for a source that is not a loose kit).
    pub fn program_key(&self, defines: &[(String, String)], main: &str) -> Option<String> {
        self.sources.loose_root().map(|root| format!("gen3|{}|{:?}|{main}|{defines:?}", root.display(), self.dialect))
    }
}
