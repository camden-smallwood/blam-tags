//! A level's material passes translated ahead, on several threads, into the
//! load's memo (LOAD-PERF F). No Ares counterpart: the games compile their
//! shaders offline.
//!
//! A level load translates its materials one after another on one thread.
//! Each stage is a pure function of its program and options
//! ([`Gen3Compiler::compile_with`] keeps it in the load's memo by exactly
//! those), so translating the stages a builder is about to ask for on other
//! threads first changes nothing it gets: the builder's own ask then finds
//! the stage in the memo, and a stage the prewarm guessed wrong is
//! translated by the builder as before. Outside a load's memo there is
//! nowhere to keep the results, and nothing runs.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::shader_compile_gen3::Gen3Compiler;
use super::shader_sources::ShaderSources;
use crate::hlsl::emit::Backend;
use crate::hlsl::program_memo::{PrewarmTranslations, current, install};
use blam_tags::render_method::RenderMethodDefinition;

/// One pass a builder will ask for: its definition, options and entry, the
/// vertex type its vertex stage is compiled for, and whether it compiles its
/// own albedo, translated for `backend` with its sampler states.
#[derive(Clone)]
pub struct PrewarmPass {
    pub definition: Arc<RenderMethodDefinition>,
    pub options: Vec<usize>,
    pub entry: String,
    pub vertex_type: usize,
    pub own_albedo: bool,
    pub backend: Backend,
    /// Texture name → sampler state id ([`crate::hlsl::emit::TranslateOptions::sampler_states`]).
    pub states: Vec<(String, u32)>,
}

/// The most threads a prewarm takes: the host's UI and the pipeline workers
/// keep the rest.
const MOST_THREADS: usize = 6;

/// Translate `passes` (both stages each) on up to [`MOST_THREADS`] threads
/// into the installed memo, each thread reading through its own compiler
/// from `compiler`. The batch shares results for identical stage keys.
/// Returns how many requested passes succeeded, including duplicates;
/// nothing runs without a memo installed or with fewer than two passes.
pub fn prewarm_passes<S: ShaderSources>(compiler: impl Fn() -> Gen3Compiler<S> + Sync, passes: &[PrewarmPass]) -> usize {
    let Some(memo) = current() else { return 0 };
    if passes.len() < 2 {
        return 0;
    }
    let threads = std::thread::available_parallelism().map_or(2, |n| n.get().saturating_sub(2)).clamp(1, MOST_THREADS).min(passes.len());
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let batch = Arc::new(PrewarmTranslations::default());
    let compiler = &compiler;
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let memo = memo.clone();
            let batch = Arc::clone(&batch);
            let (next, done) = (&next, &done);
            scope.spawn(move || {
                install(Some(memo), || {
                    let mut sources = compiler();
                    sources.use_prewarm(batch);
                    loop {
                        let at = next.fetch_add(1, Ordering::Relaxed);
                        let Some(pass) = passes.get(at) else { break };
                        let states: Vec<(&str, u32)> = pass.states.iter().map(|(name, id)| (name.as_str(), *id)).collect();
                        let translated = sources.translate_entry_for(pass.backend, &states, &pass.definition, &pass.options, &pass.entry, pass.vertex_type, pass.own_albedo);
                        if translated.is_ok() {
                            done.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                });
            });
        }
    });
    done.into_inner()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hlsl::emit::Translated;
    use crate::hlsl::program_memo::with_load_memo;
    use blam_tags::render_method::dialect::RenderMethodDialect;
    use blam_tags::render_method::{
        RenderMethodDefinitionCategory, RenderMethodDefinitionCategoryOption, RenderMethodSharedStages,
    };
    use std::path::PathBuf;

    struct TestSources(Option<PathBuf>);

    impl ShaderSources for TestSources {
        fn hlsl_include(&self, path: &str) -> Option<Vec<u8>> {
            (path == "shaders\\prewarm_probe").then(|| br"
                #ifdef VERTEX_SHADER
                float4 default_vs(float4 p : POSITION) : SV_Position { return p; }
                #else
                Texture2D a;
                Texture2D b;
                SamplerState s;
                float regular_tint() { return 1.0; }
                float dark_tint() { return 0.5; }
                float4 default_ps(float2 uv : TEXCOORD0) : SV_Target {
                    return (a.Sample(s, uv) + b.Sample(s, uv)) * calc_tint_ps();
                }
                #endif
            ".to_vec())
        }

        fn render_method_definition(&self, _: &str) -> Option<RenderMethodDefinition> {
            None
        }

        fn material_shader_files(&self, _: &str) -> Result<Vec<(String, Vec<u8>)>, String> {
            Err("not a Halo 4 source".into())
        }

        fn loose_root(&self) -> Option<PathBuf> {
            self.0.clone()
        }
    }

    fn translate(
        compiler: &mut Gen3Compiler<TestSources>,
        pass: &PrewarmPass,
    ) -> Result<(Translated, Translated), String> {
        let states: Vec<_> = pass.states.iter().map(|(name, id)| (name.as_str(), *id)).collect();
        compiler.translate_entry_for(pass.backend, &states, &pass.definition, &pass.options, &pass.entry, pass.vertex_type, pass.own_albedo)
    }

    #[test]
    fn prewarm_shares_exact_stages_and_preserves_source_and_errors() {
        let dialect = RenderMethodDialect::Reach;
        let definition = Arc::new(RenderMethodDefinition {
            dialect,
            source_file: "prewarm_probe.fx".into(),
            automatic_macros: true,
            categories: vec![RenderMethodDefinitionCategory {
                category_name: "tint".into(),
                pixel_function: "calc_tint_ps".into(),
                options: [("regular", "regular_tint"), ("dark", "dark_tint")].into_iter()
                    .map(|(name, function)| RenderMethodDefinitionCategoryOption {
                        option_name: name.into(),
                        pixel_function: function.into(),
                        ..Default::default()
                    })
                    .collect(),
                ..Default::default()
            }],
            shared: [("default".into(), RenderMethodSharedStages::default())].into(),
            ..Default::default()
        });
        let base = PrewarmPass {
            definition,
            options: vec![0],
            entry: "default".into(),
            vertex_type: 0,
            own_albedo: false,
            backend: Backend::Wgpu450,
            states: vec![("a".into(), 0), ("b".into(), 0)],
        };
        let tint = PrewarmPass { options: vec![1], ..base.clone() };
        let rigid = PrewarmPass { vertex_type: 1, ..tint.clone() };
        let separate = PrewarmPass { states: vec![("a".into(), 0), ("b".into(), 1)], ..base.clone() };
        let missing = PrewarmPass { entry: "missing".into(), ..base.clone() };
        let passes = [base.clone(), tint, rigid, separate, missing.clone(), base, missing];
        let mut plain = Gen3Compiler::new(TestSources(None), dialect);
        let plain: Vec<_> = passes.iter().map(|pass| translate(&mut plain, pass)).collect();
        let (base_vs, base_ps) = plain[0].as_ref().unwrap();
        let (tint_vs, tint_ps) = plain[1].as_ref().unwrap();
        assert_eq!(base_vs.source, tint_vs.source);
        assert_ne!(base_ps.source, tint_ps.source);
        assert_eq!(tint_ps.source, plain[2].as_ref().unwrap().1.source);
        assert_eq!(base_ps.interface.as_ref().unwrap().samplers.len(), 1);
        assert_eq!(plain[3].as_ref().unwrap().1.interface.as_ref().unwrap().samplers.len(), 2);
        assert_eq!(plain[4].as_ref().unwrap_err(), "no entry point missing_vs");

        let root = std::env::temp_dir().join(format!("blam-shade-prewarm-probe-{}", std::process::id()));
        let compiler = || Gen3Compiler::new(TestSources(Some(root.clone())), dialect);
        let (_, stats) = with_load_memo(|| {
            assert_eq!(prewarm_passes(compiler, &passes), 5);
            let warmed = current().unwrap().stats();
            // Two shared vertex-type keys, two tint pixel keys, two keys
            // for the separated samplers, and the failed vertex key.
            assert_eq!((warmed.translation_misses, warmed.translation_hits), (7, 5));

            let mut builder = compiler();
            for (pass, expected) in passes.iter().zip(plain) {
                let actual = translate(&mut builder, pass);
                match expected {
                    Ok((vertex, pixel)) => {
                        let (actual_vertex, actual_pixel) = actual.unwrap();
                        assert_eq!(actual_vertex.source, vertex.source);
                        assert_eq!(actual_pixel.source, pixel.source);
                    }
                    Err(error) => assert_eq!(actual.unwrap_err(), error),
                }
            }
        });
        assert_eq!((stats.translation_misses, stats.translation_hits), (7, 17));
    }
}
