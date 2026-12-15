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
use crate::hlsl::program_memo::{current, install};
use blam_tags::render_method::definition_gen3::Gen3Definition;

/// One pass a builder will ask for: its definition, options and entry, the
/// vertex type its vertex stage is compiled for, and whether it compiles its
/// own albedo, translated for `backend` with its sampler states.
#[derive(Clone)]
pub struct PrewarmPass {
    pub definition: Arc<Gen3Definition>,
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
/// from `compiler`. Returns how many passes translated; nothing runs, and 0
/// comes back, without a memo installed or with fewer than two passes.
pub fn prewarm_passes<S: ShaderSources>(compiler: impl Fn() -> Gen3Compiler<S> + Sync, passes: &[PrewarmPass]) -> usize {
    let Some(memo) = current() else { return 0 };
    if passes.len() < 2 {
        return 0;
    }
    let threads = std::thread::available_parallelism().map_or(2, |n| n.get().saturating_sub(2)).clamp(1, MOST_THREADS).min(passes.len());
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let compiler = &compiler;
    std::thread::scope(|scope| {
        for _ in 0..threads {
            let memo = memo.clone();
            let (next, done) = (&next, &done);
            scope.spawn(move || {
                install(Some(memo), || {
                    let mut sources = compiler();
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
