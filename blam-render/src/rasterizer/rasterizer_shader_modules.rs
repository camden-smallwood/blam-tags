//! Validated shader modules shared by one device's pipeline workers.

use std::collections::{HashMap, VecDeque};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::mem::size_of;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use super::{Gpu, ShaderCode, make_glsl_module, make_source_module, shaded_depth_define, with_error_scope};
use crate::rasterizer::rasterizer::block_on;
use wgpu::naga::ShaderStage;

const MAX_MODULES: usize = 512;
const MAX_SOURCE_BYTES: usize = 32 * 1024 * 1024;

#[derive(Debug, PartialEq, Eq, Hash)]
enum Source {
    // WGSL module creation takes neither an entry point nor a shader stage.
    Wgsl(String),
    Glsl { text: String, stage: ShaderStage, defines: Vec<(String, String)> },
}

impl Source {
    fn glsl(text: String, stage: ShaderStage, mut defines: Vec<(String, String)>, shaded_depth: bool) -> Self {
        if let Some((key, value)) = shaded_depth_define(stage, shaded_depth) {
            defines.push((key.to_owned(), value.to_owned()));
        }
        Self::Glsl { text, stage, defines }
    }

    fn bytes(&self) -> usize {
        match self {
            Self::Wgsl(text) => text.capacity(),
            Self::Glsl { text, defines, .. } => {
                text.capacity() + defines.capacity() * size_of::<(String, String)>()
                    + defines.iter().map(|(key, value)| key.capacity() + value.capacity()).sum::<usize>()
            }
        }
    }

    fn compile(&self, gpu: &Gpu, label: &str) -> Compiled<Arc<wgpu::ShaderModule>> {
        // A failed create_shader_module can still return a handle. Only
        // publish it after checking all errors from this creation alone.
        let internal = gpu.device.push_error_scope(wgpu::ErrorFilter::Internal);
        let module = with_error_scope(gpu, || match self {
            Self::Wgsl(text) => make_source_module(gpu, label, wgpu::ShaderSource::Wgsl(text.as_str().into())),
            Self::Glsl { text, stage, defines } => make_glsl_module(gpu, label, text, *stage, defines, false),
        });
        let internal = block_on(internal.pop());
        let module = module.map_err(|error| Arc::<str>::from(error.to_string()))?;
        match internal {
            Some(error) => Err(Arc::from(error.to_string())),
            None => Ok(module),
        }
    }
}

#[derive(PartialEq, Eq)]
struct Key {
    hash: u64,
    source: Source,
}

impl Key {
    fn new(source: Source) -> Self {
        // Hash potentially large shader text before taking the shared lock.
        let mut hasher = DefaultHasher::new();
        source.hash(&mut hasher);
        Self { hash: hasher.finish(), source }
    }
}

impl Hash for Key {
    fn hash<H: Hasher>(&self, state: &mut H) {
        // Equality still compares the complete source and compilation inputs.
        self.hash.hash(state);
    }
}

type Compiled<M> = Result<M, Arc<str>>;
type Slot<M> = Arc<OnceLock<Compiled<M>>>;

struct Entries<M> {
    slots: HashMap<Arc<Key>, Slot<M>>,
    // Only successful creations are retained. Pending slots, at most one
    // per active worker, cannot be evicted while callers are waiting.
    ready: VecDeque<Arc<Key>>,
    source_bytes: usize,
}

pub(super) struct ShaderModules<M = Arc<wgpu::ShaderModule>> {
    entries: Mutex<Entries<M>>,
}

impl<M> Default for ShaderModules<M> {
    fn default() -> Self {
        Self { entries: Mutex::new(Entries { slots: HashMap::new(), ready: VecDeque::new(), source_bytes: 0 }) }
    }
}

impl ShaderModules {
    pub(super) fn make_module(&self, gpu: &Gpu, label: &str, code: ShaderCode, shaded_depth: bool) -> Result<Arc<wgpu::ShaderModule>, String> {
        let source = match code {
            // Foreign modules still go through pipeline validation, and
            // confer no successful shader-module validation on this cache.
            ShaderCode::Module(module) => return Ok(module),
            ShaderCode::Wgsl(text) => Source::Wgsl(text),
            ShaderCode::Glsl { source, stage, defines } => Source::glsl(source, stage, defines, shaded_depth),
        };
        self.get_or_compile(source, |source| source.compile(gpu, label)).map_err(|error| error.to_string())
    }
}

impl<M: Clone> ShaderModules<M> {
    fn get_or_compile(&self, source: Source, compile: impl FnOnce(&Source) -> Compiled<M>) -> Compiled<M> {
        let key = Key::new(source);
        let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(slot) = entries.slots.get(&key).cloned() {
            drop(entries);
            return slot.wait().clone();
        }
        let key = Arc::new(key);
        let slot = Arc::new(OnceLock::new());
        entries.slots.insert(key.clone(), slot.clone());
        drop(entries);

        // Wake the duplicate callers even on unwind, then let the original
        // panic escape the worker just as it does without this cache.
        let compiled = catch_unwind(AssertUnwindSafe(|| compile(&key.source)));
        let outcome = match &compiled {
            Ok(result) => result.clone(),
            Err(_) => Err(Arc::from("shader module creation panicked on another pipeline worker")),
        };
        let bytes = key.source.bytes();
        let mut evicted = Vec::new();
        let mut entries = self.entries.lock().unwrap_or_else(PoisonError::into_inner);
        if outcome.is_ok() && bytes <= MAX_SOURCE_BYTES {
            while entries.ready.len() >= MAX_MODULES || entries.source_bytes + bytes > MAX_SOURCE_BYTES {
                let oldest = entries.ready.pop_front().expect("the module cache needs room");
                entries.source_bytes -= oldest.source.bytes();
                evicted.extend(entries.slots.remove_entry(&oldest));
            }
            entries.source_bytes += bytes;
            entries.ready.push_back(key);
        } else {
            entries.slots.remove(&key);
        }
        assert!(slot.set(outcome).is_ok(), "the compiling worker owns this slot");
        drop(entries);
        // Releasing a shader handle can call into wgpu.
        drop(evicted);

        match compiled {
            Ok(result) => result,
            Err(panic) => resume_unwind(panic),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shader_keys_use_exact_compilation_inputs() {
        let glsl = |text: &str, stage, value: &str, shaded_depth| {
            Source::glsl(text.to_owned(), stage, vec![("DEFINE".to_owned(), value.to_owned())], shaded_depth)
        };
        let plain = glsl("source", ShaderStage::Fragment, "0", false);
        assert_eq!(plain, glsl("source", ShaderStage::Fragment, "0", false));
        assert_ne!(plain, glsl("source ", ShaderStage::Fragment, "0", false));
        assert_ne!(plain, glsl("source", ShaderStage::Vertex, "0", false));
        assert_ne!(plain, glsl("source", ShaderStage::Fragment, "1", false));
        assert_ne!(plain, glsl("source", ShaderStage::Fragment, "0", true));
        assert_ne!(plain, Source::Wgsl("source".to_owned()));
        assert_eq!(glsl("source", ShaderStage::Vertex, "0", false), glsl("source", ShaderStage::Vertex, "0", true));
    }

    #[test]
    fn duplicate_workers_share_a_compile_and_other_sources_can_compile() {
        let modules = ShaderModules::<u8>::default();
        let source = || Source::Wgsl("shared".to_owned());
        let (started, compiling) = std::sync::mpsc::channel();
        let (release, finish) = std::sync::mpsc::channel();
        std::thread::scope(|threads| {
            let first = threads.spawn(|| modules.get_or_compile(source(), move |_| {
                started.send(()).unwrap();
                finish.recv().unwrap();
                Ok(7)
            }));
            compiling.recv().unwrap();
            let duplicate = threads.spawn(|| modules.get_or_compile(source(), |_| panic!("duplicate compile")));
            let independent = modules.get_or_compile(Source::Wgsl("different".to_owned()), |_| Ok(8));
            release.send(()).unwrap();
            assert_eq!(independent, Ok(8));
            assert_eq!(first.join().unwrap(), Ok(7));
            assert_eq!(duplicate.join().unwrap(), Ok(7));
        });
    }

    #[test]
    fn unsuccessful_compiles_can_retry_and_old_successes_are_evicted() {
        let modules = ShaderModules::<usize>::default();
        let source = || Source::Wgsl("retry".to_owned());
        assert_eq!(modules.get_or_compile(source(), |_| Err(Arc::from("validation error"))), Err(Arc::from("validation error")));
        let panic = catch_unwind(AssertUnwindSafe(|| modules.get_or_compile(source(), |_| panic!("compile panic"))));
        assert!(panic.is_err());
        assert_eq!(modules.get_or_compile(source(), |_| Ok(0)), Ok(0));
        for id in 0..MAX_MODULES {
            assert_eq!(modules.get_or_compile(Source::Wgsl(id.to_string()), |_| Ok(id)), Ok(id));
        }
        assert_eq!(modules.get_or_compile(source(), |_| Ok(1)), Ok(1));
    }

    #[test]
    fn invalid_wgpu_shader_modules_are_reported_without_retaining_the_handle() {
        let Some(gpu) = crate::harness::device::gpu_for("shader module validation") else { return };
        let modules = ShaderModules::default();
        let valid = || ShaderCode::Wgsl("@compute @workgroup_size(1) fn main() {}".to_owned());
        let first = modules.make_module(gpu, "valid", valid(), false).unwrap();
        let second = modules.make_module(gpu, "same source", valid(), true).unwrap();
        assert!(Arc::ptr_eq(&first, &second));
        assert!(modules.make_module(gpu, "invalid", ShaderCode::Wgsl("not WGSL".to_owned()), false).is_err());
        assert_eq!(modules.entries.lock().unwrap().slots.len(), 1);
    }
}
