//! Compiled shader modules by [`ShaderId`], shared by all pipeline workers of
//! a device: many pipelines have a stage in common, and each compiles its text
//! once.
//!
//! The text was hashed when the stage was made. It is neither hashed nor
//! copied again here.

use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Mutex, MutexGuard, PoisonError};

use blam_shade::hlsl::emit::SHADED_DEPTH;
use blam_shade::stage::{ShaderId, ShaderStage, StageSource};

use crate::rasterizer::rasterizer::Gpu;
use crate::rasterizer::rasterizer_errors::{CreateError, create};

/// Modules kept at most, and bytes of text they came from. A pipeline that
/// is made keeps nothing of its modules, so what is let go of costs a second
/// compile at worst.
const MAX_MODULES: usize = 512;
const MAX_TEXT: usize = 32 * 1024 * 1024;

/// A stage as it is compiled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ModuleKey {
    stage: ShaderId,
    shaded_depth: bool,
}

impl ModuleKey {
    /// `shaded_depth`: the fragment stage writes back its rasterized depth.
    /// Only a text that knows the switch has a second form.
    pub(crate) fn new(stage: &ShaderStage, shaded_depth: bool) -> Self {
        let knows = |source: &StageSource| match source {
            StageSource::Glsl { source, fragment: true } => source.contains(SHADED_DEPTH),
            StageSource::Glsl { .. } | StageSource::Compute(_) | StageSource::Wgsl(_) => false,
        };
        Self { stage: stage.id(), shaded_depth: shaded_depth && knows(stage.source()) }
    }
}

/// `stage`'s module, with all of wgpu's checks in it: the counters in its
/// loops keep a shader of the tags from hanging the GPU, and without them
/// Metal's compiler gets the light arrays of Halo 4's shaders wrong.
fn module(gpu: &Gpu, stage: &ShaderStage, key: ModuleKey) -> wgpu::ShaderModule {
    let defines: &[(&str, &str)] = if key.shaded_depth { &[(SHADED_DEPTH, "1")] } else { &[] };
    let source = match stage.source() {
        StageSource::Wgsl(text) => wgpu::ShaderSource::Wgsl((&**text).into()),
        StageSource::Glsl { source, fragment } => wgpu::ShaderSource::Glsl {
            shader: (&**source).into(),
            stage: if *fragment { wgpu::naga::ShaderStage::Fragment } else { wgpu::naga::ShaderStage::Vertex },
            defines,
        },
        StageSource::Compute(source) => {
            wgpu::ShaderSource::Glsl { shader: (&**source).into(), stage: wgpu::naga::ShaderStage::Compute, defines }
        }
    };
    gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(stage.label()), source })
}

/// [`module`] for a worker: what wgpu refuses, and a panic of a translator,
/// come back as the error.
pub(crate) fn compile(gpu: &Gpu, stage: &ShaderStage, key: ModuleKey) -> Result<wgpu::ShaderModule, CreateError> {
    catch_unwind(AssertUnwindSafe(|| create(gpu, || module(gpu, stage, key))))
        .unwrap_or_else(|_| Err(CreateError::Invalid(format!("{}: the shader's translation panicked", stage.label()))))
}

enum Slot<M> {
    /// A worker compiles it.
    Busy,
    /// `text`: bytes of it. `used`: when it was last handed out.
    Done { made: Result<M, CreateError>, text: usize, used: u64 },
}

/// What [`ShaderModules::begin`] finds.
pub(crate) enum Begin<M> {
    Done(Result<M, CreateError>),
    /// The caller compiles it, and tells [`ShaderModules::finish`].
    Mine,
    /// Another worker compiles it.
    Busy,
}

struct Slots<M> {
    by_key: HashMap<ModuleKey, Slot<M>>,
    /// Bytes of text of those that are done.
    text: usize,
    uses: u64,
}

/// Compiled modules, the least recently used out first. What wgpu refused is
/// kept as well: equal text is refused again.
pub(crate) struct ShaderModules<M = wgpu::ShaderModule> {
    slots: Mutex<Slots<M>>,
}

impl<M> Default for ShaderModules<M> {
    fn default() -> Self {
        Self { slots: Mutex::new(Slots { by_key: HashMap::new(), text: 0, uses: 0 }) }
    }
}

impl<M: Clone> ShaderModules<M> {
    fn slots(&self) -> MutexGuard<'_, Slots<M>> {
        self.slots.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The module of `key`, or whose turn it is to compile it. Never waits.
    pub(crate) fn begin(&self, key: ModuleKey) -> Begin<M> {
        let mut slots = self.slots();
        slots.uses += 1;
        let now = slots.uses;
        match slots.by_key.get_mut(&key) {
            Some(Slot::Done { made, used, .. }) => {
                *used = now;
                Begin::Done(made.clone())
            }
            Some(Slot::Busy) => Begin::Busy,
            None => {
                slots.by_key.insert(key, Slot::Busy);
                Begin::Mine
            }
        }
    }

    /// Whether another worker compiles it now.
    pub(crate) fn is_busy(&self, key: ModuleKey) -> bool {
        matches!(self.slots().by_key.get(&key), Some(Slot::Busy))
    }

    /// Forget completed modules independently of the pipelines made from
    /// them. Keep work in progress so no second worker starts the same job.
    pub(crate) fn take_ready(&self) -> Vec<M> {
        let mut slots = self.slots();
        let Slots { by_key, text, .. } = &mut *slots;
        by_key.extract_if(|_, slot| matches!(slot, Slot::Done { made: Ok(_), .. }))
            .filter_map(|(_, slot)| {
                let Slot::Done { text: size, made, .. } = slot else { return None };
                *text -= size;
                made.ok()
            }).collect()
    }

    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn stats(&self) -> (usize, usize) {
        let slots = self.slots();
        (slots.by_key.len(), slots.text)
    }

    /// The caller of a [`Begin::Mine`] is through. A module that found no
    /// memory is forgotten, so the next one who needs it tries again.
    pub(crate) fn finish(&self, key: ModuleKey, text: usize, made: &Result<M, CreateError>) {
        // Letting a module go calls into wgpu: after the lock.
        let mut gone = Vec::new();
        let mut slots = self.slots();
        slots.by_key.remove(&key);
        if !matches!(made, Err(CreateError::OutOfMemory)) && text <= MAX_TEXT {
            while slots.by_key.len() >= MAX_MODULES || slots.text + text > MAX_TEXT {
                let Some(oldest) = slots.oldest() else { break };
                if let Some(Slot::Done { made, text, .. }) = slots.by_key.remove(&oldest) {
                    slots.text -= text;
                    gone.push(made);
                }
            }
            slots.uses += 1;
            slots.text += text;
            let used = slots.uses;
            slots.by_key.insert(key, Slot::Done { made: made.clone(), text, used });
        }
        drop(slots);
        drop(gone);
    }
}

impl<M> Slots<M> {
    fn oldest(&self) -> Option<ModuleKey> {
        self.by_key
            .iter()
            .filter_map(|(key, slot)| match slot {
                Slot::Done { used, .. } => Some((*used, *key)),
                Slot::Busy => None,
            })
            .min_by_key(|(used, _)| *used)
            .map(|(_, key)| key)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(id: u64) -> ModuleKey {
        ModuleKey { stage: ShaderId(id), shaded_depth: false }
    }

    fn compiled(modules: &ShaderModules<u32>, id: u64, text: usize, made: &Result<u32, CreateError>) {
        assert!(matches!(modules.begin(key(id)), Begin::Mine));
        modules.finish(key(id), text, made);
    }

    /// One worker compiles a stage. Another that needs it meanwhile is told so
    /// instead of compiling it too, and later both have the one module.
    #[test]
    fn retiring_modules_keeps_busy_slots_and_refusals() {
        let modules = ShaderModules::default();
        compiled(&modules, 1, 25, &Ok(10));
        compiled(&modules, 2, 39, &Err(CreateError::Invalid("invalid".into())));
        assert!(matches!(modules.begin(key(3)), Begin::Mine));
        assert_eq!(modules.take_ready(), [10]);
        assert_eq!(modules.stats(), (2, 39));
        assert!(matches!(modules.begin(key(1)), Begin::Mine));
        assert!(matches!(modules.begin(key(2)), Begin::Done(Err(_))));
        assert!(modules.is_busy(key(3)));
    }

    #[test]
    fn a_stage_is_compiled_once() {
        let modules = ShaderModules::<u32>::default();
        assert!(matches!(modules.begin(key(1)), Begin::Mine));
        assert!(matches!(modules.begin(key(1)), Begin::Busy));
        assert!(modules.is_busy(key(1)) && !modules.is_busy(key(2)));
        modules.finish(key(1), 10, &Ok(7));
        assert!(matches!(modules.begin(key(1)), Begin::Done(Ok(7))));
        assert!(!modules.is_busy(key(1)));
    }

    /// What wgpu refused stays refused; what found no memory is tried again.
    #[test]
    fn only_a_lack_of_memory_is_tried_again() {
        let modules = ShaderModules::default();
        compiled(&modules, 1, 10, &Err(CreateError::Invalid("no".to_owned())));
        assert!(matches!(modules.begin(key(1)), Begin::Done(Err(CreateError::Invalid(_)))));
        compiled(&modules, 2, 10, &Err(CreateError::OutOfMemory));
        compiled(&modules, 2, 10, &Ok(2));
        assert!(matches!(modules.begin(key(2)), Begin::Done(Ok(2))));
    }

    /// Too many modules, or too much text: the one longest unused goes, and
    /// never one that is being compiled.
    #[test]
    fn the_longest_unused_module_goes_first() {
        let modules = ShaderModules::default();
        assert!(matches!(modules.begin(key(0)), Begin::Mine));
        for id in 1..MAX_MODULES as u64 {
            compiled(&modules, id, 1, &Ok(id as u32));
        }
        assert!(matches!(modules.begin(key(1)), Begin::Done(Ok(1))), "used again");
        compiled(&modules, 9_000, 1, &Ok(0));
        assert!(modules.is_busy(key(0)));
        assert!(matches!(modules.begin(key(1)), Begin::Done(_)));
        assert!(matches!(modules.begin(key(2)), Begin::Mine), "2 went");

        let modules = ShaderModules::default();
        compiled(&modules, 1, MAX_TEXT / 2, &Ok(1));
        compiled(&modules, 2, MAX_TEXT / 2, &Ok(2));
        compiled(&modules, 3, 1, &Ok(3));
        assert!(matches!(modules.begin(key(2)), Begin::Done(_)) && matches!(modules.begin(key(3)), Begin::Done(_)));
        assert!(matches!(modules.begin(key(1)), Begin::Mine), "1 went");
        compiled(&modules, 4, MAX_TEXT + 1, &Ok(4));
        assert!(matches!(modules.begin(key(4)), Begin::Mine), "more text than all may have: not kept");
        assert!(matches!(modules.begin(key(2)), Begin::Done(_)), "and nothing went for it");
    }

    /// Only a fragment stage that knows the switch has a second form.
    #[test]
    fn a_stage_without_the_switch_is_one_module() {
        let glsl = |source: &str, fragment| ShaderStage::new("test", StageSource::Glsl { source: source.into(), fragment }, "main");
        let knows = format!("#ifdef {SHADED_DEPTH}\n#endif\nvoid main() {{}}");
        let forms = |stage: &ShaderStage| ModuleKey::new(stage, false) != ModuleKey::new(stage, true);
        assert!(forms(&glsl(&knows, true)));
        assert!(!forms(&glsl(&knows, false)));
        assert!(!forms(&glsl("void main() {}", true)));
        assert!(!forms(&ShaderStage::wgsl("test", "@fragment fn fs() {}", "fs")));
    }

    /// A refused text comes back as its error, on the thread that asked.
    #[test]
    fn a_broken_stage_is_an_error_and_no_panic() {
        let Some(gpu) = crate::harness::device::gpu_for("a_broken_stage_is_an_error_and_no_panic") else { return };
        let stage = |text: &str| ShaderStage::wgsl("test", text, "vs");
        let compile = |stage: &ShaderStage| compile(gpu, stage, ModuleKey::new(stage, false));
        assert!(matches!(compile(&stage("@vertex fn vs( {")), Err(CreateError::Invalid(_))));
        assert!(compile(&stage("@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }")).is_ok());
    }
}
