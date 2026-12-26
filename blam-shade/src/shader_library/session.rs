//! A job's side of the library: the files it read, each once, and what it
//! translates where the library has no answer.

use std::collections::{HashMap, HashSet};
use std::hash::Hash;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use super::{
    ComputeProgram, ComputeShader, ConstantFamily, ContentHash, ContentHasher, DEFINITION_FIELD, FileList, FileSeen, Gen3Dialect, PassRequest, PassResult, PassScope,
    ShaderFault, ShaderFaultKind, ShaderFile, ShaderLibrary, ShaderSources, SourceError, SourceText, TechniquesResult,
    TranslatedPass, lock, source_patches,
};
use crate::hlsl::atomics;
use crate::hlsl::emit::{self, LinkStage, ScreenCoordinates, Stage, TranslateOptions};
use crate::hlsl::parse::{Program, parse};
use crate::hlsl::pre::{DefinesRead, Lines, Preprocessor, Token};
use crate::interface::{MAX_SAMPLERS, WgpuInterface};
use crate::link_dx9::{Dx9LinkRules, link_dx9};
use crate::shader_compiler::material_shader_halo4::{EmbeddedFiles, H4_DEFINES, effect_stage, technique_names, technique_recipe};
use crate::shader_compiler::shader_compile_gen3::{Method, compute_recipe, engine_recipe, method_recipe};
use crate::shader_compiler::shader_define_gen3::CompiledDefinition;
use crate::shader_compiler::shader_include_gen3::include_tag;
use crate::shader_library::engine_shaders::RASTERIZER_GLOBALS;
use crate::shader_compiler::{Entry, PassRecipe, StageEntry, StageRecipe, StageText, global_shaders_halo4};
use crate::stage::{ShaderStage, StageSource};
use crate::translate::Dx9Pixel;
use crate::translate::translate_halo1::translate_halo1;
use crate::translate::translate_halo2::{Halo2Variant, translate_halo2_with};

#[cfg(feature = "test-support")]
static FILE_CHECKS: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "test-support")]
static LIST_HITS: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "test-support")]
static WORK: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

#[cfg(feature = "test-support")]
struct Timer(usize, std::time::Instant);

#[cfg(feature = "test-support")]
impl Timer {
    fn start(at: usize) -> Self {
        Self(at * 2, std::time::Instant::now())
    }
}

#[cfg(feature = "test-support")]
impl Drop for Timer {
    fn drop(&mut self) {
        WORK[self.0].fetch_add(1, Ordering::Relaxed);
        WORK[self.0 + 1].fetch_add(self.1.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

/// Process totals: job-local dependency checks and reused lists, followed
/// by Gen3+ preprocessing, emission and reflection calls and elapsed ns.
#[cfg(feature = "test-support")]
pub fn shader_work() -> (usize, usize, [u64; 6]) {
    (FILE_CHECKS.load(Ordering::Relaxed), LIST_HITS.load(Ordering::Relaxed), WORK.each_ref().map(|v| v.load(Ordering::Relaxed)))
}

/// How many parsed programs a job keeps. The passes of one material are asked
/// for together, and a template's vertex programs come round again material
/// after material: a window of this size catches the repeats without holding
/// every program of a level.
const PROGRAMS_KEPT: usize = 96;

/// How many stages a job keeps before they are linked: another vertex shares
/// its pixel stage, and passes with defines no text reads share both.
const STAGES_KEPT: usize = 256;

/// Recent requests need no validation against the shared library. Keep
/// this working set bounded even if a long-running job visits many variants.
const REQUESTS_KEPT: usize = 2048;
const AUXILIARY_KEPT: usize = 512;

/// Where a Halo CE effect is that is named without its folder.
const HALO1_EFFECTS: &str = "shaders\\fx\\";

/// Makes the [`ShaderStage`] of a text; `true`: a fragment stage.
type StageMaker<'a> = dyn Fn(Arc<str>, bool) -> Arc<ShaderStage> + 'a;
type Reflection = Result<Arc<WgpuInterface>, Arc<ShaderFault>>;
type ComputeResult = Result<Arc<ComputeProgram>, Arc<ShaderFault>>;

/// A job's view of the library. Clones share what they read and what they were
/// answered. Drop it with the job: a file is read once in its life.
#[derive(Clone)]
pub struct ShaderSession(Arc<Asked>);

struct Asked {
    library: ShaderLibrary,
    job: Job,
    passes: Window<PassRequest, PassResult>,
    reflections: Window<PassRequest, Reflection>,
    techniques: Window<String, TechniquesResult>,
    compute: Window<ComputeShader, ComputeResult>,
}

impl ShaderSession {
    pub(super) fn new(library: ShaderLibrary, sources: Arc<dyn ShaderSources>) -> Self {
        Self(Arc::new(Asked {
            library,
            job: Job::new(sources),
            passes: Window::new(REQUESTS_KEPT),
            reflections: Window::new(REQUESTS_KEPT),
            techniques: Window::new(AUXILIARY_KEPT),
            compute: Window::new(AUXILIARY_KEPT),
        }))
    }

    /// A compute shader of the engine. The games have a handful of a few lines
    /// each, so a job translates them itself and nothing is kept on disk.
    pub fn compute(&self, shader: &ComputeShader) -> Result<Arc<ComputeProgram>, Arc<ShaderFault>> {
        let Asked { job, compute, .. } = &*self.0;
        compute.get(shader, || job.compute(shader))
    }

    pub fn pass(&self, request: &PassRequest) -> PassResult {
        let Asked { library, job, passes, .. } = &*self.0;
        passes.get(request, || library.pass(request, job))
    }

    /// The same work on `threads` workers for a list known before; the results
    /// are in the order of the list. Nothing depends on the number of workers.
    pub fn passes(&self, requests: &[PassRequest], threads: usize) -> Vec<PassResult> {
        let workers = threads.min(requests.len());
        if workers <= 1 {
            return requests.iter().map(|request| self.pass(request)).collect();
        }
        let next = AtomicUsize::new(0);
        let answers: Vec<OnceLock<PassResult>> = (0..requests.len()).map(|_| OnceLock::new()).collect();
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    loop {
                        let index = next.fetch_add(1, Ordering::Relaxed);
                        let Some(request) = requests.get(index) else { break };
                        answers[index].get_or_init(|| self.pass(request));
                    }
                });
            }
        });
        answers.into_iter().map(|answer| answer.into_inner().expect("worker answered request")).collect()
    }

    /// The techniques a Halo 4 shader has, in its source's order, by the name
    /// [`PassRequest::Technique`] takes: from memory or from the disk where
    /// they are known, without a parse.
    pub fn techniques(&self, shader: &str) -> Result<Arc<[Box<str>]>, Arc<ShaderFault>> {
        let Asked { library, job, techniques, .. } = &*self.0;
        techniques.get(&shader.to_owned(), || library.techniques(shader, job).1)
    }

    /// Members and textures of a pass, for who needs a list of its values and
    /// not its text. A pass of too many samplers has them too.
    pub fn reflect(&self, request: &PassRequest) -> Result<Arc<WgpuInterface>, Arc<ShaderFault>> {
        let Asked { job, passes, reflections, .. } = &*self.0;
        let answer = match passes.ready(request) {
            Some(answer) => answer,
            None => match request {
                PassRequest::Method { .. } | PassRequest::Technique { .. } | PassRequest::Engine { .. } => {
                    return reflections.get(request, || job.reflect(request));
                }
                // The assembly readers determine the register and texture
                // layout together with the translated instructions.
                PassRequest::Halo1 { .. } | PassRequest::Halo2 { .. } => self.pass(request),
            },
        };
        match answer {
            Ok(pass) => Ok(Arc::clone(&pass.interface)),
            Err(fault) => match &fault.why {
                ShaderFaultKind::TooManySamplers { interface } => Ok(Arc::clone(interface)),
                ShaderFaultKind::MissingFile(_) | ShaderFaultKind::Translate(_) | ShaderFaultKind::Link(_) | ShaderFaultKind::NoSuchEntry => Err(fault),
            },
        }
    }
}

/// Values by key, each made once however many threads ask for it.
struct Slots<K, V>(Mutex<HashMap<K, Arc<OnceLock<V>>>>);

impl<K, V> Default for Slots<K, V> {
    fn default() -> Self {
        Self(Mutex::new(HashMap::new()))
    }
}

impl<K: Clone + Eq + Hash, V: Clone> Slots<K, V> {
    /// The table is not locked while a value is made.
    fn get(&self, key: &K, make: impl FnOnce() -> V) -> V {
        let slot = {
            let mut slots = lock(&self.0);
            match slots.get(key) {
                Some(slot) => Arc::clone(slot),
                None => Arc::clone(slots.entry(key.clone()).or_default()),
            }
        };
        slot.get_or_init(make).clone()
    }
}

/// A window of recent values. Running work may temporarily exceed the limit.
struct Window<K, V> {
    most: usize,
    slots: Mutex<Recent<K, V>>,
}

struct Recent<K, V> {
    /// Counts every use, so no two were last used at one time.
    clock: u64,
    slots: HashMap<K, (u64, Arc<OnceLock<V>>)>,
}

impl<K: Clone + Eq + Hash, V: Clone> Window<K, V> {
    fn new(most: usize) -> Self {
        Self { most, slots: Mutex::new(Recent { clock: 0, slots: HashMap::new() }) }
    }

    fn ready(&self, key: &K) -> Option<V> {
        let mut recent = lock(&self.slots);
        recent.clock += 1;
        let now = recent.clock;
        let (used, slot) = recent.slots.get_mut(key)?;
        *used = now;
        slot.get().cloned()
    }

    fn get(&self, key: &K, make: impl FnOnce() -> V) -> V {
        let slot = {
            let mut recent = lock(&self.slots);
            recent.clock += 1;
            let now = recent.clock;
            if let Some((used, slot)) = recent.slots.get_mut(key) {
                *used = now;
                Arc::clone(slot)
            } else {
                while recent.slots.len() >= self.most {
                    let oldest = recent.slots.iter()
                        .filter(|(_, (_, slot))| Arc::strong_count(slot) == 1)
                        .min_by_key(|(_, (used, _))| *used)
                        .map(|(key, _)| key.clone());
                    let Some(oldest) = oldest else { break };
                    recent.slots.remove(&oldest);
                }
                let slot = Arc::new(OnceLock::new());
                recent.slots.insert(key.clone(), (now, Arc::clone(&slot)));
                slot
            }
        };
        slot.get_or_init(make).clone()
    }
}

/// A file as this job found it.
#[derive(Clone)]
struct Read {
    /// What an answer's list of files holds of it. `None`: there is no such
    /// file.
    hash: Option<ContentHash>,
    text: Result<Arc<SourceText>, SourceError>,
}

impl Read {
    fn of(found: Result<Arc<SourceText>, SourceError>) -> Self {
        match found {
            Ok(source) => Self { hash: Some(source.hash), text: Ok(source) },
            Err(SourceError::Missing) => Self { hash: None, text: Err(SourceError::Missing) },
            // Not the same as a file that is not there, and not the same as
            // one that cannot be read for another reason.
            Err(SourceError::Unreadable(why)) => {
                Self { hash: Some(ContentHash::of(format!("unreadable: {why}").as_bytes())), text: Err(SourceError::Unreadable(why)) }
            }
        }
    }
}

/// What a parse is a function of, beside the files it reads.
#[derive(Clone, PartialEq, Eq, Hash)]
struct ProgramKey {
    dialect: Gen3Dialect,
    text: StageText,
    defines: Vec<(String, String)>,
}

/// A program and the files it was made from.
struct Parsed {
    /// In the order they were first read; also of a program that failed.
    files: Arc<[ShaderFile]>,
    /// The hash of what the parser saw. Two sets of defines that differ only in
    /// what comes to the same text have the same stages.
    tokens: ContentHash,
    program: Result<Program, ShaderFaultKind>,
}

type ParseRun = (DefinesRead, Weak<Parsed>);
type CheckedLists = HashMap<usize, (Weak<[FileSeen]>, bool)>;

/// The files of one job and the work done on them.
pub(super) struct Job {
    /// Passes from one template often reference the same immutable list.
    /// The weak reference prevents address reuse while a result is cached.
    checked: Mutex<CheckedLists>,
    sources: Arc<dyn ShaderSources>,
    files: Slots<ShaderFile, Read>,
    /// The files cut into lines, by content.
    lines: Window<ContentHash, Arc<Lines>>,
    definitions: Window<ContentHash, Result<Arc<CompiledDefinition>, Arc<str>>>,
    programs: Window<ProgramKey, Arc<Parsed>>,
    /// The programs in the window by their text, each with what it asked its
    /// defines: it is the program of every other set that answers the same.
    runs: Mutex<HashMap<(Gen3Dialect, StageText), Vec<ParseRun>>>,
    /// Every list of files an answer of this job has, once: the passes of one
    /// template are all made from the same.
    lists: Mutex<HashSet<FileList>>,
    /// Stages by tokens, entry and options.
    stages: Window<(ContentHash, bool), Result<Arc<LinkStage>, Arc<str>>>,
}

impl Job {
    fn new(sources: Arc<dyn ShaderSources>) -> Self {
        Self {
            checked: Mutex::default(),
            sources,
            files: Slots::default(),
            lines: Window::new(AUXILIARY_KEPT),
            definitions: Window::new(AUXILIARY_KEPT),
            programs: Window::new(PROGRAMS_KEPT),
            runs: Mutex::default(),
            lists: Mutex::default(),
            stages: Window::new(STAGES_KEPT),
        }
    }

    fn read(&self, file: &ShaderFile) -> Read {
        self.files.get(file, || Read::of(self.sources.file(file)))
    }

    /// Reads `file` for an answer: it is in the answer's list, there or not.
    fn open(&self, file: &ShaderFile, seen: &mut Vec<ShaderFile>) -> Result<Arc<SourceText>, ShaderFaultKind> {
        see(seen, file);
        self.read(file).text.map_err(|error| match error {
            SourceError::Missing => ShaderFaultKind::MissingFile(file.clone()),
            SourceError::Unreadable(why) => ShaderFaultKind::Translate(why.to_string()),
        })
    }

    /// Whether every file holds now what it held for an answer. It stops at the
    /// first that does not: a list is in the order the files were first read,
    /// so a new translation reads that file and those before it as well, and a
    /// job never reads a file for an answer it does not take.
    pub(super) fn unchanged(&self, files: &FileList) -> bool {
        if files.len() < 2 {
            return self.check(files);
        }
        let key = files.as_ptr() as usize;
        if let Some((_, valid)) = lock(&self.checked).get(&key) {
            #[cfg(feature = "test-support")]
            LIST_HITS.fetch_add(1, Ordering::Relaxed);
            return *valid;
        }
        // Source reads may enter the host. Hold no cache lock across them.
        let valid = self.check(files);
        let mut checked = lock(&self.checked);
        if checked.len() >= AUXILIARY_KEPT {
            checked.retain(|_, (list, _)| list.strong_count() != 0);
            if checked.len() >= AUXILIARY_KEPT {
                checked.clear();
            }
        }
        checked.insert(key, (Arc::downgrade(files), valid));
        valid
    }

    fn check(&self, files: &FileList) -> bool {
        files.iter().all(|seen| {
            #[cfg(feature = "test-support")]
            FILE_CHECKS.fetch_add(1, Ordering::Relaxed);
            self.read(&seen.file).hash == seen.hash
        })
    }

    /// An unreadable (including cancelled) or unsaved source must not
    /// produce a persistent record. Missing files can be dependencies.
    pub(super) fn may_persist(&self, files: &FileList) -> bool {
        files.iter().all(|seen| {
            !matches!(self.read(&seen.file).text, Err(SourceError::Unreadable(_))) && self.sources.may_persist(&seen.file)
        })
    }

    /// The list of an answer made from `seen`.
    fn list(&self, seen: Vec<ShaderFile>) -> FileList {
        let list: FileList = seen.into_iter().map(|file| FileSeen { hash: self.read(&file).hash, file }).collect();
        let mut lists = lock(&self.lists);
        if let Some(known) = lists.get(&list) {
            return Arc::clone(known);
        }
        if lists.len() >= AUXILIARY_KEPT {
            lists.retain(|known| Arc::strong_count(known) > 1);
            if lists.len() >= AUXILIARY_KEPT {
                lists.clear();
            }
        }
        lists.insert(Arc::clone(&list));
        list
    }

    /// `request`'s pass from its files.
    pub(super) fn translate(&self, request: &PassRequest, stage: &StageMaker<'_>) -> (FileList, PassResult) {
        let mut seen = Vec::new();
        let answer = self.made(request, stage, &mut seen);
        let answer = answer.map(Arc::new).map_err(|why| Arc::new(ShaderFault { what: request.name(), why }));
        (self.list(seen), answer)
    }

    /// The names of the techniques of the effect in `shader`.
    pub(super) fn technique_names(&self, shader: &str) -> (FileList, TechniquesResult) {
        let effect = effect_stage(shader, StageEntry::Function(String::new()), &[]);
        let parsed = self.program(Gen3Dialect::Halo4, &effect);
        let names = match &parsed.program {
            Ok(program) => Ok(technique_names(program)),
            Err(why) => Err(Arc::new(ShaderFault { what: shader.to_owned(), why: why.clone() })),
        };
        (self.list(parsed.files.to_vec()), names)
    }

    fn made(&self, request: &PassRequest, stage: &StageMaker<'_>, seen: &mut Vec<ShaderFile>) -> Result<TranslatedPass, ShaderFaultKind> {
        match request {
            PassRequest::Halo1 { vertex, file, entry, .. } => {
                let path = if file.contains(['\\', '/']) { file.clone() } else { format!("{HALO1_EFFECTS}{file}") };
                self.classic(request.scope(), &vertex.link_rules(), stage, seen, |reader| {
                    let vertex = vertex.text(reader).map_err(inner)?;
                    let source = reader.open(&ShaderFile::Kit(path.clone()))?;
                    let pixel = translate_halo1(&path, &source.text, entry, request.alpha_reference(), reader).map_err(inner)?;
                    Ok((vertex, pixel))
                })
            }
            PassRequest::Halo2 { vertex, file, cases, alpha_test, og_xbox_mip_slots, depth_target } => {
                self.classic(request.scope(), &vertex.link_rules(), stage, seen, |reader| {
                    let vertex = vertex.text(reader).map_err(inner)?;
                    let source = reader.open(file)?;
                    let variant = Halo2Variant { og_xbox_mip_slots: *og_xbox_mip_slots, depth_target: *depth_target };
                    let pixel = translate_halo2_with(&source.text, cases, *alpha_test, variant).map_err(inner)?;
                    Ok((vertex, pixel))
                })
            }
            PassRequest::Method { .. } | PassRequest::Technique { .. } | PassRequest::Engine { .. } => {
                let (recipe, shared_samplers) = self.recipe(request, seen)?;
                self.compiled(&recipe, request.scope(), shared_samplers, stage, seen)
            }
        }
    }

    fn recipe<'a>(
        &self,
        request: &'a PassRequest,
        seen: &mut Vec<ShaderFile>,
    ) -> Result<(PassRecipe, Option<&'a [u8]>), ShaderFaultKind> {
        let recipe = match request {
            PassRequest::Method { dialect, definition, options, entry, vertex, own_albedo, lod_bias, shared_samplers } => {
                let file = ShaderFile::Tag { group: *b"rmdf", name: definition.clone(), field: DEFINITION_FIELD };
                let text = self.open(&file, seen)?;
                let compiled = self.definition(&text)?;
                let method = Method {
                    dialect: *dialect,
                    family: definition.rsplit('\\').next().unwrap_or(definition),
                    options,
                    entry,
                    vertex: *vertex,
                    own_albedo: *own_albedo,
                    lod_bias: *lod_bias,
                };
                (method_recipe(&compiled, &method)?, shared_samplers.as_deref())
            }
            PassRequest::Technique { shader, technique, vertex, vertex_from, lod_bias, shared_samplers } => {
                (technique_recipe(shader, technique, *vertex, vertex_from.as_deref(), *lod_bias), shared_samplers.as_deref())
            }
            PassRequest::Engine { shader, case } => {
                if usize::from(*case) >= shader.row().cases.len() {
                    return Err(ShaderFaultKind::NoSuchEntry);
                }
                let recipe = match shader.row().dialect {
                    Gen3Dialect::Halo3 | Gen3Dialect::Reach => engine_recipe(*shader, *case),
                    Gen3Dialect::Halo4 => {
                        let path = self.explicit_path(shader.row().explicit, shader.row().file, seen)?;
                        global_shaders_halo4::engine_recipe(*shader, *case, &path)
                    }
                };
                (recipe, None)
            }
            PassRequest::Halo1 { .. } | PassRequest::Halo2 { .. } => return Err(ShaderFaultKind::NoSuchEntry),
        };
        Ok(recipe)
    }

    /// The material shader of an explicit shader of Halo 4: the game's own
    /// place for it (Ares `rasterizer_global_shaders.cpp` loads the explicit
    /// shaders from `rasterizer_globals`), else `file`.
    fn explicit_path(&self, field: Option<&'static str>, file: &str, seen: &mut Vec<ShaderFile>) -> Result<String, ShaderFaultKind> {
        let Some(field) = field else { return Ok(include_tag(Gen3Dialect::Halo4, file)) };
        let named = ShaderFile::Tag { group: *b"rasg", name: RASTERIZER_GLOBALS.to_owned(), field };
        let text = self.open(&named, seen)?;
        let path = text.text.trim();
        if path.is_empty() {
            return Err(ShaderFaultKind::MissingFile(named));
        }
        Ok(path.to_owned())
    }

    fn reflect(&self, request: &PassRequest) -> Reflection {
        let mut seen = Vec::new();
        let scope = request.scope();
        let result = (|| {
            let (recipe, samplers) = self.recipe(request, &mut seen)?;
            let vertex = self.stage(&recipe, Stage::Vertex, scope, &mut seen, true)?.ok_or(ShaderFaultKind::NoSuchEntry)?;
            let pixel = self.stage(&recipe, Stage::Pixel, scope, &mut seen, true)?;
            vertex.link_interface(pixel.as_deref(), samplers).map_err(ShaderFaultKind::Link)
        })();
        result.map(Arc::new).map_err(|why| Arc::new(ShaderFault { what: request.name(), why }))
    }

    fn definition(&self, source: &SourceText) -> Result<Arc<CompiledDefinition>, ShaderFaultKind> {
        let compiled = self.definitions.get(&source.hash, || CompiledDefinition::of_text(&source.text).map(Arc::new).map_err(Arc::from));
        compiled.map_err(|why| ShaderFaultKind::Translate(why.to_string()))
    }

    /// Both stages of a pass written in HLSL, linked.
    fn compiled(
        &self,
        recipe: &PassRecipe,
        scope: PassScope,
        shared_samplers: Option<&[u8]>,
        stage: &StageMaker<'_>,
        seen: &mut Vec<ShaderFile>,
    ) -> Result<TranslatedPass, ShaderFaultKind> {
        let vertex = self.stage(recipe, Stage::Vertex, scope, seen, false)?.ok_or(ShaderFaultKind::NoSuchEntry)?;
        let pixel = self.stage(recipe, Stage::Pixel, scope, seen, false)?;
        let linked = vertex.link(pixel.as_deref(), shared_samplers).map_err(ShaderFaultKind::Link)?;
        let interface = Arc::new(linked.interface);
        if interface.samplers.len() > MAX_SAMPLERS as usize {
            return Err(ShaderFaultKind::TooManySamplers { interface });
        }
        let mut unknown: Vec<Box<str>> = Vec::new();
        for name in vertex.unknown.iter().chain(pixel.iter().flat_map(|pixel| &pixel.unknown)) {
            if !unknown.iter().any(|known| **known == **name) {
                unknown.push(name.as_str().into());
            }
        }
        Ok(TranslatedPass {
            vertex: stage(linked.vertex, false),
            fragment: linked.pixel.map(|text| stage(text, true)),
            interface,
            family: family(recipe.dialect),
            scope,
            unknown: unknown.into(),
            registers: Box::default(),
            samplers: Box::default(),
        })
    }

    fn compute(&self, shader: &ComputeShader) -> ComputeResult {
        let made = || -> Result<_, ShaderFaultKind> {
            let mut seen = Vec::new();
            let path = match shader.dialect {
                Gen3Dialect::Halo3 | Gen3Dialect::Reach => String::new(),
                Gen3Dialect::Halo4 => self.explicit_path(shader.explicit, shader.file, &mut seen)?,
            };
            let stage = self.stage(&compute_recipe(shader, &path), Stage::Compute, PassScope::Screen, &mut seen, false)?;
            let linked = stage.ok_or(ShaderFaultKind::NoSuchEntry)?.link(None, None).map_err(ShaderFaultKind::Link)?;
            let source = match atomics::finished(&linked.vertex).map_err(ShaderFaultKind::Translate)? {
                Some(wgsl) => StageSource::Wgsl(wgsl.into()),
                None => StageSource::Compute(linked.vertex),
            };
            Ok(Arc::new(ComputeProgram {
                stage: ShaderStage::new(shader.file, source, "main"),
                interface: Arc::new(linked.interface),
            }))
        };
        made().map_err(|why| Arc::new(ShaderFault { what: format!("{} {}", shader.file, shader.entry), why }))
    }

    /// One stage of `recipe`; `None`: the pass has no such stage.
    fn stage(
        &self,
        recipe: &PassRecipe,
        stage: Stage,
        scope: PassScope,
        seen: &mut Vec<ShaderFile>,
        reflect: bool,
    ) -> Result<Option<Arc<LinkStage>>, ShaderFaultKind> {
        let of_pixel = stage == Stage::Pixel;
        let own = if of_pixel { &recipe.pixel } else { &recipe.vertex };
        let parsed = self.program(recipe.dialect, own);
        for file in &*parsed.files {
            see(seen, file);
        }
        let program = parsed.program.as_ref().map_err(Clone::clone)?;
        let (function, arguments) = match own.entry.find(program) {
            Entry::Function(function, arguments) => (function, arguments),
            Entry::NoStage => return Ok(None),
            Entry::Missing => {
                return Err(match &own.entry {
                    // The family says it has the entry, so its source is wrong.
                    StageEntry::Function(name) => ShaderFaultKind::Translate(format!("no function {name}")),
                    StageEntry::Vertex { .. } | StageEntry::Pixel { .. } | StageEntry::Compute { .. } => ShaderFaultKind::NoSuchEntry,
                });
            }
        };
        // What only the other stage looks at is not in this one's key.
        let screen = match recipe.screen {
            ScreenCoordinates::SourceRows if of_pixel => ScreenCoordinates::Native,
            ScreenCoordinates::FlippedHalfResolution { .. }
            | ScreenCoordinates::FlippedScreen { .. }
            | ScreenCoordinates::FlippedImage { .. }
            | ScreenCoordinates::FlippedAtan2Y
                if !of_pixel => ScreenCoordinates::Native,
            screen => screen,
        };
        let options = TranslateOptions {
            arguments,
            integer_inputs: own.integer_inputs,
            instance_vertices: own.instance_vertices,
            lod_bias: recipe.lod_bias && of_pixel,
            constants: family(recipe.dialect),
            scope,
            screen,
            turned_dfdy: recipe.turned_dfdy && of_pixel,
            loaded: if of_pixel { recipe.loaded } else { &[] },
        };
        let mut key = ContentHasher::default();
        key.write(&parsed.tokens.0);
        key.write(format!("{function} {stage:?} {options:?}").as_bytes());
        let key = key.finish();
        // A successful full translation already has this layout. A failed
        // translation can still reflect, so only share the success.
        if reflect && let Some(Ok(translated)) = self.stages.ready(&(key, false)) {
            return Ok(Some(translated));
        }
        let translated = self.stages.get(&(key, reflect), || {
            let build = if reflect { emit::reflect } else { emit::translate };
            #[cfg(feature = "test-support")]
            let _time = Timer::start(if reflect { 2 } else { 1 });
            build(program, function, stage, &options).map(|stage| Arc::new(LinkStage::from(stage))).map_err(Arc::from)
        });
        translated.map(Some).map_err(|why| ShaderFaultKind::Translate(why.to_string()))
    }

    fn program(&self, dialect: Gen3Dialect, stage: &StageRecipe) -> Arc<Parsed> {
        let key = ProgramKey { dialect, text: stage.text.clone(), defines: stage.defines.clone() };
        self.programs.get(&key, || {
            let text = (dialect, key.text.clone());
            let defines: Vec<(&str, &str)> = key.defines.iter().map(|(name, value)| (name.as_str(), value.as_str())).collect();
            let known = lock(&self.runs).get(&text).and_then(|runs| {
                runs.iter().filter(|(asked, _)| asked.agrees(&defines)).find_map(|(_, parsed)| parsed.upgrade())
            });
            if let Some(known) = known {
                return known;
            }
            let mut files = Vec::new();
            let mut asked = DefinesRead::default();
            #[cfg(feature = "test-support")]
            let _time = Timer::start(0);
            let tokens = self.tokens(&key, &defines, &mut files, &mut asked);
            #[cfg(feature = "test-support")]
            drop(_time);
            let mut hash = ContentHasher::default();
            for token in tokens.iter().flatten() {
                hash.write(&[token.kind as u8]);
                hash.write(token.text.as_bytes());
            }
            let parsed = Arc::new(Parsed {
                files: files.into(),
                tokens: hash.finish(),
                program: tokens.and_then(|tokens| parse(&tokens).map_err(ShaderFaultKind::Translate)),
            });
            let mut runs = lock(&self.runs);
            if runs.len() >= PROGRAMS_KEPT * 2 {
                runs.retain(|_, runs| {
                    runs.retain(|(_, parsed)| parsed.strong_count() > 0);
                    !runs.is_empty()
                });
            }
            let runs = runs.entry(text).or_default();
            runs.retain(|(_, parsed)| parsed.strong_count() > 0);
            runs.push((asked, Arc::downgrade(&parsed)));
            parsed
        })
    }

    /// `key`'s text preprocessed; `asked`: which of its defines that read.
    fn tokens(
        &self,
        key: &ProgramKey,
        defines: &[(&str, &str)],
        seen: &mut Vec<ShaderFile>,
        asked: &mut DefinesRead,
    ) -> Result<Vec<Token>, ShaderFaultKind> {
        let inside = |shader: &str, file: &str| ShaderFile::Embedded { shader: shader.to_owned(), file: file.to_owned() };
        let (main, effect) = match &key.text {
            StageText::Include(file) => (Arc::new(Lines::of(&format!("#include \"{file}\"\n"))), None),
            StageText::Own(text) => {
                let hash = ContentHash::of(text.as_bytes());
                (self.lines.get(&hash, || Arc::new(Lines::of(text))), None)
            }
            StageText::Effect(shader) => {
                let list = self.open(&inside(shader, ""), seen)?;
                let files = EmbeddedFiles::of_list(&list.text).ok_or_else(|| ShaderFaultKind::MissingFile(inside(shader, "")))?;
                let main = self.open(&inside(shader, files.main()), seen)?;
                // Ordinary techniques all use the base defines and already
                // share the parsed effect. Extra engine-case defines can
                // require another preprocess of the same main source.
                let lines = if defines.len() > H4_DEFINES.len() {
                    self.lines(&main)
                } else {
                    Arc::new(Lines::of(&main.text))
                };
                (lines, Some((shader, files)))
            }
        };
        // The preprocessor only hears that there is no such include.
        let mut fault = None;
        let mut include = |name: &str, includer: &str| -> Option<(Arc<str>, Arc<Lines>)> {
            let (path, file) = match &effect {
                None => {
                    if let Some(text) = source_patches::whole_file(key.dialect, name, includer) {
                        return Some((name.into(), self.lines(&SourceText::of(text))));
                    }
                    let tag = include_tag(key.dialect, name);
                    (Arc::<str>::from(tag.as_str()), ShaderFile::Include(tag))
                }
                Some((shader, files)) => match files.resolve(name, includer) {
                    Some(path) => (Arc::clone(path), inside(shader, path)),
                    None => {
                        fault = Some(ShaderFaultKind::MissingFile(inside(shader, name)));
                        return None;
                    }
                },
            };
            match self.open(&file, seen) {
                Ok(source) => Some((path, self.lines(&source))),
                Err(why) => {
                    fault = Some(why);
                    None
                }
            }
        };
        let (tokens, read) = Preprocessor::new(defines, &mut include).run_noting_lines(&main);
        *asked = read;
        tokens.map_err(|why| fault.unwrap_or(ShaderFaultKind::Translate(why)))
    }

    fn lines(&self, source: &SourceText) -> Arc<Lines> {
        self.lines.get(&source.hash, || Arc::new(Lines::of(&source.text)))
    }

    /// A pass of Halo CE or Halo 2: `texts` gives the vertex stage and the pixel
    /// stage before they are linked, and reads what it needs through a
    /// [`Reader`].
    fn classic(
        &self,
        scope: PassScope,
        rules: &Dx9LinkRules,
        stage: &StageMaker<'_>,
        seen: &mut Vec<ShaderFile>,
        texts: impl FnOnce(&Reader<'_>) -> Result<(String, Dx9Pixel), ShaderFaultKind>,
    ) -> Result<TranslatedPass, ShaderFaultKind> {
        let reader = Reader { job: self, seen: Mutex::default() };
        let texts = texts(&reader);
        for file in &*lock(&reader.seen) {
            see(seen, file);
        }
        let (vertex, pixel) = texts?;
        let linked = link_dx9(&vertex, &pixel, rules).map_err(ShaderFaultKind::Link)?;
        Ok(TranslatedPass {
            vertex: stage(linked.vertex, false),
            fragment: linked.pixel.map(|text| stage(text, true)),
            interface: Arc::new(linked.interface),
            family: ConstantFamily::Dx9,
            scope,
            unknown: Box::default(),
            registers: pixel.registers,
            samplers: pixel.samplers,
        })
    }
}

/// `file` in an answer's list, once.
fn see(seen: &mut Vec<ShaderFile>, file: &ShaderFile) {
    if !seen.contains(file) {
        seen.push(file.clone());
    }
}

fn family(dialect: Gen3Dialect) -> ConstantFamily {
    match dialect {
        Gen3Dialect::Halo3 => ConstantFamily::Halo3,
        Gen3Dialect::Reach => ConstantFamily::Reach,
        Gen3Dialect::Halo4 => ConstantFamily::Halo4,
    }
}

/// A fault of one of a pass's files as the pass's own: it names the file.
fn inner(fault: ShaderFault) -> ShaderFaultKind {
    match fault.why {
        ShaderFaultKind::Translate(why) => ShaderFaultKind::Translate(format!("{}: {why}", fault.what)),
        why @ (ShaderFaultKind::MissingFile(_) | ShaderFaultKind::Link(_) | ShaderFaultKind::NoSuchEntry | ShaderFaultKind::TooManySamplers { .. }) => why,
    }
}

/// The job's files for a translator that opens its includes itself.
struct Reader<'a> {
    job: &'a Job,
    seen: Mutex<Vec<ShaderFile>>,
}

impl Reader<'_> {
    fn open(&self, file: &ShaderFile) -> Result<Arc<SourceText>, ShaderFaultKind> {
        self.job.open(file, &mut lock(&self.seen))
    }
}

impl ShaderSources for Reader<'_> {
    fn file(&self, file: &ShaderFile) -> Result<Arc<SourceText>, SourceError> {
        see(&mut lock(&self.seen), file);
        self.job.read(file).text
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct NoFiles;

    impl ShaderSources for NoFiles {
        fn file(&self, _: &ShaderFile) -> Result<Arc<SourceText>, SourceError> {
            Err(SourceError::Missing)
        }
    }

    #[test]
    fn dependency_results_belong_to_the_exact_list_and_job() {
        let job = Job::new(Arc::new(NoFiles));
        let list: FileList = ["one", "two"].map(|name| FileSeen { file: ShaderFile::Kit(name.into()), hash: None }).into();
        assert!(job.unchanged(&list));
        assert!(job.unchanged(&list));
        assert_eq!(lock(&job.checked).len(), 1);
        let mut changed = list.to_vec();
        changed[1].hash = Some(ContentHash::of(b"other"));
        let changed: FileList = changed.into();
        assert!(!job.unchanged(&changed));
        assert!(!job.unchanged(&changed));
        assert_eq!(lock(&job.checked).len(), 2);
        let fresh = Job::new(Arc::new(NoFiles));
        assert!(lock(&fresh.checked).is_empty());
        assert!(fresh.unchanged(&list));
    }

    #[test]
    fn the_request_window_evicts_the_least_recent_answer() {
        let window = Window::new(2);
        assert_eq!(window.get(&"first", || 1), 1);
        assert_eq!(window.get(&"second", || 2), 2);
        assert_eq!(window.ready(&"first"), Some(1));
        assert_eq!(window.get(&"third", || 3), 3);
        assert_eq!(window.ready(&"second"), None);
        assert_eq!(window.get(&"first", || panic!("the recent answer stays")), 1);
    }

    #[test]
    fn a_program_is_reused_only_if_the_defines_it_consulted_agree() {
        let job = Job::new(Arc::new(NoFiles));
        let recipe = |used: &str, ignored: &str, extra| StageRecipe {
            text: StageText::Own("#if FEATURE == 1\nfloat value;\n#endif\n#ifdef EXTRA\nfloat extra;\n#endif\n"),
            defines: [Some(("FEATURE", used)), Some(("IGNORED", ignored)), extra].into_iter().flatten()
                .map(|(name, value)| (name.to_owned(), value.to_owned())).collect(),
            entry: StageEntry::Function(String::new()),
            integer_inputs: &[],
            instance_vertices: None,
        };
        let first = job.program(Gen3Dialect::Reach, &recipe("1", "41", None));
        let same = job.program(Gen3Dialect::Reach, &recipe("1", "42", None));
        let other = job.program(Gen3Dialect::Reach, &recipe("0", "42", None));
        let now_defined = job.program(Gen3Dialect::Reach, &recipe("1", "42", Some(("EXTRA", "1"))));
        assert!(first.program.is_ok());
        assert!(Arc::ptr_eq(&first, &same));
        assert_ne!(first.tokens, other.tokens);
        assert_ne!(first.tokens, now_defined.tokens);
    }

    #[test]
    fn different_halo4_defines_reuse_the_effects_lexed_source() {
        struct Effect;

        impl ShaderSources for Effect {
            fn file(&self, file: &ShaderFile) -> Result<Arc<SourceText>, SourceError> {
                match file {
                    ShaderFile::Embedded { file, .. } if file.is_empty() => Ok(Arc::new(SourceText::of("test.fx"))),
                    ShaderFile::Embedded { file, .. } if file == "test.fx" => {
                        Ok(Arc::new(SourceText::of("#if FEATURE\nfloat a;\n#else\nfloat b;\n#endif\n")))
                    }
                    _ => Err(SourceError::Missing),
                }
            }
        }

        let job = Job::new(Arc::new(Effect));
        let recipe = |value: &str| effect_stage("test", StageEntry::Function(String::new()), &[("FEATURE".into(), value.into())]);
        let a = job.program(Gen3Dialect::Halo4, &recipe("1"));
        let b = job.program(Gen3Dialect::Halo4, &recipe("0"));
        assert!(a.program.is_ok() && b.program.is_ok());
        assert_ne!(a.tokens, b.tokens);
        assert_eq!(a.files, b.files);
        assert_eq!(lock(&job.lines.slots).slots.len(), 1);
    }
}
