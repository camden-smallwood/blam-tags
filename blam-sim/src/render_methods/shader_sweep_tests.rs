//! Every shader of the editing kits through the
//! [library](blam_shade::shader_library): each pass translates and links, naga
//! takes both stages for every back end, and the blocks lie where the interface
//! says. It takes long, so it is run by hand, after a change to the translator.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use blam_shade::hlsl::emit::{KEPT_RETURN, Stage};
use blam_shade::hlsl::naga_check::{block_disagreement, naga_check, naga_check_stage};
use blam_shade::shader_compiler::shader_include_gen3::include_tag;
use blam_shade::shader_library::engine_shaders::{
    ComputeShader, REACH_CHEAP_PARTICLES_INITIALIZE, REACH_CHEAP_PARTICLES_SPAWN, REACH_CHEAP_PARTICLES_UPDATE, REACH_INITIALIZE_SPLASH_PARTICLES,
    REACH_UPDATE_SPLASH_PARTICLES, compute_hlsl,
};
use blam_shade::shader_library::{
    AlphaCompare, AlphaTest, EngineShaderId, Gen3Dialect, Halo1Vertex, Halo2Vertex, PassRequest, ShaderFaultKind, ShaderFile,
    ShaderLibrary, ShaderLibraryConfig, ShaderSession, ShaderSources, TranslatedPass, VertexType,
};
use blam_shade::stage::{ShaderId, ShaderStage};
use blam_shade::translate::vertex_stages::CLASSIFICATIONS;
use blam_tags::TagStruct;
use blam_tags::game::GameId;
use blam_tags::render_method::{RenderMethodDefinition, RenderMethodTemplate};

use super::TagShaderFiles;
use crate::tag_files::test_kits::{kit, kit_root, tags_under};
use crate::tag_files::{TagKit, Tags};

/// How many templates one job asks for, so that a family's passes are not all
/// in memory at once.
const TEMPLATES_AT_ONCE: usize = 16;

/// The member of Halo 4's lighting data by which it adds a light.
const LIGHT_COUNTER: &str = "light_component_count";

/// Reach's compute shaders. The kit has the text of five more that the PC does
/// not have: four are all inside `#ifdef durango`, and `lightning_generate` has
/// no compiled compute shader and names constants no file declares.
const REACH_COMPUTE: [ComputeShader; 12] = [
    REACH_INITIALIZE_SPLASH_PARTICLES,
    REACH_UPDATE_SPLASH_PARTICLES,
    REACH_CHEAP_PARTICLES_INITIALIZE,
    REACH_CHEAP_PARTICLES_SPAWN,
    REACH_CHEAP_PARTICLES_UPDATE,
    compute_hlsl(Gen3Dialect::Reach, "effects\\particle_spawn", VertexType::Particle),
    compute_hlsl(Gen3Dialect::Reach, "effects\\particle_update", VertexType::Particle),
    compute_hlsl(Gen3Dialect::Reach, "effects\\contrail_spawn", VertexType::Contrail),
    compute_hlsl(Gen3Dialect::Reach, "effects\\contrail_update", VertexType::Contrail),
    compute_hlsl(Gen3Dialect::Reach, "effects\\beam_update", VertexType::Beam),
    compute_hlsl(Gen3Dialect::Reach, "effects\\light_volume_update", VertexType::LightVolume),
    compute_hlsl(Gen3Dialect::Reach, "water\\water_ripple", VertexType::Ripple),
];

/// Halo 3's and ODST's compute shaders.
const HALO3_COMPUTE: [ComputeShader; 7] = [
    compute_hlsl(Gen3Dialect::Halo3, "particle_spawn", VertexType::Particle),
    compute_hlsl(Gen3Dialect::Halo3, "particle_update", VertexType::Particle),
    compute_hlsl(Gen3Dialect::Halo3, "contrail_spawn", VertexType::Contrail),
    compute_hlsl(Gen3Dialect::Halo3, "contrail_update", VertexType::Contrail),
    compute_hlsl(Gen3Dialect::Halo3, "beam_update", VertexType::Beam),
    compute_hlsl(Gen3Dialect::Halo3, "light_volume_update", VertexType::LightVolume),
    compute_hlsl(Gen3Dialect::Halo3, "water_ripple", VertexType::Ripple),
];

/// The folder a material shader's compute stage is asked for below.
const MATERIAL_SHADERS: &str = "shaders\\material_shaders\\";

/// The pass names of Halo 4's effects and moving faces that are no
/// [`VertexType`].
const NAMED_VERTICES: [&str; 5] = ["particle", "particle_model", "tracer", "light_volume", "skinned_blendshaped"];

const MATERIAL_VERTICES: [VertexType; 15] = [
    VertexType::World,
    VertexType::Rigid,
    VertexType::Skinned,
    VertexType::FlatWorld,
    VertexType::FlatRigid,
    VertexType::ChudSimple,
    VertexType::ChudFancy,
    VertexType::TinyPosition,
    VertexType::Decorator,
    VertexType::Screen,
    VertexType::PatchyFog,
    VertexType::Ripple,
    VertexType::InstanceImposter,
    VertexType::ObjectImposter,
    VertexType::Water,
];

/// One kit's shaders, and what became of them.
struct Sweep {
    library: ShaderLibrary,
    kit: TagKit,
    /// Passes with nothing wrong.
    good: usize,
    /// What is wrong, by its words without the numbers: how often, and the
    /// first example.
    faults: BTreeMap<String, Vec<String>>,
    stages: HashSet<ShaderId>,
    /// Stages with a loop whose test names no number. naga gives every loop a
    /// counter of its own, so such a stage is slower and not wrong.
    endless: usize,
    /// Functions with a sample after an early return that the translator had to
    /// leave as they stand ([`KEPT_RETURN`]) and why: in how many stages, and
    /// the first pass that has it.
    kept_returns: BTreeMap<String, (usize, String)>,
    /// Tags and files with no source to translate.
    without_source: usize,
    /// Compute stages that translate.
    compute: usize,
}

impl Sweep {
    fn new(library: &ShaderLibrary, kit: TagKit) -> Self {
        Self {
            library: library.clone(),
            kit,
            good: 0,
            faults: BTreeMap::new(),
            stages: HashSet::new(),
            endless: 0,
            kept_returns: BTreeMap::new(),
            without_source: 0,
            compute: 0,
        }
    }

    fn session(&self, tags: &Tags) -> ShaderSession {
        self.library.session(TagShaderFiles::new(tags))
    }

    fn refuse(&mut self, why: &str, what: &str) {
        let kind: String = why.lines().next().unwrap_or_default().chars().filter(|c| !c.is_ascii_digit()).take(120).collect();
        let found = self.faults.entry(kind).or_default();
        found.push(if found.is_empty() { format!("{what}: {}", why.chars().take(600).collect::<String>()) } else { what.to_owned() });
    }

    fn run(&mut self, session: &ShaderSession, requests: Vec<PassRequest>) {
        let answers = session.passes(&requests, workers());
        let mut passes: Vec<(String, Arc<TranslatedPass>)> = Vec::new();
        let mut again = Vec::new();
        for (request, answer) in requests.into_iter().zip(answers) {
            let fault = match answer {
                Ok(pass) => {
                    passes.push((format!("{request:?}"), pass));
                    continue;
                }
                Err(fault) => fault,
            };
            match (&fault.why, request) {
                // Not every technique draws on every kind of vertex.
                (ShaderFaultKind::NoSuchEntry, PassRequest::Technique { .. }) => {}
                // A material then says which textures share a sampler.
                (
                    ShaderFaultKind::TooManySamplers { interface },
                    PassRequest::Technique { shader, technique, vertex, vertex_from, lod_bias, shared_samplers: None },
                ) => {
                    let shared_samplers = Some(vec![0_u8; interface.textures.len()].into());
                    again.push(PassRequest::Technique { shader, technique, vertex, vertex_from, lod_bias, shared_samplers });
                }
                (
                    ShaderFaultKind::TooManySamplers { interface },
                    PassRequest::Method { dialect, definition, options, entry, vertex, own_albedo, lod_bias, shared_samplers: None },
                ) => {
                    let shared_samplers = Some(vec![0_u8; interface.textures.len()].into());
                    again.push(PassRequest::Method { dialect, definition, options, entry, vertex, own_albedo, lod_bias, shared_samplers });
                }
                // Some of Halo 2's files stop before their end.
                (ShaderFaultKind::Translate(why), PassRequest::Halo2 { .. }) if why.contains("is incomplete") => self.without_source += 1,
                (why, request) => {
                    let why = format!("{why:?}");
                    self.refuse(&why, &format!("{request:?}"));
                }
            }
        }
        self.check(&passes);
        if !again.is_empty() {
            self.run(session, again);
        }
    }

    /// A compute stage, asked for as the renderer asks for its own.
    fn compute(&mut self, session: &ShaderSession, shader: &ComputeShader) {
        let what = format!("{shader:?}");
        let program = match session.compute(shader) {
            Ok(program) => program,
            Err(fault) => {
                match &fault.why {
                    // Few techniques have a compute pass.
                    ShaderFaultKind::NoSuchEntry if shader.dialect == Gen3Dialect::Halo4 => {}
                    why => self.refuse(&format!("{why:?}"), &what),
                }
                return;
            }
        };
        self.compute += 1;
        self.stages.insert(program.stage.id());
        let text = program.stage.source().text();
        if loops_without_bound(text) > 0 {
            self.endless += 1;
        }
        let fault = match naga_check_stage(program.stage.source()) {
            Ok(_) if program.interface.written.is_empty() => Some("a compute stage that writes nothing".to_owned()),
            Ok(module) => block_disagreement(&module, &program.interface),
            Err(why) => Some(format!("Compute: {why}")),
        };
        match fault {
            Some(why) => self.refuse(&why, &what),
            None => self.good += 1,
        }
    }

    fn check(&mut self, passes: &[(String, Arc<TranslatedPass>)]) {
        let mut places: HashMap<ShaderId, usize> = HashMap::new();
        let mut stages: Vec<(&ShaderStage, Stage, &str)> = Vec::new();
        for (request, pass) in passes {
            for (stage, kind) in stages_of(pass) {
                places.entry(stage.id()).or_insert_with(|| {
                    stages.push((stage, kind, request.as_str()));
                    stages.len() - 1
                });
            }
        }
        let modules = in_parallel(&stages, |(stage, kind, _)| naga_check(stage.source().text(), *kind));
        for (stage, _, request) in &stages {
            if !self.stages.insert(stage.id()) {
                continue;
            }
            let text = stage.source().text();
            if loops_without_bound(text) > 0 {
                self.endless += 1;
            }
            for kept in kept_returns(text) {
                self.kept_returns.entry(kept.to_owned()).or_insert_with(|| (0, (*request).to_owned())).0 += 1;
            }
        }
        for (request, pass) in passes {
            let mut faults: Vec<String> = Vec::new();
            for (stage, kind) in stages_of(pass) {
                match &modules[places[&stage.id()]] {
                    Ok(module) => faults.extend(block_disagreement(module, &pass.interface)),
                    Err(why) => faults.push(format!("{kind:?}: {why}")),
                }
                if let Some(line) = written_by_light_counter(stage.source().text()) {
                    faults.push(format!("{kind:?}: a light is written through its counter, which Metal does not survive: {line}"));
                }
            }
            if let Some(fragment) = &pass.fragment {
                faults.extend(unfed_input(pass.vertex.source().text(), fragment.source().text()));
            }
            if faults.is_empty() {
                self.good += 1;
            }
            for why in faults {
                self.refuse(&why, request);
            }
        }
    }

    /// The line for one kit, and whether nothing is wrong with it.
    fn report(&self, game: GameId) -> bool {
        for found in self.faults.values() {
            eprintln!("{game:?}: x{} {}", found.len(), found.join("\n    and "));
        }
        for (function, (count, request)) in &self.kept_returns {
            eprintln!("{game:?}: a sample after an early return is left in {count} stages, {function}, first in {request}");
        }
        eprintln!(
            "{game:?}: {} passes are good, {} stages ({} compute), {} of them with a loop without a bound, {} without source, {} kinds of fault",
            self.good,
            self.stages.len(),
            self.compute,
            self.endless,
            self.without_source,
            self.faults.len()
        );
        self.good > 0 && self.faults.is_empty()
    }
}

fn stages_of(pass: &TranslatedPass) -> impl Iterator<Item = (&ShaderStage, Stage)> {
    std::iter::once((&*pass.vertex, Stage::Vertex)).chain(pass.fragment.as_deref().map(|fragment| (fragment, Stage::Pixel)))
}

fn workers() -> usize {
    std::thread::available_parallelism().map_or(4, std::num::NonZero::get)
}

/// `work` on every item, the results in the items' order.
fn in_parallel<T: Sync, R: Send>(items: &[T], work: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let one_worker = || {
        let mut done = Vec::new();
        loop {
            let at = next.fetch_add(1, Ordering::Relaxed);
            let Some(item) = items.get(at) else { return done };
            done.push((at, work(item)));
        }
    };
    let mut done: Vec<(usize, R)> = std::thread::scope(|scope| {
        let started: Vec<_> = (0..workers()).map(|_| scope.spawn(one_worker)).collect();
        started.into_iter().flat_map(|worker| worker.join().unwrap()).collect()
    });
    done.sort_unstable_by_key(|(at, _)| *at);
    done.into_iter().map(|(_, result)| result).collect()
}

/// How many of a stage's loops run until something they compute: their head
/// compares with no number.
fn loops_without_bound(source: &str) -> usize {
    let heads = source.lines().filter_map(|line| {
        let line = line.trim_start();
        if let Some(head) = line.strip_prefix("for (") {
            // The test stands between the semicolons.
            return Some(head.split(';').nth(1).unwrap_or_default());
        }
        line.strip_prefix("} ").unwrap_or(line).strip_prefix("while (")
    });
    let is_number = |side: &str| side.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '_').starts_with(|c: char| c.is_ascii_digit());
    heads.filter(|test| !(test.contains(['<', '>']) && test.split(['<', '>', '=', '&', '|']).any(is_number))).count()
}

/// The functions of a stage that the translator marked with [`KEPT_RETURN`].
fn kept_returns(source: &str) -> impl Iterator<Item = &str> {
    source.lines().filter_map(|line| line.trim_start().strip_prefix(KEPT_RETURN))
}

/// The first line that writes an array's element by [`LIGHT_COUNTER`]. Metal
/// faults on such a write, so the translator has to know the number.
fn written_by_light_counter(source: &str) -> Option<&str> {
    let writes = |line: &&str| {
        let bytes = line.as_bytes();
        let assigns = |at: usize| {
            bytes[at] == b'=' && bytes.get(at + 1) != Some(&b'=') && !at.checked_sub(1).is_some_and(|before| b"=!<>".contains(&bytes[before]))
        };
        let Some(at) = (0..bytes.len()).find(|at| assigns(*at)) else { return false };
        line[..at].split('[').skip(1).any(|index| index.split(']').next().is_some_and(|index| index.contains(LIGHT_COUNTER)))
    };
    source.lines().map(str::trim).find(writes)
}

/// The inputs (`in`) or outputs (`out`) a stage declares: the type by location.
fn declared<'a>(source: &'a str, way: &str) -> BTreeMap<&'a str, &'a str> {
    let place = |line: &'a str| {
        let (place, rest) = line.trim_start().strip_prefix("layout(location = ")?.split_once(')')?;
        // Before the word stands how it is interpolated, if that is said.
        let mut words = rest.split_whitespace().skip_while(|word| *word != way);
        words.next()?;
        Some((place, words.next()?))
    };
    source.lines().filter_map(place).collect()
}

/// An input of the pixel stage that the vertex stage does not write, or writes
/// as another type.
fn unfed_input(vertex: &str, pixel: &str) -> Option<String> {
    let written = declared(vertex, "out");
    let unfed = declared(pixel, "in").into_iter().find(|(place, ty)| written.get(place) != Some(ty));
    unfed.map(|(place, ty)| format!("the pixel stage reads a {ty} at location {place}, the vertex stage writes {:?}", written.get(place)))
}

/// The vertex types our meshes have, of those a definition lists. Particles,
/// beams, contrails and light volumes list their own, and nobody asks for a
/// pass on them.
fn mesh_vertex(name: &str) -> Option<VertexType> {
    Some(match name.replace(' ', "_").as_str() {
        "world" => VertexType::World,
        "rigid" => VertexType::Rigid,
        "skinned" => VertexType::Skinned,
        "flat_world" => VertexType::FlatWorld,
        "flat_rigid" => VertexType::FlatRigid,
        "screen" => VertexType::Screen,
        "water" => VertexType::Water,
        _ => return None,
    })
}

/// What the game itself compiled of a family: its templates, each named by the
/// options it is for, and of those the entry points that have a pass.
struct Family<'a> {
    name: &'a str,
    dialect: Gen3Dialect,
    definition: &'a RenderMethodDefinition,
    vertices: Vec<VertexType>,
    /// The place of an entry in a template's list, by its name.
    entries: Vec<(usize, &'a str)>,
}

impl<'a> Family<'a> {
    fn of(name: &'a str, dialect: Gen3Dialect, definition: &'a RenderMethodDefinition, tag: TagStruct<'_>) -> Self {
        let vertices = tag.elements("vertex_types").into_iter().filter_map(|listed| mesh_vertex(&listed.read_enum_option("vertex type")?));
        let entries = tag.elements("entry_points").into_iter().filter_map(|listed| {
            let entry = listed.read_enum_option("entry point")?.replace(' ', "_");
            let known = definition.entry_points.iter().find(|known| known.replace(' ', "_") == entry)?;
            Some((usize::try_from(listed.read_int_any("entry point")?).ok()?, known.as_str()))
        });
        Self { name, dialect, definition, vertices: vertices.collect(), entries: entries.collect() }
    }

    fn requests(&self, tags: &Tags, template: &str) -> Vec<PassRequest> {
        let chosen = template.rsplit('\\').next().unwrap_or(template).split('_').filter_map(|digits| digits.parse::<usize>().ok());
        let options: Box<[(Box<str>, Box<str>)]> = self
            .definition
            .categories
            .iter()
            .zip(chosen)
            .filter_map(|(category, option)| Some((category.category_name.as_str().into(), category.options.get(option)?.option_name.as_str().into())))
            .collect();
        let blended = options.iter().any(|(category, option)| **category == *"blend_mode" && **option != *"opaque");
        let compiled = tags.raw((b"rmt2", template)).ok().and_then(|tag| RenderMethodTemplate::from_tag(&tag.tag).ok());
        let has_pass = |place: usize| compiled.as_ref().is_none_or(|compiled| compiled.entry_points.get(place).is_some_and(|passes| passes.count() > 0));
        // Water is drawn by this entry alone.
        let is_drawn = |entry: &str| !self.name.ends_with("\\water") || entry == "static_per_vertex";
        let mut requests = Vec::new();
        for (_, entry) in self.entries.iter().filter(|(place, entry)| has_pass(*place) && is_drawn(entry)) {
            requests.extend(self.vertices.iter().map(|vertex| PassRequest::Method {
                dialect: self.dialect,
                definition: self.name.to_owned(),
                options: options.clone(),
                entry: (*entry).into(),
                vertex: *vertex,
                own_albedo: blended && self.dialect == Gen3Dialect::Halo3,
                lod_bias: self.dialect == Gen3Dialect::Reach,
                shared_samplers: None,
            }));
        }
        requests
    }
}

fn sweep_methods(sweep: &mut Sweep, root: &Path, dialect: Gen3Dialect, limit: usize) {
    for name in tags_under(root, &root.join("shaders"), "render_method_definition") {
        let folder = root.join(format!("{}_templates", name.replace('\\', "/")));
        if !folder.is_dir() {
            continue;
        }
        let tags = sweep.kit.tags();
        let address = (b"rmdf", name.as_str());
        let definition = tags.runtime::<RenderMethodDefinition>(address, &()).unwrap_or_else(|error| panic!("{error}"));
        let tag = tags.tag(address).unwrap_or_else(|error| panic!("{error}"));
        let family = Family::of(&name, dialect, &definition, tag.root());
        let templates = tags_under(root, &folder, "render_method_template");
        for templates in templates[..templates.len().min(limit)].chunks(TEMPLATES_AT_ONCE) {
            let tags = sweep.kit.tags();
            let requests = templates.iter().flat_map(|template| family.requests(&tags, template)).collect();
            let session = sweep.session(&tags);
            sweep.run(&session, requests);
        }
    }
}

fn sweep_techniques(sweep: &mut Sweep, root: &Path, limit: usize) {
    for shader in tags_under(root, &root.join("shaders"), "material_shader").into_iter().take(limit) {
        let session = sweep.session(&sweep.kit.tags());
        let techniques = match session.techniques(&shader) {
            Ok(techniques) => techniques,
            Err(fault) => {
                match &fault.why {
                    ShaderFaultKind::MissingFile(ShaderFile::Embedded { file, .. }) if file.is_empty() => sweep.without_source += 1,
                    why => sweep.refuse(&format!("{why:?}"), &shader),
                }
                continue;
            }
        };
        let vertices = MATERIAL_VERTICES.map(|vertex| (vertex, None));
        let effects = NAMED_VERTICES.map(|pass| (VertexType::World, Some(pass)));
        let mut requests = Vec::new();
        for technique in &*techniques {
            requests.extend(vertices.iter().chain(&effects).map(|(vertex, from)| PassRequest::Technique {
                shader: shader.clone(),
                technique: technique.to_string(),
                vertex: *vertex,
                vertex_from: from.map(str::to_owned),
                lod_bias: true,
                shared_samplers: None,
            }));
        }
        sweep.run(&session, requests);
        let Some(file) = shader.strip_prefix(MATERIAL_SHADERS) else {
            sweep.refuse("a material shader outside their folder", &shader);
            continue;
        };
        // A `ComputeShader` is one of the engine's, whose names are constants.
        let file: &'static str = file.to_owned().leak();
        for technique in &*techniques {
            let entry = technique.to_string().leak();
            sweep.compute(&session, &ComputeShader { dialect: Gen3Dialect::Halo4, file, entry, vertex: VertexType::TinyPosition, explicit: None });
        }
    }
}

/// The engine's own shaders. `found`: the rows whose file some kit has.
fn sweep_engine_shaders(sweep: &mut Sweep, dialect: Gen3Dialect, found: &mut HashSet<EngineShaderId>) {
    let tags = sweep.kit.tags();
    let mut requests = Vec::new();
    for shader in EngineShaderId::all().filter(|shader| shader.row().dialect == dialect) {
        let row = shader.row();
        let is_there = match dialect {
            Gen3Dialect::Halo3 | Gen3Dialect::Reach => {
                tags.exists(("hlsl_include", include_tag(dialect, &format!("{}.hlsl", row.file)).as_str()))
            }
            Gen3Dialect::Halo4 => tags.exists(("material_shader", include_tag(dialect, row.file).as_str())),
        };
        if is_there {
            found.insert(shader);
            requests.extend((0_u16..).take(row.cases.len()).map(|case| PassRequest::Engine { shader, case }));
        }
    }
    let session = sweep.session(&tags);
    sweep.run(&session, requests);
}

/// The text of a file beside the tags.
fn kit_text(tags: &Tags, path: &str) -> String {
    let source = TagShaderFiles::new(tags).file(&ShaderFile::Kit(path.to_owned()));
    source.unwrap_or_else(|error| panic!("{path}: {error:?}")).text.to_string()
}

/// The pixel functions of a Halo CE file: `main`, `main_T0_P1`. A file without
/// one has its `main` in what it includes.
fn halo1_entries(text: &str) -> Vec<String> {
    let mut entries: Vec<String> = text
        .match_indices(" main")
        .map(|(at, _)| text[at + 1..].chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect())
        .collect();
    if entries.is_empty() {
        entries.push("main".to_owned());
    }
    entries
}

fn sweep_halo1(sweep: &mut Sweep, root: &Path, limit: usize) {
    let shaders = root.parent().unwrap_or(root).join("shaders");
    let tags = sweep.kit.tags();
    let request = |vertex: Halo1Vertex, file: &str, entry: &str, alpha_reference: Option<f32>| PassRequest::Halo1 {
        vertex,
        file: file.to_owned(),
        entry: entry.to_owned(),
        alpha_reference: alpha_reference.map(f32::to_bits),
    };
    let mut requests = Vec::new();
    for name in tags_under(&shaders, &shaders.join("fx"), "psh").iter().take(limit) {
        let file = format!("shaders\\{name}.psh");
        let mut entries = halo1_entries(&kit_text(&tags, &file));
        if name.ends_with("chicago_shader") {
            entries.push("#define USE_CUBE 1\nmain".to_owned());
        }
        for entry in &entries {
            requests.extend([None, Some(0.5)].map(|reference| request(Halo1Vertex::Transparent, &file, entry, reference)));
        }
    }
    let ours = [
        Halo1Vertex::Model,
        Halo1Vertex::ModelReflection,
        Halo1Vertex::Environment,
        Halo1Vertex::TransparentCube,
        Halo1Vertex::TransparentLit,
        Halo1Vertex::GlassDiffuseLight,
        Halo1Vertex::Sprite,
        Halo1Vertex::Screen,
    ];
    let kits = tags_under(&shaders, &shaders.join("vsh"), "vsh").into_iter().map(|name| Halo1Vertex::Kit(format!("shaders\\{name}.vsh")));
    requests.extend(ours.into_iter().chain(kits).map(|vertex| request(vertex, "shaders\\fx\\transparent_plasma.psh", "main", None)));
    let session = sweep.session(&tags);
    sweep.run(&session, requests);
}

type Halo2Case = Box<[(Box<str>, i32)]>;

/// The variants of a Halo 2 file, one for each `#case $name=value ..` line.
fn halo2_cases(text: &str) -> Vec<Halo2Case> {
    let case = |line: &str| -> Option<Halo2Case> {
        let values = line.trim_start().strip_prefix("#case")?.split_whitespace().filter_map(|pair| {
            let (name, value) = pair.split_once('=')?;
            Some((Box::from(name.trim_start_matches('$')), value.parse().ok()?))
        });
        Some(values.collect())
    };
    let cases: Vec<_> = text.lines().filter_map(case).collect();
    if cases.is_empty() { vec![Box::default()] } else { cases }
}

fn sweep_halo2(sweep: &mut Sweep, root: &Path, limit: usize) {
    let tags = sweep.kit.tags();
    let request = |vertex: Halo2Vertex, file: &str, cases: &[(Box<str>, i32)], alpha_test: Option<AlphaTest>| PassRequest::Halo2 {
        vertex,
        file: ShaderFile::Kit(file.to_owned()),
        cases: cases.into(),
        alpha_test,
        og_xbox_mip_slots: 0,
        depth_target: false,
    };
    let greater = AlphaTest { compare: AlphaCompare::Greater, reference: 0.5 };
    let mut requests = Vec::new();
    for name in tags_under(root, &root.join("rasterizer").join("pixel_shaders_dx9"), "psh").iter().take(limit) {
        let file = format!("tags\\{name}.psh");
        for cases in halo2_cases(&kit_text(&tags, &file)) {
            requests.extend([None, Some(greater)].map(|test| request(Halo2Vertex::World, &file, &cases, test)));
        }
    }
    // Any pixel shader will do to link the other vertex stages with.
    if let Some(PassRequest::Halo2 { file: ShaderFile::Kit(file), cases, .. }) = requests.first().cloned() {
        let others = [Halo2Vertex::Rigid, Halo2Vertex::Skinned, Halo2Vertex::Prt, Halo2Vertex::Screen];
        requests.extend(others.map(|vertex| request(vertex, &file, &cases, None)));
        // The kit's own vertex shaders, for every kind of vertex they have code
        // for: as a surface's pass runs them, and with their bank of registers,
        // as particles, water and the like do.
        let files = TagShaderFiles::new(&tags);
        for name in tags_under(root, &root.join("rasterizer").join("vertex_shaders_dx9"), "vertex_shader").iter().take(limit) {
            for (kind, field) in CLASSIFICATIONS {
                let code = ShaderFile::Tag { group: *b"vrtx", name: name.clone(), field };
                if files.file(&code).is_ok_and(|code| !code.text.trim().is_empty()) {
                    let stages = [Halo2Vertex::Translated(code), Halo2Vertex::Decorator(format!("{name}[{kind}]"))];
                    requests.extend(stages.map(|vertex| request(vertex, &file, &cases, None)));
                }
            }
        }
    }
    let session = sweep.session(&tags);
    sweep.run(&session, requests);
}

/// With the kits' `BLAM_TEST_*` variables. `SHADER_SWEEP_LIMIT` takes only that
/// many files of a kind, or templates of a family.
#[test]
#[ignore = "manual: every shader of every kit there is"]
fn every_shader_of_the_kit_translates() {
    let limit = std::env::var("SHADER_SWEEP_LIMIT").ok().and_then(|limit| limit.parse().ok()).unwrap_or(usize::MAX);
    let library = ShaderLibrary::new(ShaderLibraryConfig::default());
    let started = std::time::Instant::now();
    let mut swept: Vec<GameId> = Vec::new();
    let mut failed: Vec<GameId> = Vec::new();
    let mut found: HashSet<EngineShaderId> = HashSet::new();
    let kits = [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach, GameId::Halo4, GameId::Halo2Amp];
    for game in kits {
        let (Some(root), Some(kit)) = (kit_root(game), kit(game)) else { continue };
        let mut sweep = Sweep::new(&library, kit);
        let dialect = match game {
            GameId::Halo3 | GameId::Halo3Odst => Some(Gen3Dialect::Halo3),
            GameId::HaloReach => Some(Gen3Dialect::Reach),
            GameId::Halo4 | GameId::Halo2Amp => Some(Gen3Dialect::Halo4),
            GameId::HaloCe | GameId::Halo2 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest => None,
        };
        if let Some(dialect) = dialect {
            sweep_engine_shaders(&mut sweep, dialect, &mut found);
            let compute: &[ComputeShader] = match dialect {
                Gen3Dialect::Halo3 => &HALO3_COMPUTE,
                Gen3Dialect::Reach => &REACH_COMPUTE,
                // Its compute stages are techniques of its material shaders.
                Gen3Dialect::Halo4 => &[],
            };
            let session = sweep.session(&sweep.kit.tags());
            for shader in compute {
                sweep.compute(&session, shader);
            }
            match dialect {
                Gen3Dialect::Halo3 | Gen3Dialect::Reach => sweep_methods(&mut sweep, &root, dialect, limit),
                Gen3Dialect::Halo4 => sweep_techniques(&mut sweep, &root, limit),
            }
        } else if game == GameId::HaloCe {
            sweep_halo1(&mut sweep, &root, limit);
        } else {
            sweep_halo2(&mut sweep, &root, limit);
        }
        swept.push(game);
        if !sweep.report(game) {
            failed.push(game);
        }
    }
    // A row may be of one of its family's two games only.
    let families: [(Gen3Dialect, &[GameId]); 3] = [
        (Gen3Dialect::Halo3, &[GameId::Halo3, GameId::Halo3Odst]),
        (Gen3Dialect::Reach, &[GameId::HaloReach]),
        (Gen3Dialect::Halo4, &[GameId::Halo4, GameId::Halo2Amp]),
    ];
    let mut nowhere: BTreeSet<&str> = BTreeSet::new();
    for (dialect, _) in families.into_iter().filter(|(_, games)| games.iter().all(|game| swept.contains(game))) {
        let rows = EngineShaderId::all().filter(|shader| shader.row().dialect == dialect && !found.contains(shader));
        nowhere.extend(rows.map(|shader| shader.row().file));
    }
    assert!(nowhere.is_empty(), "no kit has these shaders of the engine: {nowhere:?}");
    assert!(failed.is_empty(), "the lines above say what is wrong with {failed:?}");
    eprintln!("{} workers, {:?}, {:?}", workers(), started.elapsed(), library.stats());
}

#[test]
fn a_loop_is_bounded_by_a_number_in_its_test() {
    let bounded = "for (; (i < 4); i++)\n    for (; ((i < count) && (i < 16u)); i++) {\n} while (n > 0);\n";
    assert_eq!(loops_without_bound(bounded), 0);
    let open = "for (; (i < count); i++)\nfor (;;) {\nwhile (f(b))\nfor (bool first = true; ; first = false) {\n} while (going);\n";
    assert_eq!(loops_without_bound(open), 5);
    assert_eq!(loops_without_bound("float for_2 = 1.0;\nforward(2);\n"), 0);
}

#[test]
fn a_light_written_through_its_counter_is_found() {
    for line in [
        "l_data.lights[l_data.light_component_count] = l_light;",
        "    l_s.common.lights[int(l_s.common.light_component_count)].xyz += l_light;",
    ] {
        assert_eq!(written_by_light_counter(&format!("void f1_add() {{\n{line}\n}}\n")), Some(line.trim()));
    }
    let harmless = "l_data.lights[0] = l_light;\n\
        l_data.light_component_count = (l_data.light_component_count + 1);\n\
        vec4 l_light = l_data.lights[l_data.light_component_count];\n\
        if (l_data.lights[l_data.light_component_count] == l_light) {\n\
        for (int l_i = 0; (l_i < l_data.light_component_count); (++l_i)) {\n";
    assert_eq!(written_by_light_counter(harmless), None);
}

#[test]
fn a_kept_return_names_its_function() {
    let source = format!("vec4 f1_main_ps() {{\n{KEPT_RETURN}main_ps: why\nreturn a;\n}}\n");
    assert_eq!(kept_returns(&source).collect::<Vec<_>>(), ["main_ps: why"]);
}

#[test]
fn an_input_is_fed_by_an_output_of_its_place_and_type() {
    let vertex = "layout(location = 0) in vec3 a_position;\nlayout(location = 0) out vec4 v_a;\nlayout(location = 3) flat out uint v_b;\n";
    assert_eq!(unfed_input(vertex, "layout(location = 3) flat in uint v_b;\nlayout(location = 0) out vec4 o_target0;\n"), None);
    assert!(unfed_input(vertex, "layout(location = 0) in vec2 v_a;\n").is_some());
    assert!(unfed_input(vertex, "layout(location = 1) in vec4 v_c;\n").is_some());
}

#[test]
fn the_variants_of_a_file_are_what_it_lists() {
    assert_eq!(halo1_entries("half4 main_T0_P1(PS_INPUT i)\nhalf4 main(PS_INPUT i)\n"), ["main_T0_P1", "main"]);
    assert_eq!(halo1_entries("#include \"model_common.h\"\n"), ["main"]);
    let cases = halo2_cases("#case $a=1 $b=0\nfloat x;\n#case $a=2 $b=0\n");
    assert_eq!(cases.len(), 2);
    assert_eq!(*cases[1], [(Box::<str>::from("a"), 2), (Box::<str>::from("b"), 0)]);
    assert_eq!(halo2_cases("float x;\n").len(), 1);
}
