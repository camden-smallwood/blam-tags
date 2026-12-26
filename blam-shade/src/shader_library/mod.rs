//! Every translated pass of a process: one library for levels, objects and
//! HUDs of all games.
//!
//! A pass is asked for by what decides its text ([`PassRequest`]), through a
//! job's [`ShaderSession`]. The library keeps each result with the content
//! hash of every file it was made from, so an edited include makes another
//! text, taking the edit back finds the first one again, and two kits with
//! the same source share it. Results live in memory and, with a folder, in
//! packs on disk; there the hash of the translator itself
//! ([`TRANSLATOR_VERSION`](crate::TRANSLATOR_VERSION)) is the second half of
//! every key.
//!
//! The library loads no tags. A host gives the text through
//! [`ShaderSources`], and a result that was found is asked for by the same
//! reads as one that was made: a job's list of what it read never depends
//! on what the library knew.
//!
//! `session.rs` has a job's reader and the translation, `disk.rs` the packs,
//! [`engine_shaders`] the shaders the engine names itself, as rows, and
//! `source_patches.rs` the headers that no kit ships.

mod disk;
pub mod engine_shaders;
mod session;
mod source_patches;

use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard, PoisonError, Weak};

pub use blam_tags::render_method::{AlphaCompare, AlphaTest, Gen3Dialect};

use crate::engine_constants::{ConstantFamily, PassScope};
use crate::interface::WgpuInterface;
use crate::stage::{ShaderId, ShaderStage, StageSource};
use crate::translate::SamplerBinding;
use crate::translate::translate_halo2::{ConstantBinding, DEPTH_OUTPUT};
pub use crate::translate::vertex_stages::{Halo1Vertex, Halo2Vertex};
use disk::DiskPacks;
pub use engine_shaders::{ComputeShader, ENGINE_SHADERS, EngineShader, EngineShaderId, EngineVertex};
pub use session::ShaderSession;
#[cfg(feature = "test-support")]
pub use session::shader_work;

/// How many answers to one question are kept in memory, each under other
/// contents of its files.
const RESULTS_PER_REQUEST: usize = 8;
/// Bound request keys and their metadata separately from interned stage text.
const PASS_REQUESTS_KEPT: usize = 8192;
const TECHNIQUE_REQUESTS_KEPT: usize = 1024;

/// What a kept fault counts for, beside its words.
const FAULT_BYTES: usize = 1024;

/// One per process: every translated pass of levels, objects and HUDs, keyed
/// by what was asked and by the content of every file it was made from. Any
/// thread. Holds no tag.
#[derive(Clone)]
pub struct ShaderLibrary(Arc<Shared>);

pub struct ShaderLibraryConfig {
    /// Where translated text is kept; `None`: memory only. The folder is the
    /// library's own.
    pub folder: Option<PathBuf>,
    /// The most the folder holds.
    pub disk_bytes: u64,
    /// The most text kept in memory for nobody: passes somebody holds don't
    /// count.
    pub memory_bytes: usize,
}

impl Default for ShaderLibraryConfig {
    fn default() -> Self {
        Self { folder: None, disk_bytes: 512 << 20, memory_bytes: 64 << 20 }
    }
}

/// What the library did so far. Hits in a session's request window are not counted.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LibraryStats {
    pub asked: u64,
    pub from_memory: u64,
    pub from_disk: u64,
    pub translated: u64,
    /// Stage texts in memory, and their bytes; each text is there once.
    pub texts: usize,
    pub text_bytes: usize,
}

impl ShaderLibrary {
    pub fn new(config: ShaderLibraryConfig) -> Self {
        Self(Arc::new(Shared {
            memory_bytes: config.memory_bytes,
            disk: config.folder.and_then(|folder| DiskPacks::open(folder, config.disk_bytes)),
            passes: Store::default(),
            techniques: Store::default(),
            stages: Mutex::default(),
            grown: AtomicUsize::new(0),
            asked: AtomicU64::new(0),
            from_memory: AtomicU64::new(0),
            from_disk: AtomicU64::new(0),
            translated: AtomicU64::new(0),
        }))
    }

    /// One job's reader. Files are read through `sources`, each once per
    /// session. Recent requests reuse their answers without rechecking.
    pub fn session(&self, sources: Arc<dyn ShaderSources>) -> ShaderSession {
        ShaderSession::new(self.clone(), sources)
    }

    /// Let go of the passes used least recently, until the texts nobody holds
    /// take at most `memory_bytes`.
    pub fn trim(&self, memory_bytes: usize) {
        self.0.grown.store(0, Ordering::Relaxed);
        lock(&self.0.passes.table).trim(memory_bytes);
        lock(&self.0.stages).retain(|_, stage| stage.strong_count() > 0);
    }

    pub fn stats(&self) -> LibraryStats {
        let shared = &*self.0;
        let (texts, text_bytes) = lock(&shared.stages).values().filter_map(Weak::upgrade).fold((0, 0), |(count, bytes), stage| {
            (count + 1, bytes + text_bytes(&stage))
        });
        LibraryStats {
            asked: shared.asked.load(Ordering::Relaxed),
            from_memory: shared.from_memory.load(Ordering::Relaxed),
            from_disk: shared.from_disk.load(Ordering::Relaxed),
            translated: shared.translated.load(Ordering::Relaxed),
            texts,
            text_bytes,
        }
    }
}

/// Where shader source comes from.
pub trait ShaderSources: Send + Sync {
    /// `file` as the shader names it, after the dialect's own rule
    /// ([`include_tag`](crate::shader_compiler::shader_include_gen3::include_tag)).
    /// The same file answers the same text for as long as the job runs.
    fn file(&self, file: &ShaderFile) -> Result<Arc<SourceText>, SourceError>;

    /// Whether the version most recently returned by [`Self::file`] for
    /// this job can be shared on disk. Readers that include editor overlays
    /// must return `false` for an unsaved dependency.
    fn may_persist(&self, _file: &ShaderFile) -> bool {
        true
    }
}

// The decoder selects a known static name. A literal `&str` field makes
// serde derive a borrow from the disk buffer even with a custom decoder.
type StaticFieldName = &'static str;

/// One text a shader is made from.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum ShaderFile {
    /// An `hlsl_include` tag: Halo 3, ODST, Reach.
    Include(String),
    /// A file embedded in a `material_shader` tag: Halo 4, H2A. (A
    /// `material_shader_bank` holds compiled shaders only.) With an empty
    /// `file`, the list of the embedded files: one name a line, the effect
    /// the shader was compiled from first.
    Embedded { shader: String, file: String },
    /// A file of the kit's shader source folder, by its path under the kit:
    /// Halo CE `.psh/.vsh/.fx`, Halo 2 `.psh` and vertex shaders.
    Kit(String),
    /// Text that is a tag field: a Halo 2 `pass`'s own source, a decorator's
    /// vertex shader tag, and a render method definition as the text of
    /// what a compile reads of it ([`DEFINITION_FIELD`]).
    Tag {
        group: [u8; 4],
        name: String,
        #[serde(with = "field_name")]
        field: StaticFieldName,
    },
}

/// [`ShaderFile::Tag`]'s field for a `render_method_definition`: the text
/// [`definition_text`](crate::shader_compiler::shader_define_gen3::definition_text)
/// writes.
pub const DEFINITION_FIELD: &str = "definition";
/// The vertex pass of Halo 4's effect materials that draws a model, by its name
/// in the source.
pub const PARTICLE_MODEL: &str = "particle_model";

/// Shader source as the translator reads it, with the hash of its content.
#[derive(Debug, Clone)]
pub struct SourceText {
    pub text: Arc<str>,
    pub hash: ContentHash,
}

impl SourceText {
    /// `text` with its hash. Equal texts are one allocation in the whole
    /// process: every Halo 4 material shader carries its own copy of the
    /// same includes.
    pub fn of(text: &str) -> Self {
        type Texts = HashMap<ContentHash, Weak<str>>;
        static TEXTS: LazyLock<Mutex<(Texts, usize)>> = LazyLock::new(Mutex::default);
        let hash = ContentHash::of(text.as_bytes());
        let mut table = lock(&TEXTS);
        if let Some(text) = table.0.get(&hash).and_then(Weak::upgrade) {
            return Self { text, hash };
        }
        let text: Arc<str> = Arc::from(text);
        table.0.insert(hash, Arc::downgrade(&text));
        // The names of texts nobody holds go when the table has doubled.
        if table.0.len() > table.1.max(256) * 2 {
            table.0.retain(|_, text| text.strong_count() > 0);
            table.1 = table.0.len();
        }
        Self { text, hash }
    }

    /// A tag's or file's bytes as source: the tools kept them as read, with
    /// CRLF line ends and a trailing NUL, which no shader reads.
    pub fn from_bytes(bytes: &[u8]) -> Self {
        let text = String::from_utf8_lossy(bytes);
        if text.contains(['\0', '\r']) {
            Self::of(&text.replace(['\0', '\r'], ""))
        } else {
            Self::of(&text)
        }
    }
}

/// What a text holds, by hash: the same in every run and on every machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(from = "(u64, u64)", into = "(u64, u64)")]
pub struct ContentHash(pub [u8; 16]);

impl ContentHash {
    pub fn of(bytes: &[u8]) -> Self {
        let mut hasher = ContentHasher::default();
        hasher.write(bytes);
        hasher.finish()
    }
}

impl From<(u64, u64)> for ContentHash {
    fn from((low, high): (u64, u64)) -> Self {
        let mut bytes = [0; 16];
        bytes[..8].copy_from_slice(&low.to_le_bytes());
        bytes[8..].copy_from_slice(&high.to_le_bytes());
        Self(bytes)
    }
}

impl From<ContentHash> for (u64, u64) {
    fn from(hash: ContentHash) -> Self {
        (word(&hash.0[..8]), word(&hash.0[8..]))
    }
}

/// Up to eight bytes as a little-endian number.
fn word(bytes: &[u8]) -> u64 {
    bytes.iter().rev().fold(0, |value, byte| (value << 8) | u64::from(*byte))
}

/// A 128-bit hash of several texts in order; each text ends itself, so
/// (`ab`, `c`) and (`a`, `bc`) differ. Two lanes of folded 64-bit products.
struct ContentHasher([u64; 2]);

impl Default for ContentHasher {
    fn default() -> Self {
        Self([0x243f_6a88_85a3_08d3, 0x1319_8a2e_0370_7344])
    }
}

impl ContentHasher {
    fn write(&mut self, bytes: &[u8]) {
        let (blocks, rest) = bytes.as_chunks::<16>();
        for block in blocks {
            self.block(word(&block[..8]), word(&block[8..]));
        }
        let (low, high) = rest.split_at(rest.len().min(8));
        self.block(word(low), word(high));
        self.block(bytes.len() as u64, 0x9e37_79b9_7f4a_7c15);
    }

    fn block(&mut self, low: u64, high: u64) {
        let fold = |a: u64, b: u64| {
            let product = u128::from(a) * u128::from(b);
            (product as u64) ^ ((product >> 64) as u64)
        };
        let [a, b] = self.0;
        self.0 = [
            a.rotate_left(29).wrapping_mul(0xa076_1d64_78bd_642f) ^ fold(low ^ a ^ 0xe703_7ed1_a0b4_28db, high ^ 0x8ebc_6af0_9c88_c6e3),
            b.rotate_left(31).wrapping_mul(0x5899_65cc_7537_4cc3) ^ fold(high ^ b ^ 0x1d8e_4e27_c47d_124f, low ^ 0xeb44_acca_b455_d165),
        ];
    }

    fn finish(mut self) -> ContentHash {
        self.block(0x4528_21e6_38d0_1377, 0xbe54_66cf_34e9_0c6c);
        ContentHash::from((self.0[0], self.0[1]))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SourceError {
    Missing,
    Unreadable(Arc<str>),
}

pub type PassResult = Result<Arc<TranslatedPass>, Arc<ShaderFault>>;

/// What a vertex is to the game's source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize)]
pub enum VertexType {
    World,
    Rigid,
    Skinned,
    /// The types decals draw on.
    FlatWorld,
    FlatRigid,
    /// A HUD widget's quad: a 2D position and a texture coordinate.
    ChudSimple,
    /// The motion sensor's, which carries a color too.
    ChudFancy,
    TinyPosition,
    Decorator,
    Screen,
    PatchyFog,
    Ripple,
    InstanceImposter,
    ObjectImposter,
    Water,
    /// The corners of a particle's quad, which the stage reads from the
    /// particles' buffer.
    Particle,
    /// The same of a particle that is a `particle_model`.
    ParticleModel,
    /// The profiles of a light volume, a beam or a contrail, which the stage
    /// reads from their system's buffer.
    LightVolume,
    Beam,
    Contrail,
    /// A textured quad in the world with a color (an antenna).
    Transparent,
}

/// The vertices of a light volume's profile, and those of the longest beam or
/// contrail: two for each of its 128 profiles.
pub const VOLUME_VERTICES: u32 = 4;
pub const STRIP_VERTICES: u32 = 256;

impl VertexType {
    /// The vertices of one instance, for the types the game draws instanced
    /// and we draw from one index list of a frame.
    pub fn instance_vertices(self) -> Option<u32> {
        match self {
            Self::LightVolume => Some(VOLUME_VERTICES),
            Self::Beam | Self::Contrail => Some(STRIP_VERTICES),
            _ => None,
        }
    }

    /// The struct and the deform the source names: tool's tables, in the order
    /// of the definitions' `vertex type` options for the first three, then
    /// what the `//@generate` lines of the engine's shaders name. Types
    /// without a deform of their own keep world's, which their sources never
    /// call; water is compiled as world and tessellated by the renderer.
    pub fn hlsl(self) -> (&'static str, &'static str) {
        match self {
            Self::World | Self::Water => ("s_world_vertex", "deform_world"),
            Self::Rigid => ("s_rigid_vertex", "deform_rigid"),
            Self::Skinned => ("s_skinned_vertex", "deform_skinned"),
            Self::FlatWorld => ("s_flat_world_vertex", "deform_flat_world"),
            Self::FlatRigid => ("s_flat_rigid_vertex", "deform_flat_rigid"),
            Self::ChudSimple => ("s_chud_vertex_simple", "deform_chud"),
            Self::ChudFancy => ("s_chud_vertex_fancy", "deform_chud"),
            Self::TinyPosition => ("s_tiny_position_vertex", "deform_tiny_position"),
            Self::Decorator => ("s_decorator_vertex", "deform_decorator"),
            Self::Screen => ("s_screen_vertex", "deform_world"),
            Self::PatchyFog => ("s_patchy_fog_vertex", "deform_world"),
            Self::Ripple => ("s_ripple_vertex", "deform_world"),
            Self::InstanceImposter => ("s_instance_imposter_vertex", "deform_world"),
            Self::ObjectImposter => ("s_object_imposter_vertex", "deform_object_imposter"),
            Self::Particle => ("s_particle_vertex", "deform_world"),
            Self::ParticleModel => ("s_particle_model_vertex", "deform_world"),
            Self::LightVolume => ("s_light_volume_vertex", "deform_world"),
            Self::Beam => ("s_beam_vertex", "deform_world"),
            Self::Contrail => ("s_contrail_vertex", "deform_world"),
            Self::Transparent => ("s_transparent_vertex", "deform_world"),
        }
    }
}

/// Everything the text of a pass depends on. Nothing about materials or
/// levels. Each sampled texture has its own sampler, chosen when the pass is bound,
/// so sampler states are not in the key either, with one exception:
/// `shared_samplers`.
#[derive(Debug, Clone)]
pub enum PassRequest {
    /// Halo 3, ODST, Reach: one entry of a render method. `definition` is a
    /// path; its content is in the list of files. On [`VertexType::Screen`]
    /// the pixel stage is drawn by our triangle over the target: a
    /// `shader_screen` has no geometry.
    Method {
        dialect: Gen3Dialect,
        definition: String,
        /// Category and option, by name. A category that is not here is at
        /// its first option.
        options: Box<[(Box<str>, Box<str>)]>,
        /// The game's name: `static_per_pixel`.
        entry: Box<str>,
        vertex: VertexType,
        own_albedo: bool,
        lod_bias: bool,
        /// Only for more than 16 samplers: the sampler slot of each texture.
        /// Asked first with `None`, such a pass answers
        /// [`ShaderFaultKind::TooManySamplers`].
        shared_samplers: Option<Box<[u8]>>,
    },
    /// Halo 4, H2A: one technique of a material shader.
    Technique {
        shader: String,
        /// By name; one without a name by its place (`2`).
        technique: String,
        vertex: VertexType,
        /// Another technique's vertex stage. Where no technique has the name,
        /// this technique's vertex pass of that name: `particle`, `tracer`,
        /// `light_volume`, whose corners come from a buffer and are no
        /// [`VertexType`].
        vertex_from: Option<String>,
        lod_bias: bool,
        /// As for [`Self::Method`].
        shared_samplers: Option<Box<[u8]>>,
    },
    /// A shader of the engine itself: explicit shaders, shadows, water
    /// ripples, sky, HUD.
    Engine { shader: EngineShaderId, case: u16 },
    /// Halo CE: an entry of an `.fx`/`.psh` file, or a vertex shader file.
    Halo1 {
        vertex: Halo1Vertex,
        file: String,
        entry: String,
        /// The bits of the `f32`; `None` and 0: no `clip` in the text.
        alpha_reference: Option<u32>,
    },
    /// Halo 2: a pass's pixel shader file with its cases, on one of
    /// the kit's vertex stages.
    Halo2 {
        vertex: Halo2Vertex,
        file: ShaderFile,
        cases: Box<[(Box<str>, i32)]>,
        alpha_test: Option<AlphaTest>,
        /// Slots whose bitmaps ask for the original Xbox mip selection rule.
        og_xbox_mip_slots: u8,
        /// The file's `MRT` branch, which writes the depth as digits to a
        /// second target ([`TranslatedPass::writes_depth_target`]).
        depth_target: bool,
    },
}

/// A request as it is compared, and as the packs on disk name it: an alpha
/// test's reference by its bits, so that a request always equals itself.
#[derive(Debug, PartialEq, Eq, Hash, serde::Serialize)]
enum RequestKey<'a> {
    Method {
        dialect: Gen3Dialect,
        definition: &'a str,
        options: &'a [(Box<str>, Box<str>)],
        entry: &'a str,
        vertex: VertexType,
        own_albedo: bool,
        lod_bias: bool,
        shared_samplers: Option<&'a [u8]>,
    },
    Technique {
        shader: &'a str,
        technique: &'a str,
        vertex: VertexType,
        vertex_from: Option<&'a str>,
        lod_bias: bool,
        shared_samplers: Option<&'a [u8]>,
    },
    Engine {
        shader: EngineShaderId,
        case: u16,
    },
    Halo1 {
        vertex: &'a Halo1Vertex,
        file: &'a str,
        entry: &'a str,
        alpha_reference: Option<u32>,
    },
    Halo2 {
        vertex: &'a Halo2Vertex,
        file: &'a ShaderFile,
        cases: &'a [(Box<str>, i32)],
        alpha_test: Option<(u8, u32)>,
        og_xbox_mip_slots: u8,
        depth_target: bool,
    },
}

impl PassRequest {
    fn disk_key(&self) -> Option<ContentHash> {
        let halo4_defines = match self {
            Self::Technique { .. }
            | Self::Method { dialect: Gen3Dialect::Halo4, .. } => Some(crate::shader_compiler::material_shader_halo4::H4_DEFINES.as_slice()),
            Self::Engine { shader, .. } if shader.row().dialect == Gen3Dialect::Halo4 => {
                Some(crate::shader_compiler::material_shader_halo4::H4_DEFINES.as_slice())
            }
            _ => None,
        };
        disk_key(&("pass", self.key(), halo4_defines))
    }

    fn key(&self) -> RequestKey<'_> {
        match self {
            Self::Method { dialect, definition, options, entry, vertex, own_albedo, lod_bias, shared_samplers } => RequestKey::Method {
                dialect: *dialect,
                definition,
                options,
                entry,
                vertex: *vertex,
                own_albedo: *own_albedo,
                lod_bias: *lod_bias,
                shared_samplers: shared_samplers.as_deref(),
            },
            Self::Technique { shader, technique, vertex, vertex_from, lod_bias, shared_samplers } => RequestKey::Technique {
                shader,
                technique,
                vertex: *vertex,
                vertex_from: vertex_from.as_deref(),
                lod_bias: *lod_bias,
                shared_samplers: shared_samplers.as_deref(),
            },
            Self::Engine { shader, case } => RequestKey::Engine { shader: *shader, case: *case },
            Self::Halo1 { vertex, file, entry, .. } => {
                RequestKey::Halo1 { vertex, file, entry, alpha_reference: self.alpha_reference().map(f32::to_bits) }
            }
            Self::Halo2 { vertex, file, cases, alpha_test, og_xbox_mip_slots, depth_target } => RequestKey::Halo2 {
                vertex,
                file,
                cases,
                og_xbox_mip_slots: *og_xbox_mip_slots,
                depth_target: *depth_target,
                alpha_test: alpha_test.map(|test| {
                    let compare = match test.compare {
                        AlphaCompare::Greater => 0,
                        AlphaCompare::Less => 1,
                        AlphaCompare::NotEqual => 2,
                    };
                    (compare, test.reference.to_bits())
                }),
            },
        }
    }

    /// Halo CE's alpha reference, where the text has a `clip` for it.
    fn alpha_reference(&self) -> Option<f32> {
        match self {
            Self::Halo1 { alpha_reference, .. } => alpha_reference.map(f32::from_bits).filter(|reference| *reference != 0.0),
            Self::Method { .. } | Self::Technique { .. } | Self::Engine { .. } | Self::Halo2 { .. } => None,
        }
    }

    /// Which of the engine's values the pass sets itself: for the one light
    /// it draws, or, without an object, all but the view's.
    pub fn scope(&self) -> PassScope {
        match self {
            Self::Method { vertex: VertexType::Screen, .. } | Self::Technique { vertex: VertexType::Screen, .. } => PassScope::Screen,
            // An effect is on no object: its system sets the mesh's
            // compression and the light of each draw.
            Self::Method {
                vertex: VertexType::Particle | VertexType::ParticleModel | VertexType::LightVolume | VertexType::Beam | VertexType::Contrail,
                ..
            } => PassScope::Screen,
            Self::Method { dialect, entry, .. } => {
                let of_a_light = match dialect {
                    Gen3Dialect::Halo3 => entry.starts_with("dynamic_light"),
                    Gen3Dialect::Reach => entry.starts_with("dynamic_light") || entry.starts_with("shadow_"),
                    Gen3Dialect::Halo4 => false,
                };
                if of_a_light { PassScope::LightPass } else { PassScope::Surface }
            }
            // The particle's vertices are a buffer of its emitter's, not a mesh.
            Self::Technique { vertex_from: Some(from), .. } if from == PARTICLE_MODEL => PassScope::ParticleModel,
            Self::Technique { technique, .. } => {
                if technique.contains("spotlight") { PassScope::LightPass } else { PassScope::Surface }
            }
            Self::Engine { shader, .. } => shader.row().scope,
            Self::Halo1 { vertex, .. } => match vertex {
                Halo1Vertex::Screen => PassScope::Screen,
                Halo1Vertex::Kit(file) => drawn_by_vertices_of(file),
                Halo1Vertex::Model
                | Halo1Vertex::ModelReflection
                | Halo1Vertex::Environment
                | Halo1Vertex::Transparent
                | Halo1Vertex::TransparentCube
                | Halo1Vertex::TransparentLit
                | Halo1Vertex::GlassDiffuseLight
                | Halo1Vertex::Sprite => PassScope::Surface,
            },
            Self::Halo2 { vertex, .. } => match vertex {
                Halo2Vertex::Screen => PassScope::Screen,
                Halo2Vertex::Translated(
                    ShaderFile::Tag { name: file, .. } | ShaderFile::Kit(file) | ShaderFile::Include(file) | ShaderFile::Embedded { file, .. },
                ) => drawn_by_vertices_of(file),
                Halo2Vertex::World | Halo2Vertex::Rigid | Halo2Vertex::Skinned | Halo2Vertex::Prt | Halo2Vertex::Decorator(_) | Halo2Vertex::AtFarPlane(_) => {
                    PassScope::Surface
                }
            },
        }
    }

    /// What a message calls the pass: its shader and its entry.
    fn name(&self) -> String {
        match self {
            Self::Method { definition, entry, .. } => format!("{definition} {entry}"),
            Self::Technique { shader, technique, .. } => format!("{shader} {technique}"),
            Self::Engine { shader, case } => {
                let row = shader.row();
                match row.cases.len() {
                    0 | 1 => format!("{} {}", row.file, row.pixel_entry),
                    _ => format!("{} {} {case}", row.file, row.pixel_entry),
                }
            }
            Self::Halo1 { file, entry, .. } => format!("{file} {entry}"),
            Self::Halo2 { file: ShaderFile::Include(name) | ShaderFile::Kit(name) | ShaderFile::Tag { name, .. }, .. } => name.clone(),
            Self::Halo2 { file: ShaderFile::Embedded { shader, file }, .. } => format!("{shader} {file}"),
        }
    }

    /// What a capture calls its stages.
    fn label(&self) -> &'static str {
        match self {
            Self::Method { .. } => "render method",
            Self::Technique { .. } => "material shader",
            Self::Engine { shader, .. } => shader.row().file,
            Self::Halo1 { .. } => "halo 1 shader",
            Self::Halo2 { .. } => "halo 2 shader",
        }
    }
}

fn disk_key(key: &impl serde::Serialize) -> Option<ContentHash> {
    serde_json::to_vec(key).ok().map(|bytes| ContentHash::of(&bytes))
}

/// The scope of a pass on a vertex shader of a classic kit: only the kits'
/// `screen` takes vertices that are already on the target.
fn drawn_by_vertices_of(file: &str) -> PassScope {
    let name = file.rsplit(['\\', '/']).next().unwrap_or(file);
    let name = name.split_once('.').map_or(name, |(name, _)| name);
    if name.eq_ignore_ascii_case("screen") { PassScope::Screen } else { PassScope::Surface }
}

impl PartialEq for PassRequest {
    fn eq(&self, other: &Self) -> bool {
        self.key() == other.key()
    }
}

impl Eq for PassRequest {}

impl Hash for PassRequest {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.key().hash(state);
    }
}

/// The result: complete stages with one common interface.
#[derive(Debug)]
pub struct TranslatedPass {
    pub vertex: Arc<ShaderStage>,
    pub fragment: Option<Arc<ShaderStage>>,
    pub interface: Arc<WgpuInterface>,
    pub family: ConstantFamily,
    pub scope: PassScope,
    /// Names in `Draw` that no table and no option explains. One of ours
    /// (`baboon_`) is never among them.
    pub unknown: Box<[Box<str>]>,
    /// Halo 2: which source each register takes; empty elsewhere.
    pub registers: Box<[ConstantBinding]>,
    pub samplers: Box<[SamplerBinding]>,
}

impl TranslatedPass {
    /// Halo 2: whether the pixel stage writes the depth as digits to a second
    /// target. The kit has files without that branch.
    pub fn writes_depth_target(&self) -> bool {
        self.fragment.as_ref().is_some_and(|stage| stage.source().text().contains(DEPTH_OUTPUT))
    }

    fn stages(&self) -> impl Iterator<Item = &Arc<ShaderStage>> {
        std::iter::once(&self.vertex).chain(&self.fragment)
    }
}

/// A translated compute shader.
#[derive(Debug)]
pub struct ComputeProgram {
    pub stage: Arc<ShaderStage>,
    /// `written`: the buffers it writes.
    pub interface: Arc<WgpuInterface>,
}

/// Kept like a result, so a broken shader is reported once and not tried
/// again until one of its files changes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderFault {
    pub what: String,
    pub why: ShaderFaultKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShaderFaultKind {
    MissingFile(ShaderFile),
    Translate(String),
    Link(String),
    NoSuchEntry,
    TooManySamplers { interface: Arc<WgpuInterface> },
}

/// A file an answer was made from, with what it held; `None`: there was no
/// such file.
#[derive(Debug, Clone, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
struct FileSeen {
    file: ShaderFile,
    hash: Option<ContentHash>,
}

/// Every file of an answer once, in the order they were first read.
type FileList = Arc<[FileSeen]>;

type TechniquesResult = Result<Arc<[Box<str>]>, Arc<ShaderFault>>;

struct Shared {
    memory_bytes: usize,
    disk: Option<DiskPacks>,
    passes: Store<PassRequest, TranslatedPass>,
    techniques: Store<String, [Box<str>]>,
    /// Every stage of ours that somebody still holds: one text, one stage.
    stages: Mutex<HashMap<ShaderId, Weak<ShaderStage>>>,
    /// Bytes of text kept since the last [`ShaderLibrary::trim`].
    grown: AtomicUsize,
    asked: AtomicU64,
    from_memory: AtomicU64,
    from_disk: AtomicU64,
    translated: AtomicU64,
}

impl Shared {
    /// The stage of this text: the one somebody holds already, else a new one.
    fn stage(&self, label: &'static str, text: Arc<str>, fragment: bool) -> Arc<ShaderStage> {
        let made = ShaderStage::new(label, StageSource::Glsl { source: text, fragment }, "main");
        let mut stages = lock(&self.stages);
        if let Some(known) = stages.get(&made.id()).and_then(Weak::upgrade) {
            return known;
        }
        stages.insert(made.id(), Arc::downgrade(&made));
        #[cfg(any(test, feature = "test-support"))]
        if let Some(dir) = std::env::var_os("BABOON_SHADER_DUMP")
            && let StageSource::Glsl { source, .. } = made.source()
        {
            dump_source(std::path::Path::new(&dir), source);
        }
        made
    }
}

/// With `BABOON_SHADER_DUMP` set to a folder, [`Shared::stage`] writes each
/// translated source there once, named by its hash: every shader a test run
/// makes, so a change that should leave the GLSL as it was can be diffed
/// against a dump taken before it. The pixel gates see what a program draws,
/// not its text.
#[cfg(any(test, feature = "test-support"))]
fn dump_source(dir: &std::path::Path, source: &str) {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    source.hash(&mut hasher);
    let hash = hasher.finish();
    let path = dir.join(format!("{hash:016x}.glsl"));
    if path.exists() {
        return;
    }
    // Written aside and renamed, since workers on other threads may write the same one.
    let aside = dir.join(format!("{hash:016x}.{:?}.part", std::thread::current().id()));
    if std::fs::create_dir_all(dir).is_ok() && std::fs::write(&aside, source).is_ok() {
        let _ = std::fs::rename(&aside, &path);
    }
}

impl ShaderLibrary {
    /// `request`'s pass, for a job that reads its files through `job`. Memory
    /// first, then the disk, then a translation; an answer found is taken
    /// only if every file it was made from holds the same now.
    fn pass(&self, request: &PassRequest, job: &session::Job) -> PassResult {
        let shared = &*self.0;
        shared.asked.fetch_add(1, Ordering::Relaxed);
        let unchanged = |files: &FileList| job.unchanged(files);
        let claim = match shared.passes.find(request, &unchanged) {
            Ok((_, answer)) => {
                shared.from_memory.fetch_add(1, Ordering::Relaxed);
                return answer;
            }
            Err(claim) => claim,
        };
        let on_disk = shared.disk.as_ref().and_then(|packs| Some((packs, request.disk_key()?)));
        let stage = |text: Arc<str>, fragment: bool| shared.stage(request.label(), text, fragment);
        let found = on_disk.and_then(|(packs, key)| packs.find(key, &unchanged, &|kept| disk::read_pass(kept, &stage)));
        let (files, answer) = if let Some(found) = found {
            shared.from_disk.fetch_add(1, Ordering::Relaxed);
            found
        } else {
            let (files, answer) = self.translate(request, job, &stage);
            shared.translated.fetch_add(1, Ordering::Relaxed);
            if let Some((packs, key)) = on_disk.filter(|_| job.may_persist(&files)) {
                packs.keep(key, &files, disk::write_pass(&answer));
            }
            (files, answer)
        };
        claim.keep(files, answer.clone(), PASS_REQUESTS_KEPT);
        let bytes = answer.as_ref().map_or(FAULT_BYTES, |pass| pass.stages().map(|stage| text_bytes(stage)).sum());
        // A trim looks at every pass, so it waits until there is a part of the
        // budget to win.
        let step = (shared.memory_bytes / 8).max(1 << 20);
        if shared.grown.fetch_add(bytes, Ordering::Relaxed) + bytes >= step {
            self.trim(shared.memory_bytes);
        }
        answer
    }

    fn translate(
        &self,
        request: &PassRequest,
        job: &session::Job,
        stage: &dyn Fn(Arc<str>, bool) -> Arc<ShaderStage>,
    ) -> (FileList, PassResult) {
        if let PassRequest::Technique { shader, technique, .. } = request {
            // A warm technique index can reject an absent entry without parsing
            // the effect. When cold, both lookups use the same parsed program.
            let (files, names) = self.techniques(shader, job);
            let why = match names {
                Ok(names) => {
                    let named = names.iter().any(|name| name.as_ref() == technique.as_str());
                    let numbered = technique.parse::<usize>().is_ok_and(|index| index < names.len());
                    (!named && !numbered).then_some(ShaderFaultKind::NoSuchEntry)
                }
                Err(fault) => Some(fault.why.clone()),
            };
            if let Some(why) = why {
                return (files, Err(Arc::new(ShaderFault { what: request.name(), why })));
            }
        }
        job.translate(request, stage)
    }

    /// The names of `shader`'s techniques, asked as [`Self::pass`] is.
    fn techniques(&self, shader: &str, job: &session::Job) -> (FileList, TechniquesResult) {
        let shared = &*self.0;
        let unchanged = |files: &FileList| job.unchanged(files);
        let claim = match shared.techniques.find(&shader.to_owned(), &unchanged) {
            Ok(answer) => return answer,
            Err(claim) => claim,
        };
        let on_disk = shared.disk.as_ref().and_then(|packs| {
            let defines = crate::shader_compiler::material_shader_halo4::H4_DEFINES.as_slice();
            Some((packs, disk_key(&("techniques", shader, defines))?))
        });
        let found = on_disk.and_then(|(packs, key)| packs.find(key, &unchanged, &disk::read_techniques));
        let (files, answer) = found.unwrap_or_else(|| {
            let (files, answer) = job.technique_names(shader);
            if let Some((packs, key)) = on_disk.filter(|_| job.may_persist(&files)) {
                packs.keep(key, &files, disk::write_techniques(&answer));
            }
            (files, answer)
        });
        claim.keep(Arc::clone(&files), answer.clone(), TECHNIQUE_REQUESTS_KEPT);
        (files, answer)
    }
}

fn text_bytes(stage: &ShaderStage) -> usize {
    stage.source().text().len()
}

/// The answers to one kind of question, each with the files it was made from.
struct Store<K, T: ?Sized> {
    table: Mutex<Table<K, T>>,
    /// Told when a question somebody else is at work on has its answer.
    made: Condvar,
}

struct Table<K, T: ?Sized> {
    /// The latest used first; the same question has another answer under
    /// other files (an include being edited, two kits).
    known: HashMap<K, Vec<Known<T>>>,
    /// Questions somebody is at work on.
    asked: HashSet<K>,
    /// Counts every use, so that no two answers were last used at one time.
    clock: u64,
}

struct Known<T: ?Sized> {
    files: FileList,
    answer: Result<Arc<T>, Arc<ShaderFault>>,
    used: u64,
}

type Stored<T> = (FileList, Result<Arc<T>, Arc<ShaderFault>>);

impl<K, T: ?Sized> Default for Store<K, T> {
    fn default() -> Self {
        Self { table: Mutex::new(Table { known: HashMap::new(), asked: HashSet::new(), clock: 0 }), made: Condvar::new() }
    }
}

impl<K: Clone + Eq + Hash, T: ?Sized> Store<K, T> {
    /// The answer to `key` whose files are all `unchanged`, or the right to
    /// make it. Waits while somebody else is at work on the same question.
    fn find(&self, key: &K, unchanged: &dyn Fn(&FileList) -> bool) -> Result<Stored<T>, Claim<'_, K, T>> {
        let mut looked_at: Vec<FileList> = Vec::new();
        let mut table = lock(&self.table);
        loop {
            let next = table.known.get(key).and_then(|answers| {
                answers.iter().find(|known| !looked_at.iter().any(|files| Arc::ptr_eq(files, &known.files))).map(|known| Arc::clone(&known.files))
            });
            if let Some(files) = next {
                // Reading files may take a while and ask the host for tags.
                drop(table);
                let fits = unchanged(&files);
                table = lock(&self.table);
                if fits && let Some(answer) = table.used(key, &files) {
                    return Ok((files, answer));
                }
                looked_at.push(files);
            } else if table.asked.insert(key.clone()) {
                return Err(Claim { store: self, key: key.clone() });
            } else {
                table = self.made.wait(table).unwrap_or_else(PoisonError::into_inner);
            }
        }
    }
}

impl<K: Clone + Eq + Hash, T: ?Sized> Table<K, T> {
    /// `key`'s answer made from `files`, now its latest used.
    fn used(&mut self, key: &K, files: &FileList) -> Option<Result<Arc<T>, Arc<ShaderFault>>> {
        let answers = self.known.get_mut(key)?;
        let at = answers.iter().position(|known| Arc::ptr_eq(&known.files, files))?;
        self.clock += 1;
        answers[at].used = self.clock;
        answers[..=at].rotate_right(1);
        answers.first().map(|known| known.answer.clone())
    }
}

/// The right to answer a question. Dropped without an answer (a panic), it
/// passes on to whoever waits.
struct Claim<'a, K: Clone + Eq + Hash, T: ?Sized> {
    store: &'a Store<K, T>,
    key: K,
}

impl<K: Clone + Eq + Hash, T: ?Sized> Claim<'_, K, T> {
    fn keep(self, files: FileList, answer: Result<Arc<T>, Arc<ShaderFault>>, max_questions: usize) {
        let mut table = lock(&self.store.table);
        table.clock += 1;
        let used = table.clock;
        let answers = table.known.entry(self.key.clone()).or_default();
        answers.retain(|known| known.files != files);
        answers.insert(0, Known { files, answer, used });
        answers.truncate(RESULTS_PER_REQUEST);
        if table.known.len() > max_questions {
            let mut recent: Vec<_> = table.known.values().map(|answers| answers[0].used).collect();
            let drop_count = recent.len() - max_questions / 4 * 3;
            let (_, oldest_kept, _) = recent.select_nth_unstable(drop_count);
            table.known.retain(|_, answers| answers[0].used >= *oldest_kept);
        }
    }
}

impl<K: Clone + Eq + Hash, T: ?Sized> Drop for Claim<'_, K, T> {
    fn drop(&mut self) {
        lock(&self.store.table).asked.remove(&self.key);
        self.store.made.notify_all();
    }
}

impl Table<PassRequest, TranslatedPass> {
    /// Drop the answers used least recently, among those that free text, until
    /// the texts nobody else holds take at most `memory_bytes`.
    fn trim(&mut self, memory_bytes: usize) {
        /// A stage as the table holds it.
        struct Held {
            by: usize,
            bytes: usize,
            /// Somebody outside holds it: dropping it here frees nothing.
            elsewhere: bool,
        }
        let mut stages: HashMap<ShaderId, Held> = HashMap::new();
        let mut free = 0;
        for known in self.known.values().flatten() {
            let Ok(pass) = &known.answer else {
                free += FAULT_BYTES;
                continue;
            };
            for stage in pass.stages() {
                let held = stages.entry(stage.id()).or_insert_with(|| Held { by: 0, bytes: text_bytes(stage), elsewhere: false });
                held.by += 1;
                held.elsewhere |= Arc::strong_count(pass) > 1;
            }
        }
        for stage in self.known.values().flatten().filter_map(|known| known.answer.as_ref().ok()).flat_map(|pass| pass.stages()) {
            if let Some(held) = stages.get_mut(&stage.id()) {
                held.elsewhere |= Arc::strong_count(stage) > held.by;
            }
        }
        free += stages.values().filter(|held| !held.elsewhere).map(|held| held.bytes).sum::<usize>();
        if free <= memory_bytes {
            return;
        }
        let mut oldest: Vec<(u64, [Option<ShaderId>; 2])> = self
            .known
            .values()
            .flatten()
            .filter_map(|known| match &known.answer {
                Err(_) => Some((known.used, [None; 2])),
                Ok(pass) => {
                    let frees = [Some(&pass.vertex), pass.fragment.as_ref()].map(|stage| {
                        stage.map(|stage| stage.id()).filter(|id| stages.get(id).is_some_and(|held| !held.elsewhere))
                    });
                    frees.iter().any(Option::is_some).then_some((known.used, frees))
                }
            })
            .collect();
        oldest.sort_unstable_by_key(|(used, _)| *used);
        let mut dropped = HashSet::new();
        for (used, frees) in oldest {
            if free <= memory_bytes {
                break;
            }
            if frees == [None; 2] {
                free = free.saturating_sub(FAULT_BYTES);
            }
            for id in frees.into_iter().flatten() {
                if let Some(held) = stages.get_mut(&id) {
                    held.by -= 1;
                    if held.by == 0 {
                        free = free.saturating_sub(held.bytes);
                    }
                }
            }
            dropped.insert(used);
        }
        self.known.retain(|_, answers| {
            answers.retain(|known| !dropped.contains(&known.used));
            !answers.is_empty()
        });
    }
}

/// What a panic left behind is still a whole table: each change is one step.
fn lock<T: ?Sized>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Resolve cache entries to the same static names used by the shader readers.
mod field_name {
    use crate::translate::vertex_stages::CLASSIFICATIONS;

    // The signature serde's `with` asks for.
    #[allow(clippy::trivially_copy_pass_by_ref)]
    pub fn serialize<S: serde::Serializer>(value: &&'static str, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(value)
    }

    pub fn deserialize<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<&'static str, D::Error> {
        let name: String = serde::Deserialize::deserialize(deserializer)?;
        [super::DEFINITION_FIELD, "include file", "code"]
            .into_iter()
            .chain(CLASSIFICATIONS.iter().map(|&(_, field)| field))
            .chain(super::engine_shaders::ENGINE_SHADERS.iter().filter_map(|row| row.explicit))
            .find(|&field| field == name)
            .ok_or_else(|| serde::de::Error::custom("unknown cached shader field"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    /// `BABOON_SHADER_DUMP`'s writer: one file a source, named by its hash,
    /// written once.
    #[test]
    fn a_dump_holds_each_source_once() {
        let dir = std::env::temp_dir().join(format!("blam-shade-dump-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dump_source(&dir, "void main() {}\n");
        dump_source(&dir, "void main() {}\n");
        dump_source(&dir, "void main() { gl_Position = vec4(0.0); }\n");
        let mut written: Vec<String> = std::fs::read_dir(&dir).unwrap().map(|entry| std::fs::read_to_string(entry.unwrap().path()).unwrap()).collect();
        written.sort();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(written, ["void main() { gl_Position = vec4(0.0); }\n", "void main() {}\n"]);
    }

    const EFFECT: &str = "\
#include \"common.fxh\"
Texture2D base_map; SamplerState base_sampler;
float4 tint;
struct s_shared { float4 position : SV_Position; float2 uv : TEXCOORD0; };
s_shared world_vs(float4 position : POSITION, float2 uv : TEXCOORD0) { s_shared o; o.position = position; o.uv = uv; return o; }
float4 color_ps(s_shared i) : SV_Target0 { return base_map.Sample(base_sampler, i.uv) * tint * LEVEL; }
float4 dim_ps(s_shared i) : SV_Target0 { return tint * 0.5f; }
technique11 color {
    pass _default { SetPixelShader(CompileShader(ps_5_0, color_ps())); }
    pass world { SetVertexShader(CompileShader(vs_5_0, world_vs())); }
}
technique11 dim {
    pass _default { SetPixelShader(CompileShader(ps_5_0, dim_ps())); }
    pass world { SetVertexShader(CompileShader(vs_5_0, world_vs())); }
}
technique11 depth { pass world { SetVertexShader(CompileShader(vs_5_0, world_vs())); } }
";
    const SHADER: &str = "shaders\\a";
    const MAIN: &str = "data\\shaders\\material_shaders\\a.fx";
    const COMMON: &str = "data\\shaders\\material_shaders\\include\\common.fxh";

    fn embedded(file: &str) -> ShaderFile {
        ShaderFile::Embedded { shader: SHADER.to_owned(), file: file.to_owned() }
    }

    /// One material shader, and what a job read of it.
    struct Files {
        files: BTreeMap<ShaderFile, String>,
        read: Mutex<Vec<ShaderFile>>,
        unsaved: Option<ShaderFile>,
    }

    impl Files {
        fn new(effect: &str, common: Option<&str>) -> Arc<Self> {
            let mut files = BTreeMap::from([(embedded(""), format!("{MAIN}\n{COMMON}")), (embedded(MAIN), effect.to_owned())]);
            files.extend(common.map(|text| (embedded(COMMON), text.to_owned())));
            Arc::new(Self { files, read: Mutex::default(), unsaved: None })
        }

        fn at_level(level: &str) -> Arc<Self> {
            Self::new(EFFECT, Some(&format!("#define LEVEL {level}\n")))
        }

        fn was_read(&self) -> Vec<ShaderFile> {
            let mut read = lock(&self.read).clone();
            read.sort_unstable();
            read
        }
    }

    impl ShaderSources for Files {
        fn file(&self, file: &ShaderFile) -> Result<Arc<SourceText>, SourceError> {
            lock(&self.read).push(file.clone());
            self.files.get(file).map(|text| Arc::new(SourceText::of(text))).ok_or(SourceError::Missing)
        }

        fn may_persist(&self, file: &ShaderFile) -> bool {
            self.unsaved.as_ref() != Some(file)
        }
    }

    fn technique(name: &str) -> PassRequest {
        PassRequest::Technique {
            shader: SHADER.to_owned(),
            technique: name.to_owned(),
            vertex: VertexType::World,
            vertex_from: None,
            lod_bias: false,
            shared_samplers: None,
        }
    }

    fn in_memory() -> ShaderLibrary {
        ShaderLibrary::new(ShaderLibraryConfig::default())
    }

    #[test]
    fn halo3_and_odst_kit_fxaa_validate() {
        use blam_tags::game::GameId;
        use crate::hlsl::emit::Stage;
        use crate::hlsl::naga_check::naga_check;

        struct KitIncludes(PathBuf);

        impl ShaderSources for KitIncludes {
            fn file(&self, file: &ShaderFile) -> Result<Arc<SourceText>, SourceError> {
                let ShaderFile::Include(name) = file else { return Err(SourceError::Missing) };
                let path = self.0.join(format!("{}.hlsl_include", name.replace('\\', "/").to_ascii_lowercase()));
                let bytes = match std::fs::read(&path) {
                    Ok(bytes) => bytes,
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Err(SourceError::Missing),
                    Err(error) => return Err(SourceError::Unreadable(format!("{}: {error}", path.display()).into())),
                };
                let tag = blam_tags::TagFile::read_from_vec(bytes).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
                let data = tag.root().field("include file").unwrap().as_data().unwrap();
                Ok(Arc::new(SourceText::from_bytes(data)))
            }
        }

        let library = in_memory();
        for game in [GameId::Halo3, GameId::Halo3Odst] {
            let Some(tags) = blam_tags::test_kits::game_kit_tags(game) else { continue };
            let session = library.session(Arc::new(KitIncludes(tags)));
            let pass = session.pass(&PassRequest::Engine { shader: engine_shaders::HALO3_FXAA, case: 0 })
                .unwrap_or_else(|error| panic!("{game:?}: {error:?}"));
            let text = pass.fragment.as_ref().unwrap().source().text();
            assert_eq!(pass.interface.textures.len(), 1, "{game:?}");
            assert!(text.contains("textureLodOffset(") && !text.contains(" / vec2(textureSize("), "{game:?}: its neighbors are texel offsets\n{text}");
            naga_check(text, Stage::Pixel).unwrap_or_else(|error| panic!("{game:?}: {error}\n{text}"));
        }
    }

    /// Halo 4's engine shaders are the ones `rasterizer_globals` names: a mod
    /// that points a row at another shader draws that one, and a kit without
    /// the tag has none.
    #[test]
    fn a_halo4_engine_shader_is_the_one_rasterizer_globals_names() {
        struct Globals(Option<&'static str>);

        impl ShaderSources for Globals {
            fn file(&self, file: &ShaderFile) -> Result<Arc<SourceText>, SourceError> {
                match (file, self.0) {
                    (ShaderFile::Tag { group, field, .. }, Some(path)) if group == b"rasg" && *field == "explicit shaders[187]/explicit pixel shader" => {
                        Ok(Arc::new(SourceText::of(path)))
                    }
                    _ => Err(SourceError::Missing),
                }
            }
        }

        let request = PassRequest::Engine { shader: engine_shaders::HALO4_SCREEN_LIGHT, case: 0 };
        let fault = in_memory().session(Arc::new(Globals(Some("shaders\\modded\\light")))).pass(&request).expect_err("no such shader");
        assert!(
            matches!(&fault.why, ShaderFaultKind::MissingFile(ShaderFile::Embedded { shader, .. }) if shader == "shaders\\modded\\light"),
            "{:?}",
            fault.why
        );
        let fault = in_memory().session(Arc::new(Globals(None))).pass(&request).expect_err("no such shader");
        assert!(matches!(&fault.why, ShaderFaultKind::MissingFile(ShaderFile::Tag { group, .. }) if group == b"rasg"), "{:?}", fault.why);
    }

    fn on_disk(folder: &std::path::Path) -> ShaderLibrary {
        ShaderLibrary::new(ShaderLibraryConfig { folder: Some(folder.to_owned()), ..ShaderLibraryConfig::default() })
    }

    #[test]
    fn two_jobs_translate_a_pass_once_and_read_the_same_files() {
        let library = in_memory();
        let (first, second) = (Files::at_level("2.0f"), Files::at_level("2.0f"));
        let made = library.session(first.clone()).pass(&technique("color")).unwrap();
        let found = library.session(second.clone()).pass(&technique("color")).unwrap();
        assert!(Arc::ptr_eq(&made, &found));
        assert_eq!((library.stats().translated, library.stats().from_memory), (1, 1));
        assert_eq!(first.was_read(), second.was_read());
        assert_eq!(second.was_read(), [embedded(""), embedded(MAIN), embedded(COMMON)], "each once");
        assert_eq!(*made.unknown, ["tint"].map(Box::<str>::from));
        assert_eq!((made.family, made.scope), (ConstantFamily::Halo4, PassScope::Surface));
    }

    #[test]
    fn a_job_asks_the_library_once() {
        let library = in_memory();
        let session = library.session(Files::at_level("2.0f"));
        let first = session.pass(&technique("color")).unwrap();
        assert!(Arc::ptr_eq(&first, &session.pass(&technique("color")).unwrap()));
        assert!(Arc::ptr_eq(&first.interface, &session.reflect(&technique("color")).unwrap()));
        assert_eq!(library.stats().asked, 1);
    }

    #[test]
    fn cold_reflection_gets_the_layout_without_retaining_translated_text() {
        let library = in_memory();
        let files = Files::at_level("2.0f");
        let session = library.session(files.clone());
        let request = technique("color");
        let interface = session.reflect(&request).unwrap();
        assert!(Arc::ptr_eq(&interface, &session.reflect(&request).unwrap()));
        assert_eq!(library.stats(), LibraryStats::default());
        let made = session.pass(&request).unwrap();
        assert_eq!(made.interface, interface);
        assert_eq!(files.was_read(), [embedded(""), embedded(MAIN), embedded(COMMON)]);
        assert_eq!(library.stats().texts, 2);
    }

    #[test]
    fn an_unsaved_include_makes_another_text_and_the_saved_one_is_found_again() {
        let library = in_memory();
        let pass = |level: &str| library.session(Files::at_level(level)).pass(&technique("color")).unwrap();
        let saved = pass("2.0f");
        let edited = pass("3.0f");
        assert_ne!(saved.fragment.as_ref().unwrap().id(), edited.fragment.as_ref().unwrap().id());
        assert!(Arc::ptr_eq(&saved.vertex, &edited.vertex), "the vertex stage does not read it");
        assert!(Arc::ptr_eq(&saved, &pass("2.0f")));
        assert_eq!(library.stats().translated, 2);
    }

    #[test]
    fn passes_share_their_vertex_stage_whatever_is_drawn_with_it() {
        let session = in_memory().session(Files::at_level("2.0f"));
        let [color, dim, depth] = ["color", "dim", "depth"].map(|name| session.pass(&technique(name)).unwrap());
        assert!(Arc::ptr_eq(&color.vertex, &dim.vertex) && Arc::ptr_eq(&color.vertex, &depth.vertex));
        assert!(depth.fragment.is_none());
        assert_eq!(session.pass(&technique("none")).unwrap_err().why, ShaderFaultKind::NoSuchEntry);
        assert_eq!(*session.techniques(SHADER).unwrap(), ["color", "dim", "depth"].map(Box::<str>::from));
    }

    #[test]
    fn a_broken_shader_is_tried_again_when_a_file_changes() {
        let library = in_memory();
        let fault = |files: Arc<Files>| library.session(files).pass(&technique("color")).unwrap_err();
        let missing = fault(Files::new(EFFECT, None));
        assert_eq!(missing.why, ShaderFaultKind::MissingFile(embedded(COMMON)));
        assert!(Arc::ptr_eq(&missing, &fault(Files::new(EFFECT, None))));
        assert_eq!(library.stats().translated, 1, "it is not tried again");
        assert!(library.session(Files::at_level("2.0f")).pass(&technique("color")).is_ok());
        assert!(matches!(fault(Files::new("float4 broken(", Some(""))).why, ShaderFaultKind::Translate(_)));
    }

    #[test]
    fn the_number_of_workers_changes_nothing() {
        let requests: Vec<PassRequest> = ["color", "dim", "depth", "none", "color"].map(technique).into();
        let answers = |threads: usize| {
            let library = in_memory();
            let session = library.session(Files::at_level("2.0f"));
            let answers = session.passes(&requests, threads);
            assert_eq!(library.stats().asked, 4);
            format!("{answers:?}")
        };
        let one = answers(1);
        assert_eq!(one, answers(2));
        assert_eq!(one, answers(8));
        assert!(in_memory().session(Files::at_level("1")).passes(&[], 8).is_empty());
    }

    #[test]
    fn a_kept_pass_is_the_one_that_was_made() {
        let folder = blam_tags::test_kits::TempDir::new("shader_library_kept");
        let requests = ["color", "dim", "depth", "none"].map(technique);
        let library = on_disk(&folder);
        let session = library.session(Files::at_level("2.0f"));
        let made = format!("{:?}", session.passes(&requests, 1));
        let names = session.techniques(SHADER).unwrap();
        // The last holders gone, everything is written.
        drop((session, library));

        let library = on_disk(&folder);
        let mut files = Files::at_level("2.0f");
        Arc::get_mut(&mut files).unwrap().files.insert(ShaderFile::Kit("unrelated.hlsl".to_owned()), "new text".to_owned());
        let session = library.session(files.clone());
        assert_eq!(format!("{:?}", session.passes(&requests, 1)), made);
        assert_eq!(session.techniques(SHADER).unwrap(), names);
        assert_eq!((library.stats().from_disk, library.stats().translated), (4, 0));
        assert_eq!(files.was_read(), [embedded(""), embedded(MAIN), embedded(COMMON)], "a hit reads what a translation reads");
        assert!(library.session(Files::at_level("3.0f")).pass(&technique("color")).is_ok());
        assert_eq!(library.stats().translated, 1, "same-size source replacement misses");
        let restored = library.session(Files::at_level("2.0f")).pass(&technique("color")).unwrap();
        assert!(Arc::ptr_eq(&restored, &session.pass(&technique("color")).unwrap()));
        assert_eq!(library.stats().translated, 1, "undo reuses the old contents");
    }

    #[test]
    fn an_unsaved_dependency_is_not_written_to_the_shared_cache() {
        let folder = blam_tags::test_kits::TempDir::new("shader_library_unsaved");
        let request = technique("color");
        let mut edited = Files::at_level("3.0f");
        Arc::get_mut(&mut edited).unwrap().unsaved = Some(embedded(COMMON));
        let library = on_disk(&folder);
        let pass = library.session(edited).pass(&request).unwrap();
        drop(library);

        let library = on_disk(&folder);
        let saved = library.session(Files::at_level("3.0f")).pass(&request).unwrap();
        assert_eq!(saved.fragment.as_ref().unwrap().id(), pass.fragment.as_ref().unwrap().id());
        assert_eq!((library.stats().from_disk, library.stats().translated), (0, 1));
        drop(library);

        let library = on_disk(&folder);
        library.session(Files::at_level("3.0f")).pass(&request).unwrap();
        assert_eq!((library.stats().from_disk, library.stats().translated), (1, 0));
    }

    #[test]
    fn renaming_an_include_updates_the_files_replayed_on_a_hit() {
        let folder = blam_tags::test_kits::TempDir::new("shader_library_rename");
        let request = technique("color");
        let library = on_disk(&folder);
        library.session(Files::at_level("2.0f")).pass(&request).unwrap();
        drop(library);

        let make_renamed = || {
            let mut renamed = Files::new(&EFFECT.replace("common.fxh", "renamed.fxh"), None);
            let renamed_file = embedded("data\\shaders\\material_shaders\\include\\renamed.fxh");
            let files = &mut Arc::get_mut(&mut renamed).unwrap().files;
            files.insert(embedded(""), format!("{MAIN}\ndata\\shaders\\material_shaders\\include\\renamed.fxh"));
            files.insert(renamed_file, "#define LEVEL 2.0f\n".into());
            renamed
        };
        let library = on_disk(&folder);
        let renamed = make_renamed();
        library.session(renamed.clone()).pass(&request).unwrap();
        assert_eq!((library.stats().from_disk, library.stats().translated), (0, 1));
        assert!(!renamed.was_read().contains(&embedded(COMMON)));
        drop(library);

        let library = on_disk(&folder);
        let warm = make_renamed();
        library.session(warm.clone()).pass(&request).unwrap();
        assert_eq!((library.stats().from_disk, library.stats().translated), (1, 0));
        assert_eq!(warm.was_read(), renamed.was_read());
    }

    #[test]
    fn classic_and_templated_passes_reuse_disk_records() {
        use crate::shader_compiler::shader_compiler_gen3::entry_functions;
        use crate::shader_compiler::shader_define_gen3::CompiledDefinition;
        let folder = blam_tags::test_kits::TempDir::new("shader_library_dialects");
        let mut sources = BTreeMap::new();
        let ce = ShaderFile::Kit("shaders\\fx\\cache.psh".to_owned());
        let h2 = ShaderFile::Kit("shaders\\cache.psh".to_owned());
        sources.insert(ce, "float4 main() { return float4(0.0, 0.0, 0.0, 1.0); }".to_owned());
        sources.insert(
            ShaderFile::Kit("shaders\\vsh\\model_fogged.vsh".to_owned()),
            "float4 main(float4 position : POSITION0) : SV_POSITION { return position; }".to_owned(),
        );
        let name = "rasterizer\\vertex_shaders_dx9\\transparent_generic_default".to_owned();
        sources.insert(
            ShaderFile::Tag { group: *b"vrtx", name, field: "geometry classifications dx11[1]/code" },
            "float4 main(float4 position : POSITION0) : SV_POSITION { return position; }".to_owned(),
        );
        sources.insert(h2.clone(), "float4 main() : COLOR { return float4(0.0, 0.0, 0.0, 1.0); }".to_owned());
        let mut requests = vec![
            PassRequest::Halo1 { vertex: Halo1Vertex::Model, file: "cache.psh".into(), entry: "main".into(), alpha_reference: None },
            PassRequest::Halo2 { vertex: Halo2Vertex::Rigid, file: h2, cases: Box::default(), alpha_test: None, og_xbox_mip_slots: 0, depth_target: false },
        ];
        for (dialect, definition) in [(Gen3Dialect::Halo3, "shaders\\cache_h3"), (Gen3Dialect::Reach, "shaders\\cache_reach")] {
            let entry = "static_per_pixel";
            let source_file = "cache_fixture.fx";
            let definition_text = serde_json::to_string(&CompiledDefinition {
                source_file: source_file.to_owned(),
                entry_points: vec![entry.to_owned()],
                ..Default::default()
            }).unwrap();
            sources.insert(ShaderFile::Tag { group: *b"rmdf", name: definition.to_owned(), field: DEFINITION_FIELD }, definition_text);
            let (vertex, pixel) = entry_functions(dialect, entry);
            let include = crate::shader_compiler::shader_include_gen3::include_tag(dialect, source_file);
            sources.insert(ShaderFile::Include(include), format!(
                "float4 {vertex}(float4 position : POSITION) : SV_Position {{ return position; }}\n\
                 float4 {pixel}() : SV_Target0 {{ return float4(0.0, 0.0, 0.0, 1.0); }}"
            ));
            requests.push(PassRequest::Method {
                dialect, definition: definition.to_owned(), options: Box::default(), entry: entry.into(),
                vertex: VertexType::World, own_albedo: false, lod_bias: false, shared_samplers: None,
            });
        }
        let make_sources = || Arc::new(Files { files: sources.clone(), read: Mutex::default(), unsaved: None });
        let library = on_disk(&folder);
        let cold = make_sources();
        let answers = library.session(cold.clone()).passes(&requests, 1);
        assert!(answers.iter().all(Result::is_ok), "{answers:?}");
        drop(library);

        let library = on_disk(&folder);
        let warm = make_sources();
        assert_eq!(format!("{:?}", library.session(warm.clone()).passes(&requests, 1)), format!("{answers:?}"));
        assert_eq!((library.stats().from_disk, library.stats().translated), (requests.len() as u64, 0));
        assert_eq!(cold.was_read(), warm.was_read());
    }

    #[test]
    fn a_pass_populates_the_technique_index_for_another_job() {
        let folder = blam_tags::test_kits::TempDir::new("shader_library_technique_index");
        let library = on_disk(&folder);
        let session = library.session(Files::at_level("2.0f"));
        let first = session.pass(&technique("0")).unwrap();
        assert!(Arc::ptr_eq(&first.vertex, &session.pass(&technique("color")).unwrap().vertex));
        drop((session, library));

        let library = on_disk(&folder);
        let files = Files::at_level("2.0f");
        let session = library.session(files.clone());
        // No pass with this name was stored. Its absence is known from the
        // saved technique list, which is checked against this job's files.
        assert_eq!(session.pass(&technique("other")).unwrap_err().why, ShaderFaultKind::NoSuchEntry);
        assert_eq!(files.was_read(), [embedded(""), embedded(MAIN), embedded(COMMON)]);

        let words = EFFECT.replace("technique11 color", "technique11 other");
        let edited = library.session(Files::new(&words, Some("#define LEVEL 2.0f\n")));
        assert!(edited.pass(&technique("other")).is_ok());
    }

    #[test]
    fn a_trim_drops_what_nobody_holds() {
        let library = in_memory();
        let pass = |level: &str| library.session(Files::at_level(level)).pass(&technique("color")).unwrap();
        let held = pass("1.0f");
        drop((pass("2.0f"), pass("3.0f")));
        assert_eq!(library.stats().texts, 4, "one vertex stage, three fragment stages");
        library.trim(usize::MAX);
        assert_eq!(library.stats().texts, 4);
        library.trim(0);
        assert_eq!(library.stats().texts, 2);
        assert!(Arc::ptr_eq(&held, &pass("1.0f")));
        assert_eq!(library.stats().translated, 3);
        pass("2.0f");
        assert_eq!(library.stats().translated, 4, "it had to be made again");
    }

    #[test]
    fn a_pass_of_too_many_textures_asks_which_share_a_sampler() {
        let textures = 17;
        let declared: Vec<String> = (0..textures).map(|at| format!("Texture2D t{at};\n")).collect();
        let samples: Vec<String> = (0..textures).map(|at| format!("t{at}.Sample(s, uv)")).collect();
        let effect = format!(
            "SamplerState s;\n{}\
             float4 many_ps(float2 uv : TEXCOORD0) : SV_Target0 {{ return {}; }}\n\
             void many_vs(float4 at : POSITION, out float4 position : SV_Position, out float2 uv : TEXCOORD0) {{ position = at; uv = at.xy; }}\n\
             technique11 many {{ pass world {{ SetVertexShader(CompileShader(vs_5_0, many_vs())); SetPixelShader(CompileShader(ps_5_0, many_ps())); }} }}\n",
            declared.concat(),
            samples.join(" + ")
        );
        let session = in_memory().session(Files::new(&effect, None));
        let mut request = technique("many");
        let fault = session.pass(&request).expect_err("no such shader");
        let ShaderFaultKind::TooManySamplers { interface } = &fault.why else { panic!("{fault:?}") };
        assert_eq!(interface.textures.len(), textures);
        assert!(Arc::ptr_eq(interface, &session.reflect(&request).unwrap()));
        let PassRequest::Technique { shared_samplers, .. } = &mut request else { unreachable!() };
        *shared_samplers = Some(vec![0; textures].into());
        assert_eq!(session.pass(&request).unwrap().interface.samplers.len(), 1);
    }

    /// A render method's pass is told apart by the samplers it shares, as a
    /// technique's is.
    #[test]
    fn the_shared_samplers_of_a_render_method_are_in_its_key() {
        let method = |shared: Option<&[u8]>| PassRequest::Method {
            dialect: Gen3Dialect::Halo3,
            definition: r"shaders\shader".to_owned(),
            options: Box::default(),
            entry: "static_per_pixel".into(),
            vertex: VertexType::World,
            own_albedo: false,
            lod_bias: false,
            shared_samplers: shared.map(Box::from),
        };
        assert_eq!(method(None).key(), method(None).key());
        assert_ne!(method(None).key(), method(Some(&[0, 0])).key());
        assert_ne!(method(Some(&[0, 1])).key(), method(Some(&[0, 0])).key());
    }

    #[test]
    fn a_request_equals_itself_and_no_alpha_test_is_a_test_against_nothing() {
        let halo1 = |alpha_reference| PassRequest::Halo1 {
            vertex: Halo1Vertex::Model,
            file: "a.fx".to_owned(),
            entry: "main".to_owned(),
            alpha_reference,
        };
        assert_eq!(halo1(None), halo1(Some(0)));
        assert_ne!(halo1(None), halo1(Some(0.5_f32.to_bits())));
        assert!(halo1(None).disk_key().is_some());
        assert_eq!(halo1(None).disk_key(), halo1(Some(0)).disk_key());
        assert_ne!(halo1(None).disk_key(), halo1(Some(0.5_f32.to_bits())).disk_key());
        let halo2 = |reference| PassRequest::Halo2 {
            vertex: Halo2Vertex::Rigid,
            file: ShaderFile::Kit("a.psh".to_owned()),
            cases: Box::default(),
            alpha_test: Some(AlphaTest { compare: AlphaCompare::Greater, reference }),
            og_xbox_mip_slots: 0,
            depth_target: false,
        };
        assert_eq!(halo2(f32::NAN), halo2(f32::NAN));
        assert_ne!(halo2(0.0), halo2(0.5));
        let mut biased = halo2(0.0);
        if let PassRequest::Halo2 { og_xbox_mip_slots, .. } = &mut biased {
            *og_xbox_mip_slots = 1;
        }
        assert_ne!(halo2(0.0), biased);
        assert_ne!(halo2(0.0).disk_key(), biased.disk_key());
    }

    #[test]
    fn only_a_screen_vertex_shader_makes_a_screen_pass_of_a_classic_one() {
        let halo1 = |file: &str| PassRequest::Halo1 {
            vertex: Halo1Vertex::Kit(file.to_owned()),
            file: "a.fx".to_owned(),
            entry: "main".to_owned(),
            alpha_reference: None,
        };
        assert_eq!(halo1("shaders\\vsh\\Screen.vsh").scope(), PassScope::Screen);
        assert_eq!(halo1("transparent_plasma_m.vsh").scope(), PassScope::Surface);
        let name = "rasterizer\\vertex_shaders_dx9\\lightmap_dynamic".to_owned();
        let vertex = Halo2Vertex::Translated(ShaderFile::Tag { group: *b"vrtx", name, field: "geometry classifications dx11[1]/code" });
        let halo2 = PassRequest::Halo2 { vertex, file: ShaderFile::Kit("a.psh".to_owned()), cases: Box::default(), alpha_test: None, og_xbox_mip_slots: 0, depth_target: false };
        assert_eq!(halo2.scope(), PassScope::Surface);
    }

    #[test]
    fn a_particles_model_is_told_by_the_vertex_pass_it_takes() {
        let from = |name: &str| {
            let mut request = technique("_default");
            if let PassRequest::Technique { vertex_from, .. } = &mut request {
                *vertex_from = Some(name.to_owned());
            }
            request.scope()
        };
        assert_eq!(from(PARTICLE_MODEL), PassScope::ParticleModel);
        assert_eq!(from("particle"), PassScope::Surface);
        assert_eq!(technique("_default").scope(), PassScope::Surface);
    }

    #[test]
    fn a_hash_tells_apart_what_a_text_ends_with_and_where_it_ends() {
        let of = |texts: &[&str]| {
            let mut hasher = ContentHasher::default();
            texts.iter().for_each(|text| hasher.write(text.as_bytes()));
            hasher.finish()
        };
        let all = [of(&[]), of(&[""]), of(&["", ""]), of(&["ab", "c"]), of(&["a", "bc"]), of(&["abc"]), of(&["abc\0"]), of(&["0123456789abcdef"]), of(&["0123456789abcdef", ""])];
        assert_eq!(all.iter().collect::<HashSet<_>>().len(), all.len());
        assert_eq!(ContentHash::of(b"abc"), of(&["abc"]));
        let hash = ContentHash::of(b"abc");
        assert_eq!(serde_json::from_str::<ContentHash>(&serde_json::to_string(&hash).unwrap()).unwrap(), hash);
    }

    #[test]
    fn a_source_text_is_there_once_and_without_what_no_shader_reads() {
        let text = SourceText::from_bytes(b"float a;\r\nfloat b;\r\n\0");
        assert_eq!(&*text.text, "float a;\nfloat b;\n");
        assert!(Arc::ptr_eq(&text.text, &SourceText::of("float a;\nfloat b;\n").text));
    }

    #[test]
    fn a_file_in_a_tag_field_reads_back_from_a_list() {
        let seen = FileSeen {
            file: ShaderFile::Tag { group: *b"rmdf", name: "shaders\\shader".to_owned(), field: DEFINITION_FIELD },
            hash: Some(ContentHash::of(b"a")),
        };
        let text = serde_json::to_string(&seen).unwrap();
        assert_eq!(serde_json::from_str::<FileSeen>(&text).unwrap(), seen);
    }

    /// Two questions are worked on at once: holding the right to answer one
    /// keeps nobody from the other; only the same question waits for its
    /// answer.
    #[test]
    fn different_questions_are_made_at_the_same_time() {
        let store: Store<String, str> = Store::default();
        let fits = |_: &FileList| true;
        let Err(first) = store.find(&"a".to_owned(), &fits) else { panic!("nothing is known yet") };
        let Err(second) = store.find(&"b".to_owned(), &fits) else { panic!("nothing is known yet") };
        assert_eq!(lock(&store.table).asked.len(), 2, "both are at work");
        drop((first, second));
        assert!(lock(&store.table).asked.is_empty());
    }
}
