//! What the renderer asks of its host: how a load reads tags (the host's
//! instance table and open documents), and the few things only the host
//! does — loading an object as its object view loads one, resolving a
//! model's materials through its editor caches, posing a Halo 2 object at
//! rest through its animation player.
//!
//! There is no installed host: whoever starts a load or a draw passes a
//! [`Host`] handle (Baboon its own; the engine's tests `test_host`), and it
//! travels with the load: in each loader's state ([`RenderLoader::host`])
//! and in a level's [`LevelSource`](crate::render::views::render_player_view::LevelSource).
//! [`EngineHost`] reads each source's files directly, loads objects, decodes
//! their animations and resolves their materials as the engine does
//! ([`crate::objects::object_load`],
//! [`crate::render_methods::render_method_resolve`]), and refuses what only a
//! host does (posing a Halo 2 object by its animation player).
//!
//! Every loader the renderer reads through is made by [`loader_for`]: the
//! host's [`TagLoader`] with the renderer's per-load state ([`LoadState`]) as
//! its host state, which [`RenderLoader`] reads back: the host, the source,
//! the kit's root, the game's gen3 rules and the material resolver's caches.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use blam_sim::game::game_rules::SimRules;
use blam_sim::game::game_rules_gen3::Gen3Rules;
use blam_sim::models::models::{RenderModelMaterial, RenderModelVertex};
use blam_sim::objects::object_rest_pose_halo2::{GroundRay, Halo2RestPose};
use blam_sim::tag_files::BackendTags;
use blam_sim::tag_files::load_documents::LoadDocuments;
use blam_sim::tag_files::object_load::{HostObject, ObjectHost, ObjectLoadSettings};
use blam_sim::tag_files::tag_reads::TagReads;
use blam_sim::tag_files::tag_loader::TagLoader;
use blam_tags::TagFile;
use blam_tags::game::GameId;
use blam_tags::tag_file_backends::{TagEntry, TagSource};
use blam_tags::text::TagNameIndex;

use crate::rasterizer::rasterizer_shader_definitions::ResolveCaches;
use crate::render_methods::render_method_submit::ResolvedMaterial;

/// A Halo 2 object posed at rest ([`RenderHost::rest_skinning`]).
#[derive(Debug, Clone, Default)]
pub struct RestSkinning {
    /// Three rows per render-model node (`world × inverse bind`).
    pub rows: Vec<[f32; 4]>,
    /// The clip (or overlays) laid.
    pub clip: String,
    pub frame: f32,
}

/// What the renderer asks of its host (module doc). Its tag reads
/// ([`TagReads`]: a tag as the host's export reads it, the definitions
/// folder) are the simulation's, which the loads it hands objects to read
/// through.
pub trait RenderHost: TagReads + Send + Sync {
    /// A loader over `source`: the host's instance table, definitions and
    /// rules, Game Shaders as `game_shaders` says. [`loader_for`] adds the
    /// renderer's state.
    fn loader(&self, source: &TagSource, game_shaders: bool) -> TagLoader {
        engine_loader(source, game_shaders)
    }

    /// `game`'s gen3 rules for a load of `source`.
    fn gen3_rules(&self, game: Option<GameId>) -> Gen3Rules {
        Gen3Rules::of_game(game)
    }

    /// The loose kit folder `tags`'s tags as the level readers read them
    /// (the host's open documents in place of their files).
    fn loose_tags(&self, tags: &Path, game: GameId, definitions: &Path) -> BackendTags {
        BackendTags::kit_folder(game, tags, definitions)
    }

    /// `source`'s tags as the level readers read them (the host's open
    /// documents in place of their files).
    fn source_tags(&self, source: TagSource, game: GameId, definitions: &Path) -> BackendTags {
        BackendTags::new(Arc::new(source), game, definitions)
    }

    /// The object `tag` (listed as `entry`) loaded as the host's object view
    /// loads it ([`EngineHost`]'s: the engine's load,
    /// [`crate::objects::object_load`]).
    fn load_object(
        &self,
        tag: &TagFile,
        entry: &TagEntry,
        names: &TagNameIndex,
        source: &TagSource,
        settings: &ObjectLoadSettings,
    ) -> Result<Arc<dyn HostObject>, String>;

    /// `reference`'s tag through the host's shared parse (Baboon's tag
    /// store, where every reader of a tag shares one parse): what the texture
    /// cache's bursts read bitmaps through
    /// ([`crate::cache::texture_cache_burst_tags`]). With no store of its
    /// own, read from `source`'s backend ([`backend_tag`]).
    fn read_shared_tag(&self, source: &TagSource, reference: &str, extension: &str, group: [u8; 4]) -> Result<Arc<TagFile>, String> {
        backend_tag(source, reference, extension, group)
    }

    /// `materials` resolved through `reader`, sharing `caches`
    /// ([`crate::render_methods::render_method_resolve`]).
    fn resolve_model_textures(&self, reader: &TagLoader, caches: &mut ResolveCaches, materials: &[RenderModelMaterial]) -> Vec<ResolvedMaterial> {
        crate::render_methods::render_method_resolve::resolve_model_textures_with(reader, caches, materials)
    }

    /// Halo 2: `object` (of `tag`, listed as `entry`, shown in variant
    /// `variant`) posed by `rest`'s clip through the host's player.
    #[allow(clippy::too_many_arguments)]
    fn rest_skinning(
        &self,
        source: &TagSource,
        entry: &TagEntry,
        tag: &TagFile,
        object: &dyn HostObject,
        variant: Option<usize>,
        rest: &Halo2RestPose,
    ) -> Result<RestSkinning, String> {
        let _ = (source, entry, tag, object, variant);
        Err(format!("{}: no host to pose objects", rest.key()))
    }

    /// Halo 2: [`Self::rest_skinning`] for a vehicle, laying its overlays at
    /// rest (its suspensions cast by `ground` from `transform`).
    #[allow(clippy::too_many_arguments)]
    fn vehicle_rest_skinning(
        &self,
        source: &TagSource,
        entry: &TagEntry,
        tag: &TagFile,
        object: &dyn HostObject,
        variant: Option<usize>,
        rest: &Halo2RestPose,
        transform: &[f32; 12],
        ground: &mut dyn FnMut([f32; 3], [f32; 3]) -> GroundRay,
    ) -> Result<RestSkinning, String> {
        let _ = (source, entry, tag, object, variant, transform, ground);
        Err(format!("{}: no host to pose objects", rest.key()))
    }

    /// The animations the object listed as `entry` plays, as the host's
    /// player lists them.
    fn list_model_animations(&self, source: &TagSource, entry: &TagEntry) -> Result<Vec<blam_sim::animations::animation_playback::PreviewAnimationEntry>, String> {
        blam_sim::tag_files::object_load::list_model_animations(self, source, entry)
    }

    /// Animation `index` of the object listed as `entry`, decoded with
    /// `layers` held over it, as the host's player decodes it.
    fn decode_held_animation(
        &self,
        source: &TagSource,
        entry: &TagEntry,
        index: usize,
        layers: &[blam_sim::units::unit_animation::PoseLayer],
    ) -> Result<blam_sim::animations::animation_pose::DecodedAnimationPose, String> {
        blam_sim::tag_files::object_load::decode_held_animation(self, source, entry, index, layers)
    }

    /// `overlays` (animation index, ratio) laid at rest over the object's
    /// default pose.
    fn decode_overlays_at_rest(
        &self,
        source: &TagSource,
        entry: &TagEntry,
        overlays: &[(usize, f32)],
    ) -> Result<blam_sim::animations::animation_pose::DecodedAnimationPose, String> {
        blam_sim::tag_files::object_load::decode_overlays_at_rest(self, source, entry, overlays)
    }

    /// Frame `frame` of overlay animation `index` laid over `frames`
    /// (nodes named by `skeleton_names`).
    fn lay_overlay_frame(
        &self,
        source: &TagSource,
        entry: &TagEntry,
        index: usize,
        frame: usize,
        skeleton_names: &[String],
        frames: &mut [Vec<blam_sim::animations::animation_pose::PreviewNodeTransform>],
    ) -> Result<(), String> {
        blam_sim::tag_files::object_load::lay_overlay_frame(self, source, entry, index, frame, skeleton_names, frames)
    }

    /// A fresh load identity, from the same counter as the host's object
    /// loads ([`HostObject::geometry_id`]).
    fn next_geometry_id(&self) -> u64 {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }

    /// The batches of `object` shown in `variant`, as the host's object view
    /// selects them.
    fn visible_batches(&self, object: &dyn HostObject, variant: Option<usize>) -> Vec<usize> {
        let _ = variant;
        (0..object.object().model.batches.len()).collect()
    }

    /// `vertices` placed by `rows` (positions and tangent frame), and their
    /// bounds.
    fn skin_vertices(&self, vertices: &[RenderModelVertex], rows: &[[f32; 4]]) -> (Vec<RenderModelVertex>, [f32; 3], [f32; 3]) {
        let _ = rows;
        (vertices.to_vec(), [0.0; 3], [0.0; 3])
    }
}

/// A host as the simulation's object host: loaders the renderer makes
/// ([`loader_for`]), objects loaded as the host loads them.
pub struct RenderObjects<'h>(pub &'h Host);

impl TagReads for RenderObjects<'_> {
    fn read_tag(&self, source: &TagSource, reference: &str, extension: &str, group: [u8; 4]) -> anyhow::Result<TagFile> {
        self.0.read_tag(source, reference, extension, group)
    }

    fn definitions_root(&self) -> PathBuf {
        self.0.definitions_root()
    }
}

impl ObjectHost for RenderObjects<'_> {
    fn loader(&self, source: &TagSource, game_shaders: bool) -> TagLoader {
        loader_for(self.0, source, game_shaders)
    }

    fn load_object(
        &self,
        tag: &TagFile,
        entry: &TagEntry,
        names: &TagNameIndex,
        source: &TagSource,
        settings: &ObjectLoadSettings,
    ) -> Result<Arc<dyn HostObject>, String> {
        self.0.load_object(tag, entry, names, source, settings)
    }
}

/// No host: each source's own files, the engine's loads, nothing only a
/// host does.
pub struct EngineHost;

impl TagReads for EngineHost {}

impl RenderHost for EngineHost {
    fn load_object(
        &self,
        tag: &TagFile,
        entry: &TagEntry,
        names: &TagNameIndex,
        source: &TagSource,
        settings: &ObjectLoadSettings,
    ) -> Result<Arc<dyn HostObject>, String> {
        crate::objects::object_load::load_host_object(&Host::engine(), tag, entry, names, source, settings)
    }
}

/// The renderer's host as its callers pass it (module doc): shared, cheap
/// to clone, reached as the [`RenderHost`] it holds.
#[derive(Clone)]
pub struct Host(Arc<dyn RenderHost>);

impl Host {
    /// A handle on `host`.
    pub fn new(host: impl RenderHost + 'static) -> Self {
        Self(Arc::new(host))
    }

    /// The engine's own host ([`EngineHost`]).
    pub fn engine() -> Self {
        Self::new(EngineHost)
    }

    /// This host for one load: what the load reads through it comes from the
    /// copies `documents` holds first, as the load's own [`BackendTags`]
    /// reads them.
    pub fn for_load(&self, documents: LoadDocuments) -> Self {
        Self::new(LoadHost { host: self.clone(), documents })
    }
}

/// A host for one load ([`Host::for_load`]). Every reader it makes, and
/// every tag it reads itself, takes the load's copies in place of the store,
/// so the scene is built from the same tags as the level. An object the host
/// loads its own way ([`RenderHost::load_object`]) reads as that host does.
struct LoadHost {
    host: Host,
    documents: LoadDocuments,
}

impl TagReads for LoadHost {
    fn read_tag(&self, source: &TagSource, reference: &str, extension: &str, group: [u8; 4]) -> anyhow::Result<TagFile> {
        match self.documents.read(extension, reference) {
            Some(read) => read.map(Arc::unwrap_or_clone).map_err(anyhow::Error::msg),
            None => self.host.read_tag(source, reference, extension, group),
        }
    }

    fn definitions_root(&self) -> PathBuf {
        self.host.definitions_root()
    }
}

impl RenderHost for LoadHost {
    fn loader(&self, source: &TagSource, game_shaders: bool) -> TagLoader {
        self.host.loader(source, game_shaders).with_load_documents(self.documents.clone())
    }

    fn gen3_rules(&self, game: Option<GameId>) -> Gen3Rules {
        self.host.gen3_rules(game)
    }

    fn loose_tags(&self, tags: &Path, game: GameId, definitions: &Path) -> BackendTags {
        self.host.loose_tags(tags, game, definitions).with_load_documents(self.documents.clone())
    }

    fn source_tags(&self, source: TagSource, game: GameId, definitions: &Path) -> BackendTags {
        self.host.source_tags(source, game, definitions).with_load_documents(self.documents.clone())
    }

    fn load_object(
        &self,
        tag: &TagFile,
        entry: &TagEntry,
        names: &TagNameIndex,
        source: &TagSource,
        settings: &ObjectLoadSettings,
    ) -> Result<Arc<dyn HostObject>, String> {
        self.host.load_object(tag, entry, names, source, settings)
    }

    fn read_shared_tag(&self, source: &TagSource, reference: &str, extension: &str, group: [u8; 4]) -> Result<Arc<TagFile>, String> {
        match self.documents.read(extension, reference) {
            Some(read) => read.map_err(|error| error.to_string()),
            None => self.host.read_shared_tag(source, reference, extension, group),
        }
    }

    fn resolve_model_textures(&self, reader: &TagLoader, caches: &mut ResolveCaches, materials: &[RenderModelMaterial]) -> Vec<ResolvedMaterial> {
        self.host.resolve_model_textures(reader, caches, materials)
    }

    fn rest_skinning(
        &self,
        source: &TagSource,
        entry: &TagEntry,
        tag: &TagFile,
        object: &dyn HostObject,
        variant: Option<usize>,
        rest: &Halo2RestPose,
    ) -> Result<RestSkinning, String> {
        self.host.rest_skinning(source, entry, tag, object, variant, rest)
    }

    fn vehicle_rest_skinning(
        &self,
        source: &TagSource,
        entry: &TagEntry,
        tag: &TagFile,
        object: &dyn HostObject,
        variant: Option<usize>,
        rest: &Halo2RestPose,
        transform: &[f32; 12],
        ground: &mut dyn FnMut([f32; 3], [f32; 3]) -> GroundRay,
    ) -> Result<RestSkinning, String> {
        self.host.vehicle_rest_skinning(source, entry, tag, object, variant, rest, transform, ground)
    }

    fn list_model_animations(&self, source: &TagSource, entry: &TagEntry) -> Result<Vec<blam_sim::animations::animation_playback::PreviewAnimationEntry>, String> {
        self.host.list_model_animations(source, entry)
    }

    fn decode_held_animation(
        &self,
        source: &TagSource,
        entry: &TagEntry,
        index: usize,
        layers: &[blam_sim::units::unit_animation::PoseLayer],
    ) -> Result<blam_sim::animations::animation_pose::DecodedAnimationPose, String> {
        self.host.decode_held_animation(source, entry, index, layers)
    }

    fn decode_overlays_at_rest(
        &self,
        source: &TagSource,
        entry: &TagEntry,
        overlays: &[(usize, f32)],
    ) -> Result<blam_sim::animations::animation_pose::DecodedAnimationPose, String> {
        self.host.decode_overlays_at_rest(source, entry, overlays)
    }

    fn lay_overlay_frame(
        &self,
        source: &TagSource,
        entry: &TagEntry,
        index: usize,
        frame: usize,
        skeleton_names: &[String],
        frames: &mut [Vec<blam_sim::animations::animation_pose::PreviewNodeTransform>],
    ) -> Result<(), String> {
        self.host.lay_overlay_frame(source, entry, index, frame, skeleton_names, frames)
    }

    fn next_geometry_id(&self) -> u64 {
        self.host.next_geometry_id()
    }

    fn visible_batches(&self, object: &dyn HostObject, variant: Option<usize>) -> Vec<usize> {
        self.host.visible_batches(object, variant)
    }

    fn skin_vertices(&self, vertices: &[RenderModelVertex], rows: &[[f32; 4]]) -> (Vec<RenderModelVertex>, [f32; 3], [f32; 3]) {
        self.host.skin_vertices(vertices, rows)
    }
}

impl std::ops::Deref for Host {
    type Target = dyn RenderHost;

    fn deref(&self) -> &(dyn RenderHost + 'static) {
        &*self.0
    }
}

impl std::fmt::Debug for Host {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Host")
    }
}

/// The host the engine's own tests pass: [`EngineHost`].
#[cfg(any(test, feature = "test-support"))]
pub fn test_host() -> Host {
    Host::engine()
}

/// `reference`'s tag read from `source`'s backend, parsed afresh.
pub fn backend_tag(source: &TagSource, reference: &str, extension: &str, group: [u8; 4]) -> Result<Arc<TagFile>, String> {
    use blam_tags::tag_files::{TagFileName, TagFilesBackend as _};
    let name = TagFileName::new(u32::from_be_bytes(group), extension, reference.replace('/', "\\"));
    source.load_from_backend(&name).map_err(|error| error.to_string())
}

/// A loader over `source` with no host: its files, with the definitions it
/// names, by its game's simulation rules ([`render_sim_rules`]).
pub fn engine_loader(source: &TagSource, game_shaders: bool) -> TagLoader {
    blam_sim::tag_files::tag_reads::source_loader(source, render_sim_rules(source.game()), game_shaders)
}

/// `sim` with the renderer's material hooks: Halo 4's and Halo 2
/// Anniversary's particles read their materials, light volumes their
/// definitions and tracers their materials through the renderer's effect
/// material caches.
pub const fn with_material_hooks(sim: SimRules) -> SimRules {
    use blam_sim::effects::particles::ParticleRules;
    SimRules {
        particles: ParticleRules { read_material: Some(crate::gpu_particle::particle_block_halo4::read_h4_particle_material), ..sim.particles },
        light_volume_reader: Some(crate::gpu_particle::light_volume_gpu_halo4::read_h4_definition),
        tracer_material: Some(crate::gpu_particle::tracer_gpu_halo4::read_h4_tracer_material),
        ..sim
    }
}

/// `game`'s simulation rules with the renderer's material hooks: Halo 4's
/// and Halo 2 Anniversary's particles read their materials and light volumes
/// their definitions through the renderer's effect material caches.
pub fn render_sim_rules(game: Option<GameId>) -> &'static SimRules {
    use blam_sim::game::game_rules::{HALO2AMP_SIM_RULES, HALO4_SIM_RULES};
    static HALO4: SimRules = with_material_hooks(HALO4_SIM_RULES);
    static HALO2AMP: SimRules = with_material_hooks(HALO2AMP_SIM_RULES);
    match game {
        Some(GameId::Halo4) => &HALO4,
        Some(GameId::Halo2Amp) => &HALO2AMP,
        _ => SimRules::of_game(game),
    }
}

/// The renderer's half of a load, kept as its loader's host state.
pub struct LoadState {
    host: Host,
    source: TagSource,
    /// See [`RenderLoader::kit_root`].
    kit_root: Option<PathBuf>,
    gen3: Gen3Rules,
    /// See [`RenderLoader::with_resolve_caches`]; made on first use.
    resolve_caches: RefCell<Option<Box<ResolveCaches>>>,
}

/// A loader for everything the renderer reads from `source`: the host's
/// ([`RenderHost::loader`]) with the renderer's state.
pub fn loader_for(host: &Host, source: &TagSource, game_shaders: bool) -> TagLoader {
    let state = LoadState { host: host.clone(), source: source.clone(), kit_root: None, gen3: host.gen3_rules(source.game()), resolve_caches: RefCell::new(None) };
    host.loader(source, game_shaders).with_host_state(Box::new(state))
}

/// [`loader_for`] with Game Shaders.
pub fn loader(host: &Host, source: &TagSource) -> TagLoader {
    loader_for(host, source, true)
}

/// The rules a load reads by: the simulation's ([`TagLoader::rules`]) and the
/// gen3 renderer's.
#[derive(Debug, Clone, Copy)]
pub struct RenderRules {
    pub sim: &'static SimRules,
    pub gen3: Gen3Rules,
}

/// What the renderer keeps beside a loader [`loader_for`] made, asked of the
/// loader itself (a loader the simulation hands back is one the renderer
/// made).
pub trait RenderLoader {
    /// The host the load was made for ([`loader_for`]).
    fn host(&self) -> &Host;

    /// The source the load reads.
    fn source(&self) -> &TagSource;

    /// The editing kit's root folder: the one the host named
    /// ([`set_kit_root`]), or else its tags folder's parent, as a kit is laid
    /// out by default. `None` for a source that isn't a loose folder.
    fn kit_root(&self) -> Option<PathBuf>;

    /// `use_caches` over the caches this load's materials share, so a
    /// shader every particle, tracer or light volume names is read and
    /// parsed once per load. A use inside another gets fresh caches rather
    /// than a borrow panic.
    fn with_resolve_caches<R>(&self, use_caches: impl FnOnce(&mut ResolveCaches) -> R) -> R;

    /// The rules the load reads by.
    fn render_rules(&self) -> RenderRules;
}

fn state(loader: &TagLoader) -> &LoadState {
    loader.host_state().and_then(|state| state.downcast_ref()).expect("a renderer's loader carries its load state (host::loader_for)")
}

/// Name the editing kit's root folder for the load `loader` reads.
pub fn set_kit_root(loader: &mut TagLoader, kit_root: Option<PathBuf>) {
    let state: &mut LoadState =
        loader.host_state_mut().and_then(|state| state.downcast_mut()).expect("a renderer's loader carries its load state (host::loader_for)");
    state.kit_root = kit_root;
}

impl RenderLoader for TagLoader {
    fn host(&self) -> &Host {
        &state(self).host
    }

    fn source(&self) -> &TagSource {
        &state(self).source
    }

    fn kit_root(&self) -> Option<PathBuf> {
        let state = state(self);
        let root = state.source.loose_root()?;
        state.kit_root.clone().or_else(|| root.parent().map(Path::to_path_buf))
    }

    fn with_resolve_caches<R>(&self, use_caches: impl FnOnce(&mut ResolveCaches) -> R) -> R {
        match state(self).resolve_caches.try_borrow_mut() {
            Ok(mut caches) => use_caches(caches.get_or_insert_with(Default::default)),
            Err(_) => use_caches(&mut Default::default()),
        }
    }

    fn render_rules(&self) -> RenderRules {
        let gen3 = self.host_state().and_then(|state| state.downcast_ref::<LoadState>()).map_or_else(|| Gen3Rules::of_game(self.game()), |state| state.gen3);
        RenderRules { sim: self.rules(), gen3 }
    }
}

/// blam-shade reads a kit's shader source through a load's loader: the
/// `hlsl_include` tags, the sources a `material_shader` embeds, and the loose
/// kit's tags folder that keys the memo and the disk cache.
pub struct LoaderSources<L: std::borrow::Borrow<TagLoader> = TagLoader>(pub L);

impl<L: std::borrow::Borrow<TagLoader>> std::ops::Deref for LoaderSources<L> {
    type Target = TagLoader;

    fn deref(&self) -> &TagLoader {
        self.0.borrow()
    }
}

impl<L: std::borrow::Borrow<TagLoader>> blam_shade::ShaderSources for LoaderSources<L> {
    fn hlsl_include(&self, path: &str) -> Option<Vec<u8>> {
        let tag = self.load(path, "hlsl_include", *b"hlsl").ok()?;
        Some(tag.root().field("include file")?.as_data()?.to_vec())
    }

    fn render_method_definition(&self, path: &str) -> Option<blam_tags::render_method::RenderMethodDefinition> {
        blam_sim::render_methods::render_method_types::read_gen3_definition(self, path)
    }

    fn material_shader_files(&self, path: &str) -> Result<Vec<(String, Vec<u8>)>, String> {
        let tag = self.load(path, "material_shader", *b"mats").map_err(|error| error.to_string())?;
        Ok(blam_sim::tag_files::tag_fields::elements(tag.root(), "source shader files")
            .into_iter()
            .filter_map(|file| {
                let name = file.read_long_string("shader path")?;
                let data = file.field("shader data").and_then(|field| field.as_data().map(<[u8]>::to_vec)).unwrap_or_default();
                Some((name, data))
            })
            .collect())
    }

    fn loose_root(&self) -> Option<PathBuf> {
        (**self).source_if_known().and_then(|source| source.loose_root().map(Path::to_path_buf))
    }
}

/// [`RenderLoader::source`] for a loader that may carry no load state.
trait SourceIfKnown {
    fn source_if_known(&self) -> Option<&TagSource>;
}

impl SourceIfKnown for TagLoader {
    fn source_if_known(&self) -> Option<&TagSource> {
        self.host_state().and_then(|state| state.downcast_ref::<LoadState>()).map(|state| &state.source)
    }
}

/// The caches one model's resolve shares across its materials, with the
/// kit's own group names.
pub fn resolve_caches(source: &TagSource) -> ResolveCaches {
    ResolveCaches {
        description: blam_sim::render_methods::material_resolve::resolve::DescriptionCaches::for_source(source),
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::views::render_player_view::LevelSource;

    /// Every way a scene reads its level's tags answers with the edited
    /// scenario the load was given, in every game, and notes the read; once
    /// the load ends, the store answers again (here a kit with no files).
    #[test]
    fn a_loads_scene_reads_the_edited_scenario_in_every_game() {
        const SCENARIO: &str = r"levels\edited";
        let definitions_root = blam_tags::test_kits::definitions_root();
        for game in GameId::ALL.into_iter().filter(|game| *game != GameId::CampaignEvolved) {
            let edited = Arc::new(TagFile::new(definitions_root.join(game.as_str()).join("scenario.json")).unwrap());
            let provider = BackendTags::documents_only(game).with_shared_document("scenario", SCENARIO, Arc::clone(&edited));
            let documents = provider.share_documents();
            let source = LevelSource {
                tags_root: "/no such kit/tags".into(),
                game,
                definitions_root: definitions_root.clone(),
                kit_root: None,
                host: Host::engine().for_load(documents.clone()),
            };
            let tag_source = source.tag_source();
            let reader = source.reader();
            // A reader made again from another reader's host, as the object
            // builders make theirs.
            let nested = loader(reader.host(), &tag_source);
            let read = |loader: &TagLoader| loader.load(SCENARIO, "scenario", *b"scnr").is_ok_and(|tag| Arc::ptr_eq(&tag, &edited));
            assert!(read(&reader) && read(&nested), "{game:?}: a loader");
            assert!(Arc::ptr_eq(&source.tags().read_tag_shared("scenario", SCENARIO).unwrap(), &edited), "{game:?}: the level readers");
            assert!(Arc::ptr_eq(&source.host.read_shared_tag(&tag_source, SCENARIO, "scenario", *b"scnr").unwrap(), &edited), "{game:?}: a shared read");
            assert!(source.host.read_tag(&tag_source, SCENARIO, "scenario", *b"scnr").is_ok(), "{game:?}: the host's own read");
            assert!(source.tags().read_tag("bitmap", SCENARIO).is_err(), "{game:?}: only the tags the load was given");

            assert_eq!(documents.finish(), [r"bitmap:levels\edited", r"scenario:levels\edited"], "{game:?}");
            assert!(source.tags().read_tag("scenario", SCENARIO).is_err(), "{game:?}: a finished load keeps no copy");
        }
    }
}
