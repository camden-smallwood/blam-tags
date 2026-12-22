//! What one load reads tags through: a store's tags (a [`TagFilesBackend`],
//! through its instance table where the host keeps one), with every tag the load
//! has read so far, so a tag named again (a particle render method's
//! definition by each system, a shared bitmap by each material) is parsed
//! once per load. Made when a load starts and dropped when it ends, so an
//! edit or a reload never sees a tag read before it.
//!
//! The tools keep a load's tags in the tag instance table for as long as the
//! load holds them (`tag_load` / `tag_unload`, reach-tool_faux
//! `tag_groups.cpp`); a load here keeps its own handles, and the table
//! ([`TagInstances`]) decides what outlives it.


use std::cell::{RefCell, RefMut};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use blam_tags::TagFile;
use blam_tags::game::GameId;
use blam_tags::render_method::{RenderMethod, RenderMethodDefinition, RenderMethodOption, RenderMethodTemplate};
use blam_tags::tag_files::tag_group_table::TagGroupTable;
use blam_tags::tag_files::tag_groups::tag_group_loading_interceptor::LoadTagFlags;
use blam_tags::tag_files::tag_groups::tag_instances::{LoadScope, TagInstances, error_chain_text};
use blam_tags::tag_files::{TagFileName, TagFilesBackend, TagFilesError};

use crate::bitmaps::bitmap_images::{Gen3Bitmap, Image};
use blam_tags::bitmap::SamplerKind;
use crate::effects::particles::SpriteShader;
use crate::game::game_rules::SimRules;
use crate::tag_files::load_documents::LoadDocuments;

/// A tag as one load asked for it: the reference exactly as given, its
/// extension and its group.
type TagKey = (String, String, [u8; 4]);

/// Reference shaders by path, each read and brought up to one definition.
pub type ReferenceShaders = HashMap<String, Option<Arc<RenderMethod>>>;

/// The load scope a read pins in, as the host finds it at each read (its
/// scope follows the reading thread).
pub type CurrentScope = fn() -> Option<LoadScope>;

/// What a decode made only when first read (`Texels::lazy`) reads its tag
/// again through, after its load has ended: the load's store, through its
/// instance table where the host keeps one (a kept or open copy answers
/// first, as it did for the load). Any thread may hold one.
#[derive(Clone)]
pub struct TagReread {
    backend: Arc<dyn TagFilesBackend>,
    instances: Option<TagInstances>,
}

impl TagReread {
    /// Reads of `backend`, through `instances` where given.
    pub fn new(backend: Arc<dyn TagFilesBackend>, instances: Option<TagInstances>) -> Self {
        Self { backend, instances }
    }

    /// `reference`'s tag, read again. Outside any load scope: the table
    /// keeps it as its rules say for tags read outside a load.
    pub fn load(&self, reference: &str, extension: &str, group: [u8; 4]) -> anyhow::Result<Arc<TagFile>> {
        let name = TagFileName::new(u32::from_be_bytes(group), extension, reference.replace('/', "\\"));
        let read = match &self.instances {
            Some(instances) => instances.tag_load(&*self.backend, &name, LoadTagFlags::NONE, None),
            None => self.backend.load_from_backend(&name),
        };
        read.map_err(|error| match self.backend.tag_file_path(&name) {
            Some(path) => anyhow::anyhow!("failed to load {}: {}", path.display(), error_chain_text(&error)),
            None => anyhow::anyhow!("{}", error_chain_text(&error)),
        })
    }
}

impl std::fmt::Debug for TagReread {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TagReread").field("game", &self.backend.game()).finish_non_exhaustive()
    }
}

/// One load's tag reader. A load reads on one thread, hence the `RefCell`s.
pub struct TagLoader {
    backend: Arc<dyn TagFilesBackend>,
    /// The folder holding each game's `definitions/<game>/`.
    definitions_root: PathBuf,
    /// The instance table to read through, and how to find the load scope a
    /// read pins in: asked at each read, as a host's scope follows its thread
    /// and a loader may outlive the load that made it.
    instances: Option<(TagInstances, CurrentScope)>,
    /// The host's copies the load reads in place of their files.
    documents: Option<LoadDocuments>,
    /// What the game's simulation does differently.
    rules: &'static SimRules,
    /// Whether the load reads for game shaders (see [`Self::game_shaders`]).
    game_shaders: bool,
    /// What the host keeps per load beside the loader ([`Self::host_state`]).
    host_state: Option<Box<dyn std::any::Any + Send>>,
    read: RefCell<HashMap<TagKey, Result<Arc<TagFile>, String>>>,
    /// The render methods' definitions, options and templates parsed so far.
    definitions: RefCell<HashMap<String, Option<Arc<RenderMethodDefinition>>>>,
    options: RefCell<HashMap<String, Option<Arc<RenderMethodOption>>>>,
    templates: RefCell<HashMap<String, Option<Arc<RenderMethodTemplate>>>>,
    /// See [`Self::embedded_reference_shaders`].
    reference_shaders: RefCell<HashMap<String, ReferenceShaders>>,
    /// See [`Self::gen3_bitmap`].
    gen3_bitmaps: RefCell<HashMap<(String, i16, usize), Option<Gen3Bitmap>>>,
    /// See [`Self::note`].
    notes: RefCell<Vec<String>>,
}

impl TagLoader {
    /// A load reading `backend` (with the group layouts under `definitions`,
    /// the folder holding each game's `definitions/<game>/`), by `rules`,
    /// `game_shaders`: see
    /// [`Self::game_shaders`].
    pub fn new(
        backend: Arc<dyn TagFilesBackend>,
        definitions: impl Into<PathBuf>,
        rules: &'static SimRules,
        game_shaders: bool,
    ) -> Self {
        Self {
            backend,
            definitions_root: definitions.into(),
            instances: None,
            documents: None,
            rules,
            game_shaders,
            host_state: None,
            read: RefCell::default(),
            definitions: RefCell::default(),
            options: RefCell::default(),
            templates: RefCell::default(),
            reference_shaders: RefCell::default(),
            gen3_bitmaps: RefCell::default(),
            notes: RefCell::default(),
        }
    }

    /// Read through `instances`, pinning in the load scope `scope` finds at
    /// each read: a tag the load reads again, or another reader of the same
    /// table reads, is one parse.
    pub fn with_instances(mut self, instances: TagInstances, scope: CurrentScope) -> Self {
        self.instances = Some((instances, scope));
        self
    }

    /// Read the copies `documents` holds in place of the store: the load's
    /// other readers read the same ones. [`Self::reread`]'s later reads do
    /// not, as they outlive the load.
    pub fn with_load_documents(mut self, documents: LoadDocuments) -> Self {
        self.documents = Some(documents);
        self
    }

    /// The loader, keeping `state` for its host: what the host keeps per load
    /// and finds again from a loader the engine hands back (a reader table
    /// entry's caches).
    pub fn with_host_state(mut self, state: Box<dyn std::any::Any + Send>) -> Self {
        self.host_state = Some(state);
        self
    }

    /// The host's per-load state ([`Self::with_host_state`]).
    pub fn host_state(&self) -> Option<&(dyn std::any::Any + Send)> {
        self.host_state.as_deref()
    }

    /// [`Self::host_state`], mutably.
    pub fn host_state_mut(&mut self) -> Option<&mut (dyn std::any::Any + Send)> {
        self.host_state.as_deref_mut()
    }

    /// A handle a lazy decode reads its tag again through ([`TagReread`]).
    pub fn reread(&self) -> TagReread {
        TagReread { backend: Arc::clone(&self.backend), instances: self.instances.as_ref().map(|(instances, _)| instances.clone()) }
    }

    /// The store this load reads.
    pub fn backend(&self) -> &Arc<dyn TagFilesBackend> {
        &self.backend
    }

    /// The store's game, where it says.
    pub fn game(&self) -> Option<GameId> {
        self.backend.game()
    }

    /// What the game's simulation does differently.
    pub fn rules(&self) -> &'static SimRules {
        self.rules
    }

    /// Whether the load reads for game shaders. Off, the readers leave out
    /// what only they draw or drive: every effect, light, flare and widget,
    /// the objects' functions and change colors, and the materials'
    /// translated passes. Cloth, Halo CE's flags, held weapons and IK still
    /// read, as the plain draw shows them.
    pub fn game_shaders(&self) -> bool {
        self.game_shaders
    }

    /// Whether group `group` is `ancestor` or descends from it in `game`'s
    /// definitions.
    pub fn group_is_a(&self, game: GameId, group: u32, ancestor: u32) -> bool {
        TagGroupTable::for_definitions(&self.definitions_root, game).is_a(group, ancestor)
    }

    /// Record what a reader deep in the load left out and why (a pass that
    /// did not translate, a material that did not resolve), for the host to
    /// show: once for each distinct note, handed on by [`Self::take_notes`].
    pub fn note(&self, note: impl Into<String>) {
        let note = note.into();
        let mut notes = self.notes.borrow_mut();
        if !notes.contains(&note) {
            notes.push(note);
        }
    }

    /// The notes recorded so far ([`Self::note`]), taken.
    pub fn take_notes(&self) -> Vec<String> {
        std::mem::take(&mut self.notes.borrow_mut())
    }

    /// Take `tag` as `reference`'s, read in place of its file: a document's
    /// unsaved edits.
    pub fn seed(&self, reference: &str, extension: &str, group: [u8; 4], tag: Arc<TagFile>) {
        self.read.borrow_mut().insert((reference.to_owned(), extension.to_owned(), group), Ok(tag));
    }

    /// `reference`'s tag, read the first time it is asked for. A failure is
    /// kept too: asked again, it fails with the same message.
    pub fn load(&self, reference: &str, extension: &str, group: [u8; 4]) -> anyhow::Result<Arc<TagFile>> {
        let key = (reference.to_owned(), extension.to_owned(), group);
        if let Some(read) = self.read.borrow().get(&key) {
            return read.clone().map_err(|message| anyhow::anyhow!(message));
        }
        // Every error the read makes is one message with no cause behind it,
        // so its text is all there is to keep.
        let read = self.read_tag(reference, extension, group);
        self.read.borrow_mut().insert(key, read.clone());
        read.map_err(|message| anyhow::anyhow!(message))
    }

    /// `reference`'s tag for a read nothing else in the load repeats, such as
    /// a scenario's BSPs: a seeded or already-read copy if there is one, but a
    /// fresh read is not kept, so the caller's drop frees it rather than the
    /// load's end. Kept, every BSP checked stayed parsed until the last was
    /// built, and each can run to hundreds of megabytes.
    pub fn load_once(&self, reference: &str, extension: &str, group: [u8; 4]) -> anyhow::Result<Arc<TagFile>> {
        let key = (reference.to_owned(), extension.to_owned(), group);
        if let Some(read) = self.read.borrow().get(&key) {
            return read.clone().map_err(|message| anyhow::anyhow!(message));
        }
        self.read_tag(reference, extension, group).map_err(|message| anyhow::anyhow!(message))
    }

    /// How many tags (and failures) the load keeps.
    pub fn read_count(&self) -> usize {
        self.read.borrow().len()
    }

    /// `reference`'s tag: the load's copy ([`Self::with_load_documents`]),
    /// else read afresh through the store (and its instance table, whose
    /// loaders answer first: a host's open documents). An error is its
    /// message: for a file, `failed to load <file>: <why>`.
    fn read_tag(&self, reference: &str, extension: &str, group: [u8; 4]) -> Result<Arc<TagFile>, String> {
        if let Some(read) = self.documents.as_ref().and_then(|documents| documents.read(extension, reference)) {
            return read.map_err(|error| error.to_string());
        }
        let name = TagFileName::new(u32::from_be_bytes(group), extension, reference.replace('/', "\\"));
        let read = match &self.instances {
            Some((instances, scope)) => instances.tag_load(&*self.backend, &name, LoadTagFlags::NONE, scope().as_ref()),
            None => self.backend.load_from_backend(&name),
        };
        read.map_err(|error| self.read_error(&name, &error))
    }

    fn read_error(&self, name: &TagFileName, error: &TagFilesError) -> String {
        let why = error_chain_text(error);
        match self.backend.tag_file_path(name) {
            Some(path) => format!("failed to load {}: {why}", path.display()),
            None => why,
        }
    }

    /// A render method's definition, parsed once per load; `None` for one
    /// that cannot be read or parsed.
    pub fn render_method_definition(&self, reference: &str) -> Option<Arc<RenderMethodDefinition>> {
        self.render_method_tag(reference, "render_method_definition", *b"rmdf", &self.definitions, |tag| {
            RenderMethodDefinition::from_tag(tag).ok()
        })
    }

    /// A render method's option, parsed once per load; `None` for one that
    /// cannot be read or parsed.
    pub fn render_method_option(&self, reference: &str) -> Option<Arc<RenderMethodOption>> {
        self.render_method_tag(reference, "render_method_option", *b"rmop", &self.options, |tag| {
            RenderMethodOption::from_tag(tag).ok()
        })
    }

    /// A render method's template, parsed once per load; `None` for one that
    /// cannot be read or parsed.
    pub fn render_method_template(&self, reference: &str) -> Option<Arc<RenderMethodTemplate>> {
        self.render_method_tag(reference, "render_method_template", *b"rmt2", &self.templates, |tag| {
            RenderMethodTemplate::from_tag(tag).ok()
        })
    }

    /// The tag `reference` names in `group`, parsed once by `parse` and kept
    /// under `"{fourcc}:{reference}"`; one that cannot be read or parsed is
    /// kept as `None`. The raw tag is read once and not kept.
    fn render_method_tag<T>(
        &self,
        reference: &str,
        group: &str,
        fourcc: [u8; 4],
        cache: &RefCell<HashMap<String, Option<Arc<T>>>>,
        parse: impl FnOnce(&TagFile) -> Option<T>,
    ) -> Option<Arc<T>> {
        if reference.is_empty() {
            return None;
        }
        let key = format!("{}:{reference}", String::from_utf8_lossy(&fourcc));
        if let Some(cached) = cache.borrow().get(&key) {
            return cached.clone();
        }
        let parsed = self.load_once(reference, group, fourcc).ok().and_then(|tag| parse(&tag).map(Arc::new));
        cache.borrow_mut().insert(key, parsed.clone());
        parsed
    }

    /// The reference shaders embedded render methods of definition
    /// `definition_path` have read so far this load: a light volume's every
    /// element and a particle's two shader reads name the same few, and
    /// each read parses and updates one.
    pub fn embedded_reference_shaders(&self, definition_path: &str) -> RefMut<'_, ReferenceShaders> {
        RefMut::map(self.reference_shaders.borrow_mut(), |by_definition| by_definition.entry(definition_path.to_owned()).or_default())
    }

    /// Image `index` of the gen3 bitmap at `path`, sampled as `kind`, as
    /// `decode` makes it, decoded once per load: materials, flares and light
    /// volumes ask for the same maps again and again, and handing back the
    /// one `Arc` each time also lets the upload pool make one texture of it.
    pub fn gen3_bitmap(&self, path: &str, index: i16, kind: usize, decode: impl FnOnce() -> Option<Gen3Bitmap>) -> Option<Gen3Bitmap> {
        let key = (path.to_owned(), index, kind);
        if let Some(found) = self.gen3_bitmaps.borrow().get(&key) {
            return found.clone();
        }
        // Not borrowed while decoding: the decode reads tags through `self`.
        let found = decode();
        self.gen3_bitmaps.borrow_mut().insert(key, found.clone());
        found
    }

    /// The bitmap at `path`, image `index`, decoded in the shape `kind`
    /// samples ([`decode_image`](crate::bitmaps::bitmap_images::decode_image)).
    pub fn decode_image(&self, path: &str, kind: SamplerKind, index: usize) -> Option<Image> {
        crate::bitmaps::bitmap_images::decode_image(self, path, kind, index)
    }

    /// The bitmap at `path`, image `index`, as a gen3 pass binds it: decoded
    /// once per load, with its stored levels
    /// ([`read_gen3_bitmap`](crate::bitmaps::bitmap_images::read_gen3_bitmap)).
    pub fn read_gen3_bitmap(&self, path: &str, index: i16, kind: SamplerKind) -> Option<Gen3Bitmap> {
        crate::bitmaps::bitmap_images::read_gen3_bitmap(self, path, index, kind)
    }

    /// A particle's sprite shader read from its render method: the method
    /// resolved and its maps decoded
    /// ([`read_sprite_shader`](crate::effects::particles::read_sprite_shader)).
    pub fn read_sprite_shader(&self, shader: blam_tags::TagStruct<'_>) -> Option<SpriteShader> {
        crate::effects::particles::read_sprite_shader(self, shader)
    }

    /// The folder holding each game's `definitions/<game>/`.
    pub fn definitions_root(&self) -> &Path {
        &self.definitions_root
    }
}

// ------------------------------------------------ Reach's render methods

/// The render method at `path` as a Reach material resolves before it
/// translates: `version_update` (Reach runs
/// it on every `shader` it loads; old Spartan helmets keep a `misc` option
/// that otherwise turns every map on them by a radian) and the `reference`
/// template laid under it (tool's `postprocess_as_child`, 0x141166270).
/// Reading the tag's own options alone translates another permutation
/// (the spartans gate's helmet).
pub fn reach_read_method(reader: &TagLoader, path: &str, extension: &str, group: u32) -> Result<RenderMethod, String> {
    use crate::render_methods::render_method_types::{reference_shader, shader_version_update};
    let tag = reader.load(path, extension, group.to_be_bytes()).map_err(|error| format!("{path}: {error}"))?;
    let mut method = RenderMethod::from_tag(&tag).map_err(|error| format!("{path}: {error:?}"))?;
    if reader.rules().reference_shaders
        && let Some(definition) = reader.render_method_definition(&method.definition_path)
    {
        shader_version_update(&mut method, &definition);
        let mut cache = HashMap::new();
        let reference = reference_shader(reader, &method, path, &definition, &mut cache);
        method.apply_reference_shader(&definition, reference.as_deref());
        // After the reference merge, as the load postprocess runs it
        // (`shader_version_update`).
        method.specular_color_by_angle_to_components(&definition);
    }
    Ok(method)
}

/// The texture uniforms of `method` whose parameter is the engine's
/// `dynamic environment map 1` / `2` extern (`UserParameterTexture_<name>`),
/// which a level draw takes from its instance's cubemap
/// (`render_method_submit_dynamic_cubemap`, M `0x140809250`), as Halo 3's
/// level draws find them.
pub fn reach_dynamic_cubemaps(reader: &TagLoader, method: &RenderMethod) -> Vec<String> {
    use blam_tags::render_method::{ParameterSource, ResolvedRenderMethod};
    let Some(definition) = reader.render_method_definition(&method.definition_path) else { return Vec::new() };
    let resolved = ResolvedRenderMethod::resolve(method, &definition, |path| reader.render_method_option(path).map(|option| (*option).clone()));
    resolved
        .parameters
        .iter()
        .filter(|parameter| match &parameter.source {
            ParameterSource::Extern(source) => {
                let source: &'static str = source.into();
                source.starts_with("dynamic environment map")
            }
            ParameterSource::Inline(_) => false,
        })
        .map(|parameter| format!("UserParameterTexture_{}", parameter.name))
        .collect()
}
