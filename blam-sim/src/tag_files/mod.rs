//! Tags for the simulation: read from a kit on demand, decoded once through
//! their group's generated type (`blam_tags_definitions`), postprocessed as
//! tool does on load, and kept. The
//! simulation follows a definition's references through here and never parses
//! a tag itself.
//!
//! Halo CE and Halo 2 tags carry no layout of their own, so theirs are read
//! with their group's definitions; later games' tags read their own.
//!
//! Where tags come from is a [`TagProvider`]: [`BackendTags`] reads any
//! store (a [`TagFilesBackend`], such as a kit's `tags` folder), through the
//! store's instance table where the host keeps one, with the host's own
//! copies of tags (unsaved edits) read in place of their files. Level readers take a provider directly and read
//! each tag once, raw and uncached ([`TagProvider::read_tag`]), decoding only
//! the blocks they need ([`decode_block`], [`decode_struct_at`]) before
//! dropping it: a parsed level tag is many times its file size.
//! [`TagCache::forget`] drops a decoded tag the cache no longer needs to keep.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use std::sync::Arc;

use blam_tags::tag_file_backends::TagSource;
use blam_tags::tag_files::tag_groups::tag_group_loading_interceptor::LoadTagFlags;
use blam_tags::tag_files::tag_groups::tag_instances::{LoadScope, TagInstances};
use blam_tags::tag_files::{TagFileName, TagFilesBackend, TagFilesError};
use blam_tags::{TagFile, TagStruct};
use blam_tags::tag_files::tag_fields::format_group_tag;
use blam_tags::game::GameId;
use blam_tags_definitions::postprocess::{PostprocessReport, postprocess_group};
use blam_tags_definitions::runtime::{DecodeContext, DecodeReport, Path as FieldPath, TagGroupValue, TagReference, TagStructDecode};
use blam_tags::tag_files::tag_group_table::TagGroupTable;

/// A tag decoded through its group's type.
#[derive(Debug)]
pub struct LoadedTag {
    pub group: String,
    /// The tag path, `\`-separated, without the group extension.
    pub path: String,
    pub value: Box<dyn TagGroupValue>,
    /// What decoding couldn't bind (layout drift, unknown options…).
    pub report: DecodeReport,
    /// Tool's postprocess, run after decoding: what it filled in, and for
    /// which groups this game has none ported yet.
    pub postprocess: PostprocessReport,
}

impl LoadedTag {
    /// The definition as its type, when it is one.
    pub fn get<T: 'static>(&self) -> Option<&T> {
        self.value.as_any().downcast_ref::<T>()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TagLoadError {
    /// No group with this tag (`weap`) in the game's definitions.
    UnknownGroup(String),
    NotFound(PathBuf),
    Unreadable(PathBuf, String),
    /// The game's definitions have no type for the group.
    NoType(String),
}

impl std::fmt::Display for TagLoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TagLoadError::UnknownGroup(g) => write!(f, "no tag group `{g}`"),
            TagLoadError::NotFound(p) => write!(f, "{}: no such tag", p.display()),
            TagLoadError::Unreadable(p, e) => write!(f, "{}: {e}", p.display()),
            TagLoadError::NoType(g) => write!(f, "no definition type for group `{g}`"),
        }
    }
}

/// A reference to a tag by group name and path, owned, as the level readers
/// hand them on.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct TagRef {
    /// The group's name in the game's definitions (`scenery`), not its tag.
    pub group: String,
    /// The tag path, `\`-separated, without the group extension.
    pub path: String,
}

/// Where a game's tags come from. Every read is raw and uncached: the caller
/// decodes what it needs and drops the tag.
pub trait TagProvider {
    /// The game whose tags this reads.
    fn game(&self) -> GameId;

    /// The tag at `path` of `group` (the group's name, `scenario`), parsed but
    /// not decoded, and not kept.
    fn read_tag(&mut self, group: &str, path: &str) -> Result<TagFile, TagLoadError>;

    /// [`Self::read_tag`] for a reader that only looks at the tag: a host
    /// that keeps parsed tags (Baboon's tag store) hands out the one it
    /// keeps instead of parsing or copying. By default, a fresh read.
    fn read_tag_shared(&mut self, group: &str, path: &str) -> Result<std::sync::Arc<TagFile>, TagLoadError> {
        self.read_tag(group, path).map(std::sync::Arc::new)
    }
}

/// Tags read raw out of a store (a [`TagFilesBackend`]: a kit's tags folder,
/// or whatever store the host has), as the level readers read them; through
/// the store's instance table when one is given, so a tag a load reads again
/// is one parse.
///
/// Copies of tags the host holds (an editor's open documents, unsaved edits
/// and all) can be given to read in place of their files
/// ([`Self::with_document`]), and every read is recorded ([`Self::reads`]).
pub struct BackendTags {
    backend: Arc<dyn TagFilesBackend>,
    game: GameId,
    /// The game's groups: a group's name to its tag.
    groups: Arc<TagGroupTable>,
    /// The instance table to read through, and the load scope reads pin in.
    instances: Option<(TagInstances, Option<LoadScope>)>,
    /// The host's copies of tags, by group name and `\` path (lower case),
    /// each held once and shared with every reader that only looks.
    documents: Vec<(String, String, Arc<TagFile>)>,
    /// Every tag read, in order, as `group:path`: the load's record, for
    /// notes and tests.
    pub reads: Vec<String>,
}

/// A tag path as [`BackendTags`] compares it: `\`-separated, lower case.
pub fn normalize_tag_path(path: &str) -> String {
    path.replace('/', "\\").to_ascii_lowercase()
}

impl BackendTags {
    /// `game`'s tags in `backend`, naming groups from the game's definitions
    /// under `definitions` (the folder holding each game's
    /// `definitions/<game>/`).
    pub fn new(backend: Arc<dyn TagFilesBackend>, game: GameId, definitions: &Path) -> Self {
        let groups = TagGroupTable::for_definitions(definitions, game);
        Self { backend, game, groups, instances: None, documents: Vec::new(), reads: Vec::new() }
    }

    /// A kit's tags folder: `tags`, read with the layouts under
    /// `definitions` (which read Halo CE and Halo 2 tags).
    pub fn kit_folder(game: GameId, tags: impl Into<PathBuf>, definitions: impl Into<PathBuf>) -> Self {
        let definitions = definitions.into();
        let source = TagSource::LooseFolder { root: tags.into(), game: Some(game), definitions_root: definitions.clone() };
        Self::new(Arc::new(source), game, &definitions)
    }

    /// Read through `instances`, pinning in `scope` (the load this is part
    /// of, if any).
    pub fn with_instances(mut self, instances: TagInstances, scope: Option<LoadScope>) -> Self {
        self.instances = Some((instances, scope));
        self
    }

    /// Read `group:path` from `tag` instead of the store: the host's copy (a
    /// later copy of the same tag replaces an earlier one).
    pub fn with_document(mut self, group: &str, path: &str, tag: TagFile) -> Self {
        let path = normalize_tag_path(path);
        self.documents.retain(|(g, p, _)| !(g == group && *p == path));
        self.documents.push((group.to_owned(), path, Arc::new(tag)));
        self
    }

    /// The store read from.
    pub fn backend(&self) -> &Arc<dyn TagFilesBackend> {
        &self.backend
    }

    /// The store's folder: a kit's tags folder.
    pub fn tags(&self) -> &Path {
        self.backend.root_directory_path()
    }

    /// The host's copy of `group:path`, if it gave one.
    fn document(&self, group: &str, path: &str) -> Option<Arc<TagFile>> {
        let normalized = normalize_tag_path(path);
        self.documents.iter().find(|(g, p, _)| g == group && *p == normalized).map(|(_, _, tag)| Arc::clone(tag))
    }

    /// `group:path` as the store names it.
    fn name(&self, group: &str, path: &str) -> TagFileName {
        // A group the definitions do not name is still read by its name (its
        // layout and extension): the tag is only for messages and Halo 5.
        let group_tag = self.groups.group_named(group).unwrap_or(0);
        TagFileName::new(group_tag, group, path.replace('/', "\\"))
    }

    fn load(&mut self, group: &str, path: &str, flags: LoadTagFlags) -> Result<Arc<TagFile>, TagLoadError> {
        self.reads.push(format!("{group}:{path}"));
        if let Some(tag) = self.document(group, path) {
            return Ok(tag);
        }
        let name = self.name(group, path);
        let loaded = match &self.instances {
            Some((instances, scope)) => instances.tag_load(&*self.backend, &name, flags, scope.as_ref()),
            None => self.backend.load_from_backend(&name),
        };
        loaded.map_err(|error| {
            let shown = self.backend.tag_file_path(&name).unwrap_or_else(|| PathBuf::from(format!("{path}.{group}")));
            match error {
                TagFilesError::NotFound(_) => TagLoadError::NotFound(shown),
                TagFilesError::Unreadable(_) => {
                    TagLoadError::Unreadable(shown, blam_tags::tag_files::tag_groups::tag_instances::error_chain_text(&error))
                }
            }
        })
    }
}

impl TagProvider for BackendTags {
    fn game(&self) -> GameId {
        self.game
    }

    fn read_tag(&mut self, group: &str, path: &str) -> Result<TagFile, TagLoadError> {
        self.load(group, path, LoadTagFlags::FOR_EDITOR).map(Arc::unwrap_or_clone)
    }

    /// The instance table's shared tag, when reading through one: read and
    /// parsed once per load however many readers ask, never copied; a host
    /// copy is shared too.
    fn read_tag_shared(&mut self, group: &str, path: &str) -> Result<Arc<TagFile>, TagLoadError> {
        self.load(group, path, LoadTagFlags::NONE)
    }
}

/// The struct at `path` under `root` (`structure/collision bsp[0]`, in
/// [`TagStruct::descend`]'s grammar) decoded as `T`, or `None` when the tag has
/// no such struct. Reports name fields under `path`.
pub fn decode_struct_at<T: TagStructDecode>(root: TagStruct<'_>, path: &str, game: GameId) -> Option<(T, DecodeReport)> {
    let at = root.descend(path)?;
    let mut cx = DecodeContext::new(game);
    let value = T::decode_struct(at, &FieldPath::ROOT.child(path), &mut cx);
    Some((value, cx.finish()))
}

/// Every element of the block at `block` under `root` (`clusters`,
/// `zone sets`, or a deeper path in [`TagStruct::field_path`]'s grammar)
/// decoded as `T`, in order, without decoding the rest of the tag. A tag with
/// no such block gives no elements and reports the block missing.
pub fn decode_block<T: TagStructDecode>(root: TagStruct<'_>, block: &str, game: GameId) -> (Vec<T>, DecodeReport) {
    let mut cx = DecodeContext::new(game);
    let Some(elements) = root.field_path(block).and_then(|f| f.as_block()) else {
        cx.report.missing.insert(block.to_owned(), 1);
        return (Vec::new(), cx.finish());
    };
    // Block elements add no segment: every element reports under the block.
    let path = FieldPath::ROOT.child(block);
    let values = elements.iter().map(|e| T::decode_struct(e, &path, &mut cx)).collect();
    (values, cx.finish())
}

/// One game's tags, read through a provider, decoded through their group's
/// type and kept until forgotten.
pub struct TagCache {
    game: GameId,
    provider: Box<dyn TagProvider>,
    /// The folder holding each game's `definitions/<game>/`.
    definitions: PathBuf,
    /// The game's groups: a reference's group tag (`weap`) to its name (`weapon`).
    groups: std::sync::Arc<TagGroupTable>,
    loaded: HashMap<(String, String), Result<Rc<LoadedTag>, TagLoadError>>,
}

impl TagCache {
    /// A kit's tags. `tags`: the kit's tags folder; `definitions`: the folder
    /// holding each game's `definitions/<game>/`.
    pub fn new(game: GameId, tags: impl Into<PathBuf>, definitions: impl Into<PathBuf>) -> Result<TagCache, String> {
        let definitions = definitions.into();
        let groups = TagGroupTable::for_definitions(&definitions, game);
        if groups.groups().next().is_none() {
            return Err(format!("{}: no tag groups for {}", definitions.display(), game.as_str()));
        }
        let provider = Box::new(BackendTags::kit_folder(game, tags, definitions.clone()));
        Ok(TagCache { game, provider, definitions, groups, loaded: HashMap::new() })
    }

    /// Tags read through `provider`, with `definitions` (the folder holding
    /// each game's `definitions/<game>/`) naming the groups references give
    /// by tag. When the definitions can't be read, every reference's group is
    /// reported unknown by [`Self::get`]; [`Self::load`] still works by name.
    pub fn with_provider(provider: Box<dyn TagProvider>, definitions: PathBuf) -> Self {
        let game = provider.game();
        let groups = TagGroupTable::for_definitions(&definitions, game);
        TagCache { game, provider, definitions, groups, loaded: HashMap::new() }
    }

    pub fn game(&self) -> GameId {
        self.game
    }

    /// The folder holding each game's `definitions/<game>/`.
    pub fn definitions(&self) -> &Path {
        &self.definitions
    }

    /// The tag a reference names; `None` for an empty reference.
    pub fn get(&mut self, reference: &TagReference) -> Option<Result<Rc<LoadedTag>, TagLoadError>> {
        let group = reference.group?;
        if reference.path.is_empty() {
            return None;
        }
        let Some(name) = self.groups.name(group).map(str::to_owned) else {
            return Some(Err(TagLoadError::UnknownGroup(format_group_tag(group))));
        };
        Some(self.load(&name, &reference.path))
    }

    /// The tag at `path` (`objects\weapons\rifle\assault_rifle\assault_rifle`)
    /// of `group` (`weapon`), decoded and kept.
    pub fn load(&mut self, group: &str, path: &str) -> Result<Rc<LoadedTag>, TagLoadError> {
        let key = (group.to_owned(), path.to_ascii_lowercase());
        if let Some(found) = self.loaded.get(&key) {
            return found.clone();
        }
        let result = self.load_transient(group, path).map(Rc::new);
        self.loaded.insert(key, result.clone());
        result
    }

    /// The tag decoded as [`Self::load`] does, but not kept: for a tag read
    /// once (a level's BSPs), so the cache never holds it.
    pub fn load_transient(&mut self, group: &str, path: &str) -> Result<LoadedTag, TagLoadError> {
        let tag = self.provider.read_tag_shared(group, path)?;
        let (mut value, report) =
            blam_tags_definitions::decode_group(group, self.game, tag.root()).ok_or_else(|| TagLoadError::NoType(group.to_owned()))?;
        let mut postprocess = PostprocessReport::default();
        postprocess_group(group, self.game, &mut *value, &mut postprocess);
        Ok(LoadedTag { group: group.to_owned(), path: path.to_owned(), value, report, postprocess })
    }

    /// Drop the kept tag at `path` of `group`, and a kept failure to read it;
    /// the next [`Self::load`] reads it again. Holders of its `Rc` keep theirs.
    pub fn forget(&mut self, group: &str, path: &str) {
        self.loaded.remove(&(group.to_owned(), path.to_ascii_lowercase()));
    }
}

/// The cache reads raw tags through its provider, uncached, so a level reader
/// can share it with the simulation.
impl TagProvider for TagCache {
    fn game(&self) -> GameId {
        self.game
    }

    fn read_tag(&mut self, group: &str, path: &str) -> Result<TagFile, TagLoadError> {
        self.provider.read_tag(group, path)
    }

    fn read_tag_shared(&mut self, group: &str, path: &str) -> Result<std::sync::Arc<TagFile>, TagLoadError> {
        self.provider.read_tag_shared(group, path)
    }
}

pub mod tag_fields;
pub mod tag_loader;
pub mod lazy;
pub mod extension;
pub mod tag_options_halo1;
