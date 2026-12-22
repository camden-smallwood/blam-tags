//! Tags for the simulation: read from a kit on demand, decoded once through
//! their group's generated type (`blam_tags_definitions`), postprocessed as
//! tool does on load, and kept. The
//! simulation follows a definition's references through here and never parses
//! a tag itself.
//!
//! Halo CE and Halo 2 tags carry no layout of their own, so theirs are read
//! with their group's definitions; later games' tags read their own.
//!
//! Where tags come from is a [`BackendTags`]: it reads any
//! store (a [`TagFilesBackend`], such as a kit's `tags` folder), through the
//! store's instance table where the host keeps one, with the host's own
//! copies of tags (unsaved edits) read in place of their files. Level readers take one directly and read
//! each tag raw ([`BackendTags::read_tag_shared`]), decoding only
//! the blocks they need ([`decode_block`], [`decode_struct_at`]) before
//! dropping it: a parsed level tag is many times its file size.
//! [`TagCache::forget`] drops a decoded tag the cache no longer needs to keep.

use std::cell::RefCell;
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

use load_documents::{LoadDocuments, TagCopies};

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

/// The name of a reference's group (`scenery` for `scen`) in the cross-game
/// table ([`blam_tags::paths::group_tag_to_extension`]): empty for a
/// reference with no group or a group no game names. For messages and keys;
/// a read names the group through the store's own table
/// ([`BackendTags::group_name`]).
pub fn reference_group_name(reference: &TagReference) -> &'static str {
    reference.group.and_then(blam_tags::paths::group_tag_to_extension).unwrap_or_default()
}

/// One tag as a store or a host's copy answers a read of it.
pub type TagRead = Result<Arc<TagFile>, TagLoadError>;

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
    /// The host's copies of tags and any pinned read failures, by group
    /// name and `\` path (lower case).
    documents: TagCopies,
    /// The copies of the load this reads for, when another reader holds them
    /// ([`Self::with_load_documents`]).
    load_documents: Option<LoadDocuments>,
    /// Every tag read, in order, as `group:path`: the load's record, for
    /// notes and tests. A load reads on one thread, hence the `RefCell`.
    reads: RefCell<Vec<String>>,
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
        Self { backend, game, groups, instances: None, documents: HashMap::new(), load_documents: None, reads: RefCell::new(Vec::new()) }
    }

    /// A kit's tags folder: `tags`, read with the layouts under
    /// `definitions` (which read Halo CE and Halo 2 tags).
    pub fn kit_folder(game: GameId, tags: impl Into<PathBuf>, definitions: impl Into<PathBuf>) -> Self {
        let definitions = definitions.into();
        let source = TagSource::LooseFolder { root: tags.into(), game: Some(game), definitions_root: definitions.clone() };
        Self::new(Arc::new(source), game, &definitions)
    }

    /// No store at all: only the copies given with [`Self::with_document`]
    /// read, and every other tag is missing. For reading one document
    /// alone, with its references logged as missing.
    pub fn documents_only(game: GameId) -> Self {
        let groups = Arc::new(TagGroupTable::default());
        Self { backend: Arc::new(NoTagFiles(game)), game, groups, instances: None, documents: HashMap::new(), load_documents: None, reads: RefCell::new(Vec::new()) }
    }

    /// Read through `instances`, pinning in `scope` (the load this is part
    /// of, if any).
    pub fn with_instances(mut self, instances: TagInstances, scope: Option<LoadScope>) -> Self {
        self.instances = Some((instances, scope));
        self
    }

    /// Read `group:path` from `tag` instead of the store: the host's copy (a
    /// later copy of the same tag replaces an earlier one).
    pub fn with_document(self, group: &str, path: &str, tag: TagFile) -> Self {
        self.with_shared_document(group, path, Arc::new(tag))
    }

    /// [`Self::with_document`] for a host that already owns a shared tag.
    pub fn with_shared_document(self, group: &str, path: &str, tag: Arc<TagFile>) -> Self {
        self.with_document_read(group, path, Ok(tag))
    }

    /// Replay a captured failure at this key, including its original diagnostic.
    #[doc(hidden)]
    pub fn with_read_failure(self, group: &str, path: &str, error: TagLoadError) -> Self {
        self.with_document_read(group, path, Err(error))
    }

    fn with_document_read(mut self, group: &str, path: &str, read: TagRead) -> Self {
        self.documents.entry(group.to_owned()).or_default().insert(normalize_tag_path(path), read);
        self
    }

    /// These copies for the load's other readers, held until
    /// [`LoadDocuments::finish`].
    pub fn share_documents(&self) -> LoadDocuments {
        LoadDocuments::new(self.documents.clone())
    }

    /// Read the copies `documents` holds in place of the store, after this
    /// reader's own ([`Self::share_documents`]).
    pub fn with_load_documents(mut self, documents: LoadDocuments) -> Self {
        self.load_documents = Some(documents);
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

    /// `group:path` as the store names it.
    fn name(&self, group: &str, path: &str) -> TagFileName {
        // A group the definitions do not name is still read by its name (its
        // layout and extension): the tag is only for messages and Halo 5.
        let group_tag = self.groups.group_named(group).unwrap_or(0);
        TagFileName::new(group_tag, group, path.replace('/', "\\"))
    }

    /// The game whose tags this reads.
    pub fn game(&self) -> GameId {
        self.game
    }

    /// Every tag read so far, in order, as `group:path`.
    pub fn reads(&self) -> Vec<String> {
        self.reads.borrow().clone()
    }

    /// How many tags have been read so far.
    pub fn read_count(&self) -> usize {
        self.reads.borrow().len()
    }

    /// The reads so far ([`Self::reads`]), taken.
    pub fn take_reads(&self) -> Vec<String> {
        std::mem::take(&mut self.reads.borrow_mut())
    }

    /// The tag at `path` of `group` (the group's name, `scenario`), parsed
    /// but not decoded: the caller's own copy, which a fresh read does not
    /// keep in the instance table.
    pub fn read_tag(&self, group: &str, path: &str) -> Result<TagFile, TagLoadError> {
        self.load(group, path, LoadTagFlags::FOR_EDITOR).map(Arc::unwrap_or_clone)
    }

    /// [`Self::read_tag`] for a reader that only looks at the tag: the
    /// instance table's shared tag, when reading through one, read and parsed
    /// once per load however many readers ask, never copied; a host copy is
    /// shared too. Without a table, a fresh read.
    pub fn read_tag_shared(&self, group: &str, path: &str) -> Result<Arc<TagFile>, TagLoadError> {
        self.load(group, path, LoadTagFlags::NONE)
    }

    /// The name of `reference`'s group in this game (`scenery` for `scen`;
    /// Halo CE's `fog` for `fog `, where the cross-game table says
    /// `planar_fog`), else as [`reference_group_name`] names it.
    pub fn group_name(&self, reference: &TagReference) -> &str {
        match reference.group.and_then(|group| self.groups.name(group)) {
            Some(name) => name,
            None => reference_group_name(reference),
        }
    }

    /// [`Self::read_tag`] for the tag `reference` names, its group named
    /// from its tag ([`Self::group_name`]).
    pub fn read_reference(&self, reference: &TagReference) -> Result<TagFile, TagLoadError> {
        self.read_tag(self.group_name(reference), &reference.path)
    }

    /// [`Self::read_tag_shared`] for the tag `reference` names.
    pub fn read_reference_shared(&self, reference: &TagReference) -> Result<Arc<TagFile>, TagLoadError> {
        self.read_tag_shared(self.group_name(reference), &reference.path)
    }

    fn load(&self, group: &str, path: &str, flags: LoadTagFlags) -> TagRead {
        self.reads.borrow_mut().push(format!("{group}:{path}"));
        if let Some(read) = self.documents.get(group).and_then(|paths| paths.get(&normalize_tag_path(path))) {
            return read.clone();
        }
        if let Some(read) = self.load_documents.as_ref().and_then(|documents| documents.read(group, path)) {
            return read;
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

/// A store with no tags ([`BackendTags::documents_only`]).
struct NoTagFiles(GameId);

impl TagFilesBackend for NoTagFiles {
    fn game(&self) -> Option<GameId> {
        Some(self.0)
    }

    fn root_directory_path(&self) -> &Path {
        Path::new("")
    }

    fn load_from_backend(&self, tag: &TagFileName) -> Result<Arc<TagFile>, TagFilesError> {
        Err(TagFilesError::NotFound(format!("{}: no such tag", tag.normalized_name()).into()))
    }

    fn tag_file_exists(&self, _: &TagFileName) -> bool {
        false
    }

    fn tag_file_read_only(&self, _: &TagFileName) -> bool {
        true
    }

    fn tag_file_stamp(&self, _: &TagFileName) -> Option<blam_tags::tag_files::tag_files_sync::TagFileStamp> {
        None
    }

    fn tag_file_path(&self, _: &TagFileName) -> Option<PathBuf> {
        None
    }

    fn tag_file_name_from_path(&self, _: &Path) -> Option<TagFileName> {
        None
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

/// One game's tags, decoded through their group's type, postprocessed, and
/// kept until forgotten: the postprocess stage over the raw instances.
///
/// The tools load a tag in two halves: `tag_load_into_instance` reads the raw
/// instance (through the instance loaders and the tag files), and the
/// group's postprocess procs run over it unless the load asked for
/// `_load_tag_dont_postprocess_bit` (reach-tool_faux `tag_groups.cpp`,
/// `tag_load_into_instance`). Here the raw half is [`BackendTags`] (through
/// the store's [`TagInstances`] where the host keeps them, so a tag the
/// level readers also read is one parse) loaded with
/// [`LoadTagFlags::DONT_POSTPROCESS`], and this cache is the other half: it
/// decodes the raw instance through its group's type and runs
/// [`postprocess_group`] over the decoded value, which it keeps.
pub struct TagCache {
    game: GameId,
    /// The raw instances' reader, which level readers share ([`Self::tags`]).
    tags: BackendTags,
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
        let tags = BackendTags::kit_folder(game, tags, definitions.clone());
        Ok(TagCache { game, tags, definitions, groups, loaded: HashMap::new() })
    }

    /// Tags read through `tags`, with `definitions` (the folder holding each
    /// game's `definitions/<game>/`) naming the groups references give by
    /// tag. When the definitions can't be read, every reference's group is
    /// reported unknown by [`Self::get`]; [`Self::load`] still works by name.
    pub fn with_tags(tags: BackendTags, definitions: PathBuf) -> Self {
        let game = tags.game();
        let groups = TagGroupTable::for_definitions(&definitions, game);
        TagCache { game, tags, definitions, groups, loaded: HashMap::new() }
    }

    pub fn game(&self) -> GameId {
        self.game
    }

    /// The raw instances' reader, for a level reader sharing the cache's
    /// store with the simulation.
    pub fn tags(&self) -> &BackendTags {
        &self.tags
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
        let tag = self.tags.load(group, path, LoadTagFlags::DONT_POSTPROCESS)?;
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

pub mod load_documents;
pub mod tag_fields;
pub mod tag_loader;
pub mod kit_files;
pub mod lazy;
pub mod extension;
pub mod tag_options_halo1;
pub mod object_load;
pub mod tag_reads;
#[cfg(any(test, feature = "test-support"))]
pub mod test_kits;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frozen_read_replays_diagnostic_and_can_be_replaced_by_shared_document() {
        let graph = Arc::new(TagFile::new(test_kits::definitions_root().join("halo2_mcc/model_animation_graph.json")).unwrap());
        let group = "model_animation_graph";
        let error = TagLoadError::Unreadable(PathBuf::from("parent.model_animation_graph"), "truncated data".to_owned());
        let tags = BackendTags::documents_only(GameId::Halo2)
            .with_shared_document(group, r"graphs\parent", Arc::clone(&graph))
            .with_read_failure(group, "Graphs/Parent", error.clone());
        assert_eq!(tags.read_tag_shared(group, r"graphs\Parent").unwrap_err(), error);
        assert_eq!(tags.read_tag(group, "graphs/parent").unwrap_err(), error);
        assert!(matches!(tags.read_tag_shared(group, "graphs/other"), Err(TagLoadError::NotFound(_))));
        assert_eq!(tags.take_reads(), [
            r"model_animation_graph:graphs\Parent",
            "model_animation_graph:graphs/parent",
            "model_animation_graph:graphs/other",
        ]);

        let tags = tags.with_shared_document(group, r"graphs\parent", Arc::clone(&graph));
        assert!(Arc::ptr_eq(&graph, &tags.read_tag_shared(group, "GRAPHS/parent").unwrap()));
    }
}
