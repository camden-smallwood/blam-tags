//! Tags for the simulation: read from a kit on demand, decoded once through
//! their group's generated type (`blam_tags_definitions`), postprocessed as
//! tool does on load, and kept. The
//! simulation follows a definition's references through here and never parses
//! a tag itself.
//!
//! Halo CE and Halo 2 tags carry no layout of their own, so theirs are read
//! with their group's definitions; later games' tags read their own.
//!
//! Where tags come from is a [`TagProvider`]: [`KitFolder`] reads a kit's
//! `tags` folder, and a host (Baboon) supplies its own so unsaved edits and
//! other sources are read. Level readers take a provider directly and read
//! each tag once, raw and uncached ([`TagProvider::read_tag`]), decoding only
//! the blocks they need ([`decode_block`], [`decode_struct_at`]) before
//! dropping it: a parsed level tag is many times its file size.
//! [`TagCache::forget`] drops a decoded tag the cache no longer needs to keep.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use blam_tags::tag_files::tag_files_dx9::{ClassicEngine, read_classic_tag_file};
use blam_tags::{TagFile, TagStruct};
use blam_tags::tag_files::tag_fields::format_group_tag;
use blam_tags::game::GameId;
use blam_tags::tag_files::tag_group_layout::TagLayout;
use blam_tags_definitions::postprocess::{PostprocessReport, postprocess_group};
use blam_tags_definitions::runtime::{DecodeContext, DecodeReport, Path as FieldPath, TagGroupValue, TagReference, TagStructDecode};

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

/// A kit's `tags` folder on disk.
pub struct KitFolder {
    game: GameId,
    tags: PathBuf,
    definitions: PathBuf,
}

impl KitFolder {
    /// `tags`: the kit's tags folder; `definitions`: the folder holding each
    /// game's `definitions/<game>/`, whose layouts read Halo CE and Halo 2
    /// tags.
    pub fn new(game: GameId, tags: impl Into<PathBuf>, definitions: impl Into<PathBuf>) -> KitFolder {
        KitFolder { game, tags: tags.into(), definitions: definitions.into() }
    }

    /// The kit's tags folder.
    pub fn tags(&self) -> &Path {
        &self.tags
    }

    fn classic_engine(&self) -> Option<ClassicEngine> {
        match self.game {
            GameId::HaloCe => Some(ClassicEngine::HaloCe),
            GameId::Halo2 => Some(ClassicEngine::Halo2V4),
            _ => None,
        }
    }
}

impl TagProvider for KitFolder {
    fn game(&self) -> GameId {
        self.game
    }

    fn read_tag(&mut self, group: &str, path: &str) -> Result<TagFile, TagLoadError> {
        // Tag paths use `\`; the file system wants `/`.
        let relative: PathBuf = path.split('\\').collect();
        let file = self.tags.join(relative).with_extension(group);
        let file = if file.exists() { file } else { find_case_insensitive(&self.tags, path, group).ok_or(TagLoadError::NotFound(file))? };
        let bytes = std::fs::read(&file).map_err(|e| TagLoadError::Unreadable(file.clone(), e.to_string()))?;
        match self.classic_engine() {
            Some(_) => {
                let layout = TagLayout::from_json(self.definitions.join(self.game.as_str()).join(format!("{group}.json")))
                    .map_err(|e| TagLoadError::Unreadable(file.clone(), e.to_string()))?;
                read_classic_tag_file(&bytes, layout).map_err(|e| TagLoadError::Unreadable(file.clone(), e.to_string()))
            }
            None => TagFile::read_from_bytes(&bytes).map_err(|e| TagLoadError::Unreadable(file.clone(), e.to_string())),
        }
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
    /// Group tag (`weap`) → group name (`weapon`).
    group_names: HashMap<String, String>,
    loaded: HashMap<(String, String), Result<Rc<LoadedTag>, TagLoadError>>,
}

/// The game's group tags by name, from its definitions' `_meta.json`.
fn read_group_names(game: GameId, definitions: &Path) -> Result<HashMap<String, String>, String> {
    let meta_path = definitions.join(game.as_str()).join("_meta.json");
    let meta: serde_json::Value = std::fs::read(&meta_path)
        .map_err(|e| format!("{}: {e}", meta_path.display()))
        .and_then(|b| serde_json::from_slice(&b).map_err(|e| format!("{}: {e}", meta_path.display())))?;
    Ok(meta
        .get("tag_index")
        .and_then(|v| v.as_object())
        .map(|m| m.iter().filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_owned()))).collect())
        .unwrap_or_default())
}

impl TagCache {
    /// A kit's tags. `tags`: the kit's tags folder; `definitions`: the folder
    /// holding each game's `definitions/<game>/`.
    pub fn new(game: GameId, tags: impl Into<PathBuf>, definitions: impl Into<PathBuf>) -> Result<TagCache, String> {
        let definitions = definitions.into();
        let group_names = read_group_names(game, &definitions)?;
        let provider = Box::new(KitFolder::new(game, tags, definitions.clone()));
        Ok(TagCache { game, provider, definitions, group_names, loaded: HashMap::new() })
    }

    /// Tags read through `provider`, with `definitions` (the folder holding
    /// each game's `definitions/<game>/`) naming the groups references give
    /// by tag. When the definitions can't be read, every reference's group is
    /// reported unknown by [`Self::get`]; [`Self::load`] still works by name.
    pub fn with_provider(provider: Box<dyn TagProvider>, definitions: PathBuf) -> Self {
        let game = provider.game();
        let group_names = read_group_names(game, &definitions).unwrap_or_default();
        TagCache { game, provider, definitions, group_names, loaded: HashMap::new() }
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
        let tag = format_group_tag(group);
        let Some(name) = self.group_names.get(&tag).cloned() else {
            return Some(Err(TagLoadError::UnknownGroup(tag)));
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

/// Tag paths are case-insensitive; kit folders aren't always spelled as the
/// references spell them.
fn find_case_insensitive(tags: &Path, path: &str, group: &str) -> Option<PathBuf> {
    let mut at = tags.to_path_buf();
    let parts: Vec<&str> = path.split('\\').collect();
    for (i, part) in parts.iter().enumerate() {
        let want = if i + 1 == parts.len() { format!("{part}.{group}") } else { (*part).to_owned() };
        let entry = std::fs::read_dir(&at).ok()?.flatten().find(|e| e.file_name().to_string_lossy().eq_ignore_ascii_case(&want))?;
        at = entry.path();
    }
    Some(at)
}
pub mod tag_fields;
pub mod tag_loader;
pub mod lazy;
pub mod extension;
pub mod tag_options_halo1;
