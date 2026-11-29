//! Tags for the simulation: read from a kit on demand, decoded once through
//! their group's generated type (`blam_tags_definitions`), postprocessed as
//! tool does on load, and kept. The
//! simulation follows a definition's references through here and never parses
//! a tag itself.
//!
//! Halo CE and Halo 2 tags carry no layout of their own, so theirs are read
//! with their group's definitions; later games' tags read their own.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use blam_tags::TagFile;
use blam_tags::classic::{ClassicEngine, read_classic_tag_file};
use blam_tags::fields::format_group_tag;
use blam_tags::game::GameId;
use blam_tags::layout::TagLayout;
use blam_tags_definitions::postprocess::{PostprocessReport, postprocess_group};
use blam_tags_definitions::runtime::{DecodeReport, TagGroupValue, TagReference};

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

/// One game's tags folder and definitions.
pub struct TagCache {
    game: GameId,
    tags: PathBuf,
    definitions: PathBuf,
    /// Group tag (`weap`) → group name (`weapon`).
    group_names: HashMap<String, String>,
    loaded: HashMap<(String, String), Result<Rc<LoadedTag>, TagLoadError>>,
}

impl TagCache {
    /// `tags`: the kit's tags folder; `definitions`: the folder holding each
    /// game's `definitions/<game>/`.
    pub fn new(game: GameId, tags: impl Into<PathBuf>, definitions: impl Into<PathBuf>) -> Result<TagCache, String> {
        let definitions = definitions.into();
        let meta_path = definitions.join(game.as_str()).join("_meta.json");
        let meta: serde_json::Value = std::fs::read(&meta_path)
            .map_err(|e| format!("{}: {e}", meta_path.display()))
            .and_then(|b| serde_json::from_slice(&b).map_err(|e| format!("{}: {e}", meta_path.display())))?;
        let group_names = meta
            .get("tag_index")
            .and_then(|v| v.as_object())
            .map(|m| m.iter().filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_owned()))).collect())
            .unwrap_or_default();
        Ok(TagCache { game, tags: tags.into(), definitions, group_names, loaded: HashMap::new() })
    }

    pub fn game(&self) -> GameId {
        self.game
    }

    fn classic_engine(&self) -> Option<ClassicEngine> {
        match self.game {
            GameId::HaloCe => Some(ClassicEngine::HaloCe),
            GameId::Halo2 => Some(ClassicEngine::Halo2V4),
            _ => None,
        }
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
    /// of `group` (`weapon`).
    pub fn load(&mut self, group: &str, path: &str) -> Result<Rc<LoadedTag>, TagLoadError> {
        let key = (group.to_owned(), path.to_ascii_lowercase());
        if let Some(found) = self.loaded.get(&key) {
            return found.clone();
        }
        let result = self.read(group, path).map(Rc::new);
        self.loaded.insert(key, result.clone());
        result
    }

    fn read(&self, group: &str, path: &str) -> Result<LoadedTag, TagLoadError> {
        // Tag paths use `\`; the file system wants `/`.
        let relative: PathBuf = path.split('\\').collect();
        let file = self.tags.join(relative).with_extension(group);
        let file = if file.exists() { file } else { find_case_insensitive(&self.tags, path, group).ok_or(TagLoadError::NotFound(file))? };
        let bytes = std::fs::read(&file).map_err(|e| TagLoadError::Unreadable(file.clone(), e.to_string()))?;
        let tag = match self.classic_engine() {
            Some(_) => {
                let layout = TagLayout::from_json(self.definitions.join(self.game.as_str()).join(format!("{group}.json")))
                    .map_err(|e| TagLoadError::Unreadable(file.clone(), e.to_string()))?;
                read_classic_tag_file(&bytes, layout).map_err(|e| TagLoadError::Unreadable(file.clone(), e.to_string()))?
            }
            None => TagFile::read_from_bytes(&bytes).map_err(|e| TagLoadError::Unreadable(file.clone(), e.to_string()))?,
        };
        let (mut value, report) =
            blam_tags_definitions::decode_group(group, self.game, tag.root()).ok_or_else(|| TagLoadError::NoType(group.to_owned()))?;
        let mut postprocess = PostprocessReport::default();
        postprocess_group(group, self.game, &mut *value, &mut postprocess);
        Ok(LoadedTag { group: group.to_owned(), path: path.to_owned(), value, report, postprocess })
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
