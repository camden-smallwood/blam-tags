//! Where the engine's tests get a [`TagKit`]: a game's editing kit
//! ([`kit`]), its `tags` folder (by its `BLAM_TEST_*` variable,
//! [`blam_tags::test_kits::game_kit_tags`]) read with this repository's
//! definitions through the same tables as in the app; or tags made by the test
//! ([`documents`]). A kit that is not set up skips the test with a line naming
//! the variable.
//!
//! Hosts' own tests reach these with the `test-support` feature.

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use blam_tags::game::GameId;
use blam_tags::tag_file_backends::TagSource;
use blam_tags::tag_files::tag_files_sync::TagFileStamp;
use blam_tags::tag_files::{TagFileName, TagFilesBackend, TagFilesError};
use blam_tags::{OpenTag, OpenTags, SkimmedFile, StoreId, TagBytes, TagFile, TagInstances, TagInstancesPolicy, TagStore, TagVersion};

use super::runtime_tag::RuntimeTags;
use super::{TOOL_KEPT_BYTES, TagKit};

pub use blam_tags::test_kits::{definitions_root, skip_missing};

/// `game`'s editing kit's `tags` folder, or `None` (saying which variable to
/// set) when its variable is unset or names no folder, so the test skips.
pub fn kit_root(game: GameId) -> Option<PathBuf> {
    blam_tags::test_kits::game_kit_tags(game)
}

/// `game`'s editing-kit `tags` folder, or a placeholder that does not exist
/// when its variable is unset or the game has no editing kit (a test then
/// finds no file there and skips).
pub fn kit_tags(game: GameId) -> PathBuf {
    blam_tags::test_kits::kit_var(game)
        .and_then(blam_tags::test_kits::kit_tags)
        .unwrap_or_else(|| PathBuf::from(format!("<no editing kit for {game:?}>")))
}

/// `game`'s editing kit as a loose-folder source, or `None` as [`kit_root`]
/// skips.
pub fn kit_source(game: GameId) -> Option<TagSource> {
    Some(kit_source_at(kit_root(game)?, game))
}

/// `game`'s tags folder `root` as a loose source, read with this
/// repository's definitions.
pub fn kit_source_at(root: impl Into<PathBuf>, game: GameId) -> TagSource {
    TagSource::LooseFolder { root: root.into(), game: Some(game), definitions_root: definitions_root() }
}

/// The game's editing kit with its own tables, or `None` (it says which variable
/// to set).
pub fn kit(game: GameId) -> Option<TagKit> {
    kit_in(game, &OpenTags::default())
}

/// [`kit`] with the tags that `open` holds, now or later, in place of its files.
pub(crate) fn kit_in(game: GameId, open: &OpenTags) -> Option<TagKit> {
    let instances = TagInstances::new(TagInstancesPolicy { kept_bytes: TOOL_KEPT_BYTES });
    let store = TagStore::new(Arc::new(kit_source(game)?), instances, open.clone());
    Some(TagKit::new(store, definitions_root().into(), RuntimeTags::new(TOOL_KEPT_BYTES)))
}

/// [`kit`] without the files and folders `missing`, by their paths under the kit
/// folder: a tag as `tags\shaders\final_composite_hlsl.hlsl_include`. The kit on
/// the disk stays as it is.
pub fn kit_without(game: GameId, missing: &[&str]) -> Option<TagKit> {
    let files = LessFiles { files: kit_source(game)?, missing: missing.iter().map(|path| path.to_ascii_lowercase()).collect() };
    let instances = TagInstances::new(TagInstancesPolicy { kept_bytes: TOOL_KEPT_BYTES });
    let store = TagStore::new(Arc::new(files), instances, OpenTags::default());
    Some(TagKit::new(store, definitions_root().into(), RuntimeTags::new(TOOL_KEPT_BYTES)).hiding(missing))
}

/// A kit's tags without those whose files are `missing`.
struct LessFiles {
    files: TagSource,
    missing: Vec<String>,
}

impl LessFiles {
    fn check(&self, tag: &TagFileName) -> Result<(), TagFilesError> {
        if self.hides(tag) { Err(TagFilesError::NotFound(format!("{}: taken away", tag.name).into())) } else { Ok(()) }
    }

    fn hides(&self, tag: &TagFileName) -> bool {
        let file = format!(r"tags\{}.{}", tag.name, tag.group_name).to_ascii_lowercase();
        self.missing.contains(&file)
    }
}

impl TagFilesBackend for LessFiles {
    fn store_id(&self) -> StoreId {
        self.files.store_id()
    }

    fn game(&self) -> Option<GameId> {
        TagFilesBackend::game(&self.files)
    }

    fn root_directory_path(&self) -> &Path {
        self.files.root_directory_path()
    }

    fn load_from_backend(&self, tag: &TagFileName) -> Result<Arc<TagFile>, TagFilesError> {
        self.check(tag)?;
        self.files.load_from_backend(tag)
    }

    fn load_stamped_from_backend(&self, tag: &TagFileName) -> Result<(Arc<TagFile>, Option<TagFileStamp>), TagFilesError> {
        self.check(tag)?;
        self.files.load_stamped_from_backend(tag)
    }

    fn tag_version(&self, tag: &TagFileName) -> TagVersion {
        if self.hides(tag) { TagVersion::Missing } else { self.files.tag_version(tag) }
    }

    fn tag_file_read_only(&self, tag: &TagFileName) -> bool {
        self.files.tag_file_read_only(tag)
    }

    fn tag_file_path(&self, tag: &TagFileName) -> Option<PathBuf> {
        self.files.tag_file_path(tag)
    }

    fn tag_file_name_from_path(&self, path: &Path) -> Option<TagFileName> {
        self.files.tag_file_name_from_path(path)
    }

    fn supports_direct_ranges(&self) -> bool {
        self.files.supports_direct_ranges()
    }

    fn read_range(&self, tag: &TagFileName, version: &TagVersion, range: Range<u64>) -> Option<Result<TagBytes, TagFilesError>> {
        if let Err(error) = self.check(tag) {
            return Some(Err(error));
        }
        self.files.read_range(tag, version, range)
    }

    fn skim_from_backend(&self, tag: &TagFileName) -> Result<SkimmedFile, TagFilesError> {
        self.check(tag)?;
        self.files.skim_from_backend(tag)
    }
}

/// A kit of documents only, for tests without files. Every other tag is missing.
pub fn documents(game: GameId, tags: Vec<(&[u8; 4], &str, TagFile)>) -> TagKit {
    let open = OpenTags::default();
    let kit = documents_in(game, &open);
    for (group, name, tag) in tags {
        open_document(&kit, &open, *group, name, tag);
    }
    kit
}

/// [`documents`] of whatever `open` holds, now or later.
pub(crate) fn documents_in(game: GameId, open: &OpenTags) -> TagKit {
    let instances = TagInstances::new(TagInstancesPolicy { kept_bytes: TOOL_KEPT_BYTES });
    let store = TagStore::new(Arc::new(NoTagFiles(game)), instances, open.clone());
    TagKit::new(store, definitions_root().into(), RuntimeTags::new(TOOL_KEPT_BYTES))
}

/// Opens `tag` in `kit`, or puts it in the place of the one that is open under
/// this name: each time a version no job has seen.
pub(crate) fn open_document(kit: &TagKit, open: &OpenTags, group: [u8; 4], name: &str, tag: TagFile) {
    static OPENED: AtomicU64 = AtomicU64::new(1);
    let key = kit.tags().key((&group, name)).unwrap_or_else(|error| panic!("{name}: {error}"));
    let version = TagVersion::Document { id: OPENED.fetch_add(1, Ordering::Relaxed), revision: 0 };
    open.set(key, OpenTag { tag: Arc::new(tag), version });
}

/// A store without a file.
struct NoTagFiles(GameId);

impl TagFilesBackend for NoTagFiles {
    fn store_id(&self) -> StoreId {
        StoreId::of(self.root_directory_path(), Some(self.0), None)
    }

    fn game(&self) -> Option<GameId> {
        Some(self.0)
    }

    fn root_directory_path(&self) -> &Path {
        Path::new("")
    }

    fn load_from_backend(&self, tag: &TagFileName) -> Result<Arc<TagFile>, TagFilesError> {
        Err(TagFilesError::NotFound(format!("{}: no such tag", tag.name).into()))
    }

    fn tag_version(&self, _: &TagFileName) -> TagVersion {
        TagVersion::Missing
    }

    fn tag_file_read_only(&self, _: &TagFileName) -> bool {
        true
    }

    fn tag_file_path(&self, _: &TagFileName) -> Option<PathBuf> {
        None
    }

    fn tag_file_name_from_path(&self, _: &Path) -> Option<TagFileName> {
        None
    }
}

/// Every tag under `folder`, inside the kit's `tags` folder `root`, whose
/// file has `extension`: tag paths relative to `root`, `\`-separated,
/// without the extension, sorted so a sweep reads them in one order.
pub fn tags_under(root: &Path, folder: &Path, extension: &str) -> Vec<String> {
    let mut tags = Vec::new();
    let mut stack = vec![folder.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = std::fs::read_dir(&dir).unwrap_or_else(|error| panic!("{}: {error}", dir.display()));
        for path in entries.flatten().map(|entry| entry.path()) {
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|known| known == extension) {
                let relative = path.strip_prefix(root).unwrap_or(&path).with_extension("");
                tags.push(relative.to_string_lossy().replace('/', "\\"));
            }
        }
    }
    tags.sort();
    tags
}
