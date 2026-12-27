//! Where tags are kept, and reading a tag out of each kind of store: the
//! tools' tag-file backends (reach-tool_faux `tag_files.h:28`,
//! `s_tag_files_shim`: "one table per kind of store"), as [`TagSource`], which
//! implements the core's
//! [`TagFilesBackend`].
//!
//! A [`TagSource`] is a loose tags folder ([`single_tag_file_backend`]), a
//! single tag file, a monolithic tag cache ([`crate::monolithic`]), or a set
//! of mounted Campaign Evolved containers (`tag_files_iostore`, with the
//! `iostore` feature). A [`TagEntry`] names one tag in a source and where its
//! bytes are ([`TagEntryLocation`]).
//!
//! Every read here is raw: a fresh parse, not kept. The instance table
//! (`tag_files::tag_groups::tag_instances`) keeps tags, reads through the
//! backend, and asks it for the version of a tag
//! ([`TagFilesBackend::tag_version`]) to know whether what it keeps still
//! holds. Every kind of store answers that: a loose file by its size and time,
//! a tag inside a container or a cache by the file that holds it
//! ([`MountId`](crate::tag_files::tag_key::MountId)).
//!
//! A tag file is open no longer than it takes to read it, and is never mapped:
//! the kit's own tools write to the same files.

use std::borrow::Cow;
use std::collections::HashSet;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::game::GameId;
use crate::monolithic::MonolithicCache;
use crate::tag_files::tag_files_sync::TagFileStamp;
use crate::tag_files::tag_key::{StoreId, TagVersion};
use crate::tag_files::tag_payload::TagBytes;
use crate::tag_files::tag_skim::SkimmedFile;
use crate::tag_files::{TagFileName, TagFilesBackend, TagFilesError};
use crate::text::TagNameIndex;
use crate::TagFile;

pub mod single_tag_file_backend;
#[cfg(feature = "test-kits")]
pub mod read_stats;
pub mod tag_files_scan;
#[cfg(feature = "iostore")]
pub mod tag_files_iostore;

#[cfg(feature = "iostore")]
use tag_files_iostore::{ContainerPackageIndex, ContainerTagIndex, MountedContainer, ShippedTagIndex};

#[derive(Clone)]
/// A stable browser entry identifying one tag within a [`TagSource`].
///
/// `key` is the application identity used by tabs and caches; `display_path`
/// is user-facing and is not necessarily an absolute filesystem path.
/// Callers must preserve `key` across tree rebuilds so open documents remain
/// associated with the same on-disk or monolithic tag.
pub struct TagEntry {
    pub key: String,
    pub display_path: String,
    pub group_tag: u32,
    /// The group's definition name, shared through [`intern_group_name`]: a
    /// kit holds tens of thousands of entries but only about 150 distinct
    /// names, so every entry of one group points at one allocation and a
    /// clone of the entry copies a pointer, not the name.
    pub group_name: Option<Arc<str>>,
    pub location: TagEntryLocation,
}

/// The one shared copy of the group name `name`.
///
/// Process-wide, because entries of every source and kit carry names from the
/// same small set (the definitions' group names, about 150 per game), and an
/// entry built by one source is cloned into another's list. The set only
/// grows by a name the first time it is seen, so it stays bounded by the
/// names the definitions and the index rows actually hold. The string is the
/// name exactly as given: the index, session and preferences read and write
/// the same text they always did.
pub fn intern_group_name(name: &str) -> Arc<str> {
    static NAMES: std::sync::OnceLock<std::sync::Mutex<HashSet<Arc<str>>>> = std::sync::OnceLock::new();
    let mut names = NAMES
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(shared) = names.get(name) {
        return Arc::clone(shared);
    }
    let shared: Arc<str> = Arc::from(name);
    names.insert(Arc::clone(&shared));
    shared
}

/// `group_tag`'s name in `names`, as the shared copy [`TagEntry::group_name`]
/// holds.
pub fn indexed_group_name(names: &TagNameIndex, group_tag: u32) -> Option<Arc<str>> {
    names.name_for(group_tag).map(intern_group_name)
}

#[derive(Clone)]
/// Physical storage backing a [`TagEntry`].
/// The location is interpreted only together with the owning [`TagSource`]; a
/// loose path does not by itself carry the game definitions needed to parse it.
pub enum TagEntryLocation {
    LooseFile(PathBuf),
    Monolithic {
        name: String,
        group_tag: u32,
    },
    /// A tag inside a mounted UE5 IoStore container (Halo: Campaign Evolved).
    /// `container` indexes the owning [`TagSource::IoStoreContainerSet`]'s
    /// `containers` (its provenance — which pak the tag came from, needed by the
    /// write/repack path). `rel_path` is the container-relative path of the
    /// `.ubulk` payload in its **original case** (the IoStore directory index is
    /// case-sensitive), whose bytes are a self-describing Reach MCC tag.
    Container {
        container: usize,
        rel_path: String,
    },
    /// A brand-new Campaign Evolved tag that does not exist in any mounted pak
    /// yet — it lives only in memory (the editor's open document) until the user
    /// Saves (writes a new `_P` override container) or Exports a Mod. There is
    /// no backing `.ubulk` to read, so the document is authoritative.
    ///
    /// `template` says where the package wrapper comes from. `package` is the
    /// target UE package path `"/Game/Tags/<rel>-<group>"`.
    NewContainer {
        template: NewContainerTemplate,
        package: String,
        group_tag: u32,
    },
}

/// Where a brand-new Campaign Evolved tag's Unreal `.uasset` wrapper comes from.
///
/// Cloning a same-group tag was the only option for a long time, which meant a
/// group the game ships no tag of could not be authored at all — 26 of the 140
/// defined groups, `cinematic_scene` among them. The wrapper is derivable for
/// exactly those groups, so the source of it is a choice now rather than a
/// precondition.
#[derive(Clone, Debug)]
pub enum NewContainerTemplate {
    /// An existing same-group tag's `.uasset` in a mounted container, cloned
    /// and given the new tag's identity. `container` indexes the owning
    /// [`TagSource::IoStoreContainerSet`]'s `containers`.
    Donor { container: usize, rel_path: String },
    /// No tag of this group ships, so the wrapper is derived from the group's
    /// own rules by `blam_tags::iostore::asset::tag_package`. Only possible for
    /// a group whose class adds nothing over `BlamTagDataAssetBase`; the group
    /// long name is carried because deriving needs it and `group_tag` alone
    /// cannot produce it.
    Derived { group: String },
    /// A copy of a shipped tag, made by Save As: that tag's own `.uasset`
    /// (`rel_path` in `container`), kept with the Unreal bindings it carries.
    /// `source` is that tag's project identity, which finds it again after a
    /// remount. A donor will not do in its place: another tag's wrapper would
    /// bind the copy to that tag's assets.
    Copy {
        container: usize,
        rel_path: String,
        source: String,
    },
}


#[derive(Clone)]
/// The source-aware context required to read tags correctly.
///
/// Classic loose tags must retain the `LooseFolder` game and definitions root;
/// they cannot be treated as self-describing MCC tag bytes.
/// Clones deliberately share monolithic cache storage while keeping loose-file
/// parsing context explicit.
pub enum TagSource {
    SingleFile {
        path: PathBuf,
    },
    LooseFolder {
        root: PathBuf,
        game: Option<GameId>,
        definitions_root: PathBuf,
    },
    MonolithicCache {
        root: PathBuf,
        cache: Arc<MonolithicCache>,
    },
    /// One or more mounted UE5 IoStore containers (`.utoc`/`.ucas`) presented as
    /// a single read-only virtual filesystem of Reach tags. `root` is the `Paks`
    /// directory; `containers` are the individual mounted packs (base + level
    /// chunks), each shared behind an `Arc` so reads don't reopen or re-mmap.
    #[cfg(feature = "iostore")]
    IoStoreContainerSet {
        root: PathBuf,
        containers: Vec<MountedContainer>,
        /// Tag-reference → container payload lookup, built at mount time so
        /// resolving a reference agrees with the browser tree by construction.
        index: Arc<ContainerTagIndex>,
        /// Cooked package-name lookup over the same containers, for following
        /// UE package imports (Campaign Evolved's audio binding).
        packages: Arc<ContainerPackageIndex>,
        /// Where the *game's own* copy of each mounted tag lives, ignoring any
        /// mod mounted over it. The mount layers mods last-wins, exactly as the
        /// game does, so without this the only reachable copy of a modded tag is
        /// the mod's — and every "what does this change about the game?"
        /// question answered itself with "nothing".
        shipped: Arc<ShippedTagIndex>,
    },
}


impl TagSource {
    /// The game its tags are for, where it says. Mounted containers only ever
    /// hold Campaign Evolved's; a single file and a cache do not know.
    pub fn game(&self) -> Option<GameId> {
        match self {
            TagSource::LooseFolder { game, .. } => *game,
            #[cfg(feature = "iostore")]
            TagSource::IoStoreContainerSet { .. } => Some(GameId::CampaignEvolved),
            _ => None,
        }
    }

    /// The definitions folder a loose folder reads its tags with; `None` for
    /// every other source.
    pub fn definitions_root(&self) -> Option<&Path> {
        match self {
            TagSource::LooseFolder { definitions_root, .. } => Some(definitions_root),
            _ => None,
        }
    }

    /// A loose folder's tags folder; `None` for every other source.
    pub fn loose_root(&self) -> Option<&Path> {
        match self {
            TagSource::LooseFolder { root, .. } => Some(root),
            _ => None,
        }
    }

    /// Whether this is a loose tags folder, the one source whose files can
    /// be changed in place.
    pub fn is_loose_folder(&self) -> bool {
        matches!(self, TagSource::LooseFolder { .. })
    }

    /// Whether this is a set of mounted Campaign Evolved containers.
    pub fn is_container_set(&self) -> bool {
        #[cfg(feature = "iostore")]
        return matches!(self, TagSource::IoStoreContainerSet { .. });
        #[cfg(not(feature = "iostore"))]
        false
    }

    pub fn origin_label(&self) -> String {
        match self {
            TagSource::SingleFile { path } => format!("File: {}", path.display()),
            TagSource::LooseFolder { root, .. } => format!("Folder: {}", root.display()),
            TagSource::MonolithicCache { root, .. } => {
                format!("Monolithic cache: {}", root.display())
            }
            #[cfg(feature = "iostore")]
            TagSource::IoStoreContainerSet {
                root, containers, ..
            } => {
                format!("Containers ({}): {}", containers.len(), root.display())
            }
        }
    }

    /// The path this source was mounted from: a file for a single tag, a
    /// directory for everything else. Identifies the source across runs, which
    /// is what per-source sidecars key on.
    pub fn root_path(&self) -> &Path {
        match self {
            TagSource::SingleFile { path } => path,
            TagSource::LooseFolder { root, .. } => root,
            TagSource::MonolithicCache { root, .. } => root,
            #[cfg(feature = "iostore")]
            TagSource::IoStoreContainerSet { root, .. } => root,
        }
    }
}

/// The three folders of a loose editing kit: the kit root (where its tools live
/// and run from), its tags folder, and its data folder.
///
/// This is the one place a kit's root and data folder are worked out from its
/// tags folder. Everything that needs either asks for the layout instead of
/// taking the tags folder's parent or appending `data` itself, so the rule can
/// change in one place.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KitLayout {
    pub root: PathBuf,
    pub tags: PathBuf,
    pub data: PathBuf,
}

impl KitLayout {
    /// The layout around a tags folder: its parent is the kit root, and the
    /// data folder is `<root>/data`, whether or not it exists yet. `None` for a
    /// tags folder with no parent.
    pub fn from_tags_folder(tags: &Path) -> Option<Self> {
        let root = tags.parent()?.to_path_buf();
        Some(Self {
            data: root.join("data"),
            tags: tags.to_path_buf(),
            root,
        })
    }

    /// The data folder for `language`: the data folder itself for the default
    /// language, otherwise its `_<language>` sibling (`data` → `data_french`),
    /// which is where the tools read and write non-default languages.
    pub fn data_for_language(&self, language: Option<&str>) -> PathBuf {
        let Some(language) = language else {
            return self.data.clone();
        };
        let mut name = self
            .data
            .file_name()
            .map(std::ffi::OsStr::to_os_string)
            .unwrap_or_else(|| "data".into());
        name.push(format!("_{language}"));
        self.data.with_file_name(name)
    }

    /// Whether the data folder is the root's own `data` folder.
    pub fn data_is_root_data_folder(&self) -> bool {
        self.data
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.eq_ignore_ascii_case("data"))
            && self.data.parent() == Some(self.root.as_path())
    }

    /// Whether the tags folder is the root's own `tags` folder, the only one the
    /// Halo 3-era tools can see: they open `tags\...` relative to the folder they
    /// run in and take no option to look elsewhere.
    pub fn tags_is_root_tags_folder(&self) -> bool {
        self.tags
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.eq_ignore_ascii_case("tags"))
            && self.tags.parent() == Some(self.root.as_path())
    }
}

impl TagSource {
    /// The `tags` folder of a source whose tags are files of their own: the
    /// loose folder, or the folder a single file's references resolve against
    /// (the `tags` folder above it, else its own). `None` for the others.
    fn tag_files_root(&self) -> Option<Cow<'_, Path>> {
        match self {
            TagSource::LooseFolder { root, .. } => Some(Cow::Borrowed(root.as_path())),
            TagSource::SingleFile { path } => crate::paths::derive_tags_root(path)
                .or_else(|| path.parent().map(Path::to_path_buf))
                .map(Cow::Owned),
            TagSource::MonolithicCache { .. } => None,
            #[cfg(feature = "iostore")]
            TagSource::IoStoreContainerSet { .. } => None,
        }
    }

    /// Whether the tags are laid out as the 1999 Halo CE tools keep them: a
    /// tag is known by its group and name, and its file is
    /// `<group name>\<name>`, without an extension.
    fn has_group_folders(&self) -> bool {
        self.game() == Some(GameId::HaloCeSpeartest)
    }

    /// The path of `tag`'s file under the tags folder, and its extension.
    fn file_name<'a>(&self, tag: &'a TagFileName) -> (String, &'a str) {
        let name = spelled_name(tag);
        if self.has_group_folders() { (format!("{}\\{name}", tag.group_name), "") } else { (name, &tag.group_name) }
    }

    /// The file of the tag `tag`, found as
    /// [`single_tag_file_backend::find_tag_file`] finds it. `None` for a tag
    /// that is not there, or a source whose tags are not files.
    fn tag_file(&self, tag: &TagFileName) -> Option<PathBuf> {
        let (name, extension) = self.file_name(tag);
        single_tag_file_backend::find_tag_file(&self.tag_files_root()?, &name, extension)
    }

    /// The file to read the tag `tag` from: the one that is there, else the
    /// one the name spells, so that a failed read names a path.
    fn tag_file_to_read(&self, tag: &TagFileName) -> Result<PathBuf, TagFilesError> {
        self.tag_file(tag).or_else(|| self.tag_file_path(tag)).ok_or_else(|| {
            TagFilesError::NotFound(format!("could not derive a tag root for {}", self.root_path().display()).into())
        })
    }

    /// Stamp the same bytes the parser consumes when the instance table
    /// needs to recognize a metadata-only change later.
    fn load_loose_tag(
        &self, tag: &TagFileName, game: Option<GameId>, definitions_root: &Path, stamped: bool,
    ) -> Result<(Arc<TagFile>, Option<TagFileStamp>), TagFilesError> {
        let path = self.tag_file_to_read(tag)?;
        (|| {
            let metadata = stamped.then(|| std::fs::metadata(&path)).transpose()?;
            #[cfg(feature = "test-kits")]
            let bytes = single_tag_file_backend::read_observed_file(&path, Some(tag.group_tag))?;
            #[cfg(not(feature = "test-kits"))]
            let bytes = std::fs::read(&path)?;
            #[cfg(feature = "test-kits")]
            read_stats::whole(bytes.len());
            let stamp = metadata.map(|metadata| TagFileStamp::of(&metadata, &bytes));
            let parsed =
                single_tag_file_backend::parse_loose_tag_vec(bytes, tag.group_tag, Some(&tag.group_name), game, definitions_root)?;
            Ok((Arc::new(parsed), stamp))
        })()
        .map_err(backend_error)
    }

    /// The pack the tag `tag` is read from, and its path in it.
    #[cfg(feature = "iostore")]
    fn mounted_member(&self, tag: &TagFileName) -> Result<(&MountedContainer, &str), TagFilesError> {
        let reference = spelled_name(tag);
        self.container_member(tag.group_tag, &reference).ok_or_else(|| {
            TagFilesError::NotFound(
                format!(
                    "read {reference}.{} failed: {reference} ({}) not found in mounted containers",
                    tag.group_name,
                    crate::format_group_tag(tag.group_tag)
                )
                .into(),
            )
        })
    }
}

/// The name of `tag` with the tag paths' own separator. Its letter case stays
/// as the reference spells it: some disks tell cases apart.
fn spelled_name(tag: &TagFileName) -> String {
    tag.name.replace('/', "\\")
}

/// A read's failure, as a store's error: a file or entry that is not there is
/// [`TagFilesError::NotFound`], anything else unreadable. The whole chain is
/// kept.
fn backend_error(error: anyhow::Error) -> TagFilesError {
    let missing = error
        .chain()
        .any(|cause| cause.downcast_ref::<std::io::Error>().is_some_and(single_tag_file_backend::is_absent));
    let boxed: Box<dyn std::error::Error + Send + Sync> = error.into();
    if missing { TagFilesError::NotFound(boxed) } else { TagFilesError::Unreadable(boxed) }
}

impl TagFilesBackend for TagSource {
    fn store_id(&self) -> StoreId {
        StoreId::of(self.root_path(), TagSource::game(self), self.definitions_root())
    }

    fn game(&self) -> Option<GameId> {
        TagSource::game(self)
    }

    fn root_directory_path(&self) -> &Path {
        self.root_path()
    }

    fn load_from_backend(&self, tag: &TagFileName) -> Result<Arc<TagFile>, TagFilesError> {
        let extension = tag.group_name.as_str();
        match self {
            TagSource::LooseFolder { game, definitions_root, .. } => {
                self.load_loose_tag(tag, *game, definitions_root, false).map(|(tag, _)| tag)
            }
            TagSource::SingleFile { .. } => {
                let path = self.tag_file_to_read(tag)?;
                #[cfg(feature = "test-kits")]
                let parsed = single_tag_file_backend::read_observed_file(&path, Some(tag.group_tag))
                    .map_err(crate::TagReadError::Io)
                    .and_then(TagFile::read_from_vec);
                #[cfg(not(feature = "test-kits"))]
                let parsed = TagFile::read(&path);
                parsed.map(Arc::new).map_err(|error| {
                    let missing = matches!(&error, crate::TagReadError::Io(io) if single_tag_file_backend::is_absent(io));
                    let boxed = format!("read {} failed: {error}", path.display()).into();
                    if missing { TagFilesError::NotFound(boxed) } else { TagFilesError::Unreadable(boxed) }
                })
            }
            TagSource::MonolithicCache { cache, .. } => {
                let reference = spelled_name(tag);
                let entry = cache.find_tag(tag.group_tag, &reference).ok_or_else(|| {
                    TagFilesError::NotFound(format!("read {reference}.{extension} failed: not found in the cache").into())
                })?;
                cache
                    .read_tag(entry)
                    .map(Arc::new)
                    .map_err(|error| TagFilesError::Unreadable(format!("read {reference}.{extension} failed: {error}").into()))
            }
            #[cfg(feature = "iostore")]
            TagSource::IoStoreContainerSet { .. } => {
                let reference = spelled_name(tag);
                let (mounted, rel_path) = self.mounted_member(tag)?;
                mounted
                    .read_tag(rel_path, rel_path)
                    .map(Arc::new)
                    .map_err(|error| TagFilesError::Unreadable(format!("read {reference}.{extension} failed: {error}").into()))
            }
        }
    }

    fn load_stamped_from_backend(
        &self,
        tag: &TagFileName,
    ) -> Result<(Arc<TagFile>, Option<TagFileStamp>), TagFilesError> {
        match self {
            TagSource::LooseFolder { game, definitions_root, .. } => {
                self.load_loose_tag(tag, *game, definitions_root, true)
            }
            _ => self.load_from_backend(tag).map(|tag| (tag, None)),
        }
    }

    fn tag_version(&self, tag: &TagFileName) -> TagVersion {
        match self {
            TagSource::LooseFolder { .. } | TagSource::SingleFile { .. } => {
                let Some(root) = self.tag_files_root() else {
                    return TagVersion::Missing;
                };
                let (name, extension) = self.file_name(tag);
                single_tag_file_backend::loose_tag_version(&root, &name, extension)
            }
            TagSource::MonolithicCache { cache, .. } => match cache.find_tag(tag.group_tag, &spelled_name(tag)) {
                Some(_) => TagVersion::Packed(cache.mount_id()),
                None => TagVersion::Missing,
            },
            // The pack the reference resolves to now: a mod that is mounted
            // over a tag changes that tag's version and no other's.
            #[cfg(feature = "iostore")]
            TagSource::IoStoreContainerSet { .. } => match self.container_member(tag.group_tag, &spelled_name(tag)) {
                Some((mounted, _)) => TagVersion::Packed(mounted.mount_id()),
                None => TagVersion::Missing,
            },
        }
    }

    fn tag_file_read_only(&self, tag: &TagFileName) -> bool {
        match self {
            TagSource::LooseFolder { .. } | TagSource::SingleFile { .. } => self
                .tag_file(tag)
                .and_then(|path| std::fs::metadata(path).ok())
                .is_none_or(|metadata| metadata.permissions().readonly()),
            // A cache's tags are compiled; containers are written back only
            // through a new override container, never in place.
            TagSource::MonolithicCache { .. } => true,
            #[cfg(feature = "iostore")]
            TagSource::IoStoreContainerSet { .. } => true,
        }
    }

    /// The path the name spells, unchecked: asked on every load, so no disk
    /// access; a read finds the file in another letter case.
    fn tag_file_path(&self, tag: &TagFileName) -> Option<PathBuf> {
        let (name, extension) = self.file_name(tag);
        Some(crate::paths::resolve_tag_path(&self.tag_files_root()?, &name, extension))
    }

    fn tag_file_name_from_path(&self, path: &Path) -> Option<TagFileName> {
        let TagSource::LooseFolder { root, game, definitions_root } = self else {
            return None;
        };
        let relative = path.strip_prefix(root).ok()?;
        let (group_name, name) = if self.has_group_folders() {
            let mut folders = relative.components();
            (folders.next()?.as_os_str().to_str()?.to_owned(), crate::paths::relative_tag_path(folders.as_path()))
        } else {
            let extension = relative.extension()?.to_str()?.to_owned();
            (extension, crate::paths::relative_tag_path(&relative.with_extension("")))
        };
        if name.is_empty() {
            return None;
        }
        let group_tag = single_tag_file_backend::game_group_names(definitions_root, (*game)?).ok()?.group_tag_for(&group_name)?;
        Some(TagFileName { group_tag, group_name, name })
    }

    fn supports_direct_ranges(&self) -> bool {
        matches!(self, TagSource::LooseFolder { .. } | TagSource::SingleFile { .. })
    }

    /// The version is the caller's to compare, before and after the read: a
    /// loose file can be replaced while it is read.
    fn read_range(
        &self,
        tag: &TagFileName,
        _version: &TagVersion,
        range: Range<u64>,
    ) -> Option<Result<TagBytes, TagFilesError>> {
        match self {
            TagSource::LooseFolder { .. } | TagSource::SingleFile { .. } => {
                Some(self.tag_file_to_read(tag).and_then(|path| {
                    single_tag_file_backend::read_range_at_path(&path, range, #[cfg(feature = "test-kits")] Some(tag.group_tag))
                        .map(TagBytes::of)
                        .map_err(|error| backend_error(anyhow::Error::new(error).context(format!("read {} failed", path.display()))))
                }))
            }
            // A cached tag is put together from several blocks when it is
            // read; no range of a file is what the tag holds.
            TagSource::MonolithicCache { .. } => None,
            #[cfg(feature = "iostore")]
            TagSource::IoStoreContainerSet { .. } => Some(self.mounted_member(tag).and_then(|(mounted, rel_path)| {
                mounted.read_range(rel_path, range).map(TagBytes::of).map_err(|error| TagFilesError::Unreadable(error.into()))
            })),
        }
    }

    fn skim_from_backend(&self, tag: &TagFileName) -> Result<SkimmedFile, TagFilesError> {
        let extension = tag.group_name.as_str();
        match self {
            TagSource::LooseFolder { game, definitions_root, .. } => {
                let path = self.tag_file_to_read(tag)?;
                single_tag_file_backend::skim_loose_tag(&path, tag.group_tag, Some(extension), *game, definitions_root)
                    .map_err(backend_error)
            }
            TagSource::SingleFile { .. } => {
                let path = self.tag_file_to_read(tag)?;
                single_tag_file_backend::skim_file_at_path(&path, #[cfg(feature = "test-kits")] Some(tag.group_tag))
                    .map_err(|error| backend_error(error.context(format!("read {} failed", path.display()))))
            }
            // A cached tag's resources are put together from other blocks of
            // the cache, which needs the whole tag.
            TagSource::MonolithicCache { .. } => self.load_from_backend(tag).map(SkimmedFile::whole),
            #[cfg(feature = "iostore")]
            TagSource::IoStoreContainerSet { .. } => {
                let (mounted, rel_path) = self.mounted_member(tag)?;
                mounted.skim_tag(rel_path, rel_path).map_err(|error| {
                    let reference = spelled_name(tag);
                    TagFilesError::Unreadable(format!("read {reference}.{extension} failed: {error}").into())
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One name, one allocation: equal names share it, the text is kept
    /// exactly (case and punctuation included), and different names do not
    /// collapse into one.
    #[test]
    fn group_names_are_interned_by_exact_text() {
        let first = intern_group_name("render_model");
        let again = intern_group_name(&String::from("render_model"));
        assert!(Arc::ptr_eq(&first, &again));
        assert_eq!(&*first, "render_model");
        let other_case = intern_group_name("Render_Model");
        assert!(!Arc::ptr_eq(&first, &other_case));
        assert_eq!(&*other_case, "Render_Model");
        assert!(!Arc::ptr_eq(&first, &intern_group_name("model")));
    }

    /// An indexed name is the shared copy, and a group the index does not
    /// name has none.
    #[test]
    fn an_indexed_group_name_is_the_shared_copy() {
        let names =
            TagNameIndex::from_meta_json(&serde_json::json!({ "tag_index": { "bipd": "biped" } })).unwrap();
        let indexed = indexed_group_name(&names, u32::from_be_bytes(*b"bipd")).unwrap();
        assert_eq!(&*indexed, "biped");
        assert!(Arc::ptr_eq(&indexed, &intern_group_name("biped")));
        assert_eq!(indexed_group_name(&names, u32::from_be_bytes(*b"zzz?")), None);
    }

    #[test]
    fn a_kits_root_and_data_sit_beside_its_tags_folder() {
        let layout = KitLayout::from_tags_folder(Path::new("/ek/tags")).unwrap();
        assert_eq!(layout.root, PathBuf::from("/ek"));
        assert_eq!(layout.tags, PathBuf::from("/ek/tags"));
        assert_eq!(layout.data, PathBuf::from("/ek/data"));
        assert!(layout.tags_is_root_tags_folder());
    }

    /// A folder of loose tags with another name still has its parent for a
    /// root, the same as the terminal and sound extraction always used; the
    /// tools can't see it, so scenario launching refuses it.
    #[test]
    fn a_tags_folder_with_another_name_is_not_the_tools_folder() {
        let layout = KitLayout::from_tags_folder(Path::new("/ek/tags_moda")).unwrap();
        assert_eq!(layout.root, PathBuf::from("/ek"));
        assert_eq!(layout.data, PathBuf::from("/ek/data"));
        assert!(!layout.tags_is_root_tags_folder());
        assert!(KitLayout::from_tags_folder(Path::new("/")).is_none());
    }

    #[test]
    fn non_default_languages_use_the_data_folders_language_sibling() {
        let layout = KitLayout::from_tags_folder(Path::new("/ek/tags")).unwrap();
        assert_eq!(layout.data_for_language(None), PathBuf::from("/ek/data"));
        assert_eq!(
            layout.data_for_language(Some("french")),
            PathBuf::from("/ek/data_french")
        );
    }
}
