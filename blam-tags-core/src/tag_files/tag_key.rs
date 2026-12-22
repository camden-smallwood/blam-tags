//! What a tag is called, where it comes from and which state of it somebody
//! read: the names every table of tags, finished forms and dependencies uses.
//!
//! - [`TagName`]: a tag's name in the one spelling that is compared.
//! - [`StoreId`]: one place tags come from (a kit, a mounted game, a file).
//! - [`TagKey`]: store, group and name. The one key of a tag in the process.
//! - [`TagVersion`]: which state of the tag's content.
//! - [`TagHandle`]: a raw tag with its key and the version it was read at.
//!
//! The spelling of a reference is [`TagFileName`]; it is what a store opens.
//! A [`TagName`] never goes to a disk: some tell letter cases apart.

use std::collections::HashMap;
use std::num::{NonZeroU32, NonZeroU64};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use crate::game::GameId;
use crate::tag_files::TagFileName;
use crate::tag_files::single_tag_file::TagFile;
use crate::tag_files::tag_files_sync::TagFileStamp;

/// A tag's name as names compare: `\` between folders, lower case, no
/// extension (the games' tag names ignore case, and references spell them in
/// any). Cloning is one count.
///
/// Never hand it to the file system: a store wants the spelling of the
/// reference ([`TagFileName`]).
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TagName(Arc<str>);

impl TagName {
    pub fn new(spelled: &str) -> Self {
        // Most names already are in this spelling: one copy then, not two.
        if spelled.bytes().any(|byte| byte == b'/' || byte.is_ascii_uppercase()) {
            Self(spelled.replace('/', "\\").to_ascii_lowercase().into())
        } else {
            Self(spelled.into())
        }
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for TagName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::fmt::Debug for TagName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&*self.0, f)
    }
}

/// A map keyed by names is asked with a text that is already in their
/// spelling.
impl std::borrow::Borrow<str> for TagName {
    fn borrow(&self) -> &str {
        &self.0
    }
}

/// One place tags come from: the same root folder, game and definitions
/// folder always give the same id in one run of the program.
///
/// Mods and unsaved documents do not change it: they change versions. The
/// number means nothing outside the process; never write it to a file.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct StoreId(NonZeroU32);

/// What a [`StoreId`] stands for: the root, the game and the definitions
/// folder, the paths in the spelling [`compared_path`] gives.
type StoreParts = (PathBuf, Option<GameId>, Option<PathBuf>);

impl StoreId {
    pub fn of(root: &Path, game: Option<GameId>, definitions_root: Option<&Path>) -> Self {
        // Numbers given out by a table, not a hash of the paths: two kits
        // must never share one.
        static STORES: OnceLock<Mutex<HashMap<StoreParts, NonZeroU32>>> = OnceLock::new();
        let parts = (compared_path(root), game, definitions_root.map(compared_path));
        let mut stores = STORES.get_or_init(Mutex::default).lock().unwrap_or_else(PoisonError::into_inner);
        // Nothing leaves the table, so its length is the last number given.
        let next = NonZeroU32::MIN.saturating_add(stores.len() as u32);
        Self(*stores.entry(parts).or_insert(next))
    }
}

/// `path` as the ids compare it: without `.` parts and trailing separators,
/// and without letter case where the platform's file systems ignore it.
fn compared_path(path: &Path) -> PathBuf {
    let plain: PathBuf = path.components().collect();
    if cfg!(any(windows, target_os = "macos")) {
        PathBuf::from(plain.to_string_lossy().to_lowercase())
    } else {
        plain
    }
}

/// A tag, or another file of the kit ([`Self::KIT_FILE`]), in the process.
#[derive(Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct TagKey {
    pub store: StoreId,
    /// The group's four-character code (`scnr`).
    pub group: u32,
    pub name: TagName,
}

impl TagKey {
    /// `group` of a file of the kit that is not a tag (shader source, a
    /// font). `name` is then its path under the kit folder, with extension.
    pub const KIT_FILE: u32 = 0;

    pub fn of(store: StoreId, tag: &TagFileName) -> Self {
        Self { store, group: tag.group_tag, name: TagName::new(&tag.name) }
    }

    /// The file at `path` under the kit folder, with its extension.
    pub fn kit_file(store: StoreId, path: &str) -> Self {
        Self { store, group: Self::KIT_FILE, name: TagName::new(path) }
    }
}

/// One opened package file or tag cache, by its path, size and time: opening
/// the same unchanged file again gives the same id.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct MountId(NonZeroU64);

/// The ids given out: by path, each state the file was opened in.
#[derive(Default)]
struct Mounts {
    last: u64,
    of_path: HashMap<PathBuf, Vec<(TagFileStamp, MountId)>>,
}

impl MountId {
    pub fn of(path: &Path, stamp: &TagFileStamp) -> Self {
        static MOUNTS: OnceLock<Mutex<Mounts>> = OnceLock::new();
        let mut mounts = MOUNTS.get_or_init(Mutex::default).lock().unwrap_or_else(PoisonError::into_inner);
        let Mounts { last, of_path } = &mut *mounts;
        let opened = of_path.entry(compared_path(path)).or_default();
        // The empty stamp is the same as nothing, so a file nobody could ask
        // about gets an id of its own each time.
        if let Some((_, id)) = opened.iter().find(|(known, _)| known.same_content(stamp)) {
            return *id;
        }
        *last += 1;
        let id = Self(NonZeroU64::new(*last).unwrap_or(NonZeroU64::MIN));
        opened.push((*stamp, id));
        id
    }
}

/// Which state of a tag somebody read.
///
/// There is no `PartialEq` on purpose: [`Self::same`] is not transitive (a
/// stamp with a hash and one with a time can both be the same as a third) and
/// must not be derived into something else.
#[derive(Clone, Debug)]
pub enum TagVersion {
    /// A loose file, or an open document without changes (it equals the
    /// file).
    File(TagFileStamp),
    /// In a container or a monolithic cache: which one it resolves to. A mod
    /// that covers the tag gives it another [`MountId`]; other tags keep
    /// theirs.
    Packed(MountId),
    /// An open document with unsaved changes. `id`: one per opened document,
    /// never used twice. `revision`: undoing back to a state gives its old
    /// number.
    Document { id: u64, revision: u64 },
    /// Asked for and not there.
    Missing,
}

impl TagVersion {
    /// Whether both stand for the same content. Files: by the hashes where
    /// both are known, else by the size and a known modified time. A stamp
    /// with neither hash nor time equals nothing, itself included (used when
    /// a disk could not answer).
    pub fn same(&self, other: &TagVersion) -> bool {
        match (self, other) {
            (TagVersion::File(own), TagVersion::File(others)) => own.same_content(others),
            (TagVersion::Packed(own), TagVersion::Packed(others)) => own == others,
            (
                TagVersion::Document { id, revision },
                TagVersion::Document { id: other_id, revision: other_revision },
            ) => id == other_id && revision == other_revision,
            (TagVersion::Missing, TagVersion::Missing) => true,
            (
                TagVersion::File(_) | TagVersion::Packed(_) | TagVersion::Document { .. } | TagVersion::Missing,
                _,
            ) => false,
        }
    }

    /// Whether this says anything: a version that is not the same as itself
    /// is the empty stamp of a disk that did not answer.
    pub(in crate::tag_files) fn is_known(&self) -> bool {
        self.same(self)
    }
}

/// A raw tag and the version it was read at.
#[derive(Clone, Debug)]
pub struct TagHandle {
    pub tag: Arc<TagFile>,
    pub key: TagKey,
    pub version: TagVersion,
}

impl std::ops::Deref for TagHandle {
    type Target = TagFile;

    fn deref(&self) -> &TagFile {
        &self.tag
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WEAPON: u32 = u32::from_be_bytes(*b"weap");

    #[test]
    fn names_compare_without_case_and_separator() {
        let name = TagName::new("Objects/Weapons\\Rifle");
        assert_eq!(name.as_str(), r"objects\weapons\rifle");
        assert_eq!(name, TagName::new(r"objects\weapons\rifle"));
        let known: HashMap<TagName, u32> = HashMap::from([(name, 1)]);
        assert_eq!(known.get(r"objects\weapons\rifle"), Some(&1), "asked by its text");
    }

    #[test]
    fn a_store_is_its_root_game_and_definitions() {
        let root = Path::new("/kits/a/tags");
        let store = StoreId::of(root, Some(GameId::Halo3), None);
        assert_eq!(store, StoreId::of(Path::new("/kits/a/tags/"), Some(GameId::Halo3), None));
        assert_ne!(store, StoreId::of(Path::new("/kits/b/tags"), Some(GameId::Halo3), None));
        assert_ne!(store, StoreId::of(root, Some(GameId::Halo3Odst), None));
        assert_ne!(store, StoreId::of(root, Some(GameId::Halo3), Some(Path::new("/definitions"))));
        let tag = TagFileName::new(WEAPON, "weapon", "Objects/A");
        assert_eq!(TagKey::of(store, &tag), TagKey { store, group: WEAPON, name: TagName::new(r"objects\a") });
        assert_ne!(TagKey::of(store, &tag), TagKey::kit_file(store, "objects/a"));
    }

    #[test]
    fn a_mount_is_its_file_as_it_was_opened() {
        let dir = crate::test_kits::TempDir::new("mount-id");
        let path = dir.join("a.pak");
        std::fs::write(&path, b"one").unwrap();
        let first = MountId::of(&path, &TagFileStamp::of_file(&path).unwrap());
        assert_eq!(first, MountId::of(&path, &TagFileStamp::of_file(&path).unwrap()));
        std::fs::write(&path, b"longer").unwrap();
        assert_ne!(first, MountId::of(&path, &TagFileStamp::of_file(&path).unwrap()));
        let unknown = TagFileStamp::unknown();
        assert_ne!(MountId::of(&path, &unknown), MountId::of(&path, &unknown));
    }

    #[test]
    fn versions_are_the_same_by_their_kind() {
        let document = |id, revision| TagVersion::Document { id, revision };
        assert!(document(1, 2).same(&document(1, 2)));
        assert!(!document(1, 2).same(&document(1, 3)));
        assert!(!document(1, 2).same(&document(2, 2)));
        assert!(TagVersion::Missing.same(&TagVersion::Missing));
        assert!(!TagVersion::Missing.same(&document(1, 2)));
        let unknown = TagVersion::File(TagFileStamp::unknown());
        assert!(!unknown.same(&unknown));
        assert!(!unknown.is_known() && TagVersion::Missing.is_known());
    }
}
