//! Campaign Evolved's tags, mounted from Unreal IoStore containers: the
//! container set's indexes and the reads and mount rules behind them (the
//! store kind the tools never had; Unreal's pak mount order stands in for
//! `tag_files_set_backend`).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, anyhow};
use walkdir::WalkDir;

use crate::iostore::IoStoreArchive;
use crate::{TagFile, format_group_tag};

use super::{TagEntry, TagEntryLocation, TagSource};

/// One mounted IoStore pack within a [`TagSource::IoStoreContainerSet`]. Carries
/// provenance (`utoc_path`, `chunk_label`) so the write/repack path knows
/// exactly which container/chunk a tag belongs to.
#[derive(Clone)]
pub struct MountedContainer {
    pub utoc_path: PathBuf,
    /// e.g. `pakchunk240-WinGDK` — the pak this tag was read from.
    pub chunk_label: String,
    /// Whether this is a mod rather than one of the game's own packs. Mods mount
    /// last and win every collision, so this is what separates "the game ships
    /// it this way" from "something installed here changed it".
    pub is_mod: bool,
    pub archive: Arc<IoStoreArchive>,
}

/// The game's own copy of each mounted tag payload: container-relative path
/// (lowercased) → the highest-priority **non-mod** container carrying it.
///
/// Keyed by path rather than by tag identity because a mod's entries are
/// recovered from the very containers it overrides, so both sides name the same
/// payload by the same path. A path absent here is a tag that only a mod
/// provides — there is nothing shipped to compare it against.
#[derive(Clone, Default)]
pub struct ShippedTagIndex {
    by_path: HashMap<String, usize>,
}

impl ShippedTagIndex {
    /// Record a payload carried by one of the game's own packs. Later inserts
    /// win, matching the mount loop's later-pack override.
    pub fn insert(&mut self, rel_path: &str, container: usize) {
        self.by_path
            .insert(rel_path.to_ascii_lowercase(), container);
    }

    pub fn container_for(&self, rel_path: &str) -> Option<usize> {
        self.by_path.get(&rel_path.to_ascii_lowercase()).copied()
    }

    /// Forget a payload that is no longer in any pack. The mount's later-pack
    /// layering is not reconstructed: a path that another pack still provides is
    /// re-learned on the next mount, and until then it reads as mod-only, which
    /// is the safe direction — it claims nothing about what the game ships.
    pub fn remove(&mut self, rel_path: &str) -> bool {
        self.by_path
            .remove(&rel_path.to_ascii_lowercase())
            .is_some()
    }

    pub fn is_empty(&self) -> bool {
        self.by_path.is_empty()
    }
}

/// Maps a tag reference (group + Halo-relative path) to the container payload
/// the mount resolved it to. Keyed identically to `build_container_set`'s
/// dedup key, so lookups agree with the browser tree by construction (and
/// inherit its later-pack-wins layering for free).
#[derive(Clone, Default)]
pub struct ContainerTagIndex {
    by_key: HashMap<String, (usize, String)>, // key -> (container index, original-case rel_path)
}

/// Normalize a tag reference into the key `build_container_set` dedups on:
/// strip NULs (references can carry them), trim, lowercase, and prefix the
/// group FOURCC. Mirrors the `logical` normalization at mount time.
pub fn container_ref_key(group_tag: u32, reference: &str) -> String {
    let normalized = reference.replace('\u{0}', "").trim().to_ascii_lowercase();
    format!("{group_tag:08x}:{normalized}")
}

impl ContainerTagIndex {
    /// Record a mounted tag payload, keyed by group + logical path. Later
    /// inserts win, matching the mount loop's later-pack override.
    pub fn insert(&mut self, key: String, container: usize, rel_path: String) {
        self.by_key.insert(key, (container, rel_path));
    }

    /// The container the payload under the dedup `key` is read from now.
    pub fn container_for(&self, key: &str) -> Option<usize> {
        self.by_key.get(key).map(|(container, _)| *container)
    }

    pub fn lookup(&self, group_tag: u32, reference: &str) -> Option<(usize, &str)> {
        let key = container_ref_key(group_tag, reference);
        if let Some((c, p)) = self.by_key.get(&key) {
            return Some((*c, p.as_str()));
        }
        // Campaign Evolved's cook moves a level's generated tags — the
        // scenario, its structure BSPs, their lighting info — into a
        // `_Generated_` folder, but the references baked into the tag data
        // still carry the pre-cook path: `c10.scenario` points its
        // `structure bsps[]` at `levels\halo1\solo\c10\level_a` while the
        // payload mounts as `levels\halo1\solo\c10\_generated_\level_a`.
        // Retry through that folder when the literal path misses.
        //
        // A fallback rather than an alias inserted at mount: the exact key
        // still wins, so a real tag sitting at the un-generated path is never
        // shadowed by its `_Generated_` neighbour.
        let (prefix, leaf) = key.rsplit_once(crate::paths::SEPARATOR)?;
        self.by_key
            .get(&format!("{prefix}\\_generated_\\{leaf}"))
            .map(|(c, p)| (*c, p.as_str()))
    }

    /// Forget a payload that no longer exists. Takes the already-normalized
    /// dedup key, as [`ContainerTagIndex::insert`] does, so an add and a remove
    /// address the same row.
    pub fn remove(&mut self, key: &str) -> bool {
        self.by_key.remove(key).is_some()
    }
}

/// Maps a cooked UE package name (`/Game/...`, lowercased) to the container
/// payload holding it.
///
/// [`ContainerTagIndex`] only covers `.ubulk` tag payloads, which is all the
/// tag editor needs. Campaign Evolved's audio, though, is reached by following
/// *package imports* out of a tag's `.uasset` wrapper — tag → `BlamAudioSound`
/// → `AkAudioEvent` — and those intermediates are ordinary cooked packages with
/// no tag payload at all. This is the sibling index that makes those hops
/// resolvable.
#[derive(Clone, Default)]
pub struct ContainerPackageIndex {
    /// Every container providing each package, in container (mount) order.
    /// The last is the one that is read, as it is for tags: a mod mounts after
    /// the game and overrides what it ships.
    by_package: HashMap<String, Vec<(usize, String)>>,
}

/// Cooked container path → lowercased UE package name, e.g.
/// `Meteorite/Content/Tags/sound/x-sound.uasset` → `/game/tags/sound/x-sound`.
/// The engine's own derivation, so the tag browser and the Chimp workspace name
/// a package the same way: a project's `Content/` mounts at `/game`, a plugin's
/// at `/<plugin>`, and maps (`.umap`) are packages too. `None` for anything that
/// isn't a `.uasset` or `.umap` under a `Content/` root.
pub fn container_package_name(path: &str) -> Option<String> {
    crate::iostore::world::package_name_from_entry(path).map(|(lowercased, _)| lowercased)
}

impl ContainerPackageIndex {
    /// Record that `container` provides a cooked package, replacing what that
    /// container provided before.
    ///
    /// The latest-mounted container wins, as it does for tags. This used to
    /// keep the first insert, which is the base game: a mod's copy of a
    /// package was ignored, so a modded tag read its `.ubulk` from the mod and
    /// its `.uasset` wrapper from the game.
    ///
    /// `package` is lowercased here, as [`Self::lookup`] and [`Self::remove`]
    /// lowercase theirs.
    pub fn insert(&mut self, mut package: String, container: usize, rel_path: String) {
        package.make_ascii_lowercase();
        let layers = self.by_package.entry(package).or_default();
        layers.retain(|(existing, _)| *existing != container);
        let at = layers.partition_point(|(existing, _)| *existing < container);
        layers.insert(at, (container, rel_path));
    }

    /// Record a package of a container mounted after the rest, placed below
    /// the layers from containers `outranks` says sort after it in the mount
    /// order, so the mount order, not the order of mounting, picks the copy
    /// that is read.
    pub fn insert_below(
        &mut self,
        mut package: String,
        container: usize,
        rel_path: String,
        outranks: impl Fn(usize) -> bool,
    ) {
        package.make_ascii_lowercase();
        let layers = self.by_package.entry(package).or_default();
        layers.retain(|(existing, _)| *existing != container);
        let above = layers.iter().rev().take_while(|(existing, _)| outranks(*existing)).count();
        let at = layers.len() - above;
        layers.insert(at, (container, rel_path));
    }

    /// Resolve a `/Game/...` package name (any case) to its container payload.
    pub fn lookup(&self, package: &str) -> Option<(usize, &str)> {
        self.by_package
            .get(&package.to_ascii_lowercase())
            .and_then(|layers| layers.last())
            .map(|(c, p)| (*c, p.as_str()))
    }

    /// Forget that `container` provides a package. Another container that
    /// also provides it — the game under a mod's deleted override — is read
    /// from then on.
    pub fn remove(&mut self, package: &str, container: usize) -> bool {
        let key = package.to_ascii_lowercase();
        let Some(layers) = self.by_package.get_mut(&key) else {
            return false;
        };
        let before = layers.len();
        layers.retain(|(existing, _)| *existing != container);
        let removed = layers.len() != before;
        if layers.is_empty() {
            self.by_package.remove(&key);
        }
        removed
    }

    /// Number of indexed packages.
    pub fn len(&self) -> usize {
        self.by_package.len()
    }

    pub fn is_empty(&self) -> bool {
        self.by_package.is_empty()
    }
}

impl TagSource {
    /// Resolve a tag reference against mounted containers, returning the parsed
    /// tag. Errors for non-container sources or an unresolved reference. This is
    /// the same read the browser performs for a `TagEntryLocation::Container`.
    pub fn read_container_tag_by_ref(&self, group_tag: u32, reference: &str) -> Result<TagFile> {
        let TagSource::IoStoreContainerSet {
            containers, index, ..
        } = self
        else {
            anyhow::bail!("tag-reference resolution requires a container source");
        };
        let (container, rel_path) = index.lookup(group_tag, reference).ok_or_else(|| {
            anyhow!(
                "{reference} ({}) not found in mounted containers",
                format_group_tag(group_tag)
            )
        })?;
        let mounted = containers
            .get(container)
            .context("container index out of range")?;
        let bytes = mounted
            .archive
            .read(rel_path)
            .map_err(|e| anyhow!("failed to read {rel_path} from container: {e}"))?;
        parse_container_tag(&bytes, rel_path)
    }
}

/// Every mountable `.utoc` at or beneath `dir`.
///
/// Recursive because UE's own discovery is: `FPakPlatformFile::FindPakFilesInDirectory`
/// walks the pak folder with `IterateDirectoryRecursively`, which is what makes
/// the `~mods` convention work in game. A flat scan mounted the base game and
/// silently ignored every mod installed one directory down — the mod's tags were
/// simply absent from the browser.
pub fn utocs_under(dir: &Path) -> Vec<PathBuf> {
    WalkDir::new(dir)
        .into_iter()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_file())
        .map(walkdir::DirEntry::into_path)
        .filter(|p| {
            p.extension()
                .is_some_and(|x| x.eq_ignore_ascii_case("utoc"))
        })
        // `global.utoc` has no directory index; it would fail to open anyway.
        .filter(|p| {
            !p.file_name()
                .is_some_and(|n| n.eq_ignore_ascii_case("global.utoc"))
        })
        .filter(|p| !is_container_backup(p))
        .collect()
}

/// Containers in the order they mount, lowest priority first, so a later one
/// wins on any collision (Unreal's last-wins). This is the engine's rule, the
/// one the Chimp workspace mounts by: patch containers (`*_P`) rank by their
/// chunk version — a plain `_P` below `_2_P` — then `pakchunk` number, then
/// path without regard to case. Sorting by chunk number and path alone put
/// every mod after the game but ordered mods by case-sensitive name, so with
/// two mods overriding one tag the browser and Chimp edited different copies.
pub fn mount_order(mut utocs: Vec<PathBuf>) -> Vec<PathBuf> {
    utocs.sort_by(|a, b| crate::iostore::world::compare_mount_paths(a, b));
    utocs
}

/// Whether a path is one of the editor's own transactional artefacts rather than a
/// container anyone should mount or ship.
///
/// A duplicate writes an immutable `<name>.utoc.baboon-duplicate-backup[-N]`
/// beside the container before it mutates it, and an export builds its
/// replacement in a `.baboon-export-…` folder. Neither ends in `.utoc`, so
/// nothing mounts them today — but that is a consequence of how they happen to
/// be named, and it is exactly the kind of thing a later rename would undo
/// silently. Stated here, and asserted in the tests.
pub fn is_container_backup(path: &Path) -> bool {
    let name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    if name.contains(".baboon-duplicate-backup") || name.ends_with(".previous") {
        return true;
    }
    path.components().any(|component| {
        component
            .as_os_str()
            .to_string_lossy()
            .starts_with(".baboon-export-")
    })
}

/// Other `.utoc`s in the pak tree at `root` that aren't already mounted, opened
/// purely so an index-less container's chunk ids can be resolved back to paths.
/// Only ones that carry a directory index are any use as a reference.
pub fn sibling_reference_archives(root: &Path, mounted: &[PathBuf]) -> Vec<IoStoreArchive> {
    utocs_under(root)
        .into_iter()
        .filter(|p| !mounted.contains(p))
        .filter_map(|p| IoStoreArchive::open(&p).ok())
        .filter(|archive| !archive.entries().is_empty())
        .collect()
}

/// Reopen one mounted container from disk after it was written to.
///
/// Not just `IoStoreArchive::open`: an override/mod container ships no
/// directory index, so a plain reopen comes back knowing none of its paths and
/// every later read or save of a tag in it fails. Rebuild the file list exactly
/// as the mount did — from the other mounted containers plus the siblings in
/// `root` — so the recovered paths agree with the `rel_path`s already recorded
/// in the tag entries.
pub fn reopen_container_archive(
    root: &Path,
    containers: &[MountedContainer],
    index: usize,
) -> Result<IoStoreArchive> {
    let target = containers
        .get(index)
        .ok_or_else(|| anyhow::anyhow!("container provenance is stale"))?;
    let mut archive = IoStoreArchive::open(&target.utoc_path)?;
    if archive.entries().is_empty() {
        let mounted: Vec<PathBuf> = containers.iter().map(|c| c.utoc_path.clone()).collect();
        let references = sibling_reference_archives(root, &mounted);
        let bases: Vec<&IoStoreArchive> = containers
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != index)
            .map(|(_, c)| c.archive.as_ref())
            .chain(references.iter())
            .collect();
        archive.recover_entries(&bases, None);
    }
    Ok(archive)
}


/// Locate the container directory for a Campaign Evolved install, given the
/// folder the user picked.
///
/// The canonical install layouts are tried first, and only then whether the
/// picked folder is itself full of containers. That order matters: an exported
/// mod leaves a `.utoc` in the game root, and checking the root first would
/// mount that one stray file and report an install with no tags in it. A
/// directory named `Paks` holding containers is a far stronger signal than a
/// loose `.utoc` beside the executable.
///
/// Picking the `Paks` directory itself still works — the recursive pass
/// includes the starting directory.
pub fn find_paks_dir(root: &Path) -> Option<PathBuf> {
    for candidate in [
        root.join("Meteorite").join("Content").join("Paks"),
        root.join("Content").join("Paks"),
    ] {
        if dir_has_utoc(&candidate) {
            return Some(candidate);
        }
    }
    for entry in WalkDir::new(root)
        .max_depth(4)
        .into_iter()
        .filter_map(|e| e.ok())
    {
        if entry.file_type().is_dir()
            && entry.file_name().eq_ignore_ascii_case("Paks")
            && dir_has_utoc(entry.path())
        {
            return Some(entry.path().to_path_buf());
        }
    }
    // Last resort: a directory of containers that is not named `Paks`.
    dir_has_utoc(root).then(|| root.to_path_buf())
}

/// Walk up from a resolved `Paks` directory to the folder a user would have
/// picked to open it.
///
/// Sessions written before the chosen folder was recorded hold the inner path,
/// and restoring from it remembers *that* as a recent folder -- so "Paks"
/// reappeared after every restart however often it was removed. Walking up
/// while the parent still resolves to the same directory undoes that without
/// assuming a particular layout.
pub fn install_root_for_paks(paks_dir: &Path) -> PathBuf {
    // The two layouts `find_paks_dir` looks for directly, in its own order.
    // Probing it instead would walk too far: it also *searches* four levels
    // down, so distant ancestors resolve to this same directory and the walk
    // would climb out of the install entirely.
    for suffix in [
        ["Meteorite", "Content", "Paks"].as_slice(),
        ["Content", "Paks"].as_slice(),
    ] {
        let mut candidate = paks_dir;
        let matched = suffix.iter().rev().all(|expected| {
            let hit = candidate
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.eq_ignore_ascii_case(expected));
            if hit && let Some(parent) = candidate.parent() {
                candidate = parent;
            }
            hit
        });
        if matched {
            return candidate.to_path_buf();
        }
    }
    paks_dir.to_path_buf()
}

pub fn dir_has_utoc(dir: &Path) -> bool {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok())
        .any(|e| {
            e.path()
                .extension()
                .is_some_and(|x| x.eq_ignore_ascii_case("utoc"))
        })
}

/// The tag path of a container's `.ubulk` payload, lowercased like the tag
/// references that name it: `Meteorite/Content/Tags/Objects/Crate-scenery.ubulk`
/// holds the tag `objects\crate`. The payload path is Unreal's, separated by
/// `/`; the tag path is the game's.
pub fn container_tag_path(payload: &str, tag_name: &str) -> String {
    let after = strip_tags_root(payload);
    let folder = after.rsplit_once('/').map_or("", |(folder, _)| folder);
    crate::paths::join(&crate::paths::from_unreal(folder), tag_name).to_ascii_lowercase()
}

/// Strip the leading `Tags/` root (optionally under `Meteorite/Content/`),
/// case-insensitively. The remainder is relative to the Halo tags root.
pub fn strip_tags_root(path: &str) -> &str {
    // A mod's own directory index can hold any name, and a multi-byte
    // character straddling the prefix length must not panic: the helper
    // answers `None` for it.
    ["Meteorite/Content/Tags/", "Tags/", "Meteorite/Content/"]
        .into_iter()
        .find_map(|prefix| crate::paths::strip_prefix_ignore_ascii_case(path, prefix))
        .unwrap_or(path)
}

/// Whether `utoc` looks like one of the game's own containers rather than a mod
/// installed into the same tree.
///
/// Two independent signals, both of which a mod fails: the game's packs are named
/// `pakchunk<N>[-platform]`, and they sit directly in `Paks`. Mods are named
/// whatever their author chose — and the convention the game itself relies on is
/// to drop them in a subfolder like `~mods`, which is why they are found at all.
/// A third and stronger signal (shipping no directory index) is checked at the
/// mount, where it is still observable.
pub fn is_shipped_container_path(paks_root: &Path, utoc: &Path) -> bool {
    chunk_number(utoc) != u32::MAX
        && utoc
            .parent()
            .is_some_and(|parent| paths_are_same_dir(parent, paks_root))
}

/// Directory comparison that survives the two forms the same folder arrives in:
/// the walked path under a mounted root, and the root the caller configured.
pub fn paths_are_same_dir(left: &Path, right: &Path) -> bool {
    if left == right {
        return true;
    }
    match (left.canonicalize(), right.canonicalize()) {
        (Ok(left), Ok(right)) => left == right,
        _ => false,
    }
}

/// Whether two paths name the same file, including when it does not exist yet —
/// which is the case that matters for an export about to create one.
pub fn paths_are_same_file(left: &Path, right: &Path) -> bool {
    // Names first, because they decide it without touching the disk: this runs
    // once per mounted container on every frame the export review is open, and
    // an install can mount ninety of them.
    match (left.file_name(), right.file_name()) {
        (Some(left_name), Some(right_name)) if left_name.eq_ignore_ascii_case(right_name) => {}
        _ => return false,
    }
    if left == right {
        return true;
    }
    if let (Ok(left), Ok(right)) = (left.canonicalize(), right.canonicalize()) {
        return left == right;
    }
    // The target does not exist yet, so compare the directories instead. Names
    // are compared case-insensitively throughout: Windows, the only platform
    // where writing over a mapped container fails at all, folds case, and
    // erring towards "same file" refuses an export rather than breaking one.
    match (left.parent(), right.parent()) {
        (Some(left_dir), Some(right_dir)) => paths_are_same_dir(left_dir, right_dir),
        _ => false,
    }
}

/// The shipped payload bytes for `entry`, without parsing them.
///
/// Parsing a 7 MB scenario to answer "is this byte-identical to what ships?" is
/// most of the cost of the question. Used by the export review, which asks it
/// for every stashed tag.
pub fn read_shipped_entry_bytes(source: &TagSource, entry: &TagEntry) -> Result<Option<Vec<u8>>> {
    let (
        TagEntryLocation::Container { rel_path, .. },
        TagSource::IoStoreContainerSet {
            containers,
            shipped,
            ..
        },
    ) = (&entry.location, source)
    else {
        return Ok(None);
    };
    let Some(index) = shipped.container_for(rel_path) else {
        return Ok(None);
    };
    containers
        .get(index)
        .context("shipped container index out of range")?
        .read_bytes(rel_path)
        .map(Some)
}

impl MountedContainer {
    /// The payload at `rel_path` in this pack, its error naming the pack.
    pub fn read_bytes(&self, rel_path: &str) -> Result<Vec<u8>> {
        self.archive
            .read(rel_path)
            .map_err(|e| anyhow!("failed to read {rel_path} from {}: {e}", self.chunk_label))
    }

    /// The tag at `rel_path` in this pack: [`Self::read_bytes`], parsed, a
    /// parse error naming the tag as `label`.
    pub fn read_tag(&self, rel_path: &str, label: &str) -> Result<TagFile> {
        parse_container_tag(&self.read_bytes(rel_path)?, label)
    }
}

/// Parse a container tag's payload, a byte-complete self-describing tag (no
/// external layout needed), its error naming the tag as `label`.
pub fn parse_container_tag(bytes: &[u8], label: &str) -> Result<TagFile> {
    TagFile::read_from_bytes(bytes).map_err(|e| anyhow!("failed to parse {label}: {e}"))
}

/// Read a container tag as the **game's own packs** have it, ignoring any mod
/// mounted over it.
///
/// `Ok(None)` for a tag no shipped pack carries: a mod added it, so there is
/// nothing to compare against rather than nothing changed. Every "what does this
/// change about the game?" answer has to come from here, because [`read_entry`]
/// deliberately reads what the *game* would load, mods included.
pub fn read_shipped_entry(source: &TagSource, entry: &TagEntry) -> Result<Option<TagFile>> {
    let Some(bytes) = read_shipped_entry_bytes(source, entry)? else {
        return Ok(None);
    };
    parse_container_tag(&bytes, &entry.display_path).map(Some)
}

/// The mounted containers an export to `out_utoc` would overwrite.
///
/// Mounting maps a container's `.ucas` into memory, and the export replaces that
/// file wholesale; on Windows, truncating a mapped file fails outright
/// (`ERROR_USER_MAPPED_FILE`, os error 1224). Since mods installed under `Paks`
/// are mounted, re-exporting a mod over itself is exactly that collision.
pub fn mounted_containers_at(source: &TagSource, out_utoc: &Path) -> Vec<usize> {
    let TagSource::IoStoreContainerSet { containers, .. } = source else {
        return Vec::new();
    };
    containers
        .iter()
        .enumerate()
        .filter(|(_, container)| paths_are_same_file(&container.utoc_path, out_utoc))
        .map(|(index, _)| index)
        .collect()
}

/// Parse the chunk id from a `pakchunk<N>-...utoc` filename (u32::MAX if none),
/// so `pakchunk0` sorts first as the base.
pub fn chunk_number(utoc: &Path) -> u32 {
    // The engine's mount order reads the stem in lowercase; so does this,
    // so `PakChunk7` ranks where the game mounts it.
    utoc.file_stem()
        .and_then(|s| s.to_str())
        .map(str::to_ascii_lowercase)
        .as_deref()
        .and_then(|s| s.strip_prefix("pakchunk"))
        .and_then(|s| s.split(|c: char| !c.is_ascii_digit()).next())
        .and_then(|s| s.parse().ok())
        .unwrap_or(u32::MAX)
}


#[cfg(test)]
mod tests {
    use super::*;

    /// A mod's directory index can name anything; a multi-byte character
    /// across the prefix length is left alone rather than sliced through.
    #[test]
    fn a_non_ascii_path_across_the_prefix_length_is_kept_rather_than_panicking() {
        assert_eq!(strip_tags_root("Tagsé/x"), "Tagsé/x");
        assert_eq!(strip_tags_root("Meteorite/Content/Tagsé"), "Tagsé");
        assert_eq!(strip_tags_root("tags/objects/a"), "objects/a");
        assert_eq!(strip_tags_root("Meteorite/Content/Tags/b"), "b");
        assert_eq!(strip_tags_root("é"), "é");
    }

    #[test]
    fn a_chunk_number_reads_whatever_the_letter_case() {
        assert_eq!(chunk_number(Path::new("pakchunk7-Windows.utoc")), 7);
        assert_eq!(chunk_number(Path::new("PakChunk7-Windows.utoc")), 7);
        assert_eq!(chunk_number(Path::new("mymod_P.utoc")), u32::MAX);
    }

    #[test]
    fn a_backup_is_recognised_wherever_it_sits() {
        for path in [
            "D:/Paks/pakchunk0.utoc.baboon-duplicate-backup",
            "D:/Paks/pakchunk0.utoc.baboon-duplicate-backup-7",
            "D:/Paks/pakchunk0.utoc.baboon-duplicate-backup.manifest.json",
            "D:/Paks/~mods/mymod_P.utoc.previous",
            "D:/Paks/~mods/.baboon-export-900-1/mymod_P.utoc",
        ] {
            assert!(is_container_backup(Path::new(path)), "{path}");
        }
        for path in [
            "D:/Paks/pakchunk0.utoc",
            "D:/Paks/~mods/mymod_P.utoc",
            "D:/Paks/~mods/baboon-export/mymod_P.utoc",
        ] {
            assert!(!is_container_backup(Path::new(path)), "{path}");
        }
    }

    /// Campaign Evolved's cook puts a level's generated tags under
    /// `_Generated_`, but the references baked into the tag data still use the
    /// pre-cook path — `c10.scenario` points at `levels\halo1\solo\c10\level_a`
    /// while the payload mounts at `...\c10\_generated_\level_a`. Without the
    /// fallback, exporting a CE scenario's geometry resolved none of its \\Ps.
    #[test]
    fn container_lookup_falls_back_through_generated_folder() {
        let sbsp = u32::from_be_bytes(*b"sbsp");
        let mut index = ContainerTagIndex::default();
        index.insert(
            container_ref_key(sbsp, "levels\\halo1\\solo\\c10\\_generated_\\level_a"),
            3,
            "Meteorite/Content/Tags/Levels/Halo1/Solo/C10/_Generated_/level_a-scenario_structure_bsp.ubulk"
                .to_owned(),
        );

        // The reference as the scenario stores it: backslashes, no `_Generated_`.
        let (container, rel) = index
            .lookup(sbsp, "levels\\halo1\\solo\\c10\\level_a")
            .expect("reference should resolve through the _Generated_ folder");
        assert_eq!(container, 3);
        assert!(rel.ends_with("level_a-scenario_structure_bsp.ubulk"));

        // The literal mounted path still resolves.
        assert!(
            index
                .lookup(sbsp, "levels\\halo1\\solo\\c10\\_generated_\\level_a")
                .is_some()
        );
        // Wrong group and unknown paths still miss.
        assert!(
            index
                .lookup(
                    u32::from_be_bytes(*b"scnr"),
                    "levels\\halo1\\solo\\c10\\level_a"
                )
                .is_none()
        );
        assert!(
            index
                .lookup(sbsp, "levels\\halo1\\solo\\c99\\nope")
                .is_none()
        );
    }

    /// An exact hit must never be shadowed by a `_Generated_` neighbour.
    #[test]
    fn exact_container_match_wins_over_generated_fallback() {
        let sbsp = u32::from_be_bytes(*b"sbsp");
        let mut index = ContainerTagIndex::default();
        index.insert(
            container_ref_key(sbsp, "levels\\x\\bsp"),
            1,
            "exact.ubulk".to_owned(),
        );
        index.insert(
            container_ref_key(sbsp, "levels\\x\\_generated_\\bsp"),
            2,
            "generated.ubulk".to_owned(),
        );
        assert_eq!(
            index.lookup(sbsp, "levels\\x\\bsp"),
            Some((1, "exact.ubulk"))
        );
    }

    /// Packages layer as tags do: the last-mounted container is read, and
    /// removing one container's copy leaves the others.
    #[test]
    fn a_mods_package_overrides_the_games_until_it_is_deleted() {
        const PACKAGE: &str = "/game/tags/sound/x-sound";
        let mut packages = ContainerPackageIndex::default();
        packages.insert(PACKAGE.to_owned(), 0, "Game/x-sound.uasset".to_owned());
        packages.insert(PACKAGE.to_owned(), 5, "Mod/x-sound.uasset".to_owned());
        assert_eq!(
            packages.lookup("/Game/Tags/Sound/X-Sound"),
            Some((5, "Mod/x-sound.uasset"))
        );

        // A rename inside the game's container rewrites its copy, beneath the
        // mod's.
        packages.insert(PACKAGE.to_owned(), 0, "Game/renamed.uasset".to_owned());
        assert_eq!(packages.lookup(PACKAGE), Some((5, "Mod/x-sound.uasset")));

        assert!(packages.remove(PACKAGE, 5), "the mod's copy is deleted");
        assert_eq!(packages.lookup(PACKAGE), Some((0, "Game/renamed.uasset")));
        assert!(!packages.remove(PACKAGE, 5));
        assert!(packages.remove(PACKAGE, 0));
        assert_eq!(packages.lookup(PACKAGE), None);
        assert!(packages.is_empty());
    }
}
