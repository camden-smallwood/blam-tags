//! A mounted IoStore installation, and the schema resolver it can answer with.
//!
//! Decoding a package is not a function of that package alone. A `UDataTable`
//! finds its row layout through an object reference into *another* package; an
//! `FInstancedPropertyBag` names its members' struct types the same way; a
//! `UUserDefinedStruct` has no `.usmap` schema anywhere and must be read out of
//! the package that declares it. Every one of those needs the whole mount.
//!
//! This lived as a copied block in seven measurement harnesses, and the copying
//! was not harmless: a harness that ran without a resolver, or with a reduced
//! one, measured itself rather than the codec, and did so undetected three
//! separate times — data tables reported as unmodeled tails, a stop census with
//! no resolver at all, and edit gates that skipped every export needing one.
//! Having exactly one implementation is the fix; it is also the thing an
//! external caller opening a Campaign Evolved install needs first.
// Campaign Evolved's whole-mount readers over a mounted container set (moved
// from Baboon's model_preview/campaign_evolved).
pub mod mesh_sync_index;
pub mod metahuman;
pub mod model_meshes;
pub mod packages;
#[cfg(test)]
mod campaign_evolved_tests;

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Mutex;

use anyhow::{Context, Result};

use super::IoStoreArchive;
use super::container::pak::PakArchive;
use super::object::archive::PackageResolver;
use super::object::reflect::{read_userdefined_struct_layout, read_ustruct_layout};
use super::object::unversioned::ExportContext;
use super::package::ue_types::{FPackageObjectIndex, FPackageObjectIndexType};
use super::package::script_objects::ScriptObjects;
use super::object::usmap::{Usmap, UsmapProperty};
use super::package::zen::{FExportMapEntry, FZenPackageHeader};

/// Container and header versions Campaign Evolved ships: the ones
/// [`compat`](super::compat) defines, under the names this module has always
/// exported them by.
pub use super::compat::{CE_CONTAINER_HEADER_VERSION as CE_HEADER_VERSION, CE_TOC_VERSION};

/// Every file with `extension` beneath `root`, recursively.
///
/// Only listing `root` itself is fatal. A folder or entry below it that cannot
/// be read is reported in `skipped` and passed over, so one locked folder under
/// `~mods` does not stop the whole mount. Links are followed, because
/// `DirEntry::file_type` does not and a linked mod folder or container would
/// otherwise be skipped without a word; a link back up the tree is visited
/// once.
fn collect_by_extension(
    root: &Path,
    extension: &str,
    out: &mut Vec<PathBuf>,
    skipped: &mut Vec<WorldDiagnostic>,
) -> std::io::Result<()> {
    let entries = std::fs::read_dir(root)?;
    let mut visited = std::collections::HashSet::new();
    if let Ok(canonical) = std::fs::canonicalize(root) {
        visited.insert(canonical);
    }
    collect_entries(root, entries, extension, out, skipped, &mut visited);
    Ok(())
}

fn collect_entries(
    dir: &Path,
    entries: std::fs::ReadDir,
    extension: &str,
    out: &mut Vec<PathBuf>,
    skipped: &mut Vec<WorldDiagnostic>,
    visited: &mut std::collections::HashSet<PathBuf>,
) {
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(error) => {
                note(skipped, dir, format!("an entry could not be listed: {error}"));
                continue;
            }
        };
        let path = entry.path();
        let file_type = match entry.file_type() {
            Ok(file_type) if file_type.is_symlink() => match std::fs::metadata(&path) {
                Ok(target) => target.file_type(),
                Err(error) => {
                    note(skipped, &path, format!("link could not be followed: {error}"));
                    continue;
                }
            },
            Ok(file_type) => file_type,
            Err(error) => {
                note(skipped, &path, format!("could not be inspected: {error}"));
                continue;
            }
        };
        if file_type.is_dir() {
            if let Ok(canonical) = std::fs::canonicalize(&path)
                && !visited.insert(canonical)
            {
                continue;
            }
            match std::fs::read_dir(&path) {
                Ok(children) => collect_entries(&path, children, extension, out, skipped, visited),
                Err(error) => skipped.push(WorldDiagnostic {
                    path,
                    message: format!("folder could not be read: {error}"),
                }),
            }
        } else if file_type.is_file()
            && path
                .extension()
                .is_some_and(|found| found.eq_ignore_ascii_case(extension))
        {
            out.push(path);
        }
    }
}

fn note(skipped: &mut Vec<WorldDiagnostic>, path: &Path, message: String) {
    skipped.push(WorldDiagnostic { path: path.to_path_buf(), message });
}

/// Every `.pak` beneath `dir`. A folder below it that cannot be read is passed
/// over, as [`crate::iostore::container::pak::PakSet::open_dir`] passes over a pak that
/// will not open.
pub(crate) fn collect_paks(dir: &Path, out: &mut Vec<PathBuf>) -> std::io::Result<()> {
    collect_by_extension(dir, "pak", out, &mut Vec::new())
}

fn mount_key(path: &Path) -> (u32, u32, String) {
    let stem = path
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let score = match patch_version(&stem) {
        Some(version) => 4u32.saturating_add(100u32.saturating_mul(version)),
        None => 4,
    };
    let chunk = stem
        .strip_prefix("pakchunk")
        .map(|tail| {
            tail.chars()
                .take_while(char::is_ascii_digit)
                .collect::<String>()
        })
        .filter(|digits| !digits.is_empty())
        .and_then(|digits| digits.parse::<u32>().ok())
        .unwrap_or(u32::MAX);
    (
        score,
        chunk,
        path.to_string_lossy()
            .replace('\\', "/")
            .to_ascii_lowercase(),
    )
}

/// The chunk version Unreal gives a patch container (`*_P`), or `None` for a
/// container that is not one. Mirrors `FPakPlatformFile::Mount` in 5.5.4
/// (IPlatformFilePak.cpp): the text between the last two underscores, when
/// `FCString::IsNumeric` and `Atoi` of it is at least 1, gives version n + 1
/// ("so that the first patch file still gets more priority than the base pak
/// file"); anything else, including no number, 0 and negatives, gives 1. The
/// mount order then rises by 100 per version. So `_0_P` outranks the base
/// paks and `_1_P` outranks a plain `_P`.
fn patch_version(stem: &str) -> Option<u32> {
    let rest = stem.strip_suffix("_p")?;
    let number = rest.rsplit_once('_').map(|(_, tail)| tail);
    Some(match number.and_then(unreal_numeric_value) {
        Some(n) if n >= 1 => n as u32 + 1,
        _ => 1,
    })
}

/// `FCString::Atoi` of `text`, if `FCString::IsNumeric` accepts it: an
/// optional sign, then digits with at most one `.` (an empty string passes,
/// and reads as 0). Atoi stops at the first non-digit and saturates here.
fn unreal_numeric_value(text: &str) -> Option<i64> {
    let unsigned = text.strip_prefix(['-', '+']).unwrap_or(text);
    let dots = unsigned.chars().filter(|&c| c == '.').count();
    if dots > 1 || !unsigned.chars().all(|c| c == '.' || c.is_ascii_digit()) {
        return None;
    }
    let magnitude = unsigned
        .chars()
        .take_while(char::is_ascii_digit)
        .fold(0i64, |n, digit| (n * 10 + i64::from(digit as u8 - b'0')).min(i32::MAX as i64));
    Some(if text.starts_with('-') { -magnitude } else { magnitude })
}

/// The order Unreal mounts two containers in, lowest priority first: patch
/// containers by their chunk version (see `patch_version`), then by
/// `pakchunk` number, then by path. Anything that layers containers so that a
/// later one overrides an earlier one (a mod over the game) sorts with this,
/// so every reader agrees on which copy of a tag or package wins.
pub fn compare_mount_paths(a: &Path, b: &Path) -> Ordering {
    mount_key(a).cmp(&mount_key(b))
}

/// The Unreal package a cooked container entry is, as `(lowercased, as
/// cooked)`: `Meteorite/Content/Tags/x.uasset` is `/Game/Tags/x`, a plugin's
/// `Plugins/P/Content/y.umap` is `/P/y`. `None` for anything that is not a
/// `.uasset` or `.umap` under a `Content/` root.
pub fn package_name_from_entry(path: &str) -> Option<(String, String)> {
    let normalized = path.replace('\\', "/");
    let lower = normalized.to_ascii_lowercase();
    let suffix = if lower.ends_with(".uasset") {
        ".uasset"
    } else if lower.ends_with(".umap") {
        ".umap"
    } else {
        return None;
    };
    let stem = &normalized[..normalized.len() - suffix.len()];
    let lower_stem = &lower[..lower.len() - suffix.len()];
    let content = lower_stem.find("/content/")?;
    let prefix = &stem[..content];
    let rest = &stem[content + "/content/".len()..];
    let project = prefix.rsplit('/').next().unwrap_or_default();
    let mount = if project.eq_ignore_ascii_case("meteorite") {
        "Game"
    } else {
        project
    };
    let package = format!("/{mount}/{rest}");
    Some((package.to_ascii_lowercase(), package))
}

/// One physical IoStore container in a mounted installation.
#[derive(Clone, Debug)]
pub struct WorldContainer {
    /// Stable index used by [`PackageProvider::container`].
    pub index: usize,
    /// Absolute path of the `.utoc`.
    pub path: PathBuf,
    /// Increasing mount order. A larger value wins a duplicate package path.
    pub read_order: u32,
    /// Whether this container's pathless directory index was reconstructed from
    /// its chunk ids, package headers and the other mounted containers.
    pub recovered_directory_index: bool,
    /// Number of package entries contributed by this container.
    pub package_count: usize,
}

/// One physical provider of a cooked package.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackageProvider {
    /// Index into [`World::containers`] and [`World::archives`].
    pub container: usize,
    /// Exact, case-preserving entry path inside the container.
    pub entry_path: String,
    /// This provider's increasing mount order. The largest value is active.
    pub read_order: u32,
}

/// A logical path — a cooked package or a legacy-pak file — and every
/// mounted container that provides it.
#[derive(Clone, Debug)]
pub struct Record<P> {
    /// The canonical, case-preserving path: an Unreal package name such as
    /// `/Game/Foo/Bar`, or a legacy-pak file's mounted path.
    pub name: String,
    /// Providers in ascending mount order; the final entry is active.
    pub providers: Vec<P>,
}

impl<P> Record<P> {
    /// The provider the game resolves after applying mount priority.
    pub fn active_provider(&self) -> Option<&P> {
        self.providers.last()
    }
}

/// A logical package and every mounted container that provides it.
pub type PackageRecord = Record<PackageProvider>;

/// A non-fatal problem encountered while building a [`World`].
#[derive(Clone, Debug)]
pub struct WorldDiagnostic {
    pub path: PathBuf,
    pub message: String,
}

fn is_global_utoc(path: &Path) -> bool {
    path.file_name()
        .is_some_and(|name| name.eq_ignore_ascii_case("global.utoc"))
}

/// The `global.utoc` to load script objects from when the tree holds several
/// (a mod folder may carry its own). `read_dir` order is unspecified, so the
/// choice is made explicit: the shallowest, which is the one directly under the
/// root when there is one, then the first by path.
fn pick_global_utoc(paths: &[PathBuf]) -> Option<PathBuf> {
    paths
        .iter()
        .filter(|path| is_global_utoc(path))
        .min_by(|a, b| {
            a.components()
                .count()
                .cmp(&b.components().count())
                .then_with(|| a.cmp(b))
        })
        .cloned()
}

/// One legacy `.pak` container mounted beside the IoStore set.
#[derive(Clone, Debug)]
pub struct PakContainer {
    pub index: usize,
    pub path: PathBuf,
    pub read_order: u32,
    pub file_count: usize,
}

/// One physical provider of a file from a legacy `.pak`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PakProvider {
    pub container: usize,
    pub mounted_path: String,
    pub read_order: u32,
}

/// A logical legacy-pak file and all mounted providers for it.
pub type PakFileRecord = Record<PakProvider>;

/// The key [`World::package`] and [`World::pak_file`] look a path up by:
/// forward slashes, ASCII-lowercased.
fn lookup_key(path: &str) -> String {
    path.replace('\\', "/").to_ascii_lowercase()
}

/// The record `path` names in `records`, through its lookup-key index.
fn lookup<'a, P>(records: &'a [Record<P>], index: &HashMap<String, usize>, path: &str) -> Option<&'a Record<P>> {
    records.get(*index.get(&lookup_key(path))?)
}

/// The active provider of the record `path` named, or why there is none;
/// `what` names the kind of record in the error.
fn active_provider_of<'a, P>(record: Option<&'a Record<P>>, what: &str, path: &str) -> Result<&'a P> {
    record
        .with_context(|| format!("{what} {path} is not mounted"))?
        .active_provider()
        .with_context(|| format!("{what} {path} has no providers"))
}

/// Every `.utoc` in an installation, mounted, plus the reflection schema.
pub struct World {
    archives: Vec<IoStoreArchive>,
    containers: Vec<WorldContainer>,
    packages: Vec<PackageRecord>,
    /// Normalised package path (`/game/foo/bar`) -> [`Self::packages`] index.
    by_pkg: HashMap<String, usize>,
    /// Script-object hash -> full object path, for resolving class imports.
    by_hash: HashMap<u64, String>,
    usmap: Usmap,
    diagnostics: Vec<WorldDiagnostic>,
    pak_archives: Vec<Mutex<PakArchive>>,
    pak_containers: Vec<PakContainer>,
    pak_files: Vec<PakFileRecord>,
    by_pak_file: HashMap<String, usize>,
}

impl World {
    /// Mount every `.utoc` recursively beneath `paks_dir` (except
    /// `global.utoc`, which supplies the script objects) against `usmap`.
    ///
    /// Container and script-object failures are retained as diagnostics so a
    /// browser can present a partial mount. The call only fails when the root
    /// cannot be traversed or no IoStore container can be opened.
    pub fn open(paks_dir: impl AsRef<Path>, usmap: Usmap) -> Result<Self> {
        let paks_dir = paks_dir.as_ref();
        let mut paths = Vec::new();
        let mut diagnostics = Vec::new();
        collect_by_extension(paks_dir, "utoc", &mut paths, &mut diagnostics)
            .with_context(|| format!("read {}", paks_dir.display()))?;
        if paths.is_empty() {
            anyhow::bail!("no .utoc containers found beneath {}", paks_dir.display());
        }

        let global = pick_global_utoc(&paths);
        if let Some(chosen) = &global {
            let others = paths
                .iter()
                .filter(|&path| is_global_utoc(path) && path != chosen)
                .count();
            if others > 0 {
                diagnostics.push(WorldDiagnostic {
                    path: chosen.clone(),
                    message: format!(
                        "{others} other global.utoc found beneath the root; using the shallowest"
                    ),
                });
            }
        }
        let mut by_hash = HashMap::new();
        match global.as_ref() {
            Some(path) => match ScriptObjects::load(path) {
                // The table already holds exactly this map; take it whole
                // rather than rebuild it a path at a time.
                Ok(so) => by_hash = so.into_paths(),
                Err(error) => diagnostics.push(WorldDiagnostic {
                    path: path.clone(),
                    message: format!("could not load script objects: {error:#}"),
                }),
            },
            None => diagnostics.push(WorldDiagnostic {
                path: paks_dir.to_path_buf(),
                message: "global.utoc was not found; native class names may be unresolved"
                    .to_owned(),
            }),
        }

        paths.retain(|path| !is_global_utoc(path));
        paths.sort_by(|a, b| compare_mount_paths(a, b));

        // Open all containers first. A pathless override needs the mounted base
        // set in hand before its chunk ids can be named.
        let mut opened: Vec<(PathBuf, Option<IoStoreArchive>)> = Vec::new();
        for path in paths {
            match IoStoreArchive::open(&path) {
                Ok(archive) => opened.push((path, Some(archive))),
                Err(error) => diagnostics.push(WorldDiagnostic {
                    path,
                    message: error.to_string(),
                }),
            }
        }
        if opened.is_empty() {
            anyhow::bail!(
                "no readable IoStore containers beneath {}",
                paks_dir.display()
            );
        }

        // Which containers actually had their index reconstructed: lacking
        // one is not the same as having it recovered, and the flag says the
        // latter.
        let mut recovered_index = vec![false; opened.len()];
        let needs_recovery: Vec<bool> = opened
            .iter()
            .map(|(_, archive)| {
                archive
                    .as_ref()
                    .is_some_and(|archive| archive.entries().is_empty())
            })
            .collect();
        for index in 0..opened.len() {
            if !needs_recovery[index] {
                continue;
            }
            let Some(mut archive) = opened[index].1.take() else {
                continue;
            };
            let bases: Vec<&IoStoreArchive> = opened
                .iter()
                .filter_map(|(_, archive)| archive.as_ref())
                .collect();
            let recovered = archive.recover_entries(&bases, Some("Meteorite/Content/"));
            recovered_index[index] = recovered > 0;
            if recovered == 0 {
                diagnostics.push(WorldDiagnostic {
                    path: opened[index].0.clone(),
                    message:
                        "container has no directory index and its chunk paths could not be recovered"
                            .to_owned(),
                });
            }
            opened[index].1 = Some(archive);
        }

        let mut archives = Vec::with_capacity(opened.len());
        let mut containers = Vec::with_capacity(opened.len());
        for (read_order, (path, archive)) in opened.into_iter().enumerate() {
            let Some(archive) = archive else {
                continue;
            };
            let index = archives.len();
            archives.push(archive);
            containers.push(WorldContainer {
                index,
                path,
                read_order: read_order as u32,
                recovered_directory_index: recovered_index.get(read_order).copied().unwrap_or(false),
                package_count: 0,
            });
        }

        let mut provider_map: BTreeMap<String, (String, Vec<PackageProvider>)> = BTreeMap::new();
        for (container, archive) in archives.iter().enumerate() {
            let read_order = containers[container].read_order;
            for entry in archive.entries() {
                let Some((key, package)) = package_name_from_entry(&entry.path) else {
                    continue;
                };
                containers[container].package_count += 1;
                provider_map
                    .entry(key)
                    .or_insert_with(|| (package, Vec::new()))
                    .1
                    .push(PackageProvider {
                        container,
                        entry_path: entry.path.clone(),
                        read_order,
                    });
            }
        }

        let mut packages = Vec::with_capacity(provider_map.len());
        let mut by_pkg = HashMap::with_capacity(provider_map.len());
        for (key, (name, providers)) in provider_map {
            by_pkg.insert(key, packages.len());
            packages.push(PackageRecord { name, providers });
        }

        let mut pak_paths = Vec::new();
        // The same folders were walked for the containers above, so anything
        // unreadable is already reported once.
        collect_by_extension(paks_dir, "pak", &mut pak_paths, &mut Vec::new())
            .with_context(|| format!("read {}", paks_dir.display()))?;
        pak_paths.sort_by(|a, b| compare_mount_paths(a, b));
        let mut pak_archives = Vec::new();
        let mut pak_containers = Vec::new();
        let mut pak_provider_map: BTreeMap<String, (String, Vec<PakProvider>)> = BTreeMap::new();
        for (read_order, path) in pak_paths.into_iter().enumerate() {
            match PakArchive::open(&path) {
                Ok(archive) => {
                    let index = pak_archives.len();
                    for file in archive.files() {
                        let key = file.mounted_path.to_ascii_lowercase();
                        pak_provider_map
                            .entry(key)
                            .or_insert_with(|| (file.mounted_path.clone(), Vec::new()))
                            .1
                            .push(PakProvider {
                                container: index,
                                mounted_path: file.mounted_path.clone(),
                                read_order: read_order as u32,
                            });
                    }
                    pak_containers.push(PakContainer {
                        index,
                        path,
                        read_order: read_order as u32,
                        file_count: archive.files().len(),
                    });
                    pak_archives.push(Mutex::new(archive));
                }
                Err(error) => diagnostics.push(WorldDiagnostic {
                    path,
                    message: format!("could not open legacy pak: {error}"),
                }),
            }
        }
        let mut pak_files = Vec::with_capacity(pak_provider_map.len());
        let mut by_pak_file = HashMap::with_capacity(pak_provider_map.len());
        for (key, (path, providers)) in pak_provider_map {
            by_pak_file.insert(key, pak_files.len());
            pak_files.push(PakFileRecord { name: path, providers });
        }

        Ok(World {
            archives,
            containers,
            packages,
            by_pkg,
            by_hash,
            usmap,
            diagnostics,
            pak_archives,
            pak_containers,
            pak_files,
            by_pak_file,
        })
    }

    pub fn usmap(&self) -> &Usmap {
        &self.usmap
    }

    pub fn archives(&self) -> &[IoStoreArchive] {
        &self.archives
    }

    /// Physical containers in increasing mount order.
    pub fn containers(&self) -> &[WorldContainer] {
        &self.containers
    }

    /// Logical packages sorted by normalized package name.
    pub fn packages(&self) -> &[PackageRecord] {
        &self.packages
    }

    /// Non-fatal mount errors and compatibility omissions.
    pub fn diagnostics(&self) -> &[WorldDiagnostic] {
        &self.diagnostics
    }

    /// Successfully opened legacy `.pak` containers in increasing mount order.
    pub fn pak_containers(&self) -> &[PakContainer] {
        &self.pak_containers
    }

    /// Legacy-pak files sorted by normalized mounted path.
    pub fn pak_files(&self) -> &[PakFileRecord] {
        &self.pak_files
    }

    /// Resolve a mounted legacy-pak path case-insensitively.
    pub fn pak_file(&self, path: &str) -> Option<&PakFileRecord> {
        lookup(&self.pak_files, &self.by_pak_file, path)
    }

    /// Read the active provider of a legacy-pak file.
    pub fn read_pak_file(&self, path: &str) -> Result<Vec<u8>> {
        let provider = active_provider_of(self.pak_file(path), "legacy-pak file", path)?;
        self.read_pak_provider(provider)
    }

    /// Read one explicit provider of a legacy-pak file.
    pub fn read_pak_provider(&self, provider: &PakProvider) -> Result<Vec<u8>> {
        let archive = self
            .pak_archives
            .get(provider.container)
            .with_context(|| format!("legacy pak {} is not mounted", provider.container))?;
        archive
            .lock()
            .map_err(|_| anyhow::anyhow!("legacy pak lock is poisoned"))?
            .read(&provider.mounted_path)
            .map_err(anyhow::Error::from)
            .with_context(|| format!("read {}", provider.mounted_path))
    }

    /// Resolve a package name case-insensitively.
    pub fn package(&self, package: &str) -> Option<&PackageRecord> {
        lookup(&self.packages, &self.by_pkg, package)
    }

    /// Read the active provider of a package.
    pub fn read_package(&self, package: &str) -> Result<Vec<u8>> {
        let provider = active_provider_of(self.package(package), "package", package)?;
        self.read_provider(provider)
    }

    /// Read one explicit provider, including a shadowed version.
    pub fn read_provider(&self, provider: &PackageProvider) -> Result<Vec<u8>> {
        let archive = self
            .archives
            .get(provider.container)
            .with_context(|| format!("container {} is not mounted", provider.container))?;
        archive
            .read(&provider.entry_path)
            .map_err(anyhow::Error::from)
            .with_context(|| format!("read {}", provider.entry_path))
    }

    /// The class path behind a script-object hash, e.g. an export's
    /// `class_index`. `None` for a hash this mount does not define.
    pub fn class_path(&self, hash: u64) -> Option<&str> {
        self.by_hash.get(&hash).map(String::as_str)
    }

    /// As [`World::class_path`], reduced to the bare class name the `.usmap`
    /// keys by.
    pub fn class_name(&self, hash: u64) -> Option<&str> {
        self.class_path(hash)
            .map(|p| p.rsplit('.').next().unwrap_or(p))
    }

    /// The `.usmap` key for an export's class.
    ///
    /// An export names its class with an `FPackageObjectIndex`, and only the
    /// `ScriptImport` case is a native class the `.usmap` knows by name. A
    /// Blueprint-generated class is a *`PackageImport`* — another package's
    /// export, addressed by public hash — or, when the class lives in the same
    /// package, an `Export`. Every gate resolved only the first and dropped the
    /// rest: 89,762 of the corpus's 1,243,749 exports, never read or counted.
    ///
    /// The synthetic `pkg#hash` and `pkg.object` forms match what
    /// [`PkgResolver::struct_name`] produces, so a class registered under one
    /// is found through the other. Registration is opt-in: those keys resolve
    /// against the `.usmap` only after [`World::register_generated_classes`]
    /// has run, which decompresses every package and which Baboon does not
    /// call today.
    pub fn class_key(
        &self,
        header: &FZenPackageHeader,
        class: FPackageObjectIndex,
    ) -> Option<String> {
        match class.kind() {
            FPackageObjectIndexType::ScriptImport => {
                Some(self.class_name(class.raw_index())?.to_string())
            }
            FPackageObjectIndexType::PackageImport => {
                let r = class.package_import()?;
                let pkg = header
                    .imported_package_names
                    .get(r.imported_package_index as usize)?;
                let hash = *header
                    .imported_public_export_hashes
                    .get(r.imported_public_export_hash_index as usize)?;
                Some(import_key(pkg, hash))
            }
            FPackageObjectIndexType::Export => {
                let ex = header.export_map.get(class.raw_index() as usize)?;
                export_key(header, ex)
            }
            _ => None,
        }
    }

    /// Recover every Blueprint-generated class in the mount and register it in
    /// the `.usmap`, so exports of those classes decode like any other.
    ///
    /// A `UBlueprintGeneratedClass` export declares the properties the
    /// Blueprint adds; the rest of its flattened schema is its parent's, which
    /// `Usmap`'s super chain supplies once the parent is registered too — the
    /// parent may itself be another generated class, which is why every one is
    /// registered before any is used.
    ///
    /// Each class is registered under **both** keys [`World::class_key`] can
    /// produce, because an importer addresses it by public hash while the
    /// declaring package names it by object.
    ///
    /// Returns `(classes registered, failures)`, where a failure is a package
    /// that could not be read, a header that did not parse, or a class export
    /// that did not yield a layout. None of them stops the walk.
    pub fn register_generated_classes(&mut self) -> (usize, usize) {
        let mut found: Vec<(String, String, Option<String>, Vec<UsmapProperty>)> = Vec::new();
        let mut failed = 0usize;
        for ai in 0..self.archives.len() {
            let entries: Vec<String> = self.archives[ai]
                .entries()
                .iter()
                .map(|e| e.path.clone())
                .filter(|p| {
                    let lo = p.to_ascii_lowercase();
                    lo.ends_with(".uasset") || lo.ends_with(".umap")
                })
                .collect();
            for path in entries {
                let Ok(b) = self.archives[ai].read(&path) else {
                    failed += 1;
                    continue;
                };
                let Ok(h) = FZenPackageHeader::deserialize(
                    &mut Cursor::new(&b),
                    None,
                    CE_TOC_VERSION,
                    CE_HEADER_VERSION,
                    None,
                ) else {
                    failed += 1;
                    continue;
                };
                let names = h.name_map.names();
                let resolver = self.resolver(&h, &b, names);
                let bulk: Vec<(i64, i64)> = h
                    .bulk_data
                    .iter()
                    .map(|x| (x.serial_offset, x.serial_size))
                    .collect();
                let ctx = ExportContext {
                    bulk_data: &bulk,
                    resolver: Some(&resolver),
                };
                for ex in &h.export_map {
                    let Some(class) = self.class_name(ex.class_index.raw_index()) else {
                        continue;
                    };
                    // Any export that *is* a class serializes `UStruct`'s
                    // prefix, so any of them can yield a layout. Testing the
                    // name for `GeneratedClass` looked equivalent and was not:
                    // it missed `RigVMMemoryStorageGeneratorClass`, whose two
                    // exports account for 8,273 of the 83,641 bytes that were
                    // still untyped. Ask the schema whether it derives from
                    // `UClass` instead of pattern-matching its name.
                    if !self.derives_from(class, "Class") {
                        continue;
                    }
                    // Offset and size come from the package, so the span is
                    // computed checked rather than added and clamped.
                    let Some(payload) = h.export_bytes(&b, ex) else {
                        continue;
                    };
                    let Some(key) = export_key(&h, ex) else {
                        continue;
                    };
                    match read_ustruct_layout(
                        payload,
                        names,
                        &self.usmap,
                        class,
                        ex.object_flags,
                        &ctx,
                    ) {
                        Ok((super_index, props)) => found.push((
                            import_key(&h.package_name(), ex.public_export_hash),
                            key,
                            resolver.struct_name(super_index),
                            props,
                        )),
                        Err(_) => failed += 1,
                    }
                }
            }
        }
        let n = found.len();
        for (hash_key, path_key, super_name, props) in found {
            self.usmap
                .register_struct(&hash_key, super_name.clone(), props.clone());
            self.usmap.register_struct(&path_key, super_name, props);
        }
        (n, failed)
    }

    /// Whether `class` is `base` or has it in its `.usmap` super chain.
    pub fn derives_from(&self, class: &str, base: &str) -> bool {
        let mut cur = class;
        for _ in 0..64 {
            if cur == base {
                return true;
            }
            match self.usmap.get(cur).and_then(|s| s.super_name.as_deref()) {
                Some(s) => cur = s,
                None => return false,
            }
        }
        false
    }

    /// A resolver scoped to one package. Cheap; make one per package.
    pub fn resolver<'a>(
        &'a self,
        header: &'a FZenPackageHeader,
        bytes: &'a [u8],
        names: &'a [String],
    ) -> PkgResolver<'a> {
        PkgResolver {
            world: self,
            layouts: Rc::default(),
            header,
            bytes,
            names,
        }
    }
}

/// A recovered layout, or why it could not be recovered. The reason is kept
/// so a decode that then misses the struct can say what went wrong (package
/// not mounted, header unreadable, no such export) instead of only that the
/// struct is unknown.
type LayoutCache = RefCell<HashMap<String, Result<Vec<UsmapProperty>, String>>>;

/// Resolves the struct references made by one package, against a whole [`World`].
pub struct PkgResolver<'a> {
    world: &'a World,
    /// Memo, and the cycle guard: a name claims its slot before recursing.
    /// Shared with the resolvers this one spawns for other packages, so a chain
    /// of user-defined structs across packages is read once.
    layouts: Rc<LayoutCache>,
    header: &'a FZenPackageHeader,
    bytes: &'a [u8],
    names: &'a [String],
}

impl PkgResolver<'_> {
    /// Read a `UUserDefinedStruct` export's declared field layout.
    fn layout_of_export(&self, ex: &FExportMapEntry) -> Result<Vec<UsmapProperty>, String> {
        let payload = self
            .header
            .export_bytes(self.bytes, ex)
            .ok_or_else(|| "the struct's export runs past its package".to_owned())?;
        let ctx = ExportContext {
            bulk_data: &[],
            resolver: Some(self),
        };
        read_userdefined_struct_layout(
            payload,
            self.names,
            &self.world.usmap,
            ex.object_flags,
            &ctx,
        )
        .map_err(|error| format!("the struct's layout did not read: {error:#}"))
    }
}

impl PackageResolver for PkgResolver<'_> {
    fn struct_name(&self, package_index: i32) -> Option<String> {
        if package_index > 0 {
            let ex = self.header.export_map.get(package_index as usize - 1)?;
            return export_key(self.header, ex);
        }
        let oi = *self.header.import_map.get(crate::iostore::package::imports::import_slot_of(package_index)?)?;
        match oi.kind() {
            FPackageObjectIndexType::ScriptImport => Some(
                self.world
                    .by_hash
                    .get(&oi.raw_index())?
                    .rsplit('.')
                    .next()?
                    .to_string(),
            ),
            // Another package's export, addressed by its public hash. The
            // package name alone would be ambiguous.
            FPackageObjectIndexType::PackageImport => {
                let r = oi.package_import()?;
                let pkg = self
                    .header
                    .imported_package_names
                    .get(r.imported_package_index as usize)?;
                let hash = *self
                    .header
                    .imported_public_export_hashes
                    .get(r.imported_public_export_hash_index as usize)?;
                Some(import_key(pkg, hash))
            }
            _ => None,
        }
    }

    fn struct_layout(&self, name: &str) -> Option<Vec<UsmapProperty>> {
        if let Some(hit) = self.layouts.borrow().get(name) {
            return hit.clone().ok();
        }
        // Guard against a reference cycle: claim the slot before recursing.
        self.layouts
            .borrow_mut()
            .insert(name.to_string(), Err(format!("{name} refers back to itself")));

        let out = (|| -> Result<Vec<UsmapProperty>, String> {
            let (pkg, want) = match name.split_once('#') {
                Some((pkg, hash)) => {
                    let hash = u64::from_str_radix(hash, 16)
                        .map_err(|_| format!("{hash} is not an export hash"))?;
                    (pkg, Some(hash))
                }
                None => {
                    let (pkg, _) = name
                        .rsplit_once('.')
                        .ok_or_else(|| "the name has no package part".to_owned())?;
                    (pkg, None)
                }
            };
            let record = self
                .world
                .package(pkg)
                .ok_or_else(|| format!("package {pkg} is not mounted"))?;
            let provider = record
                .active_provider()
                .ok_or_else(|| format!("package {pkg} has no active provider"))?;
            let bytes = self.world.archives[provider.container]
                .read(&provider.entry_path)
                .map_err(|error| format!("package {pkg} could not be read: {error}"))?;
            let h = FZenPackageHeader::deserialize(
                &mut Cursor::new(&bytes),
                None,
                CE_TOC_VERSION,
                CE_HEADER_VERSION,
                None,
            )
            .map_err(|error| format!("package {pkg}'s header did not parse: {error:#}"))?;
            let names = h.name_map.names();
            let ex = match want {
                Some(hash) => h
                    .export_map
                    .iter()
                    .find(|x| x.public_export_hash == hash)
                    .ok_or_else(|| format!("package {pkg} has no export with hash {hash:016x}"))?,
                None => {
                    let object = name.rsplit_once('.').map_or(name, |(_, object)| object);
                    h.export_map
                        .iter()
                        .find(|x| h.name_map.try_get(x.object_name).is_some_and(|n| n == object))
                        .ok_or_else(|| format!("package {pkg} has no export named {object}"))?
                }
            };
            let inner = PkgResolver {
                world: self.world,
                layouts: Rc::clone(&self.layouts),
                header: &h,
                bytes: &bytes,
                names,
            };
            inner.layout_of_export(ex)
        })();
        self.layouts
            .borrow_mut()
            .insert(name.to_string(), out.clone());
        out.ok()
    }

    fn struct_layout_failure(&self, name: &str) -> Option<String> {
        self.layouts.borrow().get(name).and_then(|hit| hit.as_ref().err().cloned())
    }
}

/// The key a class reached by package import is registered and looked up
/// under: the package name and the export's public hash, `pkg#0123…cdef`.
/// [`World::register_generated_classes`] writes it and `class_key` reads it.
fn import_key(package: &str, public_export_hash: u64) -> String {
    format!("{package}#{public_export_hash:016x}")
}

/// The key a package's own export is known by: `package.object`, with the
/// object name rendered **with its number** (`Foo_1`). An export's name is an
/// `FMappedName` of base and number, and two exports that share a base but
/// differ in number are different objects; keying on the base alone gave both
/// one key, so the second's layout silently replaced the first's.
fn export_key(header: &FZenPackageHeader, ex: &FExportMapEntry) -> Option<String> {
    let object = header.name_map.try_get(ex.object_name)?;
    Some(format!("{}.{object}", header.package_name()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two exports that share a base name and differ only in number key apart.
    #[test]
    fn an_export_key_keeps_the_object_names_number() {
        let package = include_bytes!("../../../tests/fixtures/ce/text.uasset");
        let mut header = FZenPackageHeader::deserialize(
            &mut Cursor::new(&package[..]),
            None,
            CE_TOC_VERSION,
            CE_HEADER_VERSION,
            None,
        )
        .expect("parse fixture package");
        let mut numbered = header.export_map[0].clone();
        numbered.object_name.number = 3;
        header.export_map[0].object_name.number = 0;
        let plain = export_key(&header, &header.export_map[0]).expect("plain key");
        let suffixed = export_key(&header, &numbered).expect("numbered key");
        assert_ne!(plain, suffixed);
        assert_eq!(suffixed, format!("{plain}_2"));
    }

    #[cfg(unix)]
    #[test]
    fn a_linked_mod_folder_is_followed_and_a_link_loop_is_walked_once() {
        let base = std::env::temp_dir().join(format!("blamtags_collect_links-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let root = base.join("Paks");
        let outside = base.join("outside");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("mod_P.utoc"), b"").unwrap();
        std::os::unix::fs::symlink(&outside, root.join("linked")).unwrap();
        // A link back to the root would recurse forever without the guard.
        std::os::unix::fs::symlink(&root, root.join("loop")).unwrap();
        let mut found = Vec::new();
        let mut skipped = Vec::new();
        let result = collect_by_extension(&root, "utoc", &mut found, &mut skipped);
        let _ = std::fs::remove_dir_all(&base);
        result.unwrap();
        assert_eq!(found.len(), 1, "{found:?}");
        assert!(found[0].ends_with("mod_P.utoc"));
    }

    #[test]
    fn the_global_utoc_directly_under_the_root_wins_over_a_mod_folders_copy() {
        let root = PathBuf::from("Paks");
        let paths = vec![
            root.join("~mods").join("MyMod").join("global.utoc"),
            root.join("pakchunk0.utoc"),
            root.join("Global.utoc"),
        ];
        assert_eq!(pick_global_utoc(&paths), Some(root.join("Global.utoc")));
        let reversed: Vec<PathBuf> = paths.iter().rev().cloned().collect();
        assert_eq!(pick_global_utoc(&reversed), Some(root.join("Global.utoc")));
    }

    #[test]
    fn package_paths_keep_case_and_map_meteorite_to_game() {
        assert_eq!(
            package_name_from_entry("Meteorite/Content/UI/Data/MyTable.uasset"),
            Some((
                "/game/ui/data/mytable".to_owned(),
                "/Game/UI/Data/MyTable".to_owned()
            ))
        );
        assert_eq!(
            package_name_from_entry("Engine/Content/Maps/Probe.umap"),
            Some((
                "/engine/maps/probe".to_owned(),
                "/Engine/Maps/Probe".to_owned()
            ))
        );
        assert_eq!(package_name_from_entry("Meteorite/Content/Foo.ubulk"), None);
    }

    #[test]
    fn mount_order_puts_chunks_before_priority_patches() {
        let mut paths = [PathBuf::from("Paks/~mods/MyMod_2_P.utoc"),
            PathBuf::from("Paks/pakchunk10-WinGDK.utoc"),
            PathBuf::from("Paks/pakchunk2-WinGDK.utoc"),
            PathBuf::from("Paks/~mods/MyMod_P.utoc")];
        paths.sort_by(|a, b| compare_mount_paths(a, b));
        let names: Vec<&str> = paths
            .iter()
            .filter_map(|path| path.file_name()?.to_str())
            .collect();
        assert_eq!(
            names,
            vec![
                "pakchunk2-WinGDK.utoc",
                "pakchunk10-WinGDK.utoc",
                "MyMod_P.utoc",
                "MyMod_2_P.utoc"
            ]
        );
    }

    /// Package and legacy-pak lookups share one path: the same key folding,
    /// and the same two refusals naming what was looked for.
    #[test]
    fn a_record_lookup_folds_the_key_and_names_what_is_missing() {
        let records = vec![PakFileRecord { name: "Meteorite/Content/A.wem".to_owned(), providers: Vec::new() }];
        let index = HashMap::from([(lookup_key("Meteorite/Content/A.wem"), 0)]);
        let found = lookup(&records, &index, "meteorite\\content\\a.WEM");
        assert_eq!(found.map(|record| record.name.as_str()), Some("Meteorite/Content/A.wem"));
        let empty = active_provider_of(found, "legacy-pak file", "x").unwrap_err();
        assert_eq!(empty.to_string(), "legacy-pak file x has no providers");
        let missing = active_provider_of(lookup(&records, &index, "B.wem"), "package", "B.wem").unwrap_err();
        assert_eq!(missing.to_string(), "package B.wem is not mounted");
    }

    #[test]
    fn the_last_provider_is_active() {
        let record = PackageRecord {
            name: "/Game/Probe".to_owned(),
            providers: vec![
                PackageProvider {
                    container: 0,
                    entry_path: "base.uasset".to_owned(),
                    read_order: 0,
                },
                PackageProvider {
                    container: 1,
                    entry_path: "patch.uasset".to_owned(),
                    read_order: 1,
                },
            ],
        };
        assert_eq!(
            record.active_provider().map(|provider| provider.container),
            Some(1)
        );
    }

    #[test]
    fn the_last_legacy_pak_provider_is_active() {
        let record = PakFileRecord {
            name: "Meteorite/Content/WwiseAudio/probe.wem".to_owned(),
            providers: vec![
                PakProvider {
                    container: 0,
                    mounted_path: "Meteorite/Content/WwiseAudio/probe.wem".to_owned(),
                    read_order: 0,
                },
                PakProvider {
                    container: 2,
                    mounted_path: "Meteorite/Content/WwiseAudio/probe.wem".to_owned(),
                    read_order: 2,
                },
            ],
        };
        assert_eq!(
            record.active_provider().map(|provider| provider.container),
            Some(2)
        );
    }
}

#[cfg(test)]
mod mount_order {
    use super::mount_key;
    use std::path::Path;

    fn priority(name: &str) -> u32 {
        mount_key(Path::new(&format!("Meteorite/Content/Paks/{name}.utoc"))).0
    }

    /// Unreal 5.5.4's `FPakPlatformFile::Mount`: base paks at the path
    /// order, a `_P` patch 100 above per chunk version, where `_N_P` is
    /// version N + 1 for N >= 1 and every other `_P` is version 1.
    #[test]
    fn patch_containers_rank_as_unreal_ranks_them() {
        let base = priority("pakchunk0-WinGDK");
        assert_eq!(base, 4);
        assert_eq!(priority("pakchunk0-WinGDK_P"), base + 100);
        // `_0_P` is not a version: it is a plain patch, above the base paks.
        assert_eq!(priority("pakchunk0-WinGDK_0_P"), base + 100);
        // `_1_P` is version 2: above a plain `_P`, not tied with it.
        assert_eq!(priority("pakchunk0-WinGDK_1_P"), base + 200);
        assert!(priority("mod_2_P") > priority("mod_1_P"));
        // A later name does not outrank a higher version.
        assert!(priority("a_2_P") > priority("z_P"));
        // Case makes no difference to the rank.
        assert_eq!(priority("B_P"), priority("a_P"));
        assert_eq!(priority("x_1_p"), priority("x_1_P"));
        // FCString::IsNumeric + Atoi: a decimal reads as its integer part,
        // and a negative or non-number is version 1.
        assert_eq!(priority("x_1.5_P"), base + 200);
        assert_eq!(priority("x_-3_P"), base + 100);
        assert_eq!(priority("x_beta_P"), base + 100);
    }
}
