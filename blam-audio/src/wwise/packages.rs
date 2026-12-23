//! The Wwise packages of one title and language: the package files a
//! [`BankRequest`] lists, with their banks and streamed files indexed by id.
//! Only the directories are read here; a bank's records and each recording
//! are read on demand, from their own span of the file (the H4 stream
//! package is ~1.7 GB, and 99% of a bank is audio).
//!
//! **The package set** (map-loading.md "Automatic mounting", h2amp-mount.md
//! step 2): the game walks `globals\globals.globals` → `sound globals[0]` →
//! `Streaming pack files` in authored order (H4 `0x1402041e0`, H2AMP
//! `0x1401ffe00`); [`BankRequest::packs`] are those rows. Each is a file name
//! under `sound/pc`; its `Language pack` flag selects localized lookup under
//! the language folder, and on failure the row is tried once more without the
//! language flag, at the top of `sound/pc` (H2AMP `0x140346d10` →
//! `0x1406f8980` → `0x1406f8820`; \[inferred\] for H4, whose open path
//! `0x140349b70` → `0x1406fb6c0` was traced only for packages that exist).
//! A row whose file is absent or not a package (the H4 kit's four-byte
//! `Stub` DLC files) does not mount. A request without rows (the globals
//! cannot be read or list none) mounts what the games ship
//! ([`EXPECTED_PACKAGES`]), with a note saying so.
//!
//! **Lookup order**: the localized packages first, then the shared ones,
//! whatever order the rows mounted them in (h2amp-mount.md step 4: the
//! bank loader `0x1406fa3f0` probes the list through `0x1406f8410` with
//! the localized flag first, then shared; map-loading.md: in H4, whose rows
//! open shared first, a bank in both resolves to the localized copy).
//! Within each group the last mounted is looked at first (successful
//! mounts are prepended).
//!
//! The language rule: the named folder if it exists, else `english(us)`, else
//! the first folder that holds a package. A package folder that does not exist (an H2AMP kit
//! without its packages, `h2amp-kit-media.md`) is
//! [`SilenceReason::BankUnavailable`]; nothing is ever borrowed from another
//! title's packages (`wwise-execution.md` W6).
//!
//! **Read failures keep their own reasons** (streaming.md #3: missing
//! package entry, short read, rejected load and failed seek are distinct
//! diagnostics): an id no mounted package lists is
//! [`SilenceReason::MissingPackageEntry`]; an entry that runs past its
//! package or a read that ends early is [`SilenceReason::ShortRead`]; a
//! failed seek is [`SilenceReason::SeekFailed`]; bank bytes the bank reader
//! refuses are [`SilenceReason::LoadRejected`] (the load result is not 1:
//! "Invalid file", result 7, streaming.md step 2).

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::io::{self, ErrorKind, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use blam_sim::sound::sound_banks::{BankRequest, BankScope, StreamingPack};
use blam_sim::sound::sound_commands::SilenceReason;
use blam_tags::audio::wwise::bnk::BankIndex;
use blam_tags::audio::wwise::{Pck, external_key, hash_name};

/// Why packages or a file in them could not be read.
pub type PackageError = (SilenceReason, String);

/// The language folder opened when none is named.
const PREFERRED_LANGUAGE: &str = "english(us)";

/// The language name the AKPK tables give language-neutral rows: H4's
/// external rows carry it even in localized packages (media88.md: "Both
/// English and German mark all external entries as table language `sfx`;
/// the selected package still matters").
const NEUTRAL_LANGUAGE: &str = "sfx";

/// The package files the Wwise titles mount, in H2AMP's authored order:
/// its `globals` tag's `Streaming pack files` rows, localized streams and
/// banks first, then the shared ones (h2amp-mount.md step 2, H2AMP
/// `0x1401ffe00` → `0x140346d10`; the H4 kit lists the same four names,
/// shared first, plus DLC stubs). `true`: under the language folder. What a
/// missing-package diagnostic names, and what a request without the globals'
/// rows mounts.
pub const EXPECTED_PACKAGES: [(&str, bool); 4] = [("soundstream.pck", true), ("soundbank.pck", true), ("sfxstream.pck", false), ("sfxbank.pck", false)];

/// The bank name Init is requested by (kind 1, h2amp-mount.md step 3).
const INIT_BANK: &str = "init";

/// The package files `dir` should hold for `language` (the named folder,
/// else `PREFERRED_LANGUAGE`), in [`EXPECTED_PACKAGES`] order, relative
/// to `dir` with `/` separators: what a missing-bank result names
/// (h2amp-mount.md #4: "A positive mount of H2AMP's own packages still
/// requires `sound/pc/sfxstream.pck`, `sfxbank.pck`,
/// `english(us)/soundstream.pck` and `english(us)/soundbank.pck`").
pub fn expected_package_files(language: Option<&str>) -> Vec<String> {
    let lang = language.filter(|l| !l.is_empty()).unwrap_or(PREFERRED_LANGUAGE);
    EXPECTED_PACKAGES.iter().map(|&(name, localized)| if localized { format!("{lang}/{name}") } else { name.to_owned() }).collect()
}

/// The expected package files ([`expected_package_files`]) that are not
/// files under `dir` (names compared without regard to case, as the game's
/// file system does on Windows).
pub fn absent_expected_packages(dir: &Path, language: Option<&str>) -> Vec<String> {
    expected_package_files(language)
        .into_iter()
        .filter(|rel| {
            let (folder, name) = match rel.rsplit_once('/') {
                Some((sub, name)) => (dir.join(sub), name),
                None => (dir.to_path_buf(), rel.as_str()),
            };
            file_ci(&folder, name).is_none()
        })
        .collect()
}

/// The file `name` directly in `folder`, its name compared without regard
/// to case (the game's file system is Windows').
fn file_ci(folder: &Path, name: &str) -> Option<PathBuf> {
    std::fs::read_dir(folder).ok()?.flatten().map(|e| e.path()).find(|p| p.is_file() && p.file_name().is_some_and(|n| n.to_string_lossy().eq_ignore_ascii_case(name)))
}

/// `"; expected package files missing: a, b"` for a diagnostic, or empty
/// when every expected file is present.
fn absent_note(dir: &Path, language: Option<&str>) -> String {
    let absent = absent_expected_packages(dir, language);
    if absent.is_empty() { String::new() } else { format!("; expected package files missing: {}", absent.join(", ")) }
}

/// Whether an external-table row of language `row` may serve `selected`
/// (the opened language folder's name): a language-neutral row (`sfx`, or
/// no name) or the selected language's own; never another language's
/// (external-tags.md #5: "Keep the selected package directory and row
/// language together"). [inferred]: the native lookup's language selector
/// was traced only on rows marked `sfx` (media88.md); a row of a third
/// language was not observed.
fn row_language_serves(row: &str, selected: Option<&str>) -> bool {
    row.is_empty() || row.eq_ignore_ascii_case(NEUTRAL_LANGUAGE) || selected.is_some_and(|s| row.eq_ignore_ascii_case(s))
}

/// The banks a demand names with their ids, in the order they are asked for,
/// each once, with Init first whether or not it is named (map-loading.md:
/// "Clearing the flag added `init` first").
fn demanded(banks: &[Arc<str>]) -> Vec<(&str, u32)> {
    let mut asked = HashSet::new();
    let names = std::iter::once(INIT_BANK).chain(banks.iter().map(|name| &**name));
    names.map(|name| (name, hash_name(name))).filter(|(_, id)| asked.insert(*id)).collect()
}

/// `"; demanded banks not loaded: …"` for a demand whose packages cannot be
/// opened: each of its banks is a failed load (h2amp-mount.md step 4: all
/// eight rows reached `LoadFailed`).
fn unloaded_note(scope: &BankScope) -> String {
    match scope {
        BankScope::All => String::new(),
        BankScope::Demand { banks, .. } => {
            let banks: Vec<String> = demanded(banks).into_iter().map(|(name, id)| format!("`{name}` ({id})")).collect();
            format!("; demanded banks not loaded: {}", banks.join(", "))
        }
    }
}

/// A handle on `pck` of the caller's own, once `size` bytes at `offset` are
/// known to lie in it: a span past the package's end is a short read, a file
/// that cannot be reopened unavailable.
fn open_span(pck: &Pck, offset: u64, size: u64, what: &str) -> Result<std::fs::File, PackageError> {
    let path = pck.path();
    let file = pck.file().map_err(|e| (read_fault(&e), format!("{what}: reopen {}: {e}", path.display())))?;
    let len = file.metadata().map_err(|e| (SilenceReason::BankUnavailable, format!("{what}: stat {}: {e}", path.display())))?.len();
    let end = offset.checked_add(size).ok_or_else(|| (SilenceReason::CorruptData, format!("{what}: {size} bytes at {offset} overflow")))?;
    if end > len {
        return Err((SilenceReason::ShortRead, format!("{what}: {size} bytes at {offset} run past the {len}-byte package {}", path.display())));
    }
    Ok(file)
}

/// Read `size` bytes at `offset` of `pck`, each failure with its own
/// reason: [`open_span`]'s, a read that ends early a short read, a failed
/// seek a failed seek.
fn read_span(pck: &Pck, offset: u64, size: u64, what: &str) -> Result<Vec<u8>, PackageError> {
    let mut file = open_span(pck, offset, size, what)?;
    let path = pck.path();
    file.seek(SeekFrom::Start(offset)).map_err(|e| (SilenceReason::SeekFailed, format!("{what}: seek to {offset} in {}: {e}", path.display())))?;
    let size = usize::try_from(size).map_err(|_| (SilenceReason::CorruptData, format!("{what}: {size} bytes is too large for this machine")))?;
    let mut buf = vec![0u8; size];
    file.read_exact(&mut buf).map_err(|e| (read_fault(&e), format!("{what}: read {size} bytes at {offset} of {}: {e}", path.display())))?;
    Ok(buf)
}

/// Why a read failed.
fn read_fault(error: &io::Error) -> SilenceReason {
    if error.kind() == ErrorKind::UnexpectedEof { SilenceReason::ShortRead } else { SilenceReason::BankUnavailable }
}

/// A package under the bank reader, which only says that it failed: this
/// keeps whether the file was the cause.
struct WatchedFile {
    file: std::fs::File,
    fault: Option<SilenceReason>,
}

impl Read for WatchedFile {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let read = self.file.read(buf);
        if let Err(error) = &read
            && error.kind() != ErrorKind::Interrupted
        {
            self.fault.get_or_insert(read_fault(error));
        }
        read
    }
}

impl Seek for WatchedFile {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        let at = self.file.seek(to);
        if at.is_err() {
            self.fault.get_or_insert(SilenceReason::SeekFailed);
        }
        at
    }
}

/// The winning row's payload. Its lookup key and language are already
/// accounted for by the table and the package mounting rules.
#[derive(Debug)]
struct PackageSpan {
    package: usize,
    offset: u64,
    size: u64,
}

/// Where one bank lies.
#[derive(Debug)]
struct BankPlace {
    span: PackageSpan,
    /// The recordings in its `DATA`: `(id, offset in the bank, size)`. Known
    /// once the bank's index was read.
    embedded: OnceLock<Vec<(u32, u64, u32)>>,
}

/// What a graph takes over from the packages its banks came from.
#[derive(Debug, Default)]
pub(super) struct PackageSet {
    pub dir: PathBuf,
    /// The language that was asked for.
    pub language: Option<String>,
    /// The id of every streamed file, one table for all graphs.
    pub streams: Arc<HashSet<u32>>,
    /// What opening the packages reported.
    pub notes: Vec<String>,
}

/// See the module documentation.
#[derive(Debug)]
pub struct WwisePackages {
    pub dir: PathBuf,
    /// The language folder opened, if any.
    pub language_dir: Option<PathBuf>,
    pcks: Vec<Pck>,
    /// Per mounted package: opened with the localized flag.
    localized: Vec<bool>,
    /// By bank id (first in lookup order wins).
    banks: HashMap<u32, BankPlace>,
    /// Streamed file id → payload.
    streams: HashMap<u32, PackageSpan>,
    /// External-table key → payload (first in lookup order wins;
    /// rows of a language other than the selected one or `sfx` are left
    /// out; the key is only meaningful with its package, streaming.md
    /// "Include package identity").
    externals: HashMap<u64, PackageSpan>,
    /// Bank ids in lookup order.
    bank_order: Vec<u32>,
    /// The package files opened, in open order.
    pub opened: Vec<PathBuf>,
    /// Packages that could not be opened, and why.
    pub skipped: Vec<String>,
    /// Where the package set came from when not from the globals' rows, for
    /// the diagnostics.
    pub notes: Vec<String>,
    set: Arc<PackageSet>,
}

impl WwisePackages {
    /// Open the packages `request` lists, in its order: localized rows under
    /// the language's folder (module documentation).
    pub fn open(request: &BankRequest) -> Result<Self, PackageError> {
        let dir = &*request.packages;
        let language = request.language.as_deref();
        if !dir.is_dir() {
            return Err((SilenceReason::BankUnavailable, format!("no Wwise package folder {} (expected {}){}", dir.display(), expected_package_files(language).join(", "), unloaded_note(&request.scope))));
        }
        let mut packages = WwisePackages {
            dir: dir.to_path_buf(),
            language_dir: pick_language_dir(dir, language),
            pcks: Vec::new(),
            localized: Vec::new(),
            banks: HashMap::new(),
            streams: HashMap::new(),
            externals: HashMap::new(),
            bank_order: Vec::new(),
            opened: Vec::new(),
            skipped: Vec::new(),
            notes: Vec::new(),
            set: Arc::default(),
        };
        match request.packs.as_deref().filter(|rows| !rows.is_empty()) {
            Some(rows) => {
                for StreamingPack { file, language_pack } in rows {
                    packages.mount(file, *language_pack);
                }
            }
            None => {
                packages.notes.push("the globals list no streaming pack files: the packages the games ship are mounted".to_owned());
                for (file, language_pack) in EXPECTED_PACKAGES {
                    packages.mount(file, language_pack);
                }
            }
        }
        let selected = packages.language_dir.as_ref().and_then(|d| d.file_name()).map(|n| n.to_string_lossy().into_owned());
        // Localized packages first, then shared; within each, the last
        // mounted first (successful mounts are prepended).
        for index in lookup_order(&packages.localized) {
            let pck = &mut packages.pcks[index];
            // Keep the Pck's file identity for validated range reads, but
            // consume its directory tables as they are folded into the lookup.
            for entry in std::mem::take(&mut pck.banks) {
                if let Entry::Vacant(place) = packages.banks.entry(entry.id) {
                    packages.bank_order.push(entry.id);
                    let span = PackageSpan { package: index, offset: entry.offset, size: entry.size };
                    place.insert(BankPlace { span, embedded: OnceLock::new() });
                }
            }
            for entry in std::mem::take(&mut pck.streams) {
                packages.streams.entry(entry.id).or_insert(PackageSpan { package: index, offset: entry.offset, size: entry.size });
            }
            for entry in std::mem::take(&mut pck.externals).into_iter().filter(|e| row_language_serves(&e.language, selected.as_deref())) {
                packages.externals.entry(entry.key).or_insert(PackageSpan { package: index, offset: entry.offset, size: entry.size });
            }
        }
        if packages.pcks.is_empty() {
            let why = if packages.skipped.is_empty() { String::new() } else { format!(" ({})", packages.skipped.join("; ")) };
            return Err((SilenceReason::BankUnavailable, format!("no readable Wwise package in {}{why}{}{}", dir.display(), absent_note(dir, language), unloaded_note(&request.scope))));
        }
        packages.set = Arc::new(PackageSet {
            dir: dir.to_path_buf(),
            language: language.map(str::to_owned),
            streams: Arc::new(packages.streams.keys().copied().collect()),
            notes: packages.notes.iter().chain(&packages.skipped).cloned().collect(),
        });
        Ok(packages)
    }

    /// Mount one row: a localized one under the language folder first, then
    /// once without the language flag (h2amp-mount.md step 2).
    fn mount(&mut self, file: &str, language_pack: bool) {
        let localized = self.language_dir.clone().filter(|_| language_pack).map(|dir| (dir, true));
        let mut why = Vec::new();
        for (folder, localized) in localized.into_iter().chain([(self.dir.clone(), false)]) {
            match file_ci(&folder, file) {
                Some(path) => {
                    if self.try_mount(path, localized, &mut why) {
                        return;
                    }
                }
                None => why.push(format!("{}: not found", folder.join(file).display())),
            }
        }
        self.skipped.push(format!("package `{file}`: {}", why.join("; ")));
    }

    /// Open the package at `path` and add it after those opened; `false`
    /// with the reason in `why` when it is not a package (a `Stub`).
    fn try_mount(&mut self, path: PathBuf, localized: bool, why: &mut Vec<String>) -> bool {
        match Pck::open(&path) {
            Ok(pck) => {
                self.opened.push(path);
                self.pcks.push(pck);
                self.localized.push(localized);
                true
            }
            Err(error) => {
                why.push(format!("{}: {error}", path.display()));
                false
            }
        }
    }

    /// Bank ids in lookup order (localized packages first, newest first
    /// within each group).
    pub fn bank_ids(&self) -> &[u32] {
        &self.bank_order
    }

    /// Whether an opened package holds bank `id`.
    pub fn has_bank(&self, id: u32) -> bool {
        self.banks.contains_key(&id)
    }

    /// The package file bank `id` resolves to.
    pub fn bank_package(&self, id: u32) -> Option<&Path> {
        self.banks.get(&id).and_then(|bank| self.opened.get(bank.span.package)).map(PathBuf::as_path)
    }

    /// The package file streamed file `id` resolves to.
    pub fn stream_package(&self, id: u32) -> Option<&Path> {
        self.streams.get(&id).and_then(|span| self.opened.get(span.package)).map(PathBuf::as_path)
    }

    /// The package file whose external table [`Self::read_external`] finds
    /// `file_id` in.
    pub fn external_package(&self, file_id: u32) -> Option<&Path> {
        self.externals.get(&external_key(file_id)).and_then(|span| self.opened.get(span.package)).map(PathBuf::as_path)
    }

    /// The banks `scope` asks for that an opened package holds, in the order
    /// they are read (every bank in lookup order, or [`demanded`]'s), and a
    /// line for each one that cannot be had.
    pub(crate) fn requested(&self, scope: &BankScope) -> (Vec<u32>, Vec<String>) {
        let (banks, unresolved) = match scope {
            BankScope::All => return (self.bank_order.clone(), Vec::new()),
            BankScope::Demand { banks, unresolved } => (banks, unresolved),
        };
        let mut ids = Vec::new();
        let mut missing = Vec::new();
        for (name, id) in demanded(banks) {
            if self.has_bank(id) {
                ids.push(id);
            } else {
                missing.push(format!("bank `{name}` ({id}) is in none of {}{}", self.describe_opened(), self.describe_absent_expected()));
            }
        }
        missing.extend(unresolved.iter().cloned());
        (ids, missing)
    }

    /// The opened package files in lookup order, for a diagnostic that
    /// names where a bank was looked for (h2amp-mount.md #4).
    pub fn describe_opened(&self) -> String {
        if self.opened.is_empty() {
            return "no package".to_owned();
        }
        lookup_order(&self.localized)
            .into_iter()
            .map(|index| {
                let path = &self.opened[index];
                path.strip_prefix(&self.dir).unwrap_or(path).display().to_string()
            })
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// The expected package files this folder lacks, as a diagnostic tail
    /// (`"; expected package files missing: …"`, or empty): named in a
    /// missing-bank result (h2amp-mount.md #4).
    pub fn describe_absent_expected(&self) -> String {
        let language = self.language_dir.as_ref().and_then(|d| d.file_name()).map(|n| n.to_string_lossy().into_owned());
        absent_note(&self.dir, language.as_deref())
    }

    /// What a graph of these packages' banks takes over from them.
    pub(super) fn set(&self) -> Arc<PackageSet> {
        Arc::clone(&self.set)
    }

    fn bank(&self, id: u32) -> Result<(&Pck, &BankPlace), PackageError> {
        let bank = self.banks.get(&id).ok_or_else(|| (SilenceReason::BankUnavailable, format!("bank {id} is in no opened package ({})", self.describe_opened())))?;
        let pck = self.pcks.get(bank.span.package).ok_or_else(|| (SilenceReason::BankUnavailable, format!("bank {id}: package index past the opened packages")))?;
        Ok((pck, bank))
    }

    /// Read one bank without its audio. A bank no package lists is
    /// unavailable; a short read or failed seek keeps its reason; bytes the
    /// bank reader refuses are a rejected load (streaming.md step 2: only
    /// load result 1 reaches `Ready`; "Invalid file" is result 7).
    pub(super) fn read_index(&self, id: u32) -> Result<BankIndex, PackageError> {
        let (pck, bank) = self.bank(id)?;
        let file = open_span(pck, bank.span.offset, bank.span.size, &format!("bank {id}"))?;
        let mut input = WatchedFile { file, fault: None };
        let index = BankIndex::read(&mut input, bank.span.offset, bank.span.size).map_err(|e| (input.fault.unwrap_or(SilenceReason::LoadRejected), format!("bank {id}: {e}")))?;
        bank.embedded.get_or_init(|| index.embedded.clone());
        Ok(index)
    }

    /// Read the recording `id` out of the `DATA` of bank `bank`, and nothing
    /// else of the bank.
    pub fn read_embedded(&self, bank: u32, id: u32) -> Result<Vec<u8>, PackageError> {
        let (pck, place) = self.bank(bank)?;
        if place.embedded.get().is_none() {
            self.read_index(bank)?;
        }
        let found = place.embedded.get().and_then(|embedded| embedded.iter().find(|(media, _, _)| *media == id));
        let &(_, offset, size) = found.ok_or_else(|| (SilenceReason::MissingMedia, format!("bank {bank} has no embedded WEM {id} in its DATA")))?;
        read_span(pck, place.span.offset.saturating_add(offset), u64::from(size), &format!("WEM {id} of bank {bank}"))
    }

    /// Whether an opened package's external table holds external file
    /// `file_id` (`%u.wem`, [`external_key`]).
    pub fn has_external(&self, file_id: u32) -> bool {
        self.externals.contains_key(&external_key(file_id))
    }

    /// Read the WEM an external source was bound to: `file_id` formatted
    /// `%u.wem`, hashed FNV-1 64 and looked up in the packages' external
    /// tables in lookup order, rows of the selected language or `sfx`
    /// only (external-tags.md #4–5; H4 `0x1406FCEF0` format, `0x140818110`
    /// lookup). A miss is `MissingPackageEntry` naming the key: the binding
    /// was made, the mounted packages have no such row (streaming.md #3;
    /// h2amp-kit-media.md: the H2AMP kit has none).
    pub fn read_external(&self, file_id: u32) -> Result<Vec<u8>, PackageError> {
        let key = external_key(file_id);
        let span = self.externals.get(&key).ok_or_else(|| (SilenceReason::MissingPackageEntry, format!("external WEM {file_id}.wem (key {key:016x}) is in no opened package's external table ({})", self.describe_opened())))?;
        let pck = self.pcks.get(span.package).ok_or_else(|| (SilenceReason::BankUnavailable, format!("external WEM {file_id}: package index past the opened packages")))?;
        read_span(pck, span.offset, span.size, &format!("external WEM {file_id}"))
    }

    /// Read one streamed file whole. An id no mounted package lists is a
    /// missing package entry (streaming.md #3).
    pub fn read_stream(&self, id: u32) -> Result<Vec<u8>, PackageError> {
        let span = self.streams.get(&id).ok_or_else(|| (SilenceReason::MissingPackageEntry, format!("streamed WEM {id} is in no opened package ({})", self.describe_opened())))?;
        let pck = self.pcks.get(span.package).ok_or_else(|| (SilenceReason::BankUnavailable, format!("WEM {id}: package index past the opened packages")))?;
        read_span(pck, span.offset, span.size, &format!("WEM {id}"))
    }
}

/// The `.pck` files directly in `dir`, sorted (deterministic across
/// platforms).
fn pck_files(dir: &Path) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|rd| rd.flatten().map(|e| e.path()).filter(|p| p.is_file() && p.extension().is_some_and(|e| e.eq_ignore_ascii_case("pck"))).collect())
        .unwrap_or_default();
    paths.sort();
    paths
}

/// The language folder: the named one if it exists, else
/// [`PREFERRED_LANGUAGE`], else the first folder holding a package.
fn pick_language_dir(base: &Path, language: Option<&str>) -> Option<PathBuf> {
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(base).into_iter().flatten().flatten()
        .map(|entry| entry.path()).filter(|path| path.is_dir()).collect();
    dirs.sort();
    // Use the spelling on disk even when a direct path would open with
    // the requested spelling on a case-insensitive file system.
    let named = |name: &str| {
        dirs.iter()
            .find(|path| path.file_name().is_some_and(|part| part == name))
            .or_else(|| dirs.iter().find(|path| path.file_name().is_some_and(|part| part.eq_ignore_ascii_case(name))))
            .cloned()
    };
    if let Some(language) = language.filter(|name| !name.is_empty()) {
        let english_alias = if language.eq_ignore_ascii_case("english") {
            named("english(us)")
        } else if language.eq_ignore_ascii_case("english(us)") {
            named("english")
        } else {
            None
        };
        if let Some(path) = named(language).or(english_alias) {
            return Some(path);
        }
    }
    named(PREFERRED_LANGUAGE).or_else(|| dirs.iter().find(|path| !pck_files(path).is_empty()).cloned())
}

/// The order the mounted packages are searched (`localized[i]`: package
/// `i` sits in the language folder): the localized ones, last mounted
/// first, then the shared ones, last mounted first (module docs).
fn lookup_order(localized: &[bool]) -> Vec<usize> {
    let newest_first = (0..localized.len()).rev();
    newest_first.clone().filter(|&i| localized[i]).chain(newest_first.filter(|&i| !localized[i])).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every bank of the packages in `dir`; `None`: those the games ship.
    fn request(dir: &Path, packs: Option<&[StreamingPack]>) -> BankRequest {
        BankRequest { packages: Arc::from(dir), language: None, scope: BankScope::All, packs: packs.map(Arc::from) }
    }

    /// map-loading.md: a bank in both the language's and the shared
    /// package resolves to the localized copy, whatever the file names'
    /// sort order.
    #[test]
    fn localized_packages_are_searched_first_whatever_the_mount_order() {
        // H2AMP's rows mount localized first, H4's shared first: either way
        // the localized packages are searched before the shared ones.
        assert_eq!(lookup_order(&[true, true, false, false]), vec![1, 0, 3, 2]);
        assert_eq!(lookup_order(&[false, false, true, true]), vec![3, 2, 1, 0]);
        assert_eq!(lookup_order(&[]), Vec::<usize>::new());
    }

    #[test]
    fn a_requested_english_alias_wins_over_an_unrelated_language() {
        let dir = std::env::temp_dir().join(format!("blam-audio-pck-alias-{}", std::process::id()));
        let english = dir.join("English");
        let french = dir.join("french");
        std::fs::create_dir_all(&english).expect("English folder");
        std::fs::create_dir_all(&french).expect("French folder");
        assert_eq!(pick_language_dir(&dir, Some("english(us)")), Some(english));
        assert_eq!(pick_language_dir(&dir, Some("FRENCH")), Some(french));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_localized_package_wins() {
        let dir = std::env::temp_dir().join(format!("blam-audio-pck-order-{}", std::process::id()));
        let lang = dir.join("english(us)");
        let _ = std::fs::create_dir_all(&lang);
        // Both packages hold bank 7.
        write_pck(&dir.join("sfxbank.pck"), 7, b"shared!!");
        write_pck(&lang.join("soundbank.pck"), 7, b"local!!!");
        write_pck_entry(&dir.join("sfxstream.pck"), 8, b"shared stream", true);
        write_pck_entry(&lang.join("soundstream.pck"), 8, b"local stream", true);
        let packages = WwisePackages::open(&request(&dir, None)).expect("opens");
        assert_eq!(packages.bank_package(7), Some(lang.join("soundbank.pck").as_path()));
        assert!(packages.describe_opened().starts_with("english(us)"), "{}", packages.describe_opened());
        assert_eq!(packages.stream_package(8), Some(lang.join("soundstream.pck").as_path()));
        assert_eq!(packages.read_stream(8).unwrap(), b"local stream");
        assert!(packages.pcks.iter().all(|pck| pck.banks.capacity() == 0 && pck.streams.capacity() == 0));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A one-bank AKPK: header, an empty language table, one bank entry
    /// (block size 1) and its bytes.
    fn write_pck(path: &Path, id: u32, body: &[u8]) {
        write_pck_entry(path, id, body, false);
    }

    fn write_pck_entry(path: &Path, id: u32, body: &[u8], streamed: bool) {
        let mut b = Vec::new();
        let languages = 4u32; // count 0
        let (banks, streams) = if streamed { (4u32, 24u32) } else { (24u32, 4u32) };
        let header = 4 * 4 + languages + banks + streams + 4; // version..externals + sections
        b.extend_from_slice(b"AKPK");
        b.extend_from_slice(&header.to_le_bytes());
        for v in [1u32, languages, banks, streams, 0] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&0u32.to_le_bytes());
        let start = 8 + header;
        if streamed {
            b.extend_from_slice(&0u32.to_le_bytes()); // no banks
        }
        b.extend_from_slice(&1u32.to_le_bytes());
        for v in [id, 1, body.len() as u32, start, 0] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        if !streamed {
            b.extend_from_slice(&0u32.to_le_bytes()); // no streams
        }
        b.resize(start as usize, 0);
        b.extend_from_slice(body);
        let _ = std::fs::write(path, b);
    }

    /// external-tags.md #4–5: a bound file id resolves through the external
    /// table by the FNV-1 64 of `%u.wem`; an id the mounted tables lack is
    /// `MissingPackageEntry` (streaming.md #3).
    #[test]
    fn an_external_file_id_reads_its_table_row() {
        let dir = std::env::temp_dir().join(format!("blam-audio-pck-external-{}", std::process::id()));
        let lang = dir.join("english(us)");
        let _ = std::fs::create_dir_all(&lang);
        write_pck(&dir.join("sfxbank.pck"), 7, b"shared!!");
        write_external_pck(&lang.join("soundstream.pck"), 3_999_326_682, b"RIFFvoice");
        let packages = WwisePackages::open(&request(&dir, None)).expect("opens");
        assert!(packages.has_external(3_999_326_682));
        assert_eq!(packages.read_external(3_999_326_682).expect("reads"), b"RIFFvoice");
        assert!(packages.pcks.iter().all(|pck| pck.externals.capacity() == 0));
        let Err((reason, detail)) = packages.read_external(1) else { panic!("an unbound id read") };
        assert_eq!(reason, SilenceReason::MissingPackageEntry);
        assert!(detail.contains("1.wem"), "{detail}");
        let Err((reason, _)) = packages.read_stream(9) else { panic!("an unlisted stream read") };
        assert_eq!(reason, SilenceReason::MissingPackageEntry);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// An AKPK with empty bank and stream tables and one external row.
    fn write_external_pck(path: &Path, file_id: u32, body: &[u8]) {
        let mut b = Vec::new();
        let (languages, banks, streams, externals) = (4u32, 4u32, 4u32, 4u32 + 24);
        let header = 4 * 5 + languages + banks + streams + externals;
        b.extend_from_slice(b"AKPK");
        b.extend_from_slice(&header.to_le_bytes());
        for v in [1u32, languages, banks, streams, externals] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        for _ in 0..3 {
            b.extend_from_slice(&0u32.to_le_bytes());
        }
        let start = 8 + header;
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&external_key(file_id).to_le_bytes());
        for v in [1, body.len() as u32, start, 0] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.resize(start as usize, 0);
        b.extend_from_slice(body);
        let _ = std::fs::write(path, b);
    }

    #[test]
    fn a_missing_folder_is_bank_unavailable() {
        let Err((reason, detail)) = WwisePackages::open(&request(Path::new("/nonexistent/blam-audio-test/sound/pc"), None)) else { panic!("opened") };
        assert_eq!(reason, SilenceReason::BankUnavailable);
        assert!(detail.contains("sound/pc") || detail.contains("sound\\pc"), "{detail}");
        // h2amp-mount.md #4: the result names the package files expected.
        for name in ["english(us)/soundstream.pck", "english(us)/soundbank.pck", "sfxstream.pck", "sfxbank.pck"] {
            assert!(detail.contains(name), "{name} in {detail}");
        }
    }

    /// h2amp-mount.md #4: the expected files follow the language, and a
    /// folder holding only some of them names the others.
    #[test]
    fn absent_expected_packages_are_named() {
        assert_eq!(expected_package_files(Some("german")), vec!["german/soundstream.pck", "german/soundbank.pck", "sfxstream.pck", "sfxbank.pck"]);
        let dir = std::env::temp_dir().join(format!("blam-audio-pck-expected-{}", std::process::id()));
        let lang = dir.join("english(us)");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&lang).expect("dirs");
        std::fs::write(dir.join("SFXBANK.pck"), b"x").expect("write");
        std::fs::write(lang.join("soundbank.pck"), b"x").expect("write");
        assert_eq!(absent_expected_packages(&dir, None), vec!["english(us)/soundstream.pck", "sfxstream.pck"]);
        assert!(absent_note(&dir, None).contains("sfxstream.pck"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// map-loading.md / h2amp-mount.md step 2: the globals' rows decide
    /// the set, in authored order. A localized row is tried under the
    /// language folder, then once at the top; a package the rows do not
    /// name (an extra `.pck` in the folder) does not mount, and a row whose
    /// file is a `Stub` is skipped.
    #[test]
    fn the_globals_rows_decide_the_package_set() {
        let dir = std::env::temp_dir().join(format!("blam-audio-pck-rows-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let lang = dir.join("english(us)");
        std::fs::create_dir_all(&lang).expect("dirs");
        write_pck(&dir.join("sfxbank.pck"), 7, b"shared!!");
        write_pck(&lang.join("soundbank.pck"), 8, b"local!!!");
        // Localized flag, but only at the top: found on the second try.
        write_pck(&dir.join("soundstream.pck"), 9, b"toplevel");
        write_pck(&dir.join("extra.pck"), 10, b"extra!!!");
        std::fs::write(dir.join("sfxbank_dlc.pck"), b"Stub").expect("stub");
        let rows = [
            StreamingPack { file: "SFXBANK.pck".to_owned(), language_pack: false },
            StreamingPack { file: "soundbank.pck".to_owned(), language_pack: true },
            StreamingPack { file: "soundstream.pck".to_owned(), language_pack: true },
            StreamingPack { file: "sfxbank_dlc.pck".to_owned(), language_pack: false },
        ];
        let packages = WwisePackages::open(&request(&dir, Some(&rows))).expect("opens");
        assert_eq!(packages.opened, vec![dir.join("sfxbank.pck"), lang.join("soundbank.pck"), dir.join("soundstream.pck")]);
        assert_eq!(packages.bank_ids(), &[8, 9, 7], "the top-level retry mounts as shared");
        assert!(!packages.has_bank(10), "a package the globals do not list is not mounted");
        assert!(packages.skipped.iter().any(|s| s.contains("sfxbank_dlc.pck")), "{:?}", packages.skipped);
        assert!(packages.notes.is_empty());
        // No rows: what the games ship, said in a note.
        let shipped = WwisePackages::open(&request(&dir, None)).expect("opens");
        assert!(shipped.has_bank(7) && shipped.has_bank(8) && shipped.has_bank(9) && !shipped.has_bank(10));
        assert_eq!(shipped.notes.len(), 1, "{:?}", shipped.notes);
        assert!(shipped.skipped.iter().any(|s| s.contains("sfxstream.pck")), "{:?}", shipped.skipped);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// streaming.md #3: an entry that runs past its package is a short
    /// read; bank bytes the bank reader refuses are a rejected load.
    #[test]
    fn read_failures_keep_their_reasons() {
        let dir = std::env::temp_dir().join(format!("blam-audio-pck-reads-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("dirs");
        let path = dir.join("sfxbank.pck");
        write_pck(&path, 7, b"not a bank at all");
        let packages = WwisePackages::open(&request(&dir, None)).expect("opens");
        let Err((reason, _)) = packages.read_index(7) else { panic!("parsed") };
        assert_eq!(reason, SilenceReason::LoadRejected);
        // Cut the package inside the bank's bytes.
        let bytes = std::fs::read(&path).expect("read");
        std::fs::write(&path, &bytes[..bytes.len() - 4]).expect("truncate");
        let Err((reason, detail)) = packages.read_index(7) else { panic!("read") };
        assert_eq!(reason, SilenceReason::ShortRead, "{detail}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_replaced_package_is_not_read_through_its_old_index() {
        let dir = std::env::temp_dir().join(format!("blam-audio-pck-replaced-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("package folder");
        let path = dir.join("sfxbank.pck");
        write_pck(&path, 7, b"old bank");
        let old = WwisePackages::open(&request(&dir, None)).expect("old directory");
        write_pck(&path, 8, b"different bank bytes");
        let Err((reason, _)) = old.read_index(7) else { panic!("read the replacement at the old offset") };
        assert_eq!(reason, SilenceReason::BankUnavailable);
        let new = WwisePackages::open(&request(&dir, None)).expect("replacement directory");
        assert!(!new.has_bank(7));
        assert!(new.has_bank(8));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// external-tags.md #5, media88.md: an external row serves the selected
    /// language or none (`sfx`, as every H4 external row is marked), never
    /// another language's.
    #[test]
    fn an_external_row_of_another_language_is_not_served() {
        assert!(row_language_serves("sfx", Some("english(us)")));
        assert!(row_language_serves("SFX", None));
        assert!(row_language_serves("", Some("german")));
        assert!(row_language_serves("English(US)", Some("english(us)")));
        assert!(!row_language_serves("german", Some("english(us)")));
        assert!(!row_language_serves("german", None));
    }

    /// A recording is read from its own span, found through the bank's index;
    /// one the bank does not list is missing media.
    #[test]
    fn an_embedded_recording_reads_its_own_span() {
        let dir = std::env::temp_dir().join(format!("blam-audio-pck-embedded-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("dirs");
        let mut bank = Vec::new();
        let mut chunk = |tag: &[u8; 4], body: &[u8]| {
            bank.extend_from_slice(tag);
            bank.extend_from_slice(&(body.len() as u32).to_le_bytes());
            bank.extend_from_slice(body);
        };
        let words = |words: &[u32]| words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        chunk(b"BKHD", &words(&[88, 7]));
        chunk(b"DIDX", &words(&[100, 0, 5, 101, 8, 6]));
        chunk(b"DATA", b"first...second");
        write_pck(&dir.join("sfxbank.pck"), 7, &bank);
        let packages = WwisePackages::open(&request(&dir, None)).expect("opens");
        assert_eq!(packages.read_embedded(7, 101).expect("reads"), b"second");
        assert_eq!(packages.read_embedded(7, 100).expect("reads"), b"first");
        let Err((reason, _)) = packages.read_embedded(7, 102) else { panic!("an unlisted recording read") };
        assert_eq!(reason, SilenceReason::MissingMedia);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Init is read first whether or not it is named, a bank asked for twice
    /// once, and what no package holds is named with where it was looked for.
    #[test]
    fn a_demand_reads_init_first_and_names_what_is_missing() {
        let dir = std::env::temp_dir().join(format!("blam-audio-pck-demand-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("dirs");
        write_pck(&dir.join("sfxbank.pck"), hash_name("level"), b"level!!!");
        write_pck(&dir.join("sfxstream.pck"), hash_name("init"), b"init!!!!");
        let packages = WwisePackages::open(&request(&dir, None)).expect("opens");
        let banks: Vec<Arc<str>> = ["level", "LEVEL", "absent"].into_iter().map(Arc::from).collect();
        let scope = BankScope::Demand { banks, unresolved: vec!["a.soundbank: not readable".to_owned()] };
        let (ids, missing) = packages.requested(&scope);
        assert_eq!(ids, vec![hash_name("init"), hash_name("level")]);
        assert_eq!(missing.len(), 2, "{missing:?}");
        assert!(missing[0].contains("`absent`") && missing[0].contains("sfxbank.pck"), "{missing:?}");
        assert_eq!(packages.requested(&BankScope::All), (packages.bank_ids().to_vec(), Vec::new()));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
