//! The Wwise packages of one title and language: the package files the
//! globals tag lists, with their banks and streamed files indexed by id.
//! Only the directories are read here; bank and media bytes are read on
//! demand (the H4 stream package is ~1.7 GB).
//!
//! **The package set** (map-loading.md "Automatic mounting", h2amp-mount.md
//! step 2): the game walks `globals/globals.globals` → `sound globals[0]` →
//! `Streaming pack files` in authored order (H4 `0x1402041e0`, H2AMP
//! `0x1401ffe00`). Each row is a flags word and a file name under
//! `sound/pc`; its `Language pack` flag selects localized lookup under the
//! language folder, and on failure the row is tried once more without the
//! language flag, at the top of `sound/pc` (H2AMP `0x140346d10` →
//! `0x1406f8980` → `0x1406f8820`; \[inferred\] for H4, whose open path
//! `0x140349b70` → `0x1406fb6c0` was traced only for packages that exist).
//! A row whose file is absent or not a package (the H4 kit's four-byte
//! `Stub` DLC files) does not mount. Only when the globals cannot be read or
//! list no rows does every `.pck` at the top of `sound/pc` and in the
//! language folder mount instead (shared first), with a note saying so.
//!
//! **Lookup order**: the localized packages first, then the shared ones,
//! whatever order the rows mounted them in (h2amp-mount.md step 4: the
//! bank loader `0x1406fa3f0` probes the list through `0x1406f8410` with
//! the localized flag first, then shared; map-loading.md: in H4, whose rows
//! open shared first, a bank in both resolves to the localized copy).
//! Within each group the last mounted is looked at first (successful
//! mounts are prepended).
//!
//! The language rule is blam-tags `WwiseBanks::open_pc_language`'s: the
//! named folder if it exists, else `english(us)`, else the first folder that
//! holds a package. A package folder that does not exist (an H2AMP kit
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

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use blam_sim::sound::sound_commands::SilenceReason;
use blam_tags::audio::wwise::{Bnk, Pck, PckEntry, PckExternal, external_key};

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
/// missing-package diagnostic names; the mounted set comes from the
/// globals ([`streaming_packs`]).
pub const EXPECTED_PACKAGES: [(&str, bool); 4] = [("soundstream.pck", true), ("soundbank.pck", true), ("sfxstream.pck", false), ("sfxbank.pck", false)];

/// One `Streaming pack files` row of the globals' `sound globals[0]`
/// (`StreamingPackBlock`: `flags`, `Streaming pck file`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamingPack {
    /// The package's file name under `sound/pc` (or the language folder).
    pub file: String,
    /// The row's flags name `Language pack`: localized lookup.
    pub language_pack: bool,
}

/// The `Streaming pack files` rows of `<tags_root>/globals/globals.globals`
/// in authored order, read by field and option name. `Err` when the tag
/// cannot be read or has no `sound globals` element; `Ok` of an empty list
/// when it lists none. A row with an empty file name is skipped.
pub fn streaming_packs(tags_root: &Path) -> Result<Vec<StreamingPack>, String> {
    let file = tags_root.join("globals").join("globals.globals");
    let tag = blam_tags::TagFile::read(&file).map_err(|e| format!("{}: {e}", file.display()))?;
    let root = tag.root();
    let sound = root.field_ci("sound globals").and_then(|f| f.as_block()).and_then(|b| b.element(0)).ok_or_else(|| format!("{}: no sound globals", file.display()))?;
    let Some(rows) = sound.field_ci("Streaming pack files").and_then(|f| f.as_block()) else { return Ok(Vec::new()) };
    let mut out = Vec::new();
    for index in 0..rows.len() {
        let Some(row) = rows.element(index) else { continue };
        let name = match row.field_ci("Streaming pck file").and_then(|f| f.value()) {
            Some(blam_tags::TagFieldData::String(s) | blam_tags::TagFieldData::LongString(s)) => s.trim().to_owned(),
            _ => continue,
        };
        if name.is_empty() {
            continue;
        }
        let language_pack = row.field_ci("flags").and_then(|f| f.flag("Language pack")).is_some_and(|f| f.is_set());
        out.push(StreamingPack { file: name, language_pack });
    }
    Ok(out)
}

/// The kit's tags folder for a package folder `<kit>/sound/pc`:
/// `<kit>/tags`.
pub fn tags_root_of(dir: &Path) -> PathBuf {
    dir.parent().and_then(Path::parent).unwrap_or(dir).join("tags")
}

/// The package files `dir` should hold for `language` (the named folder,
/// else [`PREFERRED_LANGUAGE`]), in [`EXPECTED_PACKAGES`] order, relative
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

/// Read `size` bytes at `offset` of `pck`, each failure with its own
/// reason: a span past the package's end or a read that ends early is a
/// short read, a failed seek a failed seek, a file that cannot be reopened
/// unavailable.
fn read_span(pck: &Pck, offset: u64, size: u64, what: &str) -> Result<Vec<u8>, PackageError> {
    use std::io::{ErrorKind, Read, Seek, SeekFrom};
    let path = pck.path();
    let mut file = std::fs::File::open(path).map_err(|e| (SilenceReason::BankUnavailable, format!("{what}: reopen {}: {e}", path.display())))?;
    let len = file.metadata().map_err(|e| (SilenceReason::BankUnavailable, format!("{what}: stat {}: {e}", path.display())))?.len();
    let end = offset.checked_add(size).ok_or_else(|| (SilenceReason::CorruptData, format!("{what}: {size} bytes at {offset} overflow")))?;
    if end > len {
        return Err((SilenceReason::ShortRead, format!("{what}: {size} bytes at {offset} run past the {len}-byte package {}", path.display())));
    }
    file.seek(SeekFrom::Start(offset)).map_err(|e| (SilenceReason::SeekFailed, format!("{what}: seek to {offset} in {}: {e}", path.display())))?;
    let size = usize::try_from(size).map_err(|_| (SilenceReason::CorruptData, format!("{what}: {size} bytes is too large for this machine")))?;
    let mut buf = vec![0u8; size];
    file.read_exact(&mut buf).map_err(|e| {
        let reason = if e.kind() == ErrorKind::UnexpectedEof { SilenceReason::ShortRead } else { SilenceReason::BankUnavailable };
        (reason, format!("{what}: read {size} bytes at {offset} of {}: {e}", path.display()))
    })?;
    Ok(buf)
}

/// See the module documentation.
#[derive(Debug)]
pub struct WwisePackages {
    pub dir: PathBuf,
    /// The language folder opened, if any.
    pub language_dir: Option<PathBuf>,
    pcks: Vec<Pck>,
    /// Per mounted package: localized (its globals row names `Language
    /// pack`; in the folder fallback, it sits in the language folder).
    localized: Vec<bool>,
    /// Bank id → package and entry (first in lookup order wins).
    banks: HashMap<u32, (usize, PckEntry)>,
    /// Streamed file id → package and entry.
    streams: HashMap<u32, (usize, PckEntry)>,
    /// External-table key → package and row (first in lookup order wins;
    /// rows of a language other than the selected one or `sfx` are left
    /// out; the key is only meaningful with its package, streaming.md
    /// "Include package identity").
    externals: HashMap<u64, (usize, PckExternal)>,
    /// Bank ids in lookup order.
    bank_order: Vec<u32>,
    /// The package files opened, in open order.
    pub opened: Vec<PathBuf>,
    /// Packages that could not be opened, and why.
    pub skipped: Vec<String>,
    /// Where the package set came from when not from the globals' rows
    /// (the folder fallback and why), for the diagnostics.
    pub notes: Vec<String>,
}

impl WwisePackages {
    /// Open the packages the kit's globals list for `dir` (`<kit>/sound/pc`,
    /// globals under `<kit>/tags`: [`streaming_packs`]), localized rows
    /// under the `language` folder; every `.pck` in the two folders when
    /// the globals list none (module documentation).
    pub fn open(dir: &Path, language: Option<&str>) -> Result<Self, PackageError> {
        match streaming_packs(&tags_root_of(dir)) {
            Ok(rows) if !rows.is_empty() => Self::open_listed(dir, language, Some(&rows), None),
            Ok(_) => Self::open_listed(dir, language, None, Some("the globals list no streaming pack files".to_owned())),
            Err(e) => Self::open_listed(dir, language, None, Some(e)),
        }
    }

    /// Open `rows` in order (`None`: every `.pck` in `dir`, then in the
    /// language folder, `why` saying why the globals were not used).
    pub fn open_listed(dir: &Path, language: Option<&str>, rows: Option<&[StreamingPack]>, why: Option<String>) -> Result<Self, PackageError> {
        if !dir.is_dir() {
            return Err((SilenceReason::BankUnavailable, format!("no Wwise package folder {} (expected {})", dir.display(), expected_package_files(language).join(", "))));
        }
        let language_dir = pick_language_dir(dir, language);
        let mut packages = WwisePackages {
            dir: dir.to_path_buf(),
            language_dir,
            pcks: Vec::new(),
            localized: Vec::new(),
            banks: HashMap::new(),
            streams: HashMap::new(),
            externals: HashMap::new(),
            bank_order: Vec::new(),
            opened: Vec::new(),
            skipped: Vec::new(),
            notes: Vec::new(),
        };
        match rows {
            Some(rows) => {
                for row in rows {
                    // A localized row: the language folder first, then once
                    // without the language flag (h2amp-mount.md step 2).
                    let mut folders: Vec<PathBuf> = Vec::new();
                    if row.language_pack
                        && let Some(lang) = &packages.language_dir
                    {
                        folders.push(lang.clone());
                    }
                    folders.push(dir.to_path_buf());
                    let mut why = Vec::new();
                    let mounted = folders.iter().any(|folder| match file_ci(folder, &row.file) {
                        Some(path) => packages.try_mount(path, row.language_pack, &mut why),
                        None => {
                            why.push(format!("{}: not found", folder.join(&row.file).display()));
                            false
                        }
                    });
                    if !mounted {
                        packages.skipped.push(format!("globals row `{}`: {}", row.file, why.join("; ")));
                    }
                }
            }
            None => {
                packages.notes.push(format!("{}: every package in the folder is mounted", why.unwrap_or_else(|| "no globals package list".to_owned())));
                let mut paths = pck_files(dir);
                if let Some(lang) = &packages.language_dir {
                    paths.extend(pck_files(lang));
                }
                for path in paths {
                    let mut why = Vec::new();
                    let localized = packages.language_dir.as_ref().is_some_and(|lang| path.starts_with(lang));
                    if !packages.try_mount(path, localized, &mut why) {
                        packages.skipped.extend(why);
                    }
                }
            }
        }
        let selected = packages.language_dir.as_ref().and_then(|d| d.file_name()).map(|n| n.to_string_lossy().into_owned());
        // Localized packages first, then shared; within each, the last
        // mounted first (successful mounts are prepended).
        for index in lookup_order(&packages.localized.clone()) {
            let Some(pck) = packages.pcks.get(index) else { continue };
            for entry in &pck.banks {
                if !packages.banks.contains_key(&entry.id) {
                    packages.bank_order.push(entry.id);
                    packages.banks.insert(entry.id, (index, entry.clone()));
                }
            }
            for entry in &pck.streams {
                packages.streams.entry(entry.id).or_insert_with(|| (index, entry.clone()));
            }
            for entry in pck.externals.iter().filter(|e| row_language_serves(&e.language, selected.as_deref())) {
                packages.externals.entry(entry.key).or_insert_with(|| (index, entry.clone()));
            }
        }
        if packages.pcks.is_empty() {
            let why = if packages.skipped.is_empty() { String::new() } else { format!(" ({})", packages.skipped.join("; ")) };
            return Err((SilenceReason::BankUnavailable, format!("no readable Wwise package in {}{why}{}", dir.display(), absent_note(dir, language))));
        }
        Ok(packages)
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

    /// Bank ids in lookup order (the last package opened first).
    pub fn bank_ids(&self) -> &[u32] {
        &self.bank_order
    }

    /// Whether an opened package holds bank `id`.
    pub fn has_bank(&self, id: u32) -> bool {
        self.banks.contains_key(&id)
    }

    /// The package file bank `id` resolves to.
    pub fn bank_package(&self, id: u32) -> Option<&Path> {
        self.banks.get(&id).and_then(|(i, _)| self.opened.get(*i)).map(PathBuf::as_path)
    }

    /// The opened package files, for a diagnostic that names where a bank
    /// was looked for (h2amp-mount.md #4).
    pub fn describe_opened(&self) -> String {
        if self.opened.is_empty() {
            return "no package".to_owned();
        }
        self.opened.iter().rev().map(|p| p.strip_prefix(&self.dir).unwrap_or(p).display().to_string()).collect::<Vec<_>>().join(", ")
    }

    /// The expected package files this folder lacks, as a diagnostic tail
    /// (`"; expected package files missing: …"`, or empty): named in a
    /// missing-bank result (h2amp-mount.md #4).
    pub fn describe_absent_expected(&self) -> String {
        let language = self.language_dir.as_ref().and_then(|d| d.file_name()).map(|n| n.to_string_lossy().into_owned());
        absent_note(&self.dir, language.as_deref())
    }

    /// Streamed file ids.
    pub fn stream_ids(&self) -> impl Iterator<Item = u32> + '_ {
        self.streams.keys().copied()
    }

    pub fn has_stream(&self, id: u32) -> bool {
        self.streams.contains_key(&id)
    }

    /// Read and parse one bank. A bank no package lists is unavailable; a
    /// short read or failed seek keeps its reason ([`read_span`]); bytes
    /// the bank reader refuses are a rejected load (streaming.md step 2:
    /// only load result 1 reaches `Ready`; "Invalid file" is result 7).
    pub fn read_bank(&self, id: u32) -> Result<Bnk, PackageError> {
        let (pck, entry) = self.banks.get(&id).ok_or_else(|| (SilenceReason::BankUnavailable, format!("bank {id} is in no opened package")))?;
        let pck = self.pcks.get(*pck).ok_or_else(|| (SilenceReason::BankUnavailable, format!("bank {id}: package index past the opened packages")))?;
        let bytes = read_span(pck, entry.offset, entry.size, &format!("bank {id}"))?;
        Bnk::parse(bytes).map_err(|e| (SilenceReason::LoadRejected, format!("bank {id}: {e}")))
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
        let (pck, entry) = self.externals.get(&key).ok_or_else(|| (SilenceReason::MissingPackageEntry, format!("external WEM {file_id}.wem (key {key:016x}) is in no opened package's external table ({})", self.describe_opened())))?;
        let pck = self.pcks.get(*pck).ok_or_else(|| (SilenceReason::BankUnavailable, format!("external WEM {file_id}: package index past the opened packages")))?;
        read_span(pck, entry.offset, entry.size, &format!("external WEM {file_id}"))
    }

    /// Read one streamed file whole. An id no mounted package lists is a
    /// missing package entry (streaming.md #3).
    pub fn read_stream(&self, id: u32) -> Result<Vec<u8>, PackageError> {
        let (pck, entry) = self.streams.get(&id).ok_or_else(|| (SilenceReason::MissingPackageEntry, format!("streamed WEM {id} is in no opened package ({})", self.describe_opened())))?;
        let pck = self.pcks.get(*pck).ok_or_else(|| (SilenceReason::BankUnavailable, format!("WEM {id}: package index past the opened packages")))?;
        read_span(pck, entry.offset, entry.size, &format!("WEM {id}"))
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
    if let Some(lang) = language.filter(|l| !l.is_empty()) {
        let explicit = base.join(lang);
        if explicit.is_dir() {
            return Some(explicit);
        }
    }
    let preferred = base.join(PREFERRED_LANGUAGE);
    if preferred.is_dir() {
        return Some(preferred);
    }
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(base).ok()?.flatten().map(|e| e.path()).filter(|p| p.is_dir() && !pck_files(p).is_empty()).collect();
    dirs.sort();
    dirs.into_iter().next()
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
    fn the_localized_package_wins() {
        let dir = std::env::temp_dir().join(format!("blam-audio-pck-order-{}", std::process::id()));
        let lang = dir.join("english(us)");
        let _ = std::fs::create_dir_all(&lang);
        // Both packages hold bank 7.
        write_pck(&dir.join("sfxbank.pck"), 7, b"shared!!");
        write_pck(&lang.join("soundbank.pck"), 7, b"local!!!");
        let packages = WwisePackages::open(&dir, None).expect("opens");
        assert_eq!(packages.bank_package(7), Some(lang.join("soundbank.pck").as_path()));
        assert!(packages.describe_opened().starts_with("english(us)"), "{}", packages.describe_opened());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A one-bank AKPK: header, an empty language table, one bank entry
    /// (block size 1) and its bytes.
    fn write_pck(path: &Path, id: u32, body: &[u8]) {
        let mut b = Vec::new();
        let languages = 4u32; // count 0
        let banks = 4u32 + 20;
        let streams = 4u32;
        let header = 4 * 4 + languages + banks + streams + 4; // version..externals + sections
        b.extend_from_slice(b"AKPK");
        b.extend_from_slice(&header.to_le_bytes());
        for v in [1u32, languages, banks, streams, 0] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&0u32.to_le_bytes());
        let start = 8 + header;
        b.extend_from_slice(&1u32.to_le_bytes());
        for v in [id, 1, body.len() as u32, start, 0] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&0u32.to_le_bytes());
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
        let packages = WwisePackages::open(&dir, None).expect("opens");
        assert!(packages.has_external(3_999_326_682));
        assert_eq!(packages.read_external(3_999_326_682).expect("reads"), b"RIFFvoice");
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
        let Err((reason, detail)) = WwisePackages::open(Path::new("/nonexistent/blam-audio-test/sound/pc"), None) else { panic!("opened") };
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
        let packages = WwisePackages::open_listed(&dir, None, Some(&rows), None).expect("opens");
        assert_eq!(packages.opened, vec![dir.join("sfxbank.pck"), lang.join("soundbank.pck"), dir.join("soundstream.pck")]);
        assert!(packages.has_bank(7) && packages.has_bank(8) && packages.has_bank(9));
        assert!(!packages.has_bank(10), "a package the globals do not list is not mounted");
        assert!(packages.skipped.iter().any(|s| s.contains("sfxbank_dlc.pck")), "{:?}", packages.skipped);
        assert!(packages.notes.is_empty());
        // No rows: the folder fallback, said in a note.
        let fallback = WwisePackages::open_listed(&dir, None, None, Some("test".to_owned())).expect("opens");
        assert!(fallback.has_bank(10));
        assert!(fallback.notes.iter().any(|n| n.starts_with("test")));
        // The kit-less folder has no globals: `open` falls back too.
        assert!(WwisePackages::open(&dir, None).expect("opens").has_bank(10));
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
        let packages = WwisePackages::open_listed(&dir, None, None, None).expect("opens");
        let Err((reason, _)) = packages.read_bank(7) else { panic!("parsed") };
        assert_eq!(reason, SilenceReason::LoadRejected);
        // Cut the package inside the bank's bytes.
        let bytes = std::fs::read(&path).expect("read");
        std::fs::write(&path, &bytes[..bytes.len() - 4]).expect("truncate");
        let Err((reason, detail)) = packages.read_bank(7) else { panic!("read") };
        assert_eq!(reason, SilenceReason::ShortRead, "{detail}");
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

    /// The kits' globals list their packages (H4: shared, localized and
    /// DLC rows; H2AMP: localized first), read by field and option name.
    #[test]
    #[ignore = "needs the Halo 4 and H2AMP kits; set BLAM_TEST_H4EK and BLAM_TEST_H2AEK"]
    fn the_kits_globals_list_their_streaming_packs() {
        if let Some(tags) = blam_tags::test_kits::kit_tags("BLAM_TEST_H4EK") {
            let rows = streaming_packs(&tags).expect("H4 globals");
            let names: Vec<&str> = rows.iter().map(|r| r.file.as_str()).collect();
            for name in ["sfxstream.pck", "sfxbank.pck", "soundstream.pck", "soundbank.pck"] {
                assert!(names.iter().any(|n| n.eq_ignore_ascii_case(name)), "{name} in {names:?}");
            }
            assert!(rows.iter().any(|r| r.file.eq_ignore_ascii_case("soundbank.pck") && r.language_pack), "{rows:?}");
            assert!(rows.iter().any(|r| r.file.eq_ignore_ascii_case("sfxbank.pck") && !r.language_pack), "{rows:?}");
        }
        if let Some(tags) = blam_tags::test_kits::kit_tags("BLAM_TEST_H2AEK") {
            let rows = streaming_packs(&tags).expect("H2AMP globals");
            assert_eq!(rows.first().map(|r| (r.file.to_ascii_lowercase(), r.language_pack)), Some(("soundstream.pck".to_owned(), true)), "{rows:?}");
            assert_eq!(rows.len(), 4, "{rows:?}");
        }
    }
}
