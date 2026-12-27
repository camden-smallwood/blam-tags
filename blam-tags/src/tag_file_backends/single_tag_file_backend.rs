//! A loose tags folder (and a single tag file) as a store of tags: the tools'
//! `single_tag_file_backend.cpp` (reach-tool_faux), one file per tag, named
//! by its path under the tags folder and its group's extension.
//!
//! Reads parse a file in whichever form it is: an MCC self-describing tag, a
//! classic (Halo CE / Halo 2) tag against its group's layout in the game's
//! definitions, or an extracted Halo 5 tag against the Halo 5 definitions.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
#[cfg(feature = "halo5")]
use walkdir::WalkDir;

use crate::game::GameId;
use crate::tag_files::old_names::OldNames;
use crate::tag_files::single_tag_file::TagFileKind;
use crate::tag_files::tag_files_dx9::{ClassicEngine, ClassicHeader, read_classic_tag_file_input, skim_classic_bitmap};
use crate::tag_files::tag_files_sync::TagFileStamp;
use crate::tag_files::tag_key::TagVersion;
use crate::tag_files::tag_payload::TagFileInput;
use crate::tag_files::tag_skim::{SkimmedFile, TagSkim};
use crate::text::{MetaError, TagNameIndex};
use crate::{TagFile, TagFileHeader, TagLayout, format_group_tag};

/// The folder under a definitions root holding the Halo 5 definitions.
pub use crate::text::HALO5_DEFINITIONS;

#[cfg(test)]
thread_local! {
    /// How many times [`game_group_names`] parsed a `_meta.json` on this
    /// thread (tests).
    static META_PARSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// `game`'s group names from `definitions_root/<game>/_meta.json`, each
/// game's parsed once and kept, served again while its `_meta.json` keeps its
/// size and modification time (TAG-LOAD W2). Level loads asked for it once per
/// object definition, each a read and JSON parse of the file (Halo 2's
/// 03a_oldmombasa: 214 parses). A failure is not kept: the next ask reads the
/// file again.
pub fn game_group_names(definitions_root: &Path, game: GameId) -> Result<TagNameIndex> {
    type Kept = std::collections::HashMap<(PathBuf, GameId), (Option<(u64, std::time::SystemTime)>, TagNameIndex)>;
    static KEPT: std::sync::OnceLock<std::sync::Mutex<Kept>> = std::sync::OnceLock::new();
    let meta = definitions_root.join(game.as_str()).join("_meta.json");
    let stamp = std::fs::metadata(&meta).ok().and_then(|m| Some((m.len(), m.modified().ok()?)));
    let key = (definitions_root.to_path_buf(), game);
    let kept = KEPT.get_or_init(Default::default);
    if let Some(stamp) = stamp
        && let Some((was, index)) = kept.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&key)
        && *was == Some(stamp)
    {
        return Ok(index.clone());
    }
    #[cfg(test)]
    META_PARSES.set(META_PARSES.get() + 1);
    let index = TagNameIndex::load_game_folder(definitions_root, game.as_str()).map_err(meta_error)?;
    if stamp.is_some() {
        kept.lock().unwrap_or_else(std::sync::PoisonError::into_inner).insert(key, (stamp, index.clone()));
    }
    Ok(index)
}

/// A [`MetaError`] with the file named in the message and the cause as its
/// source, so `{:#}` reads `failed to read <path>: <io error>` once rather
/// than repeating the cause the error's own `Display` already carries.
fn meta_error(error: MetaError) -> anyhow::Error {
    match error {
        MetaError::Read { path, error } => {
            anyhow::Error::new(error).context(format!("failed to read {}", path.display()))
        }
        MetaError::Parse { path, error } => {
            anyhow::Error::new(error).context(format!("failed to parse {}", path.display()))
        }
        MetaError::MissingTagIndex { path: Some(path) } => {
            anyhow::anyhow!("missing tag_index").context(format!("{} missing tag_index", path.display()))
        }
        MetaError::MissingTagIndex { path: None } => anyhow::anyhow!("missing tag_index"),
    }
}

/// The Halo 5 group names under `definitions_root`, read once per root and
/// kept for the process; `None` when they cannot be read.
pub fn halo5_group_names(definitions_root: &Path) -> Option<&'static TagNameIndex> {
    type Kept = std::collections::HashMap<PathBuf, Option<&'static TagNameIndex>>;
    static KEPT: std::sync::OnceLock<std::sync::Mutex<Kept>> = std::sync::OnceLock::new();
    let mut kept = KEPT.get_or_init(Default::default).lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    *kept.entry(definitions_root.to_path_buf()).or_insert_with(|| {
        TagNameIndex::load_game_folder(definitions_root, HALO5_DEFINITIONS)
            .ok()
            .map(|names| &*Box::leak(Box::new(names)))
    })
}

/// What a read says when the definitions folder itself is missing.
pub fn definitions_missing_message(path: &Path) -> String {
    format!(
        "Could not find definitions folder. Expected it at {} — ensure the definitions submodule is initialised with 'git submodule update --init'.",
        path.display()
    )
}

/// The layout file for a classic tag of `group_tag`, named by the game's own
/// `_meta.json`. The cross-game group table names the newest game's group: for
/// Halo CE's `mode` it says `render_model`, a file Halo CE does not have (its
/// layout is `model.json`).
pub fn classic_layout_path(definitions_root: &Path, game: GameId, group_tag: u32) -> Result<PathBuf> {
    let names = game_group_names(definitions_root, game)?;
    let group_name = names.name_for(group_tag).with_context(|| {
        format!(
            "{} has no group {}",
            game.as_str(),
            format_group_tag(group_tag)
        )
    })?;
    Ok(definitions_root
        .join(game.as_str())
        .join(format!("{group_name}.json")))
}

/// Read a tag at `path` for preview/decoding (e.g. a referenced bitmap), handling
/// classic Halo CE / Halo 2 tags that need a JSON layout + `read_classic_tag_file`
/// rather than the plain `TagFile::read`. `group_tag` selects the classic layout;
/// a Halo 5 tag reads with the definitions under `halo5_definitions_root`.
pub fn read_tag_at_path(
    path: &Path,
    game: Option<GameId>,
    definitions_root: Option<&Path>,
    group_tag: u32,
    halo5_definitions_root: &Path,
) -> Result<TagFile> {
    #[cfg(feature = "test-kits")]
    let bytes = read_observed_file(path, Some(group_tag))?;
    #[cfg(not(feature = "test-kits"))]
    let bytes = std::fs::read(path)?;
    #[cfg(feature = "test-kits")]
    super::read_stats::whole(bytes.len());
    read_tag_from_vec(bytes, game, definitions_root, group_tag, halo5_definitions_root)
}

/// Re-parse in-memory tag bytes, honoring classic (Halo CE / Halo 2) format.
///
/// Classic tags serialize with reversed signatures (`!MLB`/`BMAL`, no `BLAM`
/// at 0x3C) and are not self-describing, so `TagFile::read_from_bytes` fails on
/// them — the JSON layout for `group_tag` must be supplied out of band.
pub fn read_tag_from_bytes(
    bytes: &[u8],
    game: Option<GameId>,
    definitions_root: Option<&Path>,
    group_tag: u32,
    halo5_definitions_root: &Path,
) -> Result<TagFile> {
    read_tag_from_vec(bytes.to_vec(), game, definitions_root, group_tag, halo5_definitions_root)
}

/// [`read_tag_from_bytes`] for bytes the caller gives away: the tag's large
/// payloads stay in them instead of being copied out.
pub fn read_tag_from_vec(
    bytes: Vec<u8>,
    game: Option<GameId>,
    definitions_root: Option<&Path>,
    group_tag: u32,
    halo5_definitions_root: &Path,
) -> Result<TagFile> {
    read_tag_from_input(bytes.into(), game, definitions_root, group_tag, halo5_definitions_root)
}

/// [`read_tag_from_bytes`] without copying a caller's shared input buffer.
pub fn read_tag_from_shared(
    bytes: Arc<Vec<u8>>,
    game: Option<GameId>,
    definitions_root: Option<&Path>,
    group_tag: u32,
    halo5_definitions_root: &Path,
) -> Result<TagFile> {
    read_tag_from_input(bytes.into(), game, definitions_root, group_tag, halo5_definitions_root)
}

fn read_tag_from_input(
    bytes: TagFileInput,
    game: Option<GameId>,
    definitions_root: Option<&Path>,
    group_tag: u32,
    halo5_definitions_root: &Path,
) -> Result<TagFile> {
    let tag = read_tag_input(bytes, group_tag, halo5_definitions_root, || {
        let game = game.context("classic tag requires a detected game profile")?;
        let definitions_root =
            definitions_root.context("classic tag requires a definitions root")?;
        classic_layout_path(definitions_root, game, group_tag)
    })?;
    Ok(with_old_names(tag, game, definitions_root))
}

/// `tag`, finding a field its file stores under a name the game has since
/// changed when it is asked for today's ([`old_names`]).
fn with_old_names(mut tag: TagFile, game: Option<GameId>, definitions_root: Option<&Path>) -> TagFile {
    if let Some(names) = old_names(game, definitions_root) {
        tag.use_old_names(&names);
    }
    tag
}

/// The names the fields of `game`'s tags used to have, as its definitions say.
/// Without a game or its definitions, only the names in a file are known.
fn old_names(game: Option<GameId>, definitions_root: Option<&Path>) -> Option<Arc<OldNames>> {
    Some(OldNames::for_definitions(definitions_root?, game?))
}

/// Read tag bytes in whichever form they are: Halo 5 against the layouts
/// under `halo5_definitions_root`, classic (Halo CE / Halo 2) against the
/// layout file `classic_layout` finds, which only a classic tag asks for, and
/// otherwise as a self-describing tag.
pub fn read_tag_bytes(
    bytes: Vec<u8>,
    group_tag: u32,
    halo5_definitions_root: &Path,
    classic_layout: impl FnOnce() -> Result<PathBuf>,
) -> Result<TagFile> {
    read_tag_input(bytes.into(), group_tag, halo5_definitions_root, classic_layout)
}

fn read_tag_input(
    bytes: TagFileInput,
    group_tag: u32,
    halo5_definitions_root: &Path,
    classic_layout: impl FnOnce() -> Result<PathBuf>,
) -> Result<TagFile> {
    #[cfg(feature = "halo5")]
    if crate::tag_files::single_tag_file_halo5::looks_like_halo5(bytes.as_ref()) {
        return read_halo5_input_with_layout(bytes, group_tag, halo5_definitions_root);
    }
    #[cfg(not(feature = "halo5"))]
    let _ = (group_tag, halo5_definitions_root);
    if ClassicHeader::parse(bytes.as_ref()).is_some() {
        let def_path = classic_layout()?;
        // Shared, not copied: a classic tag writes no `blay`, so its layout's
        // guid is never written and every tag of the group can read
        // through the one cached build.
        let (layout, _) = TagLayout::from_json_shared(&def_path)
            .with_context(|| format!("failed to load classic layout {}", def_path.display()))?;
        return read_classic_tag_file_input(bytes, layout)
            .map_err(|error| anyhow::anyhow!("failed to decode classic tag: {error}"));
    }
    TagFile::read_from_input(bytes).map_err(Into::into)
}

/// A loose tag file's bytes parsed as a tags folder of `game` reads them: a
/// classic tag with its group's layout from `definitions_root/<game>/`
/// (`group_name` names the layout file), a Halo 5 tag with the Halo 5
/// definitions under `definitions_root`.
pub fn parse_loose_tag(
    bytes: &[u8],
    group_tag: u32,
    group_name: Option<&str>,
    game: Option<GameId>,
    definitions_root: &Path,
) -> Result<TagFile> {
    parse_loose_tag_vec(bytes.to_vec(), group_tag, group_name, game, definitions_root)
}

/// [`parse_loose_tag`] for bytes the caller gives away: the tag's large
/// payloads stay in them instead of being copied out.
pub fn parse_loose_tag_vec(
    bytes: Vec<u8>,
    group_tag: u32,
    group_name: Option<&str>,
    game: Option<GameId>,
    definitions_root: &Path,
) -> Result<TagFile> {
    // The layout file is looked for only when reading failed (TAG-LOAD W2):
    // a `stat` per classic tag read was 1.2 % of a Halo 2 level load, and a
    // missing definition still gets its own message.
    let mut layout = None;
    let read = read_tag_bytes(bytes, group_tag, definitions_root, || {
        let game = game.context(
            "classic Halo CE / Halo 2 tags require a detected game profile to locate definitions",
        )?;
        let group_name = group_name.with_context(|| {
            format!(
                "no group definition for {} in definitions/{game}/",
                format_group_tag(group_tag)
            )
        })?;
        let def_path = definitions_root
            .join(game.as_str())
            .join(format!("{group_name}.json"));
        layout = Some(def_path.clone());
        Ok(def_path)
    });
    match (read, layout) {
        (Err(_), Some(def_path)) if !def_path.is_file() => {
            if !definitions_root.is_dir() {
                anyhow::bail!("{}", definitions_missing_message(definitions_root));
            }
            anyhow::bail!(
                "no group definition for {} at {}",
                format_group_tag(group_tag),
                def_path.display()
            );
        }
        (read, _) => read.map(|tag| with_old_names(tag, game, Some(definitions_root))),
    }
}

/// Like classic tags, extracted Halo 5 tags use external JSON definitions. No
/// game is detected for them, so these are always the Halo 5 ones under
/// `definitions_root`.
#[cfg(feature = "halo5")]
pub fn read_halo5_with_layout(bytes: Vec<u8>, group_tag: u32, definitions_root: &Path) -> Result<TagFile> {
    read_halo5_input_with_layout(bytes.into(), group_tag, definitions_root)
}

#[cfg(feature = "halo5")]
fn read_halo5_input_with_layout(bytes: TagFileInput, group_tag: u32, definitions_root: &Path) -> Result<TagFile> {
    let names = halo5_group_names(definitions_root).context("missing Halo 5 definitions")?;
    let name = names
        .name_for(group_tag)
        .context("missing Halo 5 group definition")?;
    let path = definitions_root
        .join(HALO5_DEFINITIONS)
        .join(format!("{name}.json"));
    // Shared, not copied: a Halo 5 tag patches its native file and writes
    // no `blay`.
    let (layout, meta) = TagLayout::from_json_shared(path)?;
    crate::tag_files::single_tag_file_halo5::read_halo5_tag_file_input(bytes, layout, meta.tag)
}

/// The loose tag file at `path` without its big payloads, read as
/// [`parse_loose_tag_vec`] reads a whole one.
///
/// Self-describing tags and supported CE/H2 bitmap layouts can be read around
/// large payloads. Other classic tags are read whole before discarding their
/// payloads. Extracted Halo 5 tags are kept whole.
pub fn skim_loose_tag(
    path: &Path,
    group_tag: u32,
    group_name: Option<&str>,
    game: Option<GameId>,
    definitions_root: &Path,
) -> Result<SkimmedFile> {
    // Probe and parse the same open file. A replacement between two opens
    // could otherwise choose the parser from a different version.
    let file = File::open(path)?;
    let mut header = [0u8; 64];
    let mut bytes = Vec::new();
    let len = file.metadata()?.len();
    #[cfg(feature = "test-kits")]
    let mut file = super::read_stats::ObservedFile::new(file, path, Some(group_tag));
    #[cfg(not(feature = "test-kits"))]
    let mut file = file;
    if len >= 64 {
        file.read_exact(&mut header)?;
        if matches!(TagFileHeader::kind_of(&header), Some(TagFileKind::Mcc { .. })) {
            // The stream reader seeks to the end for length, then to zero.
            let mut skimmed = skim_open_file(file)?;
            if let Some(names) = old_names(game, Some(definitions_root)) {
                skimmed.use_old_names(&names);
            }
            return Ok(skimmed);
        }
        #[cfg(feature = "halo5")]
        let classic_candidate = !crate::tag_files::single_tag_file_halo5::looks_like_halo5(&header);
        #[cfg(not(feature = "halo5"))]
        let classic_candidate = true;
        if classic_candidate
            && len > TagSkim::PAYLOAD as u64
            && group_tag == u32::from_be_bytes(*b"bitm")
            && group_name == Some("bitmap")
            && let Some((classic, engine)) = ClassicHeader::parse(&header)
            && classic.group_tag == *b"bitm"
            && classic.version == 7
            && let Some(game_id) = game
            && matches!((game_id, engine),
                (GameId::HaloCe, ClassicEngine::HaloCe) | (GameId::Halo2, ClassicEngine::Halo2V4))
            && let Ok((layout, meta)) = TagLayout::from_json_shared(
                definitions_root.join(game_id.as_str()).join("bitmap.json"),
            )
            && meta.tag == group_tag
            && meta.version == u32::from(classic.version)
        {
            // Count reads and seeks of the attempt, even if it needs the
            // whole-file fallback. The initial probe is shared with that path.
            #[cfg(feature = "test-kits")]
            let input = super::read_stats::Skim::new(&mut file);
            #[cfg(not(feature = "test-kits"))]
            let input = &mut file;
            if let Ok(Some(mut skimmed)) = skim_classic_bitmap(input, &header, len, layout) {
                if let Some(names) = old_names(game, Some(definitions_root)) {
                    skimmed.use_old_names(&names);
                }
                return Ok(skimmed);
            }
            file.seek(SeekFrom::Start(header.len() as u64))?;
        }
        bytes.try_reserve_exact(usize::try_from(len)?)?;
        bytes.extend_from_slice(&header);
    }
    file.read_to_end(&mut bytes)?;
    #[cfg(feature = "test-kits")]
    super::read_stats::whole(bytes.len());
    let tag = parse_loose_tag_vec(bytes, group_tag, group_name, game, definitions_root)?;
    Ok(if tag.classic_engine().is_some() {
        SkimmedFile::without_payloads(tag)
    } else {
        SkimmedFile::whole(Arc::new(tag))
    })
}

/// The self-describing tag file at `path` without its big payloads.
pub fn skim_tag_file(path: &Path) -> Result<SkimmedFile> {
    skim_file_at_path(path, #[cfg(feature = "test-kits")] None)
}

pub(super) fn skim_file_at_path(path: &Path, #[cfg(feature = "test-kits")] group_tag: Option<u32>) -> Result<SkimmedFile> {
    let file = File::open(path)?;
    #[cfg(feature = "test-kits")]
    let file = super::read_stats::ObservedFile::new(file, path, group_tag);
    skim_open_file(file)
}

fn skim_open_file(file: impl Read + Seek) -> Result<SkimmedFile> {
    #[cfg(feature = "test-kits")]
    let file = super::read_stats::Skim::new(file);
    Ok(SkimmedFile::read(file)?)
}

/// The bytes `range` of the file at `path`, which is closed again before this
/// returns: the kit's tools write to the same files. A range that is not within
/// the file is an error.
pub fn read_file_range(path: &Path, range: Range<u64>) -> std::io::Result<Vec<u8>> {
    read_range_at_path(path, range, #[cfg(feature = "test-kits")] None)
}

pub(super) fn read_range_at_path(
    path: &Path, range: Range<u64>, #[cfg(feature = "test-kits")] group_tag: Option<u32>,
) -> std::io::Result<Vec<u8>> {
    let file = File::open(path)?;
    let size = file.metadata()?.len();
    // Checked before anything is reserved: a file somebody cut short must not
    // cost the memory the old one took.
    let len = range.end.checked_sub(range.start).filter(|_| range.end <= size);
    let len = len.and_then(|len| usize::try_from(len).ok()).ok_or(std::io::ErrorKind::UnexpectedEof)?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(len).map_err(std::io::Error::other)?;
    bytes.resize(len, 0u8);
    #[cfg(feature = "test-kits")]
    let mut file = super::read_stats::ObservedFile::new(file, path, group_tag);
    #[cfg(not(feature = "test-kits"))]
    let mut file = file;
    file.seek(SeekFrom::Start(range.start))?;
    file.read_exact(&mut bytes)?;
    #[cfg(feature = "test-kits")]
    super::read_stats::range(bytes.len());
    Ok(bytes)
}

#[cfg(feature = "test-kits")]
pub(super) fn read_observed_file(path: &Path, group_tag: Option<u32>) -> std::io::Result<Vec<u8>> {
    let mut file = super::read_stats::ObservedFile::new(File::open(path)?, path, group_tag);
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    Ok(bytes)
}

/// Whether `error` says that a file is not there, and not that the disk could
/// not say. A tag reference can hold anything: a name no file can have, or a
/// file where the path wants a folder, is a missing tag too.
pub fn is_absent(error: &std::io::Error) -> bool {
    use std::io::ErrorKind;
    matches!(error.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory | ErrorKind::InvalidFilename)
}

/// The version of the tag in the file at `path`, by the file's size and time:
/// it is not opened. A disk that does not answer gives the empty stamp, which
/// is the same as no other version, so nothing read before is taken for it.
pub fn tag_file_version(path: &Path) -> TagVersion {
    match TagFileStamp::of_file(path) {
        Ok(stamp) => TagVersion::File(stamp),
        // Invalid input is a path with a NUL in it, which no disk is asked for.
        Err(error) if is_absent(&error) || error.kind() == std::io::ErrorKind::InvalidInput => TagVersion::Missing,
        Err(_) => TagVersion::File(TagFileStamp::unknown()),
    }
}

/// The version of the tag `name` of `extension` under `tags`: of the file
/// [`find_tag_file`] finds.
pub fn loose_tag_version(tags: &Path, name: &str, extension: &str) -> TagVersion {
    let spelled = tag_file_version(&crate::paths::resolve_tag_path(tags, name, extension));
    if !matches!(spelled, TagVersion::Missing) {
        return spelled;
    }
    find_tag_file(tags, name, extension).map_or(TagVersion::Missing, |file| tag_file_version(&file))
}

/// A self-describing tag file at `path`, or an extracted Halo 5 one (read
/// with the definitions under `halo5_definitions_root`). A classic tag is
/// refused: which game it is for, and so its layout, is unknown.
pub fn read_non_classic_tag(path: &Path, halo5_definitions_root: &Path) -> Result<TagFile> {
    #[cfg(feature = "test-kits")]
    let bytes = read_observed_file(path, None)?;
    #[cfg(not(feature = "test-kits"))]
    let bytes = std::fs::read(path)?;
    parse_non_classic_tag(path, bytes, halo5_definitions_root)
}

/// Consume the same allocation a host has already read and stamped.
pub fn parse_non_classic_tag(path: &Path, bytes: Vec<u8>, halo5_definitions_root: &Path) -> Result<TagFile> {
    let header = &bytes[..bytes.len().min(64)];
    #[cfg(feature = "halo5")]
    if crate::tag_files::single_tag_file_halo5::looks_like_halo5(header) {
        let group = halo5_group_for_path(path, halo5_definitions_root)
            .context("Halo 5 tags are identified by their group extension")?;
        return read_halo5_with_layout(bytes, group, halo5_definitions_root);
    }
    #[cfg(not(feature = "halo5"))]
    let _ = (path, halo5_definitions_root);
    if header.len() == 64 && ClassicHeader::parse(header).is_some() {
        anyhow::bail!(
            "classic Halo CE / Halo 2 tags require opening an editing-kit tags folder so the game profile can be detected"
        );
    }
    TagFile::read_from_vec(bytes).map_err(Into::into)
}

/// Validates a selected `blob_index.dat` and returns its cache directory.
pub fn normalize_blob_index_path(path: &Path) -> Result<PathBuf> {
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or_default();
    if !file_name.eq_ignore_ascii_case("blob_index.dat") {
        anyhow::bail!("expected blob_index.dat, got {}", path.display());
    }
    path.parent()
        .map(Path::to_path_buf)
        .with_context(|| format!("{} has no parent directory", path.display()))
}

/// `path` spelled on `root` as the source holds it, or `None` when it is not
/// under `root`.
///
/// A loose entry's key is `file:` plus its path, and the folder scan builds
/// those paths by joining names onto the root it was given. Canonicalizing is
/// the right way to decide whether a path is inside the root, but not a way to
/// spell it: on Windows it adds `\\?\`, on macOS it resolves `/var` to
/// `/private/var`, and an entry built from that form gets a key the scan never
/// produces, so the same tag is listed twice under two keys.
pub fn path_on_root(root: &Path, path: &Path) -> std::io::Result<Option<PathBuf>> {
    let canonical_root = std::fs::canonicalize(root)?;
    let canonical = std::fs::canonicalize(path)?;
    Ok(canonical
        .strip_prefix(&canonical_root)
        .ok()
        .map(|relative| root.join(relative)))
}

/// `path` under `root` spelled as the folder scan spells it: the root as
/// given, then each name below it as its directory lists it, joined with the
/// platform's separator. A path outside `root` comes back as it is.
///
/// A caller's path may have been joined from a tag reference, which names
/// folders in whatever case the tag was written with. Windows and macOS find
/// the file either way, so the tag opens, but the scan lists the name the
/// directory holds, and a key built from the reference's spelling is one the
/// scan never produces: the next index refresh dropped the tab's entry and it
/// read "This tag is no longer in the source". A name no listing holds is
/// kept as given.
pub fn path_spelled_on_disk(root: &Path, path: &Path) -> PathBuf {
    let Ok(relative) = path.strip_prefix(root) else {
        return path.to_path_buf();
    };
    let mut spelled = root.to_path_buf();
    for component in relative.components() {
        let name = component.as_os_str();
        let listed = match component {
            std::path::Component::Normal(_) => listed_name(&spelled, name),
            _ => None,
        };
        spelled.push(listed.as_deref().unwrap_or(name));
    }
    spelled
}

/// The name `folder` lists for `name`: the exact entry, or a unique match
/// ignoring ASCII letter case.
fn listed_name(folder: &Path, name: &std::ffi::OsStr) -> Option<std::ffi::OsString> {
    let wanted = name.to_string_lossy();
    let mut folded = None;
    let mut ambiguous = false;
    for item in std::fs::read_dir(folder).ok()?.flatten() {
        let listed = item.file_name();
        if listed == name {
            return Some(listed);
        }
        if listed.to_string_lossy().eq_ignore_ascii_case(&wanted) {
            ambiguous |= folded.replace(listed).is_some();
        }
    }
    if ambiguous { None } else { folded }
}

/// The group a file's header names, or `None` when it is not a tag. Reads
/// the first 64 bytes only ([`TagFileHeader::kind_of`]); a Halo 5 tag's
/// group is its extension in the Halo 5 definitions under
/// `halo5_definitions_root`.
pub fn probe_tag_group(path: &Path, halo5_definitions_root: &Path) -> Result<Option<u32>> {
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();
    if len < 64 {
        return Ok(None);
    }

    let mut header = [0u8; 64];
    file.seek(SeekFrom::Start(0))?;
    file.read_exact(&mut header)?;
    #[cfg(not(feature = "halo5"))]
    let _ = halo5_definitions_root;
    Ok(match TagFileHeader::kind_of(&header) {
        #[cfg(feature = "halo5")]
        Some(TagFileKind::Halo5) => halo5_group_for_path(path, halo5_definitions_root),
        Some(TagFileKind::Classic { group_tag, .. } | TagFileKind::Mcc { group_tag, .. }) => Some(group_tag),
        None => None,
    })
}

/// A Halo 5 tag's group comes from its extension, and the shared index can't be
/// asked: `.particle_model` is Halo 2's `PRTM` there, not Halo 5's `pmdf`.
pub fn halo5_group_for_path(path: &Path, definitions_root: &Path) -> Option<u32> {
    let extension = path.extension()?.to_str()?;
    halo5_group_names(definitions_root)?.group_tag_for(extension)
}

/// Files a folder with no tags near the top is searched through before giving up.
const HALO5_FOLDER_PROBE_LIMIT: usize = 4096;

/// Whether a folder's first tag is a Halo 5 tag. Nothing else identifies these
/// folders: they have no editing kit to detect.
pub fn folder_holds_halo5_tags(root: &Path, definitions_root: &Path) -> bool {
    #[cfg(not(feature = "halo5"))]
    {
        let _ = (root, definitions_root, HALO5_FOLDER_PROBE_LIMIT);
        false
    }
    #[cfg(feature = "halo5")]
    WalkDir::new(root)
        .follow_links(false)
        .into_iter()
        .flatten()
        .filter(|item| item.file_type().is_file())
        .take(HALO5_FOLDER_PROBE_LIMIT)
        .find_map(|item| {
            probe_tag_group(item.path(), definitions_root).ok().flatten()?;
            let mut header = [0u8; 8];
            File::open(item.path()).ok()?.read_exact(&mut header).ok()?;
            Some(crate::tag_files::single_tag_file_halo5::looks_like_halo5(&header))
        })
        .unwrap_or(false)
}

/// The file of the tag `name` (a `\`-separated tag path) of `extension` (empty
/// for a file without one) under `tags`: the path the name spells, or, where that file is not there, the one
/// whose folders and name match it in any letter case. Tag paths ignore case,
/// and a kit's folders are not always spelled as the references spell them;
/// Windows and macOS find either spelling, other hosts need the search.
pub fn find_tag_file(tags: &Path, name: &str, extension: &str) -> Option<PathBuf> {
    let file = crate::paths::resolve_tag_path(tags, name, extension);
    if file.exists() {
        return Some(file);
    }
    let mut at = tags.to_path_buf();
    let (folders, leaf) = name.rsplit_once('\\').unwrap_or(("", name));
    for folder in folders.split('\\').filter(|folder| !folder.is_empty()) {
        let name = listed_name(&at, folder.as_ref())?;
        at.push(name);
    }
    let filename = crate::paths::resolve_tag_path(Path::new(""), leaf, extension);
    let name = listed_name(&at, filename.as_os_str())?;
    at.push(name);
    Some(at)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bitmap_store(root: &Path, game: GameId) -> crate::TagStore {
        use crate::{OpenTags, TagInstances, TagInstancesPolicy, TagStore};
        TagStore::new(
            Arc::new(crate::tag_file_backends::TagSource::LooseFolder {
                root: root.to_owned(),
                game: Some(game),
                definitions_root: crate::test_kits::definitions_root(),
            }),
            TagInstances::new(TagInstancesPolicy { kept_bytes: 0 }),
            OpenTags::default(),
        )
    }

    /// Let a test fail at the read that starts or crosses into the omitted
    /// bytes, even if the decoder would discard them and return a valid skim.
    struct OutsideGap<R> {
        input: R,
        gap: Range<u64>,
    }

    impl<R: Read + Seek> Read for OutsideGap<R> {
        fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
            let start = self.input.stream_position()?;
            assert!(start >= self.gap.end || start + out.len() as u64 <= self.gap.start);
            self.input.read(out)
        }
    }

    impl<R: Seek> Seek for OutsideGap<R> {
        fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
            self.input.seek(pos)
        }
    }

    #[test]
    fn classic_bitmap_skims_seek_over_only_large_data_at_true_file_offsets() {
        use crate::{TagFieldData, TagFileName};
        let dir = crate::test_kits::TempDir::new("classic-bitmap-skim");
        let name = TagFileName::new(u32::from_be_bytes(*b"bitm"), "bitmap", "sample");
        let large = TagSkim::PAYLOAD + 1;
        // Keep the smaller blob shared, to exercise file offsets for both
        // the skipped field and a retained field after the gap.
        let medium = TagSkim::PAYLOAD / 2;
        for (game, engine, mut row_end, plate, pixels, short_root) in [
            (GameId::HaloCe, ClassicEngine::HaloCe, 172, large, large + 6, false),
            (GameId::Halo2, ClassicEngine::Halo2V4, 192, large, medium, false),
            (GameId::Halo2, ClassicEngine::Halo2V4, 192, medium, large, true),
        ] {
            let definition = crate::test_kits::definition(&format!("{}/bitmap.json", game.as_str()));
            let mut tag = TagFile::new_classic(&definition, engine).unwrap();
            for (field, len, byte) in [("compressed color plate data", plate, 0x11), ("processed pixel data", pixels, 0x45)] {
                tag.root_mut().field_path_mut(field).unwrap().set(TagFieldData::Data(vec![byte; len])).unwrap();
            }
            tag.root_mut().field_path_mut("bitmaps").unwrap().as_block_mut().unwrap().add_element();
            let mut bytes = tag.write_to_bytes().unwrap();
            if short_root {
                // The shorter V4 root ends before the four final char fields.
                bytes[76..80].copy_from_slice(&108u32.to_le_bytes());
                bytes.drain(row_end - 4..row_end);
                row_end -= 4;
            }
            assert_eq!(bytes[row_end], 0x11);
            assert_eq!(bytes[row_end + plate], 0x45);

            let gap_start = if plate > TagSkim::PAYLOAD { row_end } else { row_end + plate };
            let gap_end = if pixels > TagSkim::PAYLOAD { row_end + plate + pixels } else { row_end + plate };
            let mut input = OutsideGap { input: std::io::Cursor::new(bytes.as_slice()), gap: gap_start as u64..gap_end as u64 };
            input.seek(SeekFrom::Start(64)).unwrap();
            let (layout, _) = TagLayout::from_json_shared(&definition).unwrap();
            assert!(skim_classic_bitmap(input, bytes[..64].try_into().unwrap(), bytes.len() as u64, Arc::clone(&layout)).unwrap().is_some());
            if !short_root {
                let whole = read_classic_tag_file_input(bytes.clone().into(), Arc::clone(&layout)).unwrap();
                assert_eq!(whole.write_to_bytes().unwrap(), bytes);
            }
            if engine == ClassicEngine::Halo2V4 {
                let mut legacy: [u8; 64] = bytes[..64].try_into().unwrap();
                legacy[60..64].copy_from_slice(b"BMAL");
                assert!(skim_classic_bitmap(std::io::Cursor::new(&[] as &[u8]), &legacy, bytes.len() as u64, layout)
                    .unwrap().is_none());
            }

            let path = dir.join("sample.bitmap");
            std::fs::write(&path, &bytes).unwrap();
            let store = bitmap_store(&dir, game);
            let skim = store.view().skim(&name).unwrap();
            assert_eq!(skim.root().elements("bitmaps").len(), 1);
            for (field, len, byte) in [("compressed color plate data", plate, 0x11), ("processed pixel data", pixels, 0x45)] {
                let root = skim.root();
                let field = root.field(field).unwrap();
                assert_eq!(field.data_shared().is_none(), len > TagSkim::PAYLOAD);
                let at = field.data_at().unwrap();
                assert_eq!(at.len(), len);
                assert_eq!(&*store.read_data(&at.part(23..27)).unwrap(), &[byte; 4]);
            }

            // A file ending inside the declared data must fail with the same
            // whole-parser diagnostic, rather than silently seeking past EOF.
            bytes.truncate(gap_end - 1);
            std::fs::write(&path, &bytes).unwrap();
            let expected = parse_loose_tag_vec(bytes, name.group_tag, Some("bitmap"), Some(game), &crate::test_kits::definitions_root())
                .expect_err("truncated bitmap errors");
            let actual = skim_loose_tag(&path, name.group_tag, Some("bitmap"), Some(game), &crate::test_kits::definitions_root())
                .err().expect("truncated bitmap skim errors");
            assert_eq!(actual.to_string(), expected.to_string());
        }
    }

    #[test]
    #[ignore = "read-only classic bitmap fixtures; set BLAM_TEST_H2EK or BLAM_TEST_HCEEK"]
    fn classic_kit_lightmap_bitmap_skims_preserve_rows_and_pixel_ranges() {
        use crate::TagFileName;
        for (game, kit, path, rows, blob_bytes, gap) in [
            (GameId::Halo2, "BLAM_TEST_H2EK",
                "scenarios/solo/03a_oldmombasa/03a_oldmombasa_earthcity_1_lightmap_bitmaps",
                541, 85_289_984, 192..85_290_176),
            (GameId::HaloCe, "BLAM_TEST_HCEEK", "levels/b30/b30a", 26, 2_043_904, 172..3_074_377),
        ] {
            let Some(tags) = crate::test_kits::kit_tags(kit) else { continue };
            let mut file = File::open(tags.join(format!("{path}.bitmap"))).unwrap();
            let len = file.metadata().unwrap().len();
            let mut header = [0; 64];
            file.read_exact(&mut header).unwrap();
            let schema = crate::test_kits::definition(&format!("{}/bitmap.json", game.as_str()));
            let (layout, _) = TagLayout::from_json_shared(schema).unwrap();
            assert!(skim_classic_bitmap(OutsideGap { input: file, gap }, &header, len, layout).unwrap().is_some());

            let name = TagFileName::new(u32::from_be_bytes(*b"bitm"), "bitmap", path);
            let store = bitmap_store(&tags, game);
            let skim = store.view().skim(&name).unwrap();
            let root = skim.root();
            assert_eq!(root.elements("bitmaps").len(), rows);
            let at = root.field("processed pixel data").unwrap().data_at().unwrap();
            assert_eq!(at.len(), blob_bytes);
            let spot = at.part(29..105);
            let bytes = store.read_data(&spot).unwrap();
            let whole = store.view().load(&name).unwrap();
            let full = whole.tag.root();
            let field = full.field("processed pixel data").unwrap();
            let pixels = field.data_shared().unwrap();
            assert_eq!(&*bytes, &pixels[29..105]);
        }
    }

    /// TAG-LOAD W2: a game's index is parsed once and served again while
    /// its `_meta.json` is unchanged; a changed file is read again (the
    /// control: the kept index would still name the old group).
    #[test]
    fn a_games_name_index_is_kept_until_its_meta_changes() {
        let root = crate::test_kits::TempDir::new("kept_name_index");
        let folder = root.join(GameId::Halo2.as_str());
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join("_meta.json"), r#"{"tag_index":{"weat":"weather_system"}}"#).unwrap();
        let weat = u32::from_be_bytes(*b"weat");
        let before = META_PARSES.get();
        for _ in 0..3 {
            let index = game_group_names(&root, GameId::Halo2).unwrap();
            assert_eq!(index.name_for(weat), Some("weather_system"));
        }
        assert_eq!(META_PARSES.get() - before, 1, "three asks, one parse");
        // A different size, so the stamp differs however coarse the clock.
        std::fs::write(folder.join("_meta.json"), r#"{"tag_index":{"weat":"weapon_attachment_x"}}"#).unwrap();
        let index = game_group_names(&root, GameId::Halo2).unwrap();
        assert_eq!(index.name_for(weat), Some("weapon_attachment_x"), "a changed _meta.json is read again");
        assert_eq!(META_PARSES.get() - before, 2);
        std::fs::remove_file(folder.join("_meta.json")).unwrap();
        assert!(game_group_names(&root, GameId::Halo2).is_err(), "a missing _meta.json is an error, not the kept index");
    }

    /// A name no file can have is a missing tag, not a disk that does not
    /// answer: the version of such a disk is never the same as itself, and the
    /// tag would be read again at every question.
    #[test]
    fn a_tag_that_cannot_be_there_is_missing() {
        let dir = crate::test_kits::TempDir::new("loose-tag-version");
        std::fs::write(dir.join("Crate.scenery"), b"x").unwrap();
        assert!(matches!(loose_tag_version(&dir, "crate", "scenery"), TagVersion::File(_)));
        let long = "x".repeat(5000);
        for name in ["barrel", "crate.scenery\\below", "cra\0te", long.as_str()] {
            assert!(matches!(loose_tag_version(&dir, name, "scenery"), TagVersion::Missing), "{name:?}");
        }
    }

    #[test]
    fn a_range_past_the_files_end_is_refused() {
        let dir = crate::test_kits::TempDir::new("tag-file-range");
        let path = dir.join("a.bitmap");
        std::fs::write(&path, b"0123456789").unwrap();
        assert_eq!(read_file_range(&path, 2..5).unwrap(), b"234");
        assert_eq!(read_file_range(&path, 10..10).unwrap(), b"");
        for range in [8..11, 0..u64::MAX] {
            assert_eq!(read_file_range(&path, range).unwrap_err().kind(), std::io::ErrorKind::UnexpectedEof);
        }
    }

    #[test]
    fn deferred_payloads_follow_the_version_of_their_header() {
        use crate::tag_file_backends::TagSource;
        use crate::{
            OpenTag, OpenTags, TagFieldData, TagFileName, TagInstances, TagInstancesPolicy,
            TagKey, TagLoadError, TagSkim, TagStore,
        };

        let dir = crate::test_kits::TempDir::new("tag-versioned-payload");
        let source = TagSource::LooseFolder {
            root: dir.to_path_buf(),
            game: Some(GameId::Halo3),
            definitions_root: crate::test_kits::definitions_root(),
        };
        let path = dir.join("Color.bitmap");
        let name = TagFileName::new(u32::from_be_bytes(*b"bitm"), "bitmap", "color");
        let bitmap = |len, pixel| {
            let mut tag = TagFile::new(crate::test_kits::definition("halo3_mcc/bitmap.json")).unwrap();
            tag.root_mut()
                .field_path_mut("processed pixel data")
                .unwrap()
                .set(TagFieldData::Data(vec![pixel; len]))
                .unwrap();
            tag
        };
        let len = TagSkim::PAYLOAD + 1;
        std::fs::write(&path, bitmap(len, 1).write_to_bytes().unwrap()).unwrap();
        let open = OpenTags::default();
        let table = TagInstances::new(TagInstancesPolicy { kept_bytes: 0 });
        let store = TagStore::new(Arc::new(source), table, open.clone());
        let skim = store.view().skim(&name).unwrap();
        let pixels = skim.root().field("processed pixel data").unwrap();
        assert!(pixels.data_shared().is_none(), "the file's big payload was skipped");
        let file = pixels.data_at().unwrap().part(33..37);
        drop(skim);
        assert_eq!(&*store.read_data(&file).unwrap(), &[1; 4]);

        let key = TagKey::of(store.id(), &name);
        open.set(key.clone(), OpenTag {
            tag: Arc::new(bitmap(len, 2)),
            version: TagVersion::Document { id: 1, revision: 1 },
        });
        let draft = store.view().skim(&name).unwrap();
        let pixels = draft.root().field("processed pixel data").unwrap();
        let edit = pixels.data_at().unwrap().part(33..37);
        assert_eq!(&*store.read_data(&edit).unwrap(), &[2; 4]);
        assert!(matches!(store.read_data(&file), Err(TagLoadError::Changed { .. })));
        assert_eq!(&*store.saved_only().read_data(&file).unwrap(), &[1; 4]);

        open.remove(&key);
        std::fs::write(path, bitmap(len + 8, 3).write_to_bytes().unwrap()).unwrap();
        assert!(matches!(store.read_data(&file), Err(TagLoadError::Changed { .. })));
        assert!(matches!(store.read_data(&edit), Err(TagLoadError::Changed { .. })));
    }

    #[test]
    fn a_tag_file_spelled_in_another_case_is_found() {
        let dir = crate::test_kits::TempDir::new("find-tag-file");
        std::fs::create_dir_all(dir.join("Objects/Props")).unwrap();
        std::fs::write(dir.join("Objects/Props/Crate.scenery"), b"x").unwrap();
        let found = find_tag_file(&dir, "objects\\props\\crate", "scenery").expect("found");
        assert!(found.is_file());
        assert!(find_tag_file(&dir, "objects\\props\\barrel", "scenery").is_none());
    }
}
