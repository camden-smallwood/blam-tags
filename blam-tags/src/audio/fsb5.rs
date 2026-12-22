//! FSB5 (FMOD Sound Bank v5) container parser.
//!
//! Reads any MCC Halo 3, ODST or Reach FSB5 bank under `<game>/fmod/pc/`:
//! `sfx.fsb`, the shared non-localized bank of music, foley and SFX, and
//! `<language>.fsb` (`english.fsb`, …), the localized dialogue. Each sound
//! is an FMOD-Vorbis subsound; [`super::banks`] decides which banks are
//! opened. Layout (all little-endian on PC):
//!
//! ```text
//!   [ 60-byte FSB5_HEADER ]
//!   [ headerChunkSizeBytes : packed 64-bit sample headers + metadata ]
//!   [ namesChunkSizeBytes  : u32 offset table + NUL-terminated names ]
//!   [ dataChunkSizeBytes   : concatenated per-subsound sample data ]
//! ```
//!
//! Each sample header is a packed `u64` (FMOD field layout, see the
//! shift/mask constants below) followed by an optional chain of 32-bit
//! metadata chunks. For Vorbis the `VORBISCODECSETUPDATA` chunk carries
//! the CRC32 that selects the shared codebook setup (see
//! [`super::vorbis`]).
//!
//! A bank is hundreds of MB, so we parse only the header + name regions and
//! the `.fsb.info` sidecar up front (for the largest set of one language:
//! 49,405 subsounds, 13.8 MB of sidecar) and read each subsound's compressed
//! bytes lazily.

use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::fs::File;
use std::hash::{Hash, Hasher};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::io::slice::{bytes, u32_at, u64_at};
use crate::io::Endian::Le;

// --- Packed sample-header bitfields (FMOD fmod_codec_fsb5.h) ---------------
const SUBSOUND_LENGTH_SHIFT: u64 = 34; // numSamples (30 bits)
const SUBSOUND_OFFSET_SHIFT: u64 = 7; // data offset / 32 (27 bits)
const SUBSOUND_CHANNELS_SHIFT: u64 = 5; // channel enum (2 bits)
const SUBSOUND_FREQUENCY_SHIFT: u64 = 1; // frequency enum (4 bits)
const SUBSOUND_LENGTH_MASK: u64 = 0x3FFF_FFFF;
const SUBSOUND_OFFSET_MASK: u64 = 0x07FF_FFFF;
const SUBSOUND_CHANNELS_MASK: u64 = 0x3;
const SUBSOUND_FREQUENCY_MASK: u64 = 0xF;
const SUBSOUND_METADATA_MASK: u64 = 0x1;

// --- Packed metadata-chunk bitfields ---------------------------------------
const METADATA_ID_SHIFT: u32 = 25; // chunk type (7 bits)
const METADATA_LENGTH_SHIFT: u32 = 1; // chunk length (24 bits)
const METADATA_ID_MASK: u32 = 0x7F;
const METADATA_LENGTH_MASK: u32 = 0x00FF_FFFF;
const METADATA_NEXT_MASK: u32 = 0x1;

// --- Metadata chunk types we care about (FSB_METADATA enum) ----------------
const META_CHANNELS: u32 = 1; // FSB_METADATA_CHANNELS: u8 channel count
const META_FREQUENCY: u32 = 2;
const META_VORBIS_SETUP: u32 = 11; // FSB_METADATA_VORBISCODECSETUPDATA
// Halo 3's banks store non-standard channel counts (e.g. 4ch music, which
// the 2-bit packed enum can't express) in this u32 chunk. Verified against
// vgmstream: subsounds carrying this chunk decode with exactly its value.
const META_CHANNEL_COUNT_U32: u32 = 14;

const FSB5_HEADER_SIZE: u64 = 60;
const FMOD_SOUND_FORMAT_VORBIS: u32 = 15;

/// One subsound (a single decodable stream) within the bank.
#[derive(Debug, Clone)]
pub struct SubSound {
    /// Original source name from the bank's name table (may be empty).
    pub name: String,
    pub channels: u32,
    pub frequency: u32,
    /// Absolute byte offset of this subsound's compressed data in the file.
    pub data_offset: u64,
    /// Length in bytes of this subsound's compressed data.
    pub data_len: u64,
    /// Total decoded PCM sample frames (per channel).
    pub num_samples: u32,
    /// CRC32 selecting the shared Vorbis codebook setup, if Vorbis.
    pub setup_hash: u32,
}

/// Parsed FSB5 bank directory (headers + names). Sample data stays on disk.
#[derive(Debug)]
pub struct Fsb5 {
    path: PathBuf,
    /// Compression format applied to all subsounds (15 = Vorbis).
    pub data_format: u32,
    pub subsounds: Vec<SubSound>,
    /// Lowercased subsound name → index (from the bank name table).
    name_index: HashMap<String, usize>,
    info: InfoIndexes,
    pub(super) info_status: InfoStatus,
}

#[derive(Debug, Default)]
struct InfoIndexes {
    /// Row `i` is of subsound `i`. Empty without a usable sidecar.
    rows: Vec<FsbInfoRow>,
    /// Hash of a manifest path ([`info_path_hash`]) → index. The paths
    /// themselves would be most of an open bank's memory.
    paths: HashMap<u64, usize>,
    /// `fmod bank subsound id hash` → index (from `.fsb.info`, offset 0 of each
    /// record). This is the engine's authoritative, collision-free permutation
    /// key — see [`fmod_bank_subsound_id_hash`].
    ids: HashMap<u32, usize>,
    rejected_ids: HashMap<u32, String>,
}

/// The sidecar's state when the bank was opened, independent of its indexes.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum InfoStatus {
    Missing,
    Invalid(String),
    Valid,
}

const FSB_INFO_RECORD_BYTES: usize = 280;

/// The most decoded bytes the H3, ODST and Reach stream caches read as one
/// chunk.
const STREAM_CHUNK_BYTES: u64 = 0xC0000;

/// One row of `<bank>.fsb.info`: the header of its 280-byte record, `<6I`,
/// before the 256-byte debug path. The file is read once, by [`Fsb5::open`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FsbInfoRow {
    /// `fmod bank subsound id hash` ([`fmod_bank_subsound_id_hash`]).
    pub id: u32,
    /// Decoded PCM bytes.
    pub size: u32,
    pub channels: u32,
    /// Bytes per sample.
    pub width: u32,
    /// Loop start.
    pub first: u32,
    /// End hint, in frames.
    pub last: u32,
}

impl FsbInfoRow {
    fn read(record: &[u8; FSB_INFO_RECORD_BYTES]) -> Self {
        // The record's length is its type: every word is there.
        let word = |index: usize| u32_at(record, index * 4, Le).unwrap_or_default();
        FsbInfoRow { id: word(0), size: word(1), channels: word(2), width: word(3), first: word(4), last: word(5) }
    }

    /// Bytes of one frame; 4 for a row without a format.
    fn stride(&self) -> u64 {
        match u64::from(self.channels) * u64::from(self.width) {
            0 => 4,
            stride => stride,
        }
    }

    fn chunk_count(&self) -> u64 {
        let bytes = if self.last != 0 { u64::from(self.last).saturating_mul(self.stride()) } else { u64::from(self.size) };
        bytes.div_ceil(STREAM_CHUNK_BYTES)
    }

    /// The frames the game submits for this recording (H3 `0x180172824`,
    /// ODST `0x14055B13C`, Reach `0x140257EBC` count the chunks; the worker
    /// `0x14055D3E0` reads `min(size − offset, 0xC0000)` per chunk): the
    /// stride is `channels × width` (4 when the row has none); the chunk
    /// count comes from `last × stride` when the end hint is set, else from
    /// `size`; the bytes submitted are `min(size, chunks × 0xC0000)`.
    /// ODST's `old_mombasa_quiet` (hint 194,496 stereo frames, 847,060
    /// bytes) submits one chunk, 196,608 frames, not its 211,765 decoded
    /// ones; H3 (211,648) and Reach (211,764) count two and submit all
    /// (`odst-submission.md`, `sync-pcm.md`). An end hint alone is never a
    /// loop pair. `None` for a row with no size.
    pub fn submitted_frames(&self) -> Option<u64> {
        let size = u64::from(self.size);
        if size == 0 {
            return None;
        }
        Some(size.min(self.chunk_count().saturating_mul(STREAM_CHUNK_BYTES)) / self.stride())
    }
}

fn channel_enum_to_count(e: u64) -> u32 {
    match e {
        0 => 1,
        1 => 2,
        2 => 6,
        3 => 8,
        _ => 1,
    }
}
fn frequency_enum_to_hz(e: u64) -> u32 {
    match e {
        0 => 4000,
        1 => 8000,
        2 => 11000,
        3 => 12000,
        4 => 16000,
        5 => 22050,
        6 => 24000,
        7 => 32000,
        8 => 44100,
        9 => 48000,
        10 => 96000,
        _ => 48000,
    }
}

impl Fsb5 {
    /// Parse the bank's directory (header + sample headers + names) and its
    /// `.fsb.info` sidecar. Subsound data is read lazily by
    /// [`Fsb5::read_subsound_data`].
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref().to_path_buf();
        let mut file = File::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;

        let mut hdr = [0u8; FSB5_HEADER_SIZE as usize];
        file.read_exact(&mut hdr)
            .map_err(|e| format!("read header: {e}"))?;
        if &hdr[0..4] != b"FSB5" {
            return Err(format!(
                "not an FSB5 bank (magic {:02x?})",
                &hdr[0..4]
            ));
        }
        let num_subsounds = u32_at(&hdr, 8, Le)? as usize;
        let header_chunk = u32_at(&hdr, 12, Le)? as u64;
        let names_chunk = u32_at(&hdr, 16, Le)? as u64;
        let data_format = u32_at(&hdr, 24, Le)?;

        let data_start = FSB5_HEADER_SIZE + header_chunk + names_chunk;

        // Every size above is the file's word: check the regions fit the bank,
        // and the subsound count its sample headers (each at least 8 bytes),
        // before allocating for any of them.
        let file_len = file.metadata().map_err(|e| format!("stat: {e}"))?.len();
        if data_start > file_len {
            return Err(format!(
                "sample header ({header_chunk} bytes) and name ({names_chunk} bytes) regions \
                 run past the {file_len}-byte bank"
            ));
        }
        if num_subsounds as u64 > header_chunk / 8 {
            return Err(format!(
                "{num_subsounds} subsounds cannot fit {header_chunk} bytes of sample headers"
            ));
        }

        // Read the packed sample-header region and the name region together.
        let mut sample_headers = vec![0u8; header_chunk as usize];
        file.read_exact(&mut sample_headers)
            .map_err(|e| format!("read sample headers: {e}"))?;
        let mut names = vec![0u8; names_chunk as usize];
        if names_chunk > 0 {
            file.read_exact(&mut names)
                .map_err(|e| format!("read names: {e}"))?;
        }

        // Pass 1: decode every sample header (offset/channels/freq/metadata).
        // Offsets in the header are relative (×32 from data_start); we keep
        // them relative for now and resolve the per-subsound length by the
        // delta to the next subsound's offset.
        struct Raw {
            rel_offset: u64,
            channels: u32,
            frequency: u32,
            num_samples: u32,
            setup_hash: u32,
        }
        let mut raws: Vec<Raw> = Vec::with_capacity(num_subsounds);
        let mut pos = 0usize;
        for _ in 0..num_subsounds {
            let t = u64_at(&sample_headers, pos, Le)
                .map_err(|_| "sample header region truncated")?;
            pos += 8;

            let rel_offset = ((t >> SUBSOUND_OFFSET_SHIFT) & SUBSOUND_OFFSET_MASK) * 32;
            let mut channels =
                channel_enum_to_count((t >> SUBSOUND_CHANNELS_SHIFT) & SUBSOUND_CHANNELS_MASK);
            let mut frequency =
                frequency_enum_to_hz((t >> SUBSOUND_FREQUENCY_SHIFT) & SUBSOUND_FREQUENCY_MASK);
            let num_samples = ((t >> SUBSOUND_LENGTH_SHIFT) & SUBSOUND_LENGTH_MASK) as u32;
            let has_metadata = (t & SUBSOUND_METADATA_MASK) != 0;

            let mut setup_hash = 0u32;
            if has_metadata {
                // Walk the 32-bit chunk-header chain.
                loop {
                    let ch = u32_at(&sample_headers, pos, Le)
                        .map_err(|_| "metadata chunk header truncated")?;
                    pos += 4;
                    let ctype = (ch >> METADATA_ID_SHIFT) & METADATA_ID_MASK;
                    let clen = ((ch >> METADATA_LENGTH_SHIFT) & METADATA_LENGTH_MASK) as usize;
                    let has_next = (ch & METADATA_NEXT_MASK) != 0;
                    let body = bytes(&sample_headers, pos, clen)
                        .map_err(|_| "metadata chunk body truncated")?;
                    let leading_u32 = u32_at(body, 0, Le);
                    match (ctype, body.first(), leading_u32) {
                        (META_CHANNELS, Some(&count), _) => channels = count as u32,
                        (META_CHANNEL_COUNT_U32, _, Ok(count)) => channels = count,
                        (META_FREQUENCY, _, Ok(hz)) => frequency = hz,
                        (META_VORBIS_SETUP, _, Ok(hash)) => setup_hash = hash,
                        _ => {}
                    }
                    pos += clen;
                    if !has_next {
                        break;
                    }
                }
            }

            raws.push(Raw {
                rel_offset,
                channels,
                frequency,
                num_samples,
                setup_hash,
            });
        }

        // Pass 2: resolve per-subsound data length from neighbouring offsets.
        let total_data = {
            let f_len = file
                .seek(SeekFrom::End(0))
                .map_err(|e| format!("seek end: {e}"))?;
            f_len.saturating_sub(data_start)
        };
        let mut subsounds = Vec::with_capacity(num_subsounds);
        for (i, raw) in raws.iter().enumerate() {
            let start = raw.rel_offset;
            // A neighbour's offset bounds this subsound, but only as far as the
            // file actually goes: the offsets are 27-bit values read out of the
            // bank header, and taking one at its word here is what let a corrupt
            // bank claim gigabytes of payload.
            let end = raws.get(i + 1).map_or(total_data, |next| next.rel_offset.min(total_data));
            subsounds.push(SubSound {
                name: String::new(),
                channels: raw.channels,
                frequency: raw.frequency,
                data_offset: data_start + start,
                data_len: end.saturating_sub(start),
                num_samples: raw.num_samples,
                setup_hash: raw.setup_hash,
            });
        }

        // Names: a u32 offset table (one per subsound) into the name region,
        // each pointing at a NUL-terminated string.
        let mut name_index = HashMap::new();
        if names_chunk as usize >= num_subsounds * 4 {
            for (i, ss) in subsounds.iter_mut().enumerate() {
                let off = u32_at(&names, i * 4, Le)? as usize;
                if let Some(rest) = names.get(off..).filter(|rest| !rest.is_empty()) {
                    let text = rest.split(|&b| b == 0).next().unwrap_or_default();
                    let name = String::from_utf8_lossy(text).into_owned();
                    name_index.insert(name.to_ascii_lowercase(), i);
                    ss.name = name;
                }
            }
        }

        let (info, info_status) = load_info_indexes(&path.with_extension("fsb.info"), &subsounds);

        Ok(Self {
            path,
            data_format,
            subsounds,
            name_index,
            info,
            info_status,
        })
    }

    /// Map a tag-relative sound path to a subsound index via the `.fsb.info`
    /// manifest (`sound\foo\bar` matches `data\sound\foo\bar.aif`, a localized
    /// `data_fr\…` record, or one with another or no extension).
    pub fn index_for_tag_path(&self, sound_rel: &str) -> Option<usize> {
        self.info.paths.get(&info_path_hash(sound_rel)).copied()
    }

    /// The `.fsb.info` row of a subsound. `None` when the bank has no usable
    /// sidecar.
    pub fn info(&self, subsound: usize) -> Option<&FsbInfoRow> {
        self.info.rows.get(subsound)
    }

    /// True if subsounds are FMOD-Vorbis (the only format we decode).
    pub fn is_vorbis(&self) -> bool {
        self.data_format == FMOD_SOUND_FORMAT_VORBIS
    }

    /// Exact subsound-name lookup (case-insensitive).
    pub fn index_of(&self, name: &str) -> Option<usize> {
        self.name_index.get(&name.to_ascii_lowercase()).copied()
    }

    /// Look up a subsound by its `fmod bank subsound id hash` — the engine's own
    /// permutation key (see [`fmod_bank_subsound_id_hash`]). Unlike the name/path
    /// lookups this is collision-free: the hash folds in the full tag path,
    /// pitch range, and permutation string-id, so it uniquely identifies the
    /// intended variant even when hundreds of tags share a leaf name.
    pub fn index_of_id(&self, id: u32) -> Option<usize> {
        self.info.ids.get(&id).copied()
    }

    pub(super) fn rejected_id(&self, id: u32) -> Option<String> {
        let reason = self.info.rejected_ids.get(&id)?;
        Some(format!("{}: {reason}", self.path.with_extension("fsb.info").display()))
    }

    /// Resolve a tag path or leaf name to a subsound index.
    pub fn resolve_sound(&self, sound_rel: &str) -> Option<usize> {
        if let Some(i) = self.index_for_tag_path(sound_rel) {
            return Some(i);
        }
        let leaf = sound_leaf_name(sound_rel);
        self.index_of(&leaf).or_else(|| self.unique_name_containing(&leaf))
    }

    /// The one subsound whose name contains `needle` (case-insensitive), or
    /// `None` when none or several do. Taking the first of several would play
    /// the wrong sound (`charge1` also matches `charge10`). Reads the
    /// already-lowercased name index, so nothing is lowercased per subsound.
    fn unique_name_containing(&self, needle: &str) -> Option<usize> {
        let needle = needle.to_ascii_lowercase();
        let mut found = None;
        for (name, &index) in &self.name_index {
            if name.contains(&needle) {
                if found.is_some_and(|f| f != index) {
                    return None;
                }
                found = Some(index);
            }
        }
        found
    }

    /// First subsound whose name contains `needle` (case-insensitive).
    pub fn find_substr(&self, needle: &str) -> Option<usize> {
        let n = needle.to_ascii_lowercase();
        self.subsounds
            .iter()
            .position(|s| s.name.to_ascii_lowercase().contains(&n))
    }

    /// Read a subsound's raw compressed bytes (the length-prefixed Vorbis
    /// packet stream) from disk.
    pub fn read_subsound_data(&self, index: usize) -> Result<Vec<u8>, String> {
        let ss = self
            .subsounds
            .get(index)
            .ok_or_else(|| format!("subsound index {index} out of range"))?;
        let mut file = File::open(&self.path).map_err(|e| format!("reopen bank: {e}"))?;
        file.seek(SeekFrom::Start(ss.data_offset))
            .map_err(|e| format!("seek data: {e}"))?;
        // The allocation comes before the read, so the length has to be checked
        // against the file first: asking for 4 GiB of zeros ends the process, and
        // an end-of-file error never gets the chance to say so.
        let available = file
            .metadata()
            .map_err(|e| format!("bank size: {e}"))?
            .len()
            .saturating_sub(ss.data_offset);
        if ss.data_len > available {
            return Err(format!(
                "subsound {index} claims {} bytes at {:#x}, but the bank has {available} left",
                ss.data_len, ss.data_offset,
            ));
        }
        let mut buf = vec![0u8; ss.data_len as usize];
        file.read_exact(&mut buf)
            .map_err(|e| format!("read data: {e}"))?;
        Ok(buf)
    }
}

/// Normalize a tag reference to the `.fsb.info` path-index key: lowercase,
/// with any leading `data\` (or localized `data_fr\`, `data_de\`, ...) and any
/// file extension removed, since the manifest records vary in both.
pub fn tag_ref_to_info_path(sound_rel: &str) -> String {
    info_path_key(sound_rel)
}

/// The path-index key for a manifest path or a tag path. Records are stored
/// as `data\…`, `data_xx\…` (localized banks), and end in `.aif`, `.wav` or
/// nothing, so the key drops the prefix and the extension on both sides.
fn info_path_key(path: &str) -> String {
    let lower = path.to_ascii_lowercase();
    let mut rest = lower.as_str();
    if let Some((first, tail)) = rest.split_once('\\')
        && (first == "data"
            || first.strip_prefix("data_").is_some_and(|l| !l.is_empty() && l.bytes().all(|b| b.is_ascii_alphabetic())))
    {
        rest = tail;
    }
    let leaf_start = rest.rfind('\\').map_or(0, |i| i + 1);
    if let Some(dot) = rest[leaf_start..].rfind('.') {
        rest = &rest[..leaf_start + dot];
    }
    rest.to_owned()
}

/// [`info_path_key`] of `path`, hashed.
fn info_path_hash(path: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    info_path_key(path).hash(&mut hasher);
    hasher.finish()
}

pub fn sound_leaf_name(rel: &str) -> String {
    rel.rsplit('\\')
        .next()
        .unwrap_or(rel)
        .to_string()
}

/// Parse the `<bank>.fsb.info` sidecar into its rows and both lookup maps.
/// Each 280-byte record is `record[i] ↔ subsound[i]`: a 24-byte header
/// ([`FsbInfoRow`]) whose first `u32` is
/// the `fmod bank subsound id hash`, followed by the source path
/// (`data\sound\...\<perm>.aif`, though localized banks use `data_xx\` and some
/// records end in `.wav` or nothing; see [`info_path_key`]). Returns
/// the rows and indexes, and whether the sidecar was usable. A positional
/// mapping from a damaged file would resolve wrong sounds.
fn load_info_indexes(
    info_path: &Path,
    subsounds: &[SubSound],
) -> (InfoIndexes, InfoStatus) {
    let invalid = |reason| {
        let detail = format!("{}: {reason}", info_path.display());
        log::warn!("[audio] {detail}; looking sounds up by name in legacy callers");
        InfoStatus::Invalid(detail)
    };
    let info = match std::fs::read(info_path) {
        Ok(info) => info,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound
            && std::fs::symlink_metadata(info_path)
                .is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound) =>
        {
            return (InfoIndexes::default(), InfoStatus::Missing);
        }
        Err(error) => {
            return (InfoIndexes::default(), invalid(error.to_string()));
        }
    };
    if info.len() % FSB_INFO_RECORD_BYTES != 0 {
        let reason = format!("{} bytes is not whole {FSB_INFO_RECORD_BYTES}-byte records", info.len());
        return (InfoIndexes::default(), invalid(reason));
    }
    let count = info.len() / FSB_INFO_RECORD_BYTES;
    let num_subsounds = subsounds.len();
    // Every shipped H3, ODST and Reach pair holds exactly one record per
    // subsound, and records map to subsounds by position, so a count that
    // differs means the sidecar belongs to another bank (a hand-copied or
    // stale one) and every index it gives would name the wrong sound.
    if count != num_subsounds {
        let reason = format!("{count} records for {num_subsounds} subsounds; the sidecar does not match its bank");
        return (InfoIndexes::default(), invalid(reason));
    }
    (index_info_records(&info, subsounds), InfoStatus::Valid)
}

fn index_info_records(info: &[u8], subsounds: &[SubSound]) -> InfoIndexes {
    use std::collections::hash_map::Entry;

    let records = info.as_chunks::<FSB_INFO_RECORD_BYTES>().0;
    let rows: Vec<FsbInfoRow> = records.iter().map(FsbInfoRow::read).collect();
    let mut indexes = InfoIndexes::default();
    for (i, ((record, row), subsound)) in records.iter().zip(&rows).zip(subsounds).enumerate() {
        match indexes.ids.entry(row.id) {
            Entry::Occupied(first) => {
                indexes.rejected_ids.insert(row.id, format!("rows {} and {i} both claim this ID", first.get()));
            }
            Entry::Vacant(entry) => {
                entry.insert(i);
                if let Err(reason) = check_info_record(record, row, subsound) {
                    indexes.rejected_ids.insert(row.id, format!("row {i}: {reason}"));
                }
            }
        }
    }
    if !indexes.rejected_ids.is_empty() {
        indexes.ids.retain(|id, _| !indexes.rejected_ids.contains_key(id));
    }
    for (i, (record, row)) in records.iter().zip(&rows).enumerate() {
        if indexes.ids.get(&row.id) == Some(&i) {
            let path = info_record_path(record);
            if !path.is_empty() {
                indexes.paths.insert(info_path_hash(&path), i);
            }
        }
    }
    indexes.rows = rows;
    indexes
}

fn info_record_path(record: &[u8; FSB_INFO_RECORD_BYTES]) -> std::borrow::Cow<'_, str> {
    let (_, path) = record.split_at(24);
    String::from_utf8_lossy(path.split(|&b| b == 0).next().unwrap_or_default())
}

/// Compare only the metadata present on both sides. If two rows have the
/// same available name, channels and length, these checks cannot tell them
/// apart.
fn check_info_record(record: &[u8; FSB_INFO_RECORD_BYTES], row: &FsbInfoRow, subsound: &SubSound) -> Result<(), String> {
    let path = info_record_path(record);
    let leaf = path.rsplit(['\\', '/']).next().unwrap_or_default();
    let stem = leaf.rsplit_once('.').map_or(leaf, |(stem, _)| stem);
    if !leaf.is_empty() && !subsound.name.is_empty()
        && !subsound.name.eq_ignore_ascii_case(leaf) && !subsound.name.eq_ignore_ascii_case(stem)
    {
        return Err(format!("manifest leaf '{leaf}' does not match FSB name '{}'", subsound.name));
    }

    let FsbInfoRow { size, channels, width, .. } = *row;
    if channels != 0 && subsound.channels != 0 && channels != subsound.channels {
        return Err(format!("manifest declares {channels} channels, FSB declares {}", subsound.channels));
    }
    // Match blam-audio's check_manifest_length: size is decoded PCM bytes,
    // and the FSB sample count is in frames.
    let frames = subsound.num_samples;
    if size == 0 || channels == 0 || width == 0 || frames == 0 {
        return Ok(());
    }
    let expected = u64::from(frames) * u64::from(channels);
    let Some(expected) = expected.checked_mul(u64::from(width)) else {
        return Err(format!("decoded byte size overflows for {frames} FSB frames at {channels} channels × {width} bytes"));
    };
    if u64::from(size) != expected {
        return Err(format!(
            "manifest declares {size} decoded bytes ({channels} channels × {width} bytes), FSB declares {frames} frames ({expected} bytes)"
        ));
    }
    Ok(())
}

/// Compute the `fmod bank subsound id hash` the Halo 3+/MCC engine uses to
/// resolve a sound permutation to an FMOD-bank subsound — the collision-free key
/// stored per subsound in `<bank>.fsb.info` (see [`Fsb5::index_of_id`]).
///
/// Reverse-engineered from `reach_tag_test.exe` (`sub_140256B00`): the engine
/// assembles the source path `data\<tag_path>[\<pitch_range>]\<permutation>`
/// (backslashes, no extension) and runs **djb2** (seed 5381, multiplier 33) over
/// it starting at byte 11 — skipping the constant `data\sound\` prefix (only when
/// the assembled string is longer than 11 bytes). We lowercase the inputs so the
/// result matches the manifest's canonical (lowercase) ids regardless of how the
/// caller cased the path.
///
/// - `tag_path`: the `.sound` tag path without extension, e.g.
///   `sound\dialog\combat\civilian_1\default\01_contact\ambush`.
/// - `pitch_range`: the pitch-range folder to fold in, or `None` for the default
///   single range (decide with [`fmod_pitch_range_folder`]).
/// - `permutation`: the permutation's raw `name` string-id from the tag.
pub fn fmod_bank_subsound_id_hash(
    tag_path: &str,
    pitch_range: Option<&str>,
    permutation: &str,
) -> u32 {
    fn push_norm(out: &mut String, part: &str) {
        for ch in part.chars() {
            out.push(if ch == '/' { '\\' } else { ch.to_ascii_lowercase() });
        }
    }
    let mut s = String::with_capacity(tag_path.len() + permutation.len() + 24);
    s.push_str("data\\");
    push_norm(&mut s, tag_path);
    s.push('\\');
    if let Some(pr) = pitch_range {
        push_norm(&mut s, pr);
        s.push('\\');
    }
    push_norm(&mut s, permutation);

    // djb2 over the path minus the constant `data\sound\` prefix (11 bytes).
    let bytes = s.as_bytes();
    let tail = bytes.get(11..).filter(|tail| !tail.is_empty()).unwrap_or(bytes);
    let mut hash: u32 = 5381;
    for &b in tail {
        hash = (b as u32).wrapping_add(hash.wrapping_mul(33));
    }
    hash
}

/// Whether the pitch-range name should be folded into the FMOD hash/path,
/// matching the engine: included when the tag has more than one pitch range, or
/// when the single range's name is not the implicit `|default|`.
pub fn fmod_pitch_range_folder(pitch_range: &str, multiple_ranges: bool) -> Option<&str> {
    if multiple_ranges || !pitch_range.eq_ignore_ascii_case("|default|") {
        Some(pitch_range)
    } else {
        None
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use super::fmod_bank_subsound_id_hash as h;

    fn bank_named(names: &[&str]) -> Fsb5 {
        Fsb5 {
            path: PathBuf::new(),
            data_format: FMOD_SOUND_FORMAT_VORBIS,
            subsounds: Vec::new(),
            name_index: names.iter().enumerate().map(|(i, n)| (n.to_ascii_lowercase(), i)).collect(),
            info: InfoIndexes::default(),
            info_status: InfoStatus::Missing,
        }
    }

    pub(in crate::audio) fn audition_bank(names: &[&str], info_status: InfoStatus, ids: &[(u32, usize)]) -> Fsb5 {
        let mut bank = bank_named(names);
        bank.info_status = info_status;
        bank.info.ids = ids.iter().copied().collect();
        bank.subsounds = names.iter().map(|name| SubSound {
            name: (*name).to_owned(),
            channels: 1,
            frequency: 48000,
            data_offset: 0,
            data_len: 0,
            num_samples: 0,
            setup_hash: 0,
        }).collect();
        bank
    }

    pub(in crate::audio) fn audition_bank_with_info(
        names: &[&str],
        rows: &[(u32, u32, u32, u32, &str)],
    ) -> Fsb5 {
        let mut bank = audition_bank(names, InfoStatus::Valid, &[]);
        bank.path = PathBuf::from("sfx.fsb");
        for sound in &mut bank.subsounds {
            sound.channels = 2;
            sound.num_samples = 10;
        }
        let mut info = vec![0; FSB_INFO_RECORD_BYTES * rows.len()];
        let (records, _) = info.as_chunks_mut::<FSB_INFO_RECORD_BYTES>();
        for (record, &(id, size, channels, width, path)) in records.iter_mut().zip(rows) {
            for (word, value) in record.as_chunks_mut::<4>().0.iter_mut().zip([id, size, channels, width]) {
                word.copy_from_slice(&value.to_le_bytes());
            }
            record[24..24 + path.len()].copy_from_slice(path.as_bytes());
        }
        bank.info = index_info_records(&info, &bank.subsounds);
        bank
    }

    #[test]
    fn manifest_paths_and_tag_paths_meet_on_one_key() {
        let tag = "sound\\dialog\\floodcombat\\charge\\out1";
        for stored in [
            "data\\sound\\dialog\\floodcombat\\charge\\out1.aif",
            "data_fr\\sound\\dialog\\floodcombat\\charge\\out1.aif",
            "data\\sound\\dialog\\floodcombat\\charge\\out1.wav",
            "data\\sound\\dialog\\floodcombat\\charge\\out1",
        ] {
            assert_eq!(info_path_key(stored), tag_ref_to_info_path(tag), "{stored}");
        }
        // A dot in a folder name is not an extension.
        assert_eq!(info_path_key("data\\a.b\\c"), "a.b\\c");
    }

    #[test]
    fn a_leaf_matching_several_names_resolves_to_none_not_the_first() {
        let bank = bank_named(&["charge10_loop", "charge11_loop", "fire_start"]);
        assert_eq!(bank.resolve_sound("sound\\weapons\\charge1"), None);
        assert_eq!(bank.resolve_sound("sound\\weapons\\fire"), Some(2));
    }

    // Vectors reverse-engineered from reach_tag_test.exe (sub_140256B00) and
    // verified against haloreach_mcc/fmod/pc/*.fsb.info id columns.
    #[test]
    fn subsound_id_hash_matches_engine() {
        // Dialogue: civilian_1 ambush permutations (single |default| pitch range).
        let ambush = r"sound\dialog\combat\civilian_1\default\01_contact\ambush";
        assert_eq!(h(ambush, None, "ambush_1"), 0x0a77_3133);
        assert_eq!(h(ambush, None, "ambush_2"), 0x0a77_3134);
        assert_eq!(h(ambush, None, "ambush_5"), 0x0a77_3137);

        // Length sensitivity: charge1 vs charge10 hash to unrelated regions.
        let charge = r"sound\dialog\combat\grunt2\default\02_combat\charge";
        assert_eq!(h(charge, None, "charge1"), 0x3b31_4bb6);
        assert_eq!(h(charge, None, "charge10"), 0xa15a_c2a6);

        // SFX: the permutation string-id (not the .aif filename) is what's hashed.
        let dash = r"sound\characters\footsteps\chief\concrete_h3\dash";
        assert_eq!(h(dash, None, "concrete_dash9"), 0x7d1d_e8af);

        // Case/separator normalization must not change the result.
        assert_eq!(
            h("SOUND/dialog/combat/civilian_1/default/01_contact/ambush", None, "AMBUSH_1"),
            0x0a77_3133
        );
    }

    /// A bank whose header lies is refused by name before anything is
    /// allocated from its numbers: a wrong magic, a file too short for the
    /// header, regions claimed past the end, more subsounds than the header
    /// region can describe.
    #[test]
    fn corrupt_bank_headers_are_errors_not_panics() {
        let dir = std::env::temp_dir();
        let open = |name: &str, bytes: &[u8]| {
            let path = dir.join(format!("blamtags_fsb5_corrupt_{name}-{}.fsb", std::process::id()));
            std::fs::write(&path, bytes).unwrap();
            let result = Fsb5::open(&path).map(|bank| bank.subsounds.len());
            let _ = std::fs::remove_file(&path);
            result
        };
        let header = |subsounds: u32, header_chunk: u32, names_chunk: u32| {
            let mut bytes = vec![0u8; FSB5_HEADER_SIZE as usize];
            bytes[..4].copy_from_slice(b"FSB5");
            bytes[8..12].copy_from_slice(&subsounds.to_le_bytes());
            bytes[12..16].copy_from_slice(&header_chunk.to_le_bytes());
            bytes[16..20].copy_from_slice(&names_chunk.to_le_bytes());
            bytes
        };

        let mut wrong_magic = header(0, 0, 0);
        wrong_magic[..4].copy_from_slice(b"FSB4");
        assert!(open("magic", &wrong_magic).unwrap_err().contains("not an FSB5"));
        assert!(open("short", b"FSB5").unwrap_err().contains("read header"));
        let past_end = header(1, 0x7fff_ffff, 0);
        assert!(open("past_end", &past_end).unwrap_err().contains("run past"));
        let mut crowded = header(4, 16, 0);
        crowded.extend_from_slice(&[0u8; 16]);
        assert!(open("crowded", &crowded).unwrap_err().contains("cannot fit"));
    }

    /// A sample header cut off inside its metadata chain is refused by name,
    /// whether the cut falls in a chunk header or a chunk body, and a whole
    /// chain still reads: a frequency chunk sets the subsound's rate.
    #[test]
    fn a_metadata_chain_cut_short_is_an_error_not_a_panic() {
        let dir = std::env::temp_dir();
        let open = |name: &str, sample_headers: &[u8]| {
            let path = dir.join(format!("blamtags_fsb5_metadata_{name}-{}.fsb", std::process::id()));
            let mut bytes = vec![0u8; FSB5_HEADER_SIZE as usize];
            bytes[..4].copy_from_slice(b"FSB5");
            bytes[8..12].copy_from_slice(&1u32.to_le_bytes());
            bytes[12..16].copy_from_slice(&(sample_headers.len() as u32).to_le_bytes());
            bytes.extend_from_slice(sample_headers);
            std::fs::write(&path, bytes).unwrap();
            let result = Fsb5::open(&path).map(|bank| bank.subsounds[0].frequency);
            let _ = std::fs::remove_file(&path);
            result
        };
        let with_metadata = SUBSOUND_METADATA_MASK.to_le_bytes();
        let chunk = |kind: u32, len: u32| ((kind << METADATA_ID_SHIFT) | (len << METADATA_LENGTH_SHIFT)).to_le_bytes();

        let mut cut_in_header = with_metadata.to_vec();
        cut_in_header.extend_from_slice(&[0, 0]);
        assert!(open("header", &cut_in_header).unwrap_err().contains("chunk header truncated"));

        let mut cut_in_body = with_metadata.to_vec();
        cut_in_body.extend_from_slice(&chunk(META_FREQUENCY, 4));
        cut_in_body.extend_from_slice(&[0x44, 0xAC]);
        assert!(open("body", &cut_in_body).unwrap_err().contains("chunk body truncated"));

        let mut whole = with_metadata.to_vec();
        whole.extend_from_slice(&chunk(META_FREQUENCY, 4));
        whole.extend_from_slice(&44_100u32.to_le_bytes());
        assert_eq!(open("whole", &whole), Ok(44_100));
    }

    /// Records map to subsounds by position, so a sidecar with a different
    /// record count belongs to another bank: it is ignored rather than
    /// indexed, and lookups fall back to names.
    #[test]
    fn a_sidecar_whose_record_count_differs_from_the_bank_is_ignored() {
        let path = std::env::temp_dir().join(format!(
            "blamtags_fsb5_sidecar_count-{}.fsb.info",
            std::process::id()
        ));
        let mut info = vec![0u8; FSB_INFO_RECORD_BYTES * 2];
        for (i, record) in info.chunks_mut(FSB_INFO_RECORD_BYTES).enumerate() {
            record[..4].copy_from_slice(&(0x1000 + i as u32).to_le_bytes());
            let name = format!(r"data\sound\a{i}.aif");
            record[24..24 + name.len()].copy_from_slice(name.as_bytes());
        }
        std::fs::write(&path, &info).unwrap();
        let bank = audition_bank(&["a0", "a1", "a2"], InfoStatus::Missing, &[]);
        let (wrong, invalid) = load_info_indexes(&path, &bank.subsounds);
        let (matched, valid) = load_info_indexes(&path, &bank.subsounds[..2]);
        let _ = std::fs::remove_file(&path);
        let (_, missing) = load_info_indexes(&path, &bank.subsounds[..2]);
        assert!(wrong.rows.is_empty() && wrong.paths.is_empty() && wrong.ids.is_empty(), "a mismatched sidecar must index nothing");
        assert!(matches!(invalid, InfoStatus::Invalid(_)));
        assert_eq!(matched.ids.get(&0x1001), Some(&1));
        assert_eq!(matched.paths.len(), 2);
        assert_eq!(matched.paths.get(&info_path_hash("sound\\A1")), Some(&1));
        assert_eq!(matched.rows.iter().map(|row| row.id).collect::<Vec<_>>(), [0x1000, 0x1001]);
        assert_eq!(valid, InfoStatus::Valid);
        assert_eq!(missing, InfoStatus::Missing);
    }

    /// A bank header can claim any 27-bit offset, and `read_subsound_data`
    /// allocates before it reads — so a claim of gigabytes ended the process
    /// instead of reporting. The length is now checked against the file.
    #[test]
    fn a_subsounding_claiming_more_than_the_bank_holds_is_reported() {
        let path = std::env::temp_dir().join(format!(
            "blamtags_fsb5_bound-{}.fsb",
            std::process::id()
        ));
        std::fs::write(&path, vec![0x5Au8; 64]).unwrap();
        let bank = Fsb5 {
            path: path.clone(),
            data_format: 15,
            subsounds: vec![
                SubSound {
                    name: String::new(),
                    channels: 1,
                    frequency: 48000,
                    data_offset: 32,
                    data_len: 4 << 30,
                    num_samples: 0,
                    setup_hash: 0,
                },
                SubSound {
                    name: String::new(),
                    channels: 1,
                    frequency: 48000,
                    data_offset: 32,
                    data_len: 16,
                    num_samples: 0,
                    setup_hash: 0,
                },
            ],
            name_index: HashMap::new(),
            info: InfoIndexes::default(),
            info_status: InfoStatus::Missing,
        };

        let reason = bank
            .read_subsound_data(0)
            .err()
            .unwrap_or_else(|| "a 4 GiB claim was honoured".to_owned());
        assert!(reason.contains("claims"), "wrong failure: {reason}");
        // A subsound that names what is really there still reads.
        assert_eq!(bank.read_subsound_data(1).unwrap(), vec![0x5Au8; 16]);

        std::fs::remove_file(&path).ok();
    }

}

