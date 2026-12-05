//! AKPK (Audiokinetic Package) reader — Halo 4 / H2A Wwise audio containers.
//!
//! Halo 4 and Halo 2 Anniversary store their runtime audio with the Wwise
//! engine rather than FMOD: `<game>/sound/pc/*.pck` are `AKPK` packages, each
//! holding a set of Wwise soundbanks (`.bnk`) and/or streamed media (`.wem`).
//! `sfxbank.pck` carries the embedded-media banks (event graph + inline `.wem`
//! in each bank's `DATA` chunk); `sfxstream.pck` carries the loose streamed
//! `.wem`. Layout (all little-endian on PC):
//!
//! ```text
//!   0  "AKPK"
//!   4  headerLength (u32)  — bytes after this field to the first payload
//!   8  version (u32)       — 1 for H4
//!  12  languagesSize (u32)
//!  16  banksSize (u32)
//!  20  streamsSize (u32)
//!  24  externalsSize (u32)
//!  28  [ languages section ] : count(u32), then count × (nameOffset(u32), id(u32));
//!                              names are NUL-terminated UTF-16LE at
//!                              languagesSectionStart + nameOffset
//!      [ banks section ]     : count(u32), then count × FileEntry
//!      [ streams section ]   : count(u32), then count × FileEntry
//!      [ externals section ] : unused here
//! ```
//!
//! `FileEntry` is 20 bytes: `id(u32), blockSize(u32), fileSize(u32),
//! startBlock(u32), languageId(u32)`; the payload lives at
//! `startBlock * blockSize` for `fileSize` bytes. Only the header region is
//! parsed up front; each entry's bytes are read lazily (`sfxstream.pck` is
//! ~1.7 GB).

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::io::limits::count_within;
use crate::io::slice::{bytes, u32_at};
use crate::io::Endian::Le;

const AKPK_MAGIC: &[u8; 4] = b"AKPK";
const FILE_ENTRY_BYTES: usize = 20;


/// One packaged file within a `.pck`: an embedded `.bnk` or a streamed `.wem`.
#[derive(Debug, Clone)]
pub struct PckEntry {
    /// Wwise file id (soundbank id for banks; source id for streamed media).
    pub id: u32,
    /// Absolute byte offset of the payload in the `.pck`.
    pub offset: u64,
    /// Payload length in bytes.
    pub size: u64,
    /// Language folder name this entry belongs to (`sfx` for shared audio).
    pub language: String,
}

/// A parsed AKPK package directory. Payload bytes stay on disk.
#[derive(Debug)]
pub struct Pck {
    path: PathBuf,
    /// Embedded soundbanks (`.bnk`) — carry the event graph and inline media.
    pub banks: Vec<PckEntry>,
    /// Streamed media (`.wem`) referenced by the banks' event graph.
    pub streams: Vec<PckEntry>,
}

impl Pck {
    /// Parse a `.pck`'s directory (header + language/bank/stream tables).
    /// Reads only the header region; payloads are read lazily by
    /// [`Pck::read_entry`].
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let path = path.as_ref().to_path_buf();
        let mut file = File::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;

        let mut fixed = [0u8; 28];
        file.read_exact(&mut fixed)
            .map_err(|e| format!("read AKPK header: {e}"))?;
        let (magic, _) = fixed.split_first_chunk::<4>().ok_or("AKPK header too short")?;
        if magic != AKPK_MAGIC {
            return Err(format!("not an AKPK package (magic {magic:02x?})"));
        }
        let header_len = u32_at(&fixed, 4, Le)? as usize;
        let languages_size = u32_at(&fixed, 12, Le)? as usize;
        let banks_size = u32_at(&fixed, 16, Le)? as usize;
        let streams_size = u32_at(&fixed, 20, Le)? as usize;

        // The header region spans from just after `headerLength` (offset 8) for
        // `header_len` bytes; the section sizes cover everything from offset 28.
        let sections_len = languages_size + banks_size + streams_size;
        if sections_len > header_len {
            return Err(format!(
                "AKPK section sizes ({sections_len}) exceed header ({header_len})"
            ));
        }
        // Checked against the file before allocating: the sizes are its word.
        let file_len = file.metadata().map_err(|e| format!("stat pck: {e}"))?.len();
        if 28 + sections_len as u64 > file_len {
            return Err(format!(
                "AKPK section sizes ({sections_len}) run past the {file_len}-byte package"
            ));
        }
        let mut sections = vec![0u8; sections_len];
        file.read_exact(&mut sections)
            .map_err(|e| format!("read AKPK sections: {e}"))?;

        let languages = parse_languages(bytes(&sections, 0, languages_size)?);
        let banks = parse_files(bytes(&sections, languages_size, banks_size)?, &languages)?;
        let streams = parse_files(bytes(&sections, languages_size + banks_size, streams_size)?, &languages)?;

        Ok(Self {
            path,
            banks,
            streams,
        })
    }

    /// Read an entry's raw bytes (a `.bnk` blob or a `.wem`) from disk.
    pub fn read_entry(&self, entry: &PckEntry) -> Result<Vec<u8>, String> {
        self.read_range(entry.offset, entry.size)
    }

    /// Read `size` bytes at an absolute `offset` in the `.pck` (for embedded
    /// `.wem` slices whose location was computed from a bank's DIDX/DATA).
    pub fn read_range(&self, offset: u64, size: u64) -> Result<Vec<u8>, String> {
        let mut file = File::open(&self.path).map_err(|e| format!("reopen pck: {e}"))?;
        let file_len = file.metadata().map_err(|e| format!("stat pck: {e}"))?.len();
        if offset.checked_add(size).is_none_or(|end| end > file_len) {
            return Err(format!(
                "{size} bytes at {offset} run past the {file_len}-byte package"
            ));
        }
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| format!("seek: {e}"))?;
        let mut buf = vec![0u8; size as usize];
        file.read_exact(&mut buf)
            .map_err(|e| format!("read: {e}"))?;
        Ok(buf)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// Parse the language table into an id → name map. Names are NUL-terminated
/// UTF-16LE at `nameOffset` from the section start.
fn parse_languages(section: &[u8]) -> HashMap<u32, String> {
    let mut map = HashMap::new();
    let Ok(count) = u32_at(section, 0, Le) else {
        return map;
    };
    let mut p = 4;
    for _ in 0..count {
        let (Ok(name_off), Ok(id)) = (u32_at(section, p, Le), u32_at(section, p + 4, Le)) else {
            break;
        };
        let name_off = name_off as usize;
        p += 8;
        map.insert(id, read_utf16z(section, name_off));
    }
    map
}

/// Parse a bank/stream file table: `count(u32)`, then `count` × 20-byte entry.
fn parse_files(section: &[u8], languages: &HashMap<u32, String>) -> Result<Vec<PckEntry>, String> {
    let Ok(count) = u32_at(section, 0, Le) else {
        return Ok(Vec::new());
    };
    const TRUNCATED: &str = "AKPK file table truncated";
    let count = count_within(count.into(), FILE_ENTRY_BYTES, section.len() - 4).map_err(|_| TRUNCATED)?;
    let at = |offset: usize| u32_at(section, offset, Le).map_err(|_| TRUNCATED);
    let mut entries = Vec::with_capacity(count);
    let mut p = 4;
    for _ in 0..count {
        let id = at(p)?;
        let block_size = at(p + 4)? as u64;
        let file_size = at(p + 8)? as u64;
        let start_block = at(p + 12)? as u64;
        let lang_id = at(p + 16)?;
        p += FILE_ENTRY_BYTES;
        entries.push(PckEntry {
            id,
            offset: start_block * block_size,
            size: file_size,
            language: languages.get(&lang_id).cloned().unwrap_or_default(),
        });
    }
    Ok(entries)
}

/// Read a NUL-terminated UTF-16LE string starting at `off` within `buf`.
fn read_utf16z(buf: &[u8], off: usize) -> String {
    let tail = buf.get(off..).unwrap_or_default();
    let units: Vec<u16> = tail
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u16::from_le_bytes(*pair))
        .take_while(|&unit| unit != 0)
        .collect();
    String::from_utf16_lossy(&units)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A file table cut off anywhere, or whose count claims more entries than
    /// its bytes hold, is refused; a language table cut off reads the entries
    /// before the cut; a name with no terminator ends at the table's end.
    #[test]
    fn tables_cut_short_are_refused_or_read_short_never_a_panic() {
        let mut files = 2u32.to_le_bytes().to_vec();
        for (id, lang) in [(7u32, 0u32), (8, 0)] {
            for v in [id, 16, 3, 2, lang] {
                files.extend_from_slice(&v.to_le_bytes());
            }
        }
        let languages = HashMap::from([(0, "sfx".to_owned())]);
        let whole = parse_files(&files, &languages).expect("whole table");
        assert_eq!((whole[1].id, whole[1].offset, whole[1].size), (8, 32, 3));
        for len in 4..files.len() {
            let cut = parse_files(&files[..len], &languages).expect_err("a cut table");
            assert!(cut.contains("truncated"), "{cut}");
        }
        let mut huge = files.clone();
        huge[..4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(parse_files(&huge, &languages).is_err());
        assert!(parse_files(&files[..3], &languages).expect("no count").is_empty());

        let mut table = 2u32.to_le_bytes().to_vec();
        for (name_off, id) in [(20u32, 0u32), (20, 1)] {
            table.extend_from_slice(&name_off.to_le_bytes());
            table.extend_from_slice(&id.to_le_bytes());
        }
        table.extend_from_slice(&[b's', 0, b'f', 0, b'x']);
        let read = parse_languages(&table);
        assert_eq!(read.get(&1).map(String::as_str), Some("sf"), "an unterminated name ends with the table");
        assert_eq!(parse_languages(&table[..12]).len(), 1, "a cut table reads the entries before the cut");
        assert_eq!(read_utf16z(&table, 1000), "");
    }

    /// Set `WWISE_PCK=/path/to/sfxbank.pck` to exercise against real data.
    fn pck_path() -> Option<PathBuf> {
        std::env::var_os("WWISE_PCK").map(PathBuf::from)
    }

    #[test]
    fn parses_akpk_directory() {
        let Some(path) = pck_path() else {
            eprintln!("WWISE_PCK unset; skipping");
            return;
        };
        let pck = Pck::open(&path).expect("open pck");
        eprintln!(
            "{}: {} banks, {} streams",
            path.display(),
            pck.banks.len(),
            pck.streams.len()
        );
        assert!(!pck.banks.is_empty() || !pck.streams.is_empty());
        // The first embedded bank must begin with a Wwise BKHD chunk.
        if let Some(bank0) = pck.banks.first() {
            let bytes = pck.read_entry(bank0).expect("read bank0");
            assert_eq!(&bytes[0..4], b"BKHD", "bank0 should start with BKHD");
        }
    }
}
