//! Reader for UE4/UE5 *legacy* `.pak` containers.
//!
//! IoStore (`.utoc`/`.ucas`) carries cooked packages, but a shipped build still
//! stages plenty of content as loose files inside classic `.pak` archives. In
//! Campaign Evolved that is where all of the Wwise audio lives: `pakchunk0`
//! holds the non-localized `.wem`/`.bnk` media (mounted at the staging root),
//! and `pakchunk1..13` hold one language each (mounted directly at
//! `Meteorite/Content/WwiseAudio/`). None of it is reachable through
//! [`IoStoreArchive`](crate::iostore::IoStoreArchive).
//!
//! Scope: the shipping shape — pak version 10..=11, unencrypted index, with a
//! full directory index. Versions 8 and 9 share the footer but carry the
//! legacy index (a path and an `FPakEntry` per file), which this does not
//! parse, so they are refused rather than misread. Compression is whatever the footer names, decoded
//! through the same [`OodleCodec`] abstraction the IoStore reader uses (plus
//! zlib/zstd when a pak names them).
//!
//! # Layout notes
//!
//! The footer (`FPakInfo`) is fixed-size and sits at the very end of the file:
//! encryption-key GUID (16), encrypted-index flag (1), magic (4), version (4),
//! index offset (8), index size (8), index hash (20), then a fixed array of
//! 32-byte compression-method names.
//!
//! The index holds a mount point, an entry count, and (version 10+) an
//! *encoded* entry blob plus a full directory index that maps each path to a
//! byte offset into that blob. Entries there are bit-packed
//! (`FPakFile::DecodePakEntry`); each file's payload is additionally preceded
//! on disk by a re-serialized `FPakEntry` header, which is what
//! `entry_header_len` accounts for.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::Path;

use super::oodle::{self, OodleCodec};
use crate::io::Endian;
use crate::io::slice;
use crate::iostore::{IoStoreError, Result};

/// `FPakInfo::Magic`.
const PAK_MAGIC: u32 = 0x5A6F12E1;
/// Oldest version whose index layout this reader understands: the path-hash
/// and full directory index arrived in version 10, and the index is always
/// parsed that way.
const MIN_VERSION: u32 = 10;
/// Newest version verified against real containers.
const MAX_VERSION: u32 = 11;
/// `FPakInfo::CompressionMethodNameLen`.
const METHOD_NAME_LEN: usize = 32;
/// `FPakInfo::MaxNumCompressionMethods` for version 8+.
const MAX_METHODS: usize = 5;
/// Footer size for version 8+: the fixed fields plus the method-name array.
const FOOTER_LEN: u64 = (16 + 1 + 4 + 4 + 8 + 8 + 20 + METHOD_NAME_LEN * MAX_METHODS) as u64;

/// Little-endian cursor over an in-memory index blob, reading through
/// [`slice`]; a short read is [`IoStoreError::Truncated`].
struct Cur<'a>(slice::Cursor<'a>);

/// What every short read of the index says.
fn short(_: slice::OutOfBounds) -> IoStoreError {
    IoStoreError::Truncated("pak index ran short")
}

impl<'a> Cur<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self(slice::Cursor::new(b, 0, Endian::Le))
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        self.0.take(n).map_err(short)
    }
    fn i32(&mut self) -> Result<i32> {
        self.0.i32().map_err(short)
    }
    fn u32(&mut self) -> Result<u32> {
        self.0.u32().map_err(short)
    }
    fn u64(&mut self) -> Result<u64> {
        self.0.u64().map_err(short)
    }
    /// UE `FString`, through the one slice decoder.
    fn fstring(&mut self) -> Result<String> {
        crate::iostore::package::ser::decode_fstring_from(&mut self.0).map_err(IoStoreError::Truncated)
    }
}

/// One file's location and compression state, as decoded from the packed index.
#[derive(Debug, Clone)]
struct PakEntry {
    /// Byte offset of the entry's on-disk `FPakEntry` header.
    offset: u64,
    /// Compressed (on-disk) payload size.
    size: u64,
    /// Size after decompression.
    uncompressed_size: u64,
    /// 0 = stored; else 1-based index into the footer's method names.
    method: u32,
    /// Decompressed bytes produced per block.
    block_size: u32,
    /// `(start, size)` of each compressed block, relative to the payload.
    blocks: Vec<(u64, u64)>,
}

/// `FPakFile::DecodePakEntry` — the bit-packed form used by the encoded index.
///
/// Bit 31 marks a 32-bit offset, bit 30 a 32-bit uncompressed size, bit 29 a
/// 32-bit compressed size; bits 23..28 hold the compression-method index, bit
/// 22 the encrypted flag, bits 6..21 the block count, and bits 0..5 the block
/// size divided by 2048 (`0x3F` escapes to an explicit `u32`).
fn decode_entry(blob: &[u8], at: usize) -> Result<PakEntry> {
    let mut c = Cur::new(blob.get(at..).ok_or(IoStoreError::Truncated("pak entry offset"))?);
    let v = c.u32()?;
    let method = (v >> 23) & 0x3F;
    let encrypted = v & (1 << 22) != 0;
    let nblocks = ((v >> 6) & 0xFFFF) as usize;
    let bs_field = v & 0x3F;
    // The escaped block size sits right after the flags word, ahead of the
    // offset, as `EncodePakEntry` writes it.
    let block_size = if bs_field == 0x3F { c.u32()? } else { bs_field << 11 };

    let offset = if v & (1 << 31) != 0 { c.u32()? as u64 } else { c.u64()? };
    let uncompressed_size = if v & (1 << 30) != 0 { c.u32()? as u64 } else { c.u64()? };
    let size = if method != 0 {
        if v & (1 << 29) != 0 { c.u32()? as u64 } else { c.u64()? }
    } else {
        uncompressed_size
    };
    // A single-block entry leaves this field zero; the block then simply spans
    // the whole payload, so the uncompressed length is the real output size.

    let mut blocks = Vec::new();
    if method != 0 {
        if nblocks == 1 && !encrypted {
            blocks.push((0, size));
        } else {
            let mut base = 0u64;
            for _ in 0..nblocks {
                let bsz = c.u32()? as u64;
                blocks.push((base, bsz));
                base += bsz;
            }
        }
    }
    if encrypted {
        return Err(IoStoreError::Encrypted);
    }
    Ok(PakEntry { offset, size, uncompressed_size, method, block_size, blocks })
}

/// Size of the `FPakEntry` header re-serialized ahead of each payload:
/// offset, size, uncompressed size, method index, 20-byte hash, the block
/// array when compressed, then the encryption flag and block size.
fn entry_header_len(method: u32, nblocks: usize) -> u64 {
    let mut n: u64 = 8 + 8 + 8 + 4 + 20;
    if method != 0 {
        n += 4 + nblocks as u64 * 16;
    }
    n + 1 + 4
}

/// One file in a pak's directory index.
#[derive(Debug, Clone)]
pub struct PakFile {
    /// Path as stored, relative to the container's mount point.
    pub path: String,
    /// Mount point joined with [`path`](Self::path) and normalized, so files
    /// from containers mounted at different depths share one namespace.
    pub mounted_path: String,
    /// Offset into the encoded-entry blob.
    encoded_at: usize,
}

/// An opened legacy `.pak` container.
pub struct PakArchive {
    file: File,
    mount: String,
    methods: Vec<String>,
    codec: Box<dyn OodleCodec>,
    files: Vec<PakFile>,
    by_path: HashMap<String, usize>,
    encoded: Vec<u8>,
}

/// Resolve a UE mount point against an entry path.
///
/// Mount points are recorded relative to the staged executable directory, so
/// they are littered with `../`. Collapsing them yields the path a file would
/// have on disk under the staging root — which is what makes an entry in a
/// container mounted at `.../Content/WwiseAudio/` addressable by the same name
/// as one in a container mounted at the root.
fn normalize_mount(mount: &str, path: &str) -> String {
    let joined = format!("{}/{}", mount.trim_end_matches('/'), path.trim_start_matches('/'));
    let mut out: Vec<&str> = Vec::new();
    for seg in joined.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                out.pop();
            }
            s => out.push(s),
        }
    }
    out.join("/")
}

impl PakArchive {
    /// Open the pak at `path` using the default pure-Rust decode codec.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_codec(path, oodle::default_codec())
    }

    /// Open with an explicit codec backend.
    pub fn open_with_codec(path: impl AsRef<Path>, codec: Box<dyn OodleCodec>) -> Result<Self> {
        let mut file = File::open(path.as_ref())?;
        let len = file.metadata()?.len();
        if len < FOOTER_LEN {
            return Err(IoStoreError::Truncated("file shorter than pak footer"));
        }
        file.seek(SeekFrom::Start(len - FOOTER_LEN))?;
        let mut footer = vec![0u8; FOOTER_LEN as usize];
        file.read_exact(&mut footer)?;

        // The footer was read whole, so these reads are in bounds; they are
        // checked all the same.
        let footer_short = |_| IoStoreError::Truncated("pak footer");
        let rd_u32 = |o: usize| slice::u32_at(&footer, o, Endian::Le).map_err(footer_short);
        let rd_u64 = |o: usize| slice::u64_at(&footer, o, Endian::Le).map_err(footer_short);

        if rd_u32(17)? != PAK_MAGIC {
            return Err(IoStoreError::Pak("not a .pak (bad footer magic)".to_owned()));
        }
        let version = rd_u32(21)?;
        if !(MIN_VERSION..=MAX_VERSION).contains(&version) {
            return Err(IoStoreError::Pak(format!(
                "unsupported pak version {version} (supported {MIN_VERSION}..={MAX_VERSION})"
            )));
        }
        if slice::u8_at(&footer, 16).map_err(footer_short)? != 0 {
            return Err(IoStoreError::Encrypted);
        }
        let idx_off = rd_u64(25)?;
        let idx_size = rd_u64(33)?;
        let methods: Vec<String> = (0..MAX_METHODS)
            .map(|i| {
                let s = slice::bytes(&footer, 61 + i * METHOD_NAME_LEN, METHOD_NAME_LEN).map_err(footer_short)?;
                let text = s.split(|&b| b == 0).next().unwrap_or_default();
                Ok(String::from_utf8_lossy(text).to_string())
            })
            .collect::<Result<Vec<String>>>()?
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect();

        if idx_off.saturating_add(idx_size) > len {
            return Err(IoStoreError::Truncated("pak index past end of file"));
        }
        file.seek(SeekFrom::Start(idx_off))?;
        let mut idx = vec![0u8; idx_size as usize];
        file.read_exact(&mut idx)?;

        let mut c = Cur::new(&idx);
        let mount = c.fstring()?;
        let _num_entries = c.i32()?;
        let _path_hash_seed = c.u64()?;
        if c.i32()? != 0 {
            // Path-hash index: offset, size, hash. Redundant with the full
            // directory index, which we prefer because it keeps real names.
            c.u64()?;
            c.u64()?;
            c.take(20)?;
        }
        let (mut fd_off, mut fd_size) = (0u64, 0u64);
        if c.i32()? != 0 {
            fd_off = c.u64()?;
            fd_size = c.u64()?;
            c.take(20)?;
        }
        let enc_len = usize::try_from(c.i32()?).map_err(|_| IoStoreError::Truncated("negative pak encoded-entry length"))?;
        let encoded = c.take(enc_len)?.to_vec();

        if fd_size == 0 {
            return Err(IoStoreError::Truncated("pak has no full directory index"));
        }
        if fd_off.saturating_add(fd_size) > len {
            return Err(IoStoreError::Truncated("pak directory index past end of file"));
        }
        file.seek(SeekFrom::Start(fd_off))?;
        let mut fd = vec![0u8; fd_size as usize];
        file.read_exact(&mut fd)?;

        let mut d = Cur::new(&fd);
        let ndirs = d.i32()?;
        let mut files = Vec::new();
        let mut by_path = HashMap::new();
        for _ in 0..ndirs {
            let dir = d.fstring()?;
            let nfiles = d.i32()?;
            for _ in 0..nfiles {
                let name = d.fstring()?;
                // `FPakEntryLocation`: non-negative is an offset into the
                // encoded blob. `i32::MIN` is a delete record and anything else
                // negative indexes the separate list of entries UE could not
                // encode, which this reader does not parse; cast to an offset,
                // either would list a file that cannot be read. Both are left
                // out.
                let Ok(at) = usize::try_from(d.i32()?) else {
                    continue;
                };
                let path = format!("{dir}{name}");
                let path = path.trim_start_matches('/').to_string();
                let mounted_path = normalize_mount(&mount, &path);
                by_path.insert(mounted_path.clone(), files.len());
                by_path.entry(path.clone()).or_insert(files.len());
                files.push(PakFile { path, mounted_path, encoded_at: at });
            }
        }

        Ok(Self { file, mount, methods, codec, files, by_path, encoded })
    }

    /// The container's mount point, as recorded in the index.
    pub fn mount_point(&self) -> &str {
        &self.mount
    }

    /// Compression method names this container uses, in footer order.
    pub fn methods(&self) -> &[String] {
        &self.methods
    }

    /// Every file in the directory index.
    pub fn files(&self) -> &[PakFile] {
        &self.files
    }

    /// Whether `path` resolves, by either mounted or container-relative name.
    pub fn contains(&self, path: &str) -> bool {
        self.by_path.contains_key(path)
    }

    /// Decompressed size of `path` without reading its payload.
    pub fn uncompressed_len(&self, path: &str) -> Result<u64> {
        Ok(self.entry(path)?.uncompressed_size)
    }

    fn lookup(&self, path: &str) -> Result<&PakFile> {
        self.by_path
            .get(path)
            .and_then(|&i| self.files.get(i))
            .ok_or_else(|| IoStoreError::NotFound(path.to_string()))
    }

    fn entry(&self, path: &str) -> Result<PakEntry> {
        decode_entry(&self.encoded, self.lookup(path)?.encoded_at)
    }

    /// Read and decompress one file. `path` may be either the mounted path or
    /// the container-relative one.
    pub fn read(&mut self, path: &str) -> Result<Vec<u8>> {
        let entry = self.entry(path)?;
        self.read_entry(&entry, 0..entry.uncompressed_size)
    }

    /// Bytes `range` of the unpacked file; only the compression blocks it
    /// touches are read. An end past the file is an error.
    pub fn read_range(&mut self, path: &str, range: Range<u64>) -> Result<Vec<u8>> {
        let entry = self.entry(path)?;
        self.read_entry(&entry, range)
    }

    fn read_entry(&mut self, entry: &PakEntry, range: Range<u64>) -> Result<Vec<u8>> {
        // Every size here is an index word, so the payload is checked against
        // the file before anything is allocated for it.
        let data_at = entry
            .offset
            .checked_add(entry_header_len(entry.method, entry.blocks.len()))
            .ok_or(IoStoreError::Truncated("pak entry offset overflows"))?;
        let file_len = self.file.metadata()?.len();
        if data_at.checked_add(entry.size).is_none_or(|end| end > file_len) {
            return Err(IoStoreError::Truncated("pak entry past end of file"));
        }
        if entry.method == 0 {
            check_range(entry, &range)?;
            return read_at(&mut self.file, data_at + range.start, range.end - range.start);
        }
        let method = self
            .methods
            .get((entry.method as usize).wrapping_sub(1))
            .ok_or(IoStoreError::Truncated("compression method index out of range"))?;
        decode_blocks(&*self.codec, method, &mut self.file, data_at, entry, range)
    }
}

fn check_range(entry: &PakEntry, range: &Range<u64>) -> Result<()> {
    if range.start > range.end || range.end > entry.uncompressed_size {
        return Err(IoStoreError::Truncated("pak range past the end of its file"));
    }
    Ok(())
}

/// An empty buffer with room for `len` bytes. The decoded sizes are the index's
/// word and are not bounded by the payload, so it is reserved fallibly: a
/// corrupt size is an error rather than an allocation failure that aborts.
fn reserve(len: u64) -> Result<Vec<u8>> {
    let mut buffer = Vec::new();
    usize::try_from(len)
        .ok()
        .and_then(|len| buffer.try_reserve_exact(len).ok())
        .ok_or(IoStoreError::Truncated("pak entry's decoded size cannot be allocated"))?;
    Ok(buffer)
}

fn read_at(input: &mut (impl Read + Seek), at: u64, len: u64) -> Result<Vec<u8>> {
    input.seek(SeekFrom::Start(at))?;
    let mut bytes = reserve(len)?;
    bytes.resize(len as usize, 0);
    input.read_exact(&mut bytes)?;
    Ok(bytes)
}

/// Decompress bytes `range` of a compressed entry's file out of its payload,
/// which begins at `data_at` of `input`: the blocks the range touches, read and
/// decoded one after the other. The blocks together must produce exactly the
/// entry's size.
fn decode_blocks(codec: &dyn OodleCodec, method: &str, input: &mut (impl Read + Seek), data_at: u64, entry: &PakEntry, range: Range<u64>) -> Result<Vec<u8>> {
    check_range(entry, &range)?;
    // Single-block entries encode no block size; the block covers the whole
    // payload, so the uncompressed length is the output size.
    let block_len = if entry.block_size != 0 { u64::from(entry.block_size) } else { entry.uncompressed_size };
    let expected = if block_len == 0 { 0 } else { entry.uncompressed_size.div_ceil(block_len) };
    let found = entry.blocks.len() as u64;
    if found > expected {
        return Err(IoStoreError::Truncated("pak entry has more blocks than its size covers"));
    }
    if found < expected {
        return Err(IoStoreError::Truncated("pak entry's blocks decode short of its size"));
    }

    let past_payload = || IoStoreError::Truncated("pak block past payload");
    let mut out = reserve(range.end - range.start)?;
    let mut block_from = 0u64;
    for &(start, size) in &entry.blocks {
        // The part of the unpacked file this block is.
        let from = block_from;
        let to = from.saturating_add(block_len).min(entry.uncompressed_size);
        block_from = to;
        if to <= range.start || from >= range.end {
            continue;
        }
        let end = start.checked_add(size).ok_or_else(past_payload)?.min(entry.size);
        let src = read_at(input, data_at + start, end.checked_sub(start).ok_or_else(past_payload)?)?;
        let mut block = reserve(to - from)?;
        block.resize((to - from) as usize, 0);
        decompress_block(codec, method, &src, &mut block)?;
        let wanted = (range.start.max(from) - from) as usize..(range.end.min(to) - from) as usize;
        out.extend_from_slice(block.get(wanted).ok_or_else(past_payload)?);
    }
    Ok(out)
}

/// Decompress one block with whichever method the footer named.
fn decompress_block(
    codec: &dyn OodleCodec,
    method: &str,
    src: &[u8],
    dst: &mut [u8],
) -> Result<()> {
    if method.eq_ignore_ascii_case("oodle") {
        codec.decompress(src, dst)?;
        return Ok(());
    }
    if method.eq_ignore_ascii_case("zlib") {
        use std::io::Read as _;
        let mut z = flate2::read::ZlibDecoder::new(src);
        z.read_exact(dst)
            .map_err(|e| IoStoreError::Pak(format!("zlib block decode failed: {e}")))?;
        return Ok(());
    }
    if method.eq_ignore_ascii_case("zstd") {
        let mut d = ruzstd::StreamingDecoder::new(src)
            .map_err(|e| IoStoreError::Pak(format!("zstd block init failed: {e}")))?;
        use std::io::Read as _;
        d.read_exact(dst)
            .map_err(|e| IoStoreError::Pak(format!("zstd block decode failed: {e}")))?;
        return Ok(());
    }
    Err(IoStoreError::Pak(format!("unsupported pak compression method {method:?}")))
}

/// Open every `.pak` under `dir` and index them by mounted path, so a lookup can
/// span the whole set (a build splits its staged files across many chunks).
///
/// Which container wins a file several of them stage is the same answer
/// [`crate::iostore::world::World`] gives: containers are mounted in Unreal's
/// priority order ([`crate::iostore::world::compare_mount_paths`], patch `_P`
/// paks above base paks), the last provider is the active one, subfolders
/// such as `~mods` are searched, and paths match case-insensitively. A mod
/// that overrides media is heard, not the base game's copy.
pub struct PakSet {
    paks: Vec<PakArchive>,
    /// Lowercased mounted path -> (index into `paks`, the path as cooked).
    owner: BTreeMap<String, (usize, String)>,
}

/// A mounted path as [`PakSet`] keys it: forward slashes, lowercased.
fn pak_set_key(mounted_path: &str) -> String {
    mounted_path.replace('\\', "/").to_ascii_lowercase()
}

/// Record that container `index` provides `mounted_path`. Called in mount
/// order, so a later (higher-priority) container replaces an earlier one.
fn claim(owner: &mut BTreeMap<String, (usize, String)>, index: usize, mounted_path: &str) {
    owner.insert(pak_set_key(mounted_path), (index, mounted_path.to_owned()));
}

impl PakSet {
    /// Open all `.pak` files under `dir`, in mount order. Containers that fail
    /// to open (stub paks with no directory index, for instance) are skipped.
    pub fn open_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let mut paths = Vec::new();
        crate::iostore::world::collect_paks(dir.as_ref(), &mut paths)?;
        paths.sort_by(|a, b| crate::iostore::world::compare_mount_paths(a, b));

        let mut paks = Vec::new();
        let mut owner = BTreeMap::new();
        for p in paths {
            let Ok(pak) = PakArchive::open(&p) else { continue };
            let i = paks.len();
            for f in pak.files() {
                claim(&mut owner, i, &f.mounted_path);
            }
            paks.push(pak);
        }
        Ok(Self { paks, owner })
    }

    /// Number of containers successfully opened.
    pub fn len(&self) -> usize {
        self.paks.len()
    }

    /// Whether no containers were opened.
    pub fn is_empty(&self) -> bool {
        self.paks.is_empty()
    }

    /// Every distinct mounted path across the set, as the winning container
    /// spells it.
    pub fn paths(&self) -> impl Iterator<Item = &String> {
        self.owner.values().map(|(_, path)| path)
    }

    /// Whether any container provides `mounted_path` (case-insensitive).
    pub fn contains(&self, mounted_path: &str) -> bool {
        self.owner.contains_key(&pak_set_key(mounted_path))
    }

    /// Decompressed file size in the winning container.
    pub fn uncompressed_len(&self, mounted_path: &str) -> Result<u64> {
        let (index, cooked) = self.owner.get(&pak_set_key(mounted_path))
            .ok_or_else(|| IoStoreError::NotFound(mounted_path.to_owned()))?;
        self.paks.get(*index)
            .ok_or_else(|| IoStoreError::NotFound(mounted_path.to_owned()))?
            .uncompressed_len(cooked)
    }

    /// The container that wins `mounted_path` (case-insensitive), and the path
    /// as it spells it.
    fn provider(&mut self, mounted_path: &str) -> Result<(&mut PakArchive, String)> {
        let not_found = || IoStoreError::NotFound(mounted_path.to_string());
        let (index, cooked) = self.owner.get(&pak_set_key(mounted_path)).cloned().ok_or_else(not_found)?;
        let pak = self.paks.get_mut(index).ok_or_else(not_found)?;
        Ok((pak, cooked))
    }

    /// Read a file by mounted path (case-insensitive) from the container that
    /// wins it.
    pub fn read(&mut self, mounted_path: &str) -> Result<Vec<u8>> {
        let (pak, cooked) = self.provider(mounted_path)?;
        pak.read(&cooked)
    }

    /// [`PakArchive::read_range`] of a file by mounted path, as [`Self::read`]
    /// finds it.
    pub fn read_range(&mut self, mounted_path: &str, range: Range<u64>) -> Result<Vec<u8>> {
        let (pak, cooked) = self.provider(mounted_path)?;
        pak.read_range(&cooked, range)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A patch pak mounts above the base pak whatever their names sort to, and
    /// the later claim on a file wins, matched case-insensitively. Before, the
    /// set kept the first provider in lexical order, so a `_P` override of a
    /// media file played the base game's copy.
    #[test]
    fn a_patch_pak_wins_a_file_the_base_pak_also_stages() {
        let mut paths = vec![
            std::path::PathBuf::from("Paks/~mods/zzz_P.pak"),
            std::path::PathBuf::from("Paks/pakchunk0-Windows.pak"),
        ];
        paths.sort_by(|a, b| crate::iostore::world::compare_mount_paths(a, b));
        assert!(paths[0].ends_with("pakchunk0-Windows.pak"), "{paths:?}");

        let mut owner = BTreeMap::new();
        claim(&mut owner, 0, "Meteorite/Content/WwiseAudio/Media/1.wem");
        claim(&mut owner, 1, "meteorite/content/wwiseaudio/media/1.WEM");
        let (index, cooked) = &owner[&pak_set_key("Meteorite\\Content\\WwiseAudio\\Media\\1.wem")];
        assert_eq!(*index, 1, "the higher-priority container wins");
        assert_eq!(cooked, "meteorite/content/wwiseaudio/media/1.WEM");
    }

    #[test]
    fn mount_normalization_collapses_dot_dot() {
        // chunk0-style: mounted at the staging root.
        assert_eq!(
            normalize_mount("../../../", "Meteorite/Content/WwiseAudio/Media/43/1.wem"),
            "Meteorite/Content/WwiseAudio/Media/43/1.wem"
        );
        // Per-language chunks mount deeper, but must land on the same name.
        assert_eq!(
            normalize_mount("../../../Meteorite/Content/WwiseAudio/", "Media/German/17/2.wem"),
            "Meteorite/Content/WwiseAudio/Media/German/17/2.wem"
        );
    }

    fn zlib(bytes: &[u8]) -> Vec<u8> {
        use std::io::Write as _;
        let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        encoder.write_all(bytes).unwrap();
        encoder.finish().unwrap()
    }

    fn entry(raw: &[u8], uncompressed_size: u64, block_size: u32, blocks: Vec<(u64, u64)>) -> PakEntry {
        PakEntry { offset: 0, size: raw.len() as u64, uncompressed_size, method: 1, block_size, blocks }
    }

    /// The whole file of `entry`, whose payload is `raw`.
    fn decode_whole(raw: &[u8], entry: &PakEntry) -> Result<Vec<u8>> {
        decode_blocks(&*oodle::default_codec(), "zlib", &mut std::io::Cursor::new(raw), 0, entry, 0..entry.uncompressed_size)
    }

    /// A range of a file is that span of the whole file, wherever it lies
    /// between the blocks, and no other block is touched.
    #[test]
    fn a_range_is_the_same_span_of_the_whole_file() {
        let file: Vec<u8> = (0..10_000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8).collect();
        let packed: Vec<Vec<u8>> = file.chunks(4096).map(zlib).collect();
        let sizes: Vec<u32> = packed.iter().map(|block| block.len() as u32).collect();
        let stored_flags: u32 = (1 << 31) | (1 << 30);
        let packed_flags: u32 = stored_flags | (1 << 29) | (1 << 23) | (3 << 6) | (4096 >> 11);
        let stored_at = 7u32;
        let packed_at = stored_at + entry_header_len(0, 0) as u32 + file.len() as u32;
        let words = [stored_flags, stored_at, file.len() as u32, packed_flags, packed_at, file.len() as u32, sizes.iter().sum()];
        let encoded: Vec<u8> = words.iter().chain(&sizes).flat_map(|word| word.to_le_bytes()).collect();

        let mut bytes = vec![0u8; stored_at as usize + entry_header_len(0, 0) as usize];
        bytes.extend_from_slice(&file);
        bytes.resize(bytes.len() + entry_header_len(1, 3) as usize, 0);
        let first_block = bytes.len();
        bytes.extend(packed.concat());
        let path = std::env::temp_dir().join(format!("blamtags_pak_range-{}.pak", std::process::id()));
        let open = |bytes: &[u8]| {
            std::fs::write(&path, bytes).expect("write fixture");
            let named = |name: &str, encoded_at| PakFile { path: name.to_owned(), mounted_path: name.to_owned(), encoded_at };
            PakArchive {
                file: File::open(&path).expect("open fixture"),
                mount: String::new(),
                methods: vec!["Zlib".to_owned()],
                codec: oodle::default_codec(),
                files: vec![named("stored", 0), named("packed", 12)],
                by_path: HashMap::from([("stored".to_owned(), 0), ("packed".to_owned(), 1)]),
                encoded: encoded.clone(),
            }
        };

        let mut pak = open(&bytes);
        for name in ["stored", "packed"] {
            assert_eq!(pak.read(name).expect(name), file, "{name}");
            for span in [0..1usize, 4000..4200, 4096..8192, 1..9_999, 9_999..10_000, 5..5, 10_000..10_000] {
                let range = span.start as u64..span.end as u64;
                assert_eq!(pak.read_range(name, range).expect(name), &file[span.clone()], "{name} {span:?}");
            }
            assert!(pak.read_range(name, 9_999..10_001).is_err(), "{name}: past the end");
        }
        drop(pak);

        bytes[first_block..first_block + packed[0].len()].fill(0xFF);
        let mut damaged = open(&bytes);
        assert!(damaged.read("packed").is_err());
        assert_eq!(damaged.read_range("packed", 4096..10_000).expect("the first block is not needed"), &file[4096..]);
        drop(damaged);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn blocks_that_cover_less_than_the_entry_size_are_an_error_not_a_short_file() {
        let raw = zlib(&[1, 2, 3, 4]);
        let whole = entry(&raw, 4, 0, vec![(0, raw.len() as u64)]);
        assert_eq!(decode_whole(&raw, &whole).unwrap(), [1, 2, 3, 4]);
        // Two blocks of four promised, one present.
        let short = entry(&raw, 8, 4, vec![(0, raw.len() as u64)]);
        assert!(decode_whole(&raw, &short).is_err());
        // A surplus block past the size is refused too.
        let surplus = entry(&raw, 4, 4, vec![(0, raw.len() as u64), (0, raw.len() as u64)]);
        assert!(decode_whole(&raw, &surplus).is_err());
    }

    #[test]
    fn a_decoded_size_that_cannot_be_allocated_is_an_error_not_an_abort() {
        let raw = zlib(&[1, 2, 3, 4]);
        let huge = entry(&raw, u64::MAX / 2, 0, vec![(0, raw.len() as u64)]);
        assert!(decode_whole(&raw, &huge).is_err());
        let overflowing = entry(&raw, 4, 0, vec![(u64::MAX, 2)]);
        assert!(decode_whole(&raw, &overflowing).is_err());
    }

    #[test]
    fn a_take_whose_end_overflows_is_short_rather_than_a_panic() {
        let bytes = [0u8; 8];
        let mut cursor = Cur::new(&bytes);
        cursor.take(4).unwrap();
        assert!(cursor.take(usize::MAX).is_err());
    }

    /// A compressed two-block entry with every field written out (the
    /// escaped block size and 32-bit offset and sizes), cut at any length,
    /// is refused.
    #[test]
    fn an_encoded_entry_cut_at_any_length_is_refused() {
        let flags: u32 = (1 << 31) | (1 << 30) | (1 << 29) | (1 << 23) | (2 << 6) | 0x3F;
        let blob: Vec<u8> = [flags, 0x1_0000, 0x40, 0x2_0000, 0x900, 0x500, 0x400]
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect();
        let entry = decode_entry(&blob, 0).unwrap();
        assert_eq!((entry.offset, entry.uncompressed_size, entry.size, entry.block_size), (0x40, 0x2_0000, 0x900, 0x1_0000));
        assert_eq!(entry.blocks, [(0, 0x500), (0x500, 0x400)]);
        for length in 0..blob.len() {
            assert!(matches!(decode_entry(&blob[..length], 0), Err(IoStoreError::Truncated(_))), "cut to {length}");
        }
    }

    #[test]
    fn header_len_matches_observed_single_block_entry() {
        // Verified against a real chunk0 entry whose on-disk block start was
        // 73 — i.e. exactly the header length for one compressed block.
        assert_eq!(entry_header_len(1, 1), 73);
        // Stored entries carry no block array.
        assert_eq!(entry_header_len(0, 0), 53);
    }

    #[test]
    fn an_escaped_block_size_is_read_before_the_offset() {
        let flags = 0x3Fu32 | (1 << 31) | (1 << 30);
        let mut blob = flags.to_le_bytes().to_vec();
        blob.extend_from_slice(&(256u32 * 1024).to_le_bytes());
        blob.extend_from_slice(&100u32.to_le_bytes());
        blob.extend_from_slice(&50u32.to_le_bytes());
        let entry = decode_entry(&blob, 0).expect("decodes");
        assert_eq!(entry.block_size, 256 * 1024);
        assert_eq!(entry.offset, 100);
        assert_eq!(entry.uncompressed_size, 50);
    }

    #[test]
    fn an_unknown_compression_method_is_named_rather_than_called_truncated() {
        let codec = crate::iostore::container::oodle::default_codec();
        let error = decompress_block(&*codec, "lz4", &[0; 4], &mut [0; 4]).unwrap_err();
        let text = error.to_string();
        assert!(text.contains("lz4"), "{text}");
        assert!(!text.contains("truncated"), "{text}");
    }

    #[test]
    fn a_failed_zlib_block_keeps_the_decoder_error_text() {
        let codec = crate::iostore::container::oodle::default_codec();
        let error = decompress_block(&*codec, "zlib", &[0xff; 4], &mut [0; 4]).unwrap_err();
        assert!(matches!(error, IoStoreError::Pak(ref m) if m.starts_with("zlib block decode failed: ")), "{error}");
    }


    #[test]
    fn a_version_nine_pak_with_the_legacy_index_is_refused_rather_than_misread() {
        let mut footer = vec![0u8; FOOTER_LEN as usize];
        footer[17..21].copy_from_slice(&PAK_MAGIC.to_le_bytes());
        footer[21..25].copy_from_slice(&9u32.to_le_bytes());
        let path = std::env::temp_dir().join(format!("blamtags_pak_v9-{}.pak", std::process::id()));
        std::fs::write(&path, &footer).expect("write fixture");
        let result = PakArchive::open(&path);
        let _ = std::fs::remove_file(&path);
        match result {
            Err(IoStoreError::Pak(message)) => assert!(message.contains("version 9"), "{message}"),
            Err(other) => panic!("expected a pak version error, got {other}"),
            Ok(_) => panic!("a version 9 pak was accepted"),
        }
    }
}
