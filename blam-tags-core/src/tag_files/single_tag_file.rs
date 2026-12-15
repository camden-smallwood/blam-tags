//! Tag file: the outermost container. A tag file is a fixed-width
//! 64-byte [`TagFileHeader`] followed by a mandatory `tag!` stream
//! and up to three optional streams in fixed order: `want`
//! (dependency list), `info` (import info), `assd` (asset depot
//! storage).

use std::error::Error;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::error::TagReadError;
use crate::io::*;
use crate::io::atomic::{create_parent_dir, replace_file, replace_file_with_bytes, Commit};
use crate::tag_files::tag_group_layout::TagLayout;
use crate::tag_files::tag_files_dx9::ClassicEngine;
use crate::tag_files::tag_group_stream_runtime::TagStream;

/// Which on-disk container a [`TagFile`] uses — selects the write path.
/// Set at read time and round-tripped: a tag read as classic writes back
/// as classic, an MCC tag writes back as MCC.
#[derive(Debug, Clone)]
pub enum TagContainer {
    /// Extracted Halo 5 data and its original native metadata.
    ///
    /// Shared: the native bytes and relocation tables are only read after the
    /// tag is decoded (a save patches a copy of the bytes), so a cloned tag
    /// holds the same ones rather than a copy of the whole file.
    #[cfg(feature = "halo5")]
    Halo5(std::sync::Arc<crate::tag_files::single_tag_file_halo5::NativeTag>),
    /// MCC self-describing container (`tag!`/`blay`/`tgbl` chunks).
    Mcc,
    /// Classic (Halo CE / H2) flat tag — no embedded layout. Carries the
    /// [`ClassicEngine`] (byte order) and the original 64-byte header,
    /// preserved verbatim on write with only the checksum patched (the
    /// first 36 bytes can hold per-tag build strings).
    Classic {
        engine: ClassicEngine,
        header: Vec<u8>,
    },
}

/// Fixed 64-byte preamble at the start of every tag file.
///
/// Layout: `pad[36] + build_version + build_number + version +
/// group_tag + group_version + checksum + signature`.
#[derive(Debug, Clone)]
pub struct TagFileHeader {
    /// 36 bytes (9 × u32) of zero padding. Preserved verbatim — no
    /// semantic meaning observed.
    pub pad: [u8; 36],
    /// Authoring-toolset build version.
    pub build_version: i32,
    /// Authoring-toolset build number.
    pub build_number: i32,
    /// Tag-file format version (C++: `single_tag_file_version`).
    /// Distinct from `group_version` and from the per-blay layout
    /// version.
    pub version: u32,
    /// 4-byte tag group (e.g. `b"scnr"` for scenario). BE-packed u32
    /// matching the convention used for chunk signatures.
    pub group_tag: u32,
    pub group_version: u32,
    pub checksum: u32,
    /// Always `b"BLAM"`. Used to validate that this is a tag file.
    pub signature: u32,
}

impl TagFileHeader {
    /// Read the fixed 64-byte header. Returns an error (rather than
    /// panicking) when the `BLAM` signature doesn't match, so callers
    /// walking directories full of non-tag files can filter them out
    /// cleanly.
    pub fn read<R: Seek + Read>(
        reader: &mut std::io::BufReader<R>,
        endian: Endian,
    ) -> Result<Self, TagReadError> {
        let pad = read_u8_array(reader)?;
        let build_version = read_u32(reader, endian)? as i32;
        let build_number = read_u32(reader, endian)? as i32;
        let version = read_u32(reader, endian)?;
        let group_tag = read_u32(reader, endian)?;
        let group_version = read_u32(reader, endian)?;
        let checksum = read_u32(reader, endian)?;
        let signature_offset = reader.stream_position()?;
        let signature = read_u32(reader, endian)?;
        if signature != u32::from_be_bytes(*b"BLAM") {
            return Err(TagReadError::BadChunkSignature {
                offset: signature_offset,
                expected: *b"BLAM",
                got: signature.to_be_bytes(),
            });
        }

        Ok(Self {
            pad,
            build_version,
            build_number,
            version,
            group_tag,
            group_version,
            checksum,
            signature,
        })
    }

    /// Read only the 64-byte header of a tag file on disk, and the byte order
    /// it is written in.
    ///
    /// For a caller choosing *between* many tag files rather than opening one.
    /// Everything the choice usually turns on — group, generation, byte order —
    /// is in these 64 bytes, and parsing the rest of the file to reach them is
    /// what makes such a scan cost the size of the corpus instead of the size of
    /// the question. Measured: sifting Halo Reach's 10,675 shipped bitmaps by
    /// full parse reads 6.4 GB and takes ~29 seconds; by header, 683 KB.
    ///
    /// Fails on anything without a `BLAM` signature, which includes every
    /// classic (Halo CE / Halo 2) tag — those carry their signature elsewhere
    /// and have no MCC header to read.
    pub fn peek<P: AsRef<Path>>(path: P) -> Result<(Self, Endian), TagReadError> {
        let mut file = std::fs::File::open(path.as_ref())?;
        let mut bytes = [0u8; 64];
        file.read_exact(&mut bytes)?;
        let Some(endian) = signature_endian(&bytes) else {
            let got = &bytes[60..64];
            return Err(TagReadError::BadChunkSignature {
                offset: 60,
                expected: *b"BLAM",
                got: [got[0], got[1], got[2], got[3]],
            });
        };
        let mut reader = std::io::BufReader::new(std::io::Cursor::new(&bytes[..]));
        Ok((Self::read(&mut reader, endian)?, endian))
    }

    /// What kind of tag file a file's first 64 bytes start, and its group
    /// where the header names it; `None` for bytes that start no tag file.
    ///
    /// [`Self::peek`] for a caller sorting files rather than reading one:
    /// classic (Halo CE / Halo 2) and Halo 5 tags are told apart here too,
    /// where `peek` fails on them. A Halo 5 tag names its group by its file
    /// extension only, so its kind carries none.
    pub fn kind_of(bytes: &[u8; 64]) -> Option<TagFileKind> {
        #[cfg(feature = "halo5")]
        if crate::tag_files::single_tag_file_halo5::looks_like_halo5(bytes) {
            return Some(TagFileKind::Halo5);
        }
        if let Some((classic, engine)) = crate::tag_files::tag_files_dx9::ClassicHeader::parse(bytes) {
            return Some(TagFileKind::Classic { group_tag: u32::from_be_bytes(classic.group_tag), engine });
        }
        let endian = signature_endian(bytes)?;
        let group = [bytes[48], bytes[49], bytes[50], bytes[51]];
        let group_tag = match endian {
            Endian::Le => u32::from_le_bytes(group),
            Endian::Be => u32::from_be_bytes(group),
        };
        Some(TagFileKind::Mcc { group_tag, endian })
    }

    /// Write this header. Mirrors `TagFileHeader::read`: fixed 64-byte
    /// layout with `pad[36] + build_version + build_number + version +
    /// group_tag + group_version + checksum + signature`.
    pub fn write<W: Write>(&self, writer: &mut W) -> std::io::Result<()> {
        writer.write_all(&self.pad)?;
        writer.write_all(&(self.build_version as u32).to_le_bytes())?;
        writer.write_all(&(self.build_number as u32).to_le_bytes())?;
        writer.write_all(&self.version.to_le_bytes())?;
        writer.write_all(&self.group_tag.to_le_bytes())?;
        writer.write_all(&self.group_version.to_le_bytes())?;
        writer.write_all(&self.checksum.to_le_bytes())?;
        writer.write_all(&self.signature.to_le_bytes())?;
        Ok(())
    }
}

/// The byte order an MCC tag file's header signature says: the signature is
/// stored big-endian, so the bytes on disk spell `BLAM` in a big-endian file
/// and `MALB` in a little-endian one. That is the same discrimination
/// `TagFile::read` makes, and the only one available before any field has
/// been interpreted.
fn signature_endian(bytes: &[u8; 64]) -> Option<Endian> {
    match &bytes[60..64] {
        b"MALB" => Some(Endian::Le),
        b"BLAM" => Some(Endian::Be),
        _ => None,
    }
}

/// The kinds of tag file [`TagFileHeader::kind_of`] tells apart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TagFileKind {
    /// An MCC self-describing tag file, in its byte order.
    Mcc { group_tag: u32, endian: Endian },
    /// A classic (Halo CE / Halo 2) tag file, which needs its group's layout
    /// to read.
    Classic { group_tag: u32, engine: ClassicEngine },
    /// An extracted Halo 5 tag, whose group is its file extension.
    #[cfg(feature = "halo5")]
    Halo5,
}

/// [`TagFile::unsaveable_reason`]'s answer for a tag read out of a monolithic
/// build. Public so a caller that knows a tag's origin by other means can give
/// the same refusal.
pub const MONOLITHIC_UNSAVEABLE_REASON: &str = "Tags in a monolithic build are read-only — edits \
     stay in this session and are lost when the tag is closed";

/// [`TagFile::unsaveable_reason`]'s answer for a big-endian MCC tag.
pub const BIG_ENDIAN_UNSAVEABLE_REASON: &str = "Only little-endian MCC tags can be saved — edits \
     to this big-endian tag stay in this session";

/// A fully parsed tag file.
///
/// Structure on disk: `header` (64 bytes), then `tag_stream` (mandatory,
/// `tag!` chunk), then zero-or-one of each optional stream in this
/// fixed order: `dependency_list_stream` (`want`), `import_info_stream`
/// (`info`), `asset_depot_storage_stream` (`assd`). Missing optional
/// streams simply end the file.
///
/// `Clone` copies the tag in memory, keeping everything a byte round trip
/// through [`TagFile::write_to_bytes`] and [`TagFile::read_from_bytes`] would
/// lose (whether it came from a monolithic build, its read warnings, a
/// hydrated resource's xsync state) and costing no serialization. The clone
/// writes the same bytes as the original, and an edit to one never reaches
/// the other.
#[derive(Debug, Clone)]
pub struct TagFile {
    pub header: TagFileHeader,
    /// On-disk container format. Determines how [`TagFile::write`]
    /// serializes — MCC chunks vs classic flat bytes.
    pub container: TagContainer,
    /// Wire byte order detected on read (LE for PC/MCC, BE for Xbox
    /// 360 / legacy debug builds). Field values are decoded with it. Writing
    /// does not convert: an MCC tag is always written little-endian, so a
    /// big-endian MCC tag is refused by [`TagFile::write_to_bytes`] rather than
    /// written with little-endian chunks around big-endian field bytes.
    /// Classic tags carry their own engine's byte order and are unaffected.
    pub endian: Endian,
    /// The `tag!` stream — carries the tag's main payload. Access
    /// the root via [`TagFile::root`] / [`TagFile::root_mut`].
    pub tag_stream: TagStream,
    /// The optional `want` stream — lists tag dependencies resolved at
    /// build time. Access via [`TagFile::dependency_list`] /
    /// [`TagFile::dependency_list_mut`].
    pub dependency_list_stream: Option<TagStream>,
    /// The optional `info` stream — import / source metadata. Access
    /// via [`TagFile::import_info`] / [`TagFile::import_info_mut`].
    pub import_info_stream: Option<TagStream>,
    /// The optional `assd` stream — asset depot storage (tag-editor
    /// icon pixel data). Zero presence in the observed H3/Reach
    /// corpus, but ManagedBlam registers a schema for it so we
    /// round-trip it faithfully when it does appear.
    pub asset_depot_storage_stream: Option<TagStream>,
    /// Whether this tag was read out of a monolithic tag build
    /// ([`crate::monolithic::MonolithicCache::read_tag`]). Such a tag's path
    /// names an entry in the build, not a file, and the build has no writer,
    /// so [`TagFile::unsaveable_reason`] refuses to save it anywhere.
    pub from_monolithic_build: bool,
    /// Problems found while reading that did not stop the tag from loading,
    /// in plain sentences — e.g. a monolithic build's mesh whose GPU buffers
    /// would not decode into author geometry. See [`TagFile::read_warnings`].
    pub read_warnings: Vec<String>,
}

impl TagFile {
    /// Create a fresh tag file from a JSON schema dumped by
    /// `halo3_dump_tag_definitions_json.py`. The resulting file
    /// has:
    ///
    /// - A header with `group_tag` / `group_version` pulled from the
    ///   schema, `signature = b"BLAM"`, `build_version` / `build_number` /
    ///   `version` set to the profile's editing-kit generation where it is
    ///   known (zero otherwise), and the pad and checksum zeroed.
    /// - A `tag!` stream whose layout matches the schema and whose
    ///   root block contains one default element (nested blocks empty,
    ///   block indices and tag_references NONE, string_ids empty,
    ///   api_interops reset).
    /// - No `want` / `info` streams.
    ///
    /// Fails if the schema JSON doesn't parse or any struct's
    /// computed size doesn't match the schema's stated size
    /// (both surfaced as `blam_tags::TagSchemaError`), and for Halo 5
    /// Guardians' definitions, whose tags are only edited, never created.
    pub fn new<P: AsRef<Path>>(schema_path: P) -> Result<Self, Box<dyn Error>> {
        let schema_path = schema_path.as_ref();
        // A Halo 5 tag is a native ucsh file read with the original bytes it
        // patches on save; a fresh one has none, and would save as MCC.
        if schema_profile_names(schema_path).iter().any(|game| game == HALO5_GAME) {
            return Err(format!(
                "{}: new Halo 5 tags cannot be created; Halo 5 tags are edited from extracted ucsh files",
                schema_path.display()
            )
            .into());
        }
        let (layout, meta) = TagLayout::from_json_with_meta(schema_path)?;
        let tag_stream = TagStream::new_default(layout);
        let header = TagFileHeader {
            pad: [0u8; 36],
            build_version: 0,
            build_number: 0,
            version: 0,
            group_tag: meta.tag,
            group_version: meta.version,
            checksum: 0,
            signature: u32::from_be_bytes(*b"BLAM"),
        };
        let mut tag = Self {
            header,
            container: TagContainer::Mcc,
            endian: Endian::Le,
            tag_stream,
            dependency_list_stream: None,
            import_info_stream: None,
            asset_depot_storage_stream: None,
            from_monolithic_build: false,
            read_warnings: Vec::new(),
        };
        // The root element is a new element like any other: Guerilla's has its
        // block indices and empty references at NONE, not the zero-fill.
        crate::tag_files::tag_groups::default_new_element_fields(tag.root_mut());
        // Stamp the generation the profile's kit expects. The header's `version`
        // has to agree with the one the embedded layout carries — the engine
        // accepts an identifier only when exactly one of "build is -1" and "guid
        // is set" holds, and `TagLayout::from_json` writes -1 and a guid. The
        // table lives in `convert` and is deliberately not repeated here; a
        // profile it does not know leaves the header zeroed, as before.
        for game in schema_profile_names(schema_path) {
            if apply_editing_kit_mcc_header(&mut tag, &game).is_ok() {
                break;
            }
        }
        Ok(tag)
    }

    /// Assemble a [`TagFile`] from an already-built header + tag stream,
    /// with no optional streams. Used by the classic (Halo CE / H2)
    /// reader in [`crate::tag_files::tag_files_dx9`], which synthesizes the layout from a
    /// JSON def rather than an embedded `blay` chunk.
    pub fn from_parts(
        header: TagFileHeader,
        container: TagContainer,
        endian: Endian,
        tag_stream: TagStream,
    ) -> Self {
        Self {
            header,
            container,
            endian,
            tag_stream,
            dependency_list_stream: None,
            import_info_stream: None,
            asset_depot_storage_stream: None,
            from_monolithic_build: false,
            read_warnings: Vec::new(),
        }
    }

    /// Open `path` and parse a complete tag file. The read asserts that
    /// the file ends exactly at the last consumed stream, so trailing
    /// garbage surfaces as [`TagReadError::ChunkSizeMismatch`].
    ///
    /// The whole file is read into memory first. The parser asks for its
    /// stream position several times per chunk, and on a file-backed reader
    /// each ask is an `lseek` syscall — parsing through one measured 5× slower
    /// than parsing the same bytes from memory.
    pub fn read<P: AsRef<Path>>(path: P) -> Result<Self, TagReadError> {
        Self::read_from_bytes(&std::fs::read(path)?)
    }

    /// Read only the optional dependency-list (`want`) stream from a tag file.
    /// Returns `Ok(None)` when the tag has no dependency-list stream.
    ///
    /// This intentionally skips the main `tag!` payload, which is useful for
    /// indexing references across very large tag folders.
    pub fn read_dependency_references<P: AsRef<Path>>(
        path: P,
    ) -> Result<Option<Vec<(u32, String)>>, TagReadError> {
        let mut reader = std::io::BufReader::with_capacity(64 * 1024, std::fs::File::open(path)?);
        reader.seek(SeekFrom::End(0))?;
        let tag_file_size = reader.stream_position()?;
        reader.seek(SeekFrom::Start(0))?;

        let mut fixed_header = [0u8; 64];
        if tag_file_size >= fixed_header.len() as u64 {
            reader.read_exact(&mut fixed_header)?;
            reader.seek(SeekFrom::Start(0))?;
            if crate::tag_files::tag_files_dx9::ClassicHeader::parse(&fixed_header).is_some() {
                return Ok(None);
            }
            // A Halo 5 tag has no dependency-list stream either, and no
            // `BLAM` header to find one by: answered as "none" like a classic
            // tag, so a caller falls back to reading it whole instead of
            // taking the error as an unreadable tag.
            #[cfg(feature = "halo5")]
            if crate::tag_files::single_tag_file_halo5::looks_like_halo5(&fixed_header) {
                return Ok(None);
            }
        }

        let endian = detect_endian(&mut reader, tag_file_size)?;
        let _header = TagFileHeader::read(&mut reader, endian)?;

        let tag_chunk_header = read_chunk_header(&mut reader, endian)?;
        if tag_chunk_header.signature != u32::from_be_bytes(*b"tag!") {
            return Ok(None);
        }
        if tag_chunk_header.version != 0 {
            return Err(TagReadError::BadChunkVersion {
                chunk: "tag stream",
                version: tag_chunk_header.version,
            });
        }
        // Skip the tag stream by its INNER chunk sizes, not the outer size:
        // MCC's current tool.exe leaves recompiled render_method_definitions
        // with an outer size short of the content it wrote (see the tolerant
        // check in `TagStream::read`), and a stale-size seek here lands
        // mid-`tgst` and misreads the next stream's signature.
        for expected in [*b"blay", *b"bdat"] {
            let offset = reader.stream_position()?;
            let header = read_chunk_header(&mut reader, endian)?;
            if header.signature != u32::from_be_bytes(expected) {
                return Err(TagReadError::BadChunkSignature {
                    offset,
                    expected,
                    got: header.signature.to_be_bytes(),
                });
            }
            let payload = reader.stream_position()?;
            reader.seek(SeekFrom::Start(payload + u64::from(header.size)))?;
        }

        while reader.stream_position()? != tag_file_size {
            let chunk_header_offset = reader.stream_position()?;
            let chunk_signature = read_u32(&mut reader, endian)?;
            reader.seek(SeekFrom::Start(chunk_header_offset))?;
            match &chunk_signature.to_be_bytes() {
                b"want" => {
                    let stream = TagStream::read(chunk_signature, &mut reader, endian, tag_file_size)?;
                    let Some(root) = crate::tag_files::tag_groups::stream_root(&stream) else {
                        return Ok(Some(Vec::new()));
                    };
                    let mut refs = Vec::new();
                    collect_tag_references(&root, &mut refs);
                    return Ok(Some(refs));
                }
                b"info" | b"assd" => {
                    let chunk_header = read_chunk_header(&mut reader, endian)?;
                    let payload_start = reader.stream_position()?;
                    reader.seek(SeekFrom::Start(
                        payload_start + u64::from(chunk_header.size),
                    ))?;
                }
                signature => {
                    return Err(TagReadError::UnknownSubChunkSignature {
                        context: "tag-file top-level",
                        signature: *signature,
                    });
                }
            }
        }

        Ok(None)
    }

    /// Parse a complete tag file from an in-memory byte slice. Useful for
    /// fuzzing, in-memory tag manipulation, and embedding tag bytes in
    /// archives.
    pub fn read_from_bytes(bytes: &[u8]) -> Result<Self, TagReadError> {
        Self::read_from(std::io::BufReader::new(std::io::Cursor::new(bytes)))
    }

    fn read_from<R: Read + Seek>(mut reader: std::io::BufReader<R>) -> Result<Self, TagReadError> {
        // Get the size of the file
        reader.seek(SeekFrom::End(0))?;
        let tag_file_size = reader.stream_position()?;
        reader.seek(SeekFrom::Start(0))?;

        // Detect endian by reading the BLAM signature at offset 60 in
        // both orientations. Mirrors TagTool's DetectEndianFormat.
        let endian = detect_endian(&mut reader, tag_file_size)?;

        // Read the tag file header
        let header = TagFileHeader::read(&mut reader, endian)?;

        // The 'tag!' chunk contains the tag stream
        let tag_stream = TagStream::read(u32::from_be_bytes(*b"tag!"), &mut reader, endian, tag_file_size)?;
        // `root()` hands out the root block's first element; a tag without
        // one is refused here rather than panicking there.
        if tag_stream.data.elements.is_empty() {
            return Err(TagReadError::EmptyRootBlock);
        }

        let mut dependency_list_stream = None;
        let mut import_info_stream = None;
        let mut asset_depot_storage_stream = None;

        // Check if there are any 'want' / 'info' / 'assd' chunks
        while reader.stream_position()? != tag_file_size {
            let chunk_header_offset = reader.stream_position()?;
            let chunk_signature = read_u32(&mut reader, endian)?;
            reader.seek(SeekFrom::Start(chunk_header_offset))?;

            match &chunk_signature.to_be_bytes() {
                b"want" => {
                    if dependency_list_stream.is_some() {
                        return Err(TagReadError::DuplicateOptionalStream { signature: *b"want" });
                    }
                    dependency_list_stream = Some(TagStream::read(chunk_signature, &mut reader, endian, tag_file_size)?);
                }

                b"info" => {
                    if import_info_stream.is_some() {
                        return Err(TagReadError::DuplicateOptionalStream { signature: *b"info" });
                    }
                    import_info_stream = Some(TagStream::read(chunk_signature, &mut reader, endian, tag_file_size)?);
                }

                b"assd" => {
                    if asset_depot_storage_stream.is_some() {
                        return Err(TagReadError::DuplicateOptionalStream { signature: *b"assd" });
                    }
                    asset_depot_storage_stream = Some(TagStream::read(chunk_signature, &mut reader, endian, tag_file_size)?);
                }

                signature => {
                    return Err(TagReadError::UnknownSubChunkSignature {
                        context: "tag-file top-level",
                        signature: *signature,
                    });
                }
            }
        }

        if reader.stream_position()? != tag_file_size {
            return Err(TagReadError::ChunkSizeMismatch {
                chunk: "tag file",
                started_at: 0,
                ended_at: reader.stream_position()?,
                expected_end: tag_file_size,
            });
        }

        Ok(Self {
            header,
            container: TagContainer::Mcc,
            endian,
            tag_stream,
            dependency_list_stream,
            import_info_stream,
            asset_depot_storage_stream,
            from_monolithic_build: false,
            read_warnings: Vec::new(),
        })
    }

    /// Write this tag file to `path`. Mirrors `TagFile::read`: file
    /// header, then `tag!` stream, then any attached `want`, `info`,
    /// `assd` streams in that fixed order.
    ///
    /// The whole file is encoded first, then written to a temp file beside
    /// `path`, flushed and synced, and only then committed over `path`
    /// ([`crate::io::atomic::replace_file`], copying over as the tag save
    /// always has: see [`Commit::CopyOver`]). An encode that fails (a
    /// big-endian tag, a value that will not serialize) or a write that fails
    /// (a full disk) leaves what was there alone. Unlike
    /// [`Self::write_atomic`], the temp file is not read back first, and the
    /// header checksum is written as it is held.
    pub fn write<P: AsRef<Path>>(&self, path: P) -> std::io::Result<()> {
        let bytes = self.write_to_bytes()?;
        replace_file_with_bytes(path.as_ref(), &bytes, Commit::CopyOver)
    }

    /// Write to a temporary file, verify it can be parsed again, then replace
    /// `path` only once verification succeeds. Leaves the original untouched on
    /// any failure (a bad encode never clobbers the tag already on disk).
    ///
    /// Unlike [`Self::write`] and [`Self::write_to_bytes`], an MCC tag saved
    /// here gets the live-reload checksum at header offset 56: a CRC over the
    /// written `tag!` stream, which the running game compares to notice an
    /// edited tag. The other two keep [`Self::header`]`.checksum` as it is, so
    /// a read and write round-trips byte for byte.
    pub fn write_atomic<P: AsRef<Path>>(&self, path: P) -> std::io::Result<()> {
        // Encoded before the temp file exists, so a refused encode leaves
        // nothing behind.
        let bytes = self.write_atomic_bytes()?;
        self.write_atomic_from_bytes(path, &bytes)
    }

    /// [`Self::write_atomic`] with the bytes already encoded, for a caller
    /// that encoded the tag to check it before writing (a conversion refusing
    /// a pair before either file lands) and should not encode it again.
    ///
    /// `bytes` must be what [`Self::write_atomic_bytes`] returned for this
    /// tag as it is now; the temp file is still read back the way this tag's
    /// container is read and refused, leaving `path` alone, if that fails.
    pub fn write_atomic_from_bytes<P: AsRef<Path>>(&self, path: P, bytes: &[u8]) -> std::io::Result<()> {
        create_parent_dir(path.as_ref())?;
        // The freshly written temp file must parse before it replaces the
        // original: a bad encode must never clobber the user's tag on disk.
        replace_file(
            path.as_ref(),
            Commit::CopyOver,
            |writer| writer.write_all(bytes),
            |temp_path| self.verify_saved(temp_path),
        )
    }

    /// Read a just-saved file back the way it will be read next time, and
    /// refuse it if that fails.
    fn verify_saved(&self, temp_path: &Path) -> std::io::Result<()> {
        if let TagContainer::Classic { engine, .. } = self.container {
            let bytes = std::fs::read(temp_path)?;
            crate::tag_files::tag_files_dx9::ClassicHeader::parse(&bytes).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "saved classic tag failed verification: invalid classic header",
                )
            })?;
            crate::tag_files::tag_files_dx9::read_classic_body(&bytes[64..], &self.tag_stream.layout, engine)
                .map_err(|error| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        format!("saved classic tag failed verification: {error}"),
                    )
                })?;
        } else if self.is_halo5() {
            #[cfg(feature = "halo5")]
            crate::tag_files::single_tag_file_halo5::read_halo5_tag_file(
                &std::fs::read(temp_path)?,
                self.tag_stream.layout.clone(),
                self.header.group_tag,
            )
            .map_err(std::io::Error::other)?;
        } else {
            Self::read(temp_path).map_err(|error| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("saved tag failed verification: {error}"),
                )
            })?;
        }
        Ok(())
    }

    /// The MCC writer emits little-endian chunk headers and copies field bytes as
    /// they are held, so a big-endian tag would come out as a file whose header
    /// says little-endian around big-endian values — it reads back as garbage.
    /// Both write paths have to say so: `write_atomic_bytes` builds the MCC
    /// container itself rather than going through `write_to_bytes`, and skipping
    /// the check there meant the atomic save wrote the exact file the refusal
    /// exists to stop.
    fn refuse_big_endian(&self) -> std::io::Result<()> {
        if self.endian == Endian::Be {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "a big-endian (Xbox 360) MCC tag cannot be written: the writer emits little-endian tags only",
            ));
        }
        Ok(())
    }

    /// The bytes [`Self::write_atomic`] writes: [`Self::write_to_bytes`]'s,
    /// except that an MCC tag's header checksum is the live-reload CRC.
    /// Hand them to [`Self::write_atomic_from_bytes`] to save them.
    pub fn write_atomic_bytes(&self) -> std::io::Result<Vec<u8>> {
        if !matches!(self.container, TagContainer::Mcc) {
            return self.write_to_bytes();
        }
        self.refuse_big_endian()?;
        // The bytes `write_to_bytes` would give, except that the header
        // checksum is replaced by the live-reload CRC, taken over the `tag!`
        // stream where it lands rather than over a second serialization.
        let mut bytes = Vec::new();
        let main_stream = self.write_mcc_into(&mut bytes)?;
        patch_live_reload_checksum(&mut bytes, main_stream);
        Ok(bytes)
    }

    /// Whether this tag retains an extracted Halo 5 container.
    pub fn is_halo5(&self) -> bool {
        #[cfg(feature = "halo5")]
        {
            matches!(self.container, TagContainer::Halo5(_))
        }
        // Without the feature there is no Halo 5 container to hold.
        #[cfg(not(feature = "halo5"))]
        {
            false
        }
    }

    /// The classic engine (Halo CE / Halo 2) this tag was read as, or
    /// `None` for MCC self-describing tags. Lets callers branch on the
    /// engine — e.g. preferring the color-plate source for classic
    /// bitmaps — without re-sniffing the header.
    pub fn classic_engine(&self) -> Option<crate::tag_files::tag_files_dx9::ClassicEngine> {
        match self.container {
            TagContainer::Classic { engine, .. } => Some(engine),
            _ => None,
        }
    }

    /// Problems the read found and survived, for the caller to show the user.
    ///
    /// The tag loaded, but part of it is not what a viewer may expect: a
    /// monolithic build's geometry that would not hydrate, for instance, leaves
    /// that mesh's author blocks empty. Empty when the read was clean.
    pub fn read_warnings(&self) -> &[String] {
        &self.read_warnings
    }

    /// Whether this tag was read out of a monolithic tag build.
    pub fn is_from_monolithic_build(&self) -> bool {
        self.from_monolithic_build
    }

    /// Why this tag's edits can never be saved, or `None` when they can.
    ///
    /// Every save path asks this before writing, so the shell and the editor
    /// refuse the same tags for the same reasons:
    ///
    /// - A tag read out of a monolithic build: the build has no writer, and the
    ///   path the tag carries names an entry in the build rather than a file,
    ///   so writing "back" would create a stray file relative to the working
    ///   directory.
    /// - A big-endian MCC tag (Xbox 360 / legacy debug build): the MCC writer
    ///   emits little-endian chunks, so there is no round-trip for these bytes.
    ///   Classic tags carry their own writer and are fine either way.
    pub fn unsaveable_reason(&self) -> Option<&'static str> {
        if self.from_monolithic_build {
            return Some(MONOLITHIC_UNSAVEABLE_REASON);
        }
        if self.classic_engine().is_none() && self.endian != Endian::Le {
            return Some(BIG_ENDIAN_UNSAVEABLE_REASON);
        }
        None
    }

    /// Whether [`TagFile::write_to_bytes`] would succeed, asked without
    /// serializing the tag: `Ok` exactly when it would, otherwise the error it
    /// would return.
    ///
    /// The refusals are the encoder's own: a big-endian MCC tag (the MCC
    /// writer emits little-endian chunks only), and a Halo 5 tag edited in a
    /// way its native file cannot take (a block or data field resized, a
    /// reference, string id or resource changed). Classic tags always encode.
    /// This is about the bytes, not about saving: a tag from a monolithic build
    /// encodes but is never saved, which [`TagFile::unsaveable_reason`]
    /// answers.
    pub fn check_writable(&self) -> std::io::Result<()> {
        #[cfg(feature = "halo5")]
        if let TagContainer::Halo5(native) = &self.container {
            return native.check(self);
        }
        if matches!(self.container, TagContainer::Classic { .. }) {
            return Ok(());
        }
        self.refuse_big_endian()
    }

    /// Serialize this tag to a `Vec<u8>`. Mirrors [`TagFile::write`];
    /// useful for fuzzing roundtrips and in-memory tag pipelines.
    pub fn write_to_bytes(&self) -> std::io::Result<Vec<u8>> {
        #[cfg(feature = "halo5")]
        if let TagContainer::Halo5(native) = &self.container {
            return native.write(self);
        }

        // Classic (Halo CE / H2) tags serialize as flat bytes with a
        // reconstructed 64-byte header — no MCC chunking.
        if let TagContainer::Classic { engine, header } = &self.container {
            return Ok(crate::tag_files::tag_files_dx9::write_classic_tag(self, *engine, header));
        }
        self.refuse_big_endian()?;
        let mut bytes = Vec::new();
        self.write_mcc_into(&mut bytes)?;
        Ok(bytes)
    }

    /// The MCC file: header, `tag!`, then the `want`, `info` and `assd`
    /// streams that are present, in that order. Returns where `tag!` landed,
    /// which the live-reload checksum covers.
    fn write_mcc_into(&self, out: &mut Vec<u8>) -> std::io::Result<std::ops::Range<usize>> {
        self.header.write(out)?;
        let main_stream_start = out.len();
        self.tag_stream.write(u32::from_be_bytes(*b"tag!"), out)?;
        let main_stream = main_stream_start..out.len();
        let optional_streams = [
            (&self.dependency_list_stream, *b"want"),
            (&self.import_info_stream, *b"info"),
            (&self.asset_depot_storage_stream, *b"assd"),
        ];
        for (stream, signature) in optional_streams {
            if let Some(stream) = stream {
                stream.write(u32::from_be_bytes(signature), out)?;
            }
        }
        Ok(main_stream)
    }

    //
    // Optional-stream attach/detach/rebuild. Stream schemas are
    // loaded from JSON (as dumped by
    // `halo3_dump_tag_definitions_json.py`) — typically
    // `tag_dependency_list.json` for `want` and
    // `tag_import_information.json` for `info`.
    //

    /// Attach an empty `want` (dependency list) stream with one
    /// zero-filled root element. No-op if a dependency list is
    /// already present. `schema_path` is the per-group JSON for
    /// `tag_dependency_list` — required only if no stream exists.
    pub fn add_dependency_list<P: AsRef<Path>>(
        &mut self,
        schema_path: P,
    ) -> Result<(), Box<dyn Error>> {
        if self.dependency_list_stream.is_some() {
            return Ok(());
        }
        let layout = TagLayout::from_json(schema_path)?;
        self.dependency_list_stream = Some(TagStream::new_default(layout));
        Ok(())
    }

    /// Drop the `want` stream if present.
    pub fn remove_dependency_list(&mut self) {
        self.dependency_list_stream = None;
    }

    /// Attach an empty `info` (import info) stream with one
    /// zero-filled root element. No-op if one is already present.
    /// `schema_path` is the per-group JSON for
    /// `tag_import_information`.
    pub fn add_import_info<P: AsRef<Path>>(
        &mut self,
        schema_path: P,
    ) -> Result<(), Box<dyn Error>> {
        if self.import_info_stream.is_some() {
            return Ok(());
        }
        let layout = TagLayout::from_json(schema_path)?;
        self.import_info_stream = Some(TagStream::new_default(layout));
        Ok(())
    }

    /// Drop the `info` stream if present.
    pub fn remove_import_info(&mut self) {
        self.import_info_stream = None;
    }

    /// Attach an empty `assd` (asset depot storage) stream — tag-
    /// editor icon pixel data. One zero-filled root element; icon
    /// data field empty. Callers populate via the facade if needed.
    /// No-op if already present.
    pub fn add_asset_depot_storage<P: AsRef<Path>>(
        &mut self,
        schema_path: P,
    ) -> Result<(), Box<dyn Error>> {
        if self.asset_depot_storage_stream.is_some() {
            return Ok(());
        }
        let layout = TagLayout::from_json(schema_path)?;
        self.asset_depot_storage_stream = Some(TagStream::new_default(layout));
        Ok(())
    }

    /// Drop the `assd` stream if present.
    pub fn remove_asset_depot_storage(&mut self) {
        self.asset_depot_storage_stream = None;
    }

    /// Placeholder for the engine's file-header checksum. Currently a
    /// no-op: it leaves [`Self::header`]`.checksum` as it is (zero for
    /// freshly-created tags), and [`Self::write`] / [`Self::write_to_bytes`]
    /// write that value. [`Self::write_atomic`] is the exception: for an MCC
    /// tag it writes a CRC over the `tag!` stream at offset 56, which is what
    /// the running game checks for a live reload, though it is not the value
    /// shipped tags carry.
    ///
    /// We've confirmed from reverse-engineering Reach's Xbox 360
    /// debug build that the algorithm is a reflected CRC32 (poly
    /// `0xEDB88320`, seed `0xFFFFFFFF`, **no final XOR**), captured
    /// during serialization of the `tag!` stream at
    /// `c_single_tag_file_writer::commit_stream`. The primitives
    /// live in `crc_new` / `crc_checksum_buffer` and the wrapper is
    /// `c_checksumed_unbounded_relative_persist_stream::write`.
    ///
    /// What we haven't nailed down is *which bytes* flow through
    /// that stream. Brute-forcing every contiguous file-range span
    /// (whole tag!, blay only, bdat only, payloads vs. headers, the
    /// whole file) against real tags produces zero matches — so the
    /// checksum isn't a raw hash of any single byte span of the
    /// on-disk file. Most likely explanations:
    /// - The engine walks the runtime struct tree and feeds field-
    ///   by-field bytes in a memory-traversal order that differs
    ///   from on-disk serialization order.
    /// - MCC's re-implemented tag-file writer diverged from the
    ///   Xbox 360 build's algorithm.
    ///
    /// BCS itself leaves this field at 0 with a `#TODO` (see
    /// `mandrilllib/filesystem/high_level_tag_file_writer.cpp`).
    /// Freshly-created tags from this library match that behavior.
    /// If the engine ever rejects a zeroed checksum on load, come
    /// back and finish reverse-engineering the tree walk.
    pub fn recompute_checksum(&mut self) {
        // Intentional no-op. See method docs.
    }

    /// Rebuild the `want` stream's dependency list from this tag's
    /// own data. Walks the `tag!` root recursively, collects every
    /// non-null `tag_reference` (duplicates preserved, in encounter
    /// order), filters out `impo`-group references, and writes one
    /// dependency entry per remaining ref (flags=0). Creates the
    /// stream first via `schema_path` if missing.
    ///
    /// Matches 98.8% of observed tag bytes exactly; the rest are
    /// covered by the `impo` filter (measured by a corpus-wide
    /// want-vs-dependencies correlation study).
    pub fn rebuild_dependency_list<P: AsRef<Path>>(
        &mut self,
        schema_path: P,
    ) -> Result<(), Box<dyn Error>> {
        // 1. Collect every non-null tag_reference in the tag's data.
        let impo = u32::from_be_bytes(*b"impo");
        let mut refs: Vec<(u32, String)> = Vec::new();
        collect_tag_references(&self.root(), &mut refs);
        refs.retain(|(g, _)| *g != impo);

        // 2. Ensure the stream exists.
        if self.dependency_list_stream.is_none() {
            self.add_dependency_list(schema_path)?;
        }

        // 3. Populate its dependencies block.
        let mut root = self
            .dependency_list_mut()
            .ok_or("dependency_list_stream missing after add")?;
        let mut dep_field = root
            .field_path_mut("dependencies")
            .ok_or("want root missing `dependencies` field")?;
        let mut deps = dep_field
            .as_block_mut()
            .ok_or("`dependencies` is not a block")?;
        deps.clear();
        for (g, p) in refs {
            let i = deps.add_element();
            let mut elem = deps
                .element_mut(i)
                .expect("newly added element should be accessible");
            let mut df = elem
                .field_path_mut("dependency")
                .ok_or("dependency element missing `dependency` field")?;
            df.set(crate::TagFieldData::TagReference(crate::TagReferenceData {
                group_tag_and_name: Some((g, p)),
            }))
            .map_err(|e| format!("set tag_reference failed: {e:?}"))?;
        }
        Ok(())
    }
}

//
// Private walker — collects every non-null tag_reference in a tag's
// data tree. Recurses into struct / block / array fields. Resources
// are intentionally not walked; corpus correlation showed 98.8%
// exact match without them (the rest accounted for by the `impo`
// filter applied by the caller).
//
fn collect_tag_references(st: &crate::TagStruct<'_>, out: &mut Vec<(u32, String)>) {
    for f in st.fields() {
        collect_from_field(&f, out);
    }
}

/// Detect a tag file's wire byte order by inspecting the `BLAM` magic
/// at offset 60 in the fixed 64-byte header. Mirrors TagTool's
/// `MapFile::DetectEndianFormat` strategy. Leaves the reader cursor at
/// offset 0 on success so the caller can re-read the header through
/// the normal path. Errors with [`TagReadError::BadChunkSignature`] if
/// neither orientation produces `BLAM`.
fn detect_endian<R: Read + Seek>(
    reader: &mut std::io::BufReader<R>,
    tag_file_size: u64,
) -> Result<Endian, TagReadError> {
    const SIG_OFFSET: u64 = 60;
    const HEADER_SIZE: u64 = 64;

    if tag_file_size < HEADER_SIZE {
        return Err(TagReadError::BadChunkSignature {
            offset: 0,
            expected: *b"BLAM",
            got: [0; 4],
        });
    }

    reader.seek(SeekFrom::Start(SIG_OFFSET))?;
    let mut sig_bytes = [0u8; 4];
    reader.read_exact(&mut sig_bytes)?;
    reader.seek(SeekFrom::Start(0))?;

    let want = u32::from_be_bytes(*b"BLAM");
    if u32::from_le_bytes(sig_bytes) == want {
        Ok(Endian::Le)
    } else if u32::from_be_bytes(sig_bytes) == want {
        Ok(Endian::Be)
    } else {
        Err(TagReadError::BadChunkSignature {
            offset: SIG_OFFSET,
            expected: *b"BLAM",
            got: sig_bytes,
        })
    }
}

fn collect_from_field(f: &crate::TagField<'_>, out: &mut Vec<(u32, String)>) {
    if let Some(nested) = f.as_struct() {
        collect_tag_references(&nested, out);
        return;
    }
    if let Some(block) = f.as_block() {
        for elem in block.iter() {
            collect_tag_references(&elem, out);
        }
        return;
    }
    if let Some(arr) = f.as_array() {
        for elem in arr.iter() {
            collect_tag_references(&elem, out);
        }
        return;
    }
    // Check the type before decoding: `value()` would copy every data blob and
    // name every enum and flag in the tag just to find the references.
    if f.field_type() == crate::TagFieldType::TagReference
        && let Some(crate::TagFieldData::TagReference(r)) = f.value()
        && let Some((g, p)) = r.group_tag_and_name {
            out.push((g, p));
    }
}

/// The definitions folder, and `_meta.json` game, of Halo 5 Guardians.
const HALO5_GAME: &str = crate::game::GameId::Halo5.as_str();

/// The profile names a schema may answer to, most specific first: the
/// definitions folder it sits in (what every profile table is keyed by),
/// then the `game` its `_meta.json` declares. The two agree for every game
/// but Campaign Evolved, whose folder is `haloce_evolved` and whose meta says
/// `halocampaignevolved`.
fn schema_profile_names(schema_path: &Path) -> Vec<String> {
    let Some(directory) = schema_path.parent() else { return Vec::new() };
    let mut names: Vec<String> =
        directory.file_name().and_then(|name| name.to_str()).map(str::to_owned).into_iter().collect();
    let declared = std::fs::read(directory.join("_meta.json"))
        .ok()
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
        .and_then(|meta| Some(meta.get("game")?.as_str()?.to_owned()));
    names.extend(declared.filter(|game| !names.contains(game)));
    names
}

fn patch_live_reload_checksum(bytes: &mut [u8], main_stream: std::ops::Range<usize>) {
    const CHECKSUM_OFFSET: usize = 56;
    const CHECKSUM_END: usize = CHECKSUM_OFFSET + 4;

    if bytes.len() < CHECKSUM_END {
        return;
    }
    let main_stream = &bytes[main_stream];
    // Same CRC as the classic header's: reflected, init all-ones, no final XOR.
    let checksum = crate::tag_files::tag_files_dx9::classic_checksum(main_stream);
    bytes[CHECKSUM_OFFSET..CHECKSUM_END].copy_from_slice(&checksum.to_le_bytes());
}


// ---- the MCC generation header a game's editing kit stamps

/// The classic-container profiles: Halo CE and Halo 2.
///
/// Kept apart from blam-tags' `convert::CONVERSION_GAMES` because that list is the *reviewed*
/// common base and its intersection is the catalog's coverage denominator —
/// folding these in would drop it from 125 groups to 51. These convert on the
/// strength of schema-derived matching plus whatever reviewed rules name them,
/// and their coverage is reported per pair rather than counted against the base.
///
/// They differ from the MCC profiles in ways the converter has to respect: Halo
/// CE bodies are big-endian, every struct GUID is all-zero (see
/// `schema_struct_key`), Halo 2 carries versioned structs, and neither has an
/// MCC generation header (see [`apply_editing_kit_mcc_header`]). A classic
/// *target* also cannot be built by `TagFile::new`, so it needs a kit-authored
/// template to start from.
pub const CLASSIC_CONVERSION_GAMES: &[&str] = &["haloce_mcc", "halo2_mcc"];

/// The definitions-directory name for Campaign Evolved: the on-disk folder
/// name, not a value anything derives.
pub const CAMPAIGN_EVOLVED_GAME: &str = "haloce_evolved";

/// The generation every shipped Campaign Evolved tag blob carries:
/// `(build_version, build_number, version)`.
///
/// Identical to Halo Reach's, which is the point — a CE `.ubulk` is a
/// Reach-format tag. `TagFile::new` leaves all three at zero, which is the one
/// value nothing shipped has, so an unstamped tag is one the simulation has
/// never seen the like of.
///
/// Measured, not assumed: all 12,289 shipped tag blobs across all 101 groups
/// read `1 / 2 / 0xffffffff`, with no per-group variation. The gate is
/// `the_shipped_tag_header_generation`.
pub const CAMPAIGN_EVOLVED_GENERATION: (i32, i32, u32) = (1, 2, u32::MAX);

/// Stamp a freshly-created MCC tag with the file-header generation expected by
/// the corresponding editing kit. `TagFile::new` deliberately initializes
/// these fields to zero, which is sufficient for the library's own parser but
/// is rejected (and can crash) in the native editing-kit tools.
///
/// Campaign Evolved rides along despite having no editing kit: it is the same
/// question — which generation does a freshly created tag claim — and answering
/// it in two places is how the CE case came to be missing in the first place.
pub fn apply_editing_kit_mcc_header(tag: &mut TagFile, game: &str) -> Result<(), String> {
    // A classic tag has no MCC generation to stamp: `write_classic_tag` copies
    // the original 64-byte header through verbatim and patches only the
    // checksum, so the three fields below are not part of its format. Writing
    // them would corrupt the header bytes the kit reads.
    if CLASSIC_CONVERSION_GAMES.contains(&game) {
        return Ok(());
    }
    if game == CAMPAIGN_EVOLVED_GAME {
        // Campaign Evolved carries Reach's generation exactly, because its
        // `.ubulk` blobs *are* Reach-format tags (see the constant).
        let (build_version, build_number, version) = CAMPAIGN_EVOLVED_GENERATION;
        tag.header.build_version = build_version;
        tag.header.build_number = build_number;
        tag.header.version = version;
        return Ok(());
    }
    let build_number = match game {
        "halo3_mcc" | "halo3odst_mcc" => 1,
        "haloreach_mcc" | "halo4_mcc" | "halo2amp_mcc" => 2,
        _ => return Err(format!("No MCC tag-header defaults are known for {game}")),
    };
    tag.header.build_version = 1;
    tag.header.build_number = build_number;
    // Stock/tool-created tags use -1 when no per-file source revision is known.
    tag.header.version = u32::MAX;
    Ok(())
}

#[cfg(test)]
mod new_tag_generation {
    use super::TagFile;

    fn generation(game: &str) -> (i32, i32, u32) {
        let tag = TagFile::new(crate::test_kits::definitions_root().join(format!("{game}/collision_model.json")))
            .unwrap_or_else(|error| panic!("{game}: {error}"));
        (tag.header.build_version, tag.header.build_number, tag.header.version)
    }

    /// Campaign Evolved's tags are Reach-format and carry Reach's generation.
    /// Its `_meta.json` names the game `halocampaignevolved`, not its folder
    /// `haloce_evolved`, and the header table is keyed by folder, so a new CE
    /// tag was left with the all-zero header no shipped tag has.
    #[test]
    fn a_new_campaign_evolved_tag_carries_reachs_generation() {
        assert_eq!(generation("haloreach_mcc"), (1, 2, u32::MAX));
        assert_eq!(generation("haloce_evolved"), super::CAMPAIGN_EVOLVED_GENERATION);
        assert_eq!(generation("halo3_mcc"), (1, 1, u32::MAX));
    }
}

#[cfg(test)]
mod unsaveable {
    use super::TagFile;
    use crate::io::Endian;

    fn new_tag() -> TagFile {
        TagFile::new(crate::test_kits::definition("halo3_mcc/collision_model.json")).expect("a new Halo 3 tag")
    }

    #[test]
    fn a_little_endian_loose_tag_is_saveable() {
        assert_eq!(new_tag().unsaveable_reason(), None);
    }

    #[test]
    fn a_tag_from_a_monolithic_build_is_never_saveable_whatever_its_byte_order() {
        let mut tag = new_tag();
        tag.from_monolithic_build = true;
        assert!(tag.is_from_monolithic_build());
        let reason = tag.unsaveable_reason().expect("a monolithic tag is refused");
        assert!(reason.contains("monolithic"), "{reason}");
    }

    #[test]
    fn a_big_endian_mcc_tag_is_not_saveable_and_says_why() {
        let mut tag = new_tag();
        tag.endian = Endian::Be;
        let reason = tag.unsaveable_reason().expect("a big-endian MCC tag is refused");
        assert!(reason.contains("big-endian"), "{reason}");
    }
}

#[cfg(test)]
mod big_endian_write {
    use super::TagFile;
    use crate::io::Endian;

    /// The MCC writer only produces little-endian tags. A big-endian tag's
    /// field bytes are big-endian, so writing it would wrap them in
    /// little-endian chunks and the result would read back as garbage; it is
    /// refused instead.
    #[test]
    fn a_big_endian_mcc_tag_is_refused_rather_than_written_mixed() {
        let mut tag = TagFile::new(crate::test_kits::definition("halo3_mcc/collision_model.json"))
            .expect("a new Halo 3 tag");
        assert!(tag.write_to_bytes().is_ok(), "a little-endian tag writes");
        assert!(tag.check_writable().is_ok(), "the check agrees a little-endian tag writes");
        tag.endian = Endian::Be;
        let error = tag.write_to_bytes().expect_err("a big-endian MCC tag is refused");
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
        let checked = tag.check_writable().expect_err("the check refuses what the encoder refuses");
        assert_eq!(checked.kind(), error.kind());
        assert_eq!(checked.to_string(), error.to_string());
    }

    /// The refusal has to cover the atomic path too, because that is the one the
    /// editors save through: `write_atomic_bytes` builds the MCC container
    /// directly, so the check in `write_to_bytes` never ran, and a big-endian tag
    /// was written as a mixed-order file that read back as garbage. Nothing is
    /// written at all now — not even a temp — and a file already at the
    /// destination is left alone.
    /// A plain `write` encodes before it opens the file, so a refused encode
    /// leaves what was there. It used to create (truncate) first: the same
    /// refusal left a 0-byte file where the tag had been.
    #[test]
    fn a_refused_encode_leaves_the_file_a_plain_write_was_given() {
        let mut tag = TagFile::new(crate::test_kits::definition("halo3_mcc/collision_model.json"))
            .expect("a new Halo 3 tag");
        tag.endian = Endian::Be;
        let dir = crate::test_kits::TempDir::new("blam-tags-big-endian-write");
        let path = dir.join("collision.model");
        let original = b"what was already on disk".to_vec();
        std::fs::write(&path, &original).expect("seed the destination");

        let error = tag.write(&path).expect_err("the write is refused");
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
        assert_eq!(std::fs::read(&path).unwrap(), original, "the refused write changed the file");
    }

    /// Both saves replace an existing tag through a temp file beside it, and
    /// leave nothing but the tag behind.
    #[test]
    fn both_saves_replace_an_existing_tag_and_leave_only_it() {
        let tag = TagFile::new(crate::test_kits::definition("halo3_mcc/collision_model.json"))
            .expect("a new Halo 3 tag");
        let dir = crate::test_kits::TempDir::new("blam-tags-save-replaces");
        let path = dir.join("collision.model");
        type Save = fn(&TagFile, &std::path::Path) -> std::io::Result<()>;
        let saves: [(&str, Save); 2] =
            [("write", |tag, path| tag.write(path)), ("write_atomic", |tag, path| tag.write_atomic(path))];
        for (name, save) in saves {
            std::fs::write(&path, b"what was already on disk").expect("seed the destination");
            save(&tag, &path).unwrap_or_else(|error| panic!("{name}: {error}"));
            TagFile::read(&path).unwrap_or_else(|error| panic!("{name} wrote a tag that reads back: {error}"));
            let entries: Vec<String> = std::fs::read_dir(&dir)
                .expect("the folder is still there")
                .filter_map(|entry| entry.ok())
                .map(|entry| entry.file_name().to_string_lossy().into_owned())
                .collect();
            assert_eq!(entries, ["collision.model"], "{name} left something behind");
        }
    }

    /// Saving the bytes `write_atomic_bytes` gave writes the file
    /// `write_atomic` writes, through the same read-back, and bytes that do
    /// not read back are refused with the destination left alone.
    #[test]
    fn saving_pre_encoded_bytes_writes_what_the_atomic_save_writes() {
        let tag = TagFile::new(crate::test_kits::definition("halo3_mcc/collision_model.json"))
            .expect("a new Halo 3 tag");
        let dir = crate::test_kits::TempDir::new("blam-tags-save-from-bytes");
        let atomic = dir.join("atomic.collision_model");
        let from_bytes = dir.join("from_bytes.collision_model");
        tag.write_atomic(&atomic).expect("the atomic save");
        let bytes = tag.write_atomic_bytes().expect("the bytes the atomic save writes");
        tag.write_atomic_from_bytes(&from_bytes, &bytes).expect("the save from bytes");
        assert_eq!(std::fs::read(&from_bytes).unwrap(), std::fs::read(&atomic).unwrap());
        assert_eq!(std::fs::read(&from_bytes).unwrap(), bytes);

        let original = b"what was already on disk".to_vec();
        std::fs::write(&from_bytes, &original).expect("seed the destination");
        let error = tag
            .write_atomic_from_bytes(&from_bytes, &bytes[..bytes.len() / 2])
            .expect_err("bytes that do not read back are refused");
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
        assert_eq!(std::fs::read(&from_bytes).unwrap(), original, "the refused save changed the file");
    }

    #[test]
    fn a_big_endian_mcc_tag_is_refused_before_the_atomic_save_too() {
        let mut tag = TagFile::new(crate::test_kits::definition("halo3_mcc/collision_model.json"))
            .expect("a new Halo 3 tag");
        tag.endian = Endian::Be;

        // Its own directory: the point of the last assertion is that nothing was
        // left behind, and that can only be said about a folder this test made.
        let dir = crate::test_kits::TempDir::new("blam-tags-big-endian-save");
        let path = dir.join("collision.model");
        let original = b"what was already on disk".to_vec();
        std::fs::write(&path, &original).expect("seed the destination");

        let error = tag.write_atomic(&path).expect_err("the atomic save is refused");
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidInput);
        assert_eq!(std::fs::read(&path).unwrap(), original, "the save changed the file");
        let left_behind: Vec<String> = std::fs::read_dir(&dir)
            .expect("the folder is still there")
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name != "collision.model")
            .collect();
        assert!(left_behind.is_empty(), "a temp file was written before the refusal: {left_behind:?}");
    }
}

#[cfg(test)]
mod clone {
    use super::TagFile;

    /// A tag is shared between threads (an editor's document read by a preview
    /// or save worker), so it has to stay `Send + Sync`.
    #[test]
    fn a_tag_file_is_send_and_sync() {
        fn shareable<T: Send + Sync>() {}
        shareable::<TagFile>();
    }

    /// A clone is the same tag: it writes the bytes the original writes,
    /// keeps what a byte round trip drops, and an edit to it leaves the
    /// original alone.
    #[test]
    fn a_clone_writes_the_same_bytes_and_edits_to_it_stay_in_it() {
        let mut original = TagFile::new(crate::test_kits::definition("halo3_mcc/collision_model.json"))
            .expect("a new Halo 3 tag");
        original.from_monolithic_build = true;
        original.read_warnings.push("a warning the read raised".to_owned());
        let before = original.write_to_bytes().expect("the original writes");

        let mut copy = original.clone();
        assert_eq!(copy.write_to_bytes().expect("the clone writes"), before);
        assert!(copy.is_from_monolithic_build(), "the clone forgot where it came from");
        assert_eq!(copy.read_warnings(), original.read_warnings());

        copy.root_mut()
            .field_path_mut("materials")
            .expect("collision_model has materials")
            .as_block_mut()
            .expect("materials is a block")
            .add_element();
        copy.header.build_number += 1;
        let materials = |tag: &TagFile| tag.root().field_path("materials").unwrap().as_block().unwrap().len();
        assert_eq!(materials(&copy), 1);
        assert_eq!(materials(&original), 0, "an edit to the clone reached the original");
        assert_eq!(original.write_to_bytes().unwrap(), before, "the original's bytes changed");
        assert_ne!(copy.write_to_bytes().unwrap(), before);
    }

    /// A clone of a tag read from disk writes what the file holds.
    #[test]
    fn a_clone_of_a_kit_tag_writes_the_file_back() {
        let Some(tags) = crate::test_kits::kit_tags("BLAM_TEST_H3EK") else { return };
        let path = tags.join("objects/characters/masterchief/masterchief.biped");
        let Ok(bytes) = std::fs::read(&path) else {
            eprintln!("skipping: {} is missing", path.display());
            return;
        };
        let tag = TagFile::read_from_bytes(&bytes).expect("the kit tag reads");
        assert_eq!(tag.clone().write_to_bytes().unwrap(), tag.write_to_bytes().unwrap());
    }
}
