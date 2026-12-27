//! Tag file: the outermost container. A tag file is a fixed-width
//! 64-byte [`TagFileHeader`] followed by a mandatory `tag!` stream
//! and up to three optional streams in fixed order: `want`
//! (dependency list), `info` (import info), `assd` (asset depot
//! storage).
//!
//! The main stream decides whether a tag opens. The three behind it are only
//! found when the file is read: each is parsed when it is first asked for, and
//! written back as the bytes it was read as unless it was opened for an edit.
//! Damage in one is a line in [`TagFile::read_warnings`]. Halo 3's Sapien does
//! the same: its level load leaves out the streams marked editor only
//! (0x1405E2740), and a stream that fails to read is logged while the result
//! comes from the main stream alone (0x1405EB140).

use std::error::Error;
use std::io::{Read, Write};
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use crate::error::TagReadError;
use crate::io::Endian;
use crate::io::atomic::{create_parent_dir, replace_file_checked, replace_file_with_bytes, Commit};
use crate::io::slice::Cursor;
use crate::tag_files::tag_files_dx9::ClassicEngine;
use crate::tag_files::tag_files_sync::TagFileStamp;
use crate::tag_files::tag_group_layout::TagLayout;
use crate::tag_files::tag_group_stream_runtime::TagStream;
use crate::tag_files::tag_groups::{stream_root, stream_root_mut, TagStruct, TagStructMut};
use crate::tag_files::tag_payload::{TagBytes, TagFileInput};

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
    /// Read the fixed 64-byte header at the cursor, in its byte order. Returns
    /// an error (rather than panicking) when the `BLAM` signature doesn't
    /// match, so callers walking directories full of non-tag files can filter
    /// them out cleanly.
    pub fn read(input: &mut Cursor<'_>) -> Result<Self, TagReadError> {
        let pad = input.array()?;
        let build_version = input.i32()?;
        let build_number = input.i32()?;
        let version = input.u32()?;
        let group_tag = input.u32()?;
        let group_version = input.u32()?;
        let checksum = input.u32()?;
        let signature_offset = input.position() as u64;
        let signature = input.u32()?;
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
        let endian = detect_endian(&bytes)?;
        Ok((Self::read(&mut Cursor::new(&bytes, 0, endian))?, endian))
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

/// A parsed tag file.
///
/// Structure on disk: `header` (64 bytes), then the main stream (mandatory,
/// `tag!` chunk), then zero-or-one of each optional stream in this
/// fixed order: `want` (the dependency list), `info` (import info), `assd`
/// (asset depot storage). Missing optional streams simply end the file.
///
/// `Clone` costs no serialization: it copies the root element and shares every
/// block and payload below it, which an edit to either tag then copies first,
/// on its own path only. It keeps everything a byte round trip through
/// [`TagFile::write_to_bytes`] and [`TagFile::read_from_bytes`] would lose
/// (whether the tag came from a monolithic build, its read warnings, a
/// hydrated resource's xsync state). The clone writes the same bytes as the
/// original, and an edit to one never reaches the other.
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
    /// The `tag!` stream, which carries the tag's main payload. Its root is
    /// [`TagFile::root`] / [`TagFile::root_mut`].
    main_stream: TagStream,
    side_streams: SideStreams,
    /// Whether this tag was read out of a monolithic tag build
    /// (`blam_tags::monolithic::MonolithicCache::read_tag`). Such a tag's path
    /// names an entry in the build, not a file, and the build has no writer,
    /// so [`TagFile::unsaveable_reason`] refuses to save it anywhere.
    from_monolithic_build: bool,
    /// Problems found while reading that did not stop the tag from loading,
    /// in plain sentences: a monolithic build's mesh whose GPU buffers would
    /// not decode into author geometry, say. What is wrong behind the main
    /// stream is not here; it is found when [`TagFile::read_warnings`] asks.
    noted_warnings: Vec<String>,
    /// [`TagFile::read_warnings`]'s answer, once asked.
    all_warnings: OnceLock<Vec<String>>,
    /// How many bytes the tag was read from, zero for one made here. A save
    /// reserves as much.
    read_size: usize,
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
        let main_stream = TagStream::new_default(layout);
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
        let mut tag = Self::from_parts(header, TagContainer::Mcc, Endian::Le, main_stream);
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
        main_stream: TagStream,
    ) -> Self {
        Self {
            header,
            container,
            endian,
            main_stream,
            side_streams: SideStreams::default(),
            from_monolithic_build: false,
            noted_warnings: Vec::new(),
            all_warnings: OnceLock::new(),
            read_size: 0,
        }
    }

    /// The same tag, read from a file of `size` bytes.
    pub(crate) fn read_from_size(mut self, size: usize) -> Self {
        self.read_size = size;
        self
    }

    /// Open `path` and read a complete tag file: the header and the `tag!`
    /// stream, which must parse, and where the streams behind it are.
    ///
    /// Damage behind the main stream, or bytes there that belong to no stream,
    /// do not stop the tag from opening: see [`Self::read_warnings`].
    pub fn read<P: AsRef<Path>>(path: P) -> Result<Self, TagReadError> {
        Self::read_from_vec(std::fs::read(path)?)
    }

    /// Read a complete tag file from its bytes, copying them once. A caller
    /// that owns them as a `Vec` saves that copy with [`Self::read_from_vec`].
    pub fn read_from_bytes(bytes: &[u8]) -> Result<Self, TagReadError> {
        Self::read_from_vec(bytes.to_vec())
    }

    /// Read a complete tag file from its bytes, and keep them: the tag's big
    /// payloads (pixels, sound samples, vertices) stay where they are in them.
    pub fn read_from_vec(bytes: Vec<u8>) -> Result<Self, TagReadError> {
        Self::read_from_input(bytes.into())
    }

    /// Read a complete tag file while sharing a caller's existing buffer.
    pub fn read_from_shared(bytes: Arc<Vec<u8>>) -> Result<Self, TagReadError> {
        Self::read_from_input(bytes.into())
    }

    #[doc(hidden)]
    pub fn read_from_input(bytes: TagFileInput) -> Result<Self, TagReadError> {
        let file = file_bytes(bytes)?;
        let (header, main_stream, rest) = read_main_stream(&file)?;
        let endian = rest.endian();
        let side_streams = SideStreams::find_in(&file, rest);
        let mut tag = Self::from_parts(header, TagContainer::Mcc, endian, main_stream).read_from_size(file.len());
        tag.side_streams = side_streams;
        Ok(tag)
    }

    /// The `tag!` stream.
    pub(crate) fn main_stream(&self) -> &TagStream {
        &self.main_stream
    }

    /// The `tag!` stream, to change. Public for the reader of monolithic tag
    /// builds, in another crate, which fills in a tag's resources.
    #[doc(hidden)]
    pub fn main_stream_mut(&mut self) -> &mut TagStream {
        &mut self.main_stream
    }

    /// Write this tag file to `path`. Mirrors `TagFile::read`: file
    /// header, then `tag!` stream, then the `want`, `info` and `assd`
    /// streams it has, in that fixed order.
    ///
    /// The whole file is encoded first, then written to a temp file beside
    /// `path`, flushed and synced, and only then renamed over `path`
    /// ([`Commit::Rename`]). A failed encode, write, or rename leaves what
    /// was there alone. Every save here goes through a link to the tag it
    /// points to, and refuses a read-only tag
    /// ([`crate::io::atomic::write_target`]). Unlike [`Self::write_atomic`],
    /// the temp file is not read back first, and the header checksum is
    /// written as it is held.
    pub fn write<P: AsRef<Path>>(&self, path: P) -> std::io::Result<()> {
        let bytes = self.write_to_bytes()?;
        replace_file_with_bytes(path.as_ref(), &self.named_for(path.as_ref(), &bytes)?, Commit::Rename)
    }

    /// The name a Speartest tag's file header gives it, by which other tags
    /// refer to it; `None` for every other tag, which goes by its path.
    pub fn speartest_name(&self) -> Option<String> {
        match &self.container {
            TagContainer::Classic { engine: ClassicEngine::HaloCeSpeartest, header } => {
                crate::tag_files::tag_files_dx9::header_name(header)
            }
            _ => None,
        }
    }

    /// This tag's encoded `bytes` as the file at `path` holds them. A Speartest
    /// tag's header names the tag, so a tag saved under a new name takes it;
    /// every other tag's bytes are the same anywhere.
    fn named_for<'b>(&self, path: &Path, bytes: &'b [u8]) -> std::io::Result<std::borrow::Cow<'b, [u8]>> {
        if self.classic_engine() != Some(ClassicEngine::HaloCeSpeartest) {
            return Ok(bytes.into());
        }
        let name = crate::tag_files::tag_files_dx9::speartest_name(path)?;
        let mut bytes = bytes.to_vec();
        crate::tag_files::tag_files_dx9::set_header_name(&mut bytes, &name);
        Ok(bytes.into())
    }

    /// Write to a temporary file, verify it can be parsed again, then rename
    /// it over `path`. A failed verification or rename leaves the original
    /// untouched.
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
        self.save(path.as_ref(), bytes).map(drop)
    }

    /// [`Self::write_atomic_from_bytes`], and what the file is now.
    ///
    /// The stamp is of the file this save wrote and no other: its size and time
    /// are taken from the temp file before the rename, its hash from the bytes
    /// read back out of it. A file another program puts at `path` right after
    /// therefore does not match it, and is noticed.
    pub fn save(&self, path: &Path, bytes: &[u8]) -> std::io::Result<TagFileStamp> {
        let bytes = &*self.named_for(path, bytes)?;
        create_parent_dir(path)?;
        // The freshly written temp file must parse before it replaces the
        // original: a bad encode must never clobber the user's tag on disk.
        replace_file_checked(path, bytes, |saved| self.check_saved(saved))
    }

    /// Read a just-saved file the way it will be read next time, and refuse it
    /// if that fails.
    fn check_saved(&self, saved: Vec<u8>) -> std::io::Result<()> {
        fn refused(what: &str, why: impl std::fmt::Display) -> std::io::Error {
            std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{what} failed verification: {why}"))
        }
        match &self.container {
            TagContainer::Classic { engine, .. } => {
                crate::tag_files::tag_files_dx9::check_classic_tag(saved, &self.main_stream.layout, *engine)
                    .map_err(|error| refused("saved classic tag", error))
            }
            #[cfg(feature = "halo5")]
            TagContainer::Halo5(_) => crate::tag_files::single_tag_file_halo5::read_halo5_tag_file_vec(
                saved,
                self.main_stream.layout.clone(),
                self.header.group_tag,
            )
            .map(drop)
            .map_err(std::io::Error::other),
            TagContainer::Mcc => {
                let file = file_bytes(saved).map_err(|error| refused("saved tag", error))?;
                let (_, _, rest) = read_main_stream(&file).map_err(|error| refused("saved tag", error))?;
                self.side_streams.check_saved(&file, rest.position()).map_err(|why| refused("saved tag", why))
            }
        }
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
        let mut bytes = self.output_buffer();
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
    ///
    /// A `want`, `info` or `assd` stream that does not parse, a second one of
    /// a kind, and bytes behind the last good stream give a line each. Such a
    /// tag can be edited and saved: those bytes are written back as they are.
    /// The first call parses the streams to answer, so a reader that only draws
    /// a tag does not ask.
    pub fn read_warnings(&self) -> &[String] {
        self.all_warnings.get_or_init(|| {
            self.noted_warnings.iter().cloned().chain(self.side_streams.warnings()).collect()
        })
    }

    /// Note one more problem the read of this tag survived.
    pub fn add_read_warning(&mut self, warning: String) {
        self.noted_warnings.push(warning);
        self.all_warnings = OnceLock::new();
    }

    /// Mark this tag as read out of a monolithic tag build, with a line for
    /// each part of it that did not hydrate.
    pub fn mark_monolithic(&mut self, warnings: Vec<String>) {
        self.from_monolithic_build = true;
        self.noted_warnings.extend(warnings);
        self.all_warnings = OnceLock::new();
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
    /// reference, string id or resource changed). Other classic tags always encode.
    /// This is about the bytes, not about saving: a tag from a monolithic build
    /// encodes but is never saved, which [`TagFile::unsaveable_reason`]
    /// answers. A Speartest tag is refused for a reference whose name does not
    /// fit its 32 bytes, or a block of more elements than 16 bits count.
    pub fn check_writable(&self) -> std::io::Result<()> {
        #[cfg(feature = "halo5")]
        if let TagContainer::Halo5(native) = &self.container {
            return native.check(self);
        }
        if let TagContainer::Classic { engine, .. } = &self.container {
            return self.check_classic(*engine);
        }
        self.refuse_big_endian()
    }

    fn check_classic(&self, engine: ClassicEngine) -> std::io::Result<()> {
        if engine != ClassicEngine::HaloCeSpeartest {
            return Ok(());
        }
        crate::tag_files::tag_files_dx9::check_speartest(&self.main_stream.layout, &self.main_stream.data)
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
            self.check_classic(*engine)?;
            return Ok(crate::tag_files::tag_files_dx9::write_classic_tag(self, *engine, header));
        }
        self.refuse_big_endian()?;
        let mut bytes = self.output_buffer();
        self.write_mcc_into(&mut bytes)?;
        Ok(bytes)
    }

    /// An empty buffer to encode this tag into: about the size it was read
    /// from, and a little for what edits add, so a large tag is not copied from
    /// buffer to buffer while it is written.
    pub(crate) fn output_buffer(&self) -> Vec<u8> {
        Vec::with_capacity(self.read_size + self.read_size / 16)
    }

    /// The MCC file: header, `tag!`, then what is behind it. Returns where
    /// `tag!` landed, which the live-reload checksum covers.
    fn write_mcc_into(&self, out: &mut Vec<u8>) -> std::io::Result<Range<usize>> {
        self.header.write(out)?;
        let main_stream_start = out.len();
        self.main_stream.write(u32::from_be_bytes(*b"tag!"), out)?;
        let main_stream = main_stream_start..out.len();
        self.side_streams.write(out)?;
        Ok(main_stream)
    }

    //
    // Optional-stream attach/detach/rebuild. Stream schemas are
    // loaded from JSON (as dumped by
    // `halo3_dump_tag_definitions_json.py`) — typically
    // `tag_dependency_list.json` for `want` and
    // `tag_import_information.json` for `info`.
    //

    /// Whether the file has this side stream: `b"want"`, `b"info"` or
    /// `b"assd"`. Answered without parsing it, so a damaged one counts.
    pub fn has_side_stream(&self, signature: &[u8; 4]) -> bool {
        self.side_streams.has(*signature)
    }

    /// A side stream, parsed on the first question and kept. `None` if there
    /// is none or it is damaged.
    pub(crate) fn side_stream(&self, signature: [u8; 4]) -> Option<&TagStream> {
        self.side_streams.get(signature)
    }

    /// [`Self::side_stream`], to change. From here on it is written from its
    /// tree rather than as the bytes it was read as.
    pub(crate) fn side_stream_mut(&mut self, signature: [u8; 4]) -> Option<&mut TagStream> {
        self.side_streams.get_mut(signature)
    }

    /// What is held for the streams behind the main one, for counting memory:
    /// the file's bytes of each, and its tree once it was parsed. Parses none.
    pub(crate) fn held_side_streams(&self) -> impl Iterator<Item = (Option<&TagBytes>, Option<&TagStream>)> {
        self.side_streams
            .streams
            .iter()
            .map(|stream| match &stream.form {
                SideStreamForm::InFile { bytes, parsed, .. } => {
                    (Some(bytes), parsed.get().and_then(|parsed| parsed.as_deref().ok()))
                }
                SideStreamForm::Open(tree) => (None, Some(&**tree)),
            })
            .chain(self.side_streams.tail.iter().map(|tail| (Some(&tail.bytes), None)))
    }

    /// The warnings held, for counting memory: [`Self::read_warnings`] would
    /// parse the side streams to answer.
    pub(crate) fn held_warnings(&self) -> impl Iterator<Item = &String> {
        self.noted_warnings.iter().chain(self.all_warnings.get().into_iter().flatten())
    }

    /// Attach a side stream of the layout at `schema_path`, holding one
    /// default root element. No-op if the file has one already, damaged or not.
    pub(crate) fn attach_side_stream(&mut self, signature: [u8; 4], schema_path: &Path) -> Result<(), Box<dyn Error>> {
        if self.side_streams.has(signature) {
            return Ok(());
        }
        let layout = TagLayout::from_json(schema_path)?;
        self.side_streams.attach(signature, TagStream::new_default(layout));
        Ok(())
    }

    /// Drop a side stream. Damage that starts with it goes too: where a stream
    /// that cannot be followed ends, and what is behind it, is not known.
    pub(crate) fn detach_side_stream(&mut self, signature: [u8; 4]) {
        self.side_streams.detach(signature);
        self.all_warnings = OnceLock::new();
    }

    /// Drop a side stream that does not parse, so one can be made anew. False,
    /// with nothing dropped, if where the damaged one ends is not known.
    pub(crate) fn drop_damaged_side_stream(&mut self, signature: [u8; 4]) -> bool {
        if self.side_stream(signature).is_some() || !self.side_streams.has(signature) {
            return true;
        }
        if self.side_streams.tail_starts_with(signature) {
            return false;
        }
        self.detach_side_stream(signature);
        true
    }

    /// Attach an empty `info` (import info) stream with one
    /// zero-filled root element. No-op if one is already present.
    /// `schema_path` is the per-group JSON for
    /// `tag_import_information`.
    pub fn add_import_info<P: AsRef<Path>>(
        &mut self,
        schema_path: P,
    ) -> Result<(), Box<dyn Error>> {
        self.attach_side_stream(*b"info", schema_path.as_ref())
    }

    /// Drop the `info` stream if present.
    pub fn remove_import_info(&mut self) {
        self.detach_side_stream(*b"info");
    }

    /// Root element of the `assd` stream — asset depot storage —
    /// if this tag has one that reads.
    pub fn asset_depot_storage(&self) -> Option<TagStruct<'_>> {
        stream_root(self.side_stream(*b"assd")?)
    }

    /// Mutable counterpart of [`TagFile::asset_depot_storage`].
    pub fn asset_depot_storage_mut(&mut self) -> Option<TagStructMut<'_>> {
        stream_root_mut(self.side_stream_mut(*b"assd")?)
    }

    /// Attach an empty `assd` (asset depot storage) stream — tag-
    /// editor icon pixel data. One zero-filled root element; icon
    /// data field empty. Callers populate via the facade if needed.
    /// No-op if already present.
    pub fn add_asset_depot_storage<P: AsRef<Path>>(
        &mut self,
        schema_path: P,
    ) -> Result<(), Box<dyn Error>> {
        self.attach_side_stream(*b"assd", schema_path.as_ref())
    }

    /// Drop the `assd` stream if present.
    pub fn remove_asset_depot_storage(&mut self) {
        self.detach_side_stream(*b"assd");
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
}

/// The bytes of a tag file as its parts are shared. A file of 4 GB or more is
/// refused: every size and offset in one is a `u32`.
pub(crate) fn file_bytes(bytes: impl Into<TagFileInput>) -> Result<TagBytes, TagReadError> {
    let bytes = bytes.into();
    if u32::try_from(bytes.as_ref().len()).is_err() {
        return Err(TagReadError::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "a tag file of 4 GB or more cannot be read",
        )));
    }
    Ok(bytes.into_bytes())
}

/// Detect a tag file's wire byte order by inspecting the `BLAM` magic
/// at offset 60 in the fixed 64-byte header. Mirrors TagTool's
/// `MapFile::DetectEndianFormat` strategy. Errors with
/// [`TagReadError::BadChunkSignature`] if neither orientation produces `BLAM`.
pub(crate) fn detect_endian(bytes: &[u8]) -> Result<Endian, TagReadError> {
    let Some(header) = bytes.first_chunk::<64>() else {
        return Err(TagReadError::BadChunkSignature { offset: 0, expected: *b"BLAM", got: [0; 4] });
    };
    signature_endian(header).ok_or(TagReadError::BadChunkSignature {
        offset: 60,
        expected: *b"BLAM",
        got: [header[60], header[61], header[62], header[63]],
    })
}

/// An MCC tag file's header and `tag!` stream, and a cursor at what is behind
/// them, in the file's byte order.
fn read_main_stream(file: &TagBytes) -> Result<(TagFileHeader, TagStream, Cursor<'_>), TagReadError> {
    let endian = detect_endian(file)?;
    let mut input = Cursor::new(file, 0, endian);
    let header = TagFileHeader::read(&mut input)?;
    let main_stream = TagStream::read(u32::from_be_bytes(*b"tag!"), &mut input, file, false)?;
    // `root()` hands out the root block's first element; a tag without
    // one is refused here rather than panicking there.
    if main_stream.data.elements.is_empty() {
        return Err(TagReadError::EmptyRootBlock);
    }
    Ok((header, main_stream, input))
}

/// The streams that may follow `tag!`, in the order they are written.
const SIDE_STREAMS: [[u8; 4]; 3] = [*b"want", *b"info", *b"assd"];

/// Step over the side stream at `input` by the sizes of the two chunks inside
/// it, and give its signature.
///
/// The size in the stream's own header is not used: tool.exe leaves it stale in
/// a tag it recompiled (see [`TagStream::read`]).
fn step_over_stream(input: &mut Cursor<'_>) -> Result<[u8; 4], TagReadError> {
    let signature = input.chunk_header()?.signature.to_be_bytes();
    if !SIDE_STREAMS.contains(&signature) {
        return Err(TagReadError::UnknownSubChunkSignature { context: "tag-file top-level", signature });
    }
    for (expected, chunk) in [(*b"blay", "blay"), (*b"bdat", "bdat")] {
        let offset = input.position() as u64;
        let header = input.chunk_header()?;
        if header.signature != u32::from_be_bytes(expected) {
            return Err(TagReadError::BadChunkSignature { offset, expected, got: header.signature.to_be_bytes() });
        }
        input.within(header.size, chunk)?;
    }
    Ok(signature)
}

/// What follows `tag!` in a file: at most one each of [`SIDE_STREAMS`], and
/// behind them whatever could not be followed.
#[derive(Debug, Clone, Default)]
struct SideStreams {
    streams: Vec<SideStream>,
    tail: Option<DamagedTail>,
}

#[derive(Debug, Clone)]
struct SideStream {
    signature: [u8; 4],
    form: SideStreamForm,
}

#[derive(Debug, Clone)]
enum SideStreamForm {
    /// As the file has it: written back byte for byte.
    InFile {
        bytes: TagBytes,
        /// Where in the file it starts, for messages.
        at: usize,
        endian: Endian,
        /// The stream, or what is wrong with it, once asked for.
        parsed: OnceLock<Result<Box<TagStream>, String>>,
    },
    /// Attached, or opened for an edit: written from its tree.
    Open(Box<TagStream>),
}

/// The bytes from the first place the file could not be followed to its end,
/// written back as they are.
#[derive(Debug, Clone)]
struct DamagedTail {
    bytes: TagBytes,
    /// The stream it starts with, if it starts as one.
    signature: Option<[u8; 4]>,
    warning: String,
}

/// Part of a file, to keep for as long as the tag: on its own when it is small
/// against the file, so it does not hold the whole of it.
fn kept_part(file: &TagBytes, range: Range<usize>) -> TagBytes {
    file.part(range.clone()).map_or_else(|| TagBytes::of(file[range].to_vec()), TagBytes::detached)
}

/// Parse a side stream from its own bytes, which start at `at` in the file; or
/// the warning that says why it cannot be.
fn parse_side_stream(signature: [u8; 4], bytes: &TagBytes, at: usize, endian: Endian) -> Result<Box<TagStream>, String> {
    TagStream::read(u32::from_be_bytes(signature), &mut Cursor::new(bytes, 0, endian), bytes, false)
        .map(Box::new)
        .map_err(|error| error.at_base(at as u64).damaged_stream_warning(signature, at))
}

impl SideStream {
    /// The parsed stream, or what is wrong with it.
    fn parsed(&self) -> Result<&TagStream, &str> {
        match &self.form {
            SideStreamForm::Open(stream) => Ok(stream),
            SideStreamForm::InFile { bytes, at, endian, parsed } => {
                match parsed.get_or_init(|| parse_side_stream(self.signature, bytes, *at, *endian)) {
                    Ok(stream) => Ok(stream),
                    Err(warning) => Err(warning),
                }
            }
        }
    }

    /// The stream to change, `None` if it is damaged.
    fn open(&mut self) -> Option<&mut TagStream> {
        self.parsed().ok()?;
        if let SideStreamForm::InFile { parsed, .. } = &mut self.form {
            let stream = parsed.take()?.ok()?;
            self.form = SideStreamForm::Open(stream);
        }
        match &mut self.form {
            SideStreamForm::Open(stream) => Some(stream),
            SideStreamForm::InFile { .. } => None,
        }
    }
}

impl SideStreams {
    /// Find the streams from the cursor to the end of `file`, parsing none.
    ///
    /// Two shipped Halo 3 tags are damaged here. `ivy_clump.render_model` has a
    /// bad size deep in its `info`, whose own chunks still say where it ends:
    /// it is kept as a stream that does not parse. The `want` of
    /// `y_set_fan_small_a.model_animation_graph` is longer than its sizes say,
    /// so what they point at is not a stream, and everything from the `want` on
    /// is kept as the tail.
    fn find_in(file: &TagBytes, mut input: Cursor<'_>) -> Self {
        let mut found = Self::default();
        let endian = input.endian();
        while input.remaining() > 0 {
            let at = input.position();
            // What the bytes here start as, whether or not they can be followed.
            let starts_as = input.clone().chunk_header().ok().map(|header| header.signature.to_be_bytes());
            let error = match step_over_stream(&mut input) {
                Ok(signature) if found.find(signature).is_none() => {
                    let bytes = kept_part(file, at..input.position());
                    let form = SideStreamForm::InFile { bytes, at, endian, parsed: OnceLock::new() };
                    found.streams.push(SideStream { signature, form });
                    continue;
                }
                Ok(signature) => TagReadError::DuplicateOptionalStream { signature },
                Err(error) => error,
            };
            // Bytes that cannot be followed may belong to the stream in front
            // of them. If that one does not parse either, it is what is wrong.
            let in_front = found.streams.last().and_then(|stream| match (&stream.form, stream.parsed()) {
                (SideStreamForm::InFile { at, .. }, Err(warning)) => Some((*at, stream.signature, warning.to_owned())),
                _ => None,
            });
            let (at, signature, warning) = match in_front {
                Some((at, signature, warning)) => {
                    found.streams.pop();
                    (at, Some(signature), warning)
                }
                None => (
                    at,
                    starts_as.filter(|signature| SIDE_STREAMS.contains(signature)),
                    error.unknown_tail_warning(at, file.len() - at),
                ),
            };
            found.tail = Some(DamagedTail { bytes: kept_part(file, at..file.len()), signature, warning });
            break;
        }
        found
    }

    fn find(&self, signature: [u8; 4]) -> Option<&SideStream> {
        self.streams.iter().find(|stream| stream.signature == signature)
    }

    fn has(&self, signature: [u8; 4]) -> bool {
        self.find(signature).is_some() || self.tail_starts_with(signature)
    }

    fn tail_starts_with(&self, signature: [u8; 4]) -> bool {
        self.tail.as_ref().is_some_and(|tail| tail.signature == Some(signature))
    }

    fn get(&self, signature: [u8; 4]) -> Option<&TagStream> {
        self.find(signature)?.parsed().ok()
    }

    fn get_mut(&mut self, signature: [u8; 4]) -> Option<&mut TagStream> {
        self.streams.iter_mut().find(|stream| stream.signature == signature)?.open()
    }

    /// Put a stream in its place in the order of [`SIDE_STREAMS`].
    fn attach(&mut self, signature: [u8; 4], stream: TagStream) {
        let place = |signature: &[u8; 4]| SIDE_STREAMS.iter().position(|known| known == signature);
        let at = self.streams.iter().take_while(|held| place(&held.signature) < place(&signature)).count();
        self.streams.insert(at, SideStream { signature, form: SideStreamForm::Open(Box::new(stream)) });
    }

    fn detach(&mut self, signature: [u8; 4]) {
        self.streams.retain(|stream| stream.signature != signature);
        if self.tail_starts_with(signature) {
            self.tail = None;
        }
    }

    /// A line for each stream that does not parse, and one for the tail.
    fn warnings(&self) -> impl Iterator<Item = String> {
        self.streams
            .iter()
            .filter_map(|stream| stream.parsed().err().map(str::to_owned))
            .chain(self.tail.iter().map(|tail| tail.warning.clone()))
    }

    fn write(&self, out: &mut Vec<u8>) -> std::io::Result<()> {
        for stream in &self.streams {
            match &stream.form {
                SideStreamForm::InFile { bytes, .. } => out.extend_from_slice(bytes),
                SideStreamForm::Open(tree) => tree.write(u32::from_be_bytes(stream.signature), out)?,
            }
        }
        if let Some(tail) = &self.tail {
            out.extend_from_slice(&tail.bytes);
        }
        Ok(())
    }

    /// Check that the given offset to the end of the saved file holds these
    /// streams, and that each stream written from its tree parses again. The
    /// others were written as they were read, damage included.
    fn check_saved(&self, file: &TagBytes, mut at: usize) -> Result<(), String> {
        let mut follows = |expected: &[u8]| {
            let start = at;
            at += expected.len();
            if file.get(start..at) == Some(expected) {
                Ok(start)
            } else {
                Err(format!("what was written at 0x{start:X}, behind the main stream, is not what the tag holds"))
            }
        };
        for stream in &self.streams {
            match &stream.form {
                SideStreamForm::InFile { bytes, .. } => {
                    follows(bytes)?;
                }
                SideStreamForm::Open(tree) => {
                    let mut written = Vec::new();
                    tree.write(u32::from_be_bytes(stream.signature), &mut written).map_err(|error| error.to_string())?;
                    let start = follows(&written)?;
                    parse_side_stream(stream.signature, &TagBytes::of(written), start, Endian::Le)?;
                }
            }
        }
        if let Some(tail) = &self.tail {
            follows(&tail.bytes)?;
        }
        if at != file.len() {
            return Err(format!("{} bytes follow the last stream", file.len().saturating_sub(at)));
        }
        Ok(())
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
        tag.mark_monolithic(Vec::new());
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

    #[test]
    fn halo2_saves_replace_the_path_without_overwriting_the_old_file() {
        use crate::tag_files::tag_files_dx9::ClassicEngine;

        let tag = TagFile::new_classic(
            crate::test_kits::definition("halo2_mcc/biped.json"),
            ClassicEngine::Halo2V4,
        )
        .expect("a new Halo 2 biped");
        let dir = crate::test_kits::TempDir::new("blam-tags-halo2-replace");
        let bytes = tag.write_atomic_bytes().expect("encode the new biped");
        type Save = fn(&TagFile, &std::path::Path, &[u8]) -> std::io::Result<()>;
        let saves: [(&str, Save); 3] = [
            ("write", |tag, path, _| tag.write(path)),
            ("write-atomic", |tag, path, _| tag.write_atomic(path)),
            ("write-from-bytes", |tag, path, bytes| tag.write_atomic_from_bytes(path, bytes)),
        ];
        for (name, save) in saves {
            let path = dir.join(format!("{name}.biped"));
            let alias = dir.join(format!("{name}-original.biped"));
            std::fs::write(&path, b"original").expect("seed the destination");
            std::fs::hard_link(&path, &alias).expect("link to the original file");

            save(&tag, &path, &bytes).unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(std::fs::read(&path).unwrap(), bytes, "{name}");
            assert_eq!(std::fs::read(&alias).unwrap(), b"original", "{name}");
        }
    }

    /// Every save of every container form keeps a link a link, writes the tag
    /// it points to, and refuses a read-only tag, linked or not.
    #[test]
    fn saves_follow_links_and_refuse_read_only_tags() {
        use crate::tag_files::tag_files_dx9::ClassicEngine;

        type Save = fn(&TagFile, &std::path::Path) -> std::io::Result<()>;
        let saves: [(&str, Save); 3] = [
            ("write", |tag, path| tag.write(path)),
            ("write_atomic", |tag, path| tag.write_atomic(path)),
            ("write_atomic_from_bytes", |tag, path| tag.write_atomic_from_bytes(path, &tag.write_atomic_bytes()?)),
        ];
        let games = [
            ("haloce_mcc", Some(ClassicEngine::HaloCe)),
            ("halo2_mcc", Some(ClassicEngine::Halo2V4)),
            ("halo3_mcc", None),
            ("halo3odst_mcc", None),
            ("haloreach_mcc", None),
            ("halo4_mcc", None),
            ("halo2amp_mcc", None),
            ("haloce_evolved", None),
        ];
        for (game, classic) in games {
            let schema = crate::test_kits::definition(&format!("{game}/biped.json"));
            let tag = match classic {
                Some(engine) => TagFile::new_classic(schema, engine).unwrap_or_else(|error| panic!("{game}: {error}")),
                None => TagFile::new(schema).unwrap_or_else(|error| panic!("{game}: {error}")),
            };
            for (name, save) in saves {
                let dir = crate::test_kits::TempDir::new("blam-tags-save-guard");
                let path = dir.join("real.biped");
                std::fs::write(&path, b"original").unwrap();
                let writable = std::fs::metadata(&path).unwrap().permissions();
                let mut locked = writable.clone();
                locked.set_readonly(true);
                #[cfg_attr(not(unix), allow(unused_mut))]
                let mut names = vec![path.clone()];
                #[cfg(unix)]
                {
                    let link = dir.join("link.biped");
                    std::os::unix::fs::symlink(&path, &link).unwrap();
                    names.push(link);
                }

                std::fs::set_permissions(&path, locked).unwrap();
                for target in &names {
                    let error = save(&tag, target).expect_err("a read-only tag is not replaced");
                    assert_eq!(error.kind(), std::io::ErrorKind::PermissionDenied, "{game} {name}");
                    assert_eq!(std::fs::read(&path).unwrap(), b"original", "{game} {name}");
                }
                std::fs::set_permissions(&path, writable).unwrap();

                for target in &names {
                    std::fs::write(&path, b"original").unwrap();
                    let was_link = std::fs::symlink_metadata(target).unwrap().is_symlink();
                    save(&tag, target).unwrap_or_else(|error| panic!("{game} {name}: {error}"));
                    assert_eq!(std::fs::symlink_metadata(target).unwrap().is_symlink(), was_link, "{game} {name}");
                    assert_ne!(std::fs::read(&path).unwrap(), b"original", "{game} {name}: the tag stayed old");
                }
                assert_eq!(std::fs::read_dir(&dir).unwrap().count(), names.len(), "{game} {name} left a temp file");
            }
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
mod side_streams {
    use super::TagFile;
    use crate::tag_files::tag_fields::TagFieldData;
    use crate::tag_files::tag_files_sync::TagFileCheck;
    use crate::test_kits::definition;

    /// A Halo 3 bitmap with pixels large enough to stay in the file's bytes,
    /// empty blocks, a dependency list and import information, as a file.
    fn bitmap_file() -> Vec<u8> {
        let mut tag = TagFile::new(definition("halo3_mcc/bitmap.json")).expect("a new Halo 3 bitmap");
        tag.root_mut()
            .field_path_mut("processed pixel data")
            .expect("a bitmap has pixels")
            .set(TagFieldData::Data((0..40_000u32).map(|index| index as u8).collect()))
            .expect("set the pixels");
        tag.add_dependency_list(definition("halo3_mcc/tag_dependency_list.json")).expect("a dependency list");
        tag.add_import_info(definition("halo3_mcc/tag_import_information.json")).expect("import information");
        tag.write_to_bytes().expect("the bitmap writes")
    }

    /// Where the last chunk of this signature starts. Signatures are stored
    /// back to front in a little-endian file.
    fn last_chunk(file: &[u8], mut signature: [u8; 4]) -> usize {
        signature.reverse();
        file.windows(4).rposition(|bytes| *bytes == signature).expect("the chunk is there")
    }

    fn pixels(tag: &TagFile) -> Vec<u8> {
        tag.root().field_path("processed pixel data").and_then(|field| field.as_data()).expect("pixels").to_vec()
    }

    /// One edit of the main stream.
    fn edit(tag: &mut TagFile) {
        tag.root_mut()
            .field_path_mut("bitmaps")
            .and_then(|mut field| field.as_block_mut().map(|mut block| block.add_element()))
            .expect("a bitmap has a bitmaps block");
    }

    #[test]
    fn a_whole_tag_reads_and_writes_the_same_bytes_before_and_after_its_streams_are_asked_for() {
        let file = bitmap_file();
        let mut tag = TagFile::read_from_bytes(&file).expect("the bitmap reads");
        assert_eq!(tag.write_to_bytes().unwrap(), file);
        for (signature, present) in [(b"want", true), (b"info", true), (b"assd", false)] {
            assert_eq!(tag.has_side_stream(signature), present, "{}", signature.escape_ascii());
        }
        assert!(tag.dependency_list().is_some() && tag.import_info().is_some());
        assert!(tag.asset_depot_storage().is_none() && tag.read_warnings().is_empty());
        assert_eq!(tag.write_to_bytes().unwrap(), file, "asking changed what is written");
        // Opened for an edit, a stream is written from its tree: the same bytes.
        assert!(tag.dependency_list_mut().is_some() && tag.import_info_mut().is_some());
        assert_eq!(tag.write_to_bytes().unwrap(), file, "a tree writes what the file held");

        edit(&mut tag);
        let edited = tag.write_to_bytes().unwrap();
        assert_ne!(edited, file);
        let info = last_chunk(&file, *b"info");
        assert!(edited.ends_with(&file[info..]), "the edit reached the import information");
        let again = TagFile::read_from_bytes(&edited).expect("the edited bitmap reads");
        assert_eq!(pixels(&again), pixels(&tag));
        assert_eq!(again.write_to_bytes().unwrap(), edited);
    }

    /// Streams added to a tag land in the order the format has, whatever order
    /// they were added in, and a removed one is gone.
    #[test]
    fn added_streams_are_written_in_the_file_s_order() {
        let mut tag = TagFile::new(definition("halo3_mcc/bitmap.json")).expect("a new Halo 3 bitmap");
        let bare = tag.write_to_bytes().unwrap();
        tag.add_asset_depot_storage(definition("halo3_mcc/asset_depot_storage.json")).unwrap();
        tag.add_import_info(definition("halo3_mcc/tag_import_information.json")).unwrap();
        tag.add_dependency_list(definition("halo3_mcc/tag_dependency_list.json")).unwrap();
        let file = tag.write_to_bytes().unwrap();
        let places = [*b"want", *b"info", *b"assd"].map(|signature| last_chunk(&file, signature));
        assert!(places.is_sorted() && places[0] == bare.len(), "{places:?}");
        assert!(TagFile::read_from_bytes(&file).unwrap().read_warnings().is_empty());
        tag.remove_asset_depot_storage();
        tag.remove_import_info();
        tag.remove_dependency_list();
        assert_eq!(tag.write_to_bytes().unwrap(), bare);
    }

    /// The Halo 3 kit's `ivy_clump.render_model`: the last, empty block of the
    /// import information has a size far past the end of the file. The tag
    /// opens and says so, and a save of an edit to it keeps the damaged bytes.
    #[test]
    fn a_tag_with_damaged_import_information_opens_and_saves_it_unchanged() {
        let mut file = bitmap_file();
        let info = last_chunk(&file, *b"info");
        let size = last_chunk(&file, *b"tgbl") + 8;
        assert!(size > info, "the block is in the import information");
        file[size + 3] = 0xAD;

        let mut tag = TagFile::read_from_bytes(&file).expect("the main stream is whole");
        assert!(tag.has_side_stream(b"info"));
        assert!(tag.import_info().is_none() && tag.import_info_mut().is_none());
        assert!(tag.dependency_list().is_some(), "the stream in front of it is whole");
        let warnings = tag.read_warnings();
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].contains("import information") && warnings[0].contains("info"), "{warnings:?}");
        assert_eq!(tag.unsaveable_reason(), None);
        assert_eq!(tag.write_to_bytes().unwrap(), file);

        edit(&mut tag);
        let dir = crate::test_kits::TempDir::new("blam-tags-damaged-side-stream");
        let path = dir.join("ivy.bitmap");
        let bytes = tag.write_atomic_bytes().unwrap();
        let stamp = tag.save(&path, &bytes).expect("a tag damaged behind its main stream saves");
        assert_eq!(stamp.check(&path), TagFileCheck::Same);
        let saved = std::fs::read(&path).unwrap();
        assert_eq!(saved, bytes);
        assert!(saved.ends_with(&file[info..]), "the damaged bytes changed");

        // Removing it is a way to repair the file.
        tag.remove_import_info();
        assert!(tag.read_warnings().is_empty() && !tag.has_side_stream(b"info"));
        assert!(TagFile::read_from_bytes(&tag.write_to_bytes().unwrap()).unwrap().read_warnings().is_empty());
    }

    /// The Halo 3 kit's `y_set_fan_small_a.model_animation_graph`: a dependency
    /// list longer than its sizes say, so nothing behind it can be found. One
    /// warning, about the list, and all of it stays in the file.
    #[test]
    fn a_stream_longer_than_its_sizes_say_is_kept_with_all_that_follows_it() {
        let mut file = bitmap_file();
        let want = last_chunk(&file, *b"want");
        let size = last_chunk(&file[..last_chunk(&file, *b"info")], *b"bdat") + 8;
        assert!(size > want, "the chunk is in the dependency list");
        file[size] -= 4;

        let mut tag = TagFile::read_from_bytes(&file).expect("the main stream is whole");
        assert!(tag.has_side_stream(b"want") && tag.dependency_list().is_none());
        assert!(tag.dependency_list_mut().is_none() && tag.import_info().is_none());
        let warnings = tag.read_warnings();
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        assert!(warnings[0].contains("dependency list"), "{warnings:?}");
        assert_eq!(tag.write_to_bytes().unwrap(), file);

        // Adding a list leaves the damaged one alone, and building one anew
        // is refused rather than losing what is behind it.
        let schema = definition("halo3_mcc/tag_dependency_list.json");
        tag.add_dependency_list(&schema).unwrap();
        tag.rebuild_dependency_list(&schema).expect_err("where the damaged list ends is not known");
        assert_eq!(tag.write_to_bytes().unwrap(), file);
        tag.remove_dependency_list();
        tag.rebuild_dependency_list(&schema).expect("nothing is in the way");
        assert!(tag.dependency_list().is_some() && tag.read_warnings().is_empty());
    }

    /// Bytes behind the last stream and a second stream of a kind are kept, and
    /// each is one warning.
    #[test]
    fn unknown_bytes_and_a_second_stream_are_kept_behind_the_streams() {
        let whole = bitmap_file();
        let second = whole[last_chunk(&whole, *b"info")..].to_vec();
        for extra in [b"junk".to_vec(), vec![0; 100], second] {
            let file = [whole.clone(), extra].concat();
            let mut tag = TagFile::read_from_bytes(&file).expect("the main stream is whole");
            assert_eq!(tag.read_warnings().len(), 1, "{:?}", tag.read_warnings());
            assert!(tag.dependency_list().is_some() && tag.import_info().is_some(), "the streams in front are whole");
            assert_eq!(tag.write_to_bytes().unwrap(), file);
            // A stream attached to it goes in front of them.
            tag.add_asset_depot_storage(definition("halo3_mcc/asset_depot_storage.json")).unwrap();
            let bytes = tag.write_atomic_bytes().unwrap();
            let dir = crate::test_kits::TempDir::new("blam-tags-kept-tail");
            tag.save(&dir.join("tail.bitmap"), &bytes).expect("the tag saves");
            let again = TagFile::read(dir.join("tail.bitmap")).unwrap();
            assert!(again.asset_depot_storage().is_some());
            assert_eq!(again.read_warnings().len(), 1);
        }
    }

    /// A tag now opens with its side streams cut off, so a save checks what it
    /// wrote behind the main stream itself: bytes cut there are refused.
    #[test]
    fn a_save_cut_off_behind_the_main_stream_is_refused() {
        let tag = TagFile::read_from_vec(bitmap_file()).unwrap();
        let bytes = tag.write_atomic_bytes().unwrap();
        let dir = crate::test_kits::TempDir::new("blam-tags-cut-side-stream");
        let path = dir.join("cut.bitmap");
        std::fs::write(&path, b"original").unwrap();
        for length in [last_chunk(&bytes, *b"want"), last_chunk(&bytes, *b"info"), bytes.len() - 1] {
            let error = tag.save(&path, &bytes[..length]).expect_err("the save is cut");
            assert_eq!(error.kind(), std::io::ErrorKind::InvalidData, "{length}");
            assert_eq!(std::fs::read(&path).unwrap(), b"original", "{length}");
        }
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
        original.mark_monolithic(vec!["a warning the read raised".to_owned()]);
        let before = original.write_to_bytes().expect("the original writes");

        let mut copy = original.clone();
        assert_eq!(copy.write_to_bytes().expect("the clone writes"), before);
        assert!(copy.is_from_monolithic_build(), "the clone forgot where it came from");
        assert_eq!(copy.read_warnings(), ["a warning the read raised"]);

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
