//! The source files a tag's importer baked into it, and writing them back out.
//!
//! When Tool builds a tag from source (a `.JMS`, `.JMA`, `.ASS`, a texture)
//! it can record each file it read in the tag's import info: the path it
//! saw on the authoring machine (`c:\mcc\release\h3\source\…\foo.JMS`), the
//! file's size and checksum, and its bytes zlib-compressed in the
//! `files[].zipped data` field. Gen3+ tags carry this in the `info` stream;
//! classic Halo 2 tags carry it as a root `import info` block.
//!
//! The shell's `extract-import-info` and Baboon's import-info export each
//! walked `files[]` and ran their own decompress loop; both read through
//! here now. A recorded path is untrusted data: [`ImportFile::relative_path`]
//! puts it through [`contained_path`], so nothing written can land outside
//! the folder the caller chose.
//!
//! The gen3 tools record `size` as the uncompressed byte count and
//! `checksum` as [`import_checksum`] of those bytes, and compress them at
//! zlib level 9 (H3 MCC tool `sub_14081CD80`, "failed to add import info").
//! [`tag_files`] turns the size and checksum check on for those; classic
//! Halo CE tools write no import info, and classic Halo 2's writer is not
//! checked yet, so its root block is read without the check.
//!
//! `MAXIMUM_TAG_IMPORT_FILE_ZIPPED_DATA_SIZE_IN_BYTES` is 160 MiB, so a single
//! file can be large: [`ImportFile::write_to`] streams the decompressor into
//! a temp file beside the target rather than holding it in memory.

use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use flate2::read::ZlibDecoder;

use crate::io::atomic::{create_parent_dir, replace_file, Commit};
use crate::paths::{contained_path, UnsafePath};
use crate::tag_files::tag_groups::{stream_root, stream_root_mut, TagStructMut};
use crate::{TagFieldData, TagFile, TagStruct};

impl TagFile {
    /// Root element of the `info` stream — import / source metadata —
    /// if this tag has one that reads.
    pub fn import_info(&self) -> Option<TagStruct<'_>> {
        stream_root(self.side_stream(*b"info")?)
    }

    /// Mutable counterpart of [`TagFile::import_info`].
    pub fn import_info_mut(&mut self) -> Option<TagStructMut<'_>> {
        stream_root_mut(self.side_stream_mut(*b"info")?)
    }
}

/// The struct holding a tag's import info: the gen3+ `info` stream, or a
/// classic tag's first root `import info` block element. `None` when the
/// tag has neither.
pub fn import_info_struct(tag: &TagFile) -> Option<TagStruct<'_>> {
    tag.import_info().or_else(|| {
        tag.root()
            .field("import info")
            .and_then(|field| field.as_block())
            .and_then(|block| block.element(0))
    })
}

/// The header an import info carries beside its files: who built the tag,
/// when, and with which build of the importer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ImportInfoHeader {
    /// The importer's `build` number.
    pub build: Option<i32>,
    /// The importer's `version` text.
    pub version: Option<String>,
    /// The `import date` text.
    pub import_date: Option<String>,
    /// The `culprit` (the user who ran the import).
    pub culprit: Option<String>,
}

impl ImportInfoHeader {
    /// Read the header fields of an import info struct.
    pub fn read(info: &TagStruct<'_>) -> Self {
        Self {
            build: info.field("build").and_then(|f| f.value()).and_then(|v| match v {
                TagFieldData::LongInteger(n) => Some(n),
                _ => None,
            }),
            version: read_string(info, "version"),
            import_date: read_string(info, "import date"),
            culprit: read_string(info, "culprit"),
        }
    }
}

/// The checksum the gen3 tools record for an import file: the bitwise NOT
/// of the standard CRC-32 of its uncompressed bytes. H3 MCC tool
/// `sub_14081CD80` stores `sub_1407E64E0(0xFFFFFFFF, bytes, size)`, a
/// reflected CRC-32 table loop (polynomial `0xEDB88320`) started at
/// `0xFFFFFFFF` with no final XOR.
pub fn import_checksum(bytes: &[u8]) -> u32 {
    !crc32fast::hash(bytes)
}

/// How an extracted file disagrees with what its tag recorded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImportMismatch {
    /// The uncompressed size is not the recorded `size`.
    Size { recorded: u64, actual: u64 },
    /// The bytes' [`import_checksum`] is not the recorded `checksum`.
    Checksum { recorded: u32, actual: u32 },
}

impl std::fmt::Display for ImportMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Size { recorded, actual } => {
                write!(f, "decompressed to {actual} bytes, but the tag records {recorded}")
            }
            Self::Checksum { recorded, actual } => {
                write!(f, "checksum {actual:08x}, but the tag records {recorded:08x}")
            }
        }
    }
}

/// What [`ImportFile::write_to_checked`] wrote.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Extracted {
    /// The decompressed size.
    pub size: u64,
    /// How the bytes disagree with the recorded size and checksum, when
    /// the file [checks them](ImportFile::checked) and they do.
    pub mismatch: Option<ImportMismatch>,
}

/// One recorded source file.
#[derive(Debug, Clone)]
pub struct ImportFile<'a> {
    /// Its row in `files[]`.
    pub index: usize,
    /// The path the importer recorded, or `file_<index>` when it recorded
    /// none (or only white space). Untrusted: write through
    /// [`relative_path`](Self::relative_path).
    pub path: String,
    /// The file's size before compression, as recorded.
    pub size: u64,
    /// The recorded checksum.
    pub checksum: u32,
    /// The zlib-compressed bytes.
    pub zipped: &'a [u8],
    /// Whether `size` and `checksum` follow the gen3 tools' rule and are
    /// checked on extraction. [`tag_files`] sets it for the `info` stream;
    /// [`files`] leaves it off.
    pub checked: bool,
}

/// Every file a tag's import info records ([`import_info_struct`]), with
/// the size and checksum check on when the import info is the gen3 `info`
/// stream. `None` when the tag has no import info or it has no `files`
/// block.
pub fn tag_files(tag: &TagFile) -> Option<Vec<ImportFile<'_>>> {
    let checked = tag.import_info().is_some();
    let mut found = files(&import_info_struct(tag)?)?;
    for file in &mut found {
        file.checked = checked;
    }
    Some(found)
}

/// Every file an import info struct records, in `files[]` order. `None`
/// when the struct has no `files` block.
pub fn files<'a>(info: &TagStruct<'a>) -> Option<Vec<ImportFile<'a>>> {
    let files = info.field("files").and_then(|f| f.as_block())?;
    Some(
        files
            .iter()
            .enumerate()
            .map(|(index, file)| ImportFile {
                index,
                path: read_string(&file, "path")
                    .filter(|path| !path.trim().is_empty())
                    .unwrap_or_else(|| format!("file_{index}")),
                size: long_integer(&file, "size").map_or(0, |n| n as u32 as u64),
                checksum: long_integer(&file, "checksum").map_or(0, |n| n as u32),
                zipped: file.field("zipped data").and_then(|f| f.as_data()).unwrap_or(&[]),
                checked: false,
            })
            .collect(),
    )
}

impl ImportFile<'_> {
    /// The recorded path as a relative path that cannot leave the folder it
    /// is joined onto, or why it cannot be one ([`contained_path`]).
    pub fn relative_path(&self) -> Result<PathBuf, UnsafePath> {
        contained_path(&self.path)
    }

    /// Whether the tag lists this file but stores none of its bytes: an empty
    /// `zipped data` (any file, even an empty one, compresses to a zlib
    /// header). Reach's shipped characters keep each source's path and size
    /// and strip the data.
    pub fn stores_no_bytes(&self) -> bool {
        self.zipped.is_empty()
    }

    /// The error [`decompress`](Self::decompress) and
    /// [`write_to`](Self::write_to) return for a file that
    /// [stores no bytes](Self::stores_no_bytes), instead of zlib's
    /// "incomplete deflate stream".
    fn no_bytes_error(&self) -> io::Error {
        io::Error::new(io::ErrorKind::InvalidData, NO_BYTES)
    }

    /// How `size` decompressed bytes with checksum `checksum` disagree with
    /// what the tag recorded; `None` when they agree or the file is not
    /// [checked](Self::checked).
    pub fn mismatch(&self, size: u64, checksum: u32) -> Option<ImportMismatch> {
        if !self.checked {
            None
        } else if size != self.size {
            Some(ImportMismatch::Size { recorded: self.size, actual: size })
        } else if checksum != self.checksum {
            Some(ImportMismatch::Checksum { recorded: self.checksum, actual: checksum })
        } else {
            None
        }
    }

    /// The file's bytes, decompressed in full.
    pub fn decompress(&self) -> io::Result<Vec<u8>> {
        if self.stores_no_bytes() {
            return Err(self.no_bytes_error());
        }
        let mut bytes = Vec::new();
        ZlibDecoder::new(self.zipped).read_to_end(&mut bytes)?;
        Ok(bytes)
    }

    /// Decompress the file to `target`, creating its folder, and return the
    /// decompressed size. [`write_to_checked`](Self::write_to_checked) also
    /// says whether the bytes match the recorded size and checksum.
    pub fn write_to(&self, target: &Path) -> io::Result<u64> {
        self.write_to_checked(target).map(|written| written.size)
    }

    /// Decompress the file to `target`, creating its folder, and return the
    /// decompressed size and any [mismatch](Self::mismatch) with what the
    /// tag recorded. A mismatch is reported, not refused: the bytes are
    /// still what the tag holds.
    ///
    /// The bytes stream into a temp file beside `target` that replaces it only
    /// once the whole stream has decoded: a corrupt stream found part-way
    /// through leaves whatever was at `target` before, never a truncated file
    /// that looks like a source file.
    pub fn write_to_checked(&self, target: &Path) -> io::Result<Extracted> {
        if self.stores_no_bytes() {
            return Err(self.no_bytes_error());
        }
        create_parent_dir(target)?;
        let mut decoder = ZlibDecoder::new(self.zipped);
        let mut total = 0u64;
        let mut crc = crc32fast::Hasher::new();
        replace_file(
            target,
            Commit::Rename,
            |writer| {
                let mut buf = vec![0u8; 64 * 1024];
                loop {
                    let n = decoder.read(&mut buf)?;
                    if n == 0 {
                        return Ok(());
                    }
                    writer.write_all(&buf[..n])?;
                    crc.update(&buf[..n]);
                    total += n as u64;
                }
            },
            |_| Ok::<(), io::Error>(()),
        )?;
        Ok(Extracted { size: total, mismatch: self.mismatch(total, !crc.finalize()) })
    }
}

/// What a file that [stores no bytes](ImportFile::stores_no_bytes) reports.
pub const NO_BYTES: &str = "the tag lists this file but stores none of its bytes";

fn read_string(s: &TagStruct<'_>, name: &str) -> Option<String> {
    s.field(name).and_then(|f| f.value()).and_then(|v| match v {
        TagFieldData::String(s) | TagFieldData::LongString(s) => Some(s),
        _ => None,
    })
}

fn long_integer(s: &TagStruct<'_>, name: &str) -> Option<i32> {
    s.field(name).and_then(|f| f.value()).and_then(|v| match v {
        TagFieldData::LongInteger(n) => Some(n),
        _ => None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::ZlibEncoder;
    use flate2::Compression;

    fn zlib(bytes: &[u8]) -> Vec<u8> {
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(bytes).unwrap();
        encoder.finish().unwrap()
    }

    fn file<'a>(path: &str, zipped: &'a [u8]) -> ImportFile<'a> {
        ImportFile { index: 0, path: path.to_owned(), size: 0, checksum: 0, zipped, checked: false }
    }

    /// The gen3 checksum is the bitwise NOT of the standard CRC-32
    /// (`crc32("123456789") = 0xCBF43926`).
    #[test]
    fn the_import_checksum_is_not_crc32() {
        assert_eq!(import_checksum(b"123456789"), !0xCBF4_3926);
        assert_eq!(import_checksum(b""), 0xFFFF_FFFF);
    }

    /// A checked file reports a wrong size or checksum and still writes;
    /// an unchecked one (classic Halo 2) reports nothing.
    #[test]
    fn a_checked_file_reports_a_size_or_checksum_mismatch() {
        let dir = std::env::temp_dir().join(format!("blam-tags-import-check-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let bytes = b"version 8210\n";
        let zipped = zlib(bytes);
        let target = dir.join("rock.JMS");
        let good = ImportFile { size: 13, checksum: import_checksum(bytes), checked: true, ..file("rock.JMS", &zipped) };
        assert_eq!(good.write_to_checked(&target).unwrap(), Extracted { size: 13, mismatch: None });

        let short = ImportFile { size: 12, ..good.clone() };
        assert_eq!(
            short.write_to_checked(&target).unwrap().mismatch,
            Some(ImportMismatch::Size { recorded: 12, actual: 13 })
        );
        let wrong = ImportFile { checksum: crc32fast::hash(bytes), ..good.clone() };
        assert_eq!(
            wrong.write_to_checked(&target).unwrap().mismatch,
            Some(ImportMismatch::Checksum { recorded: crc32fast::hash(bytes), actual: import_checksum(bytes) })
        );
        assert!(target.exists());
        let unchecked = ImportFile { checked: false, ..wrong };
        assert_eq!(unchecked.write_to_checked(&target).unwrap().mismatch, None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A recorded `..\..\x` is refused, so nothing lands above the output
    /// folder; an ordinary path keeps its folders below it.
    #[test]
    fn a_recorded_path_never_leaves_the_output_folder() {
        assert_eq!(file("..\\..\\x", &[]).relative_path(), Err(UnsafePath::ParentDirectory));
        assert_eq!(
            file("c:\\mcc\\source\\rock.JMS", &[]).relative_path(),
            Ok(PathBuf::from("mcc").join("source").join("rock.JMS"))
        );
    }

    #[test]
    fn a_file_decompresses_to_its_target_and_a_corrupt_one_leaves_nothing() {
        let dir = crate::test_kits::TempDir::new("blam-tags-import-info");
        let zipped = zlib(b"version 8210\n");
        let target = dir.join("a").join("rock.JMS");
        assert_eq!(file("rock.JMS", &zipped).write_to(&target).unwrap(), 13);
        assert_eq!(std::fs::read(&target).unwrap(), b"version 8210\n");
        assert_eq!(file("rock.JMS", &zipped).decompress().unwrap(), b"version 8210\n");

        let stripped = dir.join("stripped.JMS");
        let error = file("stripped.JMS", &[]).write_to(&stripped).unwrap_err();
        assert_eq!(error.to_string(), NO_BYTES);
        assert_eq!(file("stripped.JMS", &[]).decompress().unwrap_err().to_string(), NO_BYTES);
        assert!(!stripped.exists());

        let bad = dir.join("bad.ass");
        assert!(file("bad.ass", b"not a zlib stream at all").write_to(&bad).is_err());
        assert!(!bad.exists());
    }
}
