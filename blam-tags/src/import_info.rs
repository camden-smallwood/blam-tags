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
//! `MAXIMUM_TAG_IMPORT_FILE_ZIPPED_DATA_SIZE_IN_BYTES` is 160 MiB, so a single
//! file can be large: [`ImportFile::write_to`] streams the decompressor into
//! a temp file beside the target rather than holding it in memory.

use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

use flate2::read::ZlibDecoder;

use crate::io::atomic::{create_parent_dir, replace_file, Commit};
use crate::paths::{contained_path, UnsafePath};
use crate::{TagFieldData, TagFile, TagStruct};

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
    /// decompressed size.
    ///
    /// The bytes stream into a temp file beside `target` that replaces it only
    /// once the whole stream has decoded: a corrupt stream found part-way
    /// through leaves whatever was at `target` before, never a truncated file
    /// that looks like a source file.
    pub fn write_to(&self, target: &Path) -> io::Result<u64> {
        if self.stores_no_bytes() {
            return Err(self.no_bytes_error());
        }
        create_parent_dir(target)?;
        let mut decoder = ZlibDecoder::new(self.zipped);
        let mut total = 0u64;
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
                    total += n as u64;
                }
            },
            |_| Ok::<(), io::Error>(()),
        )?;
        Ok(total)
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
        ImportFile { index: 0, path: path.to_owned(), size: 0, checksum: 0, zipped }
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
        let dir = std::env::temp_dir().join(format!("blam-tags-import-info-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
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
        let _ = std::fs::remove_dir_all(&dir);
    }
}
