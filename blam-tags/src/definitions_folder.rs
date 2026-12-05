//! Reading one game's definitions folder (`definitions/<game>`): its
//! `_meta.json` and its group files.
//!
//! The element labels, their checker, the string editors, the string text
//! syntax and the index targets each read the same folder. They used to do it
//! each their own way: one sorted the group files and stripped a byte-order
//! mark, another did neither, one failed on a missing `_meta.json` while the
//! rest read it as empty. Load order changes the result wherever a map is
//! keyed by a name more than one file uses, so every loader now reads through
//! these, by one rule:
//!
//! - group files are the folder's `*.json` files whose names don't start with
//!   `_`, in file-name order;
//! - a leading UTF-8 byte-order mark is skipped;
//! - a missing `_meta.json` reads as the meta type's default.

use std::path::{Path, PathBuf};

use serde::de::DeserializeOwned;

/// Why a definitions file could not be read: the file it was, and the cause.
#[derive(Debug)]
pub(crate) enum ReadError {
    Io(PathBuf, std::io::Error),
    Json(PathBuf, serde_json::Error),
}

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(path, error) => write!(f, "{}: {error}", path.display()),
            Self::Json(path, error) => write!(f, "{}: {error}", path.display()),
        }
    }
}

impl ReadError {
    /// The I/O error with the file named in its message, for error types
    /// that carry a bare [`std::io::Error`].
    pub(crate) fn into_io(self) -> Result<std::io::Error, (PathBuf, serde_json::Error)> {
        match self {
            Self::Io(path, error) => Ok(std::io::Error::new(error.kind(), format!("{}: {error}", path.display()))),
            Self::Json(path, error) => Err((path, error)),
        }
    }
}

/// `bytes` without a leading UTF-8 byte-order mark.
fn without_bom(bytes: &[u8]) -> &[u8] {
    bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(bytes)
}

/// `game_dir`'s `_meta.json`, or `T::default()` when the folder has none.
pub(crate) fn read_meta<T: DeserializeOwned + Default>(game_dir: &Path) -> Result<T, ReadError> {
    let path = meta_path(game_dir);
    match std::fs::read(&path) {
        Ok(bytes) => serde_json::from_slice(without_bom(&bytes)).map_err(|error| ReadError::Json(path, error)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(T::default()),
        Err(error) => Err(ReadError::Io(path, error)),
    }
}

/// Where `game_dir`'s `_meta.json` is, for loaders that name it in errors.
pub(crate) fn meta_path(game_dir: &Path) -> PathBuf {
    game_dir.join("_meta.json")
}

/// One group file of a game's folder.
pub(crate) struct GroupFile {
    pub(crate) path: PathBuf,
    /// The file name without `.json`: the group's name.
    pub(crate) stem: String,
}

impl GroupFile {
    /// The file parsed as `T`.
    pub(crate) fn read<T: DeserializeOwned>(&self) -> Result<T, ReadError> {
        let bytes = std::fs::read(&self.path).map_err(|error| ReadError::Io(self.path.clone(), error))?;
        serde_json::from_slice(without_bom(&bytes)).map_err(|error| ReadError::Json(self.path.clone(), error))
    }
}

/// The group files of `game_dir`, in file-name order. A file name that is not
/// UTF-8 names no group and is left out.
pub(crate) fn group_files(game_dir: &Path) -> Result<Vec<GroupFile>, ReadError> {
    let io = |error| ReadError::Io(game_dir.to_owned(), error);
    let mut entries = std::fs::read_dir(game_dir)
        .map_err(io)?
        .collect::<Result<Vec<_>, _>>()
        .map_err(io)?;
    entries.sort_by_key(std::fs::DirEntry::file_name);
    Ok(entries
        .into_iter()
        .filter_map(|entry| {
            let name = entry.file_name();
            let stem = name.to_str()?.strip_suffix(".json")?;
            (!stem.starts_with('_')).then(|| GroupFile { path: entry.path(), stem: stem.to_owned() })
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(label: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!("definitions_folder_{label}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    /// Group files come sorted, without `_` files or other extensions, and a
    /// byte-order mark doesn't stop one parsing.
    #[test]
    fn group_files_are_sorted_and_skip_underscored_files() {
        let dir = scratch("sorted");
        std::fs::write(dir.join("b.json"), b"\xEF\xBB\xBF{\"n\": 2}").unwrap();
        std::fs::write(dir.join("a.json"), b"{\"n\": 1}").unwrap();
        std::fs::write(dir.join("_meta.json"), b"{}").unwrap();
        std::fs::write(dir.join("c.txt"), b"").unwrap();
        let files = group_files(&dir).unwrap();
        let stems: Vec<_> = files.iter().map(|file| file.stem.as_str()).collect();
        assert_eq!(stems, ["a", "b"]);
        let second: serde_json::Value = files[1].read().unwrap();
        assert_eq!(second["n"], 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A folder with no `_meta.json` reads the default; a malformed one is an
    /// error naming it.
    #[test]
    fn a_missing_meta_reads_as_default_and_a_bad_one_is_an_error() {
        let dir = scratch("meta");
        let meta: serde_json::Value = read_meta(&dir).unwrap();
        assert!(meta.is_null());
        std::fs::write(dir.join("_meta.json"), b"{").unwrap();
        assert!(matches!(read_meta::<serde_json::Value>(&dir), Err(ReadError::Json(path, _)) if path.ends_with("_meta.json")));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
