//! Replacing a file on disk without ever leaving it half written.
//!
//! Every engine writer that replaces a user's file goes through here: tag
//! saves ([`crate::TagFile::write`], [`crate::TagFile::write_atomic`]), the
//! IoStore container writers, and the source-file exports in
//! [`crate::extract`]. The steps are always the same:
//!
//! 1. create a unique hidden temp file beside the target (same folder, so the
//!    same volume), with `create_new` so two writers never share one;
//! 2. write it through a [`BufWriter`], then flush with the error kept (a
//!    `BufWriter`'s drop flushes but throws the error away, which could lose
//!    the last buffered bytes with `Ok` returned) and `sync_all`;
//! 3. run the caller's check on the finished temp file;
//! 4. only then commit it over the target, as [`Commit`] says.
//!
//! A failure at any step before the commit leaves the target as it was and
//! removes the temp file.
//!
//! The temp file is named `.<file name>.blam-save-<pid>-<n>.tmp`. Baboon's
//! file watch recognizes its own saves by the `.blam-save-<pid>-` part, so
//! that part of the name is load-bearing.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};

/// How a finished temp file replaces its target.
///
/// There are two because the tag save has always copied over its target and
/// why is not recorded: renaming would replace the file's identity (hard
/// links, ACLs, anything watching that one file, the running game's tag
/// live-reload among them), and whether that matters can only be checked on
/// Windows. Until it is, the tag save keeps [`Commit::CopyOver`] and
/// everything else renames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Commit {
    /// Rename the temp file onto the target: atomic, the target is the old
    /// file or the new one and never anything between. `std::fs::rename`
    /// replaces an existing target on every platform (`MoveFileExW` with
    /// `MOVEFILE_REPLACE_EXISTING`, or its POSIX-semantics successor, on
    /// Windows).
    Rename,
    /// Copy the verified temp file over the target, keeping the target's
    /// identity, then remove the temp file. Not atomic: a crash part way
    /// through the copy can leave the target truncated, though never with a
    /// failed encode in it, since the copy only starts once the temp file
    /// is complete and verified. `std::fs::copy` overwrites an existing
    /// target on every platform (`CopyFileExW` with no fail-if-exists flag
    /// on Windows). Removing the temp file afterwards is best effort: the
    /// target is already written, and a leftover temp file beside it is
    /// harmless.
    CopyOver,
}

/// Replace `path` with what `write` produces, once `verify` accepts it.
///
/// `write` fills the temp file through a buffered writer; `verify` gets the
/// temp file's path after it is flushed and synced, and can read it back.
/// The parent folder must exist (see [`create_parent_dir`]). On any error
/// the target is left as it was and the temp file is removed.
pub fn replace_file<E: From<io::Error>>(
    path: &Path,
    commit: Commit,
    write: impl FnOnce(&mut BufWriter<File>) -> Result<(), E>,
    verify: impl FnOnce(&Path) -> Result<(), E>,
) -> Result<(), E> {
    let (temp, file) = create_temp_sibling(path)?;
    let result = (|| {
        let mut writer = BufWriter::with_capacity(64 * 1024, file);
        write(&mut writer)?;
        let file = finish(writer)?;
        file.sync_all()?;
        drop(file);
        verify(&temp)?;
        commit_temp(&temp, path, commit)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temp);
    }
    result
}

/// Replace `path` with `bytes`: [`replace_file`] with nothing to verify.
pub fn replace_file_with_bytes(path: &Path, bytes: &[u8], commit: Commit) -> io::Result<()> {
    replace_file(path, commit, |writer| writer.write_all(bytes), |_| Ok(()))
}

/// Create a new, empty temp file beside `path`, named so no other writer,
/// in this process or another, picks the same one. For a writer that commits several files together (an
/// IoStore container's `.ucas`, `.utoc` and `.pak`); one file at a time
/// goes through [`replace_file`].
pub fn create_temp_sibling(path: &Path) -> io::Result<(PathBuf, File)> {
    let parent = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        _ => PathBuf::from("."),
    };
    let file_name = path.file_name().ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidInput, "save path has no file name")
    })?;
    let base_name = format!(".{}", file_name.to_string_lossy());
    let pid = std::process::id();
    for attempt in 0..1000u32 {
        let temp = parent.join(format!("{base_name}.blam-save-{pid}-{attempt}.tmp"));
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&temp) {
            Ok(file) => return Ok((temp, file)),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "could not allocate a unique temp save path",
    ))
}

/// Create the folder `path` will be written into, if it is missing. Kept
/// apart from [`replace_file`] because not every writer wants it: putting an
/// IoStore container's original table of contents back must fail when its
/// folder has gone, not recreate the folder.
pub fn create_parent_dir(path: &Path) -> io::Result<()> {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => std::fs::create_dir_all(parent),
        _ => Ok(()),
    }
}

/// Commit a finished temp file (from [`create_temp_sibling`], already
/// flushed and synced) over `path`.
pub fn commit_temp(temp: &Path, path: &Path, commit: Commit) -> io::Result<()> {
    match commit {
        Commit::Rename => std::fs::rename(temp, path),
        Commit::CopyOver => {
            std::fs::copy(temp, path)?;
            let _ = std::fs::remove_file(temp);
            Ok(())
        }
    }
}

/// Flush a buffered writer and hand back what it wrapped, keeping the error
/// a drop would discard.
fn finish<W: Write>(writer: BufWriter<W>) -> io::Result<W> {
    writer.into_inner().map_err(|error| error.into_error())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A folder of its own, so "nothing was left behind" can be said of it.
    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "blam-tags-atomic-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|since| since.subsec_nanos())
                .unwrap_or(0),
        ));
        std::fs::create_dir_all(&dir).expect("a scratch folder");
        dir
    }

    fn entries(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .expect("the folder is still there")
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    /// A sink whose every write fails: anything left in a `BufWriter`'s
    /// buffer only reaches it when the buffer is flushed.
    #[derive(Debug)]
    struct Refuses;

    impl Write for Refuses {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(io::Error::other("the disk is full"))
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    /// Bytes still in the buffer when the writer is finished must surface
    /// their write error, not vanish the way a drop would let them.
    #[test]
    fn a_write_that_fails_when_the_buffer_is_flushed_is_an_error() {
        let mut writer = BufWriter::new(Refuses);
        writer.write_all(b"small enough to sit in the buffer").expect("buffered, not yet written");
        let error = finish(writer).expect_err("the flush fails");
        assert_eq!(error.to_string(), "the disk is full");
    }

    #[test]
    fn every_commit_replaces_the_target_and_leaves_only_it() {
        for commit in [Commit::Rename, Commit::CopyOver] {
            let dir = scratch("commit");
            let path = dir.join("target.bin");
            std::fs::write(&path, b"old").unwrap();
            replace_file_with_bytes(&path, b"new contents", commit).expect("the replace succeeds");
            assert_eq!(std::fs::read(&path).unwrap(), b"new contents", "{commit:?}");
            assert_eq!(entries(&dir), ["target.bin"], "{commit:?}");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn a_missing_parent_folder_is_refused_unless_it_is_created_first() {
        let dir = scratch("parent");
        let path = dir.join("a").join("b").join("target.bin");
        let error = replace_file_with_bytes(&path, b"x", Commit::Rename).expect_err("no folder to write into");
        assert_eq!(error.kind(), io::ErrorKind::NotFound);
        assert_eq!(entries(&dir), Vec::<String>::new(), "a failed replace created a folder");
        create_parent_dir(&path).expect("the folders are created");
        replace_file_with_bytes(&path, b"x", Commit::Rename).expect("the replace succeeds");
        assert_eq!(std::fs::read(&path).unwrap(), b"x");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A failed write or a refused check leaves the target alone, for both
    /// commits, and removes the temp file.
    #[test]
    fn a_failed_write_or_check_leaves_the_target_and_no_temp_file() {
        for commit in [Commit::Rename, Commit::CopyOver] {
            let dir = scratch("failure");
            let path = dir.join("target.bin");
            std::fs::write(&path, b"original").unwrap();

            let error = replace_file(
                &path,
                commit,
                |writer| {
                    writer.write_all(b"partial")?;
                    Err(io::Error::other("the encoder gave up"))
                },
                |_| Ok(()),
            )
            .expect_err("the write fails");
            assert_eq!(error.to_string(), "the encoder gave up");
            assert_eq!(std::fs::read(&path).unwrap(), b"original", "{commit:?}");
            assert_eq!(entries(&dir), ["target.bin"], "{commit:?}");

            let mut checked = None;
            let error = replace_file(
                &path,
                commit,
                |writer| writer.write_all(b"bad"),
                |temp| {
                    // The check sees the finished temp file, not the target.
                    checked = Some(std::fs::read(temp)?);
                    Err(io::Error::new(io::ErrorKind::InvalidData, "does not read back"))
                },
            )
            .expect_err("the check refuses it");
            assert_eq!(error.kind(), io::ErrorKind::InvalidData);
            assert_eq!(checked.as_deref(), Some(&b"bad"[..]));
            assert_eq!(std::fs::read(&path).unwrap(), b"original", "{commit:?}");
            assert_eq!(entries(&dir), ["target.bin"], "{commit:?}");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    /// The temp file's name carries the `.blam-save-<pid>-` marker that
    /// Baboon's file watch uses to recognize its own saves.
    #[test]
    fn the_temp_file_is_hidden_beside_the_target_and_carries_the_save_marker() {
        let dir = scratch("name");
        let (temp, file) = create_temp_sibling(&dir.join("x.model")).expect("a temp file");
        drop(file);
        assert_eq!(temp.parent(), Some(dir.as_path()));
        let name = temp.file_name().unwrap().to_string_lossy().into_owned();
        assert!(name.starts_with(".x.model."), "{name}");
        assert!(name.contains(&format!(".blam-save-{}-", std::process::id())), "{name}");
        let (second, _) = create_temp_sibling(&dir.join("x.model")).expect("a second temp file");
        assert_ne!(temp, second, "two writers never share a temp file");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
