//! Replacing a file on disk without ever leaving it half written.
//!
//! Every engine writer that replaces a user's file goes through here: tag
//! saves ([`crate::TagFile::write`], [`crate::TagFile::write_atomic`]), the
//! IoStore container writers, and the source-file exports in
//! `blam_tags::extract`. The steps are always the same:
//!
//! 1. decide which file is replaced ([`write_target`]): a link is followed,
//!    a read-only file is refused;
//! 2. create a unique dot-prefixed temp file beside the target (same folder, so the
//!    same volume), with `create_new` so two writers never share one;
//! 3. write it through a [`BufWriter`], then flush with the error kept (a
//!    `BufWriter`'s drop flushes but throws the error away, which could lose
//!    the last buffered bytes with `Ok` returned) and `sync_all`;
//! 4. run the caller's check on the finished temp file;
//! 5. only then commit it over the target, as [`Commit`] says.
//!
//! A failure at any step before the commit leaves the target as it was and
//! attempts to remove the temp file. A forced exit can leave the temp file
//! behind. The parent directory is not synced after a rename.
//!
//! The temp file is named `.<file name>.blam-save-<pid>-<n>.tmp`. Baboon's
//! file watch recognizes its own saves by the `.blam-save-<pid>-` part, so
//! that part of the name is load-bearing. Scans for tags pass the whole
//! pattern over ([`is_temp_file_name`]).

use std::borrow::Cow;
use std::ffi::OsStr;
use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::tag_files::tag_files_sync::TagFileStamp;

/// What marks a temp file's name, before the process id.
const TEMP_MARKER: &str = ".blam-save-";
/// What a temp file's name ends in.
const TEMP_EXTENSION: &str = ".tmp";

/// How a finished temp file replaces its target.
///
/// Tag saves use [`Commit::Rename`]: the destination receives the staged
/// file's identity, and existing hard links still refer to the old file.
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

/// Whether a finished temp file is forced to the disk before it is committed.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Durability {
    Synced,
    Unsynced,
}

/// The file a save to `path` replaces, or why it may not be replaced.
///
/// A rename puts a new file at the name it is given, whatever was there. Over
/// a link that would leave the linked file old and the link gone, so the
/// link's own target is returned and the link stays. Over a read-only file it
/// would succeed wherever the folder can be written (everywhere but Windows),
/// so read-only is refused here, as writing into the file would be.
///
/// [`replace_file`] applies this itself. A writer that commits several files
/// together asks for each of them before it changes the first.
pub fn write_target(path: &Path) -> io::Result<Cow<'_, Path>> {
    let target = if std::fs::symlink_metadata(path).is_ok_and(|meta| meta.is_symlink()) {
        Cow::Owned(path.canonicalize()?)
    } else {
        Cow::Borrowed(path)
    };
    match std::fs::metadata(&target) {
        Ok(meta) if !meta.is_file() => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "what is there is not a file",
        )),
        Ok(meta) if meta.permissions().readonly() => {
            Err(io::Error::new(io::ErrorKind::PermissionDenied, "the file is read-only"))
        }
        Ok(_) => Ok(target),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(target),
        Err(error) => Err(error),
    }
}

/// Replace `path` with what `write` produces, once `verify` accepts it.
///
/// `path` is replaced as [`write_target`] says: through a link, never when
/// read-only.
///
/// `write` fills the temp file through a buffered writer; `verify` gets the
/// temp file's path after it is flushed and synced, and can read it back.
/// The commit does not check whether another writer changed the target.
/// The parent folder must exist (see [`create_parent_dir`]). On error, temp
/// file cleanup is best-effort. The target is left as it was unless the
/// failure was in a [`Commit::CopyOver`] commit.
pub fn replace_file<E: From<io::Error>>(
    path: &Path,
    commit: Commit,
    write: impl FnOnce(&mut BufWriter<File>) -> Result<(), E>,
    verify: impl FnOnce(&Path) -> Result<(), E>,
) -> Result<(), E> {
    replace_target(path, commit, Durability::Synced, write, verify)
}

/// [`replace_file`], with the wait for the disk left to `durability`, and what
/// `verify` found out about the finished temp file handed back.
fn replace_target<T, E: From<io::Error>>(
    path: &Path,
    commit: Commit,
    durability: Durability,
    write: impl FnOnce(&mut BufWriter<File>) -> Result<(), E>,
    verify: impl FnOnce(&Path) -> Result<T, E>,
) -> Result<T, E> {
    let target = write_target(path)?;
    let path: &Path = &target;
    let (temp, file) = create_temp_sibling(path)?;
    let result = (|| {
        let mut writer = BufWriter::with_capacity(64 * 1024, file);
        write(&mut writer)?;
        let file = finish(writer)?;
        if durability == Durability::Synced {
            file.sync_all()?;
        }
        drop(file);
        let verified = verify(&temp)?;
        commit_temp(&temp, path, commit)?;
        Ok(verified)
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

/// Replace `path` with `bytes` by rename, once the temp file reads back as
/// those bytes and `check` accepts them, and say what the file is now.
///
/// The temp file is read back once, for all three: the comparison, `check`,
/// which gets the buffer, and the stamp, whose hash is of the bytes read. The
/// stamp's size and time come from the handle the bytes were read through,
/// before the rename, which keeps both. Asked of `path` after the rename they
/// could be those of a file another program put there in between, and its
/// change would never be noticed.
pub(crate) fn replace_file_checked(
    path: &Path,
    bytes: &[u8],
    check: impl FnOnce(Vec<u8>) -> io::Result<()>,
) -> io::Result<TagFileStamp> {
    replace_target(
        path,
        Commit::Rename,
        Durability::Synced,
        |writer| writer.write_all(bytes),
        |temp| {
            // Closed again before the check: the rename follows it.
            let (stamp, read_back) = {
                let mut file = File::open(temp)?;
                let metadata = file.metadata()?;
                let mut read_back = Vec::with_capacity(bytes.len());
                file.read_to_end(&mut read_back)?;
                (TagFileStamp::of(&metadata, &read_back), read_back)
            };
            if read_back != bytes {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "the written file does not read back as the bytes written",
                ));
            }
            check(read_back)?;
            Ok(stamp)
        },
    )
}

/// Replace `path` with `bytes` by rename, without waiting for the disk.
///
/// For a bulk export only: tens of thousands of files that can be extracted
/// again, too many for a full disk sync each (`F_FULLFSYNC` on macOS). A crash
/// of this program still leaves the old file or the new one; a power cut soon
/// after can leave an empty one, so nothing the user edits is saved this way.
pub fn replace_file_with_bytes_unsynced(path: &Path, bytes: &[u8]) -> io::Result<()> {
    replace_target(path, Commit::Rename, Durability::Unsynced, |writer| writer.write_all(bytes), |_| Ok(()))
}

/// Whether `name` is one [`create_temp_sibling`] gives: a save in progress, or
/// one a forced exit left behind. Such a file can hold a whole tag, so a scan
/// that goes by headers would list it as one.
pub fn is_temp_file_name(name: &OsStr) -> bool {
    let name = name.to_string_lossy();
    name.starts_with('.') && name.contains(TEMP_MARKER) && name.ends_with(TEMP_EXTENSION)
}

/// Create a new, empty temp file beside `path`, named so no other writer,
/// in this process or another, picks the same one. For a writer that commits several files together (an
/// IoStore container's `.ucas`, `.utoc` and `.pak`), each at its
/// [`write_target`]; one file at a time goes through [`replace_file`].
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
        let temp = parent.join(format!("{base_name}{TEMP_MARKER}{pid}-{attempt}{TEMP_EXTENSION}"));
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

/// The pauses between tries of a rename another program is blocking: about
/// two thirds of a second in all.
const RENAME_PAUSES: [Duration; 6] = [
    Duration::from_millis(10),
    Duration::from_millis(20),
    Duration::from_millis(40),
    Duration::from_millis(80),
    Duration::from_millis(160),
    Duration::from_millis(320),
];

/// Whether an error means another program has the file open and does not share
/// it (`ERROR_SHARING_VIOLATION`, `ERROR_LOCK_VIOLATION`). Only Windows
/// reports one, and it has no `ErrorKind` of its own.
pub fn is_sharing_violation(error: &io::Error) -> bool {
    cfg!(windows) && matches!(error.raw_os_error(), Some(32 | 33))
}

/// Whether a failed rename may be a passing one. Windows refuses to replace a
/// file while any handle to it does not share deletion, which a kit tool, a
/// virus scanner or the search indexer holds only while it reads the file, and
/// reports that as access denied or as a sharing violation.
fn is_blocked_rename(error: &io::Error) -> bool {
    is_sharing_violation(error) || (cfg!(windows) && error.kind() == io::ErrorKind::PermissionDenied)
}

/// Try `attempt` until it succeeds, fails for a reason that is not `passing`,
/// or the pauses run out; the last error is the one returned.
fn retry_while_blocked(
    passing: impl Fn(&io::Error) -> bool,
    mut pause: impl FnMut(Duration),
    mut attempt: impl FnMut() -> io::Result<()>,
) -> io::Result<()> {
    for wait in RENAME_PAUSES {
        match attempt() {
            Err(error) if passing(&error) => pause(wait),
            done => return done,
        }
    }
    attempt()
}

/// Commit a finished temp file (from [`create_temp_sibling`], already
/// flushed and synced) over `path`, which is a [`write_target`]. A rename
/// another program blocks for a moment is tried again; one that stays blocked
/// fails and leaves the target as it was.
pub fn commit_temp(temp: &Path, path: &Path, commit: Commit) -> io::Result<()> {
    match commit {
        Commit::Rename => {
            retry_while_blocked(is_blocked_rename, std::thread::sleep, || std::fs::rename(temp, path))
        }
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
    fn scratch(name: &str) -> crate::test_kits::TempDir {
        crate::test_kits::TempDir::new(&format!("blam-tags-atomic-{name}"))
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
    }

    #[cfg(windows)]
    #[test]
    fn a_rename_blocked_by_an_open_target_leaves_the_original() {
        use std::os::windows::fs::OpenOptionsExt;

        let dir = scratch("locked-target");
        let path = dir.join("target.bin");
        std::fs::write(&path, b"original").unwrap();
        let held = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(0)
            .open(&path)
            .unwrap();
        let result = replace_file_with_bytes(&path, b"new contents", Commit::Rename);
        drop(held);

        assert!(result.is_err(), "the target does not share delete access");
        assert_eq!(std::fs::read(&path).unwrap(), b"original");
        assert_eq!(entries(&dir), ["target.bin"]);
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
        }
    }

    /// The check gets the bytes read back from the temp file; refusing them
    /// leaves the target alone, and accepting them gives the stamp of the file
    /// now at the path: it still matches there, and its hash is of its bytes.
    #[test]
    fn a_checked_replace_gives_the_stamp_of_the_file_it_leaves() {
        use crate::tag_files::tag_files_sync::TagFileCheck;

        let dir = scratch("checked");
        let path = dir.join("target.bin");
        std::fs::write(&path, b"original").unwrap();
        let refused = replace_file_checked(&path, b"new contents", |bytes| {
            assert_eq!(bytes, b"new contents");
            Err(io::Error::new(io::ErrorKind::InvalidData, "does not parse"))
        });
        assert_eq!(refused.expect_err("the check refuses it").to_string(), "does not parse");
        assert_eq!(std::fs::read(&path).unwrap(), b"original");
        assert_eq!(entries(&dir), ["target.bin"]);

        let stamp = replace_file_checked(&path, b"new contents", |_| Ok(())).expect("the replace succeeds");
        assert_eq!(std::fs::read(&path).unwrap(), b"new contents");
        assert_eq!(entries(&dir), ["target.bin"]);
        assert_eq!(stamp.check(&path), TagFileCheck::Same, "the rename kept size and time");
        let touched = std::time::SystemTime::now() + Duration::from_secs(60);
        File::options().write(true).open(&path).unwrap().set_modified(touched).unwrap();
        assert!(matches!(stamp.check(&path), TagFileCheck::Restamped(_)), "the hash is of the bytes written");
    }

    /// The temp file's name carries the `.blam-save-<pid>-` marker that
    /// Baboon's file watch uses to recognize its own saves.
    #[test]
    fn the_temp_file_is_hidden_beside_the_target_and_carries_the_save_marker() {
        let dir = scratch("name");
        let (temp, file) = create_temp_sibling(&dir.join("x.model")).expect("a temp file");
        drop(file);
        assert_eq!(temp.parent(), Some(&*dir));
        let name = temp.file_name().unwrap().to_string_lossy().into_owned();
        assert!(name.starts_with(".x.model."), "{name}");
        assert!(name.contains(&format!(".blam-save-{}-", std::process::id())), "{name}");
        let (second, _) = create_temp_sibling(&dir.join("x.model")).expect("a second temp file");
        assert_ne!(temp, second, "two writers never share a temp file");
        assert!([temp, second].iter().all(|temp| is_temp_file_name(temp.file_name().unwrap())));
        for name in ["x.model", ".x.model", "x.model.blam-save-1-0.tmp", ".x.blam-save-1.model", ".x.tmp"] {
            assert!(!is_temp_file_name(OsStr::new(name)), "{name} is not a save in progress");
        }
    }

    /// Every way of replacing a file, for the rules they share.
    type Replace = fn(&Path, &[u8]) -> io::Result<()>;
    const REPLACES: [(&str, Replace); 3] = [
        ("rename", |path, bytes| replace_file_with_bytes(path, bytes, Commit::Rename)),
        ("copy over", |path, bytes| replace_file_with_bytes(path, bytes, Commit::CopyOver)),
        ("unsynced", replace_file_with_bytes_unsynced),
    ];

    #[test]
    fn a_read_only_target_is_refused_and_left_alone() {
        for (name, replace) in REPLACES {
            let dir = scratch("read-only");
            let path = dir.join("target.bin");
            std::fs::write(&path, b"original").unwrap();
            let writable = std::fs::metadata(&path).unwrap().permissions();
            let mut locked = writable.clone();
            locked.set_readonly(true);
            std::fs::set_permissions(&path, locked).unwrap();

            let error = replace(&path, b"new contents").expect_err("a read-only file is not replaced");
            assert_eq!(error.kind(), io::ErrorKind::PermissionDenied, "{name}");
            assert_eq!(std::fs::read(&path).unwrap(), b"original", "{name}");
            assert!(std::fs::metadata(&path).unwrap().permissions().readonly(), "{name}");
            assert_eq!(entries(&dir), ["target.bin"], "{name}");
            // Windows can't remove the folder while the file is read-only.
            std::fs::set_permissions(&path, writable).unwrap();
        }
    }

    #[test]
    fn a_folder_where_the_file_goes_is_refused_and_left_alone() {
        for (name, replace) in REPLACES {
            let dir = scratch("folder-target");
            let path = dir.join("target.bin");
            std::fs::create_dir(&path).unwrap();
            replace(&path, b"new contents").expect_err("a folder is not replaced by a file");
            assert!(path.is_dir(), "{name}");
            assert_eq!(entries(&dir), ["target.bin"], "{name}");
        }
    }

    /// The file a link names gets the new bytes and the link stays a link,
    /// however many links lead to it.
    #[cfg(unix)]
    #[test]
    fn a_write_through_a_link_replaces_the_file_it_points_to() {
        use std::os::unix::fs::symlink;

        for (name, replace) in REPLACES {
            let dir = scratch("link");
            let (kit, shared) = (dir.join("kit"), dir.join("shared"));
            std::fs::create_dir(&kit).unwrap();
            std::fs::create_dir(&shared).unwrap();
            let real = shared.join("real.bin");
            std::fs::write(&real, b"original").unwrap();
            symlink(&real, shared.join("alias.bin")).unwrap();
            let link = kit.join("target.bin");
            symlink("../shared/alias.bin", &link).unwrap();

            replace(&link, b"new contents").unwrap_or_else(|error| panic!("{name}: {error}"));
            assert!(std::fs::symlink_metadata(&link).unwrap().is_symlink(), "{name}: the link is gone");
            assert!(!std::fs::symlink_metadata(&real).unwrap().is_symlink(), "{name}");
            assert_eq!(std::fs::read(&real).unwrap(), b"new contents", "{name}");
            assert_eq!(entries(&kit), ["target.bin"], "{name}");
            assert_eq!(entries(&shared), ["alias.bin", "real.bin"], "{name}");
        }
    }

    /// A link to a read-only file is refused as the file is, and a link to
    /// nothing is an error rather than a new file in the link's place.
    #[cfg(unix)]
    #[test]
    fn a_link_that_cannot_be_written_through_is_left_alone() {
        use std::os::unix::fs::{symlink, PermissionsExt};

        for (name, replace) in REPLACES {
            let dir = scratch("bad-link");
            let real = dir.join("real.bin");
            std::fs::write(&real, b"original").unwrap();
            std::fs::set_permissions(&real, std::fs::Permissions::from_mode(0o444)).unwrap();
            symlink(&real, dir.join("locked.bin")).unwrap();
            symlink(dir.join("missing.bin"), dir.join("dangling.bin")).unwrap();

            let error = replace(&dir.join("locked.bin"), b"new contents").expect_err("the file is read-only");
            assert_eq!(error.kind(), io::ErrorKind::PermissionDenied, "{name}");
            let error = replace(&dir.join("dangling.bin"), b"new contents").expect_err("the link leads nowhere");
            assert_eq!(error.kind(), io::ErrorKind::NotFound, "{name}");
            assert_eq!(std::fs::read(&real).unwrap(), b"original", "{name}");
            for link in ["locked.bin", "dangling.bin"] {
                assert!(std::fs::symlink_metadata(dir.join(link)).unwrap().is_symlink(), "{name}: {link}");
            }
            assert_eq!(entries(&dir), ["dangling.bin", "locked.bin", "real.bin"], "{name}");
        }
    }

    /// A rename another program blocks for a moment goes through once it lets
    /// go; one that stays blocked, or fails for another reason, is an error.
    #[test]
    fn a_blocked_rename_is_tried_again_and_any_other_failure_is_not() {
        let passing = |error: &io::Error| error.kind() == io::ErrorKind::PermissionDenied;
        // How many tries fail, with what, and the tries and result expected.
        let blocked = io::ErrorKind::PermissionDenied;
        for (failures, kind, tries, result) in [
            (0, blocked, 1, Ok(())),
            (2, blocked, 3, Ok(())),
            (usize::MAX, blocked, RENAME_PAUSES.len() + 1, Err(blocked)),
            (usize::MAX, io::ErrorKind::NotFound, 1, Err(io::ErrorKind::NotFound)),
        ] {
            let mut tried = 0;
            let mut pauses = Vec::new();
            let outcome = retry_while_blocked(
                passing,
                |wait| pauses.push(wait),
                || {
                    tried += 1;
                    if tried <= failures { Err(io::Error::from(kind)) } else { Ok(()) }
                },
            );
            assert_eq!(outcome.map_err(|error| error.kind()), result);
            assert_eq!(tried, tries);
            assert_eq!(pauses, RENAME_PAUSES[..tries - 1]);
        }
    }
}
