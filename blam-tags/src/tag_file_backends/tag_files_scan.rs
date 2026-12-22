//! Finding the tags in a loose tags folder: the walk the tools' `find_files`
//! (reach-tool_faux `files.h`) does for the single-tag-file backend, each
//! file named by its header (`tag_file_get_name_and_group_tag_from_path`,
//! `tag_files.h`), not its extension.
//!
//! A scan returns each tag file's path, spelled as the walk spells it (the
//! root as given, then each name below it as its directory lists it), and its
//! group. What a host files them under (keys, display names) is its own.
//!
//! A file that went away, is not ours to read, or is held open by another
//! program is passed over; anything else fails the scan.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result, anyhow};
use walkdir::WalkDir;

use super::single_tag_file_backend::probe_tag_group;
use crate::io::atomic::{is_sharing_violation, is_temp_file_name};

/// How far a scan has got: files probed, files found, tags among them.
/// Counts are advisory, for progress display; they never define what the
/// scan returns.
#[derive(Clone, Copy, Debug, Default)]
pub struct TagFileScanProgress {
    pub processed: usize,
    pub total: usize,
    pub matched: usize,
}

/// One tag file a scan found: its path and its header's group.
pub type FoundTagFile = (PathBuf, u32);

/// Whether a per-file error means the file went away or cannot be opened,
/// which a scan skips, rather than something wrong with the scan itself.
///
/// A temp file deleted between the walk and the read, or a tag locked by
/// tool.exe, used to fail the whole scan (or the 30-second refresh) over one
/// file.
pub fn skippable_file_error(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        cause
            .downcast_ref::<std::io::Error>()
            .is_some_and(skippable_io_error)
    })
}

/// A file a scan passes over rather than failing on: gone, not ours to read,
/// or (on Windows) held open by another program that shares nothing, such as
/// an editing-kit tool saving it. A sharing or lock violation has no
/// `ErrorKind` of its own, so it is matched by code.
pub fn skippable_io_error(error: &std::io::Error) -> bool {
    is_sharing_violation(error)
        || matches!(
            error.kind(),
            std::io::ErrorKind::NotFound | std::io::ErrorKind::PermissionDenied
        )
}

/// Whether a walk's item is a file to probe: not a folder or a link, and not
/// a save's temp file, which holds a whole tag under a name nothing refers to.
pub fn is_probed_file(item: &walkdir::DirEntry) -> bool {
    item.file_type().is_file() && !is_temp_file_name(item.file_name())
}

/// A folder below the walk's start whose name starts with `.`: a repository
/// kept inside the tags folder (`.git`) or a tool's cache, never tags.
/// Walking it opened every object file in it on every scan and refresh.
pub fn is_hidden_folder(item: &walkdir::DirEntry) -> bool {
    item.depth() > 0
        && item.file_type().is_dir()
        && item.file_name().to_str().is_some_and(|name| name.starts_with('.'))
}

/// A walk entry, or `None` for one below the root that vanished or cannot be
/// read. An error on the root itself still fails: an unreadable tags folder is
/// not an empty one.
pub fn walk_item(
    item: std::result::Result<walkdir::DirEntry, walkdir::Error>,
) -> Result<Option<walkdir::DirEntry>> {
    match item {
        Ok(item) => Ok(Some(item)),
        Err(error)
            if error.depth() > 0
                && error
                    .io_error()
                    .is_some_and(skippable_io_error) =>
        {
            Ok(None)
        }
        Err(error) => Err(error.into()),
    }
}

/// Runs `per_chunk` over `paths` split into one contiguous chunk per
/// worker, at most `workers` scoped threads, and returns each chunk's result
/// in path order, so what is merged from them does not depend on which
/// thread finished first. A chunk's error ends the pass; a panicking worker
/// becomes "`what` worker panicked".
pub fn parallel_file_pass<R: Send>(
    paths: &[PathBuf],
    workers: usize,
    what: &str,
    per_chunk: impl Fn(&[PathBuf]) -> Result<R> + Sync,
) -> Result<Vec<R>> {
    let workers = workers.clamp(1, paths.len().max(1));
    let chunk_size = paths.len().div_ceil(workers).max(1);
    std::thread::scope(|scope| {
        let per_chunk = &per_chunk;
        let handles: Vec<_> = paths
            .chunks(chunk_size)
            .map(|chunk| scope.spawn(move || per_chunk(chunk)))
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().map_err(|_| anyhow!("{what} worker panicked"))?)
            .collect()
    })
}

/// The group of a file a listing found, or `None` when it is not a tag or
/// can no longer be read as one: a file that vanished since it was listed, or
/// is locked, is skipped rather than failing the listing. A Halo 5 tag's
/// group is named by the definitions under `halo5_definitions_root`.
pub fn probe_listed_file(path: &Path, halo5_definitions_root: &Path) -> Result<Option<u32>> {
    match probe_tag_group(path, halo5_definitions_root) {
        Ok(probed) => Ok(probed),
        Err(error) if skippable_file_error(&error) => Ok(None),
        Err(error) => Err(error),
    }
}

/// Every tag file in `folder` and below it, in walk order. Symlinks are not
/// followed, so a scan cannot escape or cycle beneath the folder; hidden
/// folders ([`is_hidden_folder`]) are not entered.
///
/// An error from `progress` abandons the scan and is returned: a kit closed
/// or reloaded mid-scan need not keep every core busy probing headers for a
/// result that will be thrown away. It is asked every few hundred files,
/// while walking and while probing, and its counts only rise.
pub fn find_tag_files<F>(folder: &Path, halo5_definitions_root: &Path, progress: F) -> Result<Vec<FoundTagFile>>
where
    F: Fn(TagFileScanProgress) -> Result<()> + Sync,
{
    let mut paths = Vec::new();
    for item in WalkDir::new(folder).follow_links(false).into_iter().filter_entry(|item| !is_hidden_folder(item)) {
        let Some(item) = walk_item(item)? else {
            continue;
        };
        if !is_probed_file(&item) {
            continue;
        }
        paths.push(item.into_path());
        if paths.len().is_multiple_of(1024) {
            progress(TagFileScanProgress::default())?;
        }
    }

    let total = paths.len();
    progress(TagFileScanProgress {
        processed: 0,
        total,
        matched: 0,
    })?;

    let worker_count = std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1);
    let processed = AtomicUsize::new(0);
    let matched = AtomicUsize::new(0);
    // The count last reported. Workers report under this lock, and only a
    // count above it, so the reports are monotonic however the threads
    // interleave. It's taken once every 256 files.
    let reported = std::sync::Mutex::new(0usize);

    let probed = parallel_file_pass(&paths, worker_count, "tag index", |chunk| -> Result<Vec<FoundTagFile>> {
        let mut found = Vec::new();
        for path in chunk {
            if let Some(group_tag) = probe_listed_file(path, halo5_definitions_root)? {
                matched.fetch_add(1, Ordering::Relaxed);
                found.push((path.clone(), group_tag));
            }
            let processed_now = processed.fetch_add(1, Ordering::Relaxed) + 1;
            if processed_now == total || processed_now.is_multiple_of(256) {
                let mut last = reported.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
                if processed_now > *last {
                    *last = processed_now;
                    progress(TagFileScanProgress {
                        processed: processed_now,
                        total,
                        matched: matched.load(Ordering::Relaxed),
                    })?;
                }
            }
        }
        Ok(found)
    })?;
    progress(TagFileScanProgress {
        processed: total,
        total,
        matched: matched.load(Ordering::Relaxed),
    })?;
    Ok(probed.into_iter().flatten().collect())
}

/// The tag files directly in `folder` (not below it), in listing order. One
/// file gone, not ours to read or held open by a kit tool is passed over, as
/// [`find_tag_files`] does.
pub fn find_tag_files_in_folder(folder: &Path, halo5_definitions_root: &Path) -> Result<Vec<FoundTagFile>> {
    let mut found = Vec::new();
    for item in
        std::fs::read_dir(folder).with_context(|| format!("failed to read {}", folder.display()))?
    {
        let item = match item {
            Ok(item) => item,
            Err(error) if skippable_io_error(&error) => continue,
            Err(error) => return Err(error.into()),
        };
        match item.file_type() {
            Ok(kind) if kind.is_file() && !is_temp_file_name(&item.file_name()) => {}
            Ok(_) => continue,
            Err(error) if skippable_io_error(&error) => continue,
            Err(error) => return Err(error.into()),
        }
        let path = item.path();
        let Some(group_tag) = probe_listed_file(&path, halo5_definitions_root)? else {
            continue;
        };
        found.push((path, group_tag));
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn write_fake_tag(path: &Path, group: [u8; 4]) {
        let mut header = [0u8; 64];
        header[48..52].copy_from_slice(&group);
        header[60..64].copy_from_slice(b"BLAM");
        fs::write(path, header).unwrap();
    }

    /// Which file errors a scan passes over. Anything else still fails it.
    #[test]
    fn a_scan_skips_missing_unreadable_and_held_files_only() {
        use std::io::{Error, ErrorKind};
        assert!(skippable_io_error(&Error::from(ErrorKind::NotFound)));
        assert!(skippable_io_error(&Error::from(ErrorKind::PermissionDenied)));
        assert!(!skippable_io_error(&Error::from(ErrorKind::InvalidData)));
        assert!(!skippable_io_error(&Error::from(ErrorKind::UnexpectedEof)));
        #[cfg(windows)]
        {
            // ERROR_SHARING_VIOLATION, ERROR_LOCK_VIOLATION, ERROR_ACCESS_DENIED.
            assert!(skippable_io_error(&Error::from_raw_os_error(32)));
            assert!(skippable_io_error(&Error::from_raw_os_error(33)));
            assert!(skippable_io_error(&Error::from_raw_os_error(5)));
            // ERROR_INVALID_HANDLE is not a reason to skip.
            assert!(!skippable_io_error(&Error::from_raw_os_error(6)));
        }
    }

    /// A file the user may not read is left out of one folder's listing,
    /// which finishes with the rest instead of failing.
    #[cfg(unix)]
    #[test]
    fn an_unreadable_file_is_skipped_by_a_folder_listing() {
        use std::os::unix::fs::PermissionsExt;
        let root = crate::test_kits::TempDir::new("unreadable-listing");
        write_fake_tag(&root.join("free.weapon"), *b"weap");
        let locked = root.join("locked.weapon");
        write_fake_tag(&locked, *b"weap");
        fs::set_permissions(&locked, fs::Permissions::from_mode(0o000)).unwrap();
        if fs::File::open(&locked).is_ok() {
            // Running with privileges that read it anyway: nothing to test.
            eprintln!("skipping: the locked file is still readable here");
        } else {
            let found = find_tag_files_in_folder(&root, &root).expect("the listing finishes");
            assert_eq!(found.len(), 1);
            let found = find_tag_files(&root, &root, |_| Ok(())).expect("the scan finishes");
            assert_eq!(found.len(), 1);
        }
        let _ = fs::set_permissions(&locked, fs::Permissions::from_mode(0o644));
    }

    /// A tag another program holds open without sharing (a kit tool saving
    /// it) is left out of a folder scan, which finishes with the rest.
    #[cfg(windows)]
    #[test]
    fn a_tag_held_open_without_sharing_is_skipped_by_a_scan() {
        use std::os::windows::fs::OpenOptionsExt;
        let root = crate::test_kits::TempDir::new("locked-scan");
        write_fake_tag(&root.join("free.weapon"), *b"weap");
        write_fake_tag(&root.join("held.weapon"), *b"weap");
        let scan = || find_tag_files(&root, &root, |_| Ok(())).map(|found| found.len());
        assert_eq!(scan().unwrap(), 2);

        let held = fs::OpenOptions::new()
            .read(true)
            .share_mode(0)
            .open(root.join("held.weapon"))
            .unwrap();
        let blocked = fs::File::open(root.join("held.weapon")).unwrap_err();
        assert_eq!(blocked.raw_os_error(), Some(32), "{blocked}");
        assert_eq!(scan().expect("the scan finishes"), 1);

        drop(held);
        assert_eq!(scan().unwrap(), 2);
    }

    #[test]
    fn a_scan_whose_progress_says_stop_is_abandoned() {
        let root = crate::test_kits::TempDir::new("scan_cancel");
        fs::create_dir_all(root.join("objects")).unwrap();
        write_fake_tag(&root.join("objects/a.biped"), *b"bipd");
        let calls = AtomicUsize::new(0);
        let result = find_tag_files(&root, &root, |_| {
            calls.fetch_add(1, Ordering::Relaxed);
            Err(anyhow!("the kit closed"))
        });
        let Err(error) = result else { panic!("an abandoned scan returned tags") };
        assert!(error.to_string().contains("the kit closed"), "{error}");
        assert_eq!(calls.load(Ordering::Relaxed), 1, "stopped at the first question");
    }

    #[test]
    fn a_repository_inside_the_tags_folder_is_not_scanned() {
        let root = crate::test_kits::TempDir::new("hidden_folders");
        fs::create_dir_all(root.join("objects")).unwrap();
        fs::create_dir_all(root.join(".git/objects/ab")).unwrap();
        write_fake_tag(&root.join("objects/a.biped"), *b"bipd");
        // Shaped like a tag, so only the folder decides.
        write_fake_tag(&root.join(".git/objects/ab/cdef"), *b"bipd");
        let found = find_tag_files(&root, &root, |_| Ok(())).unwrap();
        assert_eq!(found, [(root.join("objects").join("a.biped"), u32::from_be_bytes(*b"bipd"))]);
    }

    /// A save's temp file holds a whole tag, so its header would list it. It is
    /// passed over by both listings; a tag with a dotted name is not.
    #[test]
    fn a_save_in_progress_is_not_listed_as_a_tag() {
        let root = crate::test_kits::TempDir::new("scan_temp_files");
        let model = root.join("crate.model");
        let dotted = root.join(".crate.model");
        write_fake_tag(&model, *b"hlmt");
        write_fake_tag(&dotted, *b"hlmt");
        let (temp, _) = crate::io::atomic::create_temp_sibling(&model).unwrap();
        write_fake_tag(&temp, *b"hlmt");
        let group = u32::from_be_bytes(*b"hlmt");
        for mut found in [
            find_tag_files(&root, &root, |_| Ok(())).unwrap(),
            find_tag_files_in_folder(&root, &root).unwrap(),
        ] {
            found.sort();
            assert_eq!(found, [(dotted.clone(), group), (model.clone(), group)]);
        }
    }

    /// Each chunk's result comes back in path order whatever thread ends first,
    /// and a chunk's error ends the pass.
    #[test]
    fn a_parallel_pass_keeps_path_order() {
        let paths: Vec<PathBuf> = (0..37).map(|i| PathBuf::from(format!("{i}"))).collect();
        let chunks = parallel_file_pass(&paths, 4, "test", |chunk| Ok(chunk.to_vec())).unwrap();
        assert_eq!(chunks.into_iter().flatten().collect::<Vec<_>>(), paths);
        let failed = parallel_file_pass(&paths, 4, "test", |chunk| {
            if chunk.contains(&PathBuf::from("20")) { Err(anyhow!("bad chunk")) } else { Ok(()) }
        });
        assert!(failed.is_err());
    }
}
