//! Walking a folder tree for files.
//!
//! The shell's `list`, `find` and `collision-bsp-test` each carried their own
//! recursive walk, and they disagreed: one followed symlinked folders (so a
//! link back up the tree never ended), one matched an extension by case, two
//! failed the whole command on one unreadable folder. [`walk_files`] is the
//! one rule they share.

use std::path::{Path, PathBuf};

/// What [`walk_files`] keeps.
#[derive(Debug, Clone, Copy, Default)]
pub struct WalkOptions<'a> {
    /// Keep only files whose name ends in `.<extension>` for one of these,
    /// compared without regard to ASCII case (`.JMS` and `.jms` both ship).
    /// Empty keeps every file.
    pub extensions: &'a [&'a str],
}

/// Every file beneath `root`, sorted so a run is repeatable.
///
/// - A symlinked **folder** is not entered, so a link back up the tree cannot
///   loop; a symlink to a **file** is kept like the file.
/// - A folder that cannot be read is skipped rather than fatal: a walk of a
///   kit is a survey of someone else's install, and one locked folder should
///   not end it.
/// - macOS's `.DS_Store` is never a result, nor is the temp file of a save in
///   progress ([`crate::io::atomic::is_temp_file_name`]).
/// - The extension is matched on the file name rather than
///   [`Path::extension`], which reads a file named exactly `.JMS` as having
///   none.
///
/// A missing `root` yields nothing.
pub fn walk_files(root: &Path, options: &WalkOptions<'_>) -> Vec<PathBuf> {
    walk_files_reporting(root, options).0
}

/// [`walk_files`], and every folder it could not read with why: for a caller
/// to whom a skipped folder is files that silently never arrive (a corpus
/// test's count comes up short and nothing says so). A missing `root` is one
/// of them.
pub fn walk_files_reporting(root: &Path, options: &WalkOptions<'_>) -> (Vec<PathBuf>, Vec<(PathBuf, std::io::Error)>) {
    let mut out = Vec::new();
    let mut unreadable = Vec::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(directory) = pending.pop() {
        let entries = match std::fs::read_dir(&directory) {
            Ok(entries) => entries,
            Err(error) => {
                unreadable.push((directory, error));
                continue;
            }
        };
        for entry in entries.flatten() {
            // `DirEntry::file_type` does not follow a link.
            let Ok(kind) = entry.file_type() else { continue };
            let path = entry.path();
            if kind.is_dir() {
                pending.push(path);
                continue;
            }
            if !(kind.is_file() || (kind.is_symlink() && path.is_file())) {
                continue;
            }
            let Some(name) = path.file_name() else { continue };
            // A name that is not UTF-8 is kept when no extension is asked
            // for: only the extension match needs it as text.
            let wanted = options.extensions.is_empty()
                || name.to_str().is_some_and(|name| has_extension(name, options.extensions));
            if name == ".DS_Store" || crate::io::atomic::is_temp_file_name(name) || !wanted {
                continue;
            }
            out.push(path);
        }
    }
    out.sort();
    (out, unreadable)
}

/// Does `name` end in `.<ext>` for one of `extensions` (any, when empty)?
fn has_extension(name: &str, extensions: &[&str]) -> bool {
    extensions.is_empty()
        || extensions.iter().any(|ext| {
            name.len() > ext.len()
                && name.as_bytes()[name.len() - ext.len() - 1] == b'.'
                && name.as_bytes()[name.len() - ext.len()..].eq_ignore_ascii_case(ext.as_bytes())
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> crate::test_kits::TempDir {
        crate::test_kits::TempDir::new(&format!("blam_tags_fs_walk_{name}"))
    }

    #[test]
    fn extensions_match_without_case_and_only_after_a_dot() {
        assert!(has_extension("a.JMS", &["jms"]));
        assert!(has_extension(".JMS", &["jms"]));
        assert!(!has_extension("jms", &["jms"]));
        assert!(!has_extension("ajms", &["jms"]));
        assert!(has_extension("anything", &[]));
        assert!(has_extension("x.collision_model", &["jms", "collision_model"]));
    }

    #[test]
    fn a_walk_is_sorted_skips_ds_store_and_filters_by_extension() {
        let dir = scratch("filter");
        std::fs::create_dir_all(dir.join("b/c")).unwrap();
        for file in ["b/c/z.jms", "a.JMS", "b/.DS_Store", "b/notes.txt"] {
            std::fs::write(dir.join(file), b"").unwrap();
        }
        // A save in progress is not a file to work on either.
        crate::io::atomic::create_temp_sibling(&dir.join("a.JMS")).unwrap();
        let all = walk_files(&dir, &WalkOptions::default());
        assert_eq!(all, vec![dir.join("a.JMS"), dir.join("b/c/z.jms"), dir.join("b/notes.txt")]);
        let jms = walk_files(&dir, &WalkOptions { extensions: &["jms"] });
        assert_eq!(jms, vec![dir.join("a.JMS"), dir.join("b/c/z.jms")]);
        assert!(walk_files(&dir.join("missing"), &WalkOptions::default()).is_empty());
    }

    /// A symlinked folder pointing back up the tree would make a walk that
    /// follows links run forever; this one ends and lists each file once.
    #[cfg(unix)]
    #[test]
    fn a_symlink_loop_ends() {
        let dir = scratch("loop");
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::write(dir.join("sub/t.jms"), b"").unwrap();
        std::os::unix::fs::symlink(&dir, dir.join("sub/up")).unwrap();
        std::os::unix::fs::symlink(dir.join("sub/t.jms"), dir.join("link.jms")).unwrap();
        let found = walk_files(&dir, &WalkOptions::default());
        assert_eq!(found, vec![dir.join("link.jms"), dir.join("sub/t.jms")]);
    }
}
