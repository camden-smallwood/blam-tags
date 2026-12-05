//! Subcommand implementations.
//!
//! One module per CLI verb. Each exposes a `pub fn run(...)` invoked
//! from `main::dispatch`. Tag-bound commands find the tag already loaded
//! into `ctx.loaded`; those that edit it take `&mut CliContext`, the rest
//! `&CliContext`. Commands that work on raw paths (`layout_diff`) take
//! their arguments directly.

pub mod block;
pub mod check;
pub mod data_diff;
pub mod deps;
pub mod export;
pub mod extract_animation;
pub mod extract_bitmap;
pub mod extract_data;
pub mod extract_geometry;
pub mod extract_import_info;
pub mod find;
pub mod flag;
pub mod get;
pub mod gltf_to_jms;
pub mod header;
pub mod import;
pub mod inspect;
pub mod collision_bsp_test;
pub mod jms_to_collision;
pub mod jms_to_physics;
pub mod jms_to_render;
pub mod layout_diff;
pub mod list;
pub mod list_animations;
pub mod new;
pub mod options;
pub mod set;
pub mod split_jms;
pub mod streams;

/// The first pair of indices in `paths` naming the same file, earlier
/// first. Extractors check their destinations with it before writing, so
/// two entries that resolve to one file are refused instead of the last
/// one silently winning.
pub(crate) fn first_duplicate(paths: &[std::path::PathBuf]) -> Option<(usize, usize)> {
    let mut seen: std::collections::HashMap<&std::path::Path, usize> =
        std::collections::HashMap::with_capacity(paths.len());
    for (i, p) in paths.iter().enumerate() {
        if let Some(&j) = seen.get(p.as_path()) {
            return Some((j, i));
        }
        seen.insert(p.as_path(), i);
    }
    None
}

/// Create `path`, hand `write` a buffered writer onto it and flush. On any
/// failure, including one in `write` (an unsupported format, a corrupt
/// stream) or the final flush, the file is removed, so a failed extraction
/// leaves no empty or partial file that looks like output.
pub(crate) fn write_or_remove<T>(
    path: &std::path::Path,
    write: impl FnOnce(&mut std::io::BufWriter<std::fs::File>) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    use anyhow::Context;
    use std::io::Write;
    let file = std::fs::File::create(path).with_context(|| format!("create {}", path.display()))?;
    let mut writer = std::io::BufWriter::new(file);
    let result = write(&mut writer).and_then(|value| {
        // Dropping the writer would swallow a failed final write (a full disk).
        writer.flush().with_context(|| format!("write {}", path.display()))?;
        Ok(value)
    });
    if result.is_err() {
        drop(writer);
        let _ = std::fs::remove_file(path);
    }
    result
}

#[cfg(test)]
mod write_tests {
    #[test]
    fn two_destinations_naming_one_file_are_found() {
        let paths: Vec<std::path::PathBuf> = ["out/a.jms", "out/b.jms", "out/a.jms"].iter().map(Into::into).collect();
        assert_eq!(super::first_duplicate(&paths), Some((0, 2)));
        assert_eq!(super::first_duplicate(&paths[..2]), None);
    }

    #[test]
    fn a_failed_write_leaves_no_file_behind() {
        let dir = std::env::temp_dir().join(format!("blam-shell-write-or-remove-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("out.tif");
        let failed: anyhow::Result<()> = super::write_or_remove(&path, |w| {
            std::io::Write::write_all(w, b"partial")?;
            anyhow::bail!("unsupported format")
        });
        let left = path.exists();
        let written = super::write_or_remove(&dir.join("ok.bin"), |w| Ok(std::io::Write::write_all(w, b"x")?));
        let kept = dir.join("ok.bin").exists();
        let _ = std::fs::remove_dir_all(&dir);
        assert!(failed.is_err());
        assert!(!left, "a failed write left its file");
        assert!(written.is_ok() && kept);
    }
}
