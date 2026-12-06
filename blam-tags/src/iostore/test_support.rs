//! Shared helpers for the IoStore tests: the shipped containers of a Campaign
//! Evolved install, and temporary files and folders that clean up after
//! themselves.
//!
//! The install comes from [`CE_PAKS`], the engine's `BLAM_TEST_*` convention.
//! The corpus tests that read it are `#[ignore]`d, so they run only when asked
//! for, and they panic naming the variable when it is unset.

use std::path::{Path, PathBuf};

use super::IoStoreArchive;

/// The variable naming a Campaign Evolved install's `Meteorite/Content/Paks`.
pub(crate) const CE_PAKS: &str = "BLAM_TEST_CE_PAKS";

/// The folder [`CE_PAKS`] names; panics naming the variable when it is unset.
pub(crate) fn ce_paks_root() -> PathBuf {
    std::env::var_os(CE_PAKS)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("set {CE_PAKS} to the game's Content/Paks"))
}

/// Every top-level `.utoc` under [`CE_PAKS`] but `global.utoc`, in the order
/// the game mounts them (patch version, then chunk number), not by file name.
pub(crate) fn shipped_utocs() -> Vec<PathBuf> {
    let mut utocs: Vec<PathBuf> = std::fs::read_dir(ce_paks_root())
        .unwrap_or_else(|error| panic!("read {CE_PAKS}: {error}"))
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("utoc")))
        .filter(|path| !path.file_name().is_some_and(|name| name.eq_ignore_ascii_case("global.utoc")))
        .collect();
    utocs.sort_by(|a, b| super::world::compare_mount_paths(a, b));
    utocs
}

/// [`shipped_utocs`], opened, leaving out any that will not open. A test that
/// must count those opens [`shipped_utocs`] itself.
pub(crate) fn shipped_archives() -> Vec<IoStoreArchive> {
    shipped_utocs()
        .iter()
        .filter_map(|utoc| IoStoreArchive::open(utoc).ok())
        .collect()
}

/// A temporary folder, unique to this process and `label`, removed with what
/// it holds when it drops, so a failing assert does not leave it behind.
pub(crate) struct TempDir(PathBuf);

impl TempDir {
    /// Make `<temp>/blam-<label>-<pid>`, empty.
    pub(crate) fn new(label: &str) -> Self {
        let path = std::env::temp_dir().join(format!("blam-{label}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("temp dir");
        Self(path)
    }

    pub(crate) fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A test container's `.utoc` path in the temp folder, unique to this process
/// and `name`. Its `.utoc`, `.ucas` and `.pak` are removed when it drops, so a
/// failing assert does not leave them behind, and two `cargo test` processes
/// do not write over each other's. Declare it before any archive opened on it,
/// so the archive drops (and unmaps the `.ucas`) first.
pub(crate) struct TempContainer(PathBuf);

impl TempContainer {
    /// `<temp>/blamtags_<name>_<pid><tail>`, where `tail` ends in `.utoc`
    /// (`-WinGDK_P.utoc` where a test wants a mod container's name).
    pub(crate) fn new(name: &str, tail: &str) -> Self {
        assert!(tail.ends_with(".utoc"), "a test container's path is its .utoc");
        Self(std::env::temp_dir().join(format!("blamtags_{name}_{}{tail}", std::process::id())))
    }
}

impl std::ops::Deref for TempContainer {
    type Target = Path;

    fn deref(&self) -> &Path {
        &self.0
    }
}

impl AsRef<Path> for TempContainer {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempContainer {
    fn drop(&mut self) {
        for extension in ["utoc", "ucas", "pak"] {
            let _ = std::fs::remove_file(self.0.with_extension(extension));
        }
    }
}

mod tests {
    use super::*;

    #[test]
    fn a_temp_container_removes_its_files_when_it_drops() {
        let utoc = TempContainer::new("test_support_drop", ".utoc");
        for extension in ["utoc", "ucas", "pak"] {
            std::fs::write(utoc.with_extension(extension), b"x").expect("write");
        }
        let path = utoc.to_path_buf();
        assert!(path.to_string_lossy().contains(&std::process::id().to_string()));
        drop(utoc);
        for extension in ["utoc", "ucas", "pak"] {
            assert!(!path.with_extension(extension).exists(), "{extension} left behind");
        }
    }

    #[test]
    fn a_temp_dir_goes_with_what_it_holds() {
        let dir = TempDir::new("test-support-drop");
        std::fs::write(dir.path().join("inside"), b"x").expect("write");
        let path = dir.path().to_path_buf();
        drop(dir);
        assert!(!path.exists());
    }
}
