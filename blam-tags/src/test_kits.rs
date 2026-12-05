//! Shared helpers for unit tests that read an editing kit or write scratch
//! files.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

/// The Halo 3: ODST kit's variable. One spelling for every test, so setting
/// it runs all of them rather than whichever half used the same name.
pub const ODST_KIT: &str = "BLAM_TEST_ODSTEK";

/// A kit's tags folder from its `BLAM_TEST_*` variable, which names the kit
/// root (a `tags` folder given directly is taken as it is), or `None` with a
/// note naming the variable so a skip is never silent.
pub fn kit_tags(var: &str) -> Option<PathBuf> {
    let Some(root) = std::env::var_os(var).map(PathBuf::from) else {
        eprintln!("skipping: set {var}");
        return None;
    };
    Some(if root.join("tags").is_dir() { root.join("tags") } else { root })
}

/// A scratch folder under the system temp folder, removed when dropped, so a
/// test that fails partway does not leave its files behind.
pub struct TempDir(PathBuf);

impl TempDir {
    /// A new, empty folder whose name starts with `name`. The process id and
    /// a counter keep tests running at once apart.
    pub fn new(name: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "{name}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap_or_else(|e| panic!("create {}: {e}", path.display()));
        Self(path)
    }
}

impl std::ops::Deref for TempDir {
    type Target = Path;
    fn deref(&self) -> &Path {
        &self.0
    }
}

impl AsRef<Path> for TempDir {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::TempDir;

    #[test]
    fn a_temp_dir_is_removed_even_when_its_test_panics() {
        let mut kept = None;
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let dir = TempDir::new("test-kits-temp");
            std::fs::write(dir.join("file"), b"x").unwrap();
            kept = Some(dir.to_path_buf());
            panic!("a failing assert");
        }));
        assert!(outcome.is_err());
        let path = kept.expect("the folder was made");
        assert!(!path.exists(), "{} was left behind", path.display());
    }
}
