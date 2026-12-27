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

/// The folder, inside a kit's `tags`, that the conversion sweep writes its
/// output into (`convert::tests::chain_sweep::write_converted_samples_into_kits`).
pub const CONVERTED_OUTPUT_FOLDER: &str = "baboon_converted";

/// Whether `path` is under [`CONVERTED_OUTPUT_FOLDER`]: our own converter's
/// output, not the kit's.
///
/// A suite that measures the kit's tags (what the tools wrote, what the
/// shipped levels hold) has to pass these over. They sort first, so taking
/// the first few tags of a group took them instead of shipped ones, and they
/// are ported from another engine rather than made by this one's tools: a
/// Halo 2 level ported to Halo 3 has no render geometry to round-trip, and a
/// list written by an older converter is not what tool writes.
pub fn is_converted_output(path: &Path) -> bool {
    path.components().any(|component| component.as_os_str().eq_ignore_ascii_case(CONVERTED_OUTPUT_FOLDER))
}

/// `game`'s editing-kit variable (`BLAM_TEST_H3EK`, …), or none for a game
/// without an editing kit.
pub fn kit_var(game: crate::game::GameId) -> Option<&'static str> {
    use crate::game::GameId;
    match game {
        GameId::HaloCe => Some("BLAM_TEST_HCEEK"),
        GameId::Halo2 => Some("BLAM_TEST_H2EK"),
        GameId::Halo2Amp => Some("BLAM_TEST_H2AEK"),
        GameId::Halo3 => Some("BLAM_TEST_H3EK"),
        GameId::Halo3Odst => Some(ODST_KIT),
        GameId::HaloReach => Some("BLAM_TEST_HREK"),
        GameId::Halo4 => Some("BLAM_TEST_H4EK"),
        GameId::HaloCeSpeartest => Some("BLAM_TEST_SPEARTEST"),
        GameId::CampaignEvolved | GameId::Halo5 => None,
    }
}

/// `game`'s kit tags folder ([`kit_tags`] by [`kit_var`]), or `None`, saying
/// why, when the variable is unset or names no folder.
pub fn game_kit_tags(game: crate::game::GameId) -> Option<PathBuf> {
    let Some(var) = kit_var(game) else {
        eprintln!("skipping: {game:?} has no editing kit");
        return None;
    };
    let tags = kit_tags(var)?;
    if tags.is_dir() {
        Some(tags)
    } else {
        eprintln!("skipping: {var} names no folder ({})", tags.display());
        None
    }
}

/// The in-repo `definitions` submodule, found from the crate rather than the
/// working directory, so a test run from another folder (an IDE, a workspace
/// root) reads the same schemas.
pub fn definitions_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("definitions")
}

/// One file under [`definitions_root`], such as `halo3_mcc/biped.json`.
pub fn definition(relative: &str) -> PathBuf {
    definitions_root().join(relative)
}

/// A kit-gated test's skip when `path` is missing: panics when `var` is set,
/// because a missing file under a kit (or install) that is there means the
/// test's path resolution broke, and a skip would make the test vacuous.
pub fn skip_missing(var: &str, path: &Path) {
    assert!(
        std::env::var_os(var).is_none(),
        "{var} is set but {} is missing",
        path.display()
    );
    eprintln!("skip: {} missing (set {var})", path.display());
}

/// A path under the system temp directory that no other test, in this run or
/// a parallel one, will be handed. Not created.
pub fn unique_temp_path(name: &str) -> PathBuf {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_nanos())
        .unwrap_or_default();
    let serial = NEXT.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("blam-{name}-{}-{nanos}-{serial}", std::process::id()))
}

/// [`unique_temp_path`], created as an empty directory.
pub fn unique_temp_dir(name: &str) -> PathBuf {
    let dir = unique_temp_path(name);
    std::fs::create_dir_all(&dir).expect("create a temporary test directory");
    dir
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
    use super::{TempDir, definition, definitions_root};

    #[test]
    fn the_definitions_are_found_from_the_crate_not_the_working_directory() {
        let root = definitions_root();
        assert!(root.is_absolute(), "{} depends on the working directory", root.display());
        assert!(definition("halo3_mcc/_meta.json").is_file(), "no definitions under {}", root.display());
    }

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
