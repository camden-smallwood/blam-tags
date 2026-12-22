//! The languages a kit has Wwise packages for. Reading the packages is
//! [`super::pck`]'s and [`super::bnk`]'s work.

use std::path::Path;

/// Localized languages available beside the tags tree: every subfolder of
/// `<game>/sound/pc/` that contains a `.pck`, sorted. Cheap (directory scan).
pub fn wwise_languages(tags_root: &Path) -> Vec<String> {
    let base = crate::audio::wwise_package_dir(tags_root);
    let mut languages = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&base) {
        for path in entries.flatten().map(|entry| entry.path()) {
            if holds_a_package(&path)
                && let Some(name) = path.file_name()
            {
                languages.push(name.to_string_lossy().into_owned());
            }
        }
    }
    languages.sort();
    languages
}

/// Whether `folder` is one with at least one `.pck` in it (a language folder).
fn holds_a_package(folder: &Path) -> bool {
    folder.is_dir()
        && std::fs::read_dir(folder)
            .map(|entries| entries.flatten().any(|entry| entry.path().extension().is_some_and(|extension| extension == "pck")))
            .unwrap_or(false)
}
