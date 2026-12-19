//! A kit's files beside its tags (compiled fonts, rasterizer shaders), found
//! whatever their case: kits are made on Windows, where a folder named
//! `Rasterizer` answers to `rasterizer`.

use std::path::{Path, PathBuf};

/// The file or folder under `root` that `names` lead to, a folder at a time,
/// each matched ignoring ASCII case where no entry has the very name. `None`
/// when one isn't there, or several differ only in case from it.
pub fn kit_file(root: &Path, names: &[&str]) -> Option<PathBuf> {
    names.iter().try_fold(root.to_path_buf(), |folder, name| {
        let exact = folder.join(name);
        if exact.exists() {
            return Some(exact);
        }
        let mut alike = std::fs::read_dir(&folder)
            .ok()?
            .flatten()
            .filter(|entry| entry.file_name().to_string_lossy().eq_ignore_ascii_case(name))
            .map(|entry| entry.path());
        let found = alike.next()?;
        alike.next().is_none().then_some(found)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_kit_file_is_found_whatever_its_folders_case() {
        let root = std::env::temp_dir().join(format!("blam-sim-kit-files-{}", std::process::id()));
        std::fs::create_dir_all(root.join("Maps").join("Fonts")).unwrap();
        std::fs::write(root.join("Maps").join("Fonts").join("Font_Package.bin"), b"fonts").unwrap();
        let found = kit_file(&root, &["maps", "fonts", "font_package.bin"]).expect("found");
        assert_eq!(std::fs::read(found).unwrap(), b"fonts");
        assert_eq!(kit_file(&root, &["maps", "sounds"]), None);
        std::fs::remove_dir_all(&root).unwrap();
    }
}
