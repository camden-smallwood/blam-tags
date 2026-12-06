//! Directory-oriented extraction orchestration for tag → source-file
//! export, shared by `blam-tag-shell` and downstream tools (e.g. Baboon).
//!
//! The underlying primitives — [`Pose::write_jma`](crate::Pose::write_jma),
//! [`AnimationClip::decode`](crate::AnimationClip),
//! [`AssFile::from_scenario_structure_bsp`](crate::AssFile),
//! [`JmsFile`](crate::JmsFile) — have always lived in the library. What
//! lived only in the CLI was the *glue*: resolving a jmad's referenced
//! render_model to build the rest pose, picking the JMA-family kind per
//! animation, composing overlays/replacements against the right base,
//! walking a scenario's `structure_bsps[]`, layering `.stli` lights, and
//! writing everything into Tool's source-tree folder layout.
//!
//! This module lifts that glue behind a small [`TagResolver`] abstraction
//! so any caller — filesystem, monolithic cache, classic-format-aware —
//! can drive the same export without shelling out to the CLI.
//!
//! - [`animation::animations_to_dir`] — every animation in a jmad / .model
//!   / object-inheriting tag / Halo CE `model_animations`, as JMA-family
//!   files under `<out>/<stem>/animations/`.
//! - [`geometry::scenario_geometry_to_dir`] — one ASS (H2/H3) or render +
//!   collision JMS (Halo CE) per structure BSP, under `<out>/<stem>/structure/`.
//! - [`particle_model::particle_model_to_dir`] — the `.jmi` manifest plus
//!   one JMS per listed object, under `<out>/<stem>/`.

mod error;

pub mod animation;
pub mod geometry;
pub mod particle_model;

pub use error::ExtractError;

use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};

use crate::io::atomic::{create_parent_dir, replace_file, Commit};
use crate::TagFile;

/// Write one exported file at `path`, creating its folder if needed.
///
/// The file goes through [`replace_file`]: written to a temp file beside
/// `path`, flushed with the error kept (a `BufWriter`'s drop throws it away,
/// and with it the last buffered bytes) and synced, then renamed into place.
/// A failed export leaves whatever was at `path` before, rather than a
/// truncated file reported as written.
pub fn write_file(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> Result<(), ExtractError>,
) -> Result<(), ExtractError> {
    create_parent_dir(path)?;
    replace_file(path, Commit::Rename, write, |_| Ok(()))
}

/// A name read from a tag, made safe to use as one file or folder name:
/// path separators and characters Windows refuses become `_`, a `:` a
/// space. `None` when nothing usable is left -- an empty name, or one of
/// only dots and spaces, which as a path component is a hidden file with
/// no stem, the folder itself, or its parent -- so the caller can fall back
/// to a generated name.
pub(crate) fn sanitize_file_stem(name: &str) -> Option<String> {
    let cleaned: String = name
        .chars()
        .map(|c| match c {
            ':' => ' ',
            '/' | '\\' | '*' | '?' | '"' | '<' | '>' | '|' => '_',
            c if c.is_control() => '_',
            c => c,
        })
        .collect();
    (!cleaned.trim_matches(|c: char| c == '.' || c.is_whitespace()).is_empty()).then_some(cleaned)
}

/// The key two output paths collide under. NTFS and APFS ignore letter
/// case by default, so `Idle.JMA` and `idle.JMA` are one file there and the
/// second write would replace the first.
pub(crate) fn output_collision_key(path: &Path) -> PathBuf {
    PathBuf::from(path.to_string_lossy().to_lowercase())
}

/// Resolves a tag_reference (relative path + group) to a fully-read
/// [`TagFile`]. Callers own the resolution strategy: filesystem under a
/// `tags/` root, a monolithic cache, classic (Halo CE / Halo 2) layout
/// handling, etc. Both the group's friendly extension (for filesystem
/// path building) and its 4CC group tag (for cache lookups) are supplied
/// so the implementation can use whichever it needs.
pub trait TagResolver {
    /// Read the tag at `reference` (a backslash-delimited tag path with no
    /// extension, as stored in a tag_reference field) whose group is
    /// `group_ext` / `group_tag`.
    fn resolve(
        &self,
        reference: &str,
        group_ext: &str,
        group_tag: u32,
    ) -> Result<TagFile, ExtractError>;

    /// How the kit finds the shader an exported material names, so a
    /// structure BSP's materials are written with names that re-import to
    /// the same shaders (a kit's
    /// [`ShaderCollections`](crate::shader_collections::ShaderCollections)).
    /// By default none: each material carries its shader's own name.
    fn shaders(&self) -> &dyn crate::shader_collections::ShaderResolver {
        &crate::shader_collections::NoShaders
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tag name cannot climb out of the output folder or vanish into a
    /// dotfile: separators are replaced, and a name of only dots is no name.
    #[test]
    fn a_tag_name_used_as_a_path_component_cannot_climb_or_hide() {
        assert_eq!(sanitize_file_stem(r"..\..\evil").as_deref(), Some(".._.._evil"));
        assert_eq!(sanitize_file_stem("a/b").as_deref(), Some("a_b"));
        assert_eq!(sanitize_file_stem(".."), None);
        assert_eq!(sanitize_file_stem(""), None);
        assert_eq!(sanitize_file_stem(" . "), None);
        assert_eq!(sanitize_file_stem("idle").as_deref(), Some("idle"));
        assert_eq!(
            output_collision_key(Path::new("out/Idle.JMA")),
            output_collision_key(Path::new("out/idle.jma"))
        );
    }
}
