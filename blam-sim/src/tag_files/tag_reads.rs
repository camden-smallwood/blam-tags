//! What a load reads tags through beyond its [`TagLoader`]: a tag by its
//! reference as the host's export reads it, and the definitions folder for a
//! source that names none. A host with its own documents answers both its
//! own way; [`SourceReads`] reads each source's own store, as a load with no
//! host does.
//!
//! [`TagLoader`]: crate::tag_files::tag_loader::TagLoader

use std::path::{Path, PathBuf};
use std::sync::Arc;

use blam_tags::TagFile;
use blam_tags::tag_file_backends::TagSource;

use crate::game::game_rules::SimRules;
use crate::tag_files::tag_loader::TagLoader;

/// What a load reads beyond its loader (module doc).
pub trait TagReads {
    /// `reference`'s tag as the host's export reads it; with no host of its
    /// own, `source`'s own store ([`source_read_tag`]).
    fn read_tag(&self, source: &TagSource, reference: &str, extension: &str, group: [u8; 4]) -> anyhow::Result<TagFile> {
        source_read_tag(source, reference, extension, group)
    }

    /// The definitions folder (each game's `definitions/<game>/`) for a
    /// source that names none.
    fn definitions_root(&self) -> PathBuf {
        PathBuf::new()
    }
}

/// No host: each source's own store, no definitions of its own.
pub struct SourceReads;

impl TagReads for SourceReads {}

/// `reference`'s tag read from `source`'s own store.
pub fn source_read_tag(source: &TagSource, reference: &str, extension: &str, group: [u8; 4]) -> anyhow::Result<TagFile> {
    use blam_tags::tag_files::TagFilesBackend as _;
    let name = blam_tags::tag_files::TagFileName::new(u32::from_be_bytes(group), extension, reference.replace('/', "\\"));
    let tag = source.load_from_backend(&name).map_err(|error| anyhow::anyhow!("read {reference}.{extension} failed: {error}"))?;
    Ok(Arc::unwrap_or_clone(tag))
}

/// A loader over `source` with no host: its files, with the definitions it
/// names, by `rules`.
pub fn source_loader(source: &TagSource, rules: &'static SimRules, game_shaders: bool) -> TagLoader {
    let definitions = source.definitions_root().map(Path::to_path_buf).unwrap_or_default();
    TagLoader::new(Arc::new(source.clone()), definitions, rules, game_shaders)
}
