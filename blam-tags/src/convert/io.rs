//! Reading tags for conversion: the file walk, the reader, group names and output paths.

use super::*;

/// Every file beneath `root`, symlinks not followed.
///
/// Stands in for the editor's `walkdir` dependency, which the engine has no other
/// use for. An unreadable directory is skipped rather than fatal: a kit walk is a
/// best-effort survey of someone else's install, and one locked folder should not
/// fail a conversion.
pub fn walk_files(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(directory) = pending.pop() {
        let Ok(entries) = fs::read_dir(&directory) else {
            continue;
        };
        for entry in entries.flatten() {
            // `DirEntry::file_type` does not follow the link, which is what
            // `follow_links(false)` bought.
            let Ok(kind) = entry.file_type() else { continue };
            if kind.is_dir() {
                pending.push(entry.path());
            } else if kind.is_file() {
                out.push(entry.path());
            }
        }
    }
    out
}

/// Read a tag from disk, honoring the classic (Halo CE / Halo 2) formats.
///
/// Classic containers carry no embedded `blay` layout, so **`TagFile::read` cannot
/// parse them** — the per-game JSON schema has to be supplied out of band. Reaching
/// for `TagFile::read` here fails silently and in a way that never points at the
/// reader: it has variously looked like a missing kit template, a tag that would not
/// reopen after writing, and a dropped byte cache. Anything in the converter that
/// opens a tag from a kit goes through this.
pub fn read_tag_for_conversion(
    path: &Path,
    game: Option<&str>,
    definitions_root: Option<&Path>,
    group_tag: u32,
) -> Result<TagFile, String> {
    let bytes =
        fs::read(path).map_err(|error| format!("Could not read {}: {error}", path.display()))?;
    if ClassicHeader::parse(&bytes).is_some() {
        let game = game.ok_or("classic tag requires a detected game profile")?;
        let definitions_root = definitions_root.ok_or("classic tag requires a definitions root")?;
        let group_name = game_group_name(definitions_root, game, group_tag)?;
        let definition = definitions_root.join(game).join(format!("{group_name}.json"));
        let layout = TagLayout::from_json(&definition).map_err(|error| {
            format!("failed to load classic layout {}: {error}", definition.display())
        })?;
        return read_classic_tag_file(&bytes, layout)
            .map_err(|error| format!("failed to decode classic tag: {error}"));
    }
    TagFile::read(path).map_err(|error| format!("Could not read {}: {error}", path.display()))
}

/// The name `game` gives `group_tag`, from its own `_meta.json` tag index.
///
/// Not [`crate::paths::group_tag_to_extension`]: that table merges every game
/// and lets Halo 3 win a collision, so for Halo CE it turns `coll` into
/// `collision_model` where CE's group is `model_collision_geometry` (likewise
/// `mode`, `fog `, `rain`, `smet`, and Halo 2's `gldf`). The name is both the
/// definition file's stem and the tag's file extension.
pub(super) fn game_group_name(definitions_root: &Path, game: &str, group_tag: u32) -> Result<String, String> {
    GameTagIndex::load_cached(definitions_root, game)?
        .by_tag
        .get(&group_tag)
        .cloned()
        .ok_or_else(|| format!("{game} has no tag group '{}'", format_group_tag(group_tag)))
}

pub fn normalize_conversion_path(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                normalized.pop();
            }
            _ => normalized.push(component.as_os_str()),
        }
    }
    normalized
}
