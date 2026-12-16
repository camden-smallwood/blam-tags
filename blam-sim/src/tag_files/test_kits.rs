//! Where the engine's kit tests find a game's editing kit, and a
//! [`TagLoader`] over it: the kit's `tags` folder (by its `BLAM_TEST_*`
//! variable, [`blam_tags::test_kits::game_kit_tags`]) as a loose source read
//! with this repository's definitions. A kit that is not set up skips the
//! test with a line naming the variable.
//!
//! Hosts' own tests reach these with the `test-support` feature.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::tag_file_backends::TagSource;

use crate::game::game_rules::SimRules;
use crate::tag_files::tag_loader::TagLoader;

pub use blam_tags::test_kits::{definitions_root, skip_missing};

/// `game`'s editing kit's `tags` folder, or `None` (saying which variable to
/// set) when its variable is unset or names no folder, so the test skips.
pub fn kit_root(game: GameId) -> Option<PathBuf> {
    blam_tags::test_kits::game_kit_tags(game)
}

/// `game`'s editing-kit `tags` folder, or a placeholder that does not exist
/// when its variable is unset or the game has no editing kit (a test then
/// finds no file there and skips).
pub fn kit_tags(game: GameId) -> PathBuf {
    blam_tags::test_kits::kit_var(game)
        .and_then(blam_tags::test_kits::kit_tags)
        .unwrap_or_else(|| PathBuf::from(format!("<no editing kit for {game:?}>")))
}

/// `game`'s editing kit as a loose-folder source, or `None` as [`kit_root`]
/// skips.
pub fn kit_source(game: GameId) -> Option<TagSource> {
    Some(kit_source_at(kit_root(game)?, game))
}

/// `game`'s tags folder `root` as a loose source, read with this
/// repository's definitions.
pub fn kit_source_at(root: impl Into<PathBuf>, game: GameId) -> TagSource {
    TagSource::LooseFolder { root: root.into(), game: Some(game), definitions_root: definitions_root() }
}

/// A loader reading `source` with Game Shaders on, by its game's simulation
/// rules ([`SimRules::of_game`]).
pub fn kit_loader(source: &TagSource) -> TagLoader {
    kit_loader_with(source, SimRules::of_game(source.game()), true)
}

/// A loader reading `source` by `rules`, Game Shaders as `game_shaders` says.
pub fn kit_loader_with(source: &TagSource, rules: &'static SimRules, game_shaders: bool) -> TagLoader {
    TagLoader::new(Arc::new(source.clone()), definitions_root(), rules, game_shaders)
}

/// Every tag under `folder`, inside the kit's `tags` folder `root`, whose
/// file has `extension`: tag paths relative to `root`, `\`-separated,
/// without the extension, sorted so a sweep reads them in one order.
pub fn tags_under(root: &Path, folder: &Path, extension: &str) -> Vec<String> {
    let mut tags = Vec::new();
    let mut stack = vec![folder.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = std::fs::read_dir(&dir).unwrap_or_else(|error| panic!("{}: {error}", dir.display()));
        for path in entries.flatten().map(|entry| entry.path()) {
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|known| known == extension) {
                let relative = path.strip_prefix(root).unwrap_or(&path).with_extension("");
                tags.push(relative.to_string_lossy().replace('/', "\\"));
            }
        }
    }
    tags.sort();
    tags
}
