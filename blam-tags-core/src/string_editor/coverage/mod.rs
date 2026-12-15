//! Coverage of the string editors against each game's definitions and, where
//! a kit is set, its saved tags: which fields get which editor, and what the
//! menus offer. Only engine code runs here; the editor's drawing is tested in
//! Baboon.

mod hud;
mod marker;
mod model;

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use super::TagSource;
use crate::tag_files::tag_files_dx9::{read_classic_tag_file, ClassicError};
use crate::game::GameId;
use crate::{TagFile, TagLayout};

/// A game's definitions folder, such as `definitions/halo3_mcc`.
fn game_definitions(game: GameId) -> PathBuf {
    crate::test_kits::definitions_root().join(game.as_str())
}

/// A new tag of `group` (its definition file's name) for `game`.
fn new_tag(game: GameId, group: &str) -> TagFile {
    TagFile::new(game_definitions(game).join(format!("{group}.json")))
        .unwrap_or_else(|error| panic!("{}: new {group}: {error}", game.as_str()))
}

/// Add one element to the block at `path`.
fn add(tag: &mut TagFile, path: &str) {
    tag.root_mut()
        .field_path_mut(path)
        .unwrap_or_else(|| panic!("no {path}"))
        .as_block_mut()
        .expect("a block")
        .add_element();
}

/// The editing kit variable for each game with a kit.
fn kit_variable(game: GameId) -> Option<&'static str> {
    match game {
        GameId::Halo2 => Some("BLAM_TEST_H2EK"),
        GameId::Halo2Amp => Some("BLAM_TEST_H2AEK"),
        GameId::Halo3 => Some("BLAM_TEST_H3EK"),
        GameId::Halo3Odst => Some(crate::test_kits::ODST_KIT),
        GameId::HaloReach => Some("BLAM_TEST_HREK"),
        _ => None,
    }
}

/// A kit's saved tags as a [`TagSource`]: a tag's file is its path in the
/// tags folder with its group's name as the extension, read as a classic tag
/// against the game's definition when it is one and as a self-describing tag
/// otherwise. Each tag is read once.
struct KitSource {
    tags: PathBuf,
    game: GameId,
    /// Group tag → group name, from `_meta.json`'s `tag_index`.
    group_names: HashMap<u32, String>,
    read: RefCell<HashMap<PathBuf, Arc<TagFile>>>,
}

impl KitSource {
    /// `game`'s kit from its variable, or `None` (with a note) when unset.
    fn new(game: GameId) -> Option<Self> {
        let tags = crate::test_kits::kit_tags(kit_variable(game)?)?;
        let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(game_definitions(game).join("_meta.json")).unwrap()).unwrap();
        let group_names = meta["tag_index"]
            .as_object()
            .expect("_meta.json has a tag_index")
            .iter()
            .filter_map(|(tag, name)| Some((crate::tag_files::tag_fields::parse_group_tag(tag)?, name.as_str()?.to_owned())))
            .collect();
        Some(Self { tags, game, group_names, read: RefCell::default() })
    }

    /// The group tag `name` has in this game.
    fn group_tag(&self, name: &str) -> u32 {
        self.group_names.iter().find(|(_, known)| *known == name).map(|(tag, _)| *tag).unwrap_or_else(|| panic!("no group {name}"))
    }
}

impl TagSource for KitSource {
    fn tag(&self, group: u32, path: &str) -> Option<Arc<TagFile>> {
        let name = self.group_names.get(&group)?;
        let file = self.tags.join(path.replace('\\', "/")).with_extension(name);
        if let Some(tag) = self.read.borrow().get(&file) {
            return Some(tag.clone());
        }
        let bytes = std::fs::read(&file).ok()?;
        let layout = TagLayout::from_json(game_definitions(self.game).join(format!("{name}.json"))).ok()?;
        let tag = match read_classic_tag_file(&bytes, layout) {
            Ok(tag) => tag,
            Err(ClassicError::NotClassic) => TagFile::read_from_bytes(&bytes).ok()?,
            Err(_) => return None,
        };
        let tag = Arc::new(tag);
        self.read.borrow_mut().insert(file, tag.clone());
        Some(tag)
    }
}
