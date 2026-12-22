//! The tag group table (faux `tag_group_table`, `c_tag_group_dictionary` +
//! `build_group_parents`): every group a game defines, by its four-character
//! tag and by its name, with its parent and children, read from the game's
//! definitions. One table answers what four separate dictionaries used to:
//! group name ↔ tag, ancestry (`tag_group_is_of`), the groups a reference
//! allowing a parent takes, and which groups can never hold a reference.
//!
//! [`schema`] builds a group's layout from its JSON definition.

pub mod schema;
pub use schema::*;

use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use crate::game::GameId;
use crate::tag_files::tag_fields::parse_group_tag;

/// How long the files of a definition count as unchanged after they were
/// looked at.
///
/// A classic or Halo 5 tag has no layout of its own, so each one read asks for
/// its group's, and to look at the files behind it (the definition, its
/// `_meta.json`, its parents and templates) takes longer than to read a small
/// tag. A load of thousands of tags of one group looks once in this time, and
/// an edited definition is seen this long after the last look.
const DEFINITIONS_LOOK: Duration = Duration::from_secs(2);

/// The tables read so far, by definitions folder and game.
type TableCache = HashMap<(PathBuf, GameId), Arc<TagGroupTable>>;

/// One group of the table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TagGroupEntry {
    /// Its four-character tag (`bipd`), big-endian.
    pub tag: u32,
    /// Its name in this game, as tag files are named (`biped`).
    pub name: String,
    /// Its parent's tag, when it has one the game defines.
    pub parent: Option<u32>,
}

/// One game's tag groups (see the module doc).
#[derive(Debug, Default)]
pub struct TagGroupTable {
    groups: HashMap<u32, TagGroupEntry>,
    by_name: HashMap<String, u32>,
    children: HashMap<u32, Vec<u32>>,
    /// Groups whose parent names a group the definitions don't describe: their
    /// chain is incomplete, so whether they can hold a reference is unknown.
    broken_chains: HashSet<u32>,
    /// The definition files, for the lazily read reference census.
    files: HashMap<u32, PathBuf>,
    never_references: OnceLock<HashSet<u32>>,
}

/// The keys read from the start of a definition file.
#[derive(Debug, Default, PartialEq)]
struct DefinitionHeader {
    tag: Option<String>,
    name: Option<String>,
    parent_tag: Option<String>,
}

impl DefinitionHeader {
    /// Read from the start of a definition file, which is cut off. The
    /// top-level keys before the cut are kept, each read as a JSON value: a
    /// key whose value is not a string (a `null`, a number) reads as absent.
    fn from_head(head: &[u8]) -> Self {
        let mut header = Self::default();
        let mut deserializer = serde_json::Deserializer::from_slice(head);
        // The cut always ends the parse in an error; what was read before it
        // is already in `header`.
        let _ = serde::de::DeserializeSeed::deserialize(HeaderReader(&mut header), &mut deserializer);
        header
    }
}

/// Fills a [`DefinitionHeader`] as the keys arrive, so the keys read before
/// the parse stops survive it.
struct HeaderReader<'a>(&'a mut DefinitionHeader);

impl<'de> serde::de::DeserializeSeed<'de> for HeaderReader<'_> {
    type Value = ();

    fn deserialize<D: serde::Deserializer<'de>>(self, deserializer: D) -> Result<(), D::Error> {
        deserializer.deserialize_map(self)
    }
}

impl<'de> serde::de::Visitor<'de> for HeaderReader<'_> {
    type Value = ();

    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str("a tag definition")
    }

    fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<(), A::Error> {
        while let Some(key) = map.next_key::<std::borrow::Cow<'de, str>>()? {
            let slot = match &*key {
                "tag" => &mut self.0.tag,
                "name" => &mut self.0.name,
                "parent_tag" => &mut self.0.parent_tag,
                _ => {
                    map.next_value::<serde::de::IgnoredAny>()?;
                    continue;
                }
            };
            *slot = match map.next_value::<serde_json::Value>()? {
                serde_json::Value::String(text) => Some(text),
                _ => None,
            };
        }
        Ok(())
    }
}

impl TagGroupTable {
    /// `game`'s table from `definitions_root/<game>/`: names from
    /// `_meta.json`'s `tag_index` (some genuine groups, such as HaloScript
    /// source files, have no schema of their own), then each schema's header
    /// (its name, tag and parent), which wins where both describe a group.
    /// Only each header is read; files starting with `_` are shared pieces.
    pub fn load(definitions_root: &Path, game: GameId) -> Self {
        let folder = definitions_root.join(game.as_str());
        let mut table = Self::default();
        if let Some(meta) = std::fs::read(folder.join("_meta.json"))
            .ok()
            .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
            && let Some(index) = meta.get("tag_index").and_then(serde_json::Value::as_object)
        {
            for (tag, name) in index {
                let (Some(tag), Some(name)) = (parse_group_tag(tag), name.as_str()) else {
                    continue;
                };
                table.insert(tag, name.to_owned());
            }
        }
        let Ok(listing) = std::fs::read_dir(&folder) else {
            return table;
        };
        let mut named_parents: Vec<(u32, String)> = Vec::new();
        for entry in listing.flatten() {
            let path = entry.path();
            if path.extension().is_none_or(|ext| ext != "json")
                || path.file_name().and_then(|name| name.to_str()).is_some_and(|name| name.starts_with('_'))
            {
                continue;
            }
            let mut head = Vec::with_capacity(1024);
            if std::fs::File::open(&path).and_then(|file| file.take(1024).read_to_end(&mut head)).is_err() {
                continue;
            }
            let header = DefinitionHeader::from_head(&head);
            let Some(tag) = header.tag.as_deref().and_then(parse_group_tag) else {
                continue;
            };
            if let Some(name) = header.name {
                table.insert(tag, name);
            }
            table.files.insert(tag, path);
            if let Some(parent) = header.parent_tag.filter(|parent| !parent.is_empty()) {
                named_parents.push((tag, parent));
            }
        }
        // A parent is a four-character group tag (`obje`, `rm  `), or now and
        // then a group name.
        for (tag, parent) in named_parents {
            let resolved = table
                .by_name
                .get(&parent.to_ascii_lowercase())
                .copied()
                .or_else(|| (parent.len() == 4).then(|| parse_group_tag(&parent)).flatten())
                .filter(|parent| table.files.contains_key(parent) || table.groups.contains_key(parent));
            match resolved {
                Some(parent) if table.files.contains_key(&parent) => {
                    if let Some(entry) = table.groups.get_mut(&tag) {
                        entry.parent = Some(parent);
                    }
                    table.children.entry(parent).or_default().push(tag);
                }
                Some(parent) => {
                    // A parent the index names but no schema describes.
                    if let Some(entry) = table.groups.get_mut(&tag) {
                        entry.parent = Some(parent);
                    }
                    table.children.entry(parent).or_default().push(tag);
                    table.broken_chains.insert(tag);
                }
                None => {
                    table.broken_chains.insert(tag);
                }
            }
        }
        table
    }

    /// `game`'s table from `definitions_root`, read once per process.
    pub fn for_definitions(definitions_root: &Path, game: GameId) -> Arc<Self> {
        static TABLES: OnceLock<Mutex<TableCache>> = OnceLock::new();
        let tables = TABLES.get_or_init(Mutex::default);
        let key = (definitions_root.to_path_buf(), game);
        if let Some(table) = tables.lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(&key) {
            return table.clone();
        }
        let table = Arc::new(Self::load(definitions_root, game));
        tables.lock().unwrap_or_else(std::sync::PoisonError::into_inner).entry(key).or_insert(table).clone()
    }

    fn insert(&mut self, tag: u32, name: String) {
        self.by_name.insert(name.to_ascii_lowercase(), tag);
        self.groups.insert(tag, TagGroupEntry { tag, name, parent: None });
    }

    /// Every group, in no particular order.
    pub fn groups(&self) -> impl Iterator<Item = &TagGroupEntry> {
        self.groups.values()
    }

    /// The group `tag` names.
    pub fn group(&self, tag: u32) -> Option<&TagGroupEntry> {
        self.groups.get(&tag)
    }

    /// The name of `group` in this game, or `None` when the game has no such
    /// group (a four-character tag can name different groups in different
    /// games: `gldf` is Halo 2's `chocolate_mountain` and Reach's
    /// `cheap_light`).
    pub fn name(&self, group: u32) -> Option<&str> {
        self.groups.get(&group).map(|entry| entry.name.as_str())
    }

    /// The group this game calls `name` (a tag file's extension), in any
    /// letter case: a file can be spelled `Rock.Bitmap`.
    pub fn group_named(&self, name: &str) -> Option<u32> {
        self.by_name.get(&name.to_ascii_lowercase()).copied()
    }

    /// `group`'s parent, when it has one.
    pub fn parent(&self, group: u32) -> Option<u32> {
        self.groups.get(&group).and_then(|entry| entry.parent)
    }

    /// `group`'s direct children.
    pub fn children(&self, group: u32) -> &[u32] {
        self.children.get(&group).map_or(&[], Vec::as_slice)
    }

    /// `group`'s ancestors, nearest first.
    pub fn ancestors(&self, group: u32) -> Vec<u32> {
        let mut out = Vec::new();
        let mut current = self.parent(group);
        while let Some(parent) = current {
            if out.contains(&parent) || out.len() > self.groups.len() {
                break;
            }
            out.push(parent);
            current = self.parent(parent);
        }
        out
    }

    /// Whether `group` is `ancestor` or descends from it (`tag_group_is_of`).
    pub fn is_a(&self, group: u32, ancestor: u32) -> bool {
        group == ancestor || self.ancestors(group).contains(&ancestor)
    }

    /// `groups` and every group descended from any of them, each once: the
    /// groups a reference allowing `groups` takes. The groups asked for come
    /// first, then the descendants sorted.
    pub fn expand(&self, groups: &[u32]) -> Vec<u32> {
        let mut out: Vec<u32> = groups.to_vec();
        let mut seen: HashSet<u32> = groups.iter().copied().collect();
        let mut pending: Vec<u32> = groups.to_vec();
        let mut descendants = Vec::new();
        while let Some(group) = pending.pop() {
            for &child in self.children(group) {
                if seen.insert(child) {
                    descendants.push(child);
                    pending.push(child);
                }
            }
        }
        descendants.sort_unstable();
        out.extend(descendants);
        out
    }

    /// Whether a `group` tag can never hold a tag reference: no
    /// `tag_reference` field in its definition or any parent's. `false`
    /// whenever that can't be told (an unknown group, an incomplete parent
    /// chain). The definitions are read in full the first time it is asked.
    pub fn never_references(&self, group: u32) -> bool {
        self.never_references
            .get_or_init(|| {
                let holds: HashSet<u32> = self
                    .files
                    .iter()
                    .filter(|(_, path)| std::fs::read_to_string(path).is_ok_and(|text| text.contains("\"tag_reference\"")))
                    .map(|(&tag, _)| tag)
                    .collect();
                self.files
                    .keys()
                    .copied()
                    .filter(|&tag| {
                        let chain = std::iter::once(tag).chain(self.ancestors(tag));
                        let complete = !std::iter::once(tag).chain(self.ancestors(tag)).any(|g| self.broken_chains.contains(&g));
                        complete && !chain.into_iter().any(|g| holds.contains(&g) || !self.files.contains_key(&g))
                    })
                    .collect()
            })
            .contains(&group)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cut-off header keeps the keys before the cut, and a key whose value
    /// is not text reads as absent rather than as the next key's name.
    #[test]
    fn a_definition_header_reads_its_keys_as_json_values() {
        let head = br#"{"name": null, "tag": "bipd", "parent_tag": "unit", "blocks": {"biped": {"struct": "bip"#;
        assert_eq!(
            DefinitionHeader::from_head(head),
            DefinitionHeader { tag: Some("bipd".to_owned()), name: None, parent_tag: Some("unit".to_owned()) }
        );
        let numeric = br#"{"tag": 7, "name": "biped"}"#;
        assert_eq!(DefinitionHeader::from_head(numeric).tag, None);
    }

    fn tag(name: [u8; 4]) -> u32 {
        u32::from_be_bytes(name)
    }

    /// Walking down the children gives the groups asked for, then each
    /// descendant once, sorted.
    #[test]
    fn expand_lists_every_descendant_once_after_the_groups_asked_for() {
        let mut table = TagGroupTable::default();
        let (obje, unit, bipd, vehi, weap, item, bitm) = (tag(*b"obje"), tag(*b"unit"), tag(*b"bipd"), tag(*b"vehi"), tag(*b"weap"), tag(*b"item"), tag(*b"bitm"));
        for (child, parent) in [(unit, obje), (bipd, unit), (vehi, unit), (item, obje), (weap, item)] {
            table.children.entry(parent).or_default().push(child);
        }
        let mut descendants = vec![unit, bipd, vehi, item, weap];
        descendants.sort_unstable();
        let mut expected = vec![obje];
        expected.extend(descendants);
        assert_eq!(table.expand(&[obje]), expected);
        let mut expected = vec![unit, bipd];
        expected.push(vehi);
        assert_eq!(table.expand(&[unit, bipd]), expected);
        assert_eq!(table.expand(&[bitm]), vec![bitm]);
    }

    /// Halo 3's definitions: a biped descends from unit and object, names
    /// resolve both ways in any case, and bitmaps never reference while
    /// scenarios do.
    #[test]
    fn halo3_groups_read_from_the_definitions() {
        let table = TagGroupTable::load(&crate::test_kits::definitions_root(), GameId::Halo3);
        let (bipd, unit, obje) = (tag(*b"bipd"), tag(*b"unit"), tag(*b"obje"));
        assert!(table.is_a(bipd, unit) && table.is_a(bipd, obje), "{:?}", table.ancestors(bipd));
        assert!(!table.is_a(obje, bipd));
        assert_eq!(table.name(bipd), Some("biped"));
        assert_eq!(table.group_named("Biped"), Some(bipd));
        assert!(table.expand(&[obje]).contains(&tag(*b"weap")));
        assert!(table.never_references(tag(*b"bitm")));
        assert!(!table.never_references(tag(*b"scnr")));
        assert!(!table.never_references(tag(*b"zzzz")), "unknown groups are not claimed");
    }

    fn never_references(game: GameId, group: &str) -> bool {
        let table = TagGroupTable::for_definitions(&crate::test_kits::definitions_root(), game);
        table.group_named(group).is_some_and(|tag| table.never_references(tag))
    }

    /// Groups with no `tag_reference` field anywhere in their definition or a
    /// parent's never reference anything (moved from Baboon's
    /// `reference_groups`, which skipped them when indexing references).
    #[test]
    fn groups_without_tag_reference_fields_never_reference_anything() {
        for group in ["bitmap", "collision_model", "physics_model", "multilingual_unicode_string_list"] {
            assert!(never_references(GameId::Halo2, group), "{group}");
        }
        // Their own fields or a parent's (a biped's come from unit and object).
        for group in ["biped", "scenario", "shader", "render_model", "sound", "scenario_structure_bsp"] {
            assert!(!never_references(GameId::Halo2, group), "{group}");
        }
        assert!(!never_references(GameId::Halo2, "not_a_group"));
        for game in [GameId::Halo3, GameId::Halo3Odst, GameId::HaloReach] {
            assert!(never_references(game, "bitmap"), "{game:?}");
        }
        for game in [GameId::HaloCe, GameId::Halo2, GameId::Halo3, GameId::HaloReach] {
            assert!(!never_references(game, "scenario"), "{game:?}");
        }
    }

    /// A biped descends from unit and object in Halo 2 too.
    #[test]
    fn a_halo2_biped_descends_from_unit_and_object() {
        let table = TagGroupTable::for_definitions(&crate::test_kits::definitions_root(), GameId::Halo2);
        let names: Vec<_> = table.ancestors(tag(*b"bipd")).into_iter().filter_map(|t| table.name(t).map(str::to_owned)).collect();
        assert_eq!(names, ["unit", "object"]);
    }

    /// Every game's scenario definition gives an object's `rotation` as euler
    /// angles (yaw, pitch, roll), which editors draw and edit as such.
    #[test]
    fn scenario_schemas_define_object_rotation_as_euler_angles() {
        fn has_object_rotation(value: &serde_json::Value) -> bool {
            match value {
                serde_json::Value::Object(object) => {
                    (object.get("name").and_then(serde_json::Value::as_str) == Some("rotation")
                        && object.get("type").and_then(serde_json::Value::as_str) == Some("real_euler_angles_3d"))
                        || object.values().any(has_object_rotation)
                }
                serde_json::Value::Array(values) => values.iter().any(has_object_rotation),
                _ => false,
            }
        }
        for game in ["haloce_mcc", "halo2_mcc", "halo2amp_mcc", "halo3_mcc", "halo3odst_mcc", "haloreach_mcc", "halo4_mcc", "haloce_evolved"] {
            let path = crate::test_kits::definition(&format!("{game}/scenario.json"));
            let value: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
            assert!(has_object_rotation(&value), "{} has no real_euler_angles_3d object rotation", path.display());
        }
    }
}
