//! String editors: the menus of valid values the kit tools give some
//! `string_id` fields.
//!
//! A field the tools give a string editor carries the field tag `sted`, and
//! its definition points at one of a fixed set of editor objects: material
//! names from the globals tag, the tag's own dialogue vocalizations, object
//! function names, AI activities and so on. The dumps record the tag but not
//! the object, so the definitions name the editor on each field
//! (`"string_editor": "material"`), and `_meta.json`'s `string_editors` says
//! how each of the game's editors builds its menu.
//!
//! Each editor builds a tree of names for the tag being edited and the field
//! being edited, loading other tags (globals, a referenced object) through a
//! [`TagSource`] the caller provides. What counts as a valid value is
//! Foundation's rule ([`Menu::accepts`]), not the native one: Foundation's
//! field panel never asks the native editor.

mod build;
mod string_reference;
pub use string_reference::{StringReferenceEntry, StringReferenceGroup, StringReferenceList, StringReferenceSource, StringReferenceValidation};

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use serde::Deserialize;

use crate::{TagFile, TagStruct};

/// A menu of names, as the tools show it: items, and submenus of more items.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Menu {
    pub items: Vec<MenuItem>,
    /// Shown as a disabled entry when there is nothing to pick
    /// ("No object functions available.").
    pub note: Option<String>,
    /// The editor never marks a value invalid (Foundation's object function
    /// panel).
    pub accepts_anything: bool,
}

/// One entry of a [`Menu`]. An entry with children is a submenu and can't be
/// picked; an entry the tools let you pick *and* open lists itself as its
/// own first child, as the native editors do.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MenuItem {
    pub text: String,
    pub children: Vec<MenuItem>,
}

impl MenuItem {
    pub fn item(text: impl Into<String>) -> Self { MenuItem { text: text.into(), children: Vec::new() } }
    pub fn submenu(text: impl Into<String>, children: Vec<MenuItem>) -> Self { MenuItem { text: text.into(), children } }
    pub fn is_submenu(&self) -> bool { !self.children.is_empty() }
}

impl Menu {
    /// Every item that can be picked, depth first, in menu order.
    pub fn picks(&self) -> Vec<&str> {
        fn walk<'a>(items: &'a [MenuItem], out: &mut Vec<&'a str>) {
            for item in items {
                if item.is_submenu() { walk(&item.children, out) } else { out.push(&item.text) }
            }
        }
        let mut out = Vec::new();
        walk(&self.items, &mut out);
        out
    }

    /// Whether `value` is one the menu offers, by Foundation's rule
    /// (`StringEditorMenu.IsValueValid`): an empty value is valid, a menu
    /// with nothing to pick accepts anything, and otherwise the value must
    /// equal an item, ignoring case. Submenu headers don't count.
    pub fn accepts(&self, value: &str) -> bool {
        if value.is_empty() || self.accepts_anything {
            return true;
        }
        // Walked in place: Baboon asks every frame for each visible row, and
        // the larger menus hold hundreds of leaves.
        fn walk(items: &[MenuItem], value: &str, any_leaf: &mut bool) -> bool {
            items.iter().any(|item| {
                if item.is_submenu() {
                    walk(&item.children, value, any_leaf)
                } else {
                    *any_leaf = true;
                    eq_ignore_case(&item.text, value)
                }
            })
        }
        let mut any_leaf = false;
        walk(&self.items, value, &mut any_leaf) || !any_leaf
    }
}

/// .NET's `InvariantCultureIgnoreCase` for the ASCII names these menus hold.
/// Case-insensitive equality: a byte compare for ASCII names, which is what
/// menus hold and needs no allocation or folding per character; full Unicode
/// lowercasing otherwise, so a non-ASCII name compares as before.
fn eq_ignore_case(a: &str, b: &str) -> bool {
    if a.is_ascii() && b.is_ascii() {
        return a.eq_ignore_ascii_case(b);
    }
    a.chars().flat_map(char::to_lowercase).eq(b.chars().flat_map(char::to_lowercase))
}

/// Opens the other tags an editor reads, read-only. `path` is the tag's
/// path relative to the tags folder, with `\` separators and no extension;
/// `group` its group. `None` when the tag doesn't exist or can't be read.
pub trait TagSource {
    fn tag(&self, group: u32, path: &str) -> Option<Arc<TagFile>>;

    /// The scenario that owns the tag at `path` (of `group`), for a tag split
    /// off a scenario (a resource tag, a structure bsp, pathfinding): the
    /// scenario that references it. `None` when the caller can't tell.
    fn owning_scenario(&self, _group: u32, _path: &str) -> Option<Arc<TagFile>> { None }
}

/// The tag and field an editor builds its menu for.
#[derive(Clone, Copy)]
pub struct Context<'a> {
    /// The tag being edited.
    pub tag: &'a TagFile,
    /// Its path relative to the tags folder, `\`-separated, no extension.
    pub tag_path: &'a str,
    /// The edited field's path in the tag, as [`TagStruct::field_path`]
    /// takes it (`objects[3]/variant name`).
    pub field_path: &'a str,
}

/// The string editors of one game, read from its definitions folder with
/// [`StringEditors::load`].
#[derive(Debug, Default)]
pub struct StringEditors {
    /// Struct guid → its fields that have an editor (gen3).
    fields_by_guid: HashMap<[u8; 16], Vec<FieldEditor>>,
    /// Struct name → the same, for definitions without guids (Halo 2) and
    /// tags saved with a layout the definitions don't know.
    fields_by_name: HashMap<String, Vec<FieldEditor>>,
    /// Every struct guid the definitions declare, editors or not. A struct
    /// known here has its own fields or none, and never borrows a
    /// same-named struct's by name.
    known_struct_guids: std::collections::HashSet<[u8; 16]>,
    /// Editor name → how it builds its menu, from `_meta.json`.
    specs: HashMap<String, Spec>,
    /// Group tag → its parent group's tag, from each group file.
    parents: HashMap<u32, u32>,
    /// Group name (the extension) → group tag, and back.
    groups_by_name: HashMap<String, u32>,
    group_names: HashMap<u32, String>,
    /// From `_meta.json`'s `placement_palettes`.
    pub(crate) placement_palettes: HashMap<String, String>,
}

/// A field with an editor: its clean name, and which of its struct's fields
/// of that name it is. Not its position: a tag's own layout can leave out
/// fields the definitions have (explanations), which moves every field
/// after them.
#[derive(Debug, Clone)]
struct FieldEditor {
    clean_name: String,
    occurrence: usize,
    editor: String,
}

#[derive(Debug)]
pub enum StringEditorsError {
    Io(std::io::Error),
    Json(std::path::PathBuf, serde_json::Error),
    /// A spec whose `like` names no spec (or loops).
    BadLike { file: std::path::PathBuf, editor: String },
    /// A field naming an editor `_meta.json` doesn't describe.
    UnknownEditor { file: std::path::PathBuf, field: String, editor: String },
}

impl std::fmt::Display for StringEditorsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "{error}"),
            Self::Json(path, error) => write!(f, "{}: {error}", path.display()),
            Self::BadLike { file, editor } => write!(f, "{}: string editor `{editor}` is `like` one that isn't there", file.display()),
            Self::UnknownEditor { file, field, editor } =>
                write!(f, "{}: field `{field}` names string editor `{editor}`, which _meta.json doesn't describe", file.display()),
        }
    }
}

impl std::error::Error for StringEditorsError {}

impl From<std::io::Error> for StringEditorsError {
    fn from(error: std::io::Error) -> Self { Self::Io(error) }
}

impl From<crate::tag_files::definitions_folder::ReadError> for StringEditorsError {
    fn from(error: crate::tag_files::definitions_folder::ReadError) -> Self {
        match error.into_io() {
            Ok(error) => Self::Io(error),
            Err((path, error)) => Self::Json(path, error),
        }
    }
}

#[derive(Deserialize, Default)]
struct Meta {
    /// Editor name → its spec, which may be `{"like": "<editor>", ...}`:
    /// that editor's spec with these keys replacing its own.
    #[serde(default)]
    string_editors: serde_json::Map<String, serde_json::Value>,
    #[serde(default)]
    tag_index: HashMap<String, String>,
    /// Scenario placement block → its palette block, for the editors that
    /// follow a placement's `type` (object variants, connection markers).
    #[serde(default)]
    placement_palettes: HashMap<String, String>,
}

#[derive(Deserialize)]
struct GroupFile {
    #[serde(default)]
    tag: Option<String>,
    #[serde(default)]
    parent_tag: Option<String>,
    #[serde(default)]
    structs: HashMap<String, StructFile>,
}

#[derive(Deserialize)]
struct StructFile {
    #[serde(default)]
    guid: Option<String>,
    #[serde(default)]
    fields: Vec<FieldFile>,
}

#[derive(Deserialize)]
struct FieldFile {
    #[serde(default, rename = "type")]
    field_type: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    string_editor: Option<String>,
}

/// How one editor builds its menu: `_meta.json`'s `string_editors` entry.
#[derive(Debug, Clone, Deserialize)]
pub(crate) struct Spec {
    /// The menu button's text, as Foundation captions it.
    #[serde(default)]
    pub caption: Option<String>,
    /// `false`: the editor never marks a value invalid.
    #[serde(default = "validates")]
    pub validate: bool,
    #[serde(flatten)]
    pub builder: build::Builder,
}

fn validates() -> bool { true }

/// A spec with its `like` resolved: the named spec's keys, then its own.
fn resolve_like(specs: &serde_json::Map<String, serde_json::Value>, value: &serde_json::Value, depth: usize) -> Option<serde_json::Value> {
    let object = value.as_object()?;
    let Some(like) = object.get("like") else { return Some(value.clone()) };
    if depth > 8 {
        return None;
    }
    let mut merged = resolve_like(specs, specs.get(like.as_str()?)?, depth + 1)?.as_object()?.clone();
    for (key, value) in object {
        if key != "like" {
            merged.insert(key.clone(), value.clone());
        }
    }
    Some(serde_json::Value::Object(merged))
}

/// An all-zero GUID names no struct here.
fn parse_guid(text: &str) -> Option<[u8; 16]> {
    crate::io::parse_guid_hex(text.trim()).filter(|guid| *guid != [0; 16])
}

impl StringEditors {
    /// Read a game's editors from its definitions folder
    /// (`definitions/<game>`): each group file's fields that name an editor,
    /// and `_meta.json`'s `string_editors`. A game without editors (Halo CE)
    /// loads empty.
    pub fn load(game_dir: impl AsRef<Path>) -> Result<Self, StringEditorsError> {
        let game_dir = game_dir.as_ref();
        let meta_path = crate::tag_files::definitions_folder::meta_path(game_dir);
        let meta: Meta = crate::tag_files::definitions_folder::read_meta(game_dir)?;
        let mut specs = HashMap::new();
        for (name, value) in &meta.string_editors {
            let merged = resolve_like(&meta.string_editors, value, 0).ok_or_else(|| StringEditorsError::BadLike { file: meta_path.clone(), editor: name.clone() })?;
            let spec: Spec = serde_json::from_value(merged).map_err(|error| StringEditorsError::Json(meta_path.clone(), error))?;
            specs.insert(name.clone(), spec);
        }
        let mut editors = StringEditors { specs, placement_palettes: meta.placement_palettes, ..Default::default() };
        for (tag, name) in &meta.tag_index {
            if let Some(tag) = crate::tag_files::tag_fields::parse_group_tag(tag) {
                editors.groups_by_name.insert(name.clone(), tag);
                editors.group_names.insert(tag, name.clone());
            }
        }
        for group_file in crate::tag_files::definitions_folder::group_files(game_dir)? {
            let group: GroupFile = group_file.read()?;
            let path = group_file.path;
            if let (Some(tag), Some(parent)) = (group.tag.as_deref().and_then(crate::tag_files::tag_fields::parse_group_tag), group.parent_tag.as_deref().and_then(crate::tag_files::tag_fields::parse_group_tag)) {
                editors.parents.insert(tag, parent);
            }
            for (struct_name, structure) in &group.structs {
                if let Some(guid) = structure.guid.as_deref().and_then(parse_guid) {
                    editors.known_struct_guids.insert(guid);
                }
                let mut fields = Vec::new();
                let mut seen: HashMap<String, usize> = HashMap::new();
                for field in &structure.fields {
                    // Explanatory headings may repeat a data field's name;
                    // saved layouts may omit their names or the heading itself.
                    if field.field_type == "explanation" { continue; }
                    let name = field.name.as_deref().unwrap_or("");
                    let clean_name = crate::tag_files::tag_field_names::clean_field_name(name).into_owned();
                    let occurrence = seen.entry(clean_name.clone()).or_default();
                    *occurrence += 1;
                    let Some(editor) = &field.string_editor else { continue };
                    if !editors.specs.contains_key(editor) {
                        return Err(StringEditorsError::UnknownEditor { file: path, field: format!("{struct_name}/{name}"), editor: editor.clone() });
                    }
                    fields.push(FieldEditor { occurrence: *occurrence - 1, clean_name, editor: editor.clone() });
                }
                if fields.is_empty() {
                    continue;
                }
                if let Some(guid) = structure.guid.as_deref().and_then(parse_guid) {
                    editors.fields_by_guid.insert(guid, fields.clone());
                }
                editors.fields_by_name.insert(struct_name.clone(), fields);
            }
        }
        Ok(editors)
    }

    /// Whether the game has any string editors at all.
    pub fn is_empty(&self) -> bool { self.specs.is_empty() }

    /// All built-in object function groups recorded for this game, without
    /// requiring an owning object or including tag-defined function names.
    /// This is a suggestion catalog, not validation for an unknown consumer.
    /// `None` means the definitions do not provide an object function catalog.
    pub fn built_in_function_menu(&self) -> Option<Menu> {
        match &self.specs.get("object_function")?.builder {
            build::Builder::ObjectFunction(functions) => Some(functions.built_in_menu()),
            _ => None,
        }
    }


    /// The editor of the field at `ordinal` in `holder`, if it has one.
    pub fn editor_of(&self, holder: TagStruct<'_>, ordinal: usize) -> Option<&str> {
        let field = holder.fields_all().nth(ordinal)?;
        if field.field_type() == crate::TagFieldType::Explanation { return None; }
        let clean = field.clean_name();
        let occurrence = holder.fields_all().take(ordinal)
            .filter(|earlier| earlier.field_type() != crate::TagFieldType::Explanation && earlier.clean_name() == clean).count();
        let matches = |entry: &&FieldEditor| entry.occurrence == occurrence && entry.clean_name == clean;
        let guid = holder.definition().guid();
        let fields = if guid != [0; 16] && self.known_struct_guids.contains(&guid) {
            self.fields_by_guid.get(&guid)?
        } else {
            self.fields_by_name.get(holder.name())?
        };
        fields.iter().find(matches).map(|entry| entry.editor.as_str())
    }

    /// The editor of the field at `field_path` in `root`, if it has one.
    pub fn editor_at(&self, root: TagStruct<'_>, field_path: &str) -> Option<&str> {
        let (holder, ordinal) = holder_of(root, field_path)?;
        self.editor_of(holder, ordinal)
    }

    /// The menu button's text for `editor`: Foundation's caption, or its
    /// default, "Select String".
    pub fn caption(&self, editor: &str) -> &str {
        self.specs.get(editor).and_then(|spec| spec.caption.as_deref()).unwrap_or("Select String")
    }

    /// Why `editor` offers no list, for an editor Baboon can't build yet.
    pub fn unavailable_reason(&self, editor: &str) -> Option<&str> {
        match &self.specs.get(editor)?.builder {
            build::Builder::Unavailable { reason } => Some(reason.as_str()),
            _ => None,
        }
    }

    /// Whether this editor resolves IDs in a localized string list. These
    /// have stricter lookup state than Foundation's permissive name menus.
    pub fn is_string_reference(&self, editor: &str) -> bool {
        matches!(self.specs.get(editor).map(|spec| &spec.builder), Some(build::Builder::StringList(_)))
    }

    /// Resolve the string list and preview text without UI or filesystem policy.
    /// The caller supplies a TagSource, and decides when to refresh it.
    pub fn string_references(&self, editor: &str, ctx: &Context<'_>, source: &dyn TagSource) -> Option<StringReferenceList> {
        match &self.specs.get(editor)?.builder {
            build::Builder::StringList(spec) => Some(build::string_references(self, spec, ctx, source)),
            _ => None,
        }
    }

    /// Whether `editor`'s menu can change when the edited tag's data does.
    /// When it can't, the menu depends only on the edited tag's group and
    /// path, the edited field's path, and the tags [`Self::menu`] loads
    /// through its [`TagSource`]: a caller can keep it across edits to the
    /// edited tag and rebuild it when one of those source tags changes. Errs
    /// towards `true`. An editor this game doesn't describe builds an empty
    /// menu and reads nothing.
    pub fn reads_edited_tag(&self, editor: &str) -> bool {
        self.specs.get(editor).is_some_and(|spec| spec.builder.reads_edited_tag())
    }

    /// Build `editor`'s menu for the field `ctx` names. A menu that can't be
    /// built (a source tag is missing) comes back empty, which accepts
    /// anything, as an editor with nothing loaded does in Foundation.
    pub fn menu(&self, editor: &str, ctx: &Context<'_>, source: &dyn TagSource) -> Menu {
        let Some(spec) = self.specs.get(editor) else { return Menu::default() };
        let mut menu = build::build(self, &spec.builder, ctx, source);
        menu.accepts_anything |= !spec.validate;
        menu
    }

    /// `group` and its ancestors, nearest first.
    pub(crate) fn group_chain(&self, group: u32) -> Vec<u32> {
        let mut chain = vec![group];
        while let Some(parent) = self.parents.get(chain.last().unwrap()) {
            if chain.contains(parent) || chain.len() > 16 {
                break;
            }
            chain.push(*parent);
        }
        chain
    }

    pub(crate) fn group_tag(&self, name: &str) -> Option<u32> {
        self.groups_by_name.get(name).copied().or_else(|| crate::tag_files::tag_fields::parse_group_tag(name))
    }

    pub(crate) fn group_name(&self, tag: u32) -> Option<&str> { self.group_names.get(&tag).map(String::as_str) }
}

/// The struct holding the field at `field_path` in `root`, and the field's
/// ordinal in it.
pub(crate) fn holder_of<'a>(root: TagStruct<'a>, field_path: &str) -> Option<(TagStruct<'a>, usize)> {
    let field = root.field_path(field_path)?;
    let holder = match field_path.rsplit_once('/') {
        Some((parent, _)) => root.descend(parent)?,
        None => root,
    };
    Some((holder, field.ordinal()))
}

#[cfg(test)]
mod coverage;
#[cfg(test)]
mod tests;
