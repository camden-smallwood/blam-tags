//! Block element labels, as the games' own editors write them.
//!
//! Every Halo editor names a block element with one function: Guerilla's
//! `tag_block_format_element` (CE, Halo 2, Halo 3, ODST) and ManagedBlam's
//! native equivalent behind Foundation (Reach, Halo 4, H2A MP). Their order is
//! the same in every game:
//!
//! 1. a bad index gives `NONE` (−1) or `BAD` / `BAD: %d`;
//! 2. a block (CE, H2) or struct (gen3) with a label callback uses that
//!    callback's text, and that text is final even when empty. The callbacks
//!    are expressed as `_meta.json` `element_labels` entries, templates that
//!    `evaluate.rs` renders; a null entry falls through to the `^` rule;
//! 3. otherwise the first field whose raw name contains `^`, walking inline
//!    structs and arrays, formatted by the generic value formatter;
//! 4. otherwise `"%d. %s"` with the block's display name (CE, H2) or the
//!    struct's short name (gen3).
//!
//! The per-game differences are data: `definitions/<game>/_meta.json`'s
//! `element_labels` carries the settings, and the dumps carry the names step 4 prints (a block's
//! `display_name`, a struct's `short_name`, each written only when it differs
//! from the key). The rules were read from each editor's code.

pub mod check;
mod evaluate;
pub mod template;

use std::collections::HashMap;
use std::path::Path;

use serde::Deserialize;

use crate::tag_files::tag_groups::{TagBlock, TagField, TagStruct};
use crate::tag_files::tag_fields::{TagFieldData, TagFieldType};

/// What the generic rule needs to know about one game. Loaded from its
/// definitions folder with [`ElementLabels::load`].
#[derive(Debug, Clone, Default)]
pub struct ElementLabels {
    settings: Settings,
    /// Group file → block key → display name, where they differ (CE, H2).
    /// Per file, as classic block names repeat across files with different
    /// display names (or none).
    block_display_names: HashMap<String, HashMap<String, String>>,
    /// Struct guid → short name, where it differs from the key (gen3).
    struct_short_names: HashMap<[u8; 16], String>,
    /// Each struct definition's first `^` field, by guid (gen3) and by name.
    /// A tag's own layout can't say which field is marked: shipped tags and
    /// layouts built from the definitions both store field names with their
    /// markup stripped, so the marker comes from the definitions.
    markers_by_guid: HashMap<[u8; 16], Vec<Marker>>,
    markers_by_name: HashMap<String, Vec<Marker>>,
    /// `element_label` entries on structs, by guid (gen3) and by name.
    entries_by_guid: HashMap<[u8; 16], evaluate::Entry>,
    entries_by_name: HashMap<String, evaluate::Entry>,
    /// `element_label` entries on blocks (CE, H2), by group file and block
    /// name: Halo 2 reuses block names for different definitions across
    /// files (its physics `materials_block` has a callback, globals' does
    /// not).
    /// Nested rather than keyed by a `(file, block)` pair, so a lookup
    /// borrows both names instead of allocating them per label.
    entries_by_block: HashMap<String, HashMap<String, evaluate::Entry>>,
    /// Group file → its parent group's file, from `parent_tag`.
    parent_files: HashMap<String, String>,
    /// Group file → enum name → options, for `|enum:` (Halo 2 reuses enum
    /// names across files, so a lookup tries the entry's own file first).
    enums: HashMap<String, HashMap<String, Vec<Option<String>>>>,
    /// Group tag → group name (the extension), from `_meta.json`.
    group_names: HashMap<u32, String>,
    /// Maps every entry of the game can name, from `_meta.json`'s
    /// `element_labels.maps`: an entry's own maps come first.
    shared_maps: HashMap<String, evaluate::LabelMap>,
    /// Every struct guid the definitions know (gen3). A tag whose struct isn't
    /// among them was saved with an older layout, which the editors upgrade
    /// on load; see [`Self::upgraded_struct`].
    known_struct_guids: std::collections::HashSet<[u8; 16]>,
    /// (group file, block) → the block's struct in the definitions.
    block_structs: HashMap<String, HashMap<String, String>>,
    /// Struct key → short name, where they differ (gen3).
    struct_short_names_by_name: HashMap<String, String>,
    /// The game's `index_target` annotations: where a custom block index
    /// points, which its definition doesn't say. Empty when the labels were
    /// not loaded from a folder.
    index_targets: crate::tag_files::tag_group_editing::block_index_targets::IndexTargets,
}

thread_local! {
    /// How many labels are being worked out on this thread, one inside
    /// another (see [`ElementLabels::label_in`]).
    static LABEL_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// What the rule knows about the tag being labelled.
#[derive(Debug, Clone, Copy, Default)]
pub struct Context {
    /// The owning tag's group, for `{#group}`.
    pub group: Option<u32>,
}

/// Where a struct definition's first `^` field sits: its clean name and which
/// occurrence of that name it is among the struct's fields, explanations left
/// out. A tag saved with an older layout can drop fields or headings before it
/// (H4's `equipmentAbilityDatum` lacks two later fields in older equipment), so
/// a raw position would miss; name and occurrence still find it, as
/// `string_editor`'s field editors are keyed.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Marker {
    occurrence: usize,
    clean_name: String,
}

#[derive(Debug, Clone, Deserialize)]
struct Settings {
    /// Where a label callback sits: on the block (CE, H2) or the struct (gen3).
    callback: CallbackScope,
    /// Whose name the `"%d. %s"` fallback prints.
    fallback_name: CallbackScope,
    /// The text for an out-of-range index other than −1: `BAD` or `BAD: %d`.
    bad_index: String,
    /// Flags print as a number (CE, H2) or as their set options' names (gen3).
    flags: FlagsStyle,
}

impl Default for Settings {
    /// Gen3's rules, which every editor since Halo 3 shares.
    fn default() -> Self {
        Settings {
            callback: CallbackScope::Struct,
            fallback_name: CallbackScope::Struct,
            bad_index: "BAD: %d".to_owned(),
            flags: FlagsStyle::Names,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum CallbackScope {
    Block,
    Struct,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum FlagsStyle {
    Number,
    Names,
}

/// `_meta.json`, for the keys this module reads.
#[derive(Deserialize, Default)]
struct Meta {
    #[serde(default)]
    element_labels: Option<serde_json::Value>,
    #[serde(default)]
    tag_index: HashMap<String, String>,
}

/// What `_meta.json`'s `element_labels` shares across the game's group files,
/// so a table or a whole entry that several definitions use is written once:
/// `maps` any entry's `|map:` can name, and `entries` a struct or block can
/// name in place of writing its own (`"element_label": "character_style"`).
#[derive(Deserialize, Default)]
struct Shared {
    #[serde(default)]
    maps: HashMap<String, MapJson>,
    #[serde(default)]
    entries: HashMap<String, EntryJson>,
}

#[derive(Deserialize)]
struct GroupNames {
    #[serde(default)]
    parent_tag: Option<String>,
    #[serde(default)]
    blocks: HashMap<String, BlockNames>,
    #[serde(default)]
    structs: HashMap<String, StructNames>,
    #[serde(default)]
    enums_flags: HashMap<String, EnumOptions>,
}

#[derive(Deserialize)]
struct EnumOptions {
    #[serde(default)]
    options: Vec<Option<String>>,
}

#[derive(Deserialize)]
struct BlockNames {
    #[serde(default)]
    display_name: Option<String>,
    #[serde(default, rename = "struct")]
    structure: Option<String>,
    #[serde(default)]
    element_label: Option<EntryRef>,
}

/// A definition's `element_label`: its own entry, or the name of one in
/// `_meta.json`'s `element_labels.entries`.
#[derive(Deserialize)]
#[serde(untagged)]
enum EntryRef {
    Named(String),
    Own(EntryJson),
}

/// An `element_label` as written in a group file. Unknown keys are refused,
/// so a misspelt one fails the load instead of being dropped.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EntryJson {
    #[serde(default)]
    source: String,
    /// `null`: a callback no template expresses, so the generic rule
    /// applies. The key itself is required (a custom deserializer makes an
    /// `Option` required): a misspelt `label` is an error, not a silent null.
    #[serde(deserialize_with = "Option::deserialize")]
    label: Option<Vec<AlternativeJson>>,
    #[serde(default)]
    maps: HashMap<String, MapJson>,
    #[serde(default)]
    max_length: Option<usize>,
}

/// One alternative. Each object form refuses keys it doesn't know, so an
/// object mixing the two forms, or a misspelt `when`/`prefix`, fails the load
/// instead of matching the first form and losing the rest.
#[derive(Deserialize)]
#[serde(untagged)]
enum AlternativeJson {
    Plain(String),
    When(WhenJson),
    Join(JoinJson),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WhenJson {
    when: String,
    format: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct JoinJson {
    #[serde(default)]
    when: Option<String>,
    join: String,
    #[serde(default)]
    prefix: Option<String>,
    parts: Vec<PartJson>,
}

/// A join's part: a template, or a list of alternatives.
#[derive(Deserialize)]
#[serde(untagged)]
enum PartJson {
    Text(String),
    Choice(Vec<AlternativeJson>),
}

#[derive(Deserialize)]
struct MapJson {
    #[serde(default)]
    names: Vec<Option<String>>,
    #[serde(default)]
    values: HashMap<String, String>,
    #[serde(default, rename = "else")]
    otherwise: Option<String>,
}

#[derive(Deserialize)]
struct StructNames {
    #[serde(default)]
    guid: Option<String>,
    #[serde(default)]
    short_name: Option<String>,
    #[serde(default)]
    fields: Vec<FieldNames>,
    #[serde(default)]
    element_label: Option<EntryRef>,
}

#[derive(Deserialize)]
struct FieldNames {
    #[serde(default, rename = "type")]
    field_type: String,
    #[serde(default)]
    name: Option<String>,
}

/// Why a game's label rules couldn't be loaded.
#[derive(Debug)]
pub enum ElementLabelsError {
    Io(std::io::Error),
    Json(std::path::PathBuf, serde_json::Error),
    /// An `element_label` whose template or `when` doesn't parse.
    Template { file: std::path::PathBuf, key: String, error: template::ParseError },
    /// An `element_label` naming a shared entry `_meta.json` doesn't have.
    UnknownEntry { file: std::path::PathBuf, key: String, name: String },
    /// A label map `values` key that is not a whole number, which would
    /// otherwise be dropped and fall through to the map's `else`.
    MapKey { file: std::path::PathBuf, map: String, value: String },
    /// The game's `index_target` annotations didn't load.
    IndexTargets(String),
}

impl std::fmt::Display for ElementLabelsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(f, "{error}"),
            Self::Json(path, error) => write!(f, "{}: {error}", path.display()),
            Self::Template { file, key, error } => write!(f, "{} {key}: {error}", file.display()),
            Self::UnknownEntry { file, key, name } => {
                write!(f, "{} {key}: no shared element_label entry `{name}`", file.display())
            }
            Self::MapKey { file, map, value } => {
                write!(f, "{} map `{map}`: value key `{value}` is not a whole number", file.display())
            }
            Self::IndexTargets(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for ElementLabelsError {}

impl From<std::io::Error> for ElementLabelsError {
    fn from(error: std::io::Error) -> Self { Self::Io(error) }
}

impl From<crate::tag_files::definitions_folder::ReadError> for ElementLabelsError {
    fn from(error: crate::tag_files::definitions_folder::ReadError) -> Self {
        match error.into_io() {
            Ok(error) => Self::Io(error),
            Err((path, error)) => Self::Json(path, error),
        }
    }
}

impl ElementLabels {
    /// Load one game's rules from its definitions folder
    /// (`definitions/halo3_mcc`): the settings from `_meta.json`'s
    /// `element_labels`, the names and markers from the group files. A game
    /// with no settings gets gen3's rules.
    pub fn load(game_dir: impl AsRef<Path>) -> Result<Self, ElementLabelsError> {
        let game_dir = game_dir.as_ref();
        let meta_path = crate::tag_files::definitions_folder::meta_path(game_dir);
        let meta: Meta = crate::tag_files::definitions_folder::read_meta(game_dir)?;
        let json = |error| ElementLabelsError::Json(meta_path.clone(), error);
        let (settings, shared) = match meta.element_labels {
            Some(value) => (
                serde_json::from_value::<Settings>(value.clone()).map_err(json)?,
                serde_json::from_value::<Shared>(value).map_err(json)?,
            ),
            None => (Settings::default(), Shared::default()),
        };
        let mut labels = ElementLabels {
            settings,
            shared_maps: parse_maps(shared.maps, &meta_path)?,
            ..ElementLabels::default()
        };
        // Parsed once; each definition that names one gets a copy scoped to its
        // own file (for `|enum:`).
        let mut shared_entries = HashMap::new();
        for (name, entry) in shared.entries {
            shared_entries.insert(name.clone(), parse_entry(entry, "", &meta_path, &name)?);
        }
        let resolve = |entry: EntryRef, file: &str, path: &Path, key: &str| match entry {
            EntryRef::Own(entry) => parse_entry(entry, file, path, key),
            EntryRef::Named(name) => match shared_entries.get(&name) {
                Some(entry) => Ok(evaluate::Entry { file: file.to_owned(), ..entry.clone() }),
                None => Err(ElementLabelsError::UnknownEntry { file: path.to_owned(), key: key.to_owned(), name }),
            },
        };
        // Exactly four bytes: `parse_group_tag` would pad a shorter one.
        for (group, name) in meta.tag_index {
            if group.len() == 4
                && let Some(tag) = crate::tag_files::tag_fields::parse_group_tag(&group)
            {
                labels.group_names.insert(tag, name);
            }
        }
        for group_file in crate::tag_files::definitions_folder::group_files(game_dir)? {
            let group: GroupNames = group_file.read()?;
            let crate::tag_files::definitions_folder::GroupFile { path, stem: file } = group_file;
            if let Some(parent) = &group.parent_tag
                && parent.len() == 4
                && let Some(tag) = crate::tag_files::tag_fields::parse_group_tag(parent)
                && let Some(parent_file) = labels.group_names.get(&tag)
            {
                labels.parent_files.insert(file.clone(), parent_file.clone());
            }
            let enums = labels.enums.entry(file.clone()).or_default();
            for (name, options) in group.enums_flags {
                enums.insert(name, options.options);
            }
            for (key, block) in group.blocks {
                if let Some(structure) = block.structure {
                    labels.block_structs.entry(file.clone()).or_default().insert(key.clone(), structure);
                }
                if let Some(display) = block.display_name {
                    labels.block_display_names.entry(file.clone()).or_default().insert(key.clone(), display);
                }
                if let Some(entry) = block.element_label {
                    let entry = resolve(entry, &file, &path, &key)?;
                    labels.entries_by_block.entry(file.clone()).or_default().insert(key, entry);
                }
            }
            for (key, structure) in group.structs {
                let guid = structure.guid.as_deref().and_then(crate::io::parse_guid_hex).filter(|g| *g != [0; 16]);
                if let Some(guid) = guid {
                    labels.known_struct_guids.insert(guid);
                }
                if let Some(short) = structure.short_name {
                    if let Some(guid) = guid {
                        labels.struct_short_names.insert(guid, short.clone());
                    }
                    labels.struct_short_names_by_name.insert(key.clone(), short);
                }
                if let Some(entry) = structure.element_label {
                    let entry = resolve(entry, &file, &path, &key)?;
                    if let Some(guid) = guid {
                        labels.entries_by_guid.insert(guid, entry.clone());
                    }
                    labels.entries_by_name.insert(key.clone(), entry);
                }
                let mut seen: HashMap<String, usize> = HashMap::new();
                let marker = structure
                    .fields
                    .iter()
                    .filter(|field| field.field_type != "explanation")
                    .find_map(|field| {
                        let name = field.name.as_deref().unwrap_or("");
                        let clean_name = crate::tag_files::tag_field_names::clean_field_name(name).into_owned();
                        let occurrence = seen.entry(clean_name.clone()).or_default();
                        *occurrence += 1;
                        name.contains('^').then(|| Marker { occurrence: *occurrence - 1, clean_name })
                    });
                if let Some(marker) = marker {
                    if let Some(guid) = guid {
                        push_unique(labels.markers_by_guid.entry(guid).or_default(), marker.clone());
                    }
                    push_unique(labels.markers_by_name.entry(key).or_default(), marker);
                }
            }
        }
        labels.index_targets =
            crate::tag_files::tag_group_editing::block_index_targets::IndexTargets::load(game_dir).map_err(ElementLabelsError::IndexTargets)?;
        Ok(labels)
    }

    /// The label of element `index` of `block`.
    ///
    /// `ancestors` are the structs that hold `block`, outermost (the tag's
    /// root) first and the struct with the block field last. They are where a
    /// block-index field looks for its target block, after the element itself.
    pub fn label(&self, ancestors: &[TagStruct<'_>], block: TagBlock<'_>, index: i64) -> String {
        self.label_in(Context::default(), ancestors, block, index)
    }

    /// [`Self::label`], knowing more about the tag (its group, for templates
    /// that ask).
    pub fn label_in(&self, ctx: Context, ancestors: &[TagStruct<'_>], block: TagBlock<'_>, index: i64) -> String {
        // A label can name another element through a block index, whose
        // label can do the same; parent indices in user data can form a
        // cycle, so past a fixed depth the index is shown as bad rather than
        // followed until the stack runs out.
        const MAX_DEPTH: u32 = 16;
        struct Depth(u32);
        impl Drop for Depth {
            fn drop(&mut self) {
                LABEL_DEPTH.with(|depth| depth.set(self.0));
            }
        }
        let depth = LABEL_DEPTH.with(std::cell::Cell::get);
        if depth >= MAX_DEPTH {
            return self.bad_index(index);
        }
        LABEL_DEPTH.with(|cell| cell.set(depth + 1));
        let _restore = Depth(depth);
        self.label_unguarded(ctx, ancestors, block, index)
    }

    fn label_unguarded(&self, ctx: Context, ancestors: &[TagStruct<'_>], block: TagBlock<'_>, index: i64) -> String {
        let element = usize::try_from(index).ok().and_then(|i| block.element(i));
        let Some(element) = element else {
            return self.bad_index(index);
        };
        // Asked once: the entry lookup and the fallbacks below both need it.
        let upgraded = self.upgraded_struct(ctx, block, element);
        if let Some(entry) = self.entry(ctx, block, element, upgraded) {
            let here = evaluate::Here { chain: ancestors.to_vec(), block, index, element };
            if let Some(label) = self.evaluate_entry(ctx, entry, &here) {
                return label;
            }
        }
        if let Some(label) = self.marked_field_label(ctx, ancestors, element, upgraded) {
            return label;
        }
        if let Some(current) = upgraded {
            let name = self.struct_short_names_by_name.get(current).map_or(current, String::as_str);
            return format!("{index}. {name}");
        }
        format!("{index}. {}", self.fallback_name(ctx, block, element))
    }

    /// The `element_label` entry for an element of `block`, if its definition
    /// has one.
    /// `upgraded` is [`Self::upgraded_struct`]'s answer for the element.
    fn entry(
        &self,
        ctx: Context,
        block: TagBlock<'_>,
        element: TagStruct<'_>,
        upgraded: Option<&str>,
    ) -> Option<&evaluate::Entry> {
        match self.settings.callback {
            CallbackScope::Block => self.block_entry(ctx, block.definition().name()),
            CallbackScope::Struct => match upgraded {
                Some(current) => self.entries_by_name.get(current),
                None => {
                    // A struct the definitions know by guid has its own entry
                    // or none; borrowing a same-named struct's (another file's
                    // `materials_block`, say) would label it by the wrong rule.
                    let guid = element.definition().guid();
                    if guid != [0; 16] {
                        if let Some(entry) = self.entries_by_guid.get(&guid) {
                            return Some(entry);
                        }
                        if self.known_struct_guids.contains(&guid) {
                            return None;
                        }
                    }
                    self.entries_by_name.get(element.name())
                }
            },
        }
    }

    /// The definitions' current struct for `block`, when `element` was saved
    /// with a layout the definitions don't know (an H3-era tag in ODST's kit,
    /// say). The editors upgrade such a tag to the current definition when
    /// they load it, so its label is the current struct's: its callback, its
    /// `^` field (matched by name, since an older layout orders fields
    /// differently) and its name. Needs the tag's group to find the block.
    fn upgraded_struct(&self, ctx: Context, block: TagBlock<'_>, element: TagStruct<'_>) -> Option<&str> {
        if self.known_struct_guids.is_empty() || self.known_struct_guids.contains(&element.definition().guid()) {
            return None;
        }
        let name = block.definition().name();
        let mut file = ctx.group.and_then(|group| self.group_names.get(&group))?;
        for _ in 0..16 {
            if let Some(structure) = self.block_structs.get(file).and_then(|blocks| blocks.get(name)) {
                return Some(structure.as_str());
            }
            file = self.parent_files.get(file)?;
        }
        None
    }

    /// A block's entry, from the tag's group file or one of its parents'.
    /// Classic block names aren't unique across files, so with the group
    /// unknown there is none.
    fn block_entry(&self, ctx: Context, name: &str) -> Option<&evaluate::Entry> {
        let mut file = ctx.group.and_then(|group| self.group_names.get(&group))?;
        for _ in 0..16 {
            if let Some(entry) = self.entries_by_block.get(file).and_then(|blocks| blocks.get(name)) {
                return Some(entry);
            }
            file = self.parent_files.get(file)?;
        }
        None
    }

    /// Enum names repeat across files (Halo 2 reuses them), so the field's
    /// own file and its parents' are asked first; only then any file, taking
    /// the first by name so the answer never depends on hash order.
    fn enum_option(&self, file: &str, name: &str, value: i64) -> Option<String> {
        let mut options = None;
        let mut at = Some(file);
        for _ in 0..16 {
            let Some(current) = at else { break };
            if let Some(found) = self.enums.get(current).and_then(|enums| enums.get(name)) {
                options = Some(found);
                break;
            }
            at = self.parent_files.get(current).map(String::as_str);
        }
        let options = options.or_else(|| {
            self.enums
                .iter()
                .filter_map(|(file, enums)| Some((file, enums.get(name)?)))
                .min_by_key(|(file, _)| *file)
                .map(|(_, options)| options)
        })?;
        options.get(usize::try_from(value).ok()?)?.clone()
    }

    fn group_extension(&self, group: u32) -> String {
        self.group_names
            .get(&group)
            .cloned()
            .unwrap_or_else(|| group.to_be_bytes().iter().map(|&b| b as char).collect::<String>().trim_end().to_owned())
    }

    /// The label of element `index` of the block at `block_path` in `tag`,
    /// with the tag's group known to the rule.
    pub fn label_tag(&self, tag: &crate::TagFile, block_path: &str, index: i64) -> Option<String> {
        let ctx = Context { group: Some(tag.group().tag) };
        self.label_at_in(ctx, tag.root(), block_path, index)
    }

    /// The label of element `index` of the block at `block_path` under `root`,
    /// e.g. `"squads[2]/spawn points"`. `None` when the path doesn't reach a
    /// block.
    pub fn label_at(&self, root: TagStruct<'_>, block_path: &str, index: i64) -> Option<String> {
        self.label_at_in(Context::default(), root, block_path, index)
    }

    /// [`Self::label_at`] with a [`Context`].
    pub fn label_at_in(&self, ctx: Context, root: TagStruct<'_>, block_path: &str, index: i64) -> Option<String> {
        let (ancestors, block) = block_with_ancestors(root, block_path)?;
        Some(self.label_in(ctx, &ancestors, block, index))
    }

    fn bad_index(&self, index: i64) -> String {
        if index == -1 {
            "NONE".to_owned()
        } else {
            self.settings.bad_index.replace("%d", &index.to_string())
        }
    }

    fn fallback_name<'a>(&'a self, ctx: Context, block: TagBlock<'a>, element: TagStruct<'a>) -> &'a str {
        match self.settings.fallback_name {
            CallbackScope::Block => {
                let name = block.definition().name();
                self.block_display_name(ctx, name).unwrap_or(name)
            }
            CallbackScope::Struct => self
                .struct_short_names
                .get(&element.definition().guid())
                .map(String::as_str)
                .unwrap_or_else(|| element.name()),
        }
    }

    /// A block's display name, from the tag's group file or one of its
    /// parents'. With the group unknown, the first file by name that gives
    /// the block one.
    fn block_display_name(&self, ctx: Context, name: &str) -> Option<&str> {
        let Some(mut file) = ctx.group.and_then(|group| self.group_names.get(&group)) else {
            return self
                .block_display_names
                .iter()
                .filter_map(|(file, names)| Some((file, names.get(name)?)))
                .min_by_key(|(file, _)| *file)
                .map(|(_, display)| display.as_str());
        };
        for _ in 0..16 {
            if let Some(display) = self.block_display_names.get(file).and_then(|names| names.get(name)) {
                return Some(display);
            }
            file = self.parent_files.get(file)?;
        }
        None
    }

    /// Step 3: the first `^` field, in flattened field order, formatted.
    fn marked_field_label(
        &self,
        ctx: Context,
        ancestors: &[TagStruct<'_>],
        element: TagStruct<'_>,
        upgraded: Option<&str>,
    ) -> Option<String> {
        let (field, holder) = match upgraded {
            // A struct whose `^` sits in an inline struct records no marker
            // of its own; walk its inline structs as the normal path does.
            Some(current) => match self.markers_by_name.get(current).and_then(|markers| markers.first()) {
                Some(marker) => self.find_field_named(element, &marker.clean_name)?,
                None => self.find_marked_field(element)?,
            },
            None => self.find_marked_field(element)?,
        };
        let mut chain = ancestors.to_vec();
        chain.push(element);
        if !same_struct(holder, element) {
            chain.push(holder);
        }
        Some(self.format_value(ctx, &chain, field))
    }

    /// The generic value formatter, with separator `,` and verbose off.
    /// `chain` ends with the struct holding `field`.
    fn format_value(&self, ctx: Context, chain: &[TagStruct<'_>], field: TagField<'_>) -> String {
        use TagFieldType as T;
        match field.field_type() {
            T::Block => return field.as_block().map_or(0, |b| b.len()).to_string(),
            T::Data => return field.as_data().map_or(0, <[u8]>::len).to_string(),
            T::Struct | T::Array | T::Pad | T::UselessPad | T::Skip | T::Custom | T::Explanation
            | T::VertexBuffer | T::NonCacheRuntimeValue | T::Pointer | T::RealMatrix3x3
            | T::Terminator | T::Unknown => return " ".to_owned(),
            T::PageableResource => {
                return field
                    .as_resource()
                    .and_then(|resource| resource.as_struct())
                    .map(|inner| self.marked_field_label(ctx, chain, inner, None).unwrap_or_default())
                    .unwrap_or_else(|| "<unavailable>".to_owned());
            }
            T::ApiInterop => return "<unavailable>".to_owned(),
            _ => {}
        }
        let value = field.value().or_else(|| legacy_inline_old_string_id(field, chain.last()));
        let Some(value) = value else {
            return " ".to_owned();
        };
        use TagFieldData as D;
        let integer = integer_value(&value).unwrap_or_default();
        match value {
            D::String(text) | D::LongString(text) => text,
            D::StringId(id) | D::OldStringId(id) => id.string,
            D::CharInteger(_)
            | D::ShortInteger(_)
            | D::LongInteger(_)
            | D::ByteInteger(_)
            | D::WordInteger(_)
            | D::DwordInteger(_)
            | D::ByteBlockFlags(_)
            | D::WordBlockFlags(_)
            | D::LongBlockFlags(_) => integer.to_string(),
            D::Int64Integer(_) | D::QwordInteger(_) => " ".to_owned(),
            D::Tag(tag) => tag.to_be_bytes().iter().map(|&b| b as char).collect(),
            D::CharEnum { name, .. } | D::ShortEnum { name, .. } | D::LongEnum { name, .. } => {
                name.unwrap_or_else(|| " ".to_owned())
            }
            D::ByteFlags { names, .. } | D::WordFlags { names, .. } | D::LongFlags { names, .. } => {
                self.flags(integer, names)
            }
            D::CharBlockIndex(v) | D::CustomCharBlockIndex(v) => self.block_index(ctx, chain, field, v as i64),
            D::ShortBlockIndex(v) | D::CustomShortBlockIndex(v) => self.block_index(ctx, chain, field, v as i64),
            D::LongBlockIndex(v) | D::CustomLongBlockIndex(v) => self.block_index(ctx, chain, field, v as i64),
            D::Angle(v) => g6(degrees(v)),
            D::Real(v) | D::RealSlider(v) | D::RealFraction(v) => g6(v as f64),
            D::Point2d(p) => format!("{},{}", p.x, p.y),
            D::Rectangle2d(r) => format!("{},{},{},{}", r.top, r.left, r.bottom, r.right),
            D::ShortIntegerBounds(b) => format!("{},{}", b.lower, b.upper),
            D::RealPoint2d(p) => join(&[p.x, p.y]),
            D::RealVector2d(v) => join(&[v.i, v.j]),
            D::FractionBounds(b) => join(&[b.lower, b.upper]),
            D::RealBounds(b) => join(&[b.lower, b.upper]),
            D::RealPoint3d(p) => join(&[p.x, p.y, p.z]),
            D::RealVector3d(v) => join(&[v.i, v.j, v.k]),
            D::RealPlane2d(p) => join(&[p.i, p.j, p.d]),
            D::RealRgbColor(c) => join(&[c.red, c.green, c.blue]),
            D::RealHsvColor(c) => join(&[c.hue, c.saturation, c.value]),
            D::RealQuaternion(q) => join(&[q.i, q.j, q.k, q.w]),
            D::RealPlane3d(p) => join(&[p.i, p.j, p.k, p.d]),
            D::RealArgbColor(c) => join(&[c.alpha, c.red, c.green, c.blue]),
            D::RealAhsvColor(c) => join(&[c.alpha, c.hue, c.saturation, c.value]),
            D::RealEulerAngles2d(e) => join_degrees(&[e.yaw, e.pitch]),
            D::AngleBounds(b) => join_degrees(&[b.lower, b.upper]),
            D::RealEulerAngles3d(e) => join_degrees(&[e.yaw, e.pitch, e.roll]),
            // The stored dword. Gen3 round-trips these through a real color
            // first, which hasn't been read; no `^` field in any game is a
            // packed color (checked over every definitions folder).
            D::RgbColor(c) => (c.0 as i32).to_string(),
            D::ArgbColor(c) => (c.0 as i32).to_string(),
            D::TagReference(reference) => reference
                .group_tag_and_name
                .map(|(_, path)| file_name(&path).to_owned())
                .unwrap_or_default(),
            D::Data(bytes) => bytes.len().to_string(),
            D::ApiInterop(_) => "<unavailable>".to_owned(),
            D::Custom(_) => " ".to_owned(),
        }
    }

    /// The first `^` field, walking inline structs and arrays (their first
    /// element) in declaration order, and the struct that holds it.
    fn find_marked_field<'a>(&self, holder: TagStruct<'a>) -> Option<(TagField<'a>, TagStruct<'a>)> {
        let marker = self.marker(holder);
        let mut seen = 0usize;
        for field in holder.fields_all() {
            if let Some(marker) = marker
                && field.field_type() != TagFieldType::Explanation
                && field.clean_name() == marker.clean_name
            {
                if seen == marker.occurrence {
                    return Some((field, holder));
                }
                seen += 1;
            }
            let inner = match field.field_type() {
                TagFieldType::Struct => field.as_struct(),
                TagFieldType::Array => field.as_array().and_then(|array| array.element(0)),
                _ => None,
            };
            if let Some(found) = inner.and_then(|inner| self.find_marked_field(inner)) {
                return Some(found);
            }
        }
        None
    }

    /// The first field named `name` in the flattened walk.
    fn find_field_named<'a>(&self, holder: TagStruct<'a>, name: &str) -> Option<(TagField<'a>, TagStruct<'a>)> {
        for field in holder.fields_all() {
            if field.clean_name() == name {
                return Some((field, holder));
            }
            let inner = match field.field_type() {
                TagFieldType::Struct => field.as_struct(),
                TagFieldType::Array => field.as_array().and_then(|array| array.element(0)),
                _ => None,
            };
            if let Some(found) = inner.and_then(|inner| self.find_field_named(inner, name)) {
                return Some(found);
            }
        }
        None
    }

    /// The marker recorded for `holder`'s definition whose field it matches.
    fn marker(&self, holder: TagStruct<'_>) -> Option<&Marker> {
        let matches = |m: &&Marker| {
            holder
                .fields_all()
                .filter(|field| field.field_type() != TagFieldType::Explanation && field.clean_name() == m.clean_name)
                .nth(m.occurrence)
                .is_some()
        };
        let by_guid = self.markers_by_guid.get(&holder.definition().guid());
        by_guid
            .and_then(|markers| markers.iter().find(matches))
            .or_else(|| self.markers_by_name.get(holder.name())?.iter().find(matches))
    }

    fn flags(&self, value: i64, names: Vec<(u32, String)>) -> String {
        match self.settings.flags {
            FlagsStyle::Number => value.to_string(),
            FlagsStyle::Names => {
                let mut names = names;
                names.sort_by_key(|(bit, _)| *bit);
                names.into_iter().map(|(_, name)| name).collect::<Vec<_>>().join(",")
            }
        }
    }

    /// A block index takes its target element's label: the whole rule again,
    /// on the block the field points into.
    fn block_index(&self, ctx: Context, chain: &[TagStruct<'_>], field: TagField<'_>, index: i64) -> String {
        if index == -1 {
            return "NONE".to_owned();
        }
        match self.find_target_block(chain, field) {
            Some((ancestors, block)) => self.label_in(ctx, &ancestors, block, index),
            None => self.bad_index(index),
        }
    }

    /// The block a block-index field points into, and the structs that hold
    /// it (the tag's root first), found by the engine's resolver
    /// ([`crate::tag_files::tag_group_editing::block_index_targets::IndexTargets::resolve_field`]): a custom
    /// index through its `index_target` annotation, a declared one the way
    /// `c_tag_block_resolver::find_block_recursive` searches. `chain` starts
    /// at the tag's root and ends with the struct holding `field`.
    ///
    /// A chain whose structs can't be placed under its first one (a caller
    /// that passed no root) falls back to searching the chain's own structs
    /// for the declared target, innermost first.
    fn find_target_block<'a>(&self, chain: &[TagStruct<'a>], field: TagField<'_>) -> Option<(Vec<TagStruct<'a>>, TagBlock<'a>)> {
        let (&root, &holder) = (chain.first()?, chain.last()?);
        let Some(holder_path) = chain_path(chain) else {
            let (depth, block) = nearest_declared_block(chain, field)?;
            return Some((chain[..=depth].to_vec(), block));
        };
        let target = self.index_targets.resolve_field(root, holder, &holder_path, field)?;
        block_with_ancestors(root, &target.path)
    }
}

/// [`ElementLabels::find_target_block`]'s fallback: the first field holding a
/// block of the declared target definition, searched in the field's own
/// struct and then outward through its ancestors. Returns the depth in
/// `chain` of the struct that holds the found block.
fn nearest_declared_block<'a>(chain: &[TagStruct<'a>], field: TagField<'_>) -> Option<(usize, TagBlock<'a>)> {
    let target = field.definition().block_index_target()?;
    let target = target.name();
    chain.iter().enumerate().rev().find_map(|(depth, holder)| {
        holder
            .fields_all()
            .filter_map(|candidate| candidate.as_block())
            .find(|block| block.definition().name() == target)
            .map(|block| (depth, block))
    })
}

/// Whether two views are the same struct. An inline struct at offset 0 starts
/// where its holder does, so the start alone can't tell them apart; its
/// length (or its definition) can.
fn same_struct(a: TagStruct<'_>, b: TagStruct<'_>) -> bool {
    a.raw().as_ptr() == b.raw().as_ptr()
        && a.raw().len() == b.raw().len()
        && a.definition().name() == b.definition().name()
}

/// The path from `chain`'s first struct to its last, in the resolver's
/// spelling (`name#3`, `[i]` for an entry): each struct must sit inside the
/// one before it, as an entry of one of its blocks or arrays or as an inline
/// struct at any depth. `None` when one doesn't.
fn chain_path(chain: &[TagStruct<'_>]) -> Option<String> {
    let mut path = String::new();
    for pair in chain.windows(2) {
        let [outer, inner] = pair else { return None };
        if same_struct(*outer, *inner) {
            continue;
        }
        path = crate::tag_files::tag_group_editing::block_index_targets::join(&path, &locate(*outer, *inner)?);
    }
    Some(path)
}

/// Where `inner` sits in `outer`: an entry of a block `outer` holds inline, or
/// an inline struct or array entry at any depth. Child blocks' own entries are
/// not searched, so the cost is the size of `outer`'s inline fields.
fn locate(outer: TagStruct<'_>, inner: TagStruct<'_>) -> Option<String> {
    for field in outer.fields_all() {
        let step = crate::tag_files::tag_group_editing::block_index_targets::segment(field);
        if let Some(block) = field.as_block() {
            if let Some(index) = block.iter().position(|entry| same_struct(entry, inner)) {
                return Some(format!("{step}[{index}]"));
            }
        } else if let Some(nested) = field.as_struct() {
            if same_struct(nested, inner) {
                return Some(step);
            }
            if let Some(rest) = locate(nested, inner) {
                return Some(crate::tag_files::tag_group_editing::block_index_targets::join(&step, &rest));
            }
        } else if let Some(array) = field.as_array() {
            for index in 0..array.len() {
                let Some(entry) = array.element(index) else { continue };
                let step = format!("{step}[{index}]");
                if same_struct(entry, inner) {
                    return Some(step);
                }
                if let Some(rest) = locate(entry, inner) {
                    return Some(crate::tag_files::tag_group_editing::block_index_targets::join(&step, &rest));
                }
            }
        }
    }
    None
}

/// The block at `block_path` under `root`, and the structs that hold it: the
/// root, then one per path segment before the block's own.
fn block_with_ancestors<'a>(root: TagStruct<'a>, block_path: &str) -> Option<(Vec<TagStruct<'a>>, TagBlock<'a>)> {
    let mut ancestors = vec![root];
    let mut segments = block_path.split('/').peekable();
    let mut so_far = String::new();
    while let Some(segment) = segments.next() {
        if segments.peek().is_none() {
            let block = ancestors.last()?.field_path(segment)?.as_block()?;
            return Some((ancestors, block));
        }
        if !so_far.is_empty() {
            so_far.push('/');
        }
        so_far.push_str(segment);
        ancestors.push(root.descend(&so_far)?);
    }
    None
}

/// Halo 2's oldest tags store an `old_string_id` as 32 inline bytes that the
/// layout reads as absent.
fn legacy_inline_old_string_id(field: TagField<'_>, holder: Option<&TagStruct<'_>>) -> Option<TagFieldData> {
    if field.field_type() != TagFieldType::OldStringId {
        return None;
    }
    let offset = field.definition().offset() as usize;
    let bytes = holder?.raw().get(offset..offset + 32)?;
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let text = std::str::from_utf8(&bytes[..end]).ok()?.trim();
    let printable = !text.is_empty() && text.bytes().all(|b| (0x20..=0x7e).contains(&b));
    printable.then(|| TagFieldData::OldStringId(crate::tag_files::tag_fields::StringIdData { string: text.to_owned() }))
}

/// A tag path's file name: the text after the last `\`.
fn file_name(path: &str) -> &str {
    path.rsplit('\\').next().unwrap_or(path)
}

/// Radians to degrees the way the editors do it: in 32-bit float.
fn degrees(radians: f32) -> f64 {
    (radians * 57.29578_f32) as f64
}

fn join(values: &[f32]) -> String {
    values.iter().map(|&v| g6(v as f64)).collect::<Vec<_>>().join(",")
}

fn join_degrees(values: &[f32]) -> String {
    values.iter().map(|&v| g6(degrees(v))).collect::<Vec<_>>().join(",")
}

/// C's `printf("%.6g", value)`.
pub fn g6(value: f64) -> String {
    const PRECISION: i32 = 6;
    if value.is_nan() {
        return "nan".to_owned();
    }
    if value.is_infinite() {
        return if value < 0.0 { "-inf" } else { "inf" }.to_owned();
    }
    if value == 0.0 {
        return if value.is_sign_negative() { "-0" } else { "0" }.to_owned();
    }
    // The exponent after rounding to six significant digits decides the style.
    let scientific = format!("{:.*e}", (PRECISION - 1) as usize, value);
    let (mantissa, exponent) = scientific.split_once('e').unwrap_or((&scientific, "0"));
    let exponent: i32 = exponent.parse().unwrap_or(0);
    if !(-4..PRECISION).contains(&exponent) {
        let mantissa = trim_fraction(mantissa);
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{mantissa}e{sign}{:02}", exponent.abs())
    } else {
        let decimals = (PRECISION - 1 - exponent).max(0) as usize;
        trim_fraction(&format!("{value:.decimals$}")).to_owned()
    }
}

fn trim_fraction(text: &str) -> &str {
    if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.')
    } else {
        text
    }
}

fn parse_entry(entry: EntryJson, file: &str, path: &Path, key: &str) -> Result<evaluate::Entry, ElementLabelsError> {
    let fail = |error| ElementLabelsError::Template { file: path.to_owned(), key: key.to_owned(), error };
    let alternatives = match entry.label {
        None => None,
        Some(list) => Some(
            list.into_iter().map(|alternative| parse_alternative(alternative, &fail)).collect::<Result<Vec<_>, _>>()?,
        ),
    };
    let maps = parse_maps(entry.maps, path)?;
    Ok(evaluate::Entry {
        source: entry.source,
        alternatives,
        maps,
        max_length: entry.max_length,
        file: file.to_owned(),
    })
}

fn parse_alternative(
    alternative: AlternativeJson,
    fail: &impl Fn(template::ParseError) -> ElementLabelsError,
) -> Result<evaluate::Alternative, ElementLabelsError> {
    Ok(match alternative {
        AlternativeJson::Plain(text) => evaluate::Alternative {
            when: None,
            template: template::parse_template(&text).map_err(fail)?,
            join: None,
        },
        AlternativeJson::When(WhenJson { when, format }) => evaluate::Alternative {
            when: Some(template::parse_condition(&when).map_err(fail)?),
            template: template::parse_template(&format).map_err(fail)?,
            join: None,
        },
        AlternativeJson::Join(JoinJson { when, join, prefix, parts }) => evaluate::Alternative {
            when: when.map(|when| template::parse_condition(&when)).transpose().map_err(fail)?,
            template: template::parse_template("").map_err(fail)?,
            join: Some(evaluate::Join {
                separator: join,
                prefix: prefix.map(|prefix| template::parse_template(&prefix)).transpose().map_err(fail)?,
                parts: parts
                    .into_iter()
                    .map(|part| {
                        Ok(match part {
                            PartJson::Text(text) => evaluate::Part::Text(template::parse_template(&text).map_err(fail)?),
                            PartJson::Choice(choices) => evaluate::Part::Choice(
                                choices.into_iter().map(|choice| parse_alternative(choice, fail)).collect::<Result<_, _>>()?,
                            ),
                        })
                    })
                    .collect::<Result<_, ElementLabelsError>>()?,
            }),
        },
    })
}

fn parse_maps<M>(maps: impl IntoIterator<Item = (String, MapJson)>, path: &Path) -> Result<M, ElementLabelsError>
where
    M: FromIterator<(String, evaluate::LabelMap)>,
{
    maps.into_iter().map(|(name, map)| Ok((name.clone(), parse_map(map, path, &name)?))).collect()
}

fn parse_map(map: MapJson, path: &Path, name: &str) -> Result<evaluate::LabelMap, ElementLabelsError> {
    let values = map
        .values
        .into_iter()
        .map(|(key, value)| match key.parse() {
            Ok(number) => Ok((number, value)),
            Err(_) => Err(ElementLabelsError::MapKey { file: path.to_owned(), map: name.to_owned(), value: key }),
        })
        .collect::<Result<_, _>>()?;
    Ok(evaluate::LabelMap { names: map.names, values, otherwise: map.otherwise })
}

fn push_unique(markers: &mut Vec<Marker>, marker: Marker) {
    if !markers.contains(&marker) {
        markers.push(marker);
    }
}

/// An integer, flags or block-flags field's value as the editors read it, so
/// a label prints and compares one number. Byte, word and dword integers are
/// signed (the H4-engine element formatter, `sub_140715E50` in
/// halo2a_tag_test.exe, prints them through `int8`/`int16`/`int32` `%d`);
/// byte flags are unsigned, word flags signed 16-bit and long flags signed
/// 32-bit, as Guerilla reads them. `None` for anything else.
pub(super) fn integer_value(value: &TagFieldData) -> Option<i64> {
    use TagFieldData as D;
    Some(match *value {
        D::CharInteger(v) => v.into(),
        D::ShortInteger(v) => v.into(),
        D::LongInteger(v) => v.into(),
        D::ByteInteger(v) => (v as i8).into(),
        D::WordInteger(v) => (v as i16).into(),
        D::DwordInteger(v) => (v as i32).into(),
        D::ByteFlags { value, .. } | D::ByteBlockFlags(value) => value.into(),
        D::WordFlags { value, .. } | D::WordBlockFlags(value) => (value as i16).into(),
        D::LongFlags { value, .. } | D::LongBlockFlags(value) => (value as i32).into(),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The label printed a byte of 200 as -56 while `:format`, arithmetic and
    /// comparisons read it as 200; both now read the one signed value.
    #[test]
    fn integer_fields_read_with_one_signedness_for_printing_and_arithmetic() {
        use TagFieldData as D;
        assert_eq!(integer_value(&D::ByteInteger(200)), Some(-56));
        assert_eq!(integer_value(&D::WordInteger(0xFFFF)), Some(-1));
        assert_eq!(integer_value(&D::DwordInteger(u32::MAX)), Some(-1));
        assert_eq!(integer_value(&D::ByteFlags { value: 200, names: Vec::new() }), Some(200));
        assert_eq!(integer_value(&D::WordBlockFlags(0x8000)), Some(-32768));
        assert_eq!(integer_value(&D::LongBlockFlags(0xFFFF_FFFE)), Some(-2));
        assert_eq!(integer_value(&D::Real(1.0)), None);
    }

    #[test]
    fn g6_matches_c() {
        let cases = [
            (0.0, "0"),
            (1.0, "1"),
            (0.5, "0.5"),
            (0.01, "0.01"),
            (123456.0, "123456"),
            (1234567.0, "1.23457e+06"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (-2.5, "-2.5"),
            (100.0, "100"),
            (999999.5, "1e+06"),
            (57.29578, "57.2958"),
            (0.1f32 as f64, "0.1"),
        ];
        for (value, want) in cases {
            assert_eq!(g6(value), want, "{value}");
        }
    }

    #[test]
    fn degrees_round_in_f32() {
        assert_eq!(g6(degrees(std::f32::consts::FRAC_PI_2)), "90");
        assert_eq!(g6(degrees(1.0)), "57.2958");
    }

    #[test]
    fn file_name_drops_folders() {
        assert_eq!(file_name("objects\\characters\\cyborg\\cyborg"), "cyborg");
        assert_eq!(file_name("cyborg"), "cyborg");
        assert_eq!(file_name(""), "");
    }

    #[test]
    fn bad_index_text_follows_the_game() {
        let classic = ElementLabels {
            settings: Settings { bad_index: "BAD".to_owned(), ..Settings::default() },
            ..ElementLabels::default()
        };
        assert_eq!(classic.bad_index(-1), "NONE");
        assert_eq!(classic.bad_index(7), "BAD");
        assert_eq!(ElementLabels::default().bad_index(7), "BAD: 7");
    }

    use crate::test_kits::kit_tags;

    fn rules(game: &str) -> ElementLabels {
        ElementLabels::load(format!("../definitions/{game}")).expect("load label rules")
    }

    fn classic_tag(game: &str, path: &std::path::Path) -> crate::TagFile {
        let group = path.extension().unwrap().to_string_lossy().into_owned();
        let layout = crate::TagLayout::from_json(format!("../definitions/{game}/{group}.json")).unwrap();
        crate::tag_files::tag_files_dx9::read_classic_tag_file(&std::fs::read(path).unwrap(), layout).unwrap()
    }

    fn label(rules: &ElementLabels, tag: &crate::TagFile, block: &str, index: i64) -> String {
        rules.label_tag(tag, block, index).unwrap_or_else(|| panic!("no block {block}"))
    }

    /// CE's markers come from the definitions: the tag's layout strips `^`.
    /// A tag reference prints its file name; a struct with no `^` and no
    /// callback falls back to "%d. <block name>".
    #[test]
    fn ce_labels_follow_guerilla() {
        let Some(tags) = kit_tags("BLAM_TEST_HCEEK") else { return };
        let rules = rules("haloce_mcc");
        let a50 = classic_tag("haloce_mcc", &tags.join("levels/a50/a50_cinema.scenario"));
        assert_eq!(label(&rules, &a50, "object names", 0), "keyes");
        assert_eq!(label(&rules, &a50, "skies", 0), "skynight0");
        assert_eq!(label(&rules, &a50, "player starting locations", 1), "1. scenario_players_block");
        assert_eq!(label(&rules, &a50, "object names", -1), "NONE");
        assert_eq!(label(&rules, &a50, "object names", 9999), "BAD");
        let model = classic_tag("haloce_mcc", &tags.join("weapons/sniper rifle/sniper rifle.gbxmodel"));
        assert_eq!(label(&rules, &model, "shaders", 0), "sniper rifle metal");
    }

    /// CE's label callbacks, through their `element_label` entries: a table
    /// (the unit-seat animation the plan opened with), a placement's object
    /// name and palette file, a squad under its encounter's platoon, an AI
    /// command, a pitch range, a weapon trigger.
    #[test]
    fn ce_callbacks_follow_guerilla() {
        let Some(tags) = kit_tags("BLAM_TEST_HCEEK") else { return };
        let rules = rules("haloce_mcc");
        let animations = classic_tag("haloce_mcc", &tags.join("weapons/flamethrower/fp/fp.model_animations"));
        assert_eq!(label(&rules, &animations, "UNITS[0]/animations", 0), "airborne-dead");
        let a50 = classic_tag("haloce_mcc", &tags.join("levels/a50/a50_cinema.scenario"));
        assert_eq!(label(&rules, &a50, "scenery", 0), "marine1_plasma plasma_rifle");
        let d40 = classic_tag("haloce_mcc", &tags.join("levels/d40/d40.scenario"));
        assert_eq!(label(&rules, &d40, "encounters[0]/squads", 2), "(def)carriers");
        assert_eq!(label(&rules, &d40, "command lists[0]/commands", 0), " 0: pause 0.1");
        assert_eq!(label(&rules, &d40, "command lists[2]/commands", 1), " 1: move forwards for 2.0 sec");
        let engine = classic_tag("haloce_mcc", &tags.join("sound/sfx/vehicles/warthog_7_engine.sound"));
        assert_eq!(label(&rules, &engine, "pitch ranges", 0), "porsche_med:1.40 to 1.75");
        let rifle = classic_tag("haloce_mcc", &tags.join("weapons/sniper rifle/sniper rifle.weapon"));
        assert_eq!(label(&rules, &rifle, "triggers", 0), "primary");
        assert_eq!(label(&rules, &rifle, "item/object/functions", 0), "A out (muzzle flash)");
    }

    /// H2's label callbacks: entries are found by the tag's group (Halo 2
    /// reuses block names across files), placements name their object only in
    /// a scenario, zone sets read the scenario's zones, constraint edges and
    /// rigid bodies the physics model's nodes and regions.
    #[test]
    fn h2_callbacks_follow_guerilla() {
        let Some(tags) = kit_tags("BLAM_TEST_H2EK") else { return };
        let rules = rules("halo2_mcc");
        let delta = classic_tag("halo2_mcc", &tags.join("scenarios/solo/08b_deltacontrol/08b_deltacontrol.scenario"));
        assert_eq!(label(&rules, &delta, "controls", 0), "s8_hunter_door_switch dcr_holo_switch");
        assert_eq!(label(&rules, &delta, "Orders[0]/Primary area set", 0), "areas_1 (e1_scarab_canyon_wraiths)");
        let resource = classic_tag(
            "halo2_mcc",
            &tags.join("scenarios/solo/08b_deltacontrol/resources/08b_deltacontrol.scenario_devices_resource"),
        );
        assert_eq!(label(&rules, &resource, "controls", 0), " dcr_holo_switch");
        let mp = classic_tag("halo2_mcc", &tags.join("multiplayer/multiplayer_globals.multiplayer_globals"));
        assert_eq!(label(&rules, &mp, "runtime[0]/general events", 1), "kill : effect player");
        let dialogue = classic_tag("halo2_mcc", &tags.join("ai/ai_dialogue_globals.ai_dialogue_globals"));
        assert_eq!(label(&rules, &dialogue, "patterns", 0), "death/chr_kllfoe");
        let tram = classic_tag(
            "halo2_mcc",
            &tags.join("scenarios/objects/solo/spacestation/ss_tram_car/ss_tram_car.physics_model"),
        );
        assert_eq!(label(&rules, &tram, "node edges", 0), "*door_2:car");
        let wall = classic_tag(
            "halo2_mcc",
            &tags.join("scenarios/objects/special/player_wall_solid/player_wall_solid.physics_model"),
        );
        assert_eq!(label(&rules, &wall, "rigid bodies", 0), "player_wall (default default)");
        assert_eq!(label(&rules, &wall, "materials", 0), "energy");
    }

    /// H2: an enum prints its option name, an old_string_id its string.
    #[test]
    fn h2_labels_follow_guerilla() {
        let Some(tags) = kit_tags("BLAM_TEST_H2EK") else { return };
        let rules = rules("halo2_mcc");
        let shader = classic_tag("halo2_mcc", &tags.join("ui/hud/shaders/ammo_meter.shader"));
        assert_eq!(label(&rules, &shader, "parameters[0]/animation properties", 0), "value");
        let effect = classic_tag("halo2_mcc", &tags.join("sound/weapons/plasma_grenade/throwgren.effect"));
        assert_eq!(label(&rules, &effect, "locations", 0), "root");
    }

    /// H3: enums and flags print names; a block index takes its target
    /// element's label; an unmarked struct falls back to its name.
    #[test]
    fn h3_labels_follow_guerilla() {
        let Some(tags) = kit_tags("BLAM_TEST_H3EK") else { return };
        let rules = rules("halo3_mcc");
        let chud = crate::TagFile::read(tags.join("ui/chud/globals.chud_globals_definition")).unwrap();
        assert_eq!(label(&rules, &chud, "skins", 1), "dervish");
        assert_eq!(label(&rules, &chud, "skins[0]/curvature infos", 1), "720p halfscreen");
        let decorators = crate::TagFile::read(
            tags.join("objects/levels/shared/flood_pustule/flood_pustule/flood_pustule.decorator_set"),
        )
        .unwrap();
        assert_eq!(label(&rules, &decorators, "decorator types", 0), "%flood_pustule");
        let jungle = crate::TagFile::read(tags.join("levels/solo/010_jungle/010_jungle.scenario")).unwrap();
        assert_eq!(label(&rules, &jungle, "zone set pvs", 0), "0. scenario_zone_set_pvs_block");
        assert_eq!(label(&rules, &jungle, "zone set pvs", 9999), "BAD: 9999");
    }

    /// A patrol point's `point^` is a custom block index, which only its
    /// `index_target` annotation (`../point set` → `points`) can resolve. Its
    /// label is the target point's label, never `BAD: n`. Every in-range
    /// patrol point of the solo scenarios is checked, and some must exist.
    #[test]
    fn h3_patrol_points_take_their_target_points_label() {
        let Some(tags) = kit_tags("BLAM_TEST_H3EK") else { return };
        let rules = rules("halo3_mcc");
        let targets = crate::tag_files::tag_group_editing::block_index_targets::IndexTargets::load("../definitions/halo3_mcc").unwrap();
        let mut checked = 0;
        for scenario in ["010_jungle", "020_base", "030_outskirts", "040_voi", "050_floodvoi", "070_waste", "100_citadel", "110_hc", "120_halo"] {
            let tag = crate::TagFile::read(tags.join(format!("levels/solo/{scenario}/{scenario}.scenario"))).unwrap();
            let root = tag.root();
            let squads = root.field("squads").and_then(|f| f.as_block()).map_or(0, |b| b.len());
            for squad in 0..squads {
                let teams_path = format!("squads[{squad}]/fire-teams");
                let teams = root.field_path(&teams_path).and_then(|f| f.as_block()).map_or(0, |b| b.len());
                for team in 0..teams {
                    let points_path = format!("{teams_path}[{team}]/points");
                    let points = root.field_path(&points_path).and_then(|f| f.as_block()).map_or(0, |b| b.len());
                    for point in 0..points {
                        let field_path = format!("{points_path}[{point}]/point");
                        let index = root.field_path(&field_path).and_then(|f| f.value()).and_then(|v| v.block_index());
                        let Some(index) = index.filter(|&i| i >= 0) else { continue };
                        let Some(target) = targets.resolve(root, &field_path) else { continue };
                        if index as usize >= target.len {
                            continue;
                        }
                        let got = label(&rules, &tag, &points_path, point as i64);
                        let want = rules.label_tag(&tag, &target.path, index).unwrap();
                        assert!(!got.starts_with("BAD"), "{scenario} {field_path}: {got}");
                        assert_eq!(got, want, "{scenario} {field_path}");
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 0, "no in-range patrol point in the solo scenarios");
    }

    /// H3's label callbacks, through their `element_label` entries. Each value
    /// is what the decompiled callback prints for that element: a reference
    /// frame names its placement only when one matches the object id
    /// (`[invalid]` otherwise), placements name their object only in a
    /// scenario, chud states join a field's flags with ` OR ` and the fields
    /// with ` AND `, and a pitch range alone in its block is "always played".
    #[test]
    fn h3_callbacks_follow_guerilla() {
        let Some(tags) = kit_tags("BLAM_TEST_H3EK") else { return };
        let rules = rules("halo3_mcc");
        let read = |path: &str| crate::TagFile::read(tags.join(path)).unwrap();
        let halo = read("levels/solo/120_halo/120_halo.scenario");
        assert_eq!(label(&rules, &halo, "reference frames", 0), "[invalid]:1");
        assert_eq!(label(&rules, &halo, "reference frames", 2), "trench_frigate:1");
        assert_eq!(label(&rules, &halo, "machines", 0), "120_halo_large_door01 forerunner_door_grand");
        assert_eq!(label(&rules, &halo, "controls", 0), "120_halo_large_door02_ctrl_a NONE");
        assert_eq!(label(&rules, &halo, "ai objectives[0]/tasks[0]/areas", 0), "areas_0 (control_room)");
        let devices = read("levels/ui/mainmenu/resources/mainmenu.scenario_devices_resource");
        assert_eq!(label(&rules, &devices, "machines", 0), " storm_main_menu");
        let rifle = read("ui/chud/assault_rifle.chud_definition");
        assert_eq!(
            label(&rules, &rifle, "widget collections[0]/base/state data", 0),
            "spartan AND 720p fullscreen OR 480p fullscreen OR 480i fullscreen",
        );
        assert_eq!(label(&rules, &rifle, "widget collections[2]/base/state data", 0), "unzoomed");
        let mp = read("multiplayer/multiplayer_globals.multiplayer_globals");
        assert_eq!(label(&rules, &mp, "runtime[0]/general events", 1), "kill : effect player");
        let warthog = read("sound/vehicles/warthog/new_warthog_right/track1/loop.sound");
        assert_eq!(label(&rules, &warthog, "pitch ranges", 0), "hi:868 to 1400");
        let flyby = read("sound/weapons/spike_rifle/spike_flyby.sound");
        assert_eq!(label(&rules, &flyby, "pitch ranges", 0), "always played");
        let knock = read("cinematics/ubercam_exports/130ld_legendary/130ld01_knock_knock.cinematic_scene");
        assert_eq!(label(&rules, &knock, "shots[0]/object functions[0]/keyframes", 0), "Frame   0");
        assert_eq!(label(&rules, &knock, "shots[0]/object functions", 0), "0. cin_matte_painting (planet_glow)");
        let finished = read("cinematics/ubercam_exports/130lc_epilogue/130lc03_its_finished.cinematic_scene");
        assert_eq!(label(&rules, &finished, "shots[1]/object functions[0]/keyframes", 1), "Frame 223 (Disable)");
        let physics = read("objects/vehicles/warthog/warthog.physics_model");
        assert_eq!(label(&rules, &physics, "node edges", 0), "*hull:bumper");
        // Saved with an older layout: labelled as the current struct.
        let bugger = read("objects/characters/bugger/bugger.collision_model");
        assert_eq!(
            label(&rules, &bugger, "regions[0]/permutations[0]/bsps[0]/bsp/bsp3d nodes", 0),
            "0. bsp3d_nodes_block_struct",
        );
    }

    /// ODST's label callbacks. GUI widgets print their name or, without one,
    /// their block's; chud states add the PDA bit; spawn points take their
    /// squad's cell label (empty here, as in Guerilla). A tag saved with an
    /// older layout is labelled by the current struct, the way the editor
    /// upgrades it on load: `120_halo`'s squads are H3-era `squads_struct`.
    #[test]
    fn odst_callbacks_follow_guerilla() {
        let Some(tags) = kit_tags(crate::test_kits::ODST_KIT) else { return };
        let rules = rules("halo3odst_mcc");
        let read = |path: &str| crate::TagFile::read(tags.join(path)).unwrap();
        let menu = read("ui/halox/start_menu/start_menu.gui_screen_widget_definition");
        assert_eq!(label(&rules, &menu, "groups[0]/bitmaps", 0), "0. background_bitmap");
        let skin = read("ui/halox/start_menu/sidebar_list.gui_skin_definition");
        assert_eq!(label(&rules, &skin, "bitmap blocks", 0), "0. [bitmap_widget_block]");
        let rifle = read("ui/chud/assault_rifle.chud_definition");
        assert_eq!(label(&rules, &rifle, "widget collections[0]/base/state data", 0), "spartan AND 720p fullscreen AND pda active");
        let progression = read("globals/game_progression.game_progression");
        assert_eq!(label(&rules, &progression, "profile variables/profile boolean", 1), "gp_arg_slot_01->gp_arg_slot_30");
        let shared = read("levels/shared/cache/h100_for_shared.scenario");
        assert_eq!(label(&rules, &shared, "squads[0]/spawn points", 0), ": phantom");
        let halo = read("levels/solo/120_halo/120_halo.scenario");
        assert_eq!(label(&rules, &halo, "squads", 0), "343_spark");
        let survival = read("firefight/survival_mode_globals.survival_mode_globals");
        assert_eq!(label(&rules, &survival, "game events", 0), "survival_welcome : all");
        let epilogue = read("levels/solo/130_epilogue/130_epilogue.scenario");
        assert_eq!(label(&rules, &epilogue, "player starting profile", 0), "player starting profile_0 : unknown : initial campaign");
    }

    /// Reach: a long block index recurses, several set flags join with `,`,
    /// and a real prints as `%.6g`.
    #[test]
    fn reach_labels_follow_managedblam() {
        let Some(tags) = kit_tags("BLAM_TEST_HREK") else { return };
        let rules = rules("haloreach_mcc");
        let objects = crate::TagFile::read(tags.join("multiplayer/globals.multiplayer_object_type_list")).unwrap();
        assert_eq!(label(&rules, &objects, "weapons", 0), "dmr");
        let settings =
            crate::TagFile::read(tags.join("multiplayer/game_engine_settings.game_engine_settings_definition")).unwrap();
        assert_eq!(
            label(&rules, &settings, "survival variants[1]/round properties", 1),
            "skull_tough_luck,skull_catch",
        );
        let deaths = crate::TagFile::read(tags.join("objects/characters/default.death_program_selector")).unwrap();
        assert_eq!(label(&rules, &deaths, "special type[0]/damage type[0]/velocity", 1), "0.6");
    }

    /// Reach's label callbacks. Remap tables index the owning list's weapons or
    /// vehicles; damage transfers and chud placements build their text from
    /// optional pieces; a negative CRC prints its 32-bit pattern.
    #[test]
    fn reach_callbacks_follow_managedblam() {
        let Some(tags) = kit_tags("BLAM_TEST_HREK") else { return };
        let rules = rules("haloreach_mcc");
        let read = |path: &str| crate::TagFile::read(tags.join(path)).unwrap();
        let objects = read("multiplayer/globals.multiplayer_object_type_list");
        assert_eq!(label(&rules, &objects, "weapon remapping[0]/remap table", 0), "plasma_pistol -> magnum");
        assert_eq!(label(&rules, &objects, "weapon remapping[0]/remap table", 2), "energy_sword -> REMOVE");
        assert_eq!(label(&rules, &objects, "vehicle remapping[0]/remap table", 0), "warthog -> mongoose");
        let bracers = read("objects/weapons/melee/skirmisher_bracers/skirmisher_bracers.model");
        assert_eq!(label(&rules, &bracers, "damage info/damage sections[1]/section damage transfers", 0), "0.50 pts: -> parent");
        let warthog = read("objects/vehicles/human/warthog/warthog.model");
        assert_eq!(
            label(&rules, &warthog, "damage info/damage sections[0]/instant responses[0]/response damage transfers", 0),
            "0.75 ceil: -> hull_front",
        );
        let spartans = read("objects/characters/spartans/spartans.model");
        assert_eq!(label(&rules, &spartans, "damage info/damage sections[0]/section health transfers", 0), "100.00%: -> head");
        let rifle = read("ui/chud/assault_rifle.chud_definition");
        assert_eq!(label(&rules, &rifle, "widget collections[1]/base/state data/state data", 0), "A:(weapon is right hand) H:(zoomed)");
        assert_eq!(
            label(&rules, &rifle, "widget collections[0]/bitmap widgets[0]/base/placement data/placement data", 1),
            "crosshairhalfscreen{720p halfscreen}",
        );
        let forge = read("levels/multi/forge_halo/forge_halo.scenario");
        assert_eq!(label(&rules, &forge, "map variant palettes compatibility[0]/crcs", 1), "0xDC4DBFF6 1.1246.0.0");
        let vehicle = read("objects/vehicles/human/warthog/warthog.vehicle");
        assert_eq!(
            label(&rules, &vehicle, "physics types/type-human_jeep[0]/engine/load and cruise sound", 0),
            "prototype_load_left -> abs_throttle",
        );
        let bonus = read("levels/solo/m70_bonus/m70_bonus.scenario");
        assert_eq!(label(&rules, &bonus, "squads[0]/spawn points", 0), "crew: driver");
        let menu = read("levels/ui/mainmenu/mainmenu.scenario");
        assert_eq!(label(&rules, &menu, "cubemaps", 1), "cubemap   1 : reference 3");
        // Source tags leave the packed graph index at -1, so no graph is found.
        let jorge = read("objects/characters/spartan_jorge/spartan_jorge.model_animation_graph");
        assert_eq!(label(&rules, &jorge, "content/modes[2]/weapon class[0]/ranged actions[0]/animations", 0), "<invalid animation>");
    }

    /// Halo 4's label callbacks. Sound RTPCs read the owning object's
    /// attachments; rewards do arithmetic on two fields; a damage transfer
    /// whose section is out of range prints no name, as tag_test does.
    #[test]
    fn halo4_callbacks_follow_tag_test() {
        let Some(tags) = kit_tags("BLAM_TEST_H4EK") else { return };
        let rules = rules("halo4_mcc");
        let read = |path: &str| crate::TagFile::read(tags.join(path)).unwrap();
        let jet_pack = read("objects/equipment/storm_jet_pack/storm_jet_pack.equipment");
        assert_eq!(label(&rules, &jet_pack, "Sound RTPCs", 0), "jetpack_loop -> equipment_energy_burned");
        let smg = read("objects/weapons/rifle/storm_forerunner_smg/storm_forerunner_smg.weapon");
        assert_eq!(label(&rules, &smg, "Sound RTPCs", 0), "No attachment - uses main body");
        let scorpion = read("objects/vehicles/human/storm_scorpion/storm_scorpion.vehicle");
        assert_eq!(label(&rules, &scorpion, "Sound Sweeteners", 0), "engine_audio -> ");
        let results = read("globals/game_results.game_completion_rewards_globals");
        assert_eq!(label(&rules, &results, "firefight[0]/easy matchmaking", 1), "62.0 xp per min +151% win/+0% place");
        let sacrifice = read("cinematics/cin_m091b_sacrifice/cin_m091b_sacrifice_000.cinematic_scene");
        assert_eq!(label(&rules, &sacrifice, "shots[0]/screen effects", 0), "0. cinematic_fade (1 - 155)");
        let kiss = read("cinematics/cin_m093_midnightkiss/cin_m093_midnightkiss_010.cinematic_scene_data");
        assert_eq!(label(&rules, &kiss, "shots[0]/dialogue", 0), "0. c_m93_00100");
        let missile = read("objects/temp/jacben/cruise_missile_model.model");
        assert_eq!(
            label(&rules, &missile, "damage info/damage sections[0]/instant responses[0]/response damage transfers", 0),
            "0.75 ceil: -> ",
        );
        let enlistment = read("globals/player_enlistment_globals.player_enlistment_globals_definition");
        assert_eq!(label(&rules, &enlistment, "enlistments[0]/grades", 1), "11730 xp: wetwork_grade_1");
        let laser = read("objects/weapons/pistol/storm_target_laser/storm_target_laser.weapon");
        assert_eq!(label(&rules, &laser, "item/object/function switches[0]/switched functions", 1), "0.50 - 1.00 : primary_charged");
        let incidents = read("globals/game_incident.incident_globals_definition");
        assert_eq!(label(&rules, &incidents, "incidents[0]/response", 0), " player_kill_player challenges");
        let pawn = read("objects/characters/storm_pawn/storm_pawn.model_animation_graph");
        assert_eq!(label(&rules, &pawn, "content/modes[2]/weapon class[0]/ranged actions[0]/animations", 0), "<invalid animation>");
    }

    /// A small definitions folder whose structs carry `element_label`s, and a
    /// tag built from it with `things` and `names` filled in.
    /// The folder is removed when the returned guard drops, failed asserts
    /// included.
    fn template_fixture() -> (crate::test_kits::TempDir, crate::TagFile) {
        use crate::tag_files::tag_fields::TagFieldData as D;
        let root = crate::test_kits::TempDir::new("element-label-templates");
        let game = root.join("halo3_mcc");
        std::fs::create_dir_all(&game).unwrap();
        std::fs::write(
            game.join("_meta.json"),
            r#"{"game":"halo3_mcc","tag_index":{"labt":"label_test"},"element_labels":{"callback":"struct","fallback_name":"struct","bad_index":"BAD: %d","flags":"names"}}"#,
        )
        .unwrap();
        let schema = r##"{
          "name": "label_test", "tag": "labt", "version": 1, "flags": 0, "block": "label_test_block",
          "blocks": {
            "label_test_block": {"max_count": 1, "struct": "label_test_struct"},
            "thing_block": {"max_count": 32, "struct": "thing_struct"},
            "name_block": {"max_count": 32, "struct": "name_struct"},
            "plain_block": {"max_count": 32, "struct": "plain_struct"}
          },
          "structs": {
            "label_test_struct": {"guid": "00000000000000000000000000000001", "size": 36, "fields": [
              {"type": "block", "name": "things", "definition": "thing_block"},
              {"type": "block", "name": "names", "definition": "name_block"},
              {"type": "block", "name": "plains", "definition": "plain_block"},
              {"type": "terminator", "name": null}]},
            "thing_struct": {"guid": "00000000000000000000000000000002", "size": 44, "fields": [
              {"type": "string", "name": "name"},
              {"type": "short_block_index", "name": "named", "definition": "name_block"},
              {"type": "short_enum", "name": "type", "definition": "kind_enum"},
              {"type": "long_flags", "name": "flags", "definition": "thing_flags"},
              {"type": "long_integer", "name": "count"},
              {"type": "terminator", "name": null}],
              "element_label": {"source": "test", "label": [
                {"when": "{flags} & 1", "format": "NOT {type|map:kinds}"},
                {"when": "{#group} == \"labt\" && {count} > 99", "format": "big {/names[{named|index}]/text} {#1}/{#count}"},
                "{name} ({count:03d})",
                "{named}",
                "#{#1}"],
                "maps": {"kinds": {"names": ["alpha", "beta"], "else": "other"}}}},
            "name_struct": {"guid": "00000000000000000000000000000003", "size": 32, "fields": [
              {"type": "string", "name": "text^"},
              {"type": "terminator", "name": null}],
              "element_label": {"source": "test", "label": [
                {"when": "{text} == \"quiet\"", "format": ""},
                "<{text}>"]}},
            "plain_struct": {"guid": "00000000000000000000000000000004", "size": 32, "fields": [
              {"type": "string", "name": "label^"},
              {"type": "terminator", "name": null}],
              "element_label": {"source": "test", "label": null}}
          },
          "enums_flags": {
            "kind_enum": {"options": ["a", "b", "c"]},
            "thing_flags": {"options": ["negate", "other"]}
          }
        }"##;
        std::fs::write(game.join("label_test.json"), schema).unwrap();
        let mut tag = crate::TagFile::new(game.join("label_test.json")).unwrap();
        let set = |tag: &mut crate::TagFile, block: &str, index: usize, field: &str, value: D| {
            let mut root = tag.root_mut();
            let mut block = root.field_mut(block).unwrap();
            let mut block = block.as_block_mut().unwrap();
            while block.len() <= index {
                block.add_element();
            }
            let mut element = block.element_mut(index).unwrap();
            element.field_mut(field).unwrap().set(value).unwrap();
        };
        set(&mut tag, "names", 0, "text", D::String("first".into()));
        set(&mut tag, "names", 1, "text", D::String("quiet".into()));
        // thing 0: flag bit 0 set → the `when`.
        set(&mut tag, "things", 0, "flags", D::LongFlags { value: 1, names: Vec::new() });
        set(&mut tag, "things", 0, "type", D::ShortEnum { value: 1, name: None });
        // thing 1: a name → the plain alternative, with a zero-padded count.
        set(&mut tag, "things", 1, "name", D::String("hello".into()));
        set(&mut tag, "things", 1, "count", D::LongInteger(7));
        set(&mut tag, "things", 1, "named", D::ShortBlockIndex(-1));
        // thing 2: no name, a block index → the target element's own template.
        set(&mut tag, "things", 2, "named", D::ShortBlockIndex(0));
        // thing 3: nothing set and the index is −1 → the last alternative.
        set(&mut tag, "things", 3, "named", D::ShortBlockIndex(-1));
        // thing 4: count above 99 → the root path, only with the group known.
        set(&mut tag, "things", 4, "count", D::LongInteger(100));
        set(&mut tag, "things", 4, "named", D::ShortBlockIndex(0));
        // thing 5: an out-of-range map value → the map's `else`.
        set(&mut tag, "things", 5, "flags", D::LongFlags { value: 1, names: Vec::new() });
        set(&mut tag, "things", 5, "type", D::ShortEnum { value: 2, name: None });
        set(&mut tag, "plains", 0, "label", D::String("generic".into()));
        (root, tag)
    }

    #[test]
    fn templates_pick_the_first_alternative_that_applies() {
        let (root, tag) = template_fixture();
        let rules = ElementLabels::load(root.join("halo3_mcc")).unwrap();
        let things = tag.root().field("things").unwrap().as_block().unwrap();
        let names = tag.root().field("names").unwrap().as_block().unwrap();
        let plains = tag.root().field("plains").unwrap().as_block().unwrap();
        let chain = [tag.root()];
        let label = |block, index| rules.label(&chain, block, index);
        assert_eq!(label(things, 0), "NOT beta");
        assert_eq!(label(things, 1), "hello (007)");
        // A block index takes its target's label, template and all.
        assert_eq!(label(things, 2), "<first>");
        assert_eq!(label(things, 3), "#4");
        assert_eq!(label(things, 5), "NOT other");
        // `{#group}` is unset without a context, so that alternative is skipped
        // and the block index applies; with the group it matches.
        assert_eq!(label(things, 4), "<first>");
        let ctx = Context { group: Some(u32::from_be_bytes(*b"labt")) };
        assert_eq!(rules.label_in(ctx, &chain, things, 4), "big first 5/6");
        // An empty result is final; it does not fall through.
        assert_eq!(label(names, 1), "");
        assert_eq!(label(names, 0), "<first>");
        // `label: null` defers to the generic rule.
        assert_eq!(label(plains, 0), "generic");
        assert_eq!(label(things, 99), "BAD: 99");
    }

    /// A tag saved with an older layout can lack fields that come before the
    /// `^` field in today's definitions. Keyed by position, the marker missed
    /// and the element fell back to `N. name`; keyed by clean name and
    /// occurrence (explanations left out), it still finds the field.
    #[test]
    fn a_marker_is_found_in_a_layout_missing_earlier_fields() {
        use crate::tag_files::tag_fields::TagFieldData as D;
        let root = crate::test_kits::TempDir::new("element-label-older-layout");
        let game = root.join("halo3_mcc");
        let older = root.join("older");
        std::fs::create_dir_all(&game).unwrap();
        std::fs::create_dir_all(&older).unwrap();
        std::fs::write(
            game.join("_meta.json"),
            r#"{"game":"halo3_mcc","tag_index":{"labo":"label_older"},"element_labels":{"callback":"struct","fallback_name":"struct","bad_index":"BAD: %d","flags":"names"}}"#,
        )
        .unwrap();
        let schema = |row_size: usize, row_fields: &str| {
            format!(
                r##"{{
          "name": "label_older", "tag": "labo", "version": 1, "flags": 0, "block": "label_older_block",
          "blocks": {{
            "label_older_block": {{"max_count": 1, "struct": "label_older_struct"}},
            "row_block": {{"max_count": 8, "struct": "row_struct"}}
          }},
          "structs": {{
            "label_older_struct": {{"guid": "00000000000000000000000000000011", "size": 12, "fields": [
              {{"type": "block", "name": "rows", "definition": "row_block"}},
              {{"type": "terminator", "name": null}}]}},
            "row_struct": {{"guid": "00000000000000000000000000000012", "size": {row_size}, "fields": [{row_fields}
              {{"type": "terminator", "name": null}}]}}
          }}
        }}"##
            )
        };
        // Today's definitions: a heading and a count before the marked name.
        std::fs::write(
            game.join("label_older.json"),
            schema(
                36,
                r#"{"type": "explanation", "name": "name", "definition": ""},
              {"type": "long_integer", "name": "count"},
              {"type": "string", "name": "name^"},"#,
            ),
        )
        .unwrap();
        // The older layout the tag was saved with: the name alone.
        std::fs::write(
            older.join("label_older.json"),
            schema(32, r#"{"type": "string", "name": "name^"},"#),
        )
        .unwrap();
        let mut tag = crate::TagFile::new(older.join("label_older.json")).unwrap();
        {
            let mut root_struct = tag.root_mut();
            let mut rows = root_struct.field_mut("rows").unwrap();
            let mut rows = rows.as_block_mut().unwrap();
            rows.add_element();
            let mut row = rows.element_mut(0).unwrap();
            row.field_mut("name").unwrap().set(D::String("hello".into())).unwrap();
        }
        let rules = ElementLabels::load(&game).unwrap();
        let rows = tag.root().field("rows").unwrap().as_block().unwrap();
        assert_eq!(rules.label(&[tag.root()], rows, 0), "hello");
    }

    #[test]
    fn labels_nested_past_the_depth_limit_show_a_bad_index() {
        let (root, tag) = template_fixture();
        let rules = ElementLabels::load(root.join("halo3_mcc")).unwrap();
        let things = tag.root().field("things").unwrap().as_block().unwrap();
        let chain = [tag.root()];
        // As if fifteen labels were already being worked out on this thread:
        // thing 2 follows its block index one level further and stops there.
        LABEL_DEPTH.with(|depth| depth.set(15));
        let nested = rules.label(&chain, things, 2);
        LABEL_DEPTH.with(|depth| depth.set(0));
        assert_ne!(nested, "<first>", "the block index was followed past the limit");
        assert_eq!(rules.label(&chain, things, 2), "<first>", "the depth is restored after each label");
    }

    #[test]
    fn a_template_that_does_not_parse_fails_the_load() {
        let (root, _) = template_fixture();
        let path = root.join("halo3_mcc/label_test.json");
        let text = std::fs::read_to_string(&path).unwrap().replace("{named}", "{named|nope}");
        std::fs::write(&path, text).unwrap();
        let error = ElementLabels::load(root.join("halo3_mcc")).unwrap_err().to_string();
        assert!(error.contains("thing_struct") && error.contains("nope"), "{error}");
    }

    #[test]
    fn a_misspelt_entry_or_alternative_key_fails_the_load() {
        for (from, to) in [
            (r#""element_label": {"source": "test", "label": ["#, r#""element_label": {"source": "test", "lable": ["#),
            (r#"{"when": "{text} == \"quiet\"", "format": ""}"#, r#"{"wen": "{text} == \"quiet\"", "format": ""}"#),
        ] {
            let (root, _) = template_fixture();
            let path = root.join("halo3_mcc/label_test.json");
            let original = std::fs::read_to_string(&path).unwrap();
            assert!(original.contains(from), "the fixture changed: {from}");
            std::fs::write(&path, original.replacen(from, to, 1)).unwrap();
            assert!(ElementLabels::load(root.join("halo3_mcc")).is_err(), "{to} loaded");
        }
    }

    #[test]
    fn a_map_value_key_that_is_not_a_number_fails_the_load() {
        let (root, _) = template_fixture();
        share_in_fixture(&root, "", r#""bad_keys": {"values": {"0x10": "sixteen"}}"#, r#"{"source": "test", "label": ["<{text}>"]}"#);
        let error = ElementLabels::load(root.join("halo3_mcc")).unwrap_err().to_string();
        assert!(error.contains("bad_keys") && error.contains("0x10"), "{error}");
    }

    /// One alternative at a time on `thing_struct`, to exercise each piece of
    /// the grammar against the same tag.
    #[test]
    fn template_grammar_against_a_tag() {
        let (root, tag) = template_fixture();
        let path = root.join("halo3_mcc/label_test.json");
        let original = std::fs::read_to_string(&path).unwrap();
        let start = original.find(r#""element_label": {"source": "test", "label": ["#).unwrap();
        let end = start + original[start..].find(r#""maps""#).unwrap();
        let things = tag.root().field("things").unwrap().as_block().unwrap();
        let chain = [tag.root()];
        let check = |label: &str, index: i64, want: &str| {
            let entry = format!(r#""element_label": {{"source": "test", "label": [{label}], "#);
            std::fs::write(&path, format!("{}{entry}{}", &original[..start], &original[end..])).unwrap();
            let rules = ElementLabels::load(root.join("halo3_mcc")).unwrap();
            assert_eq!(rules.label(&chain, things, index), want, "{label}");
        };
        // A predicate: the first `names` element whose text equals this one's name.
        check(r#""{/names[text == \"quiet\"]/text}""#, 0, "quiet");
        // Ending at the element itself takes its label, template and all (an
        // empty template result included).
        check(r#""[{/names[text == \"quiet\"]}]""#, 0, "[]");
        check(r#""[{/names[text == \"first\"]}]""#, 0, "[<first>]");
        // No element matches: the slot is unset, so the only alternative
        // doesn't apply and the generic rule labels it.
        check(r#""[{/names[text == {name}]}]""#, 1, "1. thing_struct");
        // A bare slot ending at an element is true when the element exists,
        // element 0 included (`names[0]` is "first").
        check(r#"{"when": "{/names[text == \"first\"]}", "format": "yes"}, "no""#, 0, "yes");
        check(r#"{"when": "{/names[text == \"loud\"]}", "format": "yes"}, "no""#, 0, "no");
        // A predicate whose bare path compares against a literal, then a sub-path.
        check(r#""{/names[text != \"first\"]/text|noalias}""#, 0, "quiet");
        // `any()` over a block, with bare paths relative to each element.
        check(r#"{"when": "any(/names[*], text == \"quiet\")", "format": "has quiet"}, "no""#, 0, "has quiet");
        check(r#"{"when": "any(/names[*], text == \"loud\")", "format": "has loud"}, "no""#, 0, "no");
        // starts_with, a `|count`, and `|join` over another block's labels.
        check(r#"{"when": "starts_with({name}, \"hel\")", "format": "{/names|count}: {/names|join:+}"}, "-""#, 1, "2: <first>+");
        // An enum by name, flags by name with a separator, and arithmetic.
        check(r#""{type|enum:kind_enum} {flags|flags:/} {count * 3 + 1}""#, 1, "a  22");
        check(r#""{type|enum:kind_enum} {flags|flags:/}""#, 0, "b negate");
        // `|none:` replaces a block index's NONE text and keeps the slot set;
        // `|index` is the raw value.
        check(r#""{named|none:nobody}/{named|index}""#, 3, "nobody/-1");
        check(r#""{named|none:nobody}/{named|index}""#, 2, "<first>/0");
        // `join`: the parts that come out non-empty, joined.
        check(r#"{"join": " AND ", "parts": ["{flags|flags: OR }", "{name}", "{type|enum:kind_enum}"]}"#, 0, "negate AND b");
        check(r#"{"join": " AND ", "parts": ["{flags|flags: OR }", "{name}"]}"#, 3, "");
        // A prefix, and parts that are alternatives of their own.
        check(r#"{"join": " AND ", "prefix": "{count}: ", "parts": [[{"when": "{flags} & 1", "format": "on"}], [{"when": "{flags} & 2", "format": "two"}], "{type|enum:kind_enum}"]}"#, 0, "0: on AND b");
    }

    /// Every game's entries parse and name real fields; the games whose
    /// entries are written have one for every label callback.
    #[test]
    fn element_label_entries_check_out() {
        for (game, complete) in [
            ("haloce_mcc", true),
            ("halo2_mcc", true),
            ("halo3_mcc", true),
            ("halo3odst_mcc", true),
            ("haloreach_mcc", true),
            ("halo4_mcc", true),
            ("halo2amp_mcc", true),
        ] {
            let problems = check::check(format!("../definitions/{game}"), complete).unwrap();
            if let Err(error) = ElementLabels::load(format!("../definitions/{game}")) {
                panic!("{game}: {error}");
            }
            assert!(problems.is_empty(), "{game}:\n{}", problems.join("\n"));
        }
    }

    /// The checks disagree with a broken entry: a misspelt field, a missing
    /// map, and a callback with no entry are each reported.
    #[test]
    fn element_label_checks_catch_mistakes() {
        let (root, _) = template_fixture();
        let path = root.join("halo3_mcc/label_test.json");
        let text = std::fs::read_to_string(&path)
            .unwrap()
            .replace("{name} ({count:03d})", "{nmae} ({count:03d})")
            .replace("{type|map:kinds}", "{type|map:sorts}")
            .replace("big {/names[", "big {/nmaes[")
            .replace(r#""plain_struct": {"#, r#""plain_struct": {"element_label_callback": "test 0x1", "#)
            .replace(r#""element_label": {"source": "test", "label": null}"#, r#""unused": 0"#);
        std::fs::write(&path, text).unwrap();
        let problems = check::check(root.join("halo3_mcc"), true).unwrap().join("\n");
        assert!(problems.contains("no field `nmae`"), "{problems}");
        assert!(problems.contains("no map `sorts`"), "{problems}");
        // A root path under a `{#group} ==` guard is checked against that group's root.
        assert!(problems.contains("no field `nmaes` in label_test_struct"), "{problems}");
        assert!(problems.contains("plain_struct: has a label callback but no element_label"), "{problems}");
    }

    /// An entry on a block, in a game whose callbacks are on structs, loads
    /// and is never read; the check says so.
    #[test]
    fn an_element_label_at_the_scope_the_game_ignores_is_reported() {
        let (root, _) = template_fixture();
        let path = root.join("halo3_mcc/label_test.json");
        let text = std::fs::read_to_string(&path).unwrap().replace(
            r#""plain_block": {"max_count": 32, "struct": "plain_struct"}"#,
            r#""plain_block": {"max_count": 32, "struct": "plain_struct", "element_label": {"source": "test", "label": ["x"]}}"#,
        );
        assert!(text.contains(r#""label": ["x"]"#), "the fixture changed");
        std::fs::write(&path, text).unwrap();
        let problems = check::check(root.join("halo3_mcc"), false).unwrap().join("\n");
        assert!(problems.contains("plain_block: element_label on a block, but this game's callbacks are on structs"), "{problems}");
    }

    /// Rewrite the fixture so `name_struct` names a shared entry and
    /// `thing_struct` a shared map, both from `_meta.json`.
    fn share_in_fixture(root: &Path, entries: &str, maps: &str, name_struct_label: &str) {
        let meta = root.join("halo3_mcc/_meta.json");
        let text = std::fs::read_to_string(&meta)
            .unwrap()
            .replace(r#""flags":"names"}"#, &format!(r#""flags":"names","entries":{{{entries}}},"maps":{{{maps}}}}}"#));
        std::fs::write(&meta, text).unwrap();
        let path = root.join("halo3_mcc/label_test.json");
        let text = std::fs::read_to_string(&path)
            .unwrap()
            .replace("{type|map:kinds}", "{type|map:shared_kinds}")
            .replace(
                r#""element_label": {"source": "test", "label": [
                {"when": "{text} == \"quiet\"", "format": ""},
                "<{text}>"]}"#,
                &format!(r#""element_label": {name_struct_label}"#),
            );
        std::fs::write(&path, text).unwrap();
    }

    /// A definition can name an entry from `_meta.json` instead of writing its
    /// own, and `|map:` falls back to `_meta.json`'s maps.
    #[test]
    fn shared_entries_and_maps_are_used_by_name() {
        let (root, tag) = template_fixture();
        share_in_fixture(
            &root,
            r#""quoted": {"source": "test", "label": ["[{text}]"]}"#,
            r#""shared_kinds": {"names": ["x", "y"]}"#,
            r#""quoted""#,
        );
        let rules = ElementLabels::load(root.join("halo3_mcc")).unwrap();
        let things = tag.root().field("things").unwrap().as_block().unwrap();
        let names = tag.root().field("names").unwrap().as_block().unwrap();
        let chain = [tag.root()];
        assert_eq!(rules.label(&chain, names, 0), "[first]");
        assert_eq!(rules.label(&chain, names, 1), "[quiet]");
        assert_eq!(rules.label(&chain, things, 0), "NOT y");
        assert!(check::check(root.join("halo3_mcc"), false).unwrap().is_empty());
    }

    /// A name with no shared entry fails the load; `check` reports it, a shared
    /// entry checked against a struct it doesn't fit, and shared entries and
    /// maps that nothing uses.
    #[test]
    fn shared_entry_mistakes_are_caught() {
        let (root, _) = template_fixture();
        share_in_fixture(
            &root,
            r#""quoted": {"source": "test", "label": ["[{text}]"]}, "orphan": {"source": "test", "label": ["x"]}"#,
            r#""shared_kinds": {"names": ["x", "y"]}, "unused_map": {"names": ["z"]}"#,
            r#""missing""#,
        );
        let error = ElementLabels::load(root.join("halo3_mcc")).unwrap_err().to_string();
        assert!(error.contains("name_struct") && error.contains("missing"), "{error}");
        let path = root.join("halo3_mcc/label_test.json");
        let text = std::fs::read_to_string(&path)
            .unwrap()
            .replace(r#""element_label": "missing""#, r#""element_label": "quoted""#)
            .replace(r#""element_label": {"source": "test", "label": null}"#, r#""element_label": "quoted""#);
        std::fs::write(&path, text).unwrap();
        ElementLabels::load(root.join("halo3_mcc")).unwrap();
        let problems = check::check(root.join("halo3_mcc"), false).unwrap().join("\n");
        assert!(problems.contains("plain_struct: no field `text` in plain_struct"), "{problems}");
        assert!(problems.contains("shared entry `orphan` is named by no definition"), "{problems}");
        assert!(problems.contains("shared map `unused_map` is used by no entry"), "{problems}");
        assert!(!problems.contains("`quoted`") && !problems.contains("`shared_kinds`"), "{problems}");
        let text = std::fs::read_to_string(&path).unwrap();
        std::fs::write(&path, text.replace(r#""element_label": "quoted"}"#, r#""element_label": "gone"}"#)).unwrap();
        let problems = check::check(root.join("halo3_mcc"), false).unwrap().join("\n");
        assert!(problems.contains("no shared element_label entry `gone`"), "{problems}");
    }
}
