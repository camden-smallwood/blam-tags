//! String list tags as a list of strings: Halo 2 on's
//! `multilingual_unicode_string_list` (string ids, one text per language, all
//! the text in one UTF-8 blob) and Halo CE's `unicode_string_list` (one UTF-16
//! text per element), and CE HUD messages (names, UTF-16 runs and runtime
//! prompt elements). Read from a tag, edited, and written back whole.
//!
//! The text blob is rebuilt the way every tool from Halo 2 on writes it
//! (`import_text.cpp`): each string's languages in order, each text followed
//! by a NUL, nothing shared. Every Halo 3 and Reach kit tag is already laid
//! out that way, so an edit leaves the rest of the blob byte for byte as it
//! was. A language with no text has offset -1, as the tools write it; the
//! tools never store an empty text.

mod hud;
mod markup;
pub use hud::{HUD_GROUP, MAX_NAME_LEN as MAX_HUD_NAME_LEN, hud_messages_file, parse_hud_messages_file, validate_hud_name};
mod syntax;
#[cfg(test)]
mod tests;

pub use markup::*;
pub use syntax::*;

use crate::game::GameId;
use crate::{StringIdData, TagFieldData, TagFile, TagStruct, TagStructMut};

/// `multilingual_unicode_string_list`.
pub const MULTILINGUAL_GROUP: u32 = u32::from_be_bytes(*b"unic");
/// Halo CE's `unicode_string_list`.
pub const CLASSIC_GROUP: u32 = u32::from_be_bytes(*b"ustr");

const REFERENCES_BLOCK: &str = "string references";
const TEXT_DATA: &str = "string data utf8";
const STRING_ID: &str = "string id";
const CLASSIC_TEXT: &str = "string";
const OFFSET_SUFFIX: &str = " offset";

/// The most UTF-16 units of one text a tool imports: Halo 2 on cut a string
/// at 1023; Halo CE's text data holds 32768 bytes, NUL included.
const MULTILINGUAL_MAX_UNITS: usize = 1023;
const CLASSIC_MAX_UNITS: usize = 16383;

pub fn is_string_list_group(group_tag: u32) -> bool {
    group_tag == MULTILINGUAL_GROUP || group_tag == CLASSIC_GROUP || group_tag == HUD_GROUP
}

/// How a string list keeps its text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Storage {
    /// String ids and per-language offsets into one UTF-8 blob.
    Multilingual,
    /// One UTF-16 text per element, no ids, one language.
    Classic,
    /// Named CE HUD messages, UTF-16 text runs and runtime prompt elements.
    HudMessages,
}

/// One language column.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Language {
    /// As the editor shows it: `Spanish (Latin America)`.
    pub name: String,
    /// The element field holding its offset: `mexican spanish offset`.
    field: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StringEntry {
    /// A string ID, a HUD message name, or `None` for CE Unicode lists.
    pub id: Option<String>,
    /// One per language; `None` where a language has no text. A HUD
    /// message's text holds a runtime element as `%{code}` and a literal
    /// percent as `%%`; a syntax with HUD messages on shows the game's names.
    pub texts: Vec<Option<String>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StringList {
    pub storage: Storage,
    pub languages: Vec<Language>,
    pub entries: Vec<StringEntry>,
    /// Offsets that point outside the text (past its end, or negative other
    /// than the tools' -1): read as no text, and written back as -1. One Halo 2 kit tag has them
    /// (`scenarios\descriptions\anchor_point`, whose text was cut to its
    /// first string).
    pub damaged_offsets: usize,
    /// The `substitution pairs` block (Reach, Halo 4, H2A, Halo 5 and Campaign
    /// Evolved layouts): the (component, property)
    /// names `{cui:…}` bindings are looked up by. Empty where there is none.
    pub pairs: Vec<(String, String)>,
}

impl Storage {
    /// Whether entries carry an id: a string id, or a HUD message's name.
    pub fn has_ids(self) -> bool {
        self != Self::Classic
    }

    /// The block holding one element per entry.
    pub fn rows_block(self) -> &'static str {
        match self {
            Self::HudMessages => hud::MESSAGES_BLOCK,
            Self::Multilingual | Self::Classic => REFERENCES_BLOCK,
        }
    }

    /// A game's syntax with this storage's own notation: HUD messages'
    /// `%` elements.
    pub fn text_syntax(self, syntax: TextSyntax) -> TextSyntax {
        syntax.with_hud_messages(self == Self::HudMessages)
    }
}

impl StringList {
    /// Whether the pairs hold a binding's (component, property), as the game
    /// looks it up.
    pub fn has_pair(&self, component: &str, property: &str) -> bool {
        let (component, property) = (fold_binding_name(component), fold_binding_name(property));
        self.pairs.iter().any(|(first, second)| *first == component && *second == property)
    }

    /// The most UTF-16 units one text may hold before a tool would cut it.
    pub fn max_text_units(&self) -> usize {
        match self.storage {
            Storage::Multilingual => MULTILINGUAL_MAX_UNITS,
            Storage::Classic => CLASSIC_MAX_UNITS,
            // `start index into text blob` is a short.
            Storage::HudMessages => 32767,
        }
    }

    /// An entry with no text, and an id no other entry has.
    pub fn new_entry(&self) -> StringEntry {
        let id = match self.storage {
            Storage::Classic => None,
            Storage::Multilingual | Storage::HudMessages => {
                let taken = |id: &str| self.entries.iter().any(|entry| entry.id.as_deref() == Some(id));
                let id = std::iter::once("new_string".to_owned())
                    .chain((1..).map(|n| format!("new_string_{n}")))
                    .find(|id| !taken(id))
                    .expect("unbounded");
                Some(id)
            }
        };
        StringEntry { id, texts: vec![None; self.languages.len()] }
    }
}

/// Read `tag`'s strings, or `None` if it is not a string list this reads
/// (or is a damaged one; [`try_read_string_list`] says why).
pub fn read_string_list(tag: &TagFile) -> Option<StringList> {
    try_read_string_list(tag).ok().flatten()
}

/// Read `tag`'s strings: `Ok(None)` when it is not a string list this reads,
/// `Err` with the reason when it is one but damaged (a HUD message list whose
/// spans or terminators don't add up).
pub fn try_read_string_list(tag: &TagFile) -> Result<Option<StringList>, String> {
    // Other groups have `string references` blocks too (Halo 4's HUD
    // globals, CUI screens); the shape alone does not make a string list.
    if !is_string_list_group(tag.group().tag) { return Ok(None); }
    if tag.group().tag == HUD_GROUP { return hud::read(tag).map(Some); }
    Ok(read_listed_strings(tag))
}

/// The multilingual or Classic list in a string-list group's tag.
fn read_listed_strings(tag: &TagFile) -> Option<StringList> {
    let root = tag.root();
    let block = root.field_path(REFERENCES_BLOCK)?.as_block()?;
    if let Some(data) = root.field_path(TEXT_DATA) {
        let data = data.as_data().unwrap_or(&[]);
        let languages = block_languages(&root)?;
        let mut damaged_offsets = 0;
        let entries = block
            .iter()
            .map(|element| StringEntry {
                id: element.read_string_id(STRING_ID),
                texts: languages
                    .iter()
                    .map(|language| {
                        let offset = element.read_int_any(&language.field)?;
                        // -1 is the tools' "no text"; any other offset
                        // outside the blob is damage a rewrite will clear.
                        if offset < -1 || offset >= data.len() as i128 {
                            damaged_offsets += 1;
                        }
                        text_at(data, offset)
                    })
                    .collect(),
            })
            .collect();
        let pairs = read_pairs(&root);
        return Some(StringList { storage: Storage::Multilingual, languages, entries, damaged_offsets, pairs });
    }
    // Halo CE: one UTF-16 text per element.
    let entries = block
        .iter()
        .map(|element| {
            let bytes = element.field_path(CLASSIC_TEXT).and_then(|field| field.as_data()).unwrap_or(&[]);
            StringEntry { id: None, texts: vec![Some(decode_utf16_text(bytes)).filter(|text| !text.is_empty())] }
        })
        .collect();
    Some(StringList {
        storage: Storage::Classic,
        languages: vec![Language { name: "Text".to_owned(), field: String::new() }],
        entries,
        damaged_offsets: 0,
        pairs: Vec::new(),
    })
}

/// The languages of a multilingual list, from its element's `… offset`
/// fields, in field order. Read off the element definition, so an empty list
/// has them too.
fn block_languages(root: &TagStruct<'_>) -> Option<Vec<Language>> {
    let block = root.field_path(REFERENCES_BLOCK)?.as_block()?;
    let definition = block.definition().struct_definition();
    let languages: Vec<Language> = definition
        .fields()
        .filter_map(|field| {
            let name = crate::clean_field_name(field.name());
            let language = name.strip_suffix(OFFSET_SUFFIX)?;
            Some(Language { name: language_display_name(language), field: name.to_string() })
        })
        .collect();
    (!languages.is_empty()).then_some(languages)
}

/// `english` → `English`, and the names Foundation gives the rest.
fn language_display_name(language: &str) -> String {
    match language {
        "mexican spanish" => "Spanish (Latin America)".to_owned(),
        "traditional chinese" => "Chinese (Traditional)".to_owned(),
        "simplified chinese" => "Chinese (Simplified)".to_owned(),
        other => {
            let mut name = String::with_capacity(other.len());
            let mut upper = true;
            for c in other.chars() {
                if upper {
                    name.extend(c.to_uppercase());
                } else {
                    name.push(c);
                }
                upper = c == ' ';
            }
            name
        }
    }
}

/// The text at `offset` in the blob, up to its NUL.
fn text_at(data: &[u8], offset: i128) -> Option<String> {
    let start = usize::try_from(offset).ok().filter(|&start| start < data.len())?;
    let end = data[start..].iter().position(|&b| b == 0).map_or(data.len(), |len| start + len);
    Some(decode_tool_utf8(&data[start..end]))
}

/// Read text the tools wrote: each UTF-16 unit as its own UTF-8 sequence, so
/// a character past U+FFFF is two three-byte sequences, not one four-byte
/// one. Ordinary UTF-8 reads the same.
fn decode_tool_utf8(bytes: &[u8]) -> String {
    if let Ok(text) = std::str::from_utf8(bytes) {
        return text.to_owned();
    }
    let mut units: Vec<u16> = Vec::with_capacity(bytes.len());
    let mut at = 0;
    while at < bytes.len() {
        let b = bytes[at];
        let (len, initial) = match b {
            0x00..=0x7F => (1, u32::from(b)),
            0xC0..=0xDF => (2, u32::from(b & 0x1F)),
            0xE0..=0xEF => (3, u32::from(b & 0x0F)),
            0xF0..=0xF7 => (4, u32::from(b & 0x07)),
            _ => (1, 0xFFFD),
        };
        let tail = bytes.get(at + 1..at + len).filter(|tail| tail.iter().all(|&t| t & 0xC0 == 0x80));
        let Some(tail) = tail else {
            units.push(0xFFFD);
            at += 1;
            continue;
        };
        let value = tail.iter().fold(initial, |value, &t| (value << 6) | u32::from(t & 0x3F));
        match char::from_u32(value) {
            Some(c) if len == 4 => units.extend(c.encode_utf16(&mut [0; 2]).iter()),
            _ if value <= 0xFFFF => units.push(value as u16),
            _ => units.push(0xFFFD),
        }
        at += len;
    }
    String::from_utf16_lossy(&units)
}

/// Write text as the tools do: each UTF-16 unit as its own UTF-8 sequence.
fn encode_tool_utf8(text: &str, out: &mut Vec<u8>) {
    for unit in text.encode_utf16() {
        let unit = u32::from(unit);
        match unit {
            0..=0x7F => out.push(unit as u8),
            0x80..=0x7FF => out.extend([0xC0 | (unit >> 6) as u8, 0x80 | (unit & 0x3F) as u8]),
            _ => out.extend([
                0xE0 | (unit >> 12) as u8,
                0x80 | ((unit >> 6) & 0x3F) as u8,
                0x80 | (unit & 0x3F) as u8,
            ]),
        }
    }
}

fn decode_utf16_text(bytes: &[u8]) -> String {
    let units: Vec<u16> = bytes
        .as_chunks::<2>().0.iter()
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .take_while(|&unit| unit != 0)
        .collect();
    String::from_utf16_lossy(&units)
}

fn encode_utf16_text(text: &str) -> Vec<u8> {
    text.encode_utf16().chain([0]).flat_map(u16::to_le_bytes).collect()
}

/// Write `list` into `tag`: the elements, their ids and offsets, and the
/// text blob rebuilt in the tools' order.
pub fn write_string_list(tag: &mut TagFile, list: &StringList) -> Result<(), String> {
    if list.storage == Storage::HudMessages { return hud::write(tag, list); }
    // A NUL ends a text when it is read back, so whatever followed it would
    // be lost; refuse it before the tag is touched, as the HUD writer does.
    if list.entries.iter().flat_map(|entry| entry.texts.iter().flatten()).any(|text| text.contains('\0')) {
        return Err("text cannot contain NUL".to_owned());
    }
    let mut root = tag.root_mut();
    let blob = {
        let mut field = root
            .field_path_mut(REFERENCES_BLOCK)
            .ok_or("the tag has no string references")?;
        let mut block = field.as_block_mut().ok_or("string references is not a block")?;
        while block.len() > list.entries.len() {
            block.delete_element(block.len() - 1).map_err(|error| error.to_string())?;
        }
        while block.len() < list.entries.len() {
            block.add_element();
        }
        match list.storage {
            Storage::HudMessages => unreachable!("handled above"),
            Storage::Classic => {
                for (index, entry) in list.entries.iter().enumerate() {
                    let mut element = block.element_mut(index).ok_or("string reference out of range")?;
                    let text = entry.texts.first().cloned().flatten().unwrap_or_default();
                    set(&mut element, CLASSIC_TEXT, TagFieldData::Data(encode_utf16_text(&text)))?;
                }
                None
            }
            Storage::Multilingual => {
                let mut blob = Vec::new();
                for (index, entry) in list.entries.iter().enumerate() {
                    let mut element = block.element_mut(index).ok_or("string reference out of range")?;
                    let id = entry.id.clone().unwrap_or_default();
                    set(&mut element, STRING_ID, TagFieldData::StringId(StringIdData { string: id }))?;
                    // Every language is written, a missing text as -1: an
                    // offset left alone would point into the rebuilt blob.
                    for (at, language) in list.languages.iter().enumerate() {
                        let text = entry.texts.get(at).and_then(Option::as_deref);
                        let offset = match text.filter(|text| !text.is_empty()) {
                            Some(text) => {
                                let offset = i32::try_from(blob.len()).map_err(|_| "the text is too large")?;
                                encode_tool_utf8(text, &mut blob);
                                blob.push(0);
                                offset
                            }
                            None => -1,
                        };
                        set(&mut element, &language.field, TagFieldData::LongInteger(offset))?;
                    }
                }
                Some(blob)
            }
        }
    };
    if let Some(blob) = blob {
        root.field_path_mut(TEXT_DATA)
            .ok_or("the tag has no string data")?
            .set(TagFieldData::Data(blob))
            .map_err(|error| error.to_string())?;
    }
    Ok(())
}

fn set(element: &mut TagStructMut<'_>, name: &str, value: TagFieldData) -> Result<(), String> {
    element
        .field_path_mut(name)
        .ok_or_else(|| format!("string reference has no {name}"))?
        .set(value)
        .map_err(|error| format!("{name}: {error}"))
}

/// One change to a string list, queued while the editor draws.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StringListEdit {
    /// Set one language's text; empty removes it.
    SetText { index: usize, language: usize, text: String },
    SetId { index: usize, id: String },
    /// Insert entries at `at`, in order.
    Insert { at: usize, entries: Vec<StringEntry> },
    /// Remove these entries.
    Remove { indices: Vec<usize> },
}

/// Apply `edits` to `tag`'s string list, in order, and write it back once.
/// Returns what changed, for the status line. The game is not consulted:
/// the tag's own layout says whether it has substitution pairs to rebuild.
pub fn apply_string_list_edits(
    tag: &mut TagFile,
    _game: Option<GameId>,
    edits: &[StringListEdit],
) -> Result<String, String> {
    let mut list = try_read_string_list(tag)?.ok_or("the tag is not a string list")?;
    let mut summaries = Vec::with_capacity(edits.len());
    for edit in edits {
        summaries.push(edit_list(&mut list, edit)?);
    }
    // One edit reports itself; a batch reports how many, since joining every
    // summary would not fit a status line.
    let summary = match summaries.as_slice() {
        [one] => one.clone(),
        [] => String::new(),
        many => format!("{} edits", many.len()),
    };
    write_string_list(tag, &list)?;
    // Every tool whose layout has the block rebuilds it from the text on
    // import (Reach's, and Halo 4's and H2A's, whose shipped pairs are
    // exactly the bindings of their text), so the block decides, not the game.
    rebuild_substitution_pairs(tag, &list)?;
    Ok(summary)
}

const SUBSTITUTION_PAIRS: &str = "substitution pairs";
const FIRST_STRING_ID: &str = "first string id";
const SECOND_STRING_ID: &str = "second string id";
/// Halo 4 on: the `+N`/`-N` offset written after a binding's property.
const ASSOCIATED_VALUE: &str = "associated value";
/// The most pairs a list holds (Reach's block definition).
const MAXIMUM_PAIRS: usize = 2048;

fn read_pairs(root: &TagStruct<'_>) -> Vec<(String, String)> {
    let Some(block) = root.field_path(SUBSTITUTION_PAIRS).and_then(|field| field.as_block()) else {
        return Vec::new();
    };
    block
        .iter()
        .map(|pair| {
            (
                pair.read_string_id(FIRST_STRING_ID).unwrap_or_default(),
                pair.read_string_id(SECOND_STRING_ID).unwrap_or_default(),
            )
        })
        .collect()
}

/// A binding name as Reach's tool stores it: ASCII lowercase, spaces and `-`
/// as `_`, at most 127 characters.
pub fn fold_binding_name(name: &str) -> String {
    name.chars()
        .map(|c| match c {
            ' ' | '-' => '_',
            c => c.to_ascii_lowercase(),
        })
        .take(127)
        .collect()
}

/// The `{cui:component.property}` bindings of `text`, left to right, as
/// Reach's tool finds them (`cui_string_parse.cpp`): the scan stops at the
/// first binding it can't read.
pub fn cui_bindings(text: &str) -> Vec<(String, String)> {
    scan_cui_bindings(text, false).into_iter().map(|binding| (binding.component, binding.property)).collect()
}

/// One `{cui:…}` binding of a string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CuiBinding {
    pub component: String,
    pub property: String,
    /// The `+N`/`-N` written after the property (`{cui:a.b+1}`); 0 without one.
    pub offset: i32,
}

/// The bindings of `text`, left to right. With `offsets`, a binding may end
/// in a sign and digits before its `}`, as Halo 4's and H2A's scanner reads
/// it (`c_cui_string_scanner::get_next_token`, which Reach's lacks); the
/// sign alone reads as 0. The scan stops at the first binding it can't read.
pub fn scan_cui_bindings(text: &str, offsets: bool) -> Vec<CuiBinding> {
    let ident = |text: &str| {
        let mut chars = text.char_indices();
        match chars.next() {
            Some((_, c)) if c.is_ascii_alphabetic() || c == '_' => {}
            _ => return 0,
        }
        chars.find(|&(_, c)| !(c.is_ascii_alphanumeric() || c == '_')).map_or(text.len(), |(at, _)| at)
    };
    let mut bindings = Vec::new();
    let mut rest = text;
    while let Some(at) = rest.find("{cui:") {
        let body = &rest[at + 5..];
        let component = ident(body);
        let Some(after) = body[component..].strip_prefix('.') else { break };
        let property = ident(after);
        let mut close = &after[property..];
        let mut offset = 0;
        if offsets && close.starts_with(['+', '-']) {
            let digits = close[1..].find(|c: char| !c.is_ascii_digit()).map_or(close.len(), |at| at + 1);
            offset = close[..digits].parse().unwrap_or(0);
            close = &close[digits..];
        }
        let Some(tail) = close.strip_prefix('}') else { break };
        if component == 0 || property == 0 {
            break;
        }
        bindings.push(CuiBinding {
            component: body[..component].to_owned(),
            property: after[..property].to_owned(),
            offset,
        });
        rest = tail;
    }
    bindings
}

/// Rebuild the `substitution pairs` block as the tools do on import (Reach's
/// `import_text.cpp`, 0x14034DAC0): cleared, then every `{cui:…}` binding
/// of every string's every language, in that order, each (component,
/// property) once, at most 2048. Where the pair has an `associated value`
/// (Halo 4 on), bindings are read with their offsets and the pair keeps the
/// offset of its first binding; the game looks pairs up by (component,
/// property) alone (`string_list_find_substitution_pair`). A layout without
/// the block is left alone.
pub fn rebuild_substitution_pairs(tag: &mut TagFile, list: &StringList) -> Result<(), String> {
    let has_values = {
        let root = tag.root();
        let Some(block) = root.field_path(SUBSTITUTION_PAIRS).and_then(|field| field.as_block()) else {
            return Ok(());
        };
        let definition = block.definition().struct_definition();
        
        definition.fields().any(|field| crate::clean_field_name(field.name()) == ASSOCIATED_VALUE)
    };
    let mut pairs: Vec<(String, String, i32)> = Vec::new();
    for text in list.entries.iter().flat_map(|entry| entry.texts.iter().flatten()) {
        for binding in scan_cui_bindings(text, has_values) {
            let (first, second) = (fold_binding_name(&binding.component), fold_binding_name(&binding.property));
            if pairs.len() < MAXIMUM_PAIRS && !pairs.iter().any(|(a, b, _)| *a == first && *b == second) {
                pairs.push((first, second, binding.offset));
            }
        }
    }
    let mut root = tag.root_mut();
    let Some(mut field) = root.field_path_mut(SUBSTITUTION_PAIRS) else {
        return Ok(());
    };
    let mut block = field.as_block_mut().ok_or("substitution pairs is not a block")?;
    while block.len() > pairs.len() {
        block.delete_element(block.len() - 1).map_err(|error| error.to_string())?;
    }
    while block.len() < pairs.len() {
        block.add_element();
    }
    for (index, (first, second, value)) in pairs.into_iter().enumerate() {
        let mut element = block.element_mut(index).ok_or("substitution pair out of range")?;
        set(&mut element, FIRST_STRING_ID, TagFieldData::StringId(StringIdData { string: first }))?;
        set(&mut element, SECOND_STRING_ID, TagFieldData::StringId(StringIdData { string: second }))?;
        // Set on every element, so a kept element can't carry an old value.
        if has_values {
            set(&mut element, ASSOCIATED_VALUE, TagFieldData::LongInteger(value))?;
        }
    }
    Ok(())
}

/// Whether another row among `others` already has string ID (or HUD message
/// name) `id`. Compared case and all, as the HMT and CSV importers compare;
/// those importers refuse a tag holding duplicates, so an edit that made one
/// would leave a tag they then reject. An empty id is not a name and never
/// collides.
fn id_taken<'a>(mut others: impl Iterator<Item = &'a StringEntry>, id: &str) -> bool {
    !id.is_empty() && others.any(|entry| entry.id.as_deref() == Some(id))
}

fn already_used(id: &str) -> String {
    format!("String ID \"{id}\" is already used")
}

fn edit_list(list: &mut StringList, edit: &StringListEdit) -> Result<String, String> {
    let count = list.entries.len();
    let out_of_range = |index: usize| format!("string {index} is out of range ({count} strings)");
    // The tools cut a longer text on import, so every edit is held to the
    // same limit here rather than by each caller.
    let max_units = list.max_text_units();
    let too_long = |text: &str| text.encode_utf16().count() > max_units;
    let too_long_error = || format!("a string is longer than the {max_units} UTF-16 units this engine keeps");
    match edit {
        StringListEdit::SetText { index, language, text } => {
            if too_long(text.as_str()) {
                return Err(too_long_error());
            }
            let entry = list.entries.get_mut(*index).ok_or_else(|| out_of_range(*index))?;
            let slot = entry.texts.get_mut(*language).ok_or("no such language")?;
            *slot = Some(text.clone()).filter(|text| !text.is_empty());
            Ok(format!("Edited string {index}"))
        }
        StringListEdit::SetId { index, id } => {
            if list.storage == Storage::Classic {
                return Err("Halo CE strings have no ids".to_owned());
            }
            if *index >= count {
                return Err(out_of_range(*index));
            }
            if id_taken(list.entries.iter().enumerate().filter(|(at, _)| at != index).map(|(_, entry)| entry), id) {
                return Err(already_used(id));
            }
            list.entries[*index].id = Some(id.clone());
            Ok(format!("Renamed string {index} to {id}"))
        }
        StringListEdit::Insert { at, entries } => {
            if *at > count {
                return Err(out_of_range(*at));
            }
            if entries.iter().flat_map(|entry| entry.texts.iter().flatten()).any(|text| too_long(text.as_str())) {
                return Err(too_long_error());
            }
            if list.storage != Storage::Classic {
                for (at, entry) in entries.iter().enumerate() {
                    if let Some(id) = &entry.id
                        && id_taken(list.entries.iter().chain(&entries[..at]), id)
                    {
                        return Err(already_used(id));
                    }
                }
            }
            let languages = list.languages.len();
            let fitted = entries.iter().cloned().map(|mut entry| {
                entry.texts.resize(languages, None);
                if list.storage == Storage::Classic {
                    entry.id = None;
                }
                entry
            });
            list.entries.splice(*at..*at, fitted);
            Ok(match entries.len() {
                1 => format!("Inserted string {at}"),
                n => format!("Inserted {n} strings at {at}"),
            })
        }
        StringListEdit::Remove { indices } => {
            let mut indices = indices.clone();
            indices.sort_unstable();
            indices.dedup();
            if let Some(&last) = indices.last()
                && last >= count
            {
                return Err(out_of_range(last));
            }
            for &index in indices.iter().rev() {
                list.entries.remove(index);
            }
            Ok(match indices.len() {
                1 => format!("Removed string {}", indices[0]),
                n => format!("Removed {n} strings"),
            })
        }
    }
}
