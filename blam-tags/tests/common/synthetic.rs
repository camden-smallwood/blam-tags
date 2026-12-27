//! Synthetic tags, built from the definitions and filled with values.
//!
//! Real tag files can't be committed, so the round-trip and mutation suites
//! make their own: a new tag of every group, with elements added to its
//! blocks and every leaf field set to a value that differs from the zero
//! fill — strings, string ids, tag references, data, enums and flags within
//! their declared options, block indices, every numeric and math type.
//! Everything is derived from a counter, so a tag is the same on every run.

use blam_tags::tag_files::tag_files_dx9::ClassicEngine;
use blam_tags::math::{ArgbColor, Bounds, Point2d, RealAhsvColor, RealArgbColor, RealEulerAngles2d, RealEulerAngles3d, RealHsvColor, RealPlane2d, RealPlane3d, RealPoint2d, RealPoint3d, RealQuaternion, RealRgbColor, RealVector2d, RealVector3d, Rectangle2d, RgbColor};
use blam_tags::{
    ApiInteropData, StringIdData, TagField, TagFieldData, TagFieldMut, TagFieldType, TagFile,
    TagReferenceData, TagStruct, TagStructMut,
};
use std::collections::BTreeMap;

/// The classic engine a definitions folder's tags are written in, or `None`
/// for the MCC (gen3+) games.
///
/// An id that is neither a [`GameId`](blam_tags::game::GameId) nor a classic
/// definitions folder fails here rather than getting the MCC writer silently.
pub fn classic_engine(game: &str) -> Option<ClassicEngine> {
    let engine = ClassicEngine::of_definitions(game);
    assert!(
        engine.is_some() || blam_tags::game::GameId::from_id(game).is_some(),
        "unknown game id {game:?}"
    );
    engine
}

/// Every definitions folder whose groups can be built as new tags, sorted:
/// each folder with a `_meta.json`, except Halo 5 Guardians, whose tags are
/// native ucsh files `TagFile::new` refuses. The suites that cover "every
/// game" check their lists against this, so a new folder is not left out
/// without anything saying so.
pub fn synthetic_games() -> Vec<String> {
    let mut games: Vec<String> = std::fs::read_dir(super::definitions_root())
        .unwrap()
        .filter_map(|entry| {
            let entry = entry.ok()?;
            let name = entry.file_name().into_string().ok()?;
            (entry.path().join("_meta.json").is_file() && name != "halo5_guardians").then_some(name)
        })
        .collect();
    games.sort();
    games
}

/// `(fourcc, group name)` for every group a game indexes, in index order.
pub fn groups(game: &str) -> Vec<(String, String)> {
    let path = super::definitions(game).join("_meta.json");
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    meta["tag_index"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(tag, name)| (tag.clone(), name.as_str().unwrap().to_owned()))
        .collect()
}

/// A new tag of `group` in `game`'s format: `TagFile::new` for the MCC games,
/// `TagFile::new_classic` for Halo CE and Halo 2.
pub fn new_tag(game: &str, group: &str) -> TagFile {
    let path = super::definitions(game).join(format!("{group}.json"));
    match classic_engine(game) {
        Some(engine) => TagFile::new_classic(&path, engine)
            .unwrap_or_else(|e| panic!("{game} {group}: new classic tag: {e}")),
        None => TagFile::new(&path).unwrap_or_else(|e| panic!("{game} {group}: new tag: {e}")),
    }
}

/// Read bytes back the way they were written: the MCC reader, or the
/// classic reader with the group's own layout.
pub fn read_back(game: &str, group: &str, bytes: &[u8]) -> Result<TagFile, String> {
    match classic_engine(game) {
        Some(_) => {
            let path = super::definitions(game).join(format!("{group}.json"));
            let layout = blam_tags::TagLayout::from_json(&path).map_err(|e| e.to_string())?;
            blam_tags::tag_files::tag_files_dx9::read_classic_tag_file(bytes, layout).map_err(|e| e.to_string())
        }
        None => TagFile::read_from_bytes(bytes).map_err(|e| e.to_string()),
    }
}

/// What a fill did, so a suite can check it did something.
#[derive(Debug, Default)]
pub struct FillStats {
    /// Block elements added.
    pub elements: usize,
    /// Leaf fields given a value, by type.
    pub set: BTreeMap<&'static str, usize>,
}

/// How far a fill goes. Elements per block shrink with depth, and a tag stops
/// growing once it holds `budget` elements, which keeps a scenario to a few
/// hundred kilobytes. The fill is depth first, so the budget runs out partway
/// through a large root; every block in the first two levels still gets one
/// element past the budget, so no top-level block is left empty for the
/// round trip and the mutation suite to pass over.
#[derive(Debug, Clone, Copy)]
pub struct FillPlan {
    pub per_block: [usize; 4],
    pub budget: usize,
}

impl Default for FillPlan {
    fn default() -> Self {
        Self { per_block: [2, 2, 1, 1], budget: 300 }
    }
}

struct Filler {
    plan: FillPlan,
    counter: u64,
    group: u32,
    stats: FillStats,
}

/// Fill `tag` according to `plan`.
pub fn fill(tag: &mut TagFile, plan: FillPlan) -> FillStats {
    let mut filler = Filler { plan, counter: 1, group: tag.header.group_tag, stats: FillStats::default() };
    let mut root = tag.root_mut();
    filler.fill_struct(&mut root, 0);
    filler.stats
}

impl Filler {
    fn next(&mut self) -> u64 {
        self.counter += 1;
        self.counter
    }

    fn fill_struct(&mut self, element: &mut TagStructMut<'_>, depth: usize) {
        element.for_each_field_mut(|mut field| self.fill_field(&mut field, depth));
    }

    fn fill_field(&mut self, field: &mut TagFieldMut<'_>, depth: usize) {
        match field.as_ref().field_type() {
            TagFieldType::Struct => {
                if let Some(mut child) = field.as_struct_mut() {
                    self.fill_struct(&mut child, depth);
                }
            }
            TagFieldType::Array => {
                if let Some(mut array) = field.as_array_mut() {
                    array.for_each_element_mut(|mut element| self.fill_struct(&mut element, depth));
                }
            }
            TagFieldType::Block => {
                let Some(mut block) = field.as_block_mut() else { return };
                let wanted = self.plan.per_block.get(depth).copied().unwrap_or(0);
                let max = block.definition().max_count() as usize;
                let room = self.plan.budget.saturating_sub(self.stats.elements);
                let reserved = usize::from(depth <= 1);
                let count = wanted.min(max).min(room.max(reserved));
                for _ in 0..count {
                    block.add_element();
                }
                self.stats.elements += count;
                block.for_each_element_mut(|mut element| self.fill_struct(&mut element, depth + 1));
            }
            TagFieldType::PageableResource => {
                if depth >= self.plan.per_block.len() || field.init_resource().is_err() {
                    return;
                }
                if let Some(mut payload) = field.as_resource_struct_mut() {
                    self.fill_struct(&mut payload, depth + 1);
                }
            }
            _ => self.fill_leaf(field),
        }
    }

    fn fill_leaf(&mut self, field: &mut TagFieldMut<'_>) {
        let ty = field.as_ref().field_type();
        // Opaque raw-only types have no value to set.
        let Some(current) = field.as_ref().value() else { return };
        let options = field.as_ref().definition().option_names().count() as u64;
        let n = self.next();
        let i = n as i64;
        let f = n as f32 * 0.25 + 0.125;
        let flags = |width: u32| -> u64 {
            // Alternate bits, inside the declared ones when there are any.
            let declared = if options == 0 { u64::from(width) } else { options.min(u64::from(width)) };
            let mask = if declared >= 64 { u64::MAX } else { (1u64 << declared) - 1 };
            // Bit 0 always, so a one-bit field is never left at the zero fill.
            ((0x5555_5555_5555_5555u64 >> (n % 2)) & mask) | 1
        };
        // Never option 0 when there is another, so the value differs from
        // the zero fill.
        let enumerated = if options > 1 { (1 + n % (options - 1)) as i64 } else { 0 };
        // Integers kept off zero at every width, for the same reason.
        let i8_value = (1 + n % 127) as i8;
        let i16_value = (1 + n % 32_767) as i16;
        let bounds = Bounds { lower: f, upper: f + 1.0 };
        use TagFieldData as D;
        let value = match current {
            D::String(_) => D::String(format!("s{n}")),
            D::LongString(_) => D::LongString(format!("long string {n}")),
            D::StringId(_) => D::StringId(StringIdData { string: format!("sid_{n}") }),
            D::OldStringId(_) => D::OldStringId(StringIdData { string: format!("old_sid_{n}") }),
            D::TagReference(_) => D::TagReference(TagReferenceData {
                group_tag_and_name: Some((self.group, format!("synthetic\\reference_{n}"))),
            }),
            D::Data(_) => D::Data((0..(1 + n % 7)).map(|b| (n + b) as u8).collect()),
            D::ApiInterop(old) => D::ApiInterop(ApiInteropData {
                raw: (0..old.raw.len()).map(|b| (n as usize + b) as u8).collect(),
                endian: old.endian,
            }),
            D::CharInteger(_) => D::CharInteger(i8_value),
            D::ShortInteger(_) => D::ShortInteger(i16_value),
            D::LongInteger(_) => D::LongInteger((i as i32).wrapping_mul(1001)),
            D::Int64Integer(_) => D::Int64Integer(i * 1_000_003),
            D::ByteInteger(_) => D::ByteInteger((1 + n % 255) as u8),
            D::WordInteger(_) => D::WordInteger((1 + n % 65_535) as u16),
            D::DwordInteger(_) => D::DwordInteger((n as u32).wrapping_mul(7919)),
            D::QwordInteger(_) => D::QwordInteger(n * 104_729),
            D::Tag(_) => D::Tag(u32::from_be_bytes(*b"syn0") + (n % 10) as u32),
            D::CharEnum { .. } => D::CharEnum { value: enumerated as i8, name: None },
            D::ShortEnum { .. } => D::ShortEnum { value: enumerated as i16, name: None },
            D::LongEnum { .. } => D::LongEnum { value: enumerated as i32, name: None },
            D::ByteFlags { .. } => D::ByteFlags { value: flags(8) as u8, names: Vec::new() },
            D::WordFlags { .. } => D::WordFlags { value: flags(16) as u16, names: Vec::new() },
            D::LongFlags { .. } => D::LongFlags { value: flags(32) as u32, names: Vec::new() },
            D::ByteBlockFlags(_) => D::ByteBlockFlags(flags(8) as u8),
            D::WordBlockFlags(_) => D::WordBlockFlags(flags(16) as u16),
            D::LongBlockFlags(_) => D::LongBlockFlags(flags(32) as u32),
            // NONE: valid whatever the target block holds (element 0 is not
            // there once the budget leaves a block empty), and not the zero
            // fill.
            D::CharBlockIndex(_) => D::CharBlockIndex(-1),
            D::CustomCharBlockIndex(_) => D::CustomCharBlockIndex(-1),
            D::ShortBlockIndex(_) => D::ShortBlockIndex(-1),
            D::CustomShortBlockIndex(_) => D::CustomShortBlockIndex(-1),
            D::LongBlockIndex(_) => D::LongBlockIndex(-1),
            D::CustomLongBlockIndex(_) => D::CustomLongBlockIndex(-1),
            D::Angle(_) => D::Angle(f),
            D::Real(_) => D::Real(f),
            D::RealSlider(_) => D::RealSlider(f),
            D::RealFraction(_) => D::RealFraction(1.0 / (1.0 + f)),
            D::Point2d(_) => D::Point2d(Point2d { x: i16_value, y: i16_value.wrapping_neg() }),
            D::Rectangle2d(_) => {
                D::Rectangle2d(Rectangle2d { top: 1, left: 2, bottom: i16_value, right: i16_value.wrapping_add(3) })
            }
            D::RealPoint2d(_) => D::RealPoint2d(RealPoint2d { x: f, y: -f }),
            D::RealPoint3d(_) => D::RealPoint3d(RealPoint3d { x: f, y: -f, z: f * 2.0 }),
            D::RealVector2d(_) => D::RealVector2d(RealVector2d { i: f, j: 0.5 }),
            D::RealVector3d(_) => D::RealVector3d(RealVector3d { i: 0.5, j: f, k: -0.5 }),
            D::RealQuaternion(_) => D::RealQuaternion(RealQuaternion { i: 0.5, j: -0.5, k: 0.5, w: 0.5 }),
            D::RealEulerAngles2d(_) => D::RealEulerAngles2d(RealEulerAngles2d { yaw: f, pitch: -f }),
            D::RealEulerAngles3d(_) => {
                D::RealEulerAngles3d(RealEulerAngles3d { yaw: f, pitch: -f, roll: f / 2.0 })
            }
            D::RealPlane2d(_) => D::RealPlane2d(RealPlane2d { i: 0.0, j: 1.0, d: f }),
            D::RealPlane3d(_) => D::RealPlane3d(RealPlane3d { i: 0.0, j: 0.0, k: 1.0, d: f }),
            D::RgbColor(_) => D::RgbColor(RgbColor((n as u32).wrapping_mul(0x010203) & 0x00FF_FFFF)),
            D::ArgbColor(_) => D::ArgbColor(ArgbColor((n as u32).wrapping_mul(0x01020304))),
            D::RealRgbColor(_) => D::RealRgbColor(RealRgbColor { red: 0.25, green: 0.5, blue: f }),
            D::RealArgbColor(_) => {
                D::RealArgbColor(RealArgbColor { alpha: 1.0, red: 0.25, green: 0.5, blue: f })
            }
            D::RealHsvColor(_) => D::RealHsvColor(RealHsvColor { hue: f, saturation: 0.5, value: 0.75 }),
            D::RealAhsvColor(_) => {
                D::RealAhsvColor(RealAhsvColor { alpha: 1.0, hue: f, saturation: 0.5, value: 0.75 })
            }
            D::ShortIntegerBounds(_) => D::ShortIntegerBounds(Bounds { lower: i16_value, upper: i16_value.wrapping_add(9) }),
            D::AngleBounds(_) => D::AngleBounds(bounds),
            D::RealBounds(_) => D::RealBounds(bounds),
            D::FractionBounds(_) => D::FractionBounds(Bounds { lower: 0.25, upper: 0.75 }),
            D::Custom(bytes) => {
                if bytes.is_empty() {
                    return;
                }
                D::Custom(bytes.iter().enumerate().map(|(b, _)| (n as usize + b) as u8).collect())
            }
        };
        match field.set(value) {
            Ok(()) => *self.stats.set.entry(ty.name()).or_default() += 1,
            Err(error) => panic!("set {} ({}): {error:?}", field.as_ref().name(), ty.name()),
        }
    }
}

/// Every value in `tag`, keyed by its position, for comparing two tags
/// field by field: `(path, Debug of the value)`.
pub fn dump(tag: &TagFile) -> Vec<(String, String)> {
    let mut out = Vec::new();
    walk(&tag.root(), "", &mut |path, seen| match seen {
        Seen::Len(len) => out.push((format!("{path}#len"), len.to_string())),
        Seen::Leaf(field) => out.push((path, format!("{:?}", field.value()))),
    });
    out
}

/// The first `real` field's value in `tag`, in the order [`dump`] lists
/// fields, read through the API rather than out of the `Debug` text.
pub fn first_real(tag: &TagFile) -> Option<f32> {
    let mut found = None;
    walk(&tag.root(), "", &mut |_, seen| {
        if found.is_none()
            && let Seen::Leaf(field) = seen
            && let Some(TagFieldData::Real(value)) = field.value()
        {
            found = Some(value);
        }
    });
    found
}

/// What [`walk`] reports at a path.
enum Seen<'a> {
    /// A block's element count.
    Len(usize),
    /// A leaf field.
    Leaf(TagField<'a>),
}

/// Visit every block length and leaf under `element`, depth first, with a
/// path naming each by position.
fn walk<'a>(element: &TagStruct<'a>, prefix: &str, visit: &mut dyn FnMut(String, Seen<'a>)) {
    for (ordinal, field) in element.fields().enumerate() {
        let path = format!("{prefix}/{ordinal}:{}", field.name());
        match field.field_type() {
            TagFieldType::Struct => {
                if let Some(child) = field.as_struct() {
                    walk(&child, &path, visit);
                }
            }
            TagFieldType::Array => {
                if let Some(array) = field.as_array() {
                    for (i, element) in array.iter().enumerate() {
                        walk(&element, &format!("{path}[{i}]"), visit);
                    }
                }
            }
            TagFieldType::Block => {
                if let Some(block) = field.as_block() {
                    visit(path.clone(), Seen::Len(block.len()));
                    for (i, element) in block.iter().enumerate() {
                        walk(&element, &format!("{path}[{i}]"), visit);
                    }
                }
            }
            TagFieldType::PageableResource => {
                if let Some(payload) = field.as_resource().and_then(|r| r.as_struct()) {
                    walk(&payload, &format!("{path}@"), visit);
                }
            }
            _ => visit(path, Seen::Leaf(field)),
        }
    }
}

/// Where a round trip of a filled tag went wrong, or `None` if it didn't.
///
/// Write, read back, write again: the two writes are byte-identical, and the
/// tag that was read holds the values that were written, field by field.
pub fn round_trip(game: &str, group: &str, tag: &TagFile) -> Option<String> {
    let first = match tag.write_to_bytes() {
        Ok(bytes) => bytes,
        Err(e) => return Some(format!("write: {e}")),
    };
    round_trip_bytes(game, group, tag, &first)
}

/// The second half of [`round_trip`], against given bytes: read `first`
/// back, write it again, and require the rewrite to equal `first` and the
/// tag read to hold `tag`'s values. Split out so a control can hand it
/// altered bytes and see it disagree.
pub fn round_trip_bytes(game: &str, group: &str, tag: &TagFile, first: &[u8]) -> Option<String> {
    let read = match read_back(game, group, first) {
        Ok(read) => read,
        Err(e) => return Some(format!("read back: {e}")),
    };
    let second = match read.write_to_bytes() {
        Ok(bytes) => bytes,
        Err(e) => return Some(format!("rewrite: {e}")),
    };
    if first != second.as_slice() {
        let at = first.iter().zip(&second).position(|(a, b)| a != b).unwrap_or(first.len().min(second.len()));
        return Some(format!("rewrite differs at byte {at} ({} vs {} bytes)", first.len(), second.len()));
    }
    let (before, after) = (dump(tag), dump(&read));
    if before != after {
        let at = before.iter().zip(&after).position(|(a, b)| a != b).unwrap_or(before.len().min(after.len()));
        let (a, b) = (before.get(at), after.get(at));
        return Some(format!("value differs: {a:?} became {b:?}"));
    }
    None
}

/// The bytes of a new tag of `group`, filled according to `plan`.
pub fn filled_bytes(game: &str, group: &str, plan: FillPlan) -> Vec<u8> {
    let mut tag = new_tag(game, group);
    fill(&mut tag, plan);
    tag.write_to_bytes().unwrap()
}
