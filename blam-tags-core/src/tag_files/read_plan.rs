//! Where a reader finds its fields, worked out once per layout.
//!
//! The tools put a tag into the engine's own structs when they load it, with
//! instructions made once per layout, and nothing asks for a field by name
//! afterwards (`c_cached_tag_file_layout_reader`, Reach tool `0x140E0CD50`).
//! Here a reader lists what it wants of a struct ([`Reads`]), the layout keeps
//! where that is ([`ReadPlan`]), and reading a row or a whole block
//! ([`Column`]) looks no name up. Old names are found here too
//! ([`crate::TagFile::use_old_names`]).

use std::any::TypeId;
use std::collections::HashSet;
use std::iter::once;
use std::sync::{Arc, Mutex, OnceLock};

use crate::io::{Endian, slice};
use crate::tag_files::single_tag_file_layout::{locked, struct_fields, unversioned_struct};
use crate::tag_files::tag_data::{TagBlockData, TagBlockElements};
use crate::tag_files::tag_fields::{
    FieldNumber, TagFieldType, checked_string_list_offsets, find_option_index, flag_width,
};
use crate::tag_files::tag_group_layout::{TagFieldLayout, TagLayout};
use crate::tag_files::tag_groups::{TagBlock, TagField, TagStruct};

/// What one reader wants from one struct.
///
/// ```
/// use blam_tags_core::tag_files::read_plan::{Reads, Want};
///
/// struct VertexFields;
/// impl Reads for VertexFields {
///     const FIELDS: &'static [Want] = &[Want::new("point"), Want::new("first edge")];
/// }
/// ```
///
/// The position in `FIELDS` is the number the reader uses afterwards.
pub trait Reads: 'static {
    const FIELDS: &'static [Want];
}

/// One field that a reader wants.
#[derive(Clone, Copy, Debug)]
pub struct Want {
    /// Today's clean name; the plan also finds old names. A path `a/b` goes
    /// through inline structs.
    pub name: &'static str,
    /// Old names the reader knows itself, asked last. Only the generated types
    /// of `blam-tags-definitions` fill it.
    pub old: &'static [&'static str],
    /// For an enum or flags field: the options in the order of the reader's own
    /// numbers. Empty: take the stored number.
    pub options: &'static [&'static str],
}

impl Want {
    pub const fn new(name: &'static str) -> Self {
        Self { name, old: &[], options: &[] }
    }

    pub const fn options(name: &'static str, options: &'static [&'static str]) -> Self {
        Self { name, old: &[], options }
    }

    /// The names to look for, in order.
    fn names(&self) -> impl Iterator<Item = &'static str> {
        once(self.name).chain(self.old.iter().copied())
    }
}

/// Where a reader finds its fields in one struct of one layout. Made once per
/// layout, struct and reader, and kept on the layout.
#[derive(Debug)]
pub struct ReadPlan {
    reader: TypeId,
    wants: &'static [Want],
    /// The struct the plan is of: its layout's
    /// [`LayoutTables::id`](crate::tag_files::single_tag_file_layout::LayoutTables::id)
    /// and its index there.
    layout: u64,
    struct_index: usize,
    /// One for each of `wants`.
    places: Vec<Place>,
}

#[derive(Debug)]
enum Place {
    /// The struct has no such field.
    Missing,
    /// The path goes through a Halo 2 struct whose version each element says
    /// itself, so the field is looked for in the element.
    ByElement,
    At(FieldPlace),
}

#[derive(Debug)]
struct FieldPlace {
    /// The inline structs to go through, outermost first.
    steps: Vec<Step>,
    /// Index into [`TagLayout::fields`].
    field: usize,
    /// From the start of the element. `None` if a struct ahead of the field
    /// can be of another size in a tag.
    offset: Option<usize>,
    /// The reader's number for each stored option; see [`option_map`].
    options: Option<&'static [i16]>,
}

/// An inline struct on the way to a field.
#[derive(Debug)]
struct Step {
    /// Index into [`TagLayout::fields`].
    field: usize,
    /// The struct that is to be there.
    inner: usize,
}

impl ReadPlan {
    pub(crate) fn new(layout: &TagLayout, struct_index: usize, reader: TypeId, fields: &'static [Want]) -> Self {
        let place = |want: &Want| {
            let found = want
                .names()
                .map(|path| find_place(layout, struct_index, path))
                .find(|place| !matches!(place, Place::Missing));
            match found {
                Some(Place::At(place)) => {
                    let options = option_map(layout, &layout.fields[place.field], want.options);
                    Place::At(FieldPlace { options, ..place })
                }
                Some(place @ (Place::ByElement | Place::Missing)) => place,
                None => Place::Missing,
            }
        };
        Self {
            reader,
            wants: fields,
            layout: layout.tables.id(),
            struct_index,
            places: fields.iter().map(place).collect(),
        }
    }

    pub(crate) fn reader(&self) -> TypeId {
        self.reader
    }

    /// False: the layout has no such field and the reader's default applies (0
    /// or NONE as in Sapien's fixup, unless a load step says otherwise).
    pub fn has(&self, field: usize) -> bool {
        self.places.get(field).is_some_and(|place| !matches!(place, Place::Missing))
    }

    fn is_of(&self, layout: &TagLayout, struct_index: usize) -> bool {
        self.struct_index == struct_index && self.layout == layout.tables.id()
    }

    /// The same reader's plan of another struct: a Halo 2 row in another
    /// version, or a row of another tag.
    fn of_struct(&self, layout: &TagLayout, struct_index: usize) -> Arc<ReadPlan> {
        layout.plan(struct_index, self.reader, self.wants)
    }
}

/// The inline struct called `name` in a struct, as its field's index.
fn inline_struct(layout: &TagLayout, struct_index: usize, name: &str) -> Option<usize> {
    layout.find_enterable(struct_index, name).filter(|&field| layout.fields[field].field_type == TagFieldType::Struct)
}

/// Where `path` leads from a struct. Its option map is not filled in.
fn find_place(layout: &TagLayout, struct_index: usize, path: &str) -> Place {
    let Some((step, rest)) = path.split_once('/') else {
        return match layout.find_field(struct_index, path) {
            Some(field) => {
                let offset = fixed_offset(layout, struct_index, field);
                Place::At(FieldPlace { steps: Vec::new(), field, offset, options: None })
            }
            None => Place::Missing,
        };
    };
    let Some(field) = inline_struct(layout, struct_index, step) else {
        return Place::Missing;
    };
    let named = layout.fields[field].definition;
    let versions = layout.struct_version_table.get(named as usize).and_then(Option::as_deref);
    if layout.struct_is_tagged(named) {
        let mut all = once(&named).chain(versions.unwrap_or_default());
        let has_it = all.any(|&version| !matches!(find_place(layout, version as usize, rest), Place::Missing));
        return if has_it { Place::ByElement } else { Place::Missing };
    }
    let inner = unversioned_struct(layout, named);
    match find_place(layout, inner, rest) {
        Place::At(mut place) => {
            place.steps.insert(0, Step { field, inner });
            // A struct made here is of the newest version, one read from a
            // tag of the first.
            let ahead = fixed_offset(layout, struct_index, field).filter(|_| versions.is_none());
            place.offset = ahead.zip(place.offset).map(|(ahead, offset)| ahead + offset);
            Place::At(place)
        }
        place @ (Place::ByElement | Place::Missing) => place,
    }
}

/// Where a field is in every element of its struct. `None` if a struct ahead
/// of it can be of another size.
fn fixed_offset(layout: &TagLayout, struct_index: usize, field: usize) -> Option<usize> {
    let moves = layout.has_versioned_structs
        && struct_fields(layout, struct_index)
            .take_while(|&(index, _)| index < field)
            .any(|(_, ahead)| layout.field_can_change_size(ahead));
    (!moves).then(|| layout.fields[field].offset as usize)
}

/// The place in `wanted` of each option of a stored enum or flags field, -1
/// for one the reader does not ask for. An option is found by today's name as
/// by an old one (Reach 0x1409E1210). `None` for a field without options, or a
/// reader without a list: then the stored number is the reader's.
fn option_map(layout: &TagLayout, field: &TagFieldLayout, wanted: &[&str]) -> Option<&'static [i16]> {
    if wanted.is_empty() {
        return None;
    }
    let mut map = vec![-1; checked_string_list_offsets(layout, field)?.len()];
    for (number, name) in (0i16..).zip(wanted) {
        let stored = find_option_index(layout, field, name).and_then(|index| map.get_mut(index as usize));
        if let Some(stored) = stored.filter(|stored| **stored < 0) {
            *stored = number;
        }
    }
    Some(interned(map))
}

/// The one copy of an option map. A [`Column`] outlives the plan it was made
/// with, so it can't borrow the map from there. The maps are few, one for each
/// pair of an option list and a reader's own, and stay for as long as the
/// program runs.
fn interned(map: Vec<i16>) -> &'static [i16] {
    static MAPS: OnceLock<Mutex<HashSet<&'static [i16]>>> = OnceLock::new();
    let mut maps = locked(MAPS.get_or_init(Mutex::default));
    if let Some(&kept) = maps.get(map.as_slice()) {
        return kept;
    }
    let kept: &'static [i16] = Box::leak(map.into_boxed_slice());
    maps.insert(kept);
    kept
}

impl<'a> TagStruct<'a> {
    /// Where `R` finds its fields in this struct: worked out for the first
    /// element of the layout, and kept.
    pub fn plan<R: Reads>(&self) -> Arc<ReadPlan> {
        self.layout.plan(self.struct_data.struct_index as usize, TypeId::of::<R>(), R::FIELDS)
    }

    /// One field through a plan: no name lookup. `None`: missing.
    pub fn planned(&self, plan: &ReadPlan, field: usize) -> Option<TagField<'a>> {
        let struct_index = self.struct_data.struct_index as usize;
        if !plan.is_of(self.layout, struct_index) {
            return self.planned(&plan.of_struct(self.layout, struct_index), field);
        }
        let by_name = || plan.wants.get(field)?.names().find_map(|path| self.at_path(path));
        match plan.places.get(field)? {
            Place::Missing => None,
            Place::ByElement => by_name(),
            Place::At(place) => {
                let mut at = *self;
                for step in &place.steps {
                    at = at.field_by_index(step.field)?.as_struct()?;
                    if at.struct_data.struct_index as usize != step.inner {
                        return by_name();
                    }
                }
                at.field_by_index(place.field)
            }
        }
    }

    /// The field at `path` through inline structs, whatever version this
    /// element has them in.
    fn at_path(&self, path: &str) -> Option<TagField<'a>> {
        let mut at = *self;
        let mut rest = path;
        while let Some((step, after)) = rest.split_once('/') {
            let step = inline_struct(at.layout, at.struct_data.struct_index as usize, step)?;
            at = at.field_by_index(step)?.as_struct()?;
            rest = after;
        }
        at.field_by_index(at.layout.find_field(at.struct_data.struct_index as usize, rest)?)
    }
}

impl<'a> TagBlock<'a> {
    /// The plan of the block's element struct, also for an empty block.
    pub fn plan<R: Reads>(&self) -> Arc<ReadPlan> {
        self.layout.plan(self.row_struct(), TypeId::of::<R>(), R::FIELDS)
    }

    /// One field of all rows, as a stride over the raw bytes. `None`: missing
    /// field, or rows that do not all have the same shape (Halo 2 rows with
    /// versioned inline structs): then read row by row with
    /// [`TagStruct::planned`]. A block that a skim passed over
    /// ([`Self::is_read`]) has no column either.
    pub fn column(&self, plan: &ReadPlan, field: usize) -> Option<Column<'a>> {
        match self.block_data {
            Some(block) if !block.raw_data.is_read() => None,
            Some(block) => Column::over(self.layout, block, block.raw_data.as_slice(), plan, field),
            None => {
                let rows = Rows { bytes: &[], count: 0, stride: self.element_size(), endian: Endian::Le };
                Column::new(self.layout, self.row_struct(), rows, plan, field)
            }
        }
    }

    /// The struct of the block's rows, by the first one.
    fn row_struct(&self) -> usize {
        let first = self.block_data.and_then(|block| block.elements.first());
        first.map_or_else(|| self.declared_struct_index(), |row| row.struct_index) as usize
    }
}

/// A block's rows, one after the other.
#[derive(Clone, Copy)]
struct Rows<'a> {
    bytes: &'a [u8],
    count: usize,
    stride: usize,
    endian: Endian,
}

/// `field` of every row. Values are converted from the file's byte order.
/// Out-of-range rows give 0, as a missing field does.
#[derive(Clone, Copy)]
pub struct Column<'a> {
    rows: Rows<'a>,
    /// The field in a row, its first byte and how many it has.
    offset: usize,
    width: usize,
    field_type: TagFieldType,
    /// See [`option_map`].
    options: Option<&'static [i16]>,
}

impl<'a> Column<'a> {
    /// The column over `bytes`, which are the rows of `block`, read with it or
    /// later. `None` as [`TagBlock::column`] says.
    pub(in crate::tag_files) fn over(
        layout: &TagLayout,
        block: &TagBlockData,
        bytes: &'a [u8],
        plan: &ReadPlan,
        field: usize,
    ) -> Option<Self> {
        let struct_index = match block.elements.first() {
            Some(row) => row.struct_index,
            None => layout.block_layouts.get(block.block_index as usize)?.struct_index,
        };
        // Only Halo 2 has versions of a row's struct.
        let mixed = !layout.struct_version_table.is_empty()
            && match &block.elements {
                TagBlockElements::Tree(rows) => rows.iter().any(|row| row.struct_index != struct_index),
                TagBlockElements::Uniform { .. } => false,
            };
        if mixed {
            return None;
        }
        let rows =
            Rows { bytes, count: block.elements.len(), stride: block.element_size(layout), endian: block.endian };
        Self::new(layout, struct_index as usize, rows, plan, field)
    }

    fn new(layout: &TagLayout, struct_index: usize, rows: Rows<'a>, plan: &ReadPlan, field: usize) -> Option<Self> {
        if !plan.is_of(layout, struct_index) {
            return Self::new(layout, struct_index, rows, &plan.of_struct(layout, struct_index), field);
        }
        let Place::At(place) = plan.places.get(field)? else {
            return None;
        };
        let stored = layout.fields.get(place.field)?;
        if layout.field_can_change_size(stored) {
            return None;
        }
        let column = Self {
            rows,
            offset: place.offset?,
            width: stored_width(layout, stored),
            field_type: stored.field_type,
            options: place.options,
        };
        // An older row can end ahead of the field: then it is missing.
        (rows.count == 0 || column.offset + column.width <= rows.stride).then_some(column)
    }

    /// How many rows there are.
    pub fn len(&self) -> usize {
        self.rows.count
    }

    pub fn is_empty(&self) -> bool {
        self.rows.count == 0
    }

    /// A real, angle or fraction; an integer is converted.
    pub fn real(&self, row: usize) -> f32 {
        self.number(row).and_then(FieldNumber::as_real).unwrap_or(0.0)
    }

    /// The parts of a point, vector, plane, quaternion, color or bounds in the
    /// file's order; 0 for those the field does not have.
    pub fn reals<const N: usize>(&self, row: usize) -> [f32; N] {
        use TagFieldType as T;
        let bytes = self.bytes(row);
        let endian = self.rows.endian;
        match self.field_type {
            T::RealPoint2d
            | T::RealPoint3d
            | T::RealVector2d
            | T::RealVector3d
            | T::RealQuaternion
            | T::RealEulerAngles2d
            | T::RealEulerAngles3d
            | T::RealPlane2d
            | T::RealPlane3d
            | T::RealRgbColor
            | T::RealArgbColor
            | T::RealHsvColor
            | T::RealAhsvColor
            | T::RealMatrix3x3
            | T::RealBounds
            | T::AngleBounds
            | T::FractionBounds => std::array::from_fn(|part| slice::f32_at(bytes, part * 4, endian).unwrap_or(0.0)),
            T::ShortIntegerBounds | T::Point2d | T::Rectangle2d => {
                std::array::from_fn(|part| slice::i16_at(bytes, part * 2, endian).map_or(0.0, f32::from))
            }
            // Four bytes of which an rgb color leaves the first unused.
            T::RgbColor | T::ArgbColor => {
                let channels = slice::u32_at(bytes, 0, endian).unwrap_or(0).to_be_bytes();
                let first = usize::from(self.field_type == T::RgbColor);
                std::array::from_fn(|part| {
                    channels.get(first + part).map_or(0.0, |&channel| f32::from(channel) / 255.0)
                })
            }
            _ => std::array::from_fn(|part| if part == 0 { self.real(row) } else { 0.0 }),
        }
    }

    /// Any integer, a block index (NONE is -1), or an enum's number, which is
    /// the reader's own if it gave its options: 0 for an option it does not
    /// know.
    pub fn int(&self, row: usize) -> i64 {
        let Some(stored) = self.number(row).and_then(FieldNumber::as_integer) else {
            return 0;
        };
        let Some(options) = self.options else {
            return stored;
        };
        let known = |option: usize| options.get(option).and_then(|&number| u32::try_from(number).ok());
        match flag_width(self.field_type) {
            None => usize::try_from(stored).ok().and_then(known).map_or(0, i64::from),
            Some(width) => (0..width)
                .filter(|bit| stored >> bit & 1 != 0)
                .filter_map(|bit| known(bit as usize))
                .filter(|bit| *bit < i64::BITS)
                .fold(0, |bits, bit| bits | (1i64 << bit)),
        }
    }

    /// Flags, as the reader's own bits if it gave its options: a set flag it
    /// does not know is left out.
    pub fn bits(&self, row: usize) -> u64 {
        self.int(row) as u64
    }

    /// The field's own bytes, in the file's order. None for a row that is not
    /// there.
    pub fn bytes(&self, row: usize) -> &'a [u8] {
        if row >= self.rows.count {
            return &[];
        }
        let start = row * self.rows.stride + self.offset;
        self.rows.bytes.get(start..start + self.width).unwrap_or_default()
    }

    /// The number of a field that stores one, sorted as
    /// [`read_number`](crate::tag_files::tag_fields::read_number) does.
    fn number(&self, row: usize) -> Option<FieldNumber> {
        use FieldNumber as N;
        use TagFieldType as T;
        let bytes = self.bytes(row);
        let endian = self.rows.endian;
        let i8 = || Some(i64::from(slice::u8_at(bytes, 0).ok()? as i8));
        let u8 = || Some(i64::from(slice::u8_at(bytes, 0).ok()?));
        let i16 = || Some(i64::from(slice::i16_at(bytes, 0, endian).ok()?));
        let u16 = || Some(i64::from(slice::u16_at(bytes, 0, endian).ok()?));
        let i32 = || Some(i64::from(slice::i32_at(bytes, 0, endian).ok()?));
        let u32 = || Some(i64::from(slice::u32_at(bytes, 0, endian).ok()?));
        let u64 = || slice::u64_at(bytes, 0, endian).ok();
        let f32 = || slice::f32_at(bytes, 0, endian).ok();
        match self.field_type {
            T::Real | T::RealSlider | T::RealFraction => f32().map(N::Real),
            T::Angle => f32().map(N::Angle),
            T::CharInteger => i8().map(N::Integer),
            T::ShortInteger => i16().map(N::Integer),
            T::LongInteger => i32().map(N::Integer),
            T::ByteInteger => u8().map(N::Integer),
            T::WordInteger => u16().map(N::Integer),
            T::DwordInteger => u32().map(N::Integer),
            T::Int64Integer => u64().map(|value| N::Wide(i128::from(value as i64))),
            T::QwordInteger => u64().map(|value| N::Wide(i128::from(value))),
            T::CharBlockIndex | T::CustomCharBlockIndex => i8().map(N::BlockIndex),
            T::ShortBlockIndex | T::CustomShortBlockIndex => i16().map(N::BlockIndex),
            T::LongBlockIndex | T::CustomLongBlockIndex => i32().map(N::BlockIndex),
            T::CharEnum => i8().map(N::Options),
            T::ShortEnum => i16().map(N::Options),
            T::LongEnum => i32().map(N::Options),
            T::ByteFlags | T::ByteBlockFlags => u8().map(N::Options),
            T::WordFlags | T::WordBlockFlags => u16().map(N::Options),
            T::LongFlags | T::LongBlockFlags => u32().map(N::Options),
            _ => None,
        }
    }
}

/// The bytes a field takes in its struct.
fn stored_width(layout: &TagLayout, field: &TagFieldLayout) -> usize {
    let size_of = |struct_index: u32| layout.struct_layouts.get(struct_index as usize).map_or(0, |held| held.size);
    match field.field_type {
        TagFieldType::Struct => size_of(field.definition),
        TagFieldType::Array => layout
            .array_layouts
            .get(field.definition as usize)
            .map_or(0, |array| array.count as usize * size_of(array.struct_index)),
        other => other.inline_width().unwrap_or_else(|| field.byte_width(layout)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{TagFieldData, TagFile};

    struct TriggerFields;

    impl Reads for TriggerFields {
        const FIELDS: &'static [Want] = &[
            Want::new("behavior"),
            Want::options("behavior", &["charge", "spew"]),
            Want::new("primary barrel"),
            Want::new("lock-on grace time"),
            Want::new("autofire/autofire throw"),
            Want { old: &["lock-on hold time"], ..Want::new("no such field") },
            Want::options("flags", &["not in the tag", "autofire single action only"]),
            Want::new("no such field"),
        ];
    }

    /// A column gives each row's value as the field itself does, through an
    /// inline struct as well, and an option by the reader's number.
    #[test]
    fn a_column_reads_what_the_fields_hold() {
        let mut tag = TagFile::new(crate::test_kits::definition("halo3_mcc/weapon.json")).expect("a new weapon");
        let mut root = tag.root_mut();
        let mut field = root.field_path_mut("new triggers").expect("the triggers");
        let mut triggers = field.as_block_mut().expect("a block");
        // spew, charge, sword-charge
        for (row, behavior) in [0i16, 3, 7].into_iter().enumerate() {
            triggers.add_element();
            let mut trigger = triggers.element_mut(row).expect("the element just added");
            let at = row as f32;
            for (path, value) in [
                ("behavior", TagFieldData::ShortEnum { value: behavior, name: None }),
                ("primary barrel", TagFieldData::ShortBlockIndex(row as i16 - 1)),
                ("lock-on grace time", TagFieldData::Real(at + 0.5)),
                ("autofire/autofire throw", TagFieldData::Real(at + 0.25)),
                ("lock-on hold time", TagFieldData::Real(at + 0.75)),
                ("flags", TagFieldData::LongFlags { value: u32::from(row == 1), names: Vec::new() }),
            ] {
                trigger.field_path_mut(path).expect(path).set(value).expect(path);
            }
        }

        let triggers = tag.root().field("new triggers").and_then(|field| field.as_block()).expect("the triggers");
        let plan = triggers.plan::<TriggerFields>();
        assert!(Arc::ptr_eq(&plan, &triggers.element(2).expect("the last row").plan::<TriggerFields>()));
        assert!((0..7).all(|field| plan.has(field)) && !plan.has(7) && !plan.has(8));

        let column = |field: usize| triggers.column(&plan, field).expect("the field is there");
        let ints = |field: usize| (0..4).map(|row| column(field).int(row)).collect::<Vec<_>>();
        assert_eq!(ints(0), [0, 3, 7, 0], "a row that is not there gives 0");
        assert_eq!(ints(1), [1, 0, 0, 0], "the reader's numbers, 0 for an option it does not name");
        assert_eq!(ints(2), [-1, 0, 1, 0]);
        assert_eq!((0..3).map(|row| column(6).bits(row)).collect::<Vec<_>>(), [0, 0b10, 0]);
        assert!(triggers.column(&plan, 7).is_none());
        for (row, trigger) in triggers.iter().enumerate() {
            for field in [3, 4, 5] {
                let value = trigger.planned(&plan, field).and_then(|field| field.value());
                assert_eq!(value, Some(TagFieldData::Real(column(field).real(row))), "row {row}, field {field}");
            }
            assert_eq!(column(4).real(row), row as f32 + 0.25);
        }
        assert_eq!(column(3).bytes(1), 1.5f32.to_le_bytes());
    }

    /// The plan of a block without rows is that of the struct it would hold,
    /// and its columns are empty rather than missing.
    #[test]
    fn an_empty_block_has_a_plan_and_empty_columns() {
        let tag = TagFile::new(crate::test_kits::definition("halo3_mcc/weapon.json")).expect("a new weapon");
        let triggers = tag.root().field("new triggers").and_then(|field| field.as_block()).expect("the triggers");
        let plan = triggers.plan::<TriggerFields>();
        assert!(plan.has(4) && !plan.has(7));
        assert!(triggers.column(&plan, 4).is_some_and(|column| column.is_empty()));
        assert!(triggers.column(&plan, 7).is_none());
    }
}
