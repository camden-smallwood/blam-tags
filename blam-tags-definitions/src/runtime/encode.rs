//! Writing a decoded value back into a tag of any game: the other half of a
//! port. Each field finds its place in the target struct by the target game's
//! names, as decoding does, and is written as that field's own type (a real
//! into an `angle`, an enum as the target game's value, a color in the target's
//! color form). Whatever has nowhere to go is reported, never dropped quietly.

use std::collections::HashMap;

use blam_tags_core::tag_files::tag_fields::{StringIdData, TagFieldData, TagFieldType, TagReferenceData};
use blam_tags_core::game::GameId;
use blam_tags_core::{TagFieldMut, TagStructMut};

use super::{EnumStorage, FlagStorage, Opaque, StringId, TagBlockIndex, TagData, TagEnum, TagFlags, TagOptionList, TagReference, fold, join_path};

/// What encoding needs, and what it couldn't place.
#[derive(Debug)]
pub struct EncodeContext {
    /// The game the target tag belongs to.
    pub game: GameId,
    pub report: EncodeReport,
}

impl EncodeContext {
    pub fn new(game: GameId) -> Self {
        EncodeContext { game, report: EncodeReport::default() }
    }
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct EncodeReport {
    /// A value the target game's layout has no field for.
    pub unplaced: Vec<String>,
    /// A value whose target field takes a type it can't be written as.
    pub refused: Vec<String>,
    /// An enum option or flag the target game doesn't have, as `path=name`.
    pub unknown_options: Vec<String>,
}

/// A target struct's fields by folded name (`name#n` for repeats), as the
/// ordinal `TagStructMut::field_at_mut` takes.
pub struct FieldSlots {
    slots: HashMap<String, usize>,
}

impl FieldSlots {
    pub fn new(s: &TagStructMut<'_>) -> Self {
        let mut slots = HashMap::new();
        let mut repeats: HashMap<String, u32> = HashMap::new();
        for (ordinal, field) in s.as_ref().fields().enumerate() {
            if field.field_type() == TagFieldType::Custom {
                continue;
            }
            let base = fold(field.name());
            let n = repeats.entry(base.clone()).or_insert(0);
            let key = if *n == 0 { base } else { format!("{base}#{n}") };
            *n += 1;
            slots.insert(key, ordinal);
        }
        FieldSlots { slots }
    }

    pub fn find(&self, names: &[&str]) -> Option<usize> {
        names.iter().find_map(|n| self.slots.get(*n).copied())
    }
}

/// A value written into one field.
pub trait TagEncode {
    fn encode(&self, field: TagFieldMut<'_>, member: u32, path: &str, cx: &mut EncodeContext);

    /// An inline struct the target doesn't have: its fields go into the
    /// enclosing struct, the inverse of decoding's versioning from nothing.
    /// `false` for every other type.
    fn encode_enclosing(&self, _s: &mut TagStructMut<'_>, _slots: &FieldSlots, _path: &str, _cx: &mut EncodeContext) -> bool {
        false
    }
}

/// A struct written into a tag struct: what `#[tag_definition]` implements.
pub trait TagStructEncode {
    fn encode_struct(&self, s: TagStructMut<'_>, path: &str, cx: &mut EncodeContext) {
        let mut s = s;
        let slots = FieldSlots::new(&s);
        self.encode_fields(&mut s, &slots, path, cx);
    }

    fn encode_fields(&self, s: &mut TagStructMut<'_>, slots: &FieldSlots, path: &str, cx: &mut EncodeContext);

    /// Write a tag's root struct.
    fn encode_root(&self, root: TagStructMut<'_>, game: GameId) -> EncodeReport {
        let mut cx = EncodeContext::new(game);
        self.encode_struct(root, "", &mut cx);
        cx.report
    }
}

/// Write one field the source has into the target struct.
#[allow(clippy::too_many_arguments)]
pub fn encode_field<T: TagEncode>(
    s: &mut TagStructMut<'_>,
    slots: &FieldSlots,
    names: &[&str],
    member: u32,
    value: &T,
    label: &str,
    path: &str,
    cx: &mut EncodeContext,
) {
    let path = join_path(path, label);
    if names == ["."] && value.encode_enclosing(s, slots, &path, cx) {
        return;
    }
    match slots.find(names).and_then(|o| s.field_at_mut(o)) {
        Some(field) => value.encode(field, member, &path, cx),
        None => {
            if !value.encode_enclosing(s, slots, &path, cx) {
                cx.report.unplaced.push(path);
            }
        }
    }
}

fn set(field: &mut TagFieldMut<'_>, data: Option<TagFieldData>, path: &str, cx: &mut EncodeContext) {
    let stored = field.as_ref().type_name().to_owned();
    match data {
        Some(d) => {
            if field.set(d).is_err() {
                cx.report.refused.push(format!("{path} ({stored})"));
            }
        }
        None => cx.report.refused.push(format!("{path} ({stored})")),
    }
}

impl<T: TagStructEncode> TagEncode for T {
    fn encode(&self, mut field: TagFieldMut<'_>, _member: u32, path: &str, cx: &mut EncodeContext) {
        if let Some(s) = field.as_struct_mut() {
            self.encode_struct(s, path, cx);
            return;
        }
        // A block where the source had one struct: a block of one.
        if let Some(mut block) = field.as_block_mut() {
            block.clear();
            let i = block.add_element();
            if let Some(e) = block.element_mut(i) {
                self.encode_struct(e, &format!("{path}[0]"), cx);
            }
            return;
        }
        cx.report.refused.push(path.to_owned());
    }

    fn encode_enclosing(&self, s: &mut TagStructMut<'_>, slots: &FieldSlots, path: &str, cx: &mut EncodeContext) -> bool {
        self.encode_fields(s, slots, path, cx);
        true
    }
}

impl<T: TagStructEncode> TagEncode for Vec<T> {
    fn encode(&self, mut field: TagFieldMut<'_>, _member: u32, path: &str, cx: &mut EncodeContext) {
        if let Some(mut block) = field.as_block_mut() {
            block.clear();
            for (i, item) in self.iter().enumerate() {
                let at = block.add_element();
                if let Some(e) = block.element_mut(at) {
                    item.encode_struct(e, &format!("{path}[{i}]"), cx);
                }
            }
            return;
        }
        if let Some(mut array) = field.as_array_mut() {
            let n = array.len();
            for (i, item) in self.iter().enumerate().take(n) {
                if let Some(e) = array.element_mut(i) {
                    item.encode_struct(e, &format!("{path}[{i}]"), cx);
                }
            }
            if self.len() > n {
                cx.report.unplaced.push(format!("{path}[{n}..{}]", self.len()));
            }
            return;
        }
        // One struct where the source had a block: its first element.
        if let Some(s) = field.as_struct_mut() {
            if let Some(first) = self.first() {
                first.encode_struct(s, path, cx);
            }
            if self.len() > 1 {
                cx.report.unplaced.push(format!("{path}[1..{}]", self.len()));
            }
            return;
        }
        cx.report.refused.push(path.to_owned());
    }
}

impl<T: TagEncode> TagEncode for Option<T> {
    fn encode(&self, field: TagFieldMut<'_>, member: u32, path: &str, cx: &mut EncodeContext) {
        if let Some(v) = self {
            v.encode(field, member, path, cx);
        }
    }

    fn encode_enclosing(&self, s: &mut TagStructMut<'_>, slots: &FieldSlots, path: &str, cx: &mut EncodeContext) -> bool {
        match self {
            Some(v) => v.encode_enclosing(s, slots, path, cx),
            // Nothing to place: not a loss.
            None => true,
        }
    }
}

/// An integer as the target field's own integer type.
fn integer_data(ty: TagFieldType, v: i64) -> Option<TagFieldData> {
    use TagFieldData as D;
    use TagFieldType as T;
    Some(match ty {
        T::CharInteger => D::CharInteger(v as i8),
        T::ShortInteger => D::ShortInteger(v as i16),
        T::LongInteger => D::LongInteger(v as i32),
        T::Int64Integer => D::Int64Integer(v),
        T::ByteInteger => D::ByteInteger(v as u8),
        T::WordInteger => D::WordInteger(v as u16),
        T::DwordInteger => D::DwordInteger(v as u32),
        T::QwordInteger => D::QwordInteger(v as u64),
        T::Tag => D::Tag(v as u32),
        T::CharBlockIndex => D::CharBlockIndex(v as i8),
        T::ShortBlockIndex => D::ShortBlockIndex(v as i16),
        T::LongBlockIndex => D::LongBlockIndex(v as i32),
        T::CustomCharBlockIndex => D::CustomCharBlockIndex(v as i8),
        T::CustomShortBlockIndex => D::CustomShortBlockIndex(v as i16),
        T::CustomLongBlockIndex => D::CustomLongBlockIndex(v as i32),
        T::ByteBlockFlags => D::ByteBlockFlags(v as u8),
        T::WordBlockFlags => D::WordBlockFlags(v as u16),
        T::LongBlockFlags => D::LongBlockFlags(v as u32),
        T::Real => D::Real(v as f32),
        T::Angle => D::Angle(v as f32),
        T::RealFraction => D::RealFraction(v as f32),
        T::RealSlider => D::RealSlider(v as f32),
        _ => return None,
    })
}

macro_rules! integer_encode {
    ($($t:ty),*) => {$(
        impl TagEncode for $t {
            fn encode(&self, mut field: TagFieldMut<'_>, _member: u32, path: &str, cx: &mut EncodeContext) {
                let ty = field.as_ref().field_type();
                set(&mut field, integer_data(ty, *self as i64), path, cx);
            }
        }
    )*};
}
integer_encode!(i8, i16, i32, i64, u8, u16, u32, u64);

impl TagEncode for f32 {
    fn encode(&self, mut field: TagFieldMut<'_>, _member: u32, path: &str, cx: &mut EncodeContext) {
        use TagFieldData as D;
        use TagFieldType as T;
        let v = *self;
        let data = match field.as_ref().field_type() {
            T::Real => Some(D::Real(v)),
            T::Angle => Some(D::Angle(v)),
            T::RealFraction => Some(D::RealFraction(v)),
            T::RealSlider => Some(D::RealSlider(v)),
            other => integer_data(other, v as i64),
        };
        set(&mut field, data, path, cx);
    }
}

fn string_data(ty: TagFieldType, text: &str) -> Option<TagFieldData> {
    use TagFieldData as D;
    use TagFieldType as T;
    Some(match ty {
        T::String => D::String(text.to_owned()),
        T::LongString => D::LongString(text.to_owned()),
        T::StringId => D::StringId(StringIdData { string: text.to_owned() }),
        T::OldStringId => D::OldStringId(StringIdData { string: text.to_owned() }),
        _ => return None,
    })
}

impl TagEncode for String {
    fn encode(&self, mut field: TagFieldMut<'_>, _member: u32, path: &str, cx: &mut EncodeContext) {
        let ty = field.as_ref().field_type();
        set(&mut field, string_data(ty, self), path, cx);
    }
}

impl TagEncode for StringId {
    fn encode(&self, mut field: TagFieldMut<'_>, _member: u32, path: &str, cx: &mut EncodeContext) {
        let ty = field.as_ref().field_type();
        set(&mut field, string_data(ty, &self.0), path, cx);
    }
}

impl TagEncode for TagReference {
    fn encode(&self, mut field: TagFieldMut<'_>, _member: u32, path: &str, cx: &mut EncodeContext) {
        let value = TagReferenceData { group_tag_and_name: self.group.map(|g| (g, self.path.clone())) };
        set(&mut field, Some(TagFieldData::TagReference(value)), path, cx);
    }
}

impl TagEncode for TagData {
    fn encode(&self, mut field: TagFieldMut<'_>, _member: u32, path: &str, cx: &mut EncodeContext) {
        // A block of one-byte elements (Halo 2's blob).
        if let Some(mut block) = field.as_block_mut() {
            block.clear();
            for (i, b) in self.0.iter().enumerate() {
                let at = block.add_element();
                let Some(mut e) = block.element_mut(at) else { continue };
                let Some(mut f) = e.field_at_mut(0) else { continue };
                let ty = f.as_ref().field_type();
                set(&mut f, integer_data(ty, *b as i8 as i64), &format!("{path}[{i}]"), cx);
            }
            return;
        }
        set(&mut field, Some(TagFieldData::Data(self.0.clone())), path, cx);
    }
}

impl TagEncode for Opaque {
    fn encode(&self, _: TagFieldMut<'_>, _member: u32, _: &str, _: &mut EncodeContext) {}
}

impl<T> TagEncode for TagBlockIndex<T> {
    fn encode(&self, mut field: TagFieldMut<'_>, _member: u32, path: &str, cx: &mut EncodeContext) {
        let ty = field.as_ref().field_type();
        let v = self.index.map(|i| i as i64).unwrap_or(-1);
        set(&mut field, integer_data(ty, v), path, cx);
    }
}

impl<E: TagOptionList, S: EnumStorage> TagEncode for TagEnum<E, S> {
    fn encode(&self, mut field: TagFieldMut<'_>, member: u32, path: &str, cx: &mut EncodeContext) {
        use TagFieldData as D;
        use TagFieldType as T;
        let Some(variant) = self.get() else { return };
        // The target game's value for the variant.
        let Some(value) = E::MEMBER_VALUES.get(member as usize).and_then(|values| values.iter().position(|v| *v == variant.index())) else {
            cx.report.unknown_options.push(format!("{path}={}", E::NAMES[variant.index() as usize]));
            return;
        };
        let v = value as i64;
        let data = match field.as_ref().field_type() {
            T::CharEnum => Some(D::CharEnum { value: v as i8, name: None }),
            T::ShortEnum => Some(D::ShortEnum { value: v as i16, name: None }),
            T::LongEnum => Some(D::LongEnum { value: v as i32, name: None }),
            other => integer_data(other, v),
        };
        set(&mut field, data, path, cx);
    }
}

impl<E: TagOptionList, S: FlagStorage> TagEncode for TagFlags<E, S> {
    fn encode(&self, mut field: TagFieldMut<'_>, member: u32, path: &str, cx: &mut EncodeContext) {
        use TagFieldData as D;
        use TagFieldType as T;
        let values = E::MEMBER_VALUES.get(member as usize).copied().unwrap_or(&[]);
        let mut bits: u64 = 0;
        for flag in self.iter() {
            match values.iter().position(|v| *v == flag.index()) {
                Some(bit) if bit < 64 => bits |= 1 << bit,
                _ => cx.report.unknown_options.push(format!("{path}={}", E::NAMES[flag.index() as usize])),
            }
        }
        let data = match field.as_ref().field_type() {
            T::ByteFlags => Some(D::ByteFlags { value: bits as u8, names: Vec::new() }),
            T::WordFlags => Some(D::WordFlags { value: bits as u16, names: Vec::new() }),
            T::LongFlags => Some(D::LongFlags { value: bits as u32, names: Vec::new() }),
            other => integer_data(other, bits as i64),
        };
        set(&mut field, data, path, cx);
    }
}

macro_rules! math_encode {
    ($($t:ty => $variant:ident),* $(,)?) => {$(
        impl TagEncode for $t {
            fn encode(&self, mut field: TagFieldMut<'_>, _member: u32, path: &str, cx: &mut EncodeContext) {
                set(&mut field, Some(TagFieldData::$variant(*self)), path, cx);
            }
        }
    )*};
}
use blam_tags_core::math;
math_encode!(
    math::Point2d => Point2d,
    math::Rectangle2d => Rectangle2d,
    math::RealPoint2d => RealPoint2d,
    math::RealPoint3d => RealPoint3d,
    math::RealVector2d => RealVector2d,
    math::RealVector3d => RealVector3d,
    math::RealQuaternion => RealQuaternion,
    math::RealEulerAngles2d => RealEulerAngles2d,
    math::RealEulerAngles3d => RealEulerAngles3d,
    math::RealPlane2d => RealPlane2d,
    math::RealPlane3d => RealPlane3d,
    math::RgbColor => RgbColor,
    math::ArgbColor => ArgbColor,
    math::RealRgbColor => RealRgbColor,
    math::RealArgbColor => RealArgbColor,
    math::RealHsvColor => RealHsvColor,
    math::RealAhsvColor => RealAhsvColor,
    math::ShortBounds => ShortIntegerBounds,
);

impl TagEncode for math::RealBounds {
    fn encode(&self, mut field: TagFieldMut<'_>, _member: u32, path: &str, cx: &mut EncodeContext) {
        use TagFieldData as D;
        use TagFieldType as T;
        let data = match field.as_ref().field_type() {
            T::RealBounds => Some(D::RealBounds(*self)),
            T::AngleBounds => Some(D::AngleBounds(*self)),
            T::FractionBounds => Some(D::FractionBounds(*self)),
            T::ShortIntegerBounds => Some(D::ShortIntegerBounds(math::ShortBounds { lower: self.lower as i16, upper: self.upper as i16 })),
            _ => None,
        };
        set(&mut field, data, path, cx);
    }
}

/// A decoded tag of some group, held without knowing its type
/// (`decode_group`): it can show itself and write itself into a tag.
pub trait TagGroupValue: std::any::Any + std::fmt::Debug + Send + Sync {
    fn encode_root(&self, root: TagStructMut<'_>, game: GameId) -> EncodeReport;
    fn as_any(&self) -> &dyn std::any::Any;
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any;
}

impl<T: TagStructEncode + std::fmt::Debug + Send + Sync + 'static> TagGroupValue for T {
    fn encode_root(&self, root: TagStructMut<'_>, game: GameId) -> EncodeReport {
        TagStructEncode::encode_root(self, root, game)
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}
