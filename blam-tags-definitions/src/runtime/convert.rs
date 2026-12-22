//! Reading a field's value as a Rust type, with tool's conversions between
//! types of one base (`tag_field_fixup.cpp`): any integer or real to any other,
//! an integer to a block index and back, any color to any color, short bounds
//! to real bounds. [`fits`] says which types the game converts at all.

use std::sync::Arc;

use blam_tags_core::{TagField, TagFieldDefinition};
use blam_tags_core::tag_files::old_names::{FieldOfToday, field_fit};
use blam_tags_core::tag_files::tag_fields::{TagFieldData, TagFieldType};
use blam_tags_core::math;

use super::{DecodeContext, Path, TagDecode, absent, mismatched};

/// The type a definitions JSON names (`real_point_3d`).
pub(super) fn field_type(json: &str) -> TagFieldType {
    match json {
        "short_bounds" => TagFieldType::ShortIntegerBounds,
        "tag_resource" => TagFieldType::PageableResource,
        "tag_interop" => TagFieldType::ApiInterop,
        "non_cache_runtime_value" => TagFieldType::NonCacheRuntimeValue,
        same => TagFieldType::from_name(&same.replace('_', " ")),
    }
}

/// Whether the game turns a value stored in `file` into `today`, the type its
/// definitions give the field now ([`field_fit`], Reach `0x1409E0AC0`): a value
/// that doesn't fit is zero. Options and block indices are matched by the
/// decoder, by name and by type, and a container by its own fields.
pub(super) fn fits(file: &TagFieldDefinition<'_>, today: &str) -> bool {
    let (stored, today) = (file.field_type(), field_type(today));
    if stored == today || is_container(stored) || is_container(today) || same_class(stored, today) {
        return true;
    }
    field_fit(file, &FieldOfToday { field_type: today, options: Arc::from(Vec::new()), target: None }).is_some()
}

/// Everything that is not one plain value.
fn is_container(ty: TagFieldType) -> bool {
    use TagFieldType as T;
    matches!(
        ty,
        T::Struct
            | T::Block
            | T::Array
            | T::PageableResource
            | T::ApiInterop
            | T::VertexBuffer
            | T::Pointer
            | T::RealMatrix3x3
            | T::NonCacheRuntimeValue
            | T::Custom
            | T::Unknown
    )
}

/// Two enums, flags, block indices or block flags of any width.
fn same_class(a: TagFieldType, b: TagFieldType) -> bool {
    use TagFieldType as T;
    let class = |ty: TagFieldType| match ty {
        T::CharEnum | T::ShortEnum | T::LongEnum => Some(0),
        T::ByteFlags | T::WordFlags | T::LongFlags => Some(1),
        T::CharBlockIndex | T::ShortBlockIndex | T::LongBlockIndex | T::CustomCharBlockIndex | T::CustomShortBlockIndex | T::CustomLongBlockIndex => Some(2),
        T::ByteBlockFlags | T::WordBlockFlags | T::LongBlockFlags => Some(3),
        _ => None,
    };
    class(a).is_some() && class(a) == class(b)
}

/// Any integer-like value, widened, so a field one game stores narrower than
/// another still decodes.
pub(crate) fn integer(data: &TagFieldData) -> Option<i64> {
    use TagFieldData as D;
    Some(match *data {
        D::CharInteger(v) | D::CharBlockIndex(v) | D::CustomCharBlockIndex(v) => v as i64,
        D::ShortInteger(v) | D::ShortBlockIndex(v) | D::CustomShortBlockIndex(v) => v as i64,
        D::LongInteger(v) | D::LongBlockIndex(v) | D::CustomLongBlockIndex(v) => v as i64,
        D::Int64Integer(v) => v,
        D::ByteInteger(v) => v as i64,
        D::WordInteger(v) => v as i64,
        D::DwordInteger(v) => v as i64,
        D::QwordInteger(v) => v as i64,
        D::Tag(v) => v as i64,
        D::CharEnum { value, .. } => value as i64,
        D::ShortEnum { value, .. } => value as i64,
        D::LongEnum { value, .. } => value as i64,
        D::ByteFlags { value, .. } => value as i64,
        D::WordFlags { value, .. } => value as i64,
        D::LongFlags { value, .. } => value as i64,
        D::ByteBlockFlags(v) => v as i64,
        D::WordBlockFlags(v) => v as i64,
        D::LongBlockFlags(v) => v as i64,
        // Tool converts between integers and reals (`tag_field_fixup.cpp`,
        // numeric), losing precision. An angle converts into nothing.
        D::Real(v) | D::RealFraction(v) | D::RealSlider(v) => v as i64,
        _ => return None,
    })
}

macro_rules! integer_decode {
    ($($t:ty),*) => {$(
        impl TagDecode for $t {
            fn decode(field: TagField<'_>, _member: u32, path: &Path<'_>, cx: &mut DecodeContext) -> Self {
                match field.value() {
                    Some(v) => match integer(&v) {
                        Some(v) => v as $t,
                        None => mismatched(&field, path, cx),
                    },
                    None => absent(&field, path, cx),
                }
            }
        }
    )*};
}
integer_decode!(i8, i16, i32, i64, u8, u16, u32, u64);

impl TagDecode for f32 {
    fn decode(field: TagField<'_>, _member: u32, path: &Path<'_>, cx: &mut DecodeContext) -> Self {
        use TagFieldData as D;
        match field.value() {
            Some(D::Real(v) | D::Angle(v) | D::RealFraction(v) | D::RealSlider(v)) => v,
            Some(other) => match integer(&other) {
                Some(v) => v as f32,
                None => mismatched(&field, path, cx),
            },
            None => absent(&field, path, cx),
        }
    }
}

impl TagDecode for String {
    fn decode(field: TagField<'_>, _member: u32, path: &Path<'_>, cx: &mut DecodeContext) -> Self {
        use TagFieldData as D;
        match field.value() {
            Some(D::String(s) | D::LongString(s)) => s,
            Some(D::StringId(s) | D::OldStringId(s)) => s.string,
            Some(_) => mismatched(&field, path, cx),
            None => absent(&field, path, cx),
        }
    }
}

macro_rules! math_decode {
    ($($t:ty => $($variant:ident)|+),* $(,)?) => {$(
        impl TagDecode for $t {
            fn decode(field: TagField<'_>, _member: u32, path: &Path<'_>, cx: &mut DecodeContext) -> Self {
                match field.value() {
                    $(Some(TagFieldData::$variant(v)) => v,)+
                    Some(other) => match convert(&other) {
                        Some(v) => v,
                        None => mismatched(&field, path, cx),
                    },
                    None => absent(&field, path, cx),
                }
            }
        }
    )*};
}
/// Tool's conversions between same-base types: any color to any color, short
/// bounds to real bounds.
trait Convert: Sized {
    fn from_data(data: &TagFieldData) -> Option<Self>;
}

fn convert<T: Convert>(data: &TagFieldData) -> Option<T> {
    T::from_data(data)
}

/// A color as real ARGB, whatever its stored form.
fn color(data: &TagFieldData) -> Option<math::RealArgbColor> {
    use TagFieldData as D;
    let unpack = |v: u32| math::RealArgbColor {
        alpha: ((v >> 24) & 0xFF) as f32 / 255.0,
        red: ((v >> 16) & 0xFF) as f32 / 255.0,
        green: ((v >> 8) & 0xFF) as f32 / 255.0,
        blue: (v & 0xFF) as f32 / 255.0,
    };
    Some(match data {
        D::RealArgbColor(c) => *c,
        D::RealRgbColor(c) => math::RealArgbColor { alpha: 1.0, red: c.red, green: c.green, blue: c.blue },
        D::ArgbColor(c) => unpack(c.0),
        D::RgbColor(c) => math::RealArgbColor { alpha: 1.0, ..unpack(c.0) },
        _ => return None,
    })
}

fn pack(c: &math::RealArgbColor, alpha: bool) -> u32 {
    let b = |x: f32| (x.clamp(0.0, 1.0) * 255.0).round() as u32;
    (if alpha { b(c.alpha) << 24 } else { 0 }) | (b(c.red) << 16) | (b(c.green) << 8) | b(c.blue)
}

impl Convert for math::RealArgbColor {
    fn from_data(data: &TagFieldData) -> Option<Self> {
        color(data)
    }
}
impl Convert for math::RealRgbColor {
    fn from_data(data: &TagFieldData) -> Option<Self> {
        color(data).map(|c| math::RealRgbColor { red: c.red, green: c.green, blue: c.blue })
    }
}
impl Convert for math::ArgbColor {
    fn from_data(data: &TagFieldData) -> Option<Self> {
        color(data).map(|c| math::ArgbColor(pack(&c, true)))
    }
}
impl Convert for math::RgbColor {
    fn from_data(data: &TagFieldData) -> Option<Self> {
        color(data).map(|c| math::RgbColor(pack(&c, false)))
    }
}
impl Convert for math::RealBounds {
    fn from_data(data: &TagFieldData) -> Option<Self> {
        match data {
            TagFieldData::ShortIntegerBounds(b) => Some(math::RealBounds { lower: b.lower as f32, upper: b.upper as f32 }),
            _ => None,
        }
    }
}
impl Convert for math::ShortBounds {
    fn from_data(data: &TagFieldData) -> Option<Self> {
        match data {
            TagFieldData::RealBounds(b) | TagFieldData::AngleBounds(b) | TagFieldData::FractionBounds(b) => {
                Some(math::ShortBounds { lower: b.lower as i16, upper: b.upper as i16 })
            }
            _ => None,
        }
    }
}
macro_rules! no_convert {
    ($($t:ty),*) => {$(
        impl Convert for $t {
            fn from_data(_: &TagFieldData) -> Option<Self> { None }
        }
    )*};
}
no_convert!(
    math::Point2d, math::Rectangle2d, math::RealPoint2d, math::RealPoint3d, math::RealVector2d, math::RealVector3d,
    math::RealQuaternion, math::RealEulerAngles2d, math::RealEulerAngles3d, math::RealPlane2d, math::RealPlane3d,
    math::RealHsvColor, math::RealAhsvColor
);

math_decode!(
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
    math::RealBounds => RealBounds | AngleBounds | FractionBounds,
);
