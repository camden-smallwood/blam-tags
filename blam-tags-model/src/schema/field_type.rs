//! Field types, as the definitions name them.

use serde::{Deserialize, Serialize};

macro_rules! field_types {
    ($($variant:ident = $name:literal),* $(,)?) => {
        /// A field's type.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
        pub enum FieldType {
            $($variant,)*
        }

        impl FieldType {
            /// From the definitions' spelling (`short_enum`).
            pub fn from_name(name: &str) -> Option<FieldType> {
                Some(match name {
                    $($name => FieldType::$variant,)*
                    _ => return None,
                })
            }

            pub fn name(self) -> &'static str {
                match self {
                    $(FieldType::$variant => $name,)*
                }
            }
        }
    };
}

field_types! {
    String = "string", LongString = "long_string", StringId = "string_id", OldStringId = "old_string_id",
    CharInteger = "char_integer", ShortInteger = "short_integer", LongInteger = "long_integer",
    Int64Integer = "int64_integer", ByteInteger = "byte_integer", WordInteger = "word_integer",
    DwordInteger = "dword_integer", QwordInteger = "qword_integer", Tag = "tag",
    Angle = "angle", Real = "real", RealSlider = "real_slider", RealFraction = "real_fraction",
    CharEnum = "char_enum", ShortEnum = "short_enum", LongEnum = "long_enum",
    ByteFlags = "byte_flags", WordFlags = "word_flags", LongFlags = "long_flags",
    ByteBlockFlags = "byte_block_flags", WordBlockFlags = "word_block_flags", LongBlockFlags = "long_block_flags",
    CharBlockIndex = "char_block_index", ShortBlockIndex = "short_block_index", LongBlockIndex = "long_block_index",
    CustomCharBlockIndex = "custom_char_block_index", CustomShortBlockIndex = "custom_short_block_index",
    CustomLongBlockIndex = "custom_long_block_index",
    Point2d = "point_2d", Rectangle2d = "rectangle_2d",
    RealPoint2d = "real_point_2d", RealPoint3d = "real_point_3d", RealVector2d = "real_vector_2d",
    RealVector3d = "real_vector_3d", RealQuaternion = "real_quaternion",
    RealEulerAngles2d = "real_euler_angles_2d", RealEulerAngles3d = "real_euler_angles_3d",
    RealPlane2d = "real_plane_2d", RealPlane3d = "real_plane_3d",
    RgbColor = "rgb_color", ArgbColor = "argb_color", RealRgbColor = "real_rgb_color",
    RealArgbColor = "real_argb_color", RealHsvColor = "real_hsv_color", RealAhsvColor = "real_ahsv_color",
    ShortBounds = "short_bounds", AngleBounds = "angle_bounds", RealBounds = "real_bounds",
    FractionBounds = "fraction_bounds",
    TagReference = "tag_reference", Block = "block", Struct = "struct", Array = "array", Data = "data",
    TagResource = "tag_resource", TagInterop = "tag_interop", VertexBuffer = "vertex_buffer",
    Pointer = "pointer", NonCacheRuntimeValue = "non_cache_runtime_value",
    Pad = "pad", UselessPad = "useless_pad", Skip = "skip",
    Explanation = "explanation", Custom = "custom", Terminator = "terminator",
}

impl FieldType {
    /// Fields that hold no data: tool skips them when binding (size 0).
    pub fn is_editor_only(self) -> bool {
        matches!(self, FieldType::Explanation | FieldType::Custom | FieldType::Terminator | FieldType::UselessPad)
    }

    /// Padding: holds bytes, no value.
    pub fn is_padding(self) -> bool {
        matches!(self, FieldType::Pad | FieldType::Skip)
    }

    pub fn is_enum(self) -> bool {
        matches!(self, FieldType::CharEnum | FieldType::ShortEnum | FieldType::LongEnum)
    }

    pub fn is_flags(self) -> bool {
        matches!(self, FieldType::ByteFlags | FieldType::WordFlags | FieldType::LongFlags)
    }

    pub fn is_block_flags(self) -> bool {
        matches!(self, FieldType::ByteBlockFlags | FieldType::WordBlockFlags | FieldType::LongBlockFlags)
    }

    pub fn is_block_index(self) -> bool {
        matches!(
            self,
            FieldType::CharBlockIndex
                | FieldType::ShortBlockIndex
                | FieldType::LongBlockIndex
                | FieldType::CustomCharBlockIndex
                | FieldType::CustomShortBlockIndex
                | FieldType::CustomLongBlockIndex
        )
    }

    pub fn is_integer(self) -> bool {
        matches!(
            self,
            FieldType::CharInteger
                | FieldType::ShortInteger
                | FieldType::LongInteger
                | FieldType::Int64Integer
                | FieldType::ByteInteger
                | FieldType::WordInteger
                | FieldType::DwordInteger
                | FieldType::QwordInteger
                | FieldType::Tag
        )
    }

    pub fn is_real(self) -> bool {
        matches!(self, FieldType::Angle | FieldType::Real | FieldType::RealSlider | FieldType::RealFraction)
    }

    pub fn is_string(self) -> bool {
        matches!(self, FieldType::String | FieldType::LongString | FieldType::StringId | FieldType::OldStringId)
    }

    pub fn is_color(self) -> bool {
        matches!(
            self,
            FieldType::RgbColor
                | FieldType::ArgbColor
                | FieldType::RealRgbColor
                | FieldType::RealArgbColor
                | FieldType::RealHsvColor
                | FieldType::RealAhsvColor
        )
    }

    /// Bytes a field of this type takes, for the types whose size doesn't
    /// depend on the definition or the game. Block, data and reference sizes
    /// are the classic and MCC on-disk sizes (the same in every MCC game's
    /// definitions: 12, 20 and 16).
    pub fn fixed_size(self) -> Option<u32> {
        use FieldType as F;
        Some(match self {
            // `useless_pad` keeps its byte count in the definitions but takes no
            // space: every declared struct size agrees only with it at 0.
            F::Explanation | F::Custom | F::Terminator | F::UselessPad => 0,
            F::CharInteger | F::ByteInteger | F::CharEnum | F::ByteFlags | F::ByteBlockFlags | F::CharBlockIndex
            | F::CustomCharBlockIndex => 1,
            F::ShortInteger | F::WordInteger | F::ShortEnum | F::WordFlags | F::WordBlockFlags
            | F::ShortBlockIndex | F::CustomShortBlockIndex => 2,
            F::LongInteger | F::DwordInteger | F::Tag | F::Angle | F::Real | F::RealSlider | F::RealFraction
            | F::LongEnum | F::LongFlags | F::LongBlockFlags | F::LongBlockIndex | F::CustomLongBlockIndex
            | F::StringId | F::OldStringId | F::Pointer | F::NonCacheRuntimeValue | F::Point2d | F::RgbColor
            | F::ArgbColor | F::ShortBounds => 4,
            F::Int64Integer | F::QwordInteger | F::RealPoint2d | F::RealVector2d | F::RealEulerAngles2d
            | F::AngleBounds | F::RealBounds | F::FractionBounds | F::Rectangle2d | F::TagResource => 8,
            F::RealPoint3d | F::RealVector3d | F::RealEulerAngles3d | F::RealPlane2d | F::RealRgbColor
            | F::RealHsvColor | F::Block | F::TagInterop => 12,
            F::RealQuaternion | F::RealPlane3d | F::RealArgbColor | F::RealAhsvColor | F::TagReference => 16,
            F::Data => 20,
            F::String | F::VertexBuffer => 32,
            F::LongString => 256,
            F::Struct | F::Array | F::Pad | F::Skip => return None,
        })
    }
}
