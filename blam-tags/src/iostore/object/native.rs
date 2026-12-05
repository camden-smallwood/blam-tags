//! Fixed-size native structs, as values rather than bytes.
//!
//! `FVector`, `FGuid`, `FQuat` and their kin serialize as a fixed run of bytes
//! with no property header, so the reader kept them as
//! `PropValue::Native(Vec<u8>)` and decoded them on demand — `MeshTransform`
//! pulls three of them apart by hand. They round-trip perfectly that way, which
//! is exactly why every byte-oriented gate was blind to the fact that nothing
//! had *understood* them: 41.9 MB of the corpus.
//!
//! The sizes were already known ([`native_struct_size`]);
//! what was missing is the field layout behind each one. Note that size does not
//! determine layout — `FVector2D` (2 × f64), `FLinearColor` (4 × f32) and
//! `FGuid` (4 × u32) are all sixteen bytes and all different.
//!
//! There is no escape hatch. Every name [`native_struct_size`] knows has a typed
//! variant here, and a name it does not know never reaches [`NativeStruct::decode`]
//! — so an unmatched name is a *bug*, not a struct awaiting attention, and is
//! reported as one. This used to be an `Opaque { bytes }` arm; it was unreachable
//! once the last size was typed, and keeping it would only have made the next
//! addition easy to leave half-done.

use anyhow::{bail, Result};

use super::structs::native_struct_size;
use crate::io::Endian;
use crate::io::slice::{Cursor, OutOfBounds};

/// One decoded fixed-size native struct.
///
/// Variants are named for the *layout*, not for every type that uses it —
/// `FVector` and `FRotator` are both three doubles, and which one a value is
/// comes from the property's declared type, which the writer always has.
#[derive(Debug, Clone, PartialEq)]
pub enum NativeStruct {
    /// `FVector`, `FRotator` — UE5 large-world coordinates, so f64.
    Vec3d([f64; 3]),
    /// `FVector4`, `FQuat`, `FSphere` (center + radius), `FPlane` (normal + W).
    Vec4d([f64; 4]),
    /// `FVector2D`.
    Vec2d([f64; 2]),
    /// `FVector3f`, `FRotator3f`.
    Vec3f([f32; 3]),
    /// `FVector2f`, `FDeprecateSlateVector2D`, `FSimpleCurveKey` (time, value).
    Vec2f([f32; 2]),
    /// `FTwoVectors` — two `FVector`s.
    TwoVec3d([f64; 6]),
    /// A struct whose `WithSerializer` serializer writes nothing outside the
    /// transaction buffer, so it occupies zero bytes on disk:
    /// `FKeyHandleMap`, `FKeyHandleLookupTable`. Not an absence of information —
    /// the property is *present*, and its content is reconstructed at load.
    EmptySerializer,
    /// `FMatrix` — 4 × 4 doubles.
    Mat4d(Box<[f64; 16]>),
    /// `FMatrix44f`.
    Mat4f([f32; 16]),
    /// `FIntVector`, `FIntVector2`/`FInt32Point`, `FIntVector4`, and the 64-bit
    /// and unsigned variants — kept as i64 so every width round-trips.
    Ints(Vec<i64>),
    /// `FGuid` — four uint32s, in the order the file stores them.
    Guid([u32; 4]),
    /// `FColor` — B, G, R, A.
    Color([u8; 4]),
    /// `FLinearColor` — R, G, B, A as floats.
    LinearColor([f32; 4]),
    /// `FBox` — min, max, and an `IsValid` byte.
    Box3d { min: [f64; 3], max: [f64; 3], is_valid: u8 },
    /// `FRichCurveKey` — three `uint8` enums then six floats.
    RichCurveKey { interp_mode: u8, tangent_mode: u8, tangent_weight_mode: u8, values: [f32; 6] },
    /// `FFontCharacter` — four int32s, a `uint8 TextureIndex`, an int32, and
    /// deliberately unpadded.
    FontCharacter { start_u: i32, start_v: i32, size_u: i32, size_v: i32, texture_index: u8, vertical_offset: i32 },
    /// `FNavAgentSelector` — a packed `uint32` bitfield, not the sixteen bools
    /// the `.usmap` advertises.
    PackedBits(u32),
    /// `FFrameNumber` and the MovieScene identifiers — a single int32.
    I32(i32),
    /// `FDateTime`, `FTimespan` — ticks.
    I64(i64),
    /// `TRange<FFrameNumber>` — each bound is a `TEnumAsByte` plus an int32, so
    /// five bytes per bound and ten in total, *not* the padded sixteen.
    FrameRange { lower_kind: u8, lower: i32, upper_kind: u8, upper: i32 },
    /// `FMovieSceneEvaluationKey` — sequence id, track identifier, section index.
    EvaluationKey([u32; 3]),
    /// `FPerPlatform*` — a four-byte `FArchive` bool then the default value. The
    /// override map is editor-only and absent when cooked. `FPerQualityLevel*`
    /// is not this shape: its override map is always written, so it is
    /// [`HandWritten::PerQualityLevel`](super::hand_written::HandWritten::PerQualityLevel).
    PerPlatform { cooked: bool, value: PerPlatformValue },
}

/// The `Default` of an `FPerPlatform*`.
#[derive(Debug, Clone, PartialEq)]
pub enum PerPlatformValue {
    Int(i32),
    Float(f32),
    /// Itself a four-byte `FArchive` bool.
    Bool(bool),
    /// `FFrameRate` — numerator and denominator.
    FrameRate(i32, i32),
}

impl PerPlatformValue {
    /// See [`NativeStruct::semantic_eq`].
    pub fn semantic_eq(&self, other: &PerPlatformValue) -> bool {
        match (self, other) {
            (PerPlatformValue::Float(a), PerPlatformValue::Float(b)) => a.to_bits() == b.to_bits(),
            (a, b) => a == b,
        }
    }
}

/// The next `N` doubles.
fn f64s<const N: usize>(r: &mut Cursor<'_>) -> Result<[f64; N], OutOfBounds> {
    let mut out = [0.0; N];
    for value in &mut out {
        *value = r.f64()?;
    }
    Ok(out)
}
/// The next `N` floats.
fn f32s<const N: usize>(r: &mut Cursor<'_>) -> Result<[f32; N], OutOfBounds> {
    let mut out = [0.0; N];
    for value in &mut out {
        *value = r.f32()?;
    }
    Ok(out)
}
/// The next `N` `u32`s.
fn u32s<const N: usize>(r: &mut Cursor<'_>) -> Result<[u32; N], OutOfBounds> {
    let mut out = [0; N];
    for value in &mut out {
        *value = r.u32()?;
    }
    Ok(out)
}

fn f64_bits_eq(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}
fn f32_bits_eq(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

impl NativeStruct {
    /// Equality for the round-trip contract, comparing floats by their **bits**.
    ///
    /// Derived equality is wrong here in both directions, and one of them is
    /// dangerous: `-0.0 == 0.0` would report a value unchanged when its bytes
    /// genuinely differ — a false pass in the gate — while `NaN != NaN` would be
    /// a false failure. Bits get both right.
    pub fn semantic_eq(&self, other: &NativeStruct) -> bool {
        use NativeStruct::*;
        match (self, other) {
            (Vec3d(a), Vec3d(b)) => f64_bits_eq(a, b),
            (Vec4d(a), Vec4d(b)) => f64_bits_eq(a, b),
            (Vec2d(a), Vec2d(b)) => f64_bits_eq(a, b),
            (TwoVec3d(a), TwoVec3d(b)) => f64_bits_eq(a, b),
            (Mat4d(a), Mat4d(b)) => f64_bits_eq(a.as_slice(), b.as_slice()),
            (Vec3f(a), Vec3f(b)) => f32_bits_eq(a, b),
            (Vec2f(a), Vec2f(b)) => f32_bits_eq(a, b),
            (Mat4f(a), Mat4f(b)) => f32_bits_eq(a, b),
            (LinearColor(a), LinearColor(b)) => f32_bits_eq(a, b),
            (RichCurveKey { interp_mode: ai, tangent_mode: at, tangent_weight_mode: aw, values: av },
             RichCurveKey { interp_mode: bi, tangent_mode: bt, tangent_weight_mode: bw, values: bv }) => {
                ai == bi && at == bt && aw == bw && f32_bits_eq(av, bv)
            }
            (Box3d { min: amin, max: amax, is_valid: av },
             Box3d { min: bmin, max: bmax, is_valid: bv }) => {
                f64_bits_eq(amin, bmin) && f64_bits_eq(amax, bmax) && av == bv
            }
            (PerPlatform { cooked: ac, value: avv }, PerPlatform { cooked: bc, value: bvv }) => {
                ac == bc && avv.semantic_eq(bvv)
            }
            // Everything else is integral or bytes, where derived equality is
            // already bit equality.
            (a, b) => a == b,
        }
    }

    /// Bytes that are still *untyped* inside this value. Always zero now that
    /// every arm is modeled — the `Opaque { bytes }` arm this counted was
    /// removed as unreachable (see the module docs). Kept because it is what
    /// the decode-coverage sweep reports.
    pub fn untyped_bytes(&self) -> usize {
        0
    }

    /// Decode the bytes of a fixed-size native struct named `name`.
    pub fn decode(name: &str, b: &[u8]) -> Result<Self> {
        let want = native_struct_size(name)
            .ok_or_else(|| anyhow::anyhow!("{name} is not a fixed-size native struct"))?;
        if b.len() != want {
            bail!("{name} is {want} bytes but {} were given", b.len());
        }
        // Each layout reads its fields in order from the start.
        let r = &mut Cursor::new(b, 0, Endian::Le);
        Ok(match name {
            "KeyHandleMap" | "KeyHandleLookupTable" => NativeStruct::EmptySerializer,
            "Vector" | "Rotator" => NativeStruct::Vec3d(f64s::<3>(r)?),
            "Vector4" | "Quat" | "Sphere" | "Plane" => NativeStruct::Vec4d(f64s::<4>(r)?),
            "Vector2D" => NativeStruct::Vec2d(f64s::<2>(r)?),
            "Vector3f" | "Rotator3f" => NativeStruct::Vec3f(f32s::<3>(r)?),
            "Vector2f" | "DeprecateSlateVector2D" | "SimpleCurveKey" => {
                NativeStruct::Vec2f(f32s::<2>(r)?)
            }
            "TwoVectors" => NativeStruct::TwoVec3d(f64s::<6>(r)?),
            "Matrix" => NativeStruct::Mat4d(Box::new(f64s::<16>(r)?)),
            "Matrix44f" => NativeStruct::Mat4f(f32s::<16>(r)?),
            "Guid" => NativeStruct::Guid(u32s::<4>(r)?),
            "Color" => NativeStruct::Color(r.array()?),
            "LinearColor" => NativeStruct::LinearColor(f32s::<4>(r)?),
            "NavAgentSelector" => NativeStruct::PackedBits(r.u32()?),
            "FrameNumber" | "MovieSceneTrackIdentifier" | "MovieSceneSequenceID"
            | "MovieSceneSegmentIdentifier" => NativeStruct::I32(r.i32()?),
            "DateTime" | "Timespan" => NativeStruct::I64(r.u64()? as i64),
            "MovieSceneEvaluationKey" => NativeStruct::EvaluationKey(u32s::<3>(r)?),
            "MovieSceneFrameRange" => NativeStruct::FrameRange {
                lower_kind: r.u8()?,
                lower: r.i32()?,
                upper_kind: r.u8()?,
                upper: r.i32()?,
            },
            "Box" => NativeStruct::Box3d { min: f64s::<3>(r)?, max: f64s::<3>(r)?, is_valid: r.u8()? },
            "RichCurveKey" => NativeStruct::RichCurveKey {
                interp_mode: r.u8()?,
                tangent_mode: r.u8()?,
                tangent_weight_mode: r.u8()?,
                values: f32s::<6>(r)?,
            },
            "FontCharacter" => NativeStruct::FontCharacter {
                start_u: r.i32()?,
                start_v: r.i32()?,
                size_u: r.i32()?,
                size_v: r.i32()?,
                texture_index: r.u8()?,
                vertical_offset: r.i32()?,
            },
            "PerPlatformInt" => NativeStruct::PerPlatform {
                cooked: r.u32()? != 0,
                value: PerPlatformValue::Int(r.i32()?),
            },
            "PerPlatformFloat" => NativeStruct::PerPlatform {
                cooked: r.u32()? != 0,
                value: PerPlatformValue::Float(r.f32()?),
            },
            "PerPlatformBool" => NativeStruct::PerPlatform {
                cooked: r.u32()? != 0,
                value: PerPlatformValue::Bool(r.u32()? != 0),
            },
            "PerPlatformFrameRate" => NativeStruct::PerPlatform {
                cooked: r.u32()? != 0,
                value: PerPlatformValue::FrameRate(r.i32()?, r.i32()?),
            },
            // Every integer-vector variant: width and count vary, the shape does
            // not. Kept as i64 so a u64 element round-trips without wrapping.
            "IntVector" | "IntVector2" | "IntVector4" | "Int32Point" | "Int32Vector2"
            | "Int64Point" | "Int64Vector" | "Int64Vector4" | "UintVector" | "UintVector2"
            | "UintVector4" | "Uint32Point" | "UInt64Point" | "UInt64Vector" | "UInt64Vector4"
            | "IntPoint" => NativeStruct::Ints(decode_ints(name, b)?),
            // `native_struct_size` knew this name or we would not be here, so a
            // missing arm means the two tables disagree.
            _ => bail!(
                "{name} has a native struct size but no typed layout — \
                 `native_struct_size` and `NativeStruct::decode` disagree"
            ),
        })
    }

    /// Whether this value has the layout [`NativeStruct::decode`] produces for
    /// `name`.
    ///
    /// Size alone cannot tell: `FVector2D` (two doubles) and `FLinearColor`
    /// (four floats) are both sixteen bytes, so a `LinearColor` value under a
    /// `Vector2D` name would encode to the right length and be read back as
    /// different numbers. The expected variant comes from decoding zeros under
    /// `name`, so this follows `decode`'s own name table rather than a copy.
    pub fn layout_matches(&self, name: &str) -> bool {
        let Some(size) = native_struct_size(name) else {
            return false;
        };
        let Ok(expected) = NativeStruct::decode(name, &vec![0u8; size]) else {
            return false;
        };
        match (self, &expected) {
            // Every `FPerPlatform*` shares the variant; the value inside is
            // what differs.
            (NativeStruct::PerPlatform { value: a, .. }, NativeStruct::PerPlatform { value: b, .. }) => {
                std::mem::discriminant(a) == std::mem::discriminant(b)
            }
            (a, b) => std::mem::discriminant(a) == std::mem::discriminant(b),
        }
    }

    /// Re-encode. Inverse of [`NativeStruct::decode`] for the same `name`.
    ///
    /// Refuses a value whose layout is not the one `name` decodes to, rather
    /// than writing it in its own layout under the wrong name.
    pub fn encode(&self, name: &str) -> Result<Vec<u8>> {
        if !self.layout_matches(name) {
            bail!("{name} cannot hold a {}", self.variant_name());
        }
        let mut out = Vec::new();
        match self {
            NativeStruct::EmptySerializer => {}
            NativeStruct::Vec3d(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
            NativeStruct::Vec4d(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
            NativeStruct::Vec2d(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
            NativeStruct::TwoVec3d(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
            NativeStruct::Mat4d(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
            NativeStruct::Vec3f(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
            NativeStruct::Vec2f(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
            NativeStruct::Mat4f(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
            NativeStruct::LinearColor(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
            NativeStruct::Guid(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
            NativeStruct::EvaluationKey(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
            NativeStruct::Color(v) => out.extend_from_slice(v),
            NativeStruct::PackedBits(v) => out.extend(v.to_le_bytes()),
            NativeStruct::I32(v) => out.extend(v.to_le_bytes()),
            NativeStruct::I64(v) => out.extend(v.to_le_bytes()),
            NativeStruct::FrameRange { lower_kind, lower, upper_kind, upper } => {
                out.push(*lower_kind);
                out.extend(lower.to_le_bytes());
                out.push(*upper_kind);
                out.extend(upper.to_le_bytes());
            }
            NativeStruct::Box3d { min, max, is_valid } => {
                min.iter().for_each(|x| out.extend(x.to_le_bytes()));
                max.iter().for_each(|x| out.extend(x.to_le_bytes()));
                out.push(*is_valid);
            }
            NativeStruct::RichCurveKey {
                interp_mode,
                tangent_mode,
                tangent_weight_mode,
                values,
            } => {
                out.extend_from_slice(&[*interp_mode, *tangent_mode, *tangent_weight_mode]);
                values.iter().for_each(|x| out.extend(x.to_le_bytes()));
            }
            NativeStruct::FontCharacter {
                start_u,
                start_v,
                size_u,
                size_v,
                texture_index,
                vertical_offset,
            } => {
                for v in [start_u, start_v, size_u, size_v] {
                    out.extend(v.to_le_bytes());
                }
                out.push(*texture_index);
                out.extend(vertical_offset.to_le_bytes());
            }
            NativeStruct::PerPlatform { cooked, value } => {
                out.extend((*cooked as u32).to_le_bytes());
                match value {
                    PerPlatformValue::Int(v) => out.extend(v.to_le_bytes()),
                    PerPlatformValue::Float(v) => out.extend(v.to_le_bytes()),
                    PerPlatformValue::Bool(v) => out.extend((*v as u32).to_le_bytes()),
                    PerPlatformValue::FrameRate(n, d) => {
                        out.extend(n.to_le_bytes());
                        out.extend(d.to_le_bytes());
                    }
                }
            }
            NativeStruct::Ints(v) => encode_ints(name, v, &mut out)?,
        }
        if let Some(want) = native_struct_size(name)
            && out.len() != want {
                bail!("{name} encoded to {} bytes, expected {want}", out.len());
            }
        Ok(out)
    }
}

impl NativeStruct {
    /// The variant's name, for messages.
    fn variant_name(&self) -> &'static str {
        match self {
            NativeStruct::Vec3d(_) => "Vec3d",
            NativeStruct::Vec4d(_) => "Vec4d",
            NativeStruct::Vec2d(_) => "Vec2d",
            NativeStruct::Vec3f(_) => "Vec3f",
            NativeStruct::Vec2f(_) => "Vec2f",
            NativeStruct::TwoVec3d(_) => "TwoVec3d",
            NativeStruct::EmptySerializer => "EmptySerializer",
            NativeStruct::Mat4d(_) => "Mat4d",
            NativeStruct::Mat4f(_) => "Mat4f",
            NativeStruct::Ints(_) => "Ints",
            NativeStruct::Guid(_) => "Guid",
            NativeStruct::Color(_) => "Color",
            NativeStruct::LinearColor(_) => "LinearColor",
            NativeStruct::Box3d { .. } => "Box3d",
            NativeStruct::RichCurveKey { .. } => "RichCurveKey",
            NativeStruct::FontCharacter { .. } => "FontCharacter",
            NativeStruct::PackedBits(_) => "PackedBits",
            NativeStruct::I32(_) => "I32",
            NativeStruct::I64(_) => "I64",
            NativeStruct::FrameRange { .. } => "FrameRange",
            NativeStruct::EvaluationKey(_) => "EvaluationKey",
            NativeStruct::PerPlatform { .. } => "PerPlatform",
        }
    }
}

/// Element width in bytes for each integer-vector type.
fn int_width(name: &str) -> usize {
    match name {
        "Int64Point" | "Int64Vector" | "Int64Vector4" | "UInt64Point" | "UInt64Vector"
        | "UInt64Vector4" => 8,
        _ => 4,
    }
}

/// Whether an integer vector struct holds signed elements: the unsigned ones
/// are named `Uint…`/`UInt…`. Tested on the first byte rather than by
/// lowercasing the whole name on every decode.
fn is_signed_int_struct(name: &str) -> bool {
    !name.as_bytes().first().is_some_and(|b| b.eq_ignore_ascii_case(&b'u'))
}

/// Every whole element of an integer vector struct (a partial one at the end
/// is not read).
fn decode_ints(name: &str, b: &[u8]) -> Result<Vec<i64>, OutOfBounds> {
    let w = int_width(name);
    let signed = is_signed_int_struct(name);
    let r = &mut Cursor::new(b, 0, Endian::Le);
    (0..b.len() / w)
        .map(|_| {
            Ok(match (w, signed) {
                // Signed or not, eight bytes keep their bits.
                (8, _) => r.u64()? as i64,
                (_, true) => i64::from(r.i32()?),
                _ => i64::from(r.u32()?),
            })
        })
        .collect()
}

/// The inverse of [`decode_ints`], refusing an edited value the element width
/// cannot hold rather than wrapping it. Eight-byte unsigned elements decode to
/// their bit pattern as `i64`, so every `i64` is a valid one of those.
fn encode_ints(name: &str, v: &[i64], out: &mut Vec<u8>) -> Result<()> {
    let w = int_width(name);
    let signed = is_signed_int_struct(name);
    for (index, &x) in v.iter().enumerate() {
        match (w, signed) {
            (8, _) => out.extend((x as u64).to_le_bytes()),
            (_, true) => match i32::try_from(x) {
                Ok(value) => out.extend(value.to_le_bytes()),
                Err(_) => bail!("{name} element {index} ({x}) does not fit a 32-bit signed integer"),
            },
            _ => match u32::try_from(x) {
                Ok(value) => out.extend(value.to_le_bytes()),
                Err(_) => bail!("{name} element {index} ({x}) does not fit a 32-bit unsigned integer"),
            },
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_value_is_encoded_only_under_a_name_with_its_layout() {
        // Both sixteen bytes, so a size check alone let either through.
        let color = NativeStruct::LinearColor([1.0, 0.5, 0.25, 1.0]);
        assert!(color.encode("Vector2D").is_err());
        assert!(color.encode("LinearColor").is_ok());
        assert!(NativeStruct::Vec2d([1.0, 2.0]).encode("Guid").is_err());
        let per_platform_int = NativeStruct::PerPlatform { cooked: true, value: PerPlatformValue::Int(3) };
        assert!(per_platform_int.encode("PerPlatformInt").is_ok());
        assert!(per_platform_int.encode("PerPlatformFloat").is_err());
        assert!(!color.layout_matches("NotANativeStruct"));
    }

    #[test]
    fn an_edited_int_out_of_range_for_its_element_is_refused_rather_than_wrapped() {
        let mut out = Vec::new();
        assert!(encode_ints("IntVector", &[5_000_000_000, 0, 0], &mut out).is_err());
        assert!(encode_ints("UintVector", &[-1, 0, 0], &mut out).is_err());
        out.clear();
        encode_ints("IntVector", &[-1, i32::MAX as i64, 0], &mut out).unwrap();
        assert_eq!(decode_ints("IntVector", &out).unwrap(), [-1, i32::MAX as i64, 0]);
        out.clear();
        encode_ints("UintVector", &[u32::MAX as i64, 0, 0], &mut out).unwrap();
        assert_eq!(decode_ints("UintVector", &out).unwrap(), [u32::MAX as i64, 0, 0]);
    }

    /// Every fixed-size native struct must satisfy the round-trip contract
    /// `decode(encode(decode(x))) == decode(x)`, and — where nothing in it
    /// normalizes — must also come back byte-identical.
    ///
    /// The distinction is real, not a hedge. An `FArchive` bool is four bytes
    /// that the engine itself reads as `!= 0` and writes back as `1`, so a
    /// struct containing one cannot preserve an arbitrary non-boolean pattern
    /// and neither can UE. The contract it *can* meet is that the value
    /// survives, which is the bar the export round trip's `semantic_eq` sets.
    #[test]
    fn every_native_struct_round_trips() {
        /// Structs with an `FArchive` bool, which normalizes to 0 or 1.
        const NORMALIZING: &[&str] =
            &["PerPlatformInt", "PerPlatformFloat", "PerPlatformBool", "PerPlatformFrameRate"];

        for name in super::super::structs::NATIVE_STRUCT_NAMES {
            let size = native_struct_size(name).expect("listed name has a size");
            // Deterministic and non-degenerate: zeroes would hide a field the
            // encoder forgot to write.
            let bytes: Vec<u8> =
                (0..size).map(|i| (i as u8).wrapping_mul(7).wrapping_add(3)).collect();

            // Decoding *must* succeed: every name with a size has a typed
            // layout, and the error arm in `decode` exists to catch the two
            // tables drifting apart.
            let first = NativeStruct::decode(name, &bytes)
                .unwrap_or_else(|e| panic!("{name}: decode: {e}"));
            let encoded = first.encode(name).unwrap_or_else(|e| panic!("{name}: encode: {e}"));
            let second = NativeStruct::decode(name, &encoded)
                .unwrap_or_else(|e| panic!("{name}: re-decode: {e}"));

            assert_eq!(first, second, "{name}: value did not survive the round trip");
            if !NORMALIZING.contains(name) {
                assert_eq!(encoded, bytes, "{name}: lossless struct changed its bytes");
            }
        }
    }

    /// A native struct cut at any length short of its size is refused, never
    /// read past its end.
    #[test]
    fn every_native_struct_cut_at_any_length_is_refused() {
        for name in super::super::structs::NATIVE_STRUCT_NAMES {
            let size = native_struct_size(name).expect("listed name has a size");
            let bytes: Vec<u8> = (0..size).map(|i| i as u8).collect();
            assert!(NativeStruct::decode(name, &bytes).is_ok(), "{name}");
            for length in 0..size {
                assert!(NativeStruct::decode(name, &bytes[..length]).is_err(), "{name} cut to {length}");
            }
        }
        // An integer vector's reader takes whole elements only.
        assert_eq!(decode_ints("IntVector", &[1, 0, 0, 0, 2, 0, 0]).unwrap(), [1]);
    }

    /// Size does not determine layout — three sixteen-byte structs, three
    /// different shapes. Getting this wrong would round-trip bytes perfectly
    /// while reporting nonsense values.
    #[test]
    fn same_size_different_layout() {
        let b: Vec<u8> = (0..16).collect();
        assert!(matches!(NativeStruct::decode("Vector2D", &b).unwrap(), NativeStruct::Vec2d(_)));
        assert!(matches!(NativeStruct::decode("LinearColor", &b).unwrap(), NativeStruct::LinearColor(_)));
        assert!(matches!(NativeStruct::decode("Guid", &b).unwrap(), NativeStruct::Guid(_)));
    }

    /// `TRange<FFrameNumber>` is five bytes per bound, unpadded.
    #[test]
    fn frame_range_bounds_are_unpadded() {
        let mut b = vec![1u8];
        b.extend(100i32.to_le_bytes());
        b.push(2);
        b.extend(200i32.to_le_bytes());
        assert_eq!(b.len(), 10);
        match NativeStruct::decode("MovieSceneFrameRange", &b).unwrap() {
            NativeStruct::FrameRange { lower_kind, lower, upper_kind, upper } => {
                assert_eq!((lower_kind, lower, upper_kind, upper), (1, 100, 2, 200));
            }
            other => panic!("wrong variant: {other:?}"),
        }
    }

    /// A cooked `FPerPlatformFloat` is a four-byte `FArchive` bool then the
    /// default — eight bytes, not four.
    #[test]
    fn per_platform_float_is_a_cooked_flag_and_a_value() {
        let mut b = 1u32.to_le_bytes().to_vec();
        b.extend(1.0f32.to_le_bytes());
        match NativeStruct::decode("PerPlatformFloat", &b).unwrap() {
            NativeStruct::PerPlatform { cooked, value } => {
                assert!(cooked);
                assert_eq!(value, PerPlatformValue::Float(1.0));
            }
            other => panic!("wrong variant: {other:?}"),
        }
    }
}
