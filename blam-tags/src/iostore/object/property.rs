//! One property value, by its schema type.
//!
//! `in_container` distinguishes the two ways UE reaches a value, which matters
//! for enums and only for enums — see `read_value`.

use crate::io::limits::Depth;
use anyhow::{bail, Context, Result};

use super::archive::{Put, Reader, Writer};
use super::block::{flattened_schema, read_struct, write_block};
use super::usmap::{PropertyType, Usmap, UsmapProperty};
use super::value::{BlockLayout, FStr, PropValue, SoftObjectPath};
use super::common::{read_container_removals, with_removals};
use super::limits::{bounded, MAX_CONTAINER_ELEMENTS};
use super::native::NativeStruct;
use super::structs::{custom_struct, native_struct_size, read_native_variable_struct};
use super::hand_written::{HandWritten, TextValue};

/// The native struct a lazy object pointer's `FGuid` is held as.
pub(super) const LAZY_OBJECT_GUID: &str = "Guid";

/// Whether `n` is a value an integer property of type `ty` can hold, in the
/// spelling `read_value` produces for it (unsigned types as their unsigned
/// value, signed types as their signed one). The 64-bit types hold any `i64`:
/// `uint64` is read as its bit pattern.
pub(crate) fn int_fits(ty: &PropertyType, n: i64) -> bool {
    match ty {
        PropertyType::Byte { .. } => u8::try_from(n).is_ok(),
        PropertyType::Int8 => i8::try_from(n).is_ok(),
        PropertyType::Int16 => i16::try_from(n).is_ok(),
        PropertyType::UInt16 => u16::try_from(n).is_ok(),
        PropertyType::Int => i32::try_from(n).is_ok(),
        PropertyType::UInt32 => u32::try_from(n).is_ok(),
        PropertyType::Enum { inner, .. } => int_fits(inner, n),
        _ => true,
    }
}

/// Reads one property value.
///
/// `in_container` distinguishes the two ways UE reaches a value, which matters
/// for enums and only for enums. At the top level of an unversioned property
/// block, `CanSerializeAsInteger` (UnversionedPropertySerialization.cpp:216)
/// claims every `FNumericProperty` and `FEnumProperty`, so the value is written
/// as a raw integer of the property's alignment width. Inside a container the
/// element is reached through `FArrayProperty`/`FSetProperty`/`FMapProperty`'s
/// `SerializeItem`, which calls the inner property's own `SerializeItem` — and
/// both `FEnumProperty::SerializeItem` (EnumProperty.cpp:275) and
/// `FByteProperty::SerializeItem` (PropertyByte.cpp:51) write the enumerator's
/// **`FName`** so that reordering an enum cannot corrupt saved data. Same
/// property, one byte or eight, depending only on where it sits.
/// A `Utf8StrProperty` or `AnsiStrProperty` value: an `int32` count of code
/// units, then that many bytes, with **no terminator** and no UTF-16 form.
///
/// Not an `FString`. UE 5.5.4 `FUtf8String`/`FAnsiString` serialize through
/// String.cpp.inl's `operator<<` built with `UE_STRING_CHARTYPE_IS_TCHAR 0`:
/// a negative count is archive corruption, and the terminator is added in
/// memory only ("we never saved a null terminator"). Reading them as an
/// `FString` grew every unedited value by a byte on write. An ANSI string is
/// Latin-1, one byte per character; a UTF-8 one that is not valid UTF-8 is
/// refused rather than replaced, which would change it on write.
fn read_narrow_string(r: &mut Reader, ty: &PropertyType) -> Result<String> {
    let at = r.o;
    let n = r.i32()?;
    let Ok(n) = usize::try_from(n) else {
        bail!("{ty:?} has a negative length {n} @ {at}");
    };
    let bytes = r.take(n)?;
    if matches!(ty, PropertyType::AnsiStr) {
        return Ok(bytes.iter().map(|&b| char::from(b)).collect());
    }
    String::from_utf8(bytes.to_vec()).with_context(|| format!("{ty:?} is not valid UTF-8 @ {at}"))
}

/// The inverse of [`read_narrow_string`].
fn write_narrow_string(ar: &mut impl Put, ty: &PropertyType, text: &str) -> Result<()> {
    let bytes: Vec<u8> = if matches!(ty, PropertyType::AnsiStr) {
        text.chars()
            .map(|c| u8::try_from(u32::from(c)).map_err(|_| anyhow::anyhow!("{c:?} is not a Latin-1 character for {ty:?}")))
            .collect::<Result<_>>()?
    } else {
        text.as_bytes().to_vec()
    };
    let len = i32::try_from(bytes.len()).context("string too long for its int32 length")?;
    ar.put_i32(len)?;
    let n = bytes.len();
    ar.put_bytes(&bytes, n)
}

/// A `FloatProperty`'s `f32` as the `f64` a [`PropValue::Float`] holds, keeping
/// every bit [`narrow_to_f32`] needs to give back the same `f32`.
///
/// UE 5.5.4 serializes a float property as its four raw IEEE bytes
/// (`TProperty_WithEqualityAndSerializer::SerializeItem`, UnrealType.h:1689), so
/// the engine keeps every bit pattern, signalling NaN payloads included.
/// Widening is exact for every other value, but `as` sets a NaN's quiet bit on
/// x86-64 and aarch64, so an unedited signalling NaN wrote back changed. A NaN
/// is widened by hand instead: the sign, and the 23 mantissa bits moved to the
/// top of the 52, quiet bit and all.
fn widen_f32(x: f32) -> f64 {
    if x.is_nan() {
        let bits = x.to_bits();
        let sign = u64::from(bits >> 31) << 63;
        let mantissa = u64::from(bits & 0x007f_ffff) << 29;
        f64::from_bits(sign | 0x7ff0_0000_0000_0000 | mantissa)
    } else {
        f64::from(x)
    }
}

/// The inverse of [`widen_f32`] for writing a `FloatProperty`.
///
/// A finite value too large for an `f32` is refused rather than written as
/// infinity; infinities and NaNs given explicitly go through.
fn narrow_to_f32(x: f64) -> Result<f32> {
    if x.is_nan() {
        let bits = x.to_bits();
        let sign = ((bits >> 63) as u32) << 31;
        let mantissa = ((bits >> 29) & 0x007f_ffff) as u32;
        // A NaN whose payload sat only in the low bits would otherwise come
        // out as an infinity.
        let mantissa = if mantissa == 0 { 0x0040_0000 } else { mantissa };
        return Ok(f32::from_bits(sign | 0x7f80_0000 | mantissa));
    }
    let narrowed = x as f32;
    if x.is_finite() && narrowed.is_infinite() {
        bail!("{x} is out of range for a float property");
    }
    Ok(narrowed)
}

pub(super) fn read_value(
    r: &mut Reader,
    ty: &PropertyType,
    usmap: &Usmap,
    depth: Depth,
    in_container: bool,
) -> Result<PropValue> {
    Ok(match ty {
        PropertyType::Bool => PropValue::Bool(r.u8()? != 0),
        // A `FByteProperty` that names an enum goes out by name inside a
        // container; a plain byte is always one byte.
        PropertyType::Byte { enum_name: Some(_) } if in_container => PropValue::Name(r.fname()?),
        // A `byte` really is unsigned; `int8` is the same width with a sign, and
        // widening `u8` for both turned -1 into 255 on the way in.
        PropertyType::Byte { .. } => PropValue::Int(r.u8()? as i64),
        PropertyType::Int8 => PropValue::Int(r.u8()? as i8 as i64),
        PropertyType::Int => PropValue::Int(r.i32()? as i64),
        PropertyType::UInt32 => PropValue::Int(r.u32()? as i64),
        PropertyType::UInt16 => PropValue::Int(r.u16()? as i64),
        PropertyType::Int16 => PropValue::Int(r.u16()? as i16 as i64),
        PropertyType::Int64 | PropertyType::UInt64 => PropValue::Int(r.u64()? as i64),
        PropertyType::Float => PropValue::Float(widen_f32(r.f32()?)),
        PropertyType::Double => PropValue::Float(r.f64()?),
        PropertyType::Name => PropValue::Name(r.fname()?),
        PropertyType::Str => PropValue::Str(r.fstring()?),
        PropertyType::Utf8Str | PropertyType::AnsiStr => {
            PropValue::Str(FStr::new(read_narrow_string(r, ty)?, false))
        }
        PropertyType::Enum { inner, .. } => {
            if in_container {
                PropValue::Name(r.fname()?)
            } else {
                // Top level: the raw underlying integer.
                read_value(r, inner, usmap, depth, false)?
            }
        }
        PropertyType::Object
        | PropertyType::WeakObject
        | PropertyType::Interface => PropValue::Object(r.i32()?),
        // A lazy pointer is not a package index: the export loader serializes
        // `FLazyObjectPtr` as its `FUniqueObjectGuid`, one 16-byte `FGuid`
        // (AsyncLoading2.cpp, `FExportArchive::operator<<(FLazyObjectPtr&)`).
        // Reading four bytes misplaced everything after it in the block.
        PropertyType::LazyObject => PropValue::Native(NativeStruct::decode(LAZY_OBJECT_GUID, r.take(16)?)?),
        PropertyType::SoftObject | PropertyType::AssetObject => {
            let package = r.fname()?;
            let asset = r.fname()?;
            let sub_path = r.fstring()?;
            PropValue::SoftObject(SoftObjectPath { package, asset, sub_path })
        }
        PropertyType::Struct(name) => {
            if let Some(size) = native_struct_size(name) {
                PropValue::Native(NativeStruct::decode(name, r.take(size)?)?)
            } else if let Some(v) = read_native_variable_struct(r, name, usmap, depth)? {
                v
            } else {
                PropValue::Struct(read_struct(r, name, usmap, depth.enter("unversioned struct")?)?)
            }
        }
        PropertyType::Array(inner) => {
            let n = r.i32()?;
            let n = bounded(n, MAX_CONTAINER_ELEMENTS, "array", r.o - 4)?;
            let mut v = Vec::with_capacity(crate::io::limits::prealloc(n));
            for _ in 0..n {
                v.push(read_value(r, inner, usmap, depth, true)?);
            }
            PropValue::Array(v)
        }
        // A `TSet` serializes like a `TMap`, not like a `TArray`: it opens with
        // an `NumElementsToRemove` delta-serialization prefix, and **that count
        // is followed by that many elements** — `FSetProperty::SerializeItem`
        // loads and discards them before reading the real `Num`
        // (PropertySet.cpp:258). A count of `INDEX_NONE` means "replace the
        // whole set" and carries no elements.
        PropertyType::Set(inner) => {
            let removals =
                read_container_removals(r, "set", |r| read_value(r, inner, usmap, depth, true))?;
            let n = r.i32()?;
            let n = bounded(n, MAX_CONTAINER_ELEMENTS, "set", r.o - 4)?;
            let mut v = Vec::with_capacity(crate::io::limits::prealloc(n));
            for _ in 0..n {
                v.push(read_value(r, inner, usmap, depth, true)?);
            }
            with_removals(removals, PropValue::Set(v))
        }
        // `FMapProperty::SerializeItem`'s load path (PropertyMap.cpp:624):
        // `NumKeysToRemove`, then that many **keys**, then `NumEntries` and the
        // pairs. Reading the removal count without consuming its keys is
        // invisible while the count is zero — which it is for almost every
        // cooked asset — and desyncs catastrophically when it is not.
        PropertyType::Map(k, val) => {
            let removals =
                read_container_removals(r, "map", |r| read_value(r, k, usmap, depth, true))?;
            let n = r.i32()?;
            let n = bounded(n, MAX_CONTAINER_ELEMENTS, "map", r.o - 4)?;
            let mut m = Vec::with_capacity(crate::io::limits::prealloc(n));
            for _ in 0..n {
                let key = read_value(r, k, usmap, depth, true)?;
                let value = read_value(r, val, usmap, depth, true)?;
                m.push((key, value));
            }
            with_removals(removals, PropValue::Map(m))
        }
        // `FDelegateProperty::SerializeItem` (PropertyDelegate.cpp:85) is
        // `FScriptDelegate::Serialize`: the bound object as an `FPackageIndex`
        // and the function's `FName`.
        PropertyType::Delegate => {
            let object = r.i32()?;
            let function = r.fname()?;
            PropValue::Delegate { object, function }
        }
        // `FMulticastScriptDelegate::Serialize`: a count and that many bindings.
        PropertyType::MulticastDelegate => {
            let n = r.i32()?;
            let n = bounded(n, MAX_CONTAINER_ELEMENTS, "multicast delegate", r.o - 4)?;
            let mut list = Vec::with_capacity(crate::io::limits::prealloc(n));
            for _ in 0..n {
                let object = r.i32()?;
                let function = r.fname()?;
                list.push((object, function));
            }
            PropValue::MulticastDelegate(list)
        }
        // `FFieldPath`: a `TArray<FName>` path then the owner object.
        PropertyType::FieldPath => {
            let n = r.i32()?;
            let n = bounded(n, MAX_CONTAINER_ELEMENTS, "field path", r.o - 4)?;
            let mut path = Vec::with_capacity(crate::io::limits::prealloc(n));
            for _ in 0..n {
                path.push(r.fname()?);
            }
            let owner = r.i32()?;
            PropValue::FieldPath { path, owner }
        }
        // `FText`: `uint32 Flags`, an `int8` history type, then that history's
        // own payload. The order was settled on `DA_VideoHDRSettingsItems`,
        // whose whole 65-byte export resolves exactly: `00 00 00 00` (Flags),
        // `0b` (history 11, `StringTableEntry`), the table `FName`, and the
        // key. Read the other way round, Flags would be `0x0b000000`.
        PropertyType::Text => PropValue::HandWritten(HandWritten::Text(TextValue::read(r, super::limits::TEXT_TOP)?)),
        // `FOptionalProperty::SerializeItem` (PropertyOptional.cpp:203) encodes
        // "is set" through `TryEnterField`, i.e. an `FArchive` bool — **four**
        // bytes — and then, when set, the inner value through its own
        // `SerializeItem`, which is the container path. Measured on a
        // `WorldPartitionRuntimeCellDataHashSet`, whose optional `CellBounds`
        // only resolves to a clean 12800×12800 box under a four-byte flag.
        PropertyType::Optional(inner) => {
            if r.u32()? != 0 {
                read_value(r, inner, usmap, depth, true)?
            } else {
                PropValue::Unset
            }
        }
        PropertyType::Unknown(t) => bail!("unknown property kind {t} in unversioned stream"),
    })
}


/// Separate a container's removal prefix from the container itself.
///
/// A plain container has an empty prefix; only a [`PropValue::WithRemovals`]
/// carries one. Returning `Option<&Option<Vec<_>>>` keeps `INDEX_NONE`
/// (`Some(None)`) distinct from "remove nothing" (`None`).
fn split_removals(v: &PropValue) -> (Option<&Option<Vec<PropValue>>>, &PropValue) {
    match v {
        PropValue::WithRemovals { removals, inner } => (Some(removals), inner),
        other => (None, other),
    }
}

/// Emit the `NumElementsToRemove`/`NumKeysToRemove` prefix and its entries.
fn write_removals(
    ar: &mut impl Put,
    removals: Option<&Option<Vec<PropValue>>>,
    ty: &PropertyType,
    usmap: &Usmap,
) -> Result<()> {
    match removals {
        // `INDEX_NONE` replaces the container wholesale and carries no entries.
        Some(None) => ar.put_i32(-1),
        Some(Some(items)) => {
            ar.put_i32(items.len() as i32)?;
            for e in items {
                write_value(ar, ty, e, true, usmap)?;
            }
            Ok(())
        }
        None => ar.put_i32(0),
    }
}

/// Emit one property value, mirroring [`read_value`].
///
/// Covers every shape the reader produces: scalars, names, strings, object
/// indices, soft object paths, delegates, field paths, optionals, containers of
/// those, natively-sized structs, nested reflected structs (written as property
/// blocks against the schema they were read with), hand-written structs and
/// `FText`.
///
/// What it refuses, with an error naming the problem rather than writing
/// something plausible and wrong: a value whose shape does not match its
/// declared type, a property block for a struct that has its own serializer,
/// an integer that does not fit its slot, and a reader placeholder for a slot
/// that holds no bytes.
pub(super) fn write_value(
    ar: &mut impl Put,
    ty: &PropertyType,
    v: &PropValue,
    in_container: bool,
    usmap: &Usmap,
) -> Result<()> {
    /// The integer a scalar value carries (a `Bool` counts as 0 or 1), refused
    /// when it does not fit the slot: narrowing with `as` wrote 300 into an
    /// `int8` as 44 and `1 << 40` into an `int32` as 0, with no error.
    fn int_of(v: &PropValue, ty: &PropertyType) -> Result<i64> {
        let n = match v {
            PropValue::Int(n) => *n,
            PropValue::Bool(b) => *b as i64,
            other => bail!("expected an integer for {ty:?}, have {other:?}"),
        };
        if !int_fits(ty, n) {
            bail!("{n} does not fit a {ty:?} property");
        }
        Ok(n)
    }
    match (ty, v) {
        // The reader's placeholder for a slot the file masked although its type
        // cannot be masked. The writer would emit it as present with no bytes,
        // and the next reader would take the following property's bytes for
        // it, so it is refused instead.
        (t, PropValue::Raw(b))
            if b.is_empty() && !can_serialize_as_zero(t) && !matches!(t, PropertyType::Unknown(_)) =>
        {
            bail!("{t:?} slot holds no bytes (masked in the file, but not maskable)")
        }
        (PropertyType::Bool, PropValue::Bool(b)) => ar.put_u8(*b as u8),
        (PropertyType::Byte { enum_name: Some(_) }, PropValue::Name(n)) if in_container => {
            ar.put_fname(n)
        }
        // The reader always takes an eight-byte `FName` here, so a one-byte
        // integer would desync every element after it.
        (PropertyType::Byte { enum_name: Some(_) }, other) if in_container => {
            bail!("expected an enum name in a container, have {other:?}")
        }
        // Integer widths follow the property's alignment, per
        // `SerializeAsInteger` (UnversionedPropertySerialization.cpp:234) — the
        // same rule `read_value` reads by.
        (PropertyType::Byte { .. } | PropertyType::Int8, _) => {
            ar.put_u8(int_of(v, ty)? as u8)
        }
        (PropertyType::Int, _) => ar.put_i32(int_of(v, ty)? as i32),
        (PropertyType::UInt32, _) => ar.put_u32(int_of(v, ty)? as u32),
        (PropertyType::Int16 | PropertyType::UInt16, _) => {
            ar.put_u16(int_of(v, ty)? as u16)
        }
        (PropertyType::Int64 | PropertyType::UInt64, _) => {
            ar.put_u64(int_of(v, ty)? as u64)
        }
        (PropertyType::Float, PropValue::Float(f)) => ar.put_f32(narrow_to_f32(*f)?),
        (PropertyType::Double, PropValue::Float(f)) => ar.put_f64(*f),
        (PropertyType::Name, PropValue::Name(n)) => ar.put_fname(n),
        (PropertyType::Str, PropValue::Str(s)) => ar.put_fstring(s),
        (PropertyType::Utf8Str | PropertyType::AnsiStr, PropValue::Str(s)) => {
            write_narrow_string(ar, ty, s.as_str())
        }
        (PropertyType::Enum { inner, .. }, _) => {
            if in_container {
                match v {
                    PropValue::Name(n) => ar.put_fname(n),
                    other => bail!("expected an enum name in a container, have {other:?}"),
                }
            } else {
                write_value(ar, inner, v, false, usmap)
            }
        }
        (
            PropertyType::Object
            | PropertyType::WeakObject
            | PropertyType::Interface,
            PropValue::Object(i),
        ) => ar.put_i32(*i),
        (PropertyType::LazyObject, PropValue::Native(guid @ NativeStruct::Guid(_))) => {
            let bytes = guid.encode(LAZY_OBJECT_GUID)?;
            ar.put_bytes(&bytes, 16)
        }
        // `FSoftObjectPath`/`FSoftClassPath` carry a custom serializer that
        // writes their parts back-to-back with no property header, so as a
        // *struct* type they take the same shape as the soft-object property
        // above and share its writer. Missing this arm was 12,770 of the 14,304
        // blocks the first round-trip run refused.
        (
            PropertyType::SoftObject
            | PropertyType::AssetObject
            | PropertyType::Struct(_),
            PropValue::SoftObject(p),
        ) => {
            ar.put_fname(&p.package)?;
            ar.put_fname(&p.asset)?;
            ar.put_fstring(&p.sub_path)
        }
        // A natively sized struct kept its bytes, so it goes back exactly.
        (PropertyType::Struct(name), PropValue::Native(n)) => {
            let bytes = n.encode(name)?;
            let size = bytes.len();
            ar.put_bytes(&bytes, size)
        }
        (PropertyType::Array(inner), PropValue::Array(items)) => {
            ar.put_i32(items.len() as i32)?;
            for e in items {
                write_value(ar, inner, e, true, usmap)?;
            }
            Ok(())
        }
        // A set or map always writes a delta-serialization prefix, and its
        // contents are whatever the reader kept — empty for all but 5 exports
        // in the corpus, `INDEX_NONE` for none of them.
        (PropertyType::Set(inner), v) => {
            let (removals, items) = split_removals(v);
            let items = match items {
                PropValue::Set(a) => a.as_slice(),
                // A `TArray` value in a `TSet` slot is accepted: the two
                // serialize alike, and refusing would break anything that built
                // a set before `PropValue::Set` existed.
                PropValue::Array(a) => a.as_slice(),
                other => bail!("expected set elements, have {other:?}"),
            };
            write_removals(ar, removals, inner, usmap)?;
            ar.put_i32(items.len() as i32)?;
            for e in items {
                write_value(ar, inner, e, true, usmap)?;
            }
            Ok(())
        }
        (PropertyType::Map(k, val), v) => {
            let (removals, entries) = split_removals(v);
            let entries = match entries {
                PropValue::Map(m) => m.as_slice(),
                other => bail!("expected map entries, have {other:?}"),
            };
            // A map's removals are *keys*, so they serialize as the key type.
            write_removals(ar, removals, k, usmap)?;
            ar.put_i32(entries.len() as i32)?;
            for (key, value) in entries {
                write_value(ar, k, key, true, usmap)?;
                write_value(ar, val, value, true, usmap)?;
            }
            Ok(())
        }
        (PropertyType::Delegate, PropValue::Delegate { object, function }) => {
            ar.put_i32(*object)?;
            ar.put_fname(function)
        }
        (PropertyType::MulticastDelegate, PropValue::MulticastDelegate(list)) => {
            ar.put_i32(list.len() as i32)?;
            for (object, function) in list {
                ar.put_i32(*object)?;
                ar.put_fname(function)?;
            }
            Ok(())
        }
        (PropertyType::FieldPath, PropValue::FieldPath { path, owner }) => {
            ar.put_i32(path.len() as i32)?;
            for n in path {
                ar.put_fname(n)?;
            }
            ar.put_i32(*owner)
        }
        (PropertyType::Optional(_), PropValue::Unset) => ar.put_u32(0),
        (PropertyType::Optional(inner), set) => {
            ar.put_u32(1)?;
            write_value(ar, inner, set, true, usmap)
        }
        // Anything the reader declined to interpret goes back as it came.
        (_, PropValue::Raw(b)) => {
            let n = b.len();
            ar.put_bytes(b, n)
        }
        // `FGameplayTagContainer` writes a plain `int32` count then that many
        // `FGameplayTag`s, each just its `FName` — no property header, so like
        // the soft-object paths above it decodes to a bare value rather than a
        // block and needs its own arm.
        (PropertyType::Struct(name), PropValue::Array(tags))
            if name == "GameplayTagContainer" =>
        {
            ar.put_i32(tags.len() as i32)?;
            for t in tags {
                match t {
                    PropValue::Name(n) => ar.put_fname(n)?,
                    other => bail!("expected a gameplay tag name, have {other:?}"),
                }
            }
            Ok(())
        }
        // A nested struct: either a hand-written one, written from its typed
        // fields, or a real property block, whose header is regenerated from the
        // *nested* class's schema.
        (PropertyType::Struct(name), PropValue::HandWritten(h)) => h.write(ar, name, usmap),
        // A struct whose own serializer the reader uses never holds a property
        // block, so a block here was built (from a default or by hand) rather
        // than read. Writing it would emit an unversioned header where the
        // reader expects the custom layout -- a silently corrupt package.
        (PropertyType::Struct(name), PropValue::Struct(_)) if custom_struct(name).is_some() => {
            bail!("struct {name} has its own serializer and cannot be written as a property block")
        }
        (PropertyType::Struct(name), PropValue::Struct(b)) => {
            // The block has to be written against the schema it was *read*
            // against, and there are two possible sources: the `.usmap`, and the
            // `FField` chain recovered from whichever package defines the struct.
            // The block records how many slots that schema had, which is enough
            // to tell them apart — a `UUserDefinedStruct` is in no `.usmap` at
            // all, and some natively-serialized structs are in it with members
            // the reader never used.
            let BlockLayout::Unversioned { schema_len, .. } = b.layout;
            let want = schema_len as usize;
            let from_usmap = flattened_schema(name, usmap).ok().filter(|f| f.len() == want);
            if let Some(flat) = from_usmap {
                return write_block(ar, b, &flat, usmap);
            }
            // Resolve before borrowing `ar` mutably.
            let recovered = ar.resolver().and_then(|p| p.struct_layout(name));
            if let Some(fields) = recovered {
                let schema: Vec<(&UsmapProperty, u8, &str)> = fields
                    .iter()
                    .flat_map(|f| (0..f.array_dim.max(1)).map(move |i| (f, i, name.as_str())))
                    .collect();
                if schema.len() == want {
                    return write_block(ar, b, &schema, usmap);
                }
                // A struct the `.usmap` lacks (every `UUserDefinedStruct`) would
                // otherwise fail below as "no schema", hiding the real cause.
                if flattened_schema(name, usmap).is_err() {
                    bail!(
                        "struct {name}: recovered layout has {} slots, the block was read against {want}",
                        schema.len()
                    );
                }
            }
            // Neither matched: fall back to the `.usmap` so `write_block`'s own
            // check reports the disagreement with both lengths named.
            let flat = flattened_schema(name, usmap)?;
            write_block(ar, b, &flat, usmap).with_context(|| format!("struct {name}"))
        }
        // `FText::Serialize` is hand-written; it is typed now, not a span.
        (PropertyType::Text, PropValue::HandWritten(h)) => h.write(ar, "Text", usmap),
        (t, other) => bail!("cannot write {other:?} as {t:?}"),
    }
}

/// Whether a property of this type *may* be zero-masked at all.
///
/// `CanSerializeAsZero` (UnversionedPropertySerialization.cpp:189). A zero-masked
/// property serializes no bytes and `LoadZero` memzeroes its storage, so the
/// engine only allows it where that is a faithful reconstruction: the property
/// must need no destructor and be zero-constructible, a `bool` must be a real
/// `bool` rather than a bitfield, and a struct must be `STRUCT_Atomic` and
/// small. Everything with a heap allocation behind it — strings, containers,
/// text, delegates, field paths, soft object paths — is excluded, which matches
/// the masked population measured across the shipped corpus exactly.
pub fn can_serialize_as_zero(ty: &PropertyType) -> bool {
    match ty {
        PropertyType::Bool
        | PropertyType::Int8
        | PropertyType::Int16
        | PropertyType::Int
        | PropertyType::Int64
        | PropertyType::UInt16
        | PropertyType::UInt32
        | PropertyType::UInt64
        | PropertyType::Byte { .. }
        | PropertyType::Float
        | PropertyType::Double
        | PropertyType::Name
        | PropertyType::Object
        | PropertyType::WeakObject
        | PropertyType::LazyObject
        | PropertyType::Interface => true,
        PropertyType::Enum { inner, .. } => can_serialize_as_zero(inner),
        // The engine's test is `STRUCT_Atomic` and under sixteen words, and the
        // `.usmap` records neither — so this cannot be derived, only permitted.
        // Having a fixed native size is *sufficient* but not necessary:
        // `FBox2f` is atomic and small yet serializes as an ordinary property
        // block when it is non-zero, so it is absent from `native_struct_size`
        // and was refused here. The cooker masks it, the reader materializes an
        // empty block for it, and the writer then could not put it back.
        //
        // Answering `true` is safe because the caller ANDs this with the bit the
        // file itself carries (see `write_block`): a struct is only ever masked
        // where the cooker masked it. Answering `false` was not safe — it turned
        // nine data tables into a refusal.
        PropertyType::Struct(_) => true,
        // An optional inherits its inner type's flags.
        PropertyType::Optional(inner) => can_serialize_as_zero(inner),
        _ => false,
    }
}

/// Whether this value would be written as a zero mask bit rather than as bytes.
///
/// `ShouldSaveAsZero` (UnversionedPropertySerialization.cpp:149). The engine
/// **derives this from the value at save time** — it is not carried in the file
/// and cannot be. Replaying the bit we read instead is indistinguishable for an
/// unmodified block, and wrong the moment a value is edited: setting a property
/// to zero must start masking it, and clearing a mask must start emitting bytes.
///
/// The test is on the *bytes*, which is why it is done by serializing rather
/// than by comparing values: `IsIntZero` memcmps the property's storage, so
/// negative zero is not zero. For every zero-maskable type but one the
/// serialized form and the in-memory form coincide. The exception is `Name`:
/// in memory a zero `FName` is `None`, but on disk it is an index into the
/// package's name map, whose slot 0 is whatever the package put first. So a
/// name is tested by value: `None` with no number.
pub fn should_save_as_zero(ty: &PropertyType, v: &PropValue, usmap: &Usmap) -> bool {
    if !can_serialize_as_zero(ty) {
        return false;
    }
    if let (PropertyType::Name, PropValue::Name(name)) = (ty, v) {
        return name.number == 0 && name.as_str() == "None";
    }
    // A masked struct is read as an *empty* block — `zero_value` builds one, and
    // no bytes were consumed. Serializing it to test for zeroes would need the
    // nested schema and would fail; emptiness is the test.
    if let (PropertyType::Struct(_), PropValue::Struct(b)) = (ty, v) {
        return b.entries.is_empty();
    }
    let mut w = Writer::new();
    if write_value(&mut w, ty, v, false, usmap).is_err() {
        return false;
    }
    let b = w.into_bytes();
    !b.is_empty() && b.iter().all(|&x| x == 0)
}

/// Emit one property value's bytes, given the schema type it is declared as.
///
/// The byte-slice counterpart to `read_value`, and the write half of this
/// layer's public surface alongside
/// [`emit_header`](super::block::emit_header). Errors — rather than guessing —
/// on whatever `write_value` refuses.
pub fn emit_value(ty: &PropertyType, v: &PropValue, usmap: &Usmap) -> Result<Vec<u8>> {
    let mut w = Writer::new();
    write_value(&mut w, ty, v, false, usmap)?;
    Ok(w.into_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::value::{FName, SoftObjectPath};
    use super::super::usmap::Usmap;

    /// Write a value, read it back through the same schema type, and require
    /// the bytes to be identical on a second write. Comparing bytes rather than
    /// values is deliberate: it is the property the writer actually has to have,
    /// and it does not depend on `PropValue` implementing equality.
    fn round_trip(ty: &PropertyType, v: &PropValue, in_container: bool, names: &[String]) {
        let usmap = Usmap::meteorite().expect("bundled usmap");
        let mut w = Writer::new();
        write_value(&mut w, ty, v, in_container, &usmap).expect("write");
        let first = w.into_bytes();

        let mut r = Reader::new(&first, names);
        let back = read_value(&mut r, ty, &usmap, crate::iostore::object::limits::TOP, in_container).expect("read back");
        assert_eq!(r.o, first.len(), "reader consumed {} of {} bytes for {ty:?}", r.o, first.len());

        let mut w2 = Writer::new();
        write_value(&mut w2, ty, &back, in_container, &usmap).expect("re-write");
        assert_eq!(first, w2.into_bytes(), "value did not survive a round trip: {ty:?} = {v:?}");
    }

    #[test]
    fn an_empty_placeholder_in_a_slot_that_cannot_be_masked_is_refused_on_write() {
        let usmap = Usmap::meteorite_shared().expect("bundled usmap");
        for ty in [PropertyType::Str, PropertyType::Array(Box::new(PropertyType::Int))] {
            let mut w = Writer::new();
            assert!(write_value(&mut w, &ty, &PropValue::Raw(Vec::new()), false, usmap).is_err(), "{ty:?}");
        }
        let mut w = Writer::new();
        assert!(write_value(&mut w, &PropertyType::Unknown(99), &PropValue::Raw(Vec::new()), false, usmap).is_ok());
    }

    #[test]
    fn a_name_is_zero_masked_only_when_it_is_none_not_when_its_index_is_zero() {
        let usmap = Usmap::meteorite_shared().expect("bundled usmap");
        let name = |index, text: &str| PropValue::Name(FName::new(index, 0, text));
        // The package's first name serializes as zeros but is not None.
        assert!(!should_save_as_zero(&PropertyType::Name, &name(0, "Rocket"), usmap));
        // None interned at its real slot serializes as non-zero but is None.
        assert!(should_save_as_zero(&PropertyType::Name, &name(3444, "None"), usmap));
        assert!(should_save_as_zero(&PropertyType::Name, &PropValue::Name(FName::none_placeholder()), usmap));
        assert!(!should_save_as_zero(&PropertyType::Name, &PropValue::Name(FName::new(3444, 2, "None")), usmap));
    }

    /// The signed property types keep their sign.
    ///
    /// `Int8` and `Int16` were read with the unsigned readers and widened, so -1
    /// came back as 255 and -32768 as 32768. A byte-level round trip cannot see
    /// this at all — the writer truncates on the way out, so the same bytes come
    /// back — which is why the assertion is on the decoded value. Whatever reads a
    /// negative number next (an editor row, a comparison, a clamp) gets the number
    /// the file holds, not its two's-complement pattern.
    #[test]
    fn a_signed_byte_or_short_keeps_its_sign() {
        let usmap = Usmap::meteorite().expect("bundled usmap");
        let names: Vec<String> = vec!["None".into()];
        for (ty, bytes, expected) in [
            (PropertyType::Int8, vec![0xFFu8], -1i64),
            (PropertyType::Int8, vec![0x7F], 127),
            (PropertyType::Int8, vec![0x80], -128),
            (PropertyType::Int16, vec![0xFF, 0xFF], -1),
            (PropertyType::Int16, vec![0x00, 0x80], -32768),
            (PropertyType::Int16, vec![0xFF, 0x7F], 32767),
            // The unsigned siblings, unchanged.
            (PropertyType::Byte { enum_name: None }, vec![0xFF], 255),
            (PropertyType::UInt16, vec![0xFF, 0xFF], 65535),
        ] {
            let mut r = Reader::new(&bytes, &names);
            let got = read_value(&mut r, &ty, &usmap, crate::iostore::object::limits::TOP, false).expect("read");
            let PropValue::Int(n) = got else {
                panic!("{ty:?} did not read as an integer: {got:?}");
            };
            assert_eq!(n, expected, "{ty:?} of {bytes:?}");
        }
    }

    /// A float property's bytes come back exactly, signalling NaN included, and
    /// a value no `f32` can hold is refused rather than written as infinity.
    #[test]
    fn a_float_property_keeps_its_bits_and_refuses_an_overflowing_value() {
        let usmap = Usmap::meteorite().expect("bundled usmap");
        let names: Vec<String> = vec!["None".into()];
        for bits in [0x7f80_0001u32, 0xffc0_1234, 0x8000_0000, 0x0000_0001, 0x7f80_0000] {
            let bytes = bits.to_le_bytes();
            let mut r = Reader::new(&bytes, &names);
            let value = read_value(&mut r, &PropertyType::Float, &usmap, crate::iostore::object::limits::TOP, false).expect("read");
            let out = emit_value(&PropertyType::Float, &value, &usmap).expect("write");
            assert_eq!(out, bytes, "{bits:#010x}");
        }
        assert!(emit_value(&PropertyType::Float, &PropValue::Float(1e39), &usmap).is_err());
        assert!(emit_value(&PropertyType::Float, &PropValue::Float(f64::INFINITY), &usmap).is_ok());
    }

    /// UTF-8 and ANSI string properties are a length and that many bytes, with
    /// no terminator; read as an `FString` they grew by a byte on every write.
    #[test]
    fn narrow_string_properties_have_no_terminator_and_round_trip_exactly() {
        let usmap = Usmap::meteorite().expect("bundled usmap");
        let names: Vec<String> = vec!["None".into()];
        let utf8 = "caf\u{e9}";
        let mut bytes = (utf8.len() as i32).to_le_bytes().to_vec();
        bytes.extend_from_slice(utf8.as_bytes());
        let mut ansi = 3i32.to_le_bytes().to_vec();
        ansi.extend_from_slice(&[b'a', 0xe9, b'z']);
        for (ty, bytes, text) in [
            (PropertyType::Utf8Str, bytes, utf8.to_owned()),
            (PropertyType::AnsiStr, ansi, "a\u{e9}z".to_owned()),
        ] {
            let mut r = Reader::new(&bytes, &names);
            let value = read_value(&mut r, &ty, &usmap, crate::iostore::object::limits::TOP, false).expect("read");
            assert_eq!(r.o, bytes.len(), "{ty:?} read past its bytes");
            assert_eq!(value.as_str(), Some(text.as_str()), "{ty:?}");
            assert_eq!(emit_value(&ty, &value, &usmap).expect("write"), bytes, "{ty:?}");
        }
        let negative = (-2i32).to_le_bytes();
        assert!(read_value(&mut Reader::new(&negative, &names), &PropertyType::Utf8Str, &usmap, crate::iostore::object::limits::TOP, false).is_err());
        let wide = PropValue::Str(FStr::new("\u{263a}", false));
        assert!(emit_value(&PropertyType::AnsiStr, &wide, &usmap).is_err());
    }

    #[test]
    fn leaf_values_round_trip() {
        let names: Vec<String> = vec!["None".into(), "Rocket".into(), "Fire".into()];
        let n = |i: u32, num: u32, t: &str| FName::new(i, num, t);

        round_trip(&PropertyType::Bool, &PropValue::Bool(true), false, &names);
        round_trip(&PropertyType::Int, &PropValue::Int(-42), false, &names);
        round_trip(&PropertyType::UInt32, &PropValue::Int(0xDEAD_BEEF), false, &names);
        round_trip(&PropertyType::Int64, &PropValue::Int(i32::MIN as i64), false, &names);
        round_trip(&PropertyType::Float, &PropValue::Float(0.25), false, &names);
        round_trip(&PropertyType::Double, &PropValue::Float(-2.5), false, &names);
        round_trip(&PropertyType::Name, &PropValue::Name(n(1, 5, "Rocket_4")), false, &names);
        round_trip(&PropertyType::Str, &PropValue::Str("SK_Marine".into()), false, &names);
        round_trip(&PropertyType::Object, &PropValue::Object(-6), false, &names);
        round_trip(
            &PropertyType::SoftObject,
            &PropValue::SoftObject(SoftObjectPath {
                package: n(1, 0, "Rocket"),
                asset: n(2, 0, "Fire"),
                sub_path: "Sub".into(),
            }),
            false,
            &names,
        );
        round_trip(
            &PropertyType::Delegate,
            &PropValue::Delegate { object: -3, function: n(2, 0, "Fire") },
            false,
            &names,
        );
        round_trip(
            &PropertyType::MulticastDelegate,
            &PropValue::MulticastDelegate(vec![(1, n(1, 0, "Rocket")), (2, n(2, 0, "Fire"))]),
            false,
            &names,
        );
        round_trip(
            &PropertyType::FieldPath,
            &PropValue::FieldPath { path: vec![n(1, 0, "Rocket")], owner: 9 },
            false,
            &names,
        );
        round_trip(
            &PropertyType::Array(Box::new(PropertyType::Int)),
            &PropValue::Array(vec![PropValue::Int(1), PropValue::Int(2)]),
            false,
            &names,
        );
        round_trip(
            &PropertyType::Set(Box::new(PropertyType::Int)),
            &PropValue::Array(vec![PropValue::Int(7)]),
            false,
            &names,
        );
        round_trip(
            &PropertyType::Map(Box::new(PropertyType::Int), Box::new(PropertyType::Int)),
            &PropValue::Map(vec![(PropValue::Int(1), PropValue::Int(2))]),
            false,
            &names,
        );
        // A natively sized struct goes back byte for byte.
        round_trip(
            &PropertyType::Struct("Guid".into()),
            &PropValue::Native(NativeStruct::decode("Guid", &(0u8..16).collect::<Vec<u8>>()).unwrap()),
            false,
            &names,
        );
    }

    /// A container's delta-serialization prefix must survive, contents and all.
    ///
    /// The count used to be read and its entries dropped, which is invisible
    /// while the count is zero — as it is for all but 5 of the 1,153,836 exports
    /// — and made exactly those 5 unwritable.
    #[test]
    fn container_removals_round_trip() {
        let names: Vec<String> = vec!["None".into()];
        let set = PropertyType::Set(Box::new(PropertyType::Int));
        round_trip(
            &set,
            &PropValue::WithRemovals {
                removals: Some(vec![PropValue::Int(7), PropValue::Int(9)]),
                inner: Box::new(PropValue::Array(vec![PropValue::Int(1)])),
            },
            false,
            &names,
        );
        // `INDEX_NONE` — replace wholesale — is a different instruction from
        // "remove nothing" and must not flatten into it.
        round_trip(
            &set,
            &PropValue::WithRemovals {
                removals: None,
                inner: Box::new(PropValue::Array(vec![PropValue::Int(1)])),
            },
            false,
            &names,
        );
        let map = PropertyType::Map(Box::new(PropertyType::Int), Box::new(PropertyType::Int));
        round_trip(
            &map,
            &PropValue::WithRemovals {
                removals: Some(vec![PropValue::Int(3)]),
                inner: Box::new(PropValue::Map(vec![(PropValue::Int(1), PropValue::Int(2))])),
            },
            false,
            &names,
        );
    }

    /// An empty removal prefix leaves the value unwrapped, so the shape 1,153,831
    /// blocks decode to is exactly what it was before removals were modeled.
    #[test]
    fn an_empty_removal_prefix_does_not_wrap() {
        let usmap = Usmap::meteorite().expect("bundled usmap");
        let ty = PropertyType::Set(Box::new(PropertyType::Int));
        let mut w = Writer::new();
        write_value(&mut w, &ty, &PropValue::Array(vec![PropValue::Int(4)]), false, &usmap)
            .expect("write");
        let bytes = w.into_bytes();
        let mut r = Reader::new(&bytes, &[]);
        let back = read_value(&mut r, &ty, &usmap, crate::iostore::object::limits::TOP, false).expect("read");
        assert!(
            matches!(back, PropValue::Set(ref a) if a.len() == 1),
            "an empty prefix should not produce a wrapper: {back:?}"
        );
    }

    /// An unset optional writes only its four-byte flag, and stays unset.
    #[test]
    fn unset_optional_round_trips() {
        let names: Vec<String> = vec!["None".into()];
        let ty = PropertyType::Optional(Box::new(PropertyType::Int));
        let usmap = Usmap::meteorite().unwrap();
        let mut w = Writer::new();
        write_value(&mut w, &ty, &PropValue::Unset, false, &usmap).unwrap();
        let bytes = w.into_bytes();
        assert_eq!(bytes, [0, 0, 0, 0]);
        let mut r = Reader::new(&bytes, &names);
        assert!(matches!(read_value(&mut r, &ty, &usmap, crate::iostore::object::limits::TOP, false).unwrap(), PropValue::Unset));
    }

    /// A nested reflected struct now writes a real block rather than refusing.
    /// An empty one still has to emit its class's schema length as skips — the
    /// case that is easiest to encode as "nothing at all" and wrong for 62,606
    /// exports.
    #[test]
    fn nested_reflected_struct_writes_its_block() {
        use super::super::value::{BlockLayout, PropertyBlock};
        let usmap = Usmap::meteorite().expect("bundled usmap");
        let schema_len = flattened_schema("Transform", &usmap).unwrap().len();
        let block = PropertyBlock {
            entries: Vec::new(),
            layout: BlockLayout::Unversioned { schema_len: schema_len as u32, leading_empty: 0 },
        };
        let mut w = Writer::new();
        write_value(
            &mut w,
            &PropertyType::Struct("Transform".into()),
            &PropValue::Struct(block),
            false,
            &usmap,
        )
        .expect("an empty nested block is writable");
        assert_eq!(
            w.into_bytes(),
            super::super::block::emit_header(&Default::default(), schema_len).unwrap(),
            "an empty block must still encode its schema length as skips"
        );
    }

    /// A block carrying a schema length that disagrees with the schema it is
    /// written against would emit a silently wrong header, so it is refused.
    #[test]
    fn schema_length_disagreement_is_refused() {
        let usmap = Usmap::meteorite().expect("bundled usmap");
        let mut w = Writer::new();
        let e = write_value(
            &mut w,
            &PropertyType::Struct("Transform".into()),
            &PropValue::Struct(Default::default()),
            false,
            &usmap,
        )
        .unwrap_err();
        // The whole chain, not just the outermost context: the refusal now names
        // the struct on the outside and the length disagreement underneath.
        let e = format!("{e:#}");
        assert!(e.contains("schema"), "unhelpful refusal: {e}");
        assert!(e.contains("Transform"), "refusal does not name the struct: {e}");
    }


    /// An integer that does not fit its slot is refused rather than truncated.
    #[test]
    fn an_integer_wider_than_its_slot_is_refused_rather_than_narrowed() {
        let usmap = Usmap::meteorite().expect("bundled usmap");
        for (ty, n) in [
            (PropertyType::Int8, 300i64),
            (PropertyType::Int8, 200),
            (PropertyType::Byte { enum_name: None }, -1),
            (PropertyType::Int, 1 << 40),
            (PropertyType::UInt32, -1),
            (PropertyType::UInt16, 70_000),
        ] {
            let mut w = Writer::new();
            assert!(write_value(&mut w, &ty, &PropValue::Int(n), false, &usmap).is_err(), "{ty:?} took {n}");
            assert!(super::super::edit::validate_value_for_type(&ty, &PropValue::Int(n)).is_err(), "{ty:?} validated {n}");
        }
        // The edges still go through.
        round_trip(&PropertyType::Int8, &PropValue::Int(-128), false, &[]);
        round_trip(&PropertyType::Byte { enum_name: None }, &PropValue::Int(255), false, &[]);
        round_trip(&PropertyType::UInt32, &PropValue::Int(u32::MAX as i64), false, &[]);
    }

    /// Inside a container a `TEnumAsByte` element is read as an eight-byte
    /// `FName`; writing an integer there would desync every element after it.
    #[test]
    fn an_enum_byte_in_a_container_refuses_an_integer() {
        let usmap = Usmap::meteorite().expect("bundled usmap");
        let ty = PropertyType::Byte { enum_name: Some("EFixture".into()) };
        let mut w = Writer::new();
        let refused = write_value(&mut w, &ty, &PropValue::Int(0), true, &usmap).unwrap_err();
        assert!(format!("{refused}").contains("enum name"), "{refused}");
        // At the top level the same property is a plain byte.
        round_trip(&ty, &PropValue::Int(3), false, &[]);
        round_trip(&ty, &PropValue::Name(FName::none_placeholder()), true, &["None".to_owned()]);
    }

    /// A lazy object pointer is a 16-byte GUID; an `int32` after it must still
    /// read from the right place.
    #[test]
    fn a_lazy_object_pointer_consumes_its_whole_guid() {
        let usmap = Usmap::meteorite().expect("bundled usmap");
        let mut bytes = Vec::new();
        for word in [1u32, 2, 3, 4] {
            bytes.extend(word.to_le_bytes());
        }
        bytes.extend(77i32.to_le_bytes());
        let mut r = Reader::new(&bytes, &[]);
        let lazy = read_value(&mut r, &PropertyType::LazyObject, &usmap, crate::iostore::object::limits::TOP, false).expect("lazy pointer");
        assert!(matches!(lazy, PropValue::Native(NativeStruct::Guid([1, 2, 3, 4]))), "{lazy:?}");
        assert!(matches!(read_value(&mut r, &PropertyType::Int, &usmap, crate::iostore::object::limits::TOP, false).unwrap(), PropValue::Int(77)));
        round_trip(&PropertyType::LazyObject, &lazy, false, &[]);
        let zero = super::super::block::zero_value(&PropertyType::LazyObject);
        super::super::edit::validate_value_for_type(&PropertyType::LazyObject, &zero).expect("the zero is valid");
        round_trip(&PropertyType::LazyObject, &zero, false, &[]);
    }

    /// `SoftObjectPath` is read by its own serializer, never as a property
    /// block; a block built for it is refused instead of written as a header.
    #[test]
    fn a_property_block_for_a_natively_serialized_struct_is_refused() {
        let usmap = Usmap::meteorite().expect("bundled usmap");
        let ty = PropertyType::Struct("SoftObjectPath".into());
        let block = PropValue::Struct(Default::default());
        let mut w = Writer::new();
        assert!(write_value(&mut w, &ty, &block, false, &usmap).is_err());
    }
}
