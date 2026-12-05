//! Recovering schema from *package* bytes rather than the `.usmap`: a
//! `UStruct`-derived export's own `FField` chain, a `UDataTable`'s rows, and a
//! `UFunction`'s Kismet bytecode.

use anyhow::{bail, Context, Result};

use super::archive::{ExportContext, Reader};
use super::limits::{bounded, MAX_DEPTH, MAX_FIELD_COUNT, PREALLOC_CAP};
use super::block::{flattened_schema, read_struct, read_struct_with_schema};
use super::common::native_count;
use super::export::read_uobject_trailer;
use super::usmap::{PropertyType, Usmap, UsmapProperty};
use super::value::PropertyBlock;

/// Strip UE's `_<index>_<32-hex-guid>` decoration from a `UUserDefinedStruct`
/// field name, recovering the author-facing base name (`Head_4_BFCB…` → `Head`).
///
/// Anything else is left alone. Only a map's inner key and value fields end in
/// `_Key`/`_Value`, and those are never named here, so stripping those words
/// only mangled a Blueprint variable that happens to end in them.
pub(super) fn deguid(name: &str) -> String {
    let stripped = name;
    let parts: Vec<&str> = stripped.split('_').collect();
    if parts.len() >= 3 {
        let guid = parts[parts.len() - 1];
        let idx = parts[parts.len() - 2];
        if guid.len() == 32
            && guid.bytes().all(|c| c.is_ascii_hexdigit())
            && !idx.is_empty()
            && idx.bytes().all(|c| c.is_ascii_digit())
        {
            return parts[..parts.len() - 2].join("_");
        }
    }
    stripped.to_string()
}

/// Read one `FField` (a `SerializeSingleField`): its type-name FName, then the
/// common `FProperty` header, then the type-specific tail. Returns
/// `(field_name, PropertyType, array_dim)`, or `None` for the `None`
/// terminator/null field.
pub(super) fn read_single_field(r: &mut Reader) -> Result<Option<(String, PropertyType, u8)>> {
    read_single_field_at(r, 0)
}

/// [`read_single_field`] for a field nested `depth` containers deep. Array,
/// set, map and enum properties each carry a nested field, so a crafted chain
/// of them would otherwise recurse until the stack overflows. UE nests these
/// only a few levels, so anything past [`MAX_DEPTH`] is refused as corrupt.
fn read_single_field_at(
    r: &mut Reader,
    depth: usize,
) -> Result<Option<(String, PropertyType, u8)>> {
    if depth > MAX_DEPTH {
        bail!("FField nesting deeper than {MAX_DEPTH} at offset {}", r.o);
    }
    let type_name = r.name()?;
    if type_name == "None" {
        return Ok(None);
    }
    let field_name = r.name()?;
    let _flags = r.u32()?;
    let array_dim = r.i32()?;
    let _element_size = r.i32()?;
    let _property_flags = r.u64()?;
    let _rep_index = r.u16()?;
    let _rep_notify = r.name()?;
    let _bp_rep_cond = r.u8()?;
    let ty = read_ffield_tail_at(r, &type_name, depth)?;
    // Clamping a misread dimension would shift every later schema index, so a
    // value outside what a static array can be is refused as corrupt.
    let array_dim = u8::try_from(array_dim)
        .ok()
        .filter(|&dim| dim >= 1)
        .with_context(|| format!("implausible ArrayDim {array_dim} for field {field_name}"))?;
    Ok(Some((field_name, ty, array_dim)))
}

/// The `FProperty`-subclass-specific serialized tail, mapped to the [`PropertyType`]
/// the unversioned value reader understands, for a field nested `depth`
/// containers deep; the nested fields it reads are one level deeper.
fn read_ffield_tail_at(r: &mut Reader, type_name: &str, depth: usize) -> Result<PropertyType> {
    Ok(match type_name {
        "BoolProperty" => {
            // FieldSize, ByteOffset, ByteMask, FieldMask, BoolSize, bIsNativeBool.
            r.take(6)?;
            PropertyType::Bool
        }
        "SoftObjectProperty" => {
            r.i32()?; // PropertyClass
            PropertyType::SoftObject
        }
        // `FSoftClassProperty` derives from `FSoftObjectProperty`, so it writes
        // the base `PropertyClass` and then its own `MetaClass`
        // (`PropertySoftClassPtr.cpp`). Reading only one reference desyncs the
        // rest of the field chain.
        "SoftClassProperty" => {
            r.i32()?; // PropertyClass, from FObjectPropertyBase
            r.i32()?; // MetaClass
            PropertyType::SoftObject
        }
        "AssetObjectProperty" => {
            r.i32()?;
            PropertyType::AssetObject
        }
        "ObjectProperty" | "ObjectPtrProperty" => {
            r.i32()?; // PropertyClass
            PropertyType::Object
        }
        // `FClassProperty` (and the pointer variant that derives from it) adds a
        // `MetaClass` after the `FObjectPropertyBase` `PropertyClass`
        // (`PropertyClass.cpp`).
        "ClassProperty" | "ClassPtrProperty" => {
            r.i32()?; // PropertyClass, from FObjectPropertyBase
            r.i32()?; // MetaClass
            PropertyType::Object
        }
        "WeakObjectProperty" => {
            r.i32()?;
            PropertyType::WeakObject
        }
        "LazyObjectProperty" => {
            r.i32()?;
            PropertyType::LazyObject
        }
        "InterfaceProperty" => {
            r.i32()?;
            PropertyType::Interface
        }
        // `FStructProperty` stores only an `FPackageIndex` for the struct it
        // holds, so the *type name* the value reader needs lives outside this
        // export. With a resolver we can name it (and, for a struct that is
        // itself user-defined, carry its whole recovered layout across under a
        // synthetic name); without one the field stays unreadable, which is
        // reported rather than guessed.
        "StructProperty" => {
            let idx = r.i32()?;
            // Unresolved, the name carries the package index, so the error a
            // later read of this field raises says which struct it wanted.
            let name = r
                .resolver
                .and_then(|p| p.struct_name(idx))
                .unwrap_or_else(|| format!("<unresolved struct {idx}>"));
            PropertyType::Struct(name)
        }
        // `FByteProperty::SerializeItem` (PropertyByte.cpp) writes the value as
        // an **`FName`** whenever the property has an enum, and as a raw byte
        // only when `Enum == nullptr`. Discarding the enum reference here made
        // every `TEnumAsByte<E>` inside a container read one byte where the file
        // has an eight-byte name, which desynchronizes the rest of the stream —
        // the next thing read as a property header is whatever the name's second
        // half happened to be. That is what produced "present schema index 5
        // beyond 2 props" on a two-property struct: the schema was right and the
        // cursor was not.
        "ByteProperty" => {
            let idx = r.i32()?;
            // Any non-null enum makes the value a name, resolved or not.
            let enum_name =
                (idx != 0).then(|| r.resolver.and_then(|p| p.struct_name(idx)).unwrap_or_default());
            PropertyType::Byte { enum_name }
        }
        // `FEnumProperty::Serialize` writes `Enum` **before** the underlying
        // property (`EnumProperty.cpp`). Reading them the other way round makes
        // the nested field's type-name FName land on the enum reference — a
        // negative index — which fails the whole chain.
        "EnumProperty" => {
            // The enum is named the way `ByteProperty`'s is. Nothing in the
            // codec reads the name (the value's shape comes from `inner`); an
            // editor uses it to list the enum's options.
            let idx = r.i32()?;
            let enum_name = r.resolver.and_then(|p| p.struct_name(idx)).unwrap_or_default();
            let inner = read_single_field_at(r, depth + 1)?
                .map(|(_, t, _)| t)
                .unwrap_or(PropertyType::Byte { enum_name: None });
            PropertyType::Enum { inner: Box::new(inner), enum_name }
        }
        "ArrayProperty" => {
            let inner = read_single_field_at(r, depth + 1)?
                .map(|(_, t, _)| t)
                .context("ArrayProperty inner missing")?;
            PropertyType::Array(Box::new(inner))
        }
        "SetProperty" => {
            let elem = read_single_field_at(r, depth + 1)?
                .map(|(_, t, _)| t)
                .context("SetProperty element missing")?;
            PropertyType::Set(Box::new(elem))
        }
        "MapProperty" => {
            let key = read_single_field_at(r, depth + 1)?
                .map(|(_, t, _)| t)
                .context("MapProperty key missing")?;
            let val = read_single_field_at(r, depth + 1)?
                .map(|(_, t, _)| t)
                .context("MapProperty value missing")?;
            PropertyType::Map(Box::new(key), Box::new(val))
        }
        "StrProperty" => PropertyType::Str,
        "NameProperty" => PropertyType::Name,
        "TextProperty" => PropertyType::Text,
        "IntProperty" => PropertyType::Int,
        "Int8Property" => PropertyType::Int8,
        "Int16Property" => PropertyType::Int16,
        "Int64Property" => PropertyType::Int64,
        "UInt16Property" => PropertyType::UInt16,
        "UInt32Property" => PropertyType::UInt32,
        "UInt64Property" => PropertyType::UInt64,
        "FloatProperty" => PropertyType::Float,
        "DoubleProperty" => PropertyType::Double,
        "FieldPathProperty" => {
            r.name()?; // PropertyClass FName
            PropertyType::FieldPath
        }
        // The three delegate classes do NOT share a wire format, and collapsing
        // them was worth 45 unreadable widget exports. `FScriptDelegate` is one
        // `(object, FName)` pair; a multicast delegate is a *count* followed by
        // that many pairs (`FMulticastScriptDelegate::Serialize`). Reading a
        // bound-to-nothing multicast as a single pair over-reads its whole
        // payload — and the `.usmap` has kept them apart all along, so this was
        // the recovered path disagreeing with the declared one.
        "DelegateProperty" => {
            r.i32()?; // SignatureFunction
            PropertyType::Delegate
        }
        "MulticastInlineDelegateProperty" | "MulticastSparseDelegateProperty" => {
            r.i32()?; // SignatureFunction
            PropertyType::MulticastDelegate
        }
        other => bail!("unhandled FProperty class '{other}' in FField chain"),
    })
}

/// Extract the serialized Kismet **bytecode blob** of a `UFunction` export.
/// A `UFunction` serializes as a `UStruct`: its reflected property block, the
/// `UObject` trailer, `SuperStruct`, the child array, the `FField` param/local
/// chain, and then the script (`ScriptBytecodeSize`, `ScriptStorageSize` and
/// that many bytes of `SerializeExpr`-encoded bytecode, object and name refs
/// inline). Returns the raw storage bytes for a disassembler to walk.
///
/// This walks that layout exactly, the same way [`read_ustruct_layout`] does,
/// and fails when any part of it does not parse. An earlier version probed a
/// handful of word offsets for the field count and returned the first one that
/// parsed, which handed back a fragment of the script, or a piece of the field
/// chain, as though it were the whole bytecode.
pub fn read_ufunction_script(
    export: &[u8],
    names: &[String],
    usmap: &Usmap,
    object_flags: u32,
    ctx: &ExportContext<'_>,
) -> Result<Vec<u8>> {
    let mut r = Reader::with_ctx(export, names, ctx);
    read_struct(&mut r, "Function", usmap, 0).context("Function property block")?;
    read_uobject_trailer(&mut r, object_flags)?;
    Ok(super::tail_models::StructTail::read(&mut r)?.script)
}

/// `UStruct::SerializeProperties`: an `int32` count and that many `FField`s,
/// as a schema the unversioned property walker can index by.
pub(super) fn read_field_chain(r: &mut Reader) -> Result<Vec<UsmapProperty>> {
    let num = r.i32()?;
    let num = bounded(num, MAX_FIELD_COUNT, "numFields", r.o - 4)? as i32;
    let mut props: Vec<UsmapProperty> = Vec::with_capacity(num as usize);
    // One entry per property, as the `.usmap` stores them: the consumers expand
    // each by its `array_dim`, so pushing the copies here too took N² slots.
    // A static array still occupies `array_dim` consecutive schema slots, so
    // the next property's index is the running slot count, not `i`.
    let mut slot = 0usize;
    for i in 0..num {
        let (name, ty, array_dim) =
            read_single_field(r)?.with_context(|| format!("null field at index {i}"))?;
        let schema_index = u16::try_from(slot)
            .with_context(|| format!("field {i} starts at schema slot {slot}, past u16"))?;
        props.push(UsmapProperty { schema_index, array_dim, name: deguid(&name), ty });
        slot += usize::from(array_dim.max(1));
    }
    Ok(props)
}

pub(super) fn try_read_struct_fields_and_script(r: &mut Reader) -> Result<()> {
    r.struct_fields = Some(read_field_chain(r)?);
    let _bytecode_size = r.i32()?;
    let storage = r.i32()?;
    if !(0..=16_000_000).contains(&storage) {
        bail!("implausible ScriptStorageSize {storage}");
    }
    r.take(storage as usize)?;
    Ok(())
}

/// Recover a `UStruct`-derived export's own property layout (in serialization
/// order, `schema_index` assigned) from its cooked bytes, ready to
/// [`Usmap::register_struct`]. `names` is the owning package's name map.
///
/// This walks `UStruct::Serialize` exactly — property block, `UObject`
/// trailer, `SuperStruct`, `ChildArray`, then `SerializeProperties`. An
/// earlier version probed a few word offsets for the field count instead;
/// that silently accepted a wrong reading whenever the real parse failed,
/// which is precisely how three `FProperty` layout bugs stayed hidden.
pub fn read_userdefined_struct_layout(
    export: &[u8],
    names: &[String],
    usmap: &Usmap,
    object_flags: u32,
    ctx: &ExportContext<'_>,
) -> Result<Vec<UsmapProperty>> {
    Ok(read_ustruct_layout(export, names, usmap, "UserDefinedStruct", object_flags, ctx)?.1)
}

/// The declared field layout of *any* `UStruct`-derived export, plus the
/// `FPackageIndex` of its super.
///
/// `UStruct::Serialize` writes `SuperStruct`, the child array and then the
/// field chain regardless of which subclass it is serializing, so the only
/// thing that varies is the reflected property block that precedes it — which
/// is why this takes the class rather than assuming `UserDefinedStruct`.
///
/// The super matters for a class and not for a user-defined struct: a
/// `UBlueprintGeneratedClass` declares only the properties the Blueprint adds,
/// and the rest of its flattened schema is its parent's. 89,762 of the corpus's
/// 1,243,749 exports have such a class, and none of them could be decoded while
/// this only knew how to read a struct.
pub fn read_ustruct_layout(
    export: &[u8],
    names: &[String],
    usmap: &Usmap,
    class: &str,
    object_flags: u32,
    ctx: &ExportContext<'_>,
) -> Result<(i32, Vec<UsmapProperty>)> {
    let mut r = Reader::with_ctx(export, names, ctx);
    read_struct(&mut r, class, usmap, 0)
        .with_context(|| format!("{class} property block"))?;
    read_uobject_trailer(&mut r, object_flags)?;
    let super_struct = r.i32()?;
    let children = native_count(&mut r, "ChildArray")?;
    r.take(children * 4)?;
    Ok((super_struct, read_field_chain(&mut r)?))
}

/// Decode a cooked `UDataTable`'s rows into `(row key, field→value)` pairs.
/// `row_struct` must already be registered in `usmap` (see
/// [`read_userdefined_struct_layout`] + [`Usmap::register_struct`]).
pub fn read_datatable(
    export: &[u8],
    names: &[String],
    usmap: &Usmap,
    row_struct: &str,
    object_flags: u32,
) -> Result<Vec<(String, PropertyBlock)>> {
    let mut r = Reader::new(export, names);
    // The DataTable's own reflected block (RowStruct ref, import flags, …).
    read_struct(&mut r, "DataTable", usmap, 0).context("DataTable header block")?;
    read_uobject_trailer(&mut r, object_flags)?;
    let flat = flattened_schema(row_struct, usmap)?;
    let num = native_count(&mut r, "DataTable rows")?;
    // The row count comes from the file, so the reservation is capped the way
    // every other speculative one is; the vector still grows to the real count.
    let mut rows = Vec::with_capacity(num.min(PREALLOC_CAP));
    for i in 0..num {
        let key = r.name()?;
        let row = read_struct_with_schema(&mut r, row_struct, &flat, usmap, 0)
            .with_context(|| format!("row {i} ({key})"))?;
        rows.push((key, row));
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One serialized `FField` header naming `type_index` as its class; the
    /// type-specific tail (if any) follows it in the stream.
    fn field_header(out: &mut Vec<u8>, type_index: i32) {
        out.extend_from_slice(&type_index.to_le_bytes()); // type-name FName index
        out.extend_from_slice(&0i32.to_le_bytes()); // FName number
        out.extend_from_slice(&1i32.to_le_bytes()); // field-name FName index
        out.extend_from_slice(&0i32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // flags
        out.extend_from_slice(&1i32.to_le_bytes()); // array_dim
        out.extend_from_slice(&4i32.to_le_bytes()); // element size
        out.extend_from_slice(&0u64.to_le_bytes()); // property flags
        out.extend_from_slice(&0u16.to_le_bytes()); // rep index
        out.extend_from_slice(&2i32.to_le_bytes()); // rep-notify FName index
        out.extend_from_slice(&0i32.to_le_bytes());
        out.push(0); // blueprint replication condition
    }

    fn names() -> Vec<String> {
        ["ArrayProperty", "Field", "None", "IntProperty"].map(String::from).to_vec()
    }

    #[test]
    fn a_shallow_array_of_arrays_still_reads() {
        let mut bytes = Vec::new();
        field_header(&mut bytes, 0);
        field_header(&mut bytes, 0);
        field_header(&mut bytes, 3);
        let names = names();
        let mut r = Reader::new(&bytes, &names);
        let (_, ty, _) = read_single_field(&mut r).expect("reads").expect("a field");
        assert!(matches!(
            ty,
            PropertyType::Array(ref inner) if matches!(**inner, PropertyType::Array(ref i) if matches!(**i, PropertyType::Int))
        ));
        assert_eq!(r.o, bytes.len());
    }

    #[test]
    fn a_hostile_chain_of_nested_arrays_is_refused_rather_than_overflowing_the_stack() {
        let mut bytes = Vec::new();
        for _ in 0..100_000 {
            field_header(&mut bytes, 0);
        }
        field_header(&mut bytes, 3);
        let names = names();
        let mut r = Reader::new(&bytes, &names);
        let err = read_single_field(&mut r).expect_err("nesting this deep is corrupt");
        assert!(format!("{err:#}").contains("nesting"), "{err:#}");
    }

    #[test]
    fn an_array_dim_outside_a_byte_is_refused_rather_than_clamped() {
        let names = names();
        for dim in [0i32, -1, 256] {
            let mut bytes = Vec::new();
            field_header(&mut bytes, 3);
            // array_dim follows the type name, field name and flags.
            bytes[20..24].copy_from_slice(&dim.to_le_bytes());
            let mut r = Reader::new(&bytes, &names);
            assert!(read_single_field(&mut r).is_err(), "ArrayDim {dim}");
        }
    }

    #[test]
    fn an_unresolved_struct_property_names_the_package_index_it_wanted() {
        let names: Vec<String> = ["StructProperty", "Field", "None"].map(String::from).to_vec();
        let mut bytes = Vec::new();
        field_header(&mut bytes, 0);
        bytes.extend_from_slice(&7i32.to_le_bytes());
        let mut r = Reader::new(&bytes, &names);
        let (_, ty, _) = read_single_field(&mut r).expect("reads").expect("a field");
        assert!(matches!(ty, PropertyType::Struct(ref name) if name.contains('7')), "{ty:?}");
    }


    #[test]
    fn a_static_array_field_is_one_entry_whose_slots_push_the_next_index() {
        let names: Vec<String> = ["IntProperty", "Field", "None"].map(String::from).to_vec();
        let mut bytes = 2i32.to_le_bytes().to_vec();
        let mut first = Vec::new();
        field_header(&mut first, 0);
        first[20..24].copy_from_slice(&3i32.to_le_bytes());
        bytes.extend_from_slice(&first);
        field_header(&mut bytes, 0);
        let mut r = Reader::new(&bytes, &names);
        let props = read_field_chain(&mut r).expect("reads");
        assert_eq!(props.len(), 2);
        assert_eq!((props[0].schema_index, props[0].array_dim), (0, 3));
        assert_eq!(props[1].schema_index, 3);
    }

    #[test]
    fn deguid_strips_only_the_user_defined_struct_decoration() {
        assert_eq!(deguid("Head_4_BFCB0A1E2D3C4B5A69788796A5B4C3D2"), "Head");
        assert_eq!(deguid("Input_Key"), "Input_Key");
        assert_eq!(deguid("Speed_Value"), "Speed_Value");
        assert_eq!(deguid("Plain"), "Plain");
    }
}
