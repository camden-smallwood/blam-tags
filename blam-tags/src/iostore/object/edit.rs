//! Changing a decoded export and making the change survive a rebuild.
//!
//! Everything else in this layer is symmetric — read a thing, write the same
//! thing back. Editing is the asymmetric case, and it has one requirement the
//! round-trip path never hits: a value may need a *name that is not in the
//! package yet*. An `FName` is an index into the package's name map, so setting
//! a name property to a new string means growing that map and using the index it
//! comes back with. Handing the writer an `FName` whose index points at nothing
//! is the obvious failure, and a silent one — the index is just a number.

use anyhow::{Context, Result, bail};

use std::sync::Arc;

use super::block::{flattened_schema, zero_value};
use super::structs::{CustomStruct, custom_struct};
use super::native::NativeStruct;
use crate::iostore::object::archive::PackageResolver;
use super::hand_written::{HandWritten, TextHistory, TextValue};
use super::usmap::{PropertyType, Usmap, UsmapProperty};
use super::value::{
    BlockLayout, FName, PropValue, PropertyBlock, PropertyEntry, SchemaSlot, SoftObjectPath,
};
use crate::iostore::package::imports::{
    ImportSlot, ImportTarget, import_package_index, import_slot_of, read_import_slots,
    write_import_slots,
};
use crate::iostore::package::name_map::FNameMap;
use crate::iostore::package::zen::FZenPackageHeader;

/// Resolve `text` against a package's name map, appending it if absent, and
/// return the [`FName`] a property can hold.
///
/// Splitting a trailing `_N` into an instance number is what the engine does
/// when it interns a name, so authoring `Rocket_4` produces base `Rocket` with
/// number 5 — the same bytes the cooker would have written. That is the *right*
/// behavior here, and the opposite of the read path, which keeps whatever
/// split the file already chose rather than re-deriving one.
pub fn intern_name(name_map: &mut FNameMap, text: &str) -> FName {
    let mapped = name_map.store(text);
    FName::new(mapped.index(), mapped.number, text)
}

/// `None` as a name this package can write: interned into its name map, which
/// appends it if the package does not have it yet. Every default that is going
/// to be written takes its `None` from here.
pub fn none_name(name_map: &mut FNameMap) -> FName {
    intern_name(name_map, "None")
}

/// The flattened schema for `class`, from whichever source can supply it.
///
/// `read_struct` and `write_value` both fall back to a layout recovered from the
/// package that *defines* a `UUserDefinedStruct`, because such a struct is in no
/// `.usmap` under any name. The edit helpers consulted only the `.usmap`, so Chimp
/// could read and write a UDS-typed property but not type, list, or default it — and
/// its save path validates every reflected block before writing, which is how an
/// **unedited** package holding one failed to save (the audit's E03c-S1-01).
///
/// Owned rather than borrowed: the resolver hands back a `Vec<UsmapProperty>` that no
/// `.usmap` borrow may point into, and every caller here wants an owned name and
/// type anyway.
pub fn schema_slots(
    class: &str,
    usmap: &Usmap,
    resolver: Option<&dyn PackageResolver>,
) -> Result<Vec<(UsmapProperty, u8)>> {
    if let Ok(flat) = flattened_schema(class, usmap) {
        return Ok(flat.into_iter().map(|(p, i, _)| (p.clone(), i)).collect());
    }
    let fields = resolver
        .and_then(|package| package.struct_layout(class))
        .with_context(|| format!("no .usmap schema for struct {class}"))?;
    Ok(fields
        .iter()
        .flat_map(|f| (0..f.array_dim.max(1)).map(move |i| (f.clone(), i)))
        .collect())
}

/// Resolve the declared type for an entry in a decoded property block.
///
/// The value alone is deliberately insufficient: every integer width and enum
/// collapses to [`PropValue::Int`], object flavours share one representation,
/// and an empty container carries no element from which an editor could infer
/// its type.  Editors should use this before choosing a widget or constructing
/// a new container element.
pub fn property_type_for_slot(
    class: &str,
    slot: SchemaSlot,
    usmap: &Usmap,
) -> Result<PropertyType> {
    property_type_for_slot_with(class, slot, usmap, None)
}

/// [`property_type_for_slot`] with the package resolver that supplies a
/// user-defined struct's layout.
pub fn property_type_for_slot_with(
    class: &str,
    slot: SchemaSlot,
    usmap: &Usmap,
    resolver: Option<&dyn PackageResolver>,
) -> Result<PropertyType> {
    let flat = schema_slots(class, usmap, resolver)?;
    slot_type(class, &flat, slot).cloned()
}

/// The declared type of `slot` in `class`'s schema, already flattened (by
/// [`schema_slots`], or by [`flattened_schema`] with its names dropped).
///
/// The rule [`property_type_for_slot_with`] applies, for a caller that types
/// many slots of one class and so flattens once rather than per slot. Refuses
/// a slot past the schema's end, and one whose static-array index is not the
/// schema's.
pub fn slot_type<'a, P: std::borrow::Borrow<UsmapProperty>>(
    class: &str,
    flat: &'a [(P, u8)],
    slot: SchemaSlot,
) -> Result<&'a PropertyType> {
    let (property, array_index) = flat
        .get(slot.index as usize)
        .ok_or_else(|| anyhow::anyhow!("class {class} has no schema slot {}", slot.index))?;
    if *array_index != slot.array_index {
        bail!(
            "class {class} schema slot {} is static-array index {}, not {}",
            slot.index,
            array_index,
            slot.array_index
        );
    }
    Ok(&property.borrow().ty)
}

/// Every editable reflected slot declared for a class, in serialized schema
/// order. This is the authoritative catalog an editor should use when it
/// offers to materialize a cooker-omitted property or static-array element.
pub fn editable_schema_slots(
    class: &str,
    usmap: &Usmap,
) -> Result<Vec<(String, SchemaSlot, PropertyType)>> {
    editable_schema_slots_with(class, usmap, None)
}

/// [`editable_schema_slots`] with the package resolver that supplies a
/// user-defined struct's layout. Without it, an editor offered no slots at all for
/// a UDS-typed property, so nothing in it was editable.
pub fn editable_schema_slots_with(
    class: &str,
    usmap: &Usmap,
    resolver: Option<&dyn PackageResolver>,
) -> Result<Vec<(String, SchemaSlot, PropertyType)>> {
    let flat = schema_slots(class, usmap, resolver)?;
    Ok(flat
        .iter()
        .enumerate()
        .map(|(index, (property, array_index))| {
            (
                property.name.to_string(),
                SchemaSlot {
                    index: index as u32,
                    array_index: *array_index,
                    zero_masked: false,
                },
                property.ty.clone(),
            )
        })
        .collect())
}

/// Construct the canonical editable default for a declared property type.
///
/// This differs from the private zero-mask helper for destructor-bearing
/// values: those can never be zero-masked, but an editor still needs a valid
/// empty string/container/reference when the user adds an element.  Unknown
/// property kinds are refused rather than represented by invented bytes.
///
/// A default that holds a name (an `FName` property, an enum inside a container,
/// a delegate's function) holds `None` interned into `names`: an `FName` is an
/// index into the package's name map, and index 0 is whatever the package put
/// there, not `NAME_None`.
pub fn default_value_for_type(
    ty: &PropertyType,
    usmap: &Usmap,
    names: &mut FNameMap,
) -> Result<PropValue> {
    default_value_for_type_in(ty, usmap, false, names)
}

/// [`default_value_for_type`] with the reader's `in_container` flag.
///
/// Not decoration: an `EnumProperty`, or a `ByteProperty` naming an enum, is a raw
/// integer at the top of a property block and an `FName` inside an array, set, map
/// or struct. Defaulting either of them at container depth to `Int(0)` handed the
/// writer a shape it refuses outright ("expected an enum name in a container"), so
/// adding an element to an array of enums failed before it wrote anything.
pub fn default_value_for_type_in(
    ty: &PropertyType,
    usmap: &Usmap,
    in_container: bool,
    names: &mut FNameMap,
) -> Result<PropValue> {
    default_value_for_type_in_with(ty, usmap, in_container, None, names)
}

/// As [`default_value_for_type_in`], with the package resolver that supplies a
/// user-defined struct's layout — without it, an editor cannot add an element to an
/// array of them, because there is no schema to size the empty block from.
pub fn default_value_for_type_in_with(
    ty: &PropertyType,
    usmap: &Usmap,
    in_container: bool,
    resolver: Option<&dyn PackageResolver>,
    names: &mut FNameMap,
) -> Result<PropValue> {
    Ok(match ty {
        PropertyType::Bool
        | PropertyType::Int
        | PropertyType::Int8
        | PropertyType::Int16
        | PropertyType::Int64
        | PropertyType::UInt16
        | PropertyType::UInt32
        | PropertyType::UInt64
        | PropertyType::Float
        | PropertyType::Double
        | PropertyType::Object
        | PropertyType::Interface
        | PropertyType::WeakObject
        | PropertyType::LazyObject => zero_value(ty),
        PropertyType::Name => PropValue::Name(none_name(names)),
        PropertyType::Byte { .. } | PropertyType::Enum { .. } => {
            if in_container && names_an_enum(ty) {
                PropValue::Name(none_name(names))
            } else {
                zero_value(ty)
            }
        }
        // `FAssetObjectProperty` serializes exactly like a soft object reference —
        // the reader and writer here share one arm for the two — so defaulting it
        // to `Object(0)` asked the writer for an arm it does not have. The new
        // element did not merely differ from the shipped value: it failed to write.
        PropertyType::AssetObject => PropValue::SoftObject(SoftObjectPath::default()),
        PropertyType::Str | PropertyType::Utf8Str | PropertyType::AnsiStr => {
            PropValue::Str(Default::default())
        }
        PropertyType::SoftObject => PropValue::SoftObject(SoftObjectPath::default()),
        PropertyType::Array(_) => PropValue::Array(Vec::new()),
        PropertyType::Set(_) => PropValue::Set(Vec::new()),
        PropertyType::Map(_, _) => PropValue::Map(Vec::new()),
        PropertyType::Delegate => PropValue::Delegate {
            object: 0,
            function: none_name(names),
        },
        PropertyType::MulticastDelegate => PropValue::MulticastDelegate(Vec::new()),
        PropertyType::FieldPath => PropValue::FieldPath {
            path: Vec::new(),
            owner: 0,
        },
        PropertyType::Optional(_) => PropValue::Unset,
        PropertyType::Text => PropValue::HandWritten(HandWritten::Text(TextValue {
            flags: 0,
            history: TextHistory::None {
                culture_invariant: None,
            },
        })),
        // A struct with its own serializer is not a reflected block. Building one
        // anyway is worse than refusing: `write_value` emits an unversioned header
        // against the `.usmap` schema where the custom serializer belongs, so the
        // bytes parse as something else entirely and the validator, which agreed,
        // said nothing.
        PropertyType::Struct(name) => match custom_struct(name) {
            Some(CustomStruct::SoftPath) => PropValue::SoftObject(SoftObjectPath::default()),
            Some(CustomStruct::TagContainer) => PropValue::Array(Vec::new()),
            Some(CustomStruct::Modelled) => {
                bail!(
                    "{name} has its own serializer, so no default can be authored for it; \
                     keep it read-only"
                );
            }
            Some(CustomStruct::Fixed(_)) => zero_value(ty),
            None => {
                // The `.usmap`, the `Blam…TagDataAsset` base, or the package that
                // defines a user-defined struct — the same three sources the reader
                // and writer use, so a default can be authored for anything they can
                // read.
                let slots = schema_slots(name, usmap, resolver)?;
                PropValue::Struct(PropertyBlock {
                    entries: Vec::new(),
                    layout: BlockLayout::Unversioned {
                        schema_len: slots.len() as u32,
                        leading_empty: 0,
                    },
                })
            }
        },
        PropertyType::Unknown(kind) => {
            bail!("USMAP property kind {kind} is unknown, so no default can be authored for it; keep it read-only")
        }
    })
}

/// Whether this type's representation depends on how deep it sits: a
/// `ByteProperty`/`EnumProperty` naming an enum is an `FName` in a container and a
/// raw integer at the top of a block.
fn names_an_enum(ty: &PropertyType) -> bool {
    matches!(
        ty,
        PropertyType::Byte {
            enum_name: Some(_)
        } | PropertyType::Enum { .. }
    )
}

/// Check that an edited value still has the representation required by its
/// declared type.  Writers perform the final byte-level validation; this gives
/// UI callers a cheap, deterministic error before they mark a document dirty.
///
/// Top level: an enum property in a property block is a raw integer. Use
/// [`validate_value_for_type_in`] for anything nested, where the representation
/// changes — this is the check Chimp runs over every reflected block before it
/// writes, and it used to reject shapes the reader produces as a matter of course,
/// so an *unedited* package could refuse to save.
pub fn validate_value_for_type(ty: &PropertyType, value: &PropValue) -> Result<()> {
    validate_value_for_type_in(ty, value, false)
}

/// [`validate_value_for_type`] with the reader's `in_container` flag, so a value
/// nested in an array, set or map is checked against the representation the reader
/// produced *at that depth*.
pub fn validate_value_for_type_in(
    ty: &PropertyType,
    value: &PropValue,
    in_container: bool,
) -> Result<()> {
    use PropertyType as T;
    let valid = match (ty, value) {
        (T::Bool, PropValue::Bool(_)) => true,
        // Inside a container an enum-naming byte is read and written as an
        // `FName`; an integer there is what the writer refuses.
        (T::Byte { enum_name: Some(_) }, PropValue::Int(_)) if in_container => false,
        // The writer refuses a value its slot cannot hold, so the editor gets
        // the same answer here, before anything is written.
        (
            T::Byte { .. }
            | T::Int
            | T::UInt64
            | T::UInt32
            | T::UInt16
            | T::Int64
            | T::Int16
            | T::Int8,
            PropValue::Int(n),
        ) => {
            if !super::property::int_fits(ty, *n) {
                bail!("{n} is out of range for a {ty:?} property");
            }
            true
        }
        // A byte or enum property inside a container goes out *by name*; the
        // reader produces `Name` there (property.rs), and the validator used to
        // demand the integer, so an untouched `TArray<enum>` failed to save.
        (T::Byte { enum_name: Some(_), .. }, PropValue::Name(_)) if in_container => true,
        (T::Enum { inner, .. }, PropValue::Name(_)) if in_container => true,
        (T::Enum { inner, .. }, value) => {
            if in_container {
                false
            } else {
                return validate_value_for_type_in(inner, value, false);
            }
        }
        // The writer refuses a finite value an `f32` cannot hold rather than
        // writing infinity, so the editor hears it first.
        (T::Float, PropValue::Float(f)) => {
            if f.is_finite() && (*f as f32).is_infinite() {
                bail!("{f} is out of range for a float property");
            }
            true
        }
        (T::Double, PropValue::Float(_)) => true,
        (T::Name, PropValue::Name(_)) => true,
        (T::Str | T::Utf8Str | T::AnsiStr, PropValue::Str(_)) => true,
        (T::Object | T::Interface | T::WeakObject, PropValue::Object(_)) => true,
        // A lazy pointer is its 16-byte object GUID, not a package index.
        (T::LazyObject, PropValue::Native(NativeStruct::Guid(_))) => true,
        // `FAssetObjectProperty` is read and written as a soft reference, so that
        // is the shape it holds; `Object` is accepted too because the editor offers
        // it and the writer takes it for the other object flavours.
        (T::AssetObject, PropValue::Object(_) | PropValue::SoftObject(_)) => true,
        (T::SoftObject, PropValue::SoftObject(_)) => true,
        (T::Array(inner), PropValue::Array(values)) | (T::Set(inner), PropValue::Set(values)) => {
            for item in values {
                validate_value_for_type_in(inner, item, true)?;
            }
            true
        }
        (T::Map(key, item), PropValue::Map(values)) => {
            for (k, v) in values {
                validate_value_for_type_in(key, k, true)?;
                validate_value_for_type_in(item, v, true)?;
            }
            true
        }
        (T::Array(_) | T::Set(_) | T::Map(_, _), PropValue::WithRemovals { removals, inner }) => {
            // The removals are written too: a set's removed elements, or a map's
            // removed keys, each in that element's container representation.
            let removed = match ty {
                T::Set(element) => Some(element),
                T::Map(key, _) => Some(key),
                _ => None,
            };
            if let Some(removed) = removed {
                for value in removals.keys() {
                    validate_value_for_type_in(removed, value, true)?;
                }
            }
            return validate_value_for_type_in(ty, inner, in_container);
        }
        (T::Struct(name), value) => struct_value_matches(name, value),
        (T::Text, PropValue::HandWritten(HandWritten::Text(_))) => true,
        (T::Delegate, PropValue::Delegate { .. }) => true,
        (T::MulticastDelegate, PropValue::MulticastDelegate(_)) => true,
        (T::FieldPath, PropValue::FieldPath { .. }) => true,
        (T::Optional(_), PropValue::Unset) => true,
        (T::Optional(inner), value) => {
            return validate_value_for_type_in(inner, value, in_container);
        }
        (T::Unknown(_), PropValue::Raw(_)) => true,
        _ => false,
    };
    if valid {
        Ok(())
    } else {
        bail!("value {value:?} does not match declared property type {ty:?}")
    }
}

/// Whether `value` is a representation this crate reads or writes for a
/// `StructProperty` of `name`.
///
/// The old rule was "`Struct`, `Native` or `HandWritten`", which disagreed with the
/// reader in four places it could not see: `SoftObjectPath` and `SoftClassPath`
/// decode as a soft reference, `GameplayTagContainer` as an array of names, a
/// `hand_written` type as whatever its own model produces, and an undecodable
/// block as `Raw` — the shape `block.rs` falls back to and the writer preserves
/// verbatim. Chimp validates every reflected block before writing, so a package
/// holding any of them refused to save untouched.
fn struct_value_matches(name: &str, value: &PropValue) -> bool {
    match value {
        // Preserving bytes is always valid: the writer emits them unchanged, and
        // the reader falls back to `Raw` for a block it cannot decode.
        PropValue::Raw(_) => true,
        // A property block only for a struct the reader reads as one: the
        // writer refuses a block for a struct with its own serializer. An
        // empty block is still accepted, because that is what a zero-masked
        // slot reads as, and a masked slot is re-masked rather than written.
        PropValue::Struct(block) => custom_struct(name).is_none() || block.entries.is_empty(),
        // Only under a name that reads as this layout or shape: the writer
        // refuses any other, and a size-only check let `LinearColor` pass
        // under `Vector2D`, both sixteen bytes.
        PropValue::Native(native) => native.layout_matches(name),
        PropValue::HandWritten(hand_written) => hand_written.accepts(name),
        PropValue::SoftObject(_) => matches!(custom_struct(name), Some(CustomStruct::SoftPath)),
        PropValue::Array(_) => {
            matches!(custom_struct(name), Some(CustomStruct::TagContainer))
        }
        _ => false,
    }
}

/// Set a property, **inserting it when the block does not carry it**.
///
/// The cooker omits any property whose value equals its class default
/// (`IsDefault`, UnversionedPropertySerialization.cpp:989), so a large share of
/// a class's schema is simply absent from any given export. Without this, those
/// properties are uneditable — which is most of them, and exactly the ones a
/// user is likely to want to change *away* from the default.
///
/// Inserting one is not the same as reproducing what the cooker would write.
/// Deciding to omit a property needs the class default object, which cooked
/// data does not carry, so a property set to its default value is written out
/// longhand where the cooker would have dropped it. The engine loads both to the
/// same value; only byte-identity with the cooker is lost, and a mod does not
/// need that.
///
/// Entries are kept in ascending schema order, which
/// `write_block` requires — `FUnversionedHeaderBuilder`
/// walks the schema forwards and cannot express going back.
pub fn set_property(
    block: &mut PropertyBlock,
    class: &str,
    property: &str,
    value: PropValue,
    usmap: &Usmap,
) -> Result<()> {
    set_property_slot(block, class, property, 0, value, usmap)
}

/// As [`set_property`], but for one slot of a static array.
pub fn set_property_slot(
    block: &mut PropertyBlock,
    class: &str,
    property: &str,
    array_index: u8,
    value: PropValue,
    usmap: &Usmap,
) -> Result<()> {
    set_property_slot_with(block, class, property, array_index, value, usmap, None)
}

/// [`set_property_slot`] with the package resolver that supplies a user-defined
/// struct's layout.
pub fn set_property_slot_with(
    block: &mut PropertyBlock,
    class: &str,
    property: &str,
    array_index: u8,
    value: PropValue,
    usmap: &Usmap,
    resolver: Option<&dyn PackageResolver>,
) -> Result<()> {
    let flat = schema_slots(class, usmap, resolver)?;
    let schema_index = flat
        .iter()
        .position(|(p, slot)| *p.name == *property && *slot == array_index)
        .with_context(|| {
            if array_index == 0 {
                format!("class {class} has no property {property}")
            } else {
                format!("class {class} has no property {property}[{array_index}]")
            }
        })? as u32;

    // The block records the schema it was read against; a property beyond it
    // would produce a header the loader walks off the end of.
    let BlockLayout::Unversioned { schema_len, .. } = block.layout;
    if schema_index >= schema_len {
        bail!(
            "{property} is schema index {schema_index} but the block was read against a \
             {schema_len}-property schema"
        );
    }

    match block
        .entries
        .iter_mut()
        .find(|e| e.slot.is_some_and(|s| s.index == schema_index))
    {
        Some(entry) => {
            // The mask flag is left as read. It records whether the cooker
            // found this property maskable, which for most types nothing else
            // can tell; the writer combines it with the new value's zero-ness,
            // so a non-zero value goes out longhand on its own and a value set
            // back to zero is masked again, as the cooker had it.
            entry.value = value;
        }
        None => {
            let at = block
                .entries
                .iter()
                .position(|e| e.slot.is_some_and(|s| s.index > schema_index))
                .unwrap_or(block.entries.len());
            block.entries.insert(
                at,
                PropertyEntry {
                    name: Arc::from(property),
                    value,
                    slot: Some(SchemaSlot {
                        index: schema_index,
                        array_index,
                        // Never masked: this property was absent, so the file
                        // has no opinion, and writing it longhand is the safe
                        // encoding for every type.
                        zero_masked: false,
                    }),
                },
            );
        }
    }
    Ok(())
}

/// Remove a property from a block, returning whether it was there.
///
/// The engine then falls back to the class default for it, which is what the
/// cooker's own omission means.
///
/// Every entry with that name goes, so for a static array (`Thing[N]`) this
/// removes all of its slots, not one; [`set_property_slot`] is the per-slot
/// setter, and a single slot is removed by retaining on its
/// [`SchemaSlot::array_index`].
pub fn remove_property(block: &mut PropertyBlock, property: &str) -> bool {
    let before = block.entries.len();
    block.entries.retain(|e| &*e.name != property);
    block.entries.len() != before
}

/// Set a property to a name, interning it into the package's name map.
///
/// Inserts the property when the block does not carry it, like
/// [`set_property`].
pub fn set_name_property(
    block: &mut PropertyBlock,
    class: &str,
    name_map: &mut FNameMap,
    property: &str,
    text: &str,
    usmap: &Usmap,
) -> Result<()> {
    // Interning appends to the package's name map for good, so the slot is
    // resolved first: a refused property must leave the map as it was.
    set_property(block, class, property, PropValue::Name(FName::none_placeholder()), usmap)?;
    let value = PropValue::Name(intern_name(name_map, text));
    set_property(block, class, property, value, usmap)
}

/// Set a property to a string value.
///
/// An `FString` is stored inline rather than through the name map, so unlike
/// [`set_name_property`] this needs nothing from the package.
pub fn set_string_property(
    block: &mut PropertyBlock,
    class: &str,
    property: &str,
    text: &str,
    usmap: &Usmap,
) -> Result<()> {
    set_property(block, class, property, PropValue::Str(text.into()), usmap)
}

/// Repoint an object property at a different package, adjusting the package's
/// import structures to match.
///
/// This is what "rebind this tag to a different Blueprint" is: `AssetReference`
/// on a Campaign Evolved tag wrapper holds an `FPackageIndex` into the import
/// map, and the map does not name a package — three parallel arrays behind it
/// do. Setting the property alone would leave it pointing at whatever the old
/// slot still says.
///
/// `block` must be the package's **only** export's block, or at least every
/// block that can reference an import, because deciding whether a slot may be
/// rewritten in place means knowing whether anything else points at it. For a CE
/// tag wrapper that is exactly satisfied: all 12,291 have precisely one export.
///
/// A slot referenced only by this property is retargeted in place, keeping the
/// import map's length and slot order — which is what lets every other
/// `FPackageIndex` in the payload stay valid. A slot something *else* also
/// points at gets a new slot appended instead, because rewriting it would
/// silently repoint the other reference too.
pub fn set_object_property(
    header: &mut FZenPackageHeader,
    block: &mut PropertyBlock,
    property: &str,
    target: ImportTarget,
    class: &str,
    usmap: &Usmap,
) -> Result<()> {
    // Absent is the normal case, not an error: the cooker omits any property
    // equal to its class default, and a tag that binds nothing has no
    // `AssetReference` at all. Refusing here made "give this tag an actor"
    // impossible for exactly the tags that need it most.
    //
    // Nothing is changed until everything that can fail has: the import map is
    // read first, and an inserted property is taken back out if the map then
    // cannot be written.
    let mut slots = read_import_slots(header)?;
    // The value written is an `FPackageIndex`, which only an object reference
    // holds. Without this check a property of any other type was inserted as
    // an object index (insertion takes whatever value it is given) and then
    // written over with the import slot, giving the writer a value its slot
    // cannot carry.
    let declared = schema_slots(class, usmap, None)?
        .into_iter()
        .find(|(p, _)| *p.name == *property)
        .map(|(p, _)| p.ty)
        .with_context(|| format!("class {class} has no property {property}"))?;
    if !matches!(
        declared,
        PropertyType::Object | PropertyType::Interface | PropertyType::WeakObject
    ) {
        bail!("{property} is not an object reference (it is declared {declared:?})");
    }
    let inserted = !block.entries.iter().any(|e| &*e.name == property);
    if inserted {
        set_property(block, class, property, PropValue::Object(0), usmap)
            .with_context(|| format!("inserting {property}"))?;
    }
    let Some(entry) = block.entries.iter().position(|e| &*e.name == property) else {
        bail!("the block has no property named {property}");
    };
    let current = match block.entries[entry].value.unwrapped() {
        PropValue::Object(index) => *index,
        other => bail!("{property} is not an object reference (it is {other:?})"),
    };

    let slot = match import_slot_of(current) {
        // Already an import, and nothing else uses it: retarget in place, so
        // the import map keeps its length and every other index stays valid.
        Some(slot)
            if slot < slots.len()
                && matches!(slots[slot], ImportSlot::Package(_))
                && count_object_references(block, current) == 1 =>
        {
            slots[slot] = ImportSlot::Package(target);
            slot
        }
        // Null, an export, out of range, or a slot shared with another
        // reference — take a fresh slot rather than disturb anything.
        _ => {
            slots.push(ImportSlot::Package(target));
            slots.len() - 1
        }
    };

    if let Err(error) = write_import_slots(header, &slots) {
        if inserted {
            block.entries.retain(|e| &*e.name != property);
        }
        return Err(error);
    }
    block.entries[entry].value = PropValue::Object(import_package_index(slot));
    Ok(())
}

/// How many object references in `block`, at any depth, name `package_index`.
///
/// Nested on purpose: `CookedAssetsReferencedByTag` is an array of references,
/// so a top-level-only count would report zero for exactly the properties most
/// likely to share a slot.
pub fn count_object_references(block: &PropertyBlock, package_index: i32) -> usize {
    let mut count = 0;
    block.visit_object_refs(&mut |index| count += usize::from(index == package_index));
    count
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iostore::object::block::emit_block;
    use crate::iostore::object::export::read_export_struct_len;
    use crate::iostore::object::usmap::{PropertyType, UsmapProperty};
    use crate::iostore::package::name_map::EMappedNameType;

    #[test]
    fn a_set_removal_of_the_wrong_element_type_fails_validation() {
        let ty = PropertyType::Set(Box::new(PropertyType::Int));
        let with = |removal: PropValue| PropValue::WithRemovals {
            removals: crate::iostore::object::value::Removals::Keys(vec![removal]),
            inner: Box::new(PropValue::Set(vec![PropValue::Int(1)])),
        };
        assert!(validate_value_for_type(&ty, &with(PropValue::Int(2))).is_ok());
        assert!(validate_value_for_type(&ty, &with(PropValue::Float(2.0))).is_err());
    }

    #[test]
    fn a_refused_name_property_leaves_the_name_map_untouched() {
        let usmap = probe();
        let mut block = PropertyBlock::default();
        let mut map = FNameMap::create_from_names(EMappedNameType::Package, vec!["None".into()]);
        let result = set_name_property(&mut block, "InsertProbe", &mut map, "NoSuchProperty", "Typed", &usmap);
        assert!(result.is_err());
        assert_eq!(map.len(), 1);
    }

    /// Repointing an object property allocates an import slot and stores its
    /// index; asking the same of a property that is not an object reference is
    /// refused before the import map or the block changes.
    #[test]
    fn set_object_property_repoints_an_object_and_refuses_any_other_type() {
        use crate::iostore::container::header::EIoContainerHeaderVersion;
        use crate::iostore::package::ue_types::EIoStoreTocVersion;
        use std::io::Cursor;

        let package = include_bytes!("../../../tests/fixtures/ce/leading-empty.uasset");
        let mut header = FZenPackageHeader::deserialize(
            &mut Cursor::new(&package[..]),
            None,
            EIoStoreTocVersion::ReplaceIoChunkHashWithIoHash,
            EIoContainerHeaderVersion::SoftPackageReferences,
            None,
        )
        .expect("parse fixture package");
        let mut usmap = Usmap::meteorite().expect("bundled usmap");
        usmap.register_struct(
            "ObjectReferenceProbe",
            None,
            vec![
                UsmapProperty { schema_index: 0, array_dim: 1, name: "Target".into(), ty: PropertyType::Object },
                UsmapProperty { schema_index: 1, array_dim: 1, name: "Label".into(), ty: PropertyType::Name },
            ],
        );
        let mut block = PropertyBlock {
            layout: BlockLayout::Unversioned { schema_len: 2, leading_empty: 0 },
            ..Default::default()
        };
        let target = ImportTarget {
            package: "/Game/Probe/BP_Probe".to_owned(),
            object_hash: 0x1234_5678,
        };
        let before = read_import_slots(&header).expect("fixture import slots");

        let refused = set_object_property(
            &mut header,
            &mut block,
            "Label",
            target.clone(),
            "ObjectReferenceProbe",
            &usmap,
        );
        assert!(refused.is_err(), "a name property took an import index");
        assert!(block.entries.is_empty(), "the refused edit left an entry behind");
        assert_eq!(read_import_slots(&header).expect("slots"), before);

        set_object_property(&mut header, &mut block, "Target", target.clone(), "ObjectReferenceProbe", &usmap)
            .expect("repoint an object property");
        let slots = read_import_slots(&header).expect("slots after the edit");
        let Some(PropValue::Object(index)) = block.get("Target") else {
            panic!("Target is not an object reference: {:?}", block.get("Target"));
        };
        let slot = import_slot_of(*index).expect("Target names an import");
        assert_eq!(slots.get(slot), Some(&ImportSlot::Package(target)));
    }

    /// A three-property class, so a block can plausibly be missing the middle
    /// one — which is the case the cooker actually produces.
    fn probe() -> Usmap {
        let mut usmap = Usmap::meteorite().expect("bundled usmap");
        usmap.register_struct(
            "InsertProbe",
            None,
            vec![
                UsmapProperty {
                    schema_index: 0,
                    array_dim: 1,
                    name: "First".into(),
                    ty: PropertyType::Int,
                },
                UsmapProperty {
                    schema_index: 1,
                    array_dim: 1,
                    name: "Middle".into(),
                    ty: PropertyType::Int,
                },
                UsmapProperty {
                    schema_index: 2,
                    array_dim: 1,
                    name: "Last".into(),
                    ty: PropertyType::Int,
                },
            ],
        );
        usmap
    }

    /// A property the cooker omitted — because its value equalled the class
    /// default — must still be settable. Most of a class's schema is absent
    /// from any given export, and those are exactly the properties a user wants
    /// to change away from the default.
    #[test]
    fn a_property_the_block_never_had_can_be_inserted() {
        let usmap = probe();
        // First and Last present, Middle absent: skip 0/value 1, skip 1/value 1.
        let mut export = Vec::new();
        export.extend_from_slice(&(1u16 << 9).to_le_bytes());
        export.extend_from_slice(&(((1u16) << 9) | 0x0100 | 1).to_le_bytes());
        export.extend_from_slice(&11i32.to_le_bytes());
        export.extend_from_slice(&33i32.to_le_bytes());

        let (mut block, used) =
            read_export_struct_len(&export, &[], &usmap, "InsertProbe").expect("decode");
        assert_eq!(used, export.len());
        assert_eq!(block.len(), 2, "the fixture should start without Middle");
        assert!(block.get("Middle").is_none());

        set_property(
            &mut block,
            "InsertProbe",
            "Middle",
            PropValue::Int(22),
            &usmap,
        )
        .expect("insert");

        let out = emit_block("InsertProbe", &block, &usmap).expect("emit");
        let (back, _) = read_export_struct_len(&out, &[], &usmap, "InsertProbe").expect("re-read");
        assert!(matches!(back.get("First"), Some(PropValue::Int(11))));
        assert!(
            matches!(back.get("Middle"), Some(PropValue::Int(22))),
            "the inserted property is missing"
        );
        assert!(matches!(back.get("Last"), Some(PropValue::Int(33))));
    }

    /// Entries must stay in ascending schema order — `FUnversionedHeaderBuilder`
    /// walks the schema forwards and cannot express going back, so an
    /// out-of-order insert would emit a header describing different properties
    /// than the values that follow it.
    #[test]
    fn setting_a_masked_property_keeps_the_evidence_that_it_may_be_masked() {
        let usmap = probe();
        let mut block = PropertyBlock {
            entries: vec![PropertyEntry {
                name: Arc::from("First"),
                value: PropValue::Int(0),
                slot: Some(SchemaSlot { index: 0, array_index: 0, zero_masked: true }),
            }],
            layout: BlockLayout::Unversioned {
                schema_len: 3,
                leading_empty: 0,
            },
        };
        set_property(&mut block, "InsertProbe", "First", PropValue::Int(0), &usmap).unwrap();
        assert!(block.entries[0].slot.is_some_and(|slot| slot.zero_masked));
    }

    #[test]
    fn an_inserted_property_lands_in_schema_order() {
        let usmap = probe();
        let mut block = PropertyBlock {
            entries: Vec::new(),
            layout: BlockLayout::Unversioned {
                schema_len: 3,
                leading_empty: 0,
            },
        };
        // Deliberately inserted out of order.
        set_property(&mut block, "InsertProbe", "Last", PropValue::Int(3), &usmap).unwrap();
        set_property(
            &mut block,
            "InsertProbe",
            "First",
            PropValue::Int(1),
            &usmap,
        )
        .unwrap();
        set_property(
            &mut block,
            "InsertProbe",
            "Middle",
            PropValue::Int(2),
            &usmap,
        )
        .unwrap();

        let order: Vec<u32> = block
            .entries
            .iter()
            .map(|e| e.slot.unwrap().index)
            .collect();
        assert_eq!(order, vec![0, 1, 2], "entries are not in schema order");

        let out = emit_block("InsertProbe", &block, &usmap).expect("emit");
        let (back, _) = read_export_struct_len(&out, &[], &usmap, "InsertProbe").expect("re-read");
        assert!(matches!(back.get("First"), Some(PropValue::Int(1))));
        assert!(matches!(back.get("Middle"), Some(PropValue::Int(2))));
        assert!(matches!(back.get("Last"), Some(PropValue::Int(3))));
    }

    /// Setting a property the class does not declare is a caller bug, not
    /// something to invent a schema slot for.
    #[test]
    fn setting_an_unknown_property_is_refused() {
        let usmap = probe();
        let mut block = PropertyBlock {
            entries: Vec::new(),
            layout: BlockLayout::Unversioned {
                schema_len: 3,
                leading_empty: 0,
            },
        };
        let e = set_property(
            &mut block,
            "InsertProbe",
            "NoSuchThing",
            PropValue::Int(1),
            &usmap,
        )
        .unwrap_err()
        .to_string();
        assert!(
            e.contains("no property NoSuchThing"),
            "unhelpful refusal: {e}"
        );
    }

    /// Removing a property makes the engine fall back to the class default,
    /// which is what the cooker's own omission means.
    #[test]
    fn removing_a_property_drops_it_from_the_block() {
        let usmap = probe();
        let mut block = PropertyBlock {
            entries: Vec::new(),
            layout: BlockLayout::Unversioned {
                schema_len: 3,
                leading_empty: 0,
            },
        };
        set_property(
            &mut block,
            "InsertProbe",
            "Middle",
            PropValue::Int(2),
            &usmap,
        )
        .unwrap();
        assert!(remove_property(&mut block, "Middle"));
        assert!(
            !remove_property(&mut block, "Middle"),
            "removing twice should report nothing"
        );
        let out = emit_block("InsertProbe", &block, &usmap).expect("emit");
        let (back, _) = read_export_struct_len(&out, &[], &usmap, "InsertProbe").expect("re-read");
        assert!(back.get("Middle").is_none());
    }

    /// A name the package already has must reuse its index, and a new one must
    /// extend the map rather than collide with something.
    #[test]
    fn interning_reuses_an_existing_name_and_appends_a_new_one() {
        let mut map = FNameMap::create_from_names(
            EMappedNameType::Package,
            vec!["None".into(), "Rocket".into()],
        );
        let existing = intern_name(&mut map, "Rocket");
        assert_eq!((existing.index, existing.number), (1, 0));
        assert_eq!(
            map.copy_raw_names().len(),
            2,
            "an existing name must not be appended"
        );

        let fresh = intern_name(&mut map, "BlamEditProbe");
        assert_eq!(fresh.index, 2);
        assert_eq!(map.copy_raw_names().len(), 3);
        assert_eq!(fresh.as_str(), "BlamEditProbe");
    }

    /// A trailing `_N` is an instance number, as it is everywhere else in the
    /// engine — so authoring one reuses the base name rather than adding a
    /// second entry that renders identically.
    #[test]
    fn interning_splits_a_trailing_number_like_the_engine_does() {
        let mut map = FNameMap::create_from_names(EMappedNameType::Package, vec!["Rocket".into()]);
        let n = intern_name(&mut map, "Rocket_4");
        assert_eq!(
            (n.index, n.number),
            (0, 5),
            "should reuse `Rocket` with number 5"
        );
        assert_eq!(map.copy_raw_names(), vec!["Rocket".to_string()]);
        assert_eq!(
            map.get(crate::iostore::package::name_map::FMappedName::create(
                n.index,
                EMappedNameType::Package,
                n.number
            )),
            "Rocket_4"
        );
    }

    fn test_name_map() -> FNameMap {
        FNameMap::create_from_names(EMappedNameType::Package, vec!["None".into()])
    }

    /// A default name is `None` as this package spells it. Index 0 is whatever
    /// the package put first; writing it as `NAME_None` wrote the right length
    /// with the wrong bytes.
    #[test]
    fn a_default_name_is_the_packages_none_not_index_zero() {
        let usmap = probe();
        let mut map = FNameMap::create_from_names(
            EMappedNameType::Package,
            vec!["Rocket".into(), "Comet".into(), "None".into()],
        );
        let delegate = default_value_for_type(&PropertyType::Delegate, &usmap, &mut map).unwrap();
        let PropValue::Delegate { function, .. } = delegate else {
            panic!("a delegate defaulted to {delegate:?}");
        };
        assert_eq!((function.index, function.number), (2, 0));
        let name = default_value_for_type(&PropertyType::Name, &usmap, &mut map).unwrap();
        assert!(matches!(&name, PropValue::Name(n) if n.index == 2), "{name:?}");
        assert_eq!(map.len(), 3, "an existing None is reused, not appended");

        // A package without "None" gets it appended, never index 0.
        let mut map =
            FNameMap::create_from_names(EMappedNameType::Package, vec!["Rocket".into()]);
        let name = default_value_for_type(&PropertyType::Name, &usmap, &mut map).unwrap();
        assert!(matches!(&name, PropValue::Name(n) if n.index == 1 && n == "None"), "{name:?}");
        assert_eq!(map.names()[1], "None");
    }

    #[test]
    fn editor_defaults_keep_container_element_types() {
        let usmap = probe();
        let array = PropertyType::Array(Box::new(PropertyType::Int16));
        let map = PropertyType::Map(
            Box::new(PropertyType::Name),
            Box::new(PropertyType::SoftObject),
        );
        assert!(matches!(
            default_value_for_type(&array, &usmap, &mut test_name_map()).unwrap(),
            PropValue::Array(values) if values.is_empty()
        ));
        assert!(matches!(
            default_value_for_type(&map, &usmap, &mut test_name_map()).unwrap(),
            PropValue::Map(values) if values.is_empty()
        ));
        assert!(default_value_for_type(&PropertyType::Unknown(222), &usmap, &mut test_name_map()).is_err());
    }

    #[test]
    fn a_native_or_hand_written_value_validates_only_under_its_own_struct_name() {
        let color = PropValue::Native(NativeStruct::LinearColor([1.0, 0.0, 0.0, 1.0]));
        validate_value_for_type(&PropertyType::Struct("LinearColor".to_owned()), &color).unwrap();
        assert!(validate_value_for_type(&PropertyType::Struct("Vector2D".to_owned()), &color).is_err());
        let font = PropValue::HandWritten(HandWritten::FontData(super::super::hand_written::FontData {
            font_face_asset: 3,
            inline_face: None,
            sub_face_index: 0,
        }));
        validate_value_for_type(&PropertyType::Struct("FontData".to_owned()), &font).unwrap();
        assert!(validate_value_for_type(&PropertyType::Struct("MovieSceneFloatChannel".to_owned()), &font).is_err());
    }

    #[test]
    fn editor_validation_walks_nested_containers() {
        let ty = PropertyType::Map(
            Box::new(PropertyType::Name),
            Box::new(PropertyType::Array(Box::new(PropertyType::Float))),
        );
        let good = PropValue::Map(vec![(
            PropValue::Name(FName::none_placeholder()),
            PropValue::Array(vec![PropValue::Float(1.25)]),
        )]);
        let bad = PropValue::Map(vec![(
            PropValue::Int(0),
            PropValue::Array(vec![PropValue::Float(1.25)]),
        )]);
        validate_value_for_type(&ty, &good).unwrap();
        assert!(validate_value_for_type(&ty, &bad).is_err());
    }

    #[test]
    fn an_entry_slot_resolves_back_to_its_declared_type() {
        let usmap = probe();
        let slot = SchemaSlot {
            index: 1,
            array_index: 0,
            zero_masked: false,
        };
        assert_eq!(
            property_type_for_slot("InsertProbe", slot, &usmap).unwrap(),
            PropertyType::Int
        );
    }

    #[test]
    fn editable_slot_catalog_stays_in_schema_order() {
        // Distinct types and a static array, checked against a literal table,
        // so a reordered, collapsed or mistyped slot shows.
        let mut usmap = Usmap::meteorite().expect("bundled usmap");
        let prop = |schema_index: u16, array_dim: u8, name: &str, ty: PropertyType| UsmapProperty {
            schema_index,
            array_dim,
            name: name.into(),
            ty,
        };
        usmap.register_struct(
            "CatalogProbe",
            None,
            vec![
                prop(3, 1, "Gamma", PropertyType::Name),
                prop(0, 1, "Alpha", PropertyType::Int),
                prop(1, 2, "Beta", PropertyType::Float),
            ],
        );
        let slots = editable_schema_slots("CatalogProbe", &usmap).unwrap();
        let got: Vec<(String, u32, u8, PropertyType)> = slots
            .iter()
            .map(|(name, slot, ty)| (name.clone(), slot.index, slot.array_index, ty.clone()))
            .collect();
        assert_eq!(
            got,
            [
                ("Alpha".to_owned(), 0, 0, PropertyType::Int),
                ("Beta".to_owned(), 1, 0, PropertyType::Float),
                ("Beta".to_owned(), 2, 1, PropertyType::Float),
                ("Gamma".to_owned(), 3, 0, PropertyType::Name),
            ]
        );
        for (_, slot, ty) in &slots {
            assert_eq!(&property_type_for_slot("CatalogProbe", *slot, &usmap).unwrap(), ty);
        }
        // Typing every slot from one flattening, owned or borrowed, gives the
        // same answers and the same refusals.
        let owned = schema_slots("CatalogProbe", &usmap, None).unwrap();
        let borrowed: Vec<_> = crate::iostore::object::block::flattened_schema("CatalogProbe", &usmap)
            .unwrap()
            .into_iter()
            .map(|(property, array_index, _)| (property, array_index))
            .collect();
        for (_, slot, ty) in &slots {
            assert_eq!(slot_type("CatalogProbe", &owned, *slot).unwrap(), ty);
            assert_eq!(slot_type("CatalogProbe", &borrowed, *slot).unwrap(), ty);
            let wrong_index = SchemaSlot { array_index: slot.array_index + 1, ..*slot };
            assert!(slot_type("CatalogProbe", &owned, wrong_index).is_err());
        }
        let past_end = SchemaSlot { index: 4, array_index: 0, zero_masked: false };
        assert!(slot_type("CatalogProbe", &borrowed, past_end).is_err());
    }
}
#[cfg(test)]
mod reference_count_tests {
    use super::count_object_references;
    use crate::iostore::object::hand_written::{FontData, HandWritten};
    use crate::iostore::object::value::{PropValue, PropertyBlock, PropertyEntry};

    fn entry(name: &str, value: PropValue) -> PropertyEntry {
        PropertyEntry { name: name.into(), value, slot: None }
    }

    /// A slot used by a field path's owner or by a hand-written struct is
    /// still used: counting those as nothing let an in-place edit repoint them.
    #[test]
    fn references_in_field_paths_and_hand_written_structs_are_counted() {
        let block = PropertyBlock {
            entries: vec![
                entry("Plain", PropValue::Object(3)),
                entry("Path", PropValue::FieldPath { path: Vec::new(), owner: 3 }),
                entry(
                    "Font",
                    PropValue::HandWritten(HandWritten::FontData(FontData { font_face_asset: 3, inline_face: None, sub_face_index: 0 })),
                ),
                entry("Other", PropValue::Object(4)),
            ],
            ..Default::default()
        };
        assert_eq!(count_object_references(&block, 3), 3);
        assert_eq!(count_object_references(&block, 4), 1);
    }
}

#[cfg(test)]
mod agreement_tests {
    use super::{default_value_for_type_in, validate_value_for_type_in};
    use crate::iostore::object::archive::{Reader, Writer};
    use crate::iostore::object::property::{read_value, write_value};
    use crate::iostore::object::usmap::{PropertyType, Usmap};
    use crate::iostore::object::value::{FName, PropValue, SoftObjectPath};
    use crate::iostore::package::name_map::{EMappedNameType, FNameMap};
    use std::collections::BTreeSet;

    fn names() -> Vec<String> {
        vec!["None".to_owned(), "Rocket".to_owned()]
    }

    fn name_map(names: &[String]) -> FNameMap {
        FNameMap::create_from_names(EMappedNameType::Package, names.to_vec())
    }

    /// Every distinct property type the bundled Campaign Evolved mappings declare.
    fn every_declared_type(usmap: &Usmap) -> Vec<PropertyType> {
        let mut seen: BTreeSet<String> = BTreeSet::new();
        let mut out = Vec::new();
        for schema in &usmap.structs {
            for property in &schema.properties {
                if seen.insert(format!("{:?}", property.ty)) {
                    out.push(property.ty.clone());
                }
            }
        }
        out
    }

    /// The four shapes the reader produces for a struct property that the validator
    /// used to reject, and the defaults that used to build the wrong one.
    ///
    /// Chimp validates every reflected block before writing (Baboon
    /// `chimp/package.rs`), so each of these made an *unedited* package refuse to
    /// save: the reader's own output failed the check. The writer accepts all four,
    /// which is the point — validate was the odd one out, and the only one in the
    /// user's way.
    #[test]
    fn the_validator_accepts_every_shape_the_reader_produces() {
        for (label, ty, value, container) in [
            (
                "an enum inside a container is a name",
                PropertyType::Array(Box::new(PropertyType::Enum {
                    inner: Box::new(PropertyType::Byte { enum_name: None }),
                    enum_name: "ELocationBoneSocket".to_owned(),
                })),
                PropValue::Array(vec![PropValue::Name(FName::none_placeholder())]),
                false,
            ),
            (
                "a byte property naming an enum, in a container, is a name",
                PropertyType::Set(Box::new(PropertyType::Byte {
                    enum_name: Some("EBlendMode".to_owned()),
                })),
                PropValue::Set(vec![PropValue::Name(FName::none_placeholder())]),
                false,
            ),
            (
                "an asset object reference is soft, not a plain object index",
                PropertyType::AssetObject,
                PropValue::SoftObject(SoftObjectPath::default()),
                false,
            ),
            (
                "SoftObjectPath is a struct that reads as a soft reference",
                PropertyType::Struct("SoftObjectPath".to_owned()),
                PropValue::SoftObject(SoftObjectPath::default()),
                false,
            ),
            (
                "GameplayTagContainer reads as an array of tag names",
                PropertyType::Struct("GameplayTagContainer".to_owned()),
                PropValue::Array(vec![PropValue::Name(FName::none_placeholder())]),
                false,
            ),
            (
                "an undecodable block is preserved as raw bytes",
                PropertyType::Struct("SomeReflectedStruct".to_owned()),
                PropValue::Raw(vec![0, 1, 2, 3]),
                false,
            ),
        ] {
            validate_value_for_type_in(&ty, &value, container)
                .unwrap_or_else(|error| panic!("{label}: {error}"));
        }
    }

    /// A default that cannot be written, or that comes back as something the
    /// validator then rejects, is a bug in this module — not in the caller.
    ///
    /// `default_value_for_type` used to answer `Object(0)` for `AssetObject` (the
    /// writer has no such arm, so the new element failed to write), and for a
    /// `Struct(name)` it built an empty reflected block whatever the name was —
    /// including `SoftObjectPath`, `GameplayTagContainer` and every modelled
    /// hand-written type, all of which have their own serializers. The validator
    /// agreed with the *default*, not with the reader, so the corrupt write went
    /// through unchallenged.
    ///
    /// This sweeps every type the shipped mappings declare, at both depths, and
    /// requires the round trip to agree end to end.
    #[test]
    fn a_default_writes_reads_and_validates_for_every_declared_type() {
        let usmap = Usmap::meteorite().expect("bundled mappings");
        let names = names();
        let types = every_declared_type(&usmap);
        let (mut checked, mut refused) = (0usize, Vec::new());

        for ty in &types {
            for container in [false, true] {
                let depth = if container { "in a container" } else { "at block level" };
                let default = match default_value_for_type_in(ty, &usmap, container, &mut name_map(&names)) {
                    Ok(value) => value,
                    Err(error) => {
                        refused.push(format!("{ty:?} {depth}: {error}"));
                        continue;
                    }
                };

                let mut w = Writer::new();
                write_value(&mut w, ty, &default, container, &usmap).unwrap_or_else(|error| {
                    panic!("the default for {ty:?} ({depth}) cannot be written: {error}")
                });
                let bytes = w.into_bytes();

                let mut r = Reader::new(&bytes, &names);
                let back = read_value(&mut r, ty, &usmap, crate::iostore::object::limits::TOP, container).unwrap_or_else(|error| {
                    panic!("the default for {ty:?} ({depth}) did not read back: {error}")
                });

                validate_value_for_type_in(ty, &back, container).unwrap_or_else(|error| {
                    panic!("the validator rejects what the reader produced for {ty:?} ({depth}): {error}")
                });
                checked += 1;
            }
        }

        assert!(
            checked > 100,
            "only {checked} of {} declared types were exercised — the sweep is not \
             doing its job",
            types.len(),
        );
        // Refusals are allowed, but only the deliberate kind: a type this crate
        // preserves read-only, or one with no schema anywhere. Never a shape it
        // could have authored and got wrong.
        for reason in &refused {
            assert!(
                reason.contains("own serializer")
                    || reason.contains("is unknown")
                    || reason.contains("no schema"),
                "unexpected failure to author a default: {reason}"
            );
        }
    }

    /// The two defaults whose old answer was a write the writer refused outright.
    #[test]
    fn an_asset_object_and_a_container_enum_default_to_shapes_the_writer_takes() {
        let usmap = Usmap::meteorite().expect("bundled mappings");
        let names = names();

        let asset = default_value_for_type_in(&PropertyType::AssetObject, &usmap, false, &mut name_map(&names))
            .expect("an asset object is authorable");
        assert!(
            matches!(asset, PropValue::SoftObject(_)),
            "an asset object defaulted to {asset:?}, which `write_value` has no arm for"
        );
        let mut w = Writer::new();
        write_value(&mut w, &PropertyType::AssetObject, &asset, false, &usmap)
            .expect("the default writes");

        let element = PropertyType::Enum {
            inner: Box::new(PropertyType::Byte { enum_name: None }),
            enum_name: "EBlendMode".to_owned(),
        };
        let default = default_value_for_type_in(&element, &usmap, true, &mut name_map(&names)).expect("a default");
        assert!(
            matches!(default, PropValue::Name(_)),
            "an enum at container depth defaulted to {default:?}; the writer wants a name there"
        );
        let array = PropertyType::Array(Box::new(element));
        let mut w = Writer::new();
        write_value(
            &mut w,
            &array,
            &PropValue::Array(vec![default]),
            false,
            &usmap,
        )
        .expect("one enum element writes");
        let bytes = w.into_bytes();
        let mut r = Reader::new(&bytes, &names);
        let back = read_value(&mut r, &array, &usmap, crate::iostore::object::limits::TOP, false).expect("and reads back");
        validate_value_for_type_in(&array, &back, false)
            .expect("and the validator agrees with the reader");
    }

    /// A modelled struct is preserved, not invented. Authoring an empty reflected
    /// block for one used to write bytes that parsed as something else entirely.
    #[test]
    fn a_modelled_struct_refuses_a_default_rather_than_inventing_bytes() {
        let usmap = Usmap::meteorite().expect("bundled mappings");
        for name in ["PCGPoint", "MovieSceneFloatChannel", "NiagaraVariable"] {
            let ty = PropertyType::Struct(name.to_owned());
            let error = default_value_for_type_in(&ty, &usmap, false, &mut name_map(&names()))
                .expect_err(&format!("{name} has its own serializer and should not be authored"));
            assert!(
                error.to_string().contains("own serializer"),
                "{name}: {error}"
            );
        }
    }

    /// `validate` must not be a superset either: an integer where a name belongs is
    /// the writer's "expected an enum name in a container" error, and catching it
    /// before the document goes dirty is the whole point of the check.
    #[test]
    fn the_validator_still_refuses_a_shape_the_writer_would_reject() {
        let container_enum = PropertyType::Enum {
            inner: Box::new(PropertyType::Byte { enum_name: None }),
            enum_name: "EBlendMode".to_owned(),
        };
        let error = validate_value_for_type_in(&container_enum, &PropValue::Int(0), true)
            .expect_err("an integer at container depth is not a name");
        assert!(error.to_string().contains("does not match"), "{error}");
        // The same type at block level *is* an integer.
        validate_value_for_type_in(&container_enum, &PropValue::Int(0), false)
            .expect("at block level an enum property is its raw integer");
    }
}
#[cfg(test)]
mod user_defined_struct_tests {
    use super::{
        default_value_for_type_in_with, editable_schema_slots_with, property_type_for_slot,
        property_type_for_slot_with, schema_slots, set_property_slot_with,
    };
    use crate::iostore::object::archive::PackageResolver;
    use crate::iostore::object::usmap::{PropertyType, Usmap, UsmapProperty};
    use crate::iostore::object::value::{FName, PropValue, SchemaSlot};

    const UDS: &str = "ChimpTestVector2D";

    fn field(index: u16, name: &str, ty: PropertyType) -> UsmapProperty {
        UsmapProperty {
            schema_index: index,
            array_dim: 1,
            name: name.into(),
            ty,
        }
    }

    /// The package that defines a Blueprint's `UUserDefinedStruct`: in no `.usmap`
    /// under any name, so its layout has to come back out of the package itself.
    struct UdsPackage;

    impl PackageResolver for UdsPackage {
        fn struct_name(&self, _package_index: i32) -> Option<String> {
            Some(UDS.to_owned())
        }

        fn struct_layout(&self, name: &str) -> Option<Vec<UsmapProperty>> {
            (name == UDS).then(|| {
                vec![
                    field(0, "X", PropertyType::Float),
                    field(1, "Y", PropertyType::Float),
                ]
            })
        }
    }

    /// A user-defined struct is typeable, listable, settable and defaultable once
    /// the edit helpers can reach the schema the reader and writer already use.
    ///
    /// They used to resolve schemas through `flattened_schema`, which knows only the
    /// `.usmap` — so every one of these four failed with "no .usmap schema for
    /// struct X" on a property Chimp had just read and could write back. Chimp
    /// validates each reflected block before saving, which made an *unedited*
    /// package carrying any UDS-typed property unsaveable (the audit's
    /// E03c-S1-01, and the reason CE mesh-sync data was listed as unexportable).
    #[test]
    fn a_user_defined_struct_resolves_through_the_package_that_defines_it() {
        let usmap = Usmap::meteorite().expect("bundled mappings");
        let resolver = UdsPackage;

        assert_eq!(
            schema_slots(UDS, &usmap, Some(&resolver))
                .expect("the defining package supplies the layout")
                .iter()
                .map(|(p, _)| &*p.name)
                .collect::<Vec<_>>(),
            vec!["X", "Y"],
        );

        let slot0 = SchemaSlot { index: 0, array_index: 0, zero_masked: false };
        assert_eq!(
            property_type_for_slot_with(UDS, slot0, &usmap, Some(&resolver)).ok(),
            Some(PropertyType::Float),
        );
        assert_eq!(
            editable_schema_slots_with(UDS, &usmap, Some(&resolver))
                .expect("the slots are listed")
                .into_iter()
                .map(|(name, _, _)| name)
                .collect::<Vec<_>>(),
            vec!["X".to_owned(), "Y".to_owned()],
        );

        // An empty UDS block, sized from the recovered layout — the thing an
        // "add element to an array of these" needs — and then a field set in it by
        // name, which is the edit that used to be unreachable.
        let default = default_value_for_type_in_with(
            &PropertyType::Struct(UDS.to_owned()),
            &usmap,
            false,
            Some(&resolver),
            &mut crate::iostore::package::name_map::FNameMap::create_from_names(
                crate::iostore::package::name_map::EMappedNameType::Package,
                vec!["None".into()],
            ),
        )
        .expect("an empty UDS block is authorable");
        let PropValue::Struct(mut block) = default else {
            panic!("a struct default came back as {default:?}");
        };
        assert_eq!(
            block.entries.len(),
            0,
            "a fresh struct block carries no properties yet"
        );

        set_property_slot_with(
            &mut block,
            UDS,
            "Y",
            0,
            PropValue::Float(2.5),
            &usmap,
            Some(&resolver),
        )
        .expect("a UDS field is settable by name");
        assert_eq!(block.entries.len(), 1, "the field was not inserted");
        assert_eq!(&*block.entries[0].name, "Y");
    }

    /// Without the resolver there is still no schema to consult, and the helpers say
    /// so rather than inventing one: this is the failure mode a caller sees when it
    /// forgets to pass the handle it already has.
    #[test]
    fn the_usmap_alone_still_cannot_type_a_user_defined_struct() {
        let usmap = Usmap::meteorite().expect("bundled mappings");
        let slot0 = SchemaSlot { index: 0, array_index: 0, zero_masked: false };

        let error = property_type_for_slot(UDS, slot0, &usmap)
            .expect_err("no resolver means no layout for a UDS");
        assert!(error.to_string().contains("no .usmap schema"), "{error}");
        assert!(
            property_type_for_slot_with(UDS, slot0, &usmap, None).is_err(),
            "a resolver-less `*_with` call must not succeed by accident",
        );
        let _ = FName::none_placeholder();
    }
}
