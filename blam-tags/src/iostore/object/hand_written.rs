//! Structs whose `Serialize` lives in engine code rather than in a schema, as
//! typed values.
//!
//! These are the shapes `super::structs::read_native_variable_struct` decodes
//! by hand (one [`HandWritten`] variant each). They once produced a
//! `PropertyBlock` of loose fields carrying a retained byte span, and the span —
//! not the fields — was what got written, so the fields were a *view* and the
//! bytes the truth. That arrangement is gone: a caller that edits a field sees
//! the edit come out the other side.
//!
//! Each variant here is read into typed fields and written back **from** them.
//! The round trip is held to that by the unit tests below and by
//! `tests/ce_iostore_roundtrip.rs` over the shipped corpus.

use anyhow::{Context, Result};

use super::archive::{Ar, Reader};
use super::block::{flattened_schema, read_struct, write_block};
use super::usmap::{PropertyType, Usmap, UsmapProperty};
use super::value::{FName, FStr, PropertyBlock};

/// A hand-written struct, decoded.
#[derive(Debug, Clone)]
pub enum HandWritten {
    /// `FNiagaraVariableBase` and the three shapes that extend it. 1.86M of the
    /// 1.92M hand-written spans in the corpus.
    NiagaraVariable(NiagaraVariable),
    /// `FMovieSceneFloatChannel` / `FMovieSceneDoubleChannel` — the same shape
    /// at two widths, which is what `value_size` distinguishes.
    MovieSceneChannel(MovieSceneChannel),
    /// `FPCGPoint` — a byte mask saying which fields were written.
    PcgPoint(PcgPoint),
    /// `FSkeletalMeshSamplingLODBuiltData` — one area-weighted sampler.
    SkeletalMeshSamplingLod(WeightedRandomSampler),
    /// `FSkeletalMeshSamplingRegionBuiltData`.
    SkeletalMeshSamplingRegion(SkeletalMeshSamplingRegion),
    /// `FNiagaraDataInterfaceGPUParamInfo`.
    NiagaraGpuParamInfo(NiagaraGpuParamInfo),
    /// `FText` — the only genuinely polymorphic shape in the set.
    Text(TextValue),
    /// The MovieScene "inline value" pointers, which name their concrete type
    /// and then write it as an ordinary reflected block.
    MovieSceneInlineValue(MovieSceneInlineValue),
    /// `TMovieSceneEvaluationTree<T>`.
    EvaluationTree(EvaluationTree),
    /// `FShaderValueTypeHandle` — recursive.
    ShaderValueType(ShaderValueType),
    /// `FPerQualityLevelInt` / `FPerQualityLevelFloat`.
    PerQualityLevel(PerQualityLevel),
    /// `FFontData`.
    FontData(FontData),
    /// `FMaterialOverrideNanite`.
    MaterialOverrideNanite(MaterialOverrideNanite),
    /// `FMovieSceneTimeWarpVariant`.
    TimeWarpVariant(TimeWarpVariant),
    /// `FUniversalObjectLocatorFragment`.
    LocatorFragment(LocatorFragment),
    /// `FInstancedPropertyBag` — a struct type invented at runtime.
    InstancedPropertyBag(InstancedPropertyBag),
    /// `FMaterialLayersFunctionsTree`.
    MaterialLayersTree(MaterialLayersTree),
}

impl HandWritten {
    /// Visit every [`FName`] this value carries — see
    /// [`super::value::PropertyBlock::visit_names_mut`].
    ///
    /// Exhaustive on purpose: a variant that quietly stopped being visited would
    /// leave stale resolved text behind a rename, and nothing about the file
    /// would look wrong.
    pub fn visit_names_mut(&mut self, f: &mut dyn FnMut(&mut FName)) {
        match self {
            HandWritten::NiagaraVariable(variable) => {
                f(&mut variable.name);
                variable.type_def.visit_names_mut(f);
                // `NiagaraPayload` is an offset or opaque bytes.
            }
            HandWritten::NiagaraGpuParamInfo(info) => {
                for function in &mut info.generated_functions {
                    f(&mut function.definition_name);
                    for (key, value) in &mut function.specifiers {
                        f(key);
                        f(value);
                    }
                    for reference in function
                        .variadic_inputs
                        .iter_mut()
                        .chain(function.variadic_outputs.iter_mut())
                    {
                        f(&mut reference.name);
                    }
                }
            }
            HandWritten::Text(text) => text.visit_names_mut(f),
            HandWritten::MovieSceneInlineValue(value) => {
                if let Some(payload) = &mut value.payload {
                    payload.visit_names_mut(f);
                }
            }
            HandWritten::ShaderValueType(ty) => ty.visit_names_mut(f),
            HandWritten::MaterialOverrideNanite(nanite) => nanite.properties.visit_names_mut(f),
            HandWritten::TimeWarpVariant(variant) => match variant {
                TimeWarpVariant::Typed { payload, .. } => {
                    if let Some(payload) = payload {
                        payload.visit_names_mut(f);
                    }
                }
                TimeWarpVariant::Literal(_) => {}
            },
            HandWritten::LocatorFragment(fragment) => {
                f(&mut fragment.fragment_type);
                if let Some(payload) = &mut fragment.payload {
                    payload.visit_names_mut(f);
                }
            }
            HandWritten::InstancedPropertyBag(bag) => {
                if let Some(descriptors) = &mut bag.descriptors {
                    for descriptor in descriptors {
                        f(&mut descriptor.name);
                    }
                }
                if let Some(values) = &mut bag.values {
                    values.visit_names_mut(f);
                }
            }
            // Numeric, string or opaque throughout.
            HandWritten::MovieSceneChannel(_)
            | HandWritten::PcgPoint(_)
            | HandWritten::SkeletalMeshSamplingLod(_)
            | HandWritten::SkeletalMeshSamplingRegion(_)
            | HandWritten::EvaluationTree(_)
            | HandWritten::PerQualityLevel(_)
            | HandWritten::FontData(_)
            | HandWritten::MaterialLayersTree(_) => {}
        }
    }
}

impl HandWritten {
    /// Visit every `FPackageIndex` this struct carries, including those in the
    /// property blocks nested inside it.
    pub fn visit_object_refs(&self, f: &mut dyn FnMut(i32)) {
        match self {
            HandWritten::NiagaraVariable(variable) => variable.type_def.visit_object_refs(f),
            HandWritten::NiagaraGpuParamInfo(info) => {
                for function in &info.generated_functions {
                    for reference in function.variadic_inputs.iter().chain(&function.variadic_outputs) {
                        f(reference.underlying_type);
                    }
                }
            }
            HandWritten::MovieSceneInlineValue(value) => {
                if let Some(payload) = &value.payload {
                    payload.visit_object_refs(f);
                }
            }
            HandWritten::MaterialOverrideNanite(nanite) => {
                if let Some(material) = nanite.override_material {
                    f(material);
                }
                nanite.properties.visit_object_refs(f);
            }
            HandWritten::TimeWarpVariant(TimeWarpVariant::Typed { object, payload, .. }) => {
                if let Some(object) = object {
                    f(*object);
                }
                if let Some(payload) = payload {
                    payload.visit_object_refs(f);
                }
            }
            HandWritten::TimeWarpVariant(TimeWarpVariant::Literal(_)) => {}
            HandWritten::LocatorFragment(fragment) => {
                if let Some(payload) = &fragment.payload {
                    payload.visit_object_refs(f);
                }
            }
            HandWritten::InstancedPropertyBag(bag) => {
                for descriptor in bag.descriptors.iter().flatten() {
                    f(descriptor.value_type_object);
                }
                if let Some(values) = &bag.values {
                    values.visit_object_refs(f);
                }
            }
            HandWritten::FontData(font) => f(font.font_face_asset),
            // Numeric, string or name throughout.
            HandWritten::MovieSceneChannel(_)
            | HandWritten::PcgPoint(_)
            | HandWritten::SkeletalMeshSamplingLod(_)
            | HandWritten::SkeletalMeshSamplingRegion(_)
            | HandWritten::Text(_)
            | HandWritten::EvaluationTree(_)
            | HandWritten::ShaderValueType(_)
            | HandWritten::PerQualityLevel(_)
            | HandWritten::MaterialLayersTree(_) => {}
        }
    }
}

impl TextValue {
    pub fn visit_names_mut(&mut self, f: &mut dyn FnMut(&mut FName)) {
        self.history.visit_names_mut(f);
    }
}

impl TextHistory {
    pub fn visit_names_mut(&mut self, f: &mut dyn FnMut(&mut FName)) {
        match self {
            TextHistory::StringTableEntry { table_id, .. } => f(table_id),
            TextHistory::TextGenerator {
                generator_type_id, ..
            } => f(generator_type_id),
            TextHistory::OrderedFormat {
                source_fmt,
                arguments,
            } => {
                source_fmt.visit_names_mut(f);
                for argument in arguments {
                    argument.visit_names_mut(f);
                }
            }
            TextHistory::NamedFormat {
                source_fmt,
                arguments,
                ..
            } => {
                source_fmt.visit_names_mut(f);
                for (_, argument) in arguments {
                    argument.visit_names_mut(f);
                }
            }
            TextHistory::AsNumber { source_value, .. } => source_value.visit_names_mut(f),
            TextHistory::Transform { source_text, .. } => source_text.visit_names_mut(f),
            // Strings and numbers only.
            TextHistory::None { .. }
            | TextHistory::Base { .. }
            | TextHistory::AsDateTime { .. } => {}
        }
    }
}

impl TextFormatArgument {
    pub fn visit_names_mut(&mut self, f: &mut dyn FnMut(&mut FName)) {
        match self {
            TextFormatArgument::Text(text) => text.visit_names_mut(f),
            TextFormatArgument::Int(_)
            | TextFormatArgument::UInt(_)
            | TextFormatArgument::Float(_)
            | TextFormatArgument::Double(_)
            | TextFormatArgument::Gender(_) => {}
        }
    }
}

impl ShaderValueType {
    pub fn visit_names_mut(&mut self, f: &mut dyn FnMut(&mut FName)) {
        match &mut self.body {
            ShaderValueTypeBody::Struct { name, elements } => {
                f(name);
                for (element_name, element) in elements {
                    f(element_name);
                    element.visit_names_mut(f);
                }
            }
            ShaderValueTypeBody::Dimension { .. } => {}
        }
    }
}

/// `FInstancedPropertyBag`: a struct type invented at runtime.
///
/// The payload is **not** a `TArray<uint8>`. `Serialize` (PropertyBag.cpp:2295)
/// reads the descriptors, builds a `UPropertyBag` from them with
/// `GetOrCreateFromDescs`, and then calls `SerializeItem` on that struct — so
/// the bytes are an ordinary unversioned property block against a schema the
/// file carries with it. `SerialSize` exists so a loader that *cannot* build the
/// struct can skip it, which is the only reason it looks skippable.
// No `PartialEq`: a `PropertyBlock` is compared with `semantic_eq`.
#[derive(Debug, Clone)]
pub struct InstancedPropertyBag {
    /// Absent when the bag was written empty.
    pub descriptors: Option<Vec<PropertyBagDesc>>,
    /// The size the file declared for the block below when it was read. It is
    /// the length of that block, so the writer emits the length of the block it
    /// actually writes instead, and an edit that changes a value's length still
    /// produces a bag a loader can skip. Kept for diagnostics only.
    pub serial_size: i32,
    /// The values, decoded against the schema the descriptors describe.
    pub values: Option<PropertyBlock>,
}

/// Build the schema a `UPropertyBag` would have been created with.
///
/// `UPropertyBag::GetOrCreateFromDescs` turns the descriptors into a real
/// `UStruct` whose properties are in descriptor order, so the block that follows
/// indexes them exactly like any other schema.
/// `resolver` names the `Struct` and `Enum` descriptors' types: a descriptor
/// carries a `ValueTypeObject` reference, not a name, so the schema cannot be
/// built without the package context — the same dependency `UDataTable`'s row
/// struct has.
///
/// Not every descriptor becomes a property. UE 5.5.4
/// `UPropertyBag::GetOrCreateFromDescs` (PropertyBag.cpp:3010-3016) first drops
/// any descriptor whose name repeats an earlier one (`FName` equality, which
/// ignores case), then every descriptor typed `None`, and `CreatePropertyFromDesc`
/// (:229, `default:` at :433) adds nothing for a type it does not handle. The
/// block indexes only the properties that were created, so the schema keeps the
/// same members in the same order. The descriptors themselves are still written
/// back verbatim.
///
/// Errors on a member whose type cannot be named or whose container type is
/// not one this knows: decoding it as anything else would desync the block.
pub fn property_bag_schema(
    descs: &[PropertyBagDesc],
    resolver: Option<&dyn super::archive::PackageResolver>,
) -> Result<Vec<UsmapProperty>> {
    let mut kept: Vec<&PropertyBagDesc> = Vec::with_capacity(descs.len());
    for d in descs {
        if !kept.iter().any(|k| k.name.as_str().eq_ignore_ascii_case(d.name.as_str())) {
            kept.push(d);
        }
    }
    kept.retain(|d| {
        !matches!(
            d.value_type,
            PropertyBagPropertyType::None | PropertyBagPropertyType::Unknown(_)
        )
    });
    kept.into_iter()
        .enumerate()
        .map(|(i, d)| {
            Ok(UsmapProperty {
                name: d.name.as_str().to_string(),
                schema_index: i as u16,
                array_dim: 1,
                ty: property_bag_type(d, resolver)?,
            })
        })
        .collect()
}

/// `EPropertyBagPropertyType` (PropertyBag.h:13) wrapped by its container types,
/// innermost last — a descriptor lists `Array`/`Set` outermost first.
fn property_bag_type(
    d: &PropertyBagDesc,
    resolver: Option<&dyn super::archive::PackageResolver>,
) -> Result<PropertyType> {
    // A `Struct` or `Enum` descriptor names its type by object reference. An
    // empty name would only fail later, deep in the struct reader, without
    // saying which member it was.
    let named = || -> Result<String> {
        resolver
            .and_then(|p| p.struct_name(d.value_type_object))
            .filter(|name| !name.is_empty())
            .with_context(|| {
                format!(
                    "property bag member {} names a type (object {}) that cannot be resolved",
                    d.name.as_str(),
                    d.value_type_object
                )
            })
    };
    use PropertyBagPropertyType as T;
    let mut ty = match d.value_type {
        T::Bool => PropertyType::Bool,
        T::Byte => PropertyType::Byte { enum_name: Option::None },
        T::Int32 => PropertyType::Int,
        T::Int64 => PropertyType::Int64,
        T::Float => PropertyType::Float,
        T::Double => PropertyType::Double,
        T::Name => PropertyType::Name,
        T::String => PropertyType::Str,
        T::Text => PropertyType::Text,
        T::Enum => PropertyType::Enum {
            inner: Box::new(PropertyType::Byte { enum_name: Option::None }),
            enum_name: named()?,
        },
        T::Struct => PropertyType::Struct(named()?),
        T::Object | T::Class => PropertyType::Object,
        T::SoftObject | T::SoftClass => PropertyType::SoftObject,
        T::UInt32 => PropertyType::UInt32,
        T::UInt64 => PropertyType::UInt64,
        // `property_bag_schema` leaves these out, as the engine creates no
        // property for them.
        T::None | T::Unknown(_) => anyhow::bail!(
            "property bag member {} has no property type the engine creates",
            d.name.as_str()
        ),
    };
    // Outermost container first, so wrap from the inside out.
    for c in d.container_types.iter().rev() {
        ty = match c {
            PropertyBagContainerType::Array => PropertyType::Array(Box::new(ty)),
            PropertyBagContainerType::Set => PropertyType::Set(Box::new(ty)),
            other => anyhow::bail!(
                "property bag member {} has container type {other:?}, which is not an array or a set",
                d.name.as_str()
            ),
        };
    }
    Ok(ty)
}

/// `EPropertyBagPropertyType` (PropertyBag.h:13).
///
/// A property bag's member types are an enum in the engine, so they are an enum
/// here. `Unknown` keeps a value a later engine adds readable instead of turning
/// the whole bag into an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PropertyBagPropertyType {
    None,
    Bool,
    Byte,
    Int32,
    Int64,
    Float,
    Double,
    Name,
    String,
    Text,
    Enum,
    Struct,
    Object,
    SoftObject,
    Class,
    SoftClass,
    UInt32,
    UInt64,
    Unknown(u8),
}

impl PropertyBagPropertyType {
    pub fn from_u8(v: u8) -> Self {
        use PropertyBagPropertyType::*;
        match v {
            0 => None,
            1 => Bool,
            2 => Byte,
            3 => Int32,
            4 => Int64,
            5 => Float,
            6 => Double,
            7 => Name,
            8 => String,
            9 => Text,
            10 => Enum,
            11 => Struct,
            12 => Object,
            13 => SoftObject,
            14 => Class,
            15 => SoftClass,
            16 => UInt32,
            17 => UInt64,
            other => Unknown(other),
        }
    }

    pub fn to_u8(self) -> u8 {
        use PropertyBagPropertyType::*;
        match self {
            None => 0,
            Bool => 1,
            Byte => 2,
            Int32 => 3,
            Int64 => 4,
            Float => 5,
            Double => 6,
            Name => 7,
            String => 8,
            Text => 9,
            Enum => 10,
            Struct => 11,
            Object => 12,
            SoftObject => 13,
            Class => 14,
            SoftClass => 15,
            UInt32 => 16,
            UInt64 => 17,
            Unknown(v) => v,
        }
    }
}

/// `EPropertyBagContainerType` (PropertyBag.h:39).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PropertyBagContainerType {
    None,
    Array,
    Set,
    Unknown(u8),
}

impl PropertyBagContainerType {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::None,
            1 => Self::Array,
            2 => Self::Set,
            other => Self::Unknown(other),
        }
    }

    pub fn to_u8(self) -> u8 {
        match self {
            Self::None => 0,
            Self::Array => 1,
            Self::Set => 2,
            Self::Unknown(v) => v,
        }
    }
}

/// `FPropertyBagPropertyDesc` (PropertyBag.h:219), in declaration order:
/// `ValueTypeObject`, `ID`, `Name`, `ValueType`, `ContainerTypes`. The metadata
/// array and `MetaClass` that follow are editor-only and absent from a cook —
/// the reader asserts the metadata count is zero rather than assuming it.
///
/// `ValueTypeObject` is an **object reference**: for a `Struct` or `Enum` member
/// it *is* the type, which is why decoding a bag needs the package.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PropertyBagDesc {
    pub value_type_object: i32,
    pub id: super::ue_struct::Guid,
    pub name: FName,
    pub value_type: PropertyBagPropertyType,
    /// The nested container types, outermost first.
    pub container_types: Vec<PropertyBagContainerType>,
}

/// `FMaterialLayersFunctionsTree` — a node array, a payload array, then the
/// root index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaterialLayersTree {
    /// Four int32 ids each.
    pub nodes: Vec<[i32; 4]>,
    /// Layer and blend.
    pub payloads: Vec<[i32; 2]>,
    pub root: i32,
}

/// `FMovieSceneEvalTemplatePtr` and its two siblings: a type name, then that
/// type's own property block. An empty name means no payload.
#[derive(Debug, Clone)]
pub struct MovieSceneInlineValue {
    pub type_name: FStr,
    pub payload: Option<PropertyBlock>,
}

impl MovieSceneInlineValue {
    /// The struct the payload is read and written as: the leaf of
    /// `type_name` (`/Script/Module.Struct` is `Struct`), or `None` for an
    /// empty name, which carries no payload. What an editor looks the
    /// payload's schema up by.
    pub fn payload_struct(&self) -> Option<&str> {
        inline_value_struct(&self.type_name)
    }
}

/// The struct an inline value named `type_name` holds; see
/// [`MovieSceneInlineValue::payload_struct`].
fn inline_value_struct(type_name: &str) -> Option<&str> {
    (!type_name.is_empty()).then(|| type_name.rsplit('.').next().unwrap_or(type_name))
}

/// `FEvaluationTreeEntryHandle` / the entry records — start, size, capacity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TreeEntry {
    pub start: i32,
    pub size: i32,
    pub capacity: i32,
}

/// `FMovieSceneEvaluationTreeNode` — 26 bytes, and the arithmetic settles it:
/// `Range` (a `TRange<FFrameNumber>`, 10) + `Parent` (a node handle, two
/// int32s) + `ChildrenID` + `DataID` (an entry handle each). Confirmed against
/// its `operator<<` in MovieSceneEvaluationTree.h.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TreeNode {
    pub range_lower_kind: u8,
    pub range_lower: i32,
    pub range_upper_kind: u8,
    pub range_upper: i32,
    pub parent_children_handle: i32,
    pub parent_index: i32,
    pub children_id: i32,
    pub data_id: i32,
}

/// A `TMovieSceneEvaluationTree<T>`: a root node, then two entry containers —
/// the child nodes and the payload items.
#[derive(Debug, Clone)]
pub struct EvaluationTree {
    pub root: TreeNode,
    pub child_entries: Vec<TreeEntry>,
    pub child_nodes: Vec<TreeNode>,
    pub data_entries: Vec<TreeEntry>,
    pub items: Vec<TreeItem>,
}

/// The payload type differs per tree, and the struct name is what says which.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TreeItem {
    /// `FEntityAndMetaDataIndex` — two int32s.
    EntityAndMetaDataIndex { entity: i32, meta_data: i32 },
    /// `FMovieSceneSubSequenceTreeEntry` — a sequence id and a one-byte flags
    /// enum. The warp counter older streams carried is gone in 5.5.
    SubSequence { sequence_id: u32, flags: u8 },
}

/// `FShaderValueType`, reached through its handle. Recursive: a struct type
/// names itself and its elements, each of which is another value type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderValueType {
    pub kind: u8,
    pub is_dynamic_array: bool,
    pub body: ShaderValueTypeBody,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShaderValueTypeBody {
    /// `kind == 4`.
    Struct { name: FName, elements: Vec<(FName, ShaderValueType)> },
    /// Anything else: a dimension type and the counts it implies, all `uint8`.
    Dimension { dimension: u8, counts: Vec<u8> },
}

/// `FPerQualityLevelInt` / `FPerQualityLevelFloat`. Unlike its `FPerPlatform*`
/// sibling the override map is **not** behind the cooked check, so it is always
/// written — cooking merely strips it to empty.
#[derive(Debug, Clone)]
pub struct PerQualityLevel {
    pub cooked: bool,
    /// The bits, so the int and float forms share one field without rounding.
    pub default_bits: i32,
    pub overrides: Vec<(i32, i32)>,
}

/// `FFontData`.
#[derive(Debug, Clone)]
pub struct FontData {
    pub font_face_asset: i32,
    /// Present only when there is no face asset.
    pub inline_face: Option<InlineFontFace>,
    pub sub_face_index: i32,
}

#[derive(Debug, Clone)]
pub struct InlineFontFace {
    pub filename: FStr,
    pub hinting: u8,
    pub loading_policy: u8,
}

/// `FMaterialOverrideNanite`.
#[derive(Debug, Clone)]
pub struct MaterialOverrideNanite {
    pub cooked: bool,
    pub override_material: Option<i32>,
    /// Its own reflected properties follow the native prefix.
    pub properties: PropertyBlock,
}

/// `FMovieSceneTimeWarpVariant`, through `FMovieSceneNumericVariant`.
#[derive(Debug, Clone)]
pub enum TimeWarpVariant {
    /// A NaN-boxed double.
    Literal(f64),
    /// A `uint8 EMovieSceneTimeWarpType` and that type's payload: `Custom`
    /// writes an object reference, `FixedPlayRate` nothing at all, and the rest
    /// an ordinary block for their own small struct.
    Typed { kind: u8, object: Option<i32>, payload: Option<PropertyBlock> },
}

impl TimeWarpVariant {
    /// The struct a typed variant's payload is read and written as, chosen
    /// by its kind; `None` for a literal or a kind that writes no block.
    pub fn payload_struct(&self) -> Option<&'static str> {
        match self {
            TimeWarpVariant::Typed { kind, .. } => time_warp_struct(*kind),
            TimeWarpVariant::Literal(_) => Option::None,
        }
    }
}

/// The small struct an `EMovieSceneTimeWarpType` writes as its payload, for
/// the kinds that write one (`Custom` writes an object reference instead, and
/// `FixedPlayRate` nothing).
fn time_warp_struct(kind: u8) -> Option<&'static str> {
    Some(match kind {
        2 => "MovieSceneTimeWarpFixedFrame",
        3 => "FrameRate",
        4 => "MovieSceneTimeWarpLoop",
        5 => "MovieSceneTimeWarpClamp",
        6 => "MovieSceneTimeWarpLoopFloat",
        7 => "MovieSceneTimeWarpClampFloat",
        _ => return Option::None,
    })
}

/// `FUniversalObjectLocatorFragment` — polymorphic on a registered `FName`.
#[derive(Debug, Clone)]
pub struct LocatorFragment {
    pub fragment_type: FName,
    pub payload: Option<PropertyBlock>,
}

impl LocatorFragment {
    /// The struct the payload is read and written as, mapped from the
    /// fragment's registered type name (`subobj` is `SubObjectLocator`);
    /// `None` for an unmapped or empty type.
    pub fn payload_struct(&self) -> Option<&'static str> {
        super::text::locator_fragment_payload(self.fragment_type.as_str())
    }
}

/// `FText`: flags, then a history whose type byte decides everything after it.
#[derive(Debug, Clone)]
pub struct TextValue {
    pub flags: u32,
    pub history: TextHistory,
}

/// `ETextHistoryType`. The discriminant is kept on the variants that share a
/// body, because it is what the writer emits and the shapes are not otherwise
/// distinguishable.
#[derive(Debug, Clone)]
pub enum TextHistory {
    /// `None` (-1). Still writes a four-byte `bHasCultureInvariantString`, and
    /// the string itself when set.
    None { culture_invariant: Option<FStr> },
    /// `Base` (0).
    Base { namespace: FStr, key: FStr, source: FStr },
    /// `StringTableEntry` (11).
    StringTableEntry { table_id: FName, key: FStr },
    /// `OrderedFormat` (2) — **positional** arguments, with none of the names
    /// `ArgumentDataFormat` carries.
    OrderedFormat { source_fmt: Box<TextValue>, arguments: Vec<TextFormatArgument> },
    /// `NamedFormat` (1) and `ArgumentDataFormat` (3): both a count followed by
    /// name/value pairs. Only the latter appears in Campaign Evolved.
    ///
    /// The two encode their values differently: `NamedFormat` stores
    /// `FFormatArgumentValue`s, while `ArgumentDataFormat` stores
    /// `FFormatArgumentData`, where a gender is one byte and an unsigned value
    /// has no payload. `kind` decides which codec the arguments go through.
    NamedFormat {
        kind: i8,
        source_fmt: Box<TextValue>,
        arguments: Vec<(FStr, TextFormatArgument)>,
    },
    /// `AsNumber` (4), `AsPercent` (5), `AsCurrency` (6).
    AsNumber {
        kind: i8,
        /// `AsCurrency` leads with the currency code.
        currency_code: Option<FStr>,
        source_value: TextFormatArgument,
        options: Option<NumberFormattingOptions>,
        target_culture: FStr,
    },
    /// `AsDate` (7), `AsTime` (8) and `AsDateTime` (9) (TextHistory.cpp:1898,
    /// :1995, :2105). `SourceDateTime` is an `FDateTime`, i.e. a tick count.
    ///
    /// `AsDate` carries only a date style, `AsTime` only a time style, and
    /// `AsDateTime` both — plus a custom pattern when the date style is
    /// `EDateTimeStyle::Custom` (5).
    AsDateTime {
        kind: i8,
        source_date_time: i64,
        date_style: Option<i8>,
        time_style: Option<i8>,
        custom_pattern: Option<FStr>,
        time_zone: FStr,
        target_culture: FStr,
    },
    /// `Transform` (10) (TextHistory.cpp:2210) — a source text and the
    /// transformation applied to it.
    Transform { source_text: Box<TextValue>, transform_type: u8 },
    /// `TextGenerator` (12) (TextHistory.cpp:2728) — the generator's type name
    /// and, when it is not `None`, the bytes it was serialized with. Those
    /// bytes are read back by a generator registered at runtime, so the engine
    /// itself keeps them as a `TArray<uint8>`.
    TextGenerator { generator_type_id: FName, contents: Option<Vec<u8>> },
}

/// `FFormatArgumentValue`.
///
/// The type byte is part of the value, not a detail of parsing it: `Int` and
/// `UInt` are both eight bytes on the wire and `Float` and `Double` differ only
/// in width, so collapsing them — as the untyped reader did — loses the
/// information needed to write the argument back.
#[derive(Debug, Clone)]
pub enum TextFormatArgument {
    Int(i64),
    UInt(u64),
    Float(f32),
    Double(f64),
    Text(Box<TextValue>),
    /// `EFormatArgumentType::Gender` (Text.h:150). Written through the same
    /// union member as `UInt` (Text.cpp:1325), so it is eight bytes and only the
    /// tag distinguishes it.
    Gender(u64),
}

/// `FNumberFormattingOptions` — three `FArchive` bools, a rounding mode, then
/// four digit counts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NumberFormattingOptions {
    pub always_sign: bool,
    pub use_grouping: bool,
    pub rounding_mode: u8,
    pub minimum_integral_digits: i32,
    pub maximum_integral_digits: i32,
    pub minimum_fractional_digits: i32,
    pub maximum_fractional_digits: i32,
}

/// `FNiagaraDataInterfaceGPUParamInfo` — the HLSL symbol, the data-interface
/// class name, and the generated-function table.
///
/// There is no `ShaderParametersOffset` in the stream despite the `.usmap`
/// listing one.
#[derive(Debug, Clone)]
pub struct NiagaraGpuParamInfo {
    pub hlsl_symbol: FStr,
    pub di_class_name: FStr,
    pub generated_functions: Vec<NiagaraGeneratedFunction>,
}

/// One entry of `FNiagaraDataInterfaceGPUParamInfo::GeneratedFunctions`.
#[derive(Debug, Clone)]
pub struct NiagaraGeneratedFunction {
    pub definition_name: FName,
    pub instance_name: FStr,
    /// Name/value pairs.
    pub specifiers: Vec<(FName, FName)>,
    pub variadic_inputs: Vec<NiagaraVariableCommonReference>,
    pub variadic_outputs: Vec<NiagaraVariableCommonReference>,
    // No trailing `MiscUsageBitMask`: that field is gated on a later Niagara
    // custom version than this build writes.
}

/// `FNiagaraVariableCommonReference` — a name and an `FPackageIndex`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NiagaraVariableCommonReference {
    pub name: FName,
    pub underlying_type: i32,
}

/// `FMovieSceneFloatChannel` and its double-width twin. The key times and
/// values are bulk arrays carrying their own element size.
#[derive(Debug, Clone)]
pub struct MovieSceneChannel {
    pub pre_infinity_extrap: u8,
    pub post_infinity_extrap: u8,
    /// Key times — a bulk array, element size included.
    pub times: BulkArray,
    /// Key values, likewise.
    pub values: BulkArray,
    /// f32 for the float channel, f64 for the double one.
    pub default_value: f64,
    pub has_default_value: bool,
    pub tick_resolution_numerator: i32,
    pub tick_resolution_denominator: i32,
    pub show_curve: bool,
}

/// A `TArray` written with `BulkSerialize`: element size, count, then the
/// elements back to back.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BulkArray {
    pub element_size: i32,
    pub data: Vec<u8>,
}

/// `FPCGPoint`. Every field after the transform is optional, and the leading
/// mask says which are present — so a missing field and a zero field are
/// different things on the wire.
#[derive(Debug, Clone)]
pub struct PcgPoint {
    /// Inside a hand-written serializer an `FTransform` is written raw — an
    /// `FQuat` then translation and scale, 80 bytes — unlike an `FTransform`
    /// *property*, which goes through the unversioned schema.
    pub transform: [f64; 10],
    pub density: Option<f32>,
    pub bounds_min: Option<[f64; 3]>,
    pub bounds_max: Option<[f64; 3]>,
    pub color: Option<[f64; 4]>,
    pub steepness: Option<f32>,
    pub seed: Option<i32>,
    pub metadata_entry: Option<u64>,
}

/// `FWeightedRandomSampler` — parallel probability and alias tables, then the
/// total weight.
#[derive(Debug, Clone)]
pub struct WeightedRandomSampler {
    pub prob: Vec<f32>,
    pub alias: Vec<i32>,
    pub total_weight: f32,
}

/// `FSkeletalMeshSamplingRegionBuiltData`.
#[derive(Debug, Clone)]
pub struct SkeletalMeshSamplingRegion {
    pub triangle_indices: Vec<i32>,
    pub bone_indices: Vec<i32>,
    pub sampler: WeightedRandomSampler,
    /// Written *after* the sampler rather than in declaration order, and gated
    /// on `FNiagaraObjectVersion::SkeletalMeshVertexSampling`.
    pub vertices: Vec<i32>,
}

/// `FNiagaraVariableBase` — a `Name` and a `TypeDefHandle`, the handle
/// serializing an `FNiagaraTypeDefinition` **by value**, which has no serializer
/// of its own and so lands as an ordinary unversioned property block.
#[derive(Debug, Clone)]
pub struct NiagaraVariable {
    pub name: FName,
    /// `FNiagaraTypeDefinition`, a reflected block.
    pub type_def: PropertyBlock,
    pub payload: NiagaraPayload,
}

/// What each of the four subclasses appends after the base.
#[derive(Debug, Clone)]
pub enum NiagaraPayload {
    /// `FNiagaraVariableBase`, `FNiagaraDataChannelVariable` — nothing.
    None,
    /// `FNiagaraVariableWithOffset` — a stride into `ParameterData`.
    Offset(i32),
    /// `FNiagaraVariable` — an inline `TArray<uint8>` payload.
    VarData(Vec<u8>),
}

/// The struct names this module models. Anything not listed still takes the
/// retained-span path in [`super::structs`].
pub const MODELED: &[&str] = &[
    "NiagaraVariableBase",
    "NiagaraVariable",
    "NiagaraVariableWithOffset",
    "NiagaraDataChannelVariable",
    "MovieSceneFloatChannel",
    "MovieSceneDoubleChannel",
    "PCGPoint",
    "SkeletalMeshSamplingLODBuiltData",
    "SkeletalMeshSamplingRegionBuiltData",
    "NiagaraDataInterfaceGPUParamInfo",
    "Text",
    "MovieSceneEvalTemplatePtr",
    "MovieSceneTrackImplementationPtr",
    "MovieSceneSequenceInstanceDataPtr",
    "MovieSceneEvaluationFieldEntityTree",
    "MovieSceneSubSequenceTree",
    "ShaderValueTypeHandle",
    "PerQualityLevelInt",
    "PerQualityLevelFloat",
    "FontData",
    "MaterialOverrideNanite",
    "MovieSceneTimeWarpVariant",
    "UniversalObjectLocatorFragment",
    "InstancedPropertyBag",
    "MaterialLayersFunctionsTree",
];

impl TreeNode {
    fn read(r: &mut Reader) -> Result<Self> {
        Ok(TreeNode {
            range_lower_kind: r.u8()?,
            range_lower: r.i32()?,
            range_upper_kind: r.u8()?,
            range_upper: r.i32()?,
            parent_children_handle: r.i32()?,
            parent_index: r.i32()?,
            children_id: r.i32()?,
            data_id: r.i32()?,
        })
    }
    fn write(&self, ar: &mut impl Ar) -> Result<()> {
        ar.u8(&mut self.range_lower_kind.to_owned())?;
        ar.i32(&mut self.range_lower.to_owned())?;
        ar.u8(&mut self.range_upper_kind.to_owned())?;
        ar.i32(&mut self.range_upper.to_owned())?;
        ar.i32(&mut self.parent_children_handle.to_owned())?;
        ar.i32(&mut self.parent_index.to_owned())?;
        ar.i32(&mut self.children_id.to_owned())?;
        ar.i32(&mut self.data_id.to_owned())
    }
}

impl TreeEntry {
    fn read(r: &mut Reader) -> Result<Self> {
        Ok(TreeEntry { start: r.i32()?, size: r.i32()?, capacity: r.i32()? })
    }
    fn write(&self, ar: &mut impl Ar) -> Result<()> {
        ar.i32(&mut self.start.to_owned())?;
        ar.i32(&mut self.size.to_owned())?;
        ar.i32(&mut self.capacity.to_owned())
    }
}

impl ShaderValueType {
    fn read(r: &mut Reader, depth: usize) -> Result<Self> {
        if depth > super::limits::MAX_DEPTH {
            anyhow::bail!("shader value type nested too deep");
        }
        const STRUCT: u8 = 4;
        let kind = r.u8()?;
        let is_dynamic_array = r.u32()? != 0;
        let body = if kind == STRUCT {
            let name = r.fname()?;
            let n = count(r, "shader value type struct elements")?;
            let mut elements = Vec::with_capacity(n.min(super::limits::PREALLOC_CAP));
            for _ in 0..n {
                elements.push((r.fname()?, ShaderValueType::read(r, depth + 1)?));
            }
            ShaderValueTypeBody::Struct { name, elements }
        } else {
            // EShaderFundamentalDimensionType: Scalar 0, Vector 1, Matrix 2 —
            // each implying how many `uint8` counts follow.
            let dimension = r.u8()?;
            let n = match dimension {
                1 => 1,
                2 => 2,
                _ => 0,
            };
            let mut counts = Vec::with_capacity(n);
            for _ in 0..n {
                counts.push(r.u8()?);
            }
            ShaderValueTypeBody::Dimension { dimension, counts }
        };
        Ok(ShaderValueType { kind, is_dynamic_array, body })
    }
    fn write(&self, ar: &mut impl Ar) -> Result<()> {
        ar.u8(&mut self.kind.to_owned())?;
        ar.u32(&mut (self.is_dynamic_array as u32))?;
        match &self.body {
            ShaderValueTypeBody::Struct { name, elements } => {
                ar.fname(&mut name.clone())?;
                ar.i32(&mut (elements.len() as i32))?;
                for (n, t) in elements {
                    ar.fname(&mut n.clone())?;
                    t.write(ar)?;
                }
            }
            ShaderValueTypeBody::Dimension { dimension, counts } => {
                ar.u8(&mut dimension.to_owned())?;
                for c in counts {
                    ar.u8(&mut c.to_owned())?;
                }
            }
        }
        Ok(())
    }
}

impl TextFormatArgument {
    fn read(r: &mut Reader, depth: usize) -> Result<Self> {
        let ty = r.u8()? as i8;
        Ok(match ty {
            0 => TextFormatArgument::Int(r.u64()? as i64),
            1 => TextFormatArgument::UInt(r.u64()?),
            2 => TextFormatArgument::Float(r.f32()?),
            3 => TextFormatArgument::Double(r.f64()?),
            4 => TextFormatArgument::Text(Box::new(TextValue::read(r, depth + 1)?)),
            5 => TextFormatArgument::Gender(r.u64()?),
            other => anyhow::bail!("FText format argument type {other} not modeled (@ {})", r.o - 1),
        })
    }
    fn write(&self, ar: &mut impl Ar) -> Result<()> {
        match self {
            TextFormatArgument::Int(v) => {
                ar.u8(&mut 0)?;
                ar.u64(&mut (*v as u64))
            }
            TextFormatArgument::UInt(v) => {
                ar.u8(&mut 1)?;
                ar.u64(&mut v.to_owned())
            }
            TextFormatArgument::Float(v) => {
                ar.u8(&mut 2)?;
                ar.f32(&mut v.to_owned())
            }
            TextFormatArgument::Double(v) => {
                ar.u8(&mut 3)?;
                ar.f64(&mut v.to_owned())
            }
            TextFormatArgument::Text(t) => {
                ar.u8(&mut 4)?;
                t.write(ar)
            }
            TextFormatArgument::Gender(v) => {
                ar.u8(&mut 5)?;
                ar.u64(&mut v.to_owned())
            }
        }
    }
    /// The `FFormatArgumentData` encoding that `ArgumentDataFormat` (history
    /// kind 3) uses, which is not the `FFormatArgumentValue` one above:
    /// `operator<<(FStructuredArchive::FSlot, FFormatArgumentData&)`
    /// (Text.cpp) writes a gender as a single `uint8` and has no case for
    /// `UInt`, so an unsigned argument carries no payload at all. Reading
    /// either with the eight-byte value codec loses the stream's position.
    fn read_data(r: &mut Reader, depth: usize) -> Result<Self> {
        let ty = r.u8()? as i8;
        Ok(match ty {
            0 => TextFormatArgument::Int(r.u64()? as i64),
            1 => TextFormatArgument::UInt(0),
            2 => TextFormatArgument::Float(r.f32()?),
            3 => TextFormatArgument::Double(r.f64()?),
            4 => TextFormatArgument::Text(Box::new(TextValue::read(r, depth + 1)?)),
            5 => TextFormatArgument::Gender(u64::from(r.u8()?)),
            other => anyhow::bail!("FText format argument type {other} not modeled (@ {})", r.o - 1),
        })
    }
    /// Write in the `FFormatArgumentData` encoding (see [`Self::read_data`]).
    /// A value that encoding cannot hold is refused rather than truncated.
    fn write_data(&self, ar: &mut impl Ar) -> Result<()> {
        match self {
            TextFormatArgument::UInt(v) => {
                if *v != 0 {
                    anyhow::bail!(
                        "an ArgumentDataFormat text cannot store the unsigned argument {v}: \
                         the engine writes no value for that type"
                    );
                }
                ar.u8(&mut 1)
            }
            TextFormatArgument::Gender(v) => {
                let Ok(mut byte) = u8::try_from(*v) else {
                    anyhow::bail!("gender argument {v} does not fit the one byte ArgumentDataFormat stores");
                };
                ar.u8(&mut 5)?;
                ar.u8(&mut byte)
            }
            other => other.write(ar),
        }
    }
    fn semantic_eq(&self, o: &TextFormatArgument) -> bool {
        use TextFormatArgument::*;
        match (self, o) {
            (Int(a), Int(b)) => a == b,
            (UInt(a), UInt(b)) => a == b,
            (Float(a), Float(b)) => a.to_bits() == b.to_bits(),
            (Double(a), Double(b)) => a.to_bits() == b.to_bits(),
            (Text(a), Text(b)) => a.semantic_eq(b),
            (Gender(a), Gender(b)) => a == b,
            _ => false,
        }
    }
}

impl TextValue {
    pub(super) fn read(r: &mut Reader, depth: usize) -> Result<Self> {
        if depth > 16 {
            anyhow::bail!("FText nesting too deep @ {}", r.o);
        }
        let flags = r.u32()?;
        let kind = r.u8()? as i8;
        let history = match kind {
            -1 => TextHistory::None {
                culture_invariant: if r.u32()? != 0 { Some(r.fstring()?) } else { None },
            },
            0 => TextHistory::Base {
                namespace: r.fstring()?,
                key: r.fstring()?,
                source: r.fstring()?,
            },
            11 => TextHistory::StringTableEntry { table_id: r.fname()?, key: r.fstring()? },
            2 => {
                let source_fmt = Box::new(TextValue::read(r, depth + 1)?);
                let n = count(r, "FText ordered arguments")?;
                let mut arguments = Vec::with_capacity(n.min(super::limits::PREALLOC_CAP));
                for _ in 0..n {
                    arguments.push(TextFormatArgument::read(r, depth + 1)?);
                }
                TextHistory::OrderedFormat { source_fmt, arguments }
            }
            1 | 3 => {
                let source_fmt = Box::new(TextValue::read(r, depth + 1)?);
                let n = count(r, "FText arguments")?;
                let mut arguments = Vec::with_capacity(n.min(super::limits::PREALLOC_CAP));
                for _ in 0..n {
                    let name = r.fstring()?;
                    let value = if kind == 3 {
                        TextFormatArgument::read_data(r, depth + 1)?
                    } else {
                        TextFormatArgument::read(r, depth + 1)?
                    };
                    arguments.push((name, value));
                }
                TextHistory::NamedFormat { kind, source_fmt, arguments }
            }
            4..=6 => {
                let currency_code = if kind == 6 { Some(r.fstring()?) } else { None };
                let source_value = TextFormatArgument::read(r, depth + 1)?;
                let options = if r.u32()? != 0 {
                    Some(NumberFormattingOptions {
                        always_sign: r.u32()? != 0,
                        use_grouping: r.u32()? != 0,
                        rounding_mode: r.u8()?,
                        minimum_integral_digits: r.i32()?,
                        maximum_integral_digits: r.i32()?,
                        minimum_fractional_digits: r.i32()?,
                        maximum_fractional_digits: r.i32()?,
                    })
                } else {
                    None
                };
                TextHistory::AsNumber {
                    kind,
                    currency_code,
                    source_value,
                    options,
                    target_culture: r.fstring()?,
                }
            }
            // `EDateTimeStyle::Custom` is 5 (Text.h:133).
            7..=9 => {
                let source_date_time = r.u64()? as i64;
                let date_style = (kind != 8).then(|| r.u8().map(|v| v as i8)).transpose()?;
                let time_style = (kind != 7).then(|| r.u8().map(|v| v as i8)).transpose()?;
                let custom_pattern = (kind == 9 && date_style == Some(5))
                    .then(|| r.fstring())
                    .transpose()?;
                TextHistory::AsDateTime {
                    kind,
                    source_date_time,
                    date_style,
                    time_style,
                    custom_pattern,
                    time_zone: r.fstring()?,
                    target_culture: r.fstring()?,
                }
            }
            10 => TextHistory::Transform {
                source_text: Box::new(TextValue::read(r, depth + 1)?),
                transform_type: r.u8()?,
            },
            12 => {
                let generator_type_id = r.fname()?;
                let contents = (generator_type_id.as_str() != "None")
                    .then(|| -> Result<Vec<u8>> {
                        let n = super::limits::bounded(
                            r.i32()?,
                            super::limits::MAX_NATIVE_COUNT,
                            "text generator contents",
                            r.o - 4,
                        )?;
                        Ok(r.take(n)?.to_vec())
                    })
                    .transpose()?;
                TextHistory::TextGenerator { generator_type_id, contents }
            }
            other => anyhow::bail!("FText history type {other} not modeled (@ {})", r.o - 1),
        };
        Ok(TextValue { flags, history })
    }

    pub(super) fn write(&self, ar: &mut impl Ar) -> Result<()> {
        ar.u32(&mut self.flags.to_owned())?;
        match &self.history {
            TextHistory::None { culture_invariant } => {
                ar.u8(&mut (-1i8 as u8))?;
                match culture_invariant {
                    Some(s) => {
                        ar.u32(&mut 1)?;
                        ar.fstring(&mut s.clone())?;
                    }
                    None => ar.u32(&mut 0)?,
                }
            }
            TextHistory::Base { namespace, key, source } => {
                ar.u8(&mut 0)?;
                ar.fstring(&mut namespace.clone())?;
                ar.fstring(&mut key.clone())?;
                ar.fstring(&mut source.clone())?;
            }
            TextHistory::StringTableEntry { table_id, key } => {
                ar.u8(&mut 11)?;
                ar.fname(&mut table_id.clone())?;
                ar.fstring(&mut key.clone())?;
            }
            TextHistory::OrderedFormat { source_fmt, arguments } => {
                ar.u8(&mut 2)?;
                source_fmt.write(ar)?;
                ar.i32(&mut (arguments.len() as i32))?;
                for a in arguments {
                    a.write(ar)?;
                }
            }
            TextHistory::NamedFormat { kind, source_fmt, arguments } => {
                ar.u8(&mut (*kind as u8))?;
                source_fmt.write(ar)?;
                ar.i32(&mut (arguments.len() as i32))?;
                for (name, a) in arguments {
                    ar.fstring(&mut name.clone())?;
                    if *kind == 3 {
                        a.write_data(ar)?;
                    } else {
                        a.write(ar)?;
                    }
                }
            }
            TextHistory::AsNumber {
                kind,
                currency_code,
                source_value,
                options,
                target_culture,
            } => {
                ar.u8(&mut (*kind as u8))?;
                // Only `AsCurrency` carries one, so the pairing is checked
                // rather than assumed.
                match (currency_code, *kind == 6) {
                    (Some(c), true) => ar.fstring(&mut c.clone())?,
                    (None, false) => {}
                    _ => anyhow::bail!("currency code does not match FText history type {kind}"),
                }
                source_value.write(ar)?;
                match options {
                    Some(o) => {
                        ar.u32(&mut 1)?;
                        ar.u32(&mut (o.always_sign as u32))?;
                        ar.u32(&mut (o.use_grouping as u32))?;
                        ar.u8(&mut o.rounding_mode.to_owned())?;
                        for v in [
                            o.minimum_integral_digits,
                            o.maximum_integral_digits,
                            o.minimum_fractional_digits,
                            o.maximum_fractional_digits,
                        ] {
                            ar.i32(&mut v.to_owned())?;
                        }
                    }
                    None => ar.u32(&mut 0)?,
                }
                ar.fstring(&mut target_culture.clone())?;
            }
            TextHistory::AsDateTime {
                kind,
                source_date_time,
                date_style,
                time_style,
                custom_pattern,
                time_zone,
                target_culture,
            } => {
                ar.u8(&mut (*kind as u8))?;
                ar.u64(&mut (*source_date_time as u64))?;
                // Which styles exist is decided by the history type, so a model
                // that disagrees with its own kind would change the length.
                match (date_style, *kind != 8) {
                    (Some(v), true) => ar.u8(&mut (*v as u8))?,
                    (None, false) => {}
                    _ => anyhow::bail!("date style does not match FText history type {kind}"),
                }
                match (time_style, *kind != 7) {
                    (Some(v), true) => ar.u8(&mut (*v as u8))?,
                    (None, false) => {}
                    _ => anyhow::bail!("time style does not match FText history type {kind}"),
                }
                match (custom_pattern, *kind == 9 && *date_style == Some(5)) {
                    (Some(p), true) => ar.fstring(&mut p.clone())?,
                    (None, false) => {}
                    _ => anyhow::bail!("custom pattern does not match the date style"),
                }
                ar.fstring(&mut time_zone.clone())?;
                ar.fstring(&mut target_culture.clone())?;
            }
            TextHistory::Transform { source_text, transform_type } => {
                ar.u8(&mut 10)?;
                source_text.write(ar)?;
                ar.u8(&mut transform_type.to_owned())?;
            }
            TextHistory::TextGenerator { generator_type_id, contents } => {
                ar.u8(&mut 12)?;
                ar.fname(&mut generator_type_id.clone())?;
                match (contents, generator_type_id.as_str() != "None") {
                    (Some(c), true) => {
                        ar.i32(&mut (c.len() as i32))?;
                        let n = c.len();
                        ar.put_bytes(c, n)?;
                    }
                    (None, false) => {}
                    _ => anyhow::bail!("generator contents do not match the generator type"),
                }
            }
        }
        Ok(())
    }

    fn semantic_eq(&self, o: &TextValue) -> bool {
        use TextHistory::*;
        if self.flags != o.flags {
            return false;
        }
        // `FStr`'s derived `==` already compares the encoding (`wide`).
        match (&self.history, &o.history) {
            (None { culture_invariant: a }, None { culture_invariant: b }) => match (a, b) {
                (Some(x), Some(y)) => x == y,
                (Option::None, Option::None) => true,
                _ => false,
            },
            (Base { namespace: a1, key: a2, source: a3 }, Base { namespace: b1, key: b2, source: b3 }) => {
                a1 == b1 && a2 == b2 && a3 == b3
            }
            (StringTableEntry { table_id: a1, key: a2 }, StringTableEntry { table_id: b1, key: b2 }) => {
                a1 == b1 && a2 == b2
            }
            (OrderedFormat { source_fmt: a1, arguments: a2 }, OrderedFormat { source_fmt: b1, arguments: b2 }) => {
                a1.semantic_eq(b1)
                    && a2.len() == b2.len()
                    && a2.iter().zip(b2).all(|(x, y)| x.semantic_eq(y))
            }
            (NamedFormat { kind: a0, source_fmt: a1, arguments: a2 }, NamedFormat { kind: b0, source_fmt: b1, arguments: b2 }) => {
                a0 == b0
                    && a1.semantic_eq(b1)
                    && a2.len() == b2.len()
                    && a2.iter().zip(b2).all(|((n, x), (m, y))| n == m && x.semantic_eq(y))
            }
            (
                AsNumber { kind: a0, currency_code: a1, source_value: a2, options: a3, target_culture: a4 },
                AsNumber { kind: b0, currency_code: b1, source_value: b2, options: b3, target_culture: b4 },
            ) => {
                a0 == b0
                    && match (a1, b1) {
                        (Some(x), Some(y)) => x == y,
                        (Option::None, Option::None) => true,
                        _ => false,
                    }
                    && a2.semantic_eq(b2)
                    && a3 == b3
                    && a4 == b4
            }
            (
                AsDateTime { kind: a0, source_date_time: a1, date_style: a2, time_style: a3, custom_pattern: a4, time_zone: a5, target_culture: a6 },
                AsDateTime { kind: b0, source_date_time: b1, date_style: b2, time_style: b3, custom_pattern: b4, time_zone: b5, target_culture: b6 },
            ) => {
                a0 == b0
                    && a1 == b1
                    && a2 == b2
                    && a3 == b3
                    && match (a4, b4) {
                        (Some(x), Some(y)) => x == y,
                        (Option::None, Option::None) => true,
                        _ => false,
                    }
                    && a5 == b5
                    && a6 == b6
            }
            (
                Transform { source_text: a1, transform_type: a2 },
                Transform { source_text: b1, transform_type: b2 },
            ) => a1.semantic_eq(b1) && a2 == b2,
            (
                TextGenerator { generator_type_id: a1, contents: a2 },
                TextGenerator { generator_type_id: b1, contents: b2 },
            ) => a1 == b1 && a2 == b2,
            _ => false,
        }
    }
}

impl NiagaraGeneratedFunction {
    fn read(r: &mut Reader) -> Result<Self> {
        let definition_name = r.fname()?;
        let instance_name = r.fstring()?;
        let n = count(r, "Specifiers")?;
        let mut specifiers = Vec::with_capacity(n.min(super::limits::PREALLOC_CAP));
        for _ in 0..n {
            specifiers.push((r.fname()?, r.fname()?));
        }
        let mut refs = [Vec::new(), Vec::new()];
        for slot in refs.iter_mut() {
            let n = count(r, "variadic references")?;
            slot.reserve(n.min(super::limits::PREALLOC_CAP));
            for _ in 0..n {
                slot.push(NiagaraVariableCommonReference {
                    name: r.fname()?,
                    underlying_type: r.i32()?,
                });
            }
        }
        let [variadic_inputs, variadic_outputs] = refs;
        Ok(NiagaraGeneratedFunction {
            definition_name,
            instance_name,
            specifiers,
            variadic_inputs,
            variadic_outputs,
        })
    }

    fn write(&self, ar: &mut impl Ar) -> Result<()> {
        ar.fname(&mut self.definition_name.clone())?;
        ar.fstring(&mut self.instance_name.clone())?;
        ar.i32(&mut (self.specifiers.len() as i32))?;
        for (k, v) in &self.specifiers {
            ar.fname(&mut k.clone())?;
            ar.fname(&mut v.clone())?;
        }
        for list in [&self.variadic_inputs, &self.variadic_outputs] {
            ar.i32(&mut (list.len() as i32))?;
            for e in list {
                ar.fname(&mut e.name.clone())?;
                ar.i32(&mut e.underlying_type.to_owned())?;
            }
        }
        Ok(())
    }

    fn semantic_eq(&self, o: &NiagaraGeneratedFunction) -> bool {
        self.definition_name == o.definition_name
            && self.instance_name == o.instance_name
            && self.specifiers == o.specifiers
            && self.variadic_inputs == o.variadic_inputs
            && self.variadic_outputs == o.variadic_outputs
    }
}

/// A count read from the file, bounded before it is trusted.
fn count(r: &mut Reader, what: &str) -> Result<usize> {
    let n = r.i32()?;
    super::limits::bounded(n, super::limits::MAX_CONTAINER_ELEMENTS, what, r.o - 4)
}

impl BulkArray {
    fn read(r: &mut Reader, what: &str) -> Result<Self> {
        let element_size = r.i32()?;
        let n = count(r, what)?;
        // `BulkSerialize` writes `sizeof(T)`. With no positive size the count
        // could not be kept, and would be written back as 0.
        if element_size <= 0 && n > 0 {
            anyhow::bail!("{what}: {n} elements of size {element_size}");
        }
        let bytes = n
            .checked_mul(element_size.max(0) as usize)
            .ok_or_else(|| anyhow::anyhow!("{what} size overflow"))?;
        Ok(BulkArray { element_size, data: r.take(bytes)?.to_vec() })
    }
    fn write(&self, ar: &mut impl Ar) -> Result<()> {
        if self.element_size > 0 && !self.data.len().is_multiple_of(self.element_size as usize) {
            anyhow::bail!("bulk array data is not a whole number of elements");
        }
        // With no element size the count goes out as 0, so any bytes after it
        // would be read as whatever follows the array.
        if self.element_size <= 0 && !self.data.is_empty() {
            anyhow::bail!("bulk array has data but an element size of {}", self.element_size);
        }
        ar.i32(&mut self.element_size.to_owned())?;
        let n = if self.element_size > 0 {
            (self.data.len() / self.element_size as usize) as i32
        } else {
            0
        };
        ar.i32(&mut n.to_owned())?;
        let len = self.data.len();
        ar.put_bytes(&self.data, len)
    }
}

impl WeightedRandomSampler {
    fn read(r: &mut Reader) -> Result<Self> {
        let n = count(r, "sampler prob")?;
        let mut prob = Vec::with_capacity(n.min(super::limits::PREALLOC_CAP));
        for _ in 0..n {
            prob.push(r.f32()?);
        }
        let n = count(r, "sampler alias")?;
        let mut alias = Vec::with_capacity(n.min(super::limits::PREALLOC_CAP));
        for _ in 0..n {
            alias.push(r.i32()?);
        }
        Ok(WeightedRandomSampler { prob, alias, total_weight: r.f32()? })
    }
    fn write(&self, ar: &mut impl Ar) -> Result<()> {
        ar.i32(&mut (self.prob.len() as i32))?;
        for p in &self.prob {
            ar.f32(&mut p.to_owned())?;
        }
        ar.i32(&mut (self.alias.len() as i32))?;
        for a in &self.alias {
            ar.i32(&mut a.to_owned())?;
        }
        ar.f32(&mut self.total_weight.to_owned())
    }
    fn semantic_eq(&self, o: &WeightedRandomSampler) -> bool {
        self.prob.len() == o.prob.len()
            && self.prob.iter().zip(&o.prob).all(|(a, b)| a.to_bits() == b.to_bits())
            && self.alias == o.alias
            && self.total_weight.to_bits() == o.total_weight.to_bits()
    }
}

fn read_i32_array(r: &mut Reader, what: &str) -> Result<Vec<i32>> {
    let n = count(r, what)?;
    let mut v = Vec::with_capacity(n.min(super::limits::PREALLOC_CAP));
    for _ in 0..n {
        v.push(r.i32()?);
    }
    Ok(v)
}
fn write_i32_array(ar: &mut impl Ar, v: &[i32]) -> Result<()> {
    ar.i32(&mut (v.len() as i32))?;
    for x in v {
        ar.i32(&mut x.to_owned())?;
    }
    Ok(())
}
fn read_f64s<const N: usize>(r: &mut Reader) -> Result<[f64; N]> {
    let mut out = [0.0; N];
    for slot in out.iter_mut() {
        *slot = r.f64()?;
    }
    Ok(out)
}
fn write_f64s(ar: &mut impl Ar, v: &[f64]) -> Result<()> {
    for x in v {
        ar.f64(&mut x.to_owned())?;
    }
    Ok(())
}
fn f64_bits_eq(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

impl HandWritten {
    /// Whether `name` is a struct [`HandWritten::read`] decodes to this
    /// variant, so the value can be written under it.
    ///
    /// Mirrors the name arms of `read` (and `Text`, which the property layer
    /// reads); a name added there must be added here too, or values of it
    /// will refuse to write.
    pub fn accepts(&self, name: &str) -> bool {
        match self {
            HandWritten::NiagaraVariable(_) => matches!(
                name,
                "NiagaraVariableBase"
                    | "NiagaraVariable"
                    | "NiagaraVariableWithOffset"
                    | "NiagaraDataChannelVariable"
            ),
            HandWritten::MovieSceneChannel(_) => {
                matches!(name, "MovieSceneFloatChannel" | "MovieSceneDoubleChannel")
            }
            HandWritten::PcgPoint(_) => name == "PCGPoint",
            HandWritten::SkeletalMeshSamplingLod(_) => name == "SkeletalMeshSamplingLODBuiltData",
            HandWritten::SkeletalMeshSamplingRegion(_) => {
                name == "SkeletalMeshSamplingRegionBuiltData"
            }
            HandWritten::NiagaraGpuParamInfo(_) => name == "NiagaraDataInterfaceGPUParamInfo",
            HandWritten::Text(_) => name == "Text",
            HandWritten::MovieSceneInlineValue(_) => matches!(
                name,
                "MovieSceneEvalTemplatePtr"
                    | "MovieSceneTrackImplementationPtr"
                    | "MovieSceneSequenceInstanceDataPtr"
            ),
            HandWritten::EvaluationTree(_) => matches!(
                name,
                "MovieSceneEvaluationFieldEntityTree" | "MovieSceneSubSequenceTree"
            ),
            HandWritten::ShaderValueType(_) => name == "ShaderValueTypeHandle",
            HandWritten::PerQualityLevel(_) => {
                matches!(name, "PerQualityLevelInt" | "PerQualityLevelFloat")
            }
            HandWritten::FontData(_) => name == "FontData",
            HandWritten::MaterialOverrideNanite(_) => name == "MaterialOverrideNanite",
            HandWritten::TimeWarpVariant(_) => name == "MovieSceneTimeWarpVariant",
            HandWritten::LocatorFragment(_) => name == "UniversalObjectLocatorFragment",
            HandWritten::InstancedPropertyBag(_) => name == "InstancedPropertyBag",
            HandWritten::MaterialLayersTree(_) => name == "MaterialLayersFunctionsTree",
        }
    }

    /// The variant's name, for messages.
    fn variant_name(&self) -> &'static str {
        match self {
            HandWritten::NiagaraVariable(_) => "NiagaraVariable",
            HandWritten::MovieSceneChannel(_) => "MovieSceneChannel",
            HandWritten::PcgPoint(_) => "PcgPoint",
            HandWritten::SkeletalMeshSamplingLod(_) => "SkeletalMeshSamplingLod",
            HandWritten::SkeletalMeshSamplingRegion(_) => "SkeletalMeshSamplingRegion",
            HandWritten::NiagaraGpuParamInfo(_) => "NiagaraGpuParamInfo",
            HandWritten::Text(_) => "Text",
            HandWritten::MovieSceneInlineValue(_) => "MovieSceneInlineValue",
            HandWritten::EvaluationTree(_) => "EvaluationTree",
            HandWritten::ShaderValueType(_) => "ShaderValueType",
            HandWritten::PerQualityLevel(_) => "PerQualityLevel",
            HandWritten::FontData(_) => "FontData",
            HandWritten::MaterialOverrideNanite(_) => "MaterialOverrideNanite",
            HandWritten::TimeWarpVariant(_) => "TimeWarpVariant",
            HandWritten::LocatorFragment(_) => "LocatorFragment",
            HandWritten::InstancedPropertyBag(_) => "InstancedPropertyBag",
            HandWritten::MaterialLayersTree(_) => "MaterialLayersTree",
        }
    }

    /// Read `name`, or `None` if it is not modeled here yet.
    pub(super) fn read(
        r: &mut Reader,
        name: &str,
        usmap: &Usmap,
        depth: usize,
    ) -> Result<Option<Self>> {
        Ok(match name {
            "NiagaraVariableBase" | "NiagaraVariable" | "NiagaraVariableWithOffset"
            | "NiagaraDataChannelVariable" => {
                let var_name = r.fname()?;
                let type_def = read_struct(r, "NiagaraTypeDefinition", usmap, depth + 1)?;
                let payload = match name {
                    "NiagaraVariableWithOffset" => NiagaraPayload::Offset(r.i32()?),
                    "NiagaraVariable" => {
                        let n = r.i32()?;
                        let n = super::limits::bounded(
                            n,
                            super::limits::MAX_CONTAINER_ELEMENTS,
                            "NiagaraVariable VarData",
                            r.o - 4,
                        )?;
                        NiagaraPayload::VarData(r.take(n)?.to_vec())
                    }
                    _ => NiagaraPayload::None,
                };
                Some(HandWritten::NiagaraVariable(NiagaraVariable {
                    name: var_name,
                    type_def,
                    payload,
                }))
            }
            "MovieSceneFloatChannel" | "MovieSceneDoubleChannel" => {
                let wide = name == "MovieSceneDoubleChannel";
                Some(HandWritten::MovieSceneChannel(MovieSceneChannel {
                    pre_infinity_extrap: r.u8()?,
                    post_infinity_extrap: r.u8()?,
                    times: BulkArray::read(r, "channel times")?,
                    values: BulkArray::read(r, "channel values")?,
                    default_value: if wide { r.f64()? } else { r.f32()? as f64 },
                    has_default_value: r.u32()? != 0,
                    tick_resolution_numerator: r.i32()?,
                    tick_resolution_denominator: r.i32()?,
                    show_curve: r.u32()? != 0,
                }))
            }
            "PCGPoint" => {
                let mask = r.u8()?;
                let transform = read_f64s::<10>(r)?;
                Some(HandWritten::PcgPoint(PcgPoint {
                    transform,
                    density: if mask & 1 != 0 { Some(r.f32()?) } else { None },
                    bounds_min: if mask & 2 != 0 { Some(read_f64s::<3>(r)?) } else { None },
                    bounds_max: if mask & 4 != 0 { Some(read_f64s::<3>(r)?) } else { None },
                    color: if mask & 8 != 0 { Some(read_f64s::<4>(r)?) } else { None },
                    steepness: if mask & 16 != 0 { Some(r.f32()?) } else { None },
                    seed: if mask & 32 != 0 { Some(r.i32()?) } else { None },
                    metadata_entry: if mask & 64 != 0 { Some(r.u64()?) } else { None },
                }))
            }
            "SkeletalMeshSamplingLODBuiltData" => Some(HandWritten::SkeletalMeshSamplingLod(
                WeightedRandomSampler::read(r)?,
            )),
            "MovieSceneEvalTemplatePtr" | "MovieSceneTrackImplementationPtr"
            | "MovieSceneSequenceInstanceDataPtr" => {
                let type_name = r.fstring()?;
                let payload = if type_name.is_empty() {
                    Option::None
                } else {
                    let short = inline_value_struct(&type_name).unwrap_or(&type_name).to_string();
                    Some(read_struct(r, &short, usmap, depth + 1)?)
                };
                Some(HandWritten::MovieSceneInlineValue(MovieSceneInlineValue {
                    type_name,
                    payload,
                }))
            }
            "MovieSceneEvaluationFieldEntityTree" | "MovieSceneSubSequenceTree" => {
                let root = TreeNode::read(r)?;
                let n = count(r, "child node entries")?;
                let mut child_entries = Vec::with_capacity(n.min(super::limits::PREALLOC_CAP));
                for _ in 0..n {
                    child_entries.push(TreeEntry::read(r)?);
                }
                let n = count(r, "child nodes")?;
                let mut child_nodes = Vec::with_capacity(n.min(super::limits::PREALLOC_CAP));
                for _ in 0..n {
                    child_nodes.push(TreeNode::read(r)?);
                }
                let n = count(r, "data entries")?;
                let mut data_entries = Vec::with_capacity(n.min(super::limits::PREALLOC_CAP));
                for _ in 0..n {
                    data_entries.push(TreeEntry::read(r)?);
                }
                let n = count(r, "data items")?;
                let mut items = Vec::with_capacity(n.min(super::limits::PREALLOC_CAP));
                let sub = name == "MovieSceneSubSequenceTree";
                for _ in 0..n {
                    items.push(if sub {
                        TreeItem::SubSequence { sequence_id: r.u32()?, flags: r.u8()? }
                    } else {
                        TreeItem::EntityAndMetaDataIndex { entity: r.i32()?, meta_data: r.i32()? }
                    });
                }
                Some(HandWritten::EvaluationTree(EvaluationTree {
                    root,
                    child_entries,
                    child_nodes,
                    data_entries,
                    items,
                }))
            }
            "ShaderValueTypeHandle" => {
                Some(HandWritten::ShaderValueType(ShaderValueType::read(r, depth)?))
            }
            "PerQualityLevelInt" | "PerQualityLevelFloat" => {
                let cooked = r.u32()? != 0;
                let default_bits = r.i32()?;
                let n = count(r, "PerQuality overrides")?;
                let mut overrides = Vec::with_capacity(n.min(super::limits::PREALLOC_CAP));
                for _ in 0..n {
                    overrides.push((r.i32()?, r.i32()?));
                }
                Some(HandWritten::PerQualityLevel(PerQualityLevel {
                    cooked,
                    default_bits,
                    overrides,
                }))
            }
            "FontData" => {
                if r.u32()? == 0 {
                    anyhow::bail!("uncooked FFontData uses the tagged-property form");
                }
                let font_face_asset = r.i32()?;
                let inline_face = if font_face_asset == 0 {
                    Some(InlineFontFace {
                        filename: r.fstring()?,
                        hinting: r.u8()?,
                        loading_policy: r.u8()?,
                    })
                } else {
                    Option::None
                };
                Some(HandWritten::FontData(FontData {
                    font_face_asset,
                    inline_face,
                    sub_face_index: r.i32()?,
                }))
            }
            "MaterialOverrideNanite" => {
                let cooked = r.i32()? != 0;
                let override_material = if cooked { Some(r.i32()?) } else { Option::None };
                Some(HandWritten::MaterialOverrideNanite(MaterialOverrideNanite {
                    cooked,
                    override_material,
                    properties: read_struct(r, name, usmap, depth + 1)?,
                }))
            }
            "MovieSceneTimeWarpVariant" => Some(HandWritten::TimeWarpVariant(
                if r.u32()? != 0 {
                    TimeWarpVariant::Literal(f64::from_bits(r.u64()?))
                } else {
                    let kind = r.u8()?;
                    let (object, payload) = match kind {
                        0 => (Option::None, Option::None),
                        1 => (Some(r.i32()?), Option::None),
                        _ => {
                            let Some(s) = time_warp_struct(kind) else {
                                anyhow::bail!("unknown EMovieSceneTimeWarpType {kind}");
                            };
                            (Option::None, Some(read_struct(r, s, usmap, depth + 1)?))
                        }
                    };
                    TimeWarpVariant::Typed { kind, object, payload }
                },
            )),
            "UniversalObjectLocatorFragment" => {
                let fragment_type = r.fname()?;
                let payload = match super::text::locator_fragment_payload(&fragment_type) {
                    Some("") => Option::None,
                    Some(s) => Some(read_struct(r, s, usmap, depth + 1)?),
                    Option::None => anyhow::bail!(
                        "unmapped universal object locator fragment type '{fragment_type}'"
                    ),
                };
                Some(HandWritten::LocatorFragment(LocatorFragment { fragment_type, payload }))
            }
            "InstancedPropertyBag" => {
                let (descriptors, serial_size, values) = if r.u32()? != 0 {
                    let n = count(r, "property bag descriptors")?;
                    let mut descs = Vec::with_capacity(n.min(super::limits::PREALLOC_CAP));
                    for _ in 0..n {
                        let value_type_object = r.i32()?;
                        let mut id = super::ue_struct::Guid::default();
                        id.serialize(r)?;
                        let name = r.fname()?;
                        let value_type = PropertyBagPropertyType::from_u8(r.u8()?);
                        let containers = r.u8()? as usize;
                        let container_types = r
                            .take(containers)?
                            .iter()
                            .map(|b| PropertyBagContainerType::from_u8(*b))
                            .collect();
                        if r.u32()? != 0 {
                            anyhow::bail!(
                                "property-bag descriptor carries editor-only metadata"
                            );
                        }
                        descs.push(PropertyBagDesc {
                            value_type_object,
                            id,
                            name,
                            value_type,
                            container_types,
                        });
                    }
                    let serial = r.i32()?;
                    let at = r.o;
                    let schema = property_bag_schema(&descs, r.resolver)?;
                    let slots: Vec<(&UsmapProperty, u8, &str)> =
                        schema.iter().map(|p| (p, 0u8, "PropertyBag")).collect();
                    let values =
                        super::block::read_struct_with_schema(r, "PropertyBag", &slots, usmap, depth + 1)?;
                    if r.o - at != serial.max(0) as usize {
                        anyhow::bail!(
                            "property bag block consumed {} bytes, the file declares {serial}",
                            r.o - at
                        );
                    }
                    (Some(descs), serial, Some(values))
                } else {
                    (Option::None, 0, Option::None)
                };
                Some(HandWritten::InstancedPropertyBag(InstancedPropertyBag {
                    descriptors,
                    serial_size,
                    values,
                }))
            }
            "MaterialLayersFunctionsTree" => {
                let n = count(r, "layer tree nodes")?;
                let mut nodes = Vec::with_capacity(n.min(super::limits::PREALLOC_CAP));
                for _ in 0..n {
                    nodes.push([r.i32()?, r.i32()?, r.i32()?, r.i32()?]);
                }
                let n = count(r, "layer tree payloads")?;
                let mut payloads = Vec::with_capacity(n.min(super::limits::PREALLOC_CAP));
                for _ in 0..n {
                    payloads.push([r.i32()?, r.i32()?]);
                }
                Some(HandWritten::MaterialLayersTree(MaterialLayersTree {
                    nodes,
                    payloads,
                    root: r.i32()?,
                }))
            }
            "NiagaraDataInterfaceGPUParamInfo" => {
                let hlsl_symbol = r.fstring()?;
                let di_class_name = r.fstring()?;
                let n = count(r, "GeneratedFunctions")?;
                let mut generated_functions = Vec::with_capacity(n.min(super::limits::PREALLOC_CAP));
                for _ in 0..n {
                    generated_functions.push(NiagaraGeneratedFunction::read(r)?);
                }
                Some(HandWritten::NiagaraGpuParamInfo(NiagaraGpuParamInfo {
                    hlsl_symbol,
                    di_class_name,
                    generated_functions,
                }))
            }
            "SkeletalMeshSamplingRegionBuiltData" => {
                Some(HandWritten::SkeletalMeshSamplingRegion(SkeletalMeshSamplingRegion {
                    triangle_indices: read_i32_array(r, "TriangleIndices")?,
                    bone_indices: read_i32_array(r, "BoneIndices")?,
                    sampler: WeightedRandomSampler::read(r)?,
                    vertices: read_i32_array(r, "Vertices")?,
                }))
            }
            _ => None,
        })
    }

    /// Write it back from the typed fields — not from a retained span.
    pub(super) fn write(&self, ar: &mut impl Ar, name: &str, usmap: &Usmap) -> Result<()> {
        // Each variant writes its own shape whatever `name` says, so a value
        // under a struct name that reads as another shape would write bytes
        // that load as something else.
        if !self.accepts(name) {
            anyhow::bail!("{name} is not a struct a {} value can be written as", self.variant_name());
        }
        match self {
            HandWritten::NiagaraVariable(v) => {
                // The payload shape is decided by the struct's *name*, so a
                // value paired with the wrong name would write a different
                // length than it read.
                let paired = match &v.payload {
                    NiagaraPayload::None => {
                        !matches!(name, "NiagaraVariableWithOffset" | "NiagaraVariable")
                    }
                    NiagaraPayload::Offset(_) => name == "NiagaraVariableWithOffset",
                    NiagaraPayload::VarData(_) => name == "NiagaraVariable",
                };
                if !paired {
                    anyhow::bail!("{name} payload does not match its struct name");
                }
                ar.fname(&mut v.name.clone())?;
                let flat = flattened_schema("NiagaraTypeDefinition", usmap)?;
                write_block(ar, &v.type_def, &flat, usmap)?;
                match &v.payload {
                    NiagaraPayload::None => {}
                    NiagaraPayload::Offset(o) => ar.i32(&mut o.to_owned())?,
                    NiagaraPayload::VarData(bytes) => {
                        ar.i32(&mut (bytes.len() as i32))?;
                        let n = bytes.len();
                        ar.put_bytes(bytes, n)?;
                    }
                }
                Ok(())
            }
            HandWritten::MovieSceneChannel(c) => {
                ar.u8(&mut c.pre_infinity_extrap.to_owned())?;
                ar.u8(&mut c.post_infinity_extrap.to_owned())?;
                c.times.write(ar)?;
                c.values.write(ar)?;
                // The channel's width is decided by its name, not by the value.
                if name == "MovieSceneDoubleChannel" {
                    ar.f64(&mut c.default_value.to_owned())?;
                } else {
                    ar.f32(&mut (c.default_value as f32))?;
                }
                ar.u32(&mut (c.has_default_value as u32))?;
                ar.i32(&mut c.tick_resolution_numerator.to_owned())?;
                ar.i32(&mut c.tick_resolution_denominator.to_owned())?;
                ar.u32(&mut (c.show_curve as u32))
            }
            HandWritten::PcgPoint(p) => {
                // The mask is derived from which fields are present, so adding
                // one is just setting it to `Some`.
                let mask = (p.density.is_some() as u8)
                    | ((p.bounds_min.is_some() as u8) << 1)
                    | ((p.bounds_max.is_some() as u8) << 2)
                    | ((p.color.is_some() as u8) << 3)
                    | ((p.steepness.is_some() as u8) << 4)
                    | ((p.seed.is_some() as u8) << 5)
                    | ((p.metadata_entry.is_some() as u8) << 6);
                ar.u8(&mut mask.to_owned())?;
                write_f64s(ar, &p.transform)?;
                if let Some(v) = p.density {
                    ar.f32(&mut v.to_owned())?;
                }
                for v in [&p.bounds_min, &p.bounds_max].into_iter().flatten() {
                    write_f64s(ar, v)?;
                }
                if let Some(v) = &p.color {
                    write_f64s(ar, v)?;
                }
                if let Some(v) = p.steepness {
                    ar.f32(&mut v.to_owned())?;
                }
                if let Some(v) = p.seed {
                    ar.i32(&mut v.to_owned())?;
                }
                if let Some(v) = p.metadata_entry {
                    ar.u64(&mut v.to_owned())?;
                }
                Ok(())
            }
            HandWritten::Text(t) => t.write(ar),
            HandWritten::MovieSceneInlineValue(v) => {
                ar.fstring(&mut v.type_name.clone())?;
                match (&v.payload, v.type_name.is_empty()) {
                    (Some(b), false) => {
                        let short = v.payload_struct().unwrap_or(&v.type_name).to_string();
                        let flat = flattened_schema(&short, usmap)?;
                        write_block(ar, b, &flat, usmap)
                    }
                    (Option::None, true) => Ok(()),
                    _ => anyhow::bail!("inline value payload does not match its type name"),
                }
            }
            HandWritten::EvaluationTree(t) => {
                t.root.write(ar)?;
                ar.i32(&mut (t.child_entries.len() as i32))?;
                for e in &t.child_entries {
                    e.write(ar)?;
                }
                ar.i32(&mut (t.child_nodes.len() as i32))?;
                for n in &t.child_nodes {
                    n.write(ar)?;
                }
                ar.i32(&mut (t.data_entries.len() as i32))?;
                for e in &t.data_entries {
                    e.write(ar)?;
                }
                ar.i32(&mut (t.items.len() as i32))?;
                for item in &t.items {
                    match item {
                        TreeItem::EntityAndMetaDataIndex { entity, meta_data } => {
                            ar.i32(&mut entity.to_owned())?;
                            ar.i32(&mut meta_data.to_owned())?;
                        }
                        TreeItem::SubSequence { sequence_id, flags } => {
                            ar.u32(&mut sequence_id.to_owned())?;
                            ar.u8(&mut flags.to_owned())?;
                        }
                    }
                }
                Ok(())
            }
            HandWritten::ShaderValueType(t) => t.write(ar),
            HandWritten::PerQualityLevel(q) => {
                ar.u32(&mut (q.cooked as u32))?;
                ar.i32(&mut q.default_bits.to_owned())?;
                ar.i32(&mut (q.overrides.len() as i32))?;
                for (k, v) in &q.overrides {
                    ar.i32(&mut k.to_owned())?;
                    ar.i32(&mut v.to_owned())?;
                }
                Ok(())
            }
            HandWritten::FontData(f) => {
                // Only the cooked form is modeled, so the flag is a constant.
                ar.u32(&mut 1)?;
                ar.i32(&mut f.font_face_asset.to_owned())?;
                match (&f.inline_face, f.font_face_asset == 0) {
                    (Some(face), true) => {
                        ar.fstring(&mut face.filename.clone())?;
                        ar.u8(&mut face.hinting.to_owned())?;
                        ar.u8(&mut face.loading_policy.to_owned())?;
                    }
                    (Option::None, false) => {}
                    _ => anyhow::bail!("inline font face does not match the face asset index"),
                }
                ar.i32(&mut f.sub_face_index.to_owned())
            }
            HandWritten::MaterialOverrideNanite(m) => {
                ar.i32(&mut (m.cooked as i32))?;
                match (m.override_material, m.cooked) {
                    (Some(o), true) => ar.i32(&mut o.to_owned())?,
                    (Option::None, false) => {}
                    _ => anyhow::bail!("override material does not match the cooked flag"),
                }
                let flat = flattened_schema(name, usmap)?;
                write_block(ar, &m.properties, &flat, usmap)
            }
            HandWritten::TimeWarpVariant(v) => match v {
                TimeWarpVariant::Literal(d) => {
                    ar.u32(&mut 1)?;
                    ar.u64(&mut d.to_bits())
                }
                TimeWarpVariant::Typed { kind, object, payload } => {
                    // The kind decides what follows it, so check the pairing
                    // before writing: anything else is bytes the reader cannot
                    // read back.
                    let schema = match (*kind, object, payload) {
                        (0, Option::None, Option::None) | (1, Some(_), Option::None) => Option::None,
                        (kind, Option::None, Some(_)) => match time_warp_struct(kind) {
                            Some(s) => Some(s),
                            Option::None => anyhow::bail!("unknown EMovieSceneTimeWarpType {kind}"),
                        },
                        (kind, _, _) => anyhow::bail!(
                            "EMovieSceneTimeWarpType {kind} does not match its object and payload"
                        ),
                    };
                    ar.u32(&mut 0)?;
                    ar.u8(&mut kind.to_owned())?;
                    if let Some(o) = object {
                        ar.i32(&mut o.to_owned())?;
                    }
                    if let (Some(s), Some(b)) = (schema, payload) {
                        let flat = flattened_schema(s, usmap)?;
                        write_block(ar, b, &flat, usmap)?;
                    }
                    Ok(())
                }
            },
            HandWritten::InstancedPropertyBag(b) => {
                match &b.descriptors {
                    Some(descs) => {
                        ar.u32(&mut 1)?;
                        ar.i32(&mut (descs.len() as i32))?;
                        for d in descs {
                            ar.i32(&mut d.value_type_object.to_owned())?;
                            d.id.clone().serialize(ar)?;
                            ar.fname(&mut d.name.clone())?;
                            ar.u8(&mut d.value_type.to_u8())?;
                            ar.u8(&mut (d.container_types.len() as u8))?;
                            let mut cts: Vec<u8> =
                                d.container_types.iter().map(|c| c.to_u8()).collect();
                            let n = cts.len();
                            ar.raw(&mut cts, n)?;
                            ar.u32(&mut 0)?;
                        }
                        let Some(values) = &b.values else {
                            anyhow::bail!("a property bag with descriptors has no values")
                        };
                        // `SerialSize` is the length of the block that follows,
                        // which the reader checks and UE seeks by. An edit to a
                        // string or array value changes that length, so the
                        // block is written aside first and its real length
                        // emitted, never the size it had when it was read.
                        let mut block = {
                            let resolver = ar.resolver();
                            let schema = property_bag_schema(descs, resolver)?;
                            let slots: Vec<(&UsmapProperty, u8, &str)> =
                                schema.iter().map(|p| (p, 0u8, "PropertyBag")).collect();
                            let mut scratch = super::archive::Writer::with_resolver(resolver);
                            write_block(&mut scratch, values, &slots, usmap)?;
                            scratch.into_bytes()
                        };
                        let Ok(mut serial_size) = i32::try_from(block.len()) else {
                            anyhow::bail!("property bag block of {} bytes is too large", block.len())
                        };
                        ar.i32(&mut serial_size)?;
                        let n = block.len();
                        ar.raw(&mut block, n)?;
                    }
                    Option::None => ar.u32(&mut 0)?,
                }
                Ok(())
            }
            HandWritten::MaterialLayersTree(t) => {
                ar.i32(&mut (t.nodes.len() as i32))?;
                for n in &t.nodes {
                    for v in n {
                        ar.i32(&mut v.to_owned())?;
                    }
                }
                ar.i32(&mut (t.payloads.len() as i32))?;
                for p in &t.payloads {
                    for v in p {
                        ar.i32(&mut v.to_owned())?;
                    }
                }
                ar.i32(&mut t.root.to_owned())
            }
            HandWritten::LocatorFragment(f) => {
                ar.fname(&mut f.fragment_type.clone())?;
                if let Some(b) = &f.payload {
                    let s = super::text::locator_fragment_payload(&f.fragment_type)
                        .ok_or_else(|| anyhow::anyhow!("unmapped locator fragment"))?;
                    let flat = flattened_schema(s, usmap)?;
                    write_block(ar, b, &flat, usmap)?;
                }
                Ok(())
            }
            HandWritten::NiagaraGpuParamInfo(p) => {
                ar.fstring(&mut p.hlsl_symbol.clone())?;
                ar.fstring(&mut p.di_class_name.clone())?;
                ar.i32(&mut (p.generated_functions.len() as i32))?;
                for f in &p.generated_functions {
                    f.write(ar)?;
                }
                Ok(())
            }
            HandWritten::SkeletalMeshSamplingLod(s) => s.write(ar),
            HandWritten::SkeletalMeshSamplingRegion(rg) => {
                write_i32_array(ar, &rg.triangle_indices)?;
                write_i32_array(ar, &rg.bone_indices)?;
                rg.sampler.write(ar)?;
                write_i32_array(ar, &rg.vertices)
            }
        }
    }

    /// See [`super::value::PropertyBlock::semantic_eq`].
    pub fn semantic_eq(&self, other: &HandWritten) -> bool {
        match (self, other) {
            (HandWritten::NiagaraVariable(a), HandWritten::NiagaraVariable(b)) => {
                a.name == b.name
                    && a.type_def.semantic_eq(&b.type_def)
                    && match (&a.payload, &b.payload) {
                        (NiagaraPayload::None, NiagaraPayload::None) => true,
                        (NiagaraPayload::Offset(x), NiagaraPayload::Offset(y)) => x == y,
                        (NiagaraPayload::VarData(x), NiagaraPayload::VarData(y)) => x == y,
                        _ => false,
                    }
            }
            (HandWritten::MovieSceneChannel(a), HandWritten::MovieSceneChannel(b)) => {
                a.pre_infinity_extrap == b.pre_infinity_extrap
                    && a.post_infinity_extrap == b.post_infinity_extrap
                    && a.times == b.times
                    && a.values == b.values
                    && a.default_value.to_bits() == b.default_value.to_bits()
                    && a.has_default_value == b.has_default_value
                    && a.tick_resolution_numerator == b.tick_resolution_numerator
                    && a.tick_resolution_denominator == b.tick_resolution_denominator
                    && a.show_curve == b.show_curve
            }
            (HandWritten::PcgPoint(a), HandWritten::PcgPoint(b)) => {
                let opt3 = |x: &Option<[f64; 3]>, y: &Option<[f64; 3]>| match (x, y) {
                    (Some(p), Some(q)) => f64_bits_eq(p, q),
                    (None, None) => true,
                    _ => false,
                };
                f64_bits_eq(&a.transform, &b.transform)
                    && a.density.map(f32::to_bits) == b.density.map(f32::to_bits)
                    && opt3(&a.bounds_min, &b.bounds_min)
                    && opt3(&a.bounds_max, &b.bounds_max)
                    && match (&a.color, &b.color) {
                        (Some(p), Some(q)) => f64_bits_eq(p, q),
                        (None, None) => true,
                        _ => false,
                    }
                    && a.steepness.map(f32::to_bits) == b.steepness.map(f32::to_bits)
                    && a.seed == b.seed
                    && a.metadata_entry == b.metadata_entry
            }
            (HandWritten::Text(a), HandWritten::Text(b)) => a.semantic_eq(b),
            (HandWritten::MovieSceneInlineValue(a), HandWritten::MovieSceneInlineValue(b)) => {
                a.type_name == b.type_name
                    && match (&a.payload, &b.payload) {
                        (Some(x), Some(y)) => x.semantic_eq(y),
                        (Option::None, Option::None) => true,
                        _ => false,
                    }
            }
            // These carry no floats, so structural equality is already bit
            // equality — the concern that made `semantic_eq` necessary does not
            // arise for them.
            (HandWritten::EvaluationTree(a), HandWritten::EvaluationTree(b)) => {
                a.root == b.root
                    && a.child_entries == b.child_entries
                    && a.child_nodes == b.child_nodes
                    && a.data_entries == b.data_entries
                    && a.items == b.items
            }
            (HandWritten::ShaderValueType(a), HandWritten::ShaderValueType(b)) => a == b,
            (HandWritten::PerQualityLevel(a), HandWritten::PerQualityLevel(b)) => {
                a.cooked == b.cooked
                    && a.default_bits == b.default_bits
                    && a.overrides == b.overrides
            }
            (HandWritten::FontData(a), HandWritten::FontData(b)) => {
                a.font_face_asset == b.font_face_asset
                    && a.sub_face_index == b.sub_face_index
                    && match (&a.inline_face, &b.inline_face) {
                        (Some(x), Some(y)) => {
                            x.filename == y.filename
                                && x.hinting == y.hinting
                                && x.loading_policy == y.loading_policy
                        }
                        (Option::None, Option::None) => true,
                        _ => false,
                    }
            }
            (HandWritten::MaterialOverrideNanite(a), HandWritten::MaterialOverrideNanite(b)) => {
                a.cooked == b.cooked
                    && a.override_material == b.override_material
                    && a.properties.semantic_eq(&b.properties)
            }
            (HandWritten::TimeWarpVariant(a), HandWritten::TimeWarpVariant(b)) => match (a, b) {
                (TimeWarpVariant::Literal(x), TimeWarpVariant::Literal(y)) => {
                    x.to_bits() == y.to_bits()
                }
                (
                    TimeWarpVariant::Typed { kind: k1, object: o1, payload: p1 },
                    TimeWarpVariant::Typed { kind: k2, object: o2, payload: p2 },
                ) => {
                    k1 == k2
                        && o1 == o2
                        && match (p1, p2) {
                            (Some(x), Some(y)) => x.semantic_eq(y),
                            (Option::None, Option::None) => true,
                            _ => false,
                        }
                }
                _ => false,
            },
            (HandWritten::InstancedPropertyBag(a), HandWritten::InstancedPropertyBag(b)) => {
                // `serial_size` is derived from the values on write, so an
                // edited bag and its re-read differ there and nowhere else.
                a.descriptors == b.descriptors
                    && match (&a.values, &b.values) {
                        (Some(x), Some(y)) => x.semantic_eq(y),
                        (Option::None, Option::None) => true,
                        _ => false,
                    }
            }
            (HandWritten::MaterialLayersTree(a), HandWritten::MaterialLayersTree(b)) => a == b,
            (HandWritten::LocatorFragment(a), HandWritten::LocatorFragment(b)) => {
                a.fragment_type == b.fragment_type
                    && match (&a.payload, &b.payload) {
                        (Some(x), Some(y)) => x.semantic_eq(y),
                        (Option::None, Option::None) => true,
                        _ => false,
                    }
            }
            (HandWritten::NiagaraGpuParamInfo(a), HandWritten::NiagaraGpuParamInfo(b)) => {
                a.hlsl_symbol == b.hlsl_symbol
                    && a.di_class_name == b.di_class_name
                    && a.generated_functions.len() == b.generated_functions.len()
                    && a.generated_functions
                        .iter()
                        .zip(&b.generated_functions)
                        .all(|(x, y)| x.semantic_eq(y))
            }
            (HandWritten::SkeletalMeshSamplingLod(a), HandWritten::SkeletalMeshSamplingLod(b)) => {
                a.semantic_eq(b)
            }
            (
                HandWritten::SkeletalMeshSamplingRegion(a),
                HandWritten::SkeletalMeshSamplingRegion(b),
            ) => {
                a.triangle_indices == b.triangle_indices
                    && a.bone_indices == b.bone_indices
                    && a.sampler.semantic_eq(&b.sampler)
                    && a.vertices == b.vertices
            }
            _ => false,
        }
    }

    /// Bytes still untyped inside this value. What `ce_decode_coverage` counts.
    ///
    /// Only `FInstancedPropertyBag`'s payload is left: its layout is described
    /// by the bag's own descriptors, and nothing in the corpus ships one to
    /// model it against.
    pub fn untyped_bytes(&self) -> usize {
        match self {
            // Nothing: the bag's values are a property block now, not a span.
            HandWritten::InstancedPropertyBag(_) => 0,
            _ => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::archive::Writer;
    use super::super::value::PropValue;
    use super::*;

    /// Each hand-written payload names the struct it is read and written
    /// as, the same name the reader uses, so an editor can find its schema:
    /// the leaf of an inline value's type, a time warp's kind's struct, and a
    /// locator fragment's mapped struct.
    #[test]
    fn hand_written_payloads_name_the_struct_they_are_read_as() {
        let inline = MovieSceneInlineValue {
            type_name: FStr::from("/Script/MovieScene.MovieSceneEventSectionTemplate"),
            payload: Option::None,
        };
        assert_eq!(inline.payload_struct(), Some("MovieSceneEventSectionTemplate"));
        let empty = MovieSceneInlineValue { type_name: FStr::from(""), payload: Option::None };
        assert_eq!(empty.payload_struct(), Option::None);
        let warp = TimeWarpVariant::Typed { kind: 4, object: Option::None, payload: Option::None };
        assert_eq!(warp.payload_struct(), Some("MovieSceneTimeWarpLoop"));
        assert_eq!(TimeWarpVariant::Literal(1.0).payload_struct(), Option::None);
        let fragment = LocatorFragment { fragment_type: FName::new(0, 0, "subobj"), payload: Option::None };
        assert_eq!(fragment.payload_struct(), Some("SubObjectLocator"));
    }

    fn fstr_bytes(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&((s.len() + 1) as i32).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
        out.push(0);
    }

    fn plain(s: &str) -> Box<TextValue> {
        Box::new(TextValue {
            flags: 0,
            history: TextHistory::Base {
                namespace: FStr::from("ns"),
                key: FStr::from("key"),
                source: FStr::from(s),
            },
        })
    }

    fn write_text(text: &TextValue) -> Vec<u8> {
        let mut w = Writer::new();
        text.write(&mut w).expect("writes");
        w.into_bytes()
    }

    /// Write, re-read and re-write: the value must survive and the second
    /// write must produce the same bytes as the first.
    fn assert_text_round_trips(text: &TextValue, names: &[String]) {
        let bytes = write_text(text);
        let mut r = Reader::new(&bytes, names);
        let back = TextValue::read(&mut r, 0).expect("reads back");
        assert_eq!(r.o, bytes.len(), "{:?} left bytes unread", text.history);
        assert!(text.semantic_eq(&back), "{:?} changed to {:?}", text.history, back.history);
        assert_eq!(write_text(&back), bytes, "{:?} re-wrote differently", text.history);
    }

    /// Read `bytes` as the hand-written struct `name`, write it back, and
    /// require every byte consumed and the same bytes out.
    fn assert_hand_written_round_trips(name: &str, bytes: &[u8]) {
        let usmap = Usmap::meteorite_shared().expect("bundled usmap");
        let names: Vec<String> = Vec::new();
        let mut r = Reader::new(bytes, &names);
        let value = HandWritten::read(&mut r, name, usmap, 0)
            .unwrap_or_else(|e| panic!("{name}: {e:#}"))
            .unwrap_or_else(|| panic!("{name} is not modeled"));
        assert_eq!(r.o, bytes.len(), "{name} left bytes unread");
        let mut w = Writer::new();
        value.write(&mut w, name, usmap).unwrap_or_else(|e| panic!("{name}: write: {e:#}"));
        assert_eq!(w.into_bytes(), bytes, "{name} re-wrote differently");
    }

    fn le(parts: &[&[u8]]) -> Vec<u8> {
        parts.concat()
    }

    #[test]
    fn a_time_warp_kind_paired_with_the_wrong_payload_is_refused_before_writing() {
        let usmap = Usmap::meteorite_shared().expect("bundled usmap");
        for variant in [
            TimeWarpVariant::Typed { kind: 1, object: Option::None, payload: Option::None },
            TimeWarpVariant::Typed { kind: 2, object: Option::None, payload: Option::None },
            TimeWarpVariant::Typed { kind: 0, object: Option::None, payload: Some(PropertyBlock::default()) },
            TimeWarpVariant::Typed { kind: 9, object: Option::None, payload: Some(PropertyBlock::default()) },
        ] {
            let mut w = Writer::new();
            let value = HandWritten::TimeWarpVariant(variant);
            assert!(value.write(&mut w, "MovieSceneTimeWarpVariant", usmap).is_err());
        }
    }

    #[test]
    fn a_niagara_payload_under_the_wrong_name_is_refused() {
        let usmap = Usmap::meteorite_shared().expect("bundled usmap");
        let variable = |payload| {
            HandWritten::NiagaraVariable(NiagaraVariable {
                name: FName::default(),
                type_def: PropertyBlock::default(),
                payload,
            })
        };
        let mut w = Writer::new();
        assert!(variable(NiagaraPayload::Offset(4)).write(&mut w, "NiagaraVariable", usmap).is_err());
        let mut w = Writer::new();
        assert!(
            variable(NiagaraPayload::VarData(vec![1]))
                .write(&mut w, "NiagaraVariableWithOffset", usmap)
                .is_err()
        );
    }

    #[test]
    fn a_property_bag_member_with_an_unnamed_type_or_unknown_container_is_refused() {
        let desc = |value_type, container_types| PropertyBagDesc {
            value_type_object: 5,
            id: super::super::ue_struct::Guid::default(),
            name: FName::new(0, 0, "Member"),
            value_type,
            container_types,
        };
        // No resolver, so the struct's name cannot be known.
        let unnamed = desc(PropertyBagPropertyType::Struct, Vec::new());
        let error = property_bag_schema(&[unnamed], Option::None).unwrap_err();
        assert!(format!("{error:#}").contains("Member"), "{error:#}");
        let unknown = desc(PropertyBagPropertyType::Int32, vec![PropertyBagContainerType::Unknown(9)]);
        assert!(property_bag_schema(&[unknown], Option::None).is_err());
        let array = desc(PropertyBagPropertyType::Int32, vec![PropertyBagContainerType::Array]);
        assert!(property_bag_schema(&[array], Option::None).is_ok());
    }

    #[test]
    fn a_hand_written_value_is_written_only_under_a_struct_name_that_reads_as_it() {
        let usmap = Usmap::meteorite_shared().expect("bundled usmap");
        let font = HandWritten::FontData(FontData { font_face_asset: 3, inline_face: Option::None, sub_face_index: 0 });
        assert!(font.accepts("FontData"));
        assert!(!font.accepts("Text"));
        let mut w = Writer::new();
        assert!(font.write(&mut w, "Text", usmap).is_err());
        let mut w = Writer::new();
        font.write(&mut w, "FontData", usmap).expect("its own name");
    }

    #[test]
    fn a_property_bag_schema_skips_repeated_names_and_typeless_members_as_the_engine_does() {
        let desc = |name: &str, value_type| PropertyBagDesc {
            value_type_object: 0,
            id: super::super::ue_struct::Guid::default(),
            name: FName::new(0, 0, name),
            value_type,
            container_types: Vec::new(),
        };
        let descs = [
            desc("First", PropertyBagPropertyType::Int32),
            desc("Typeless", PropertyBagPropertyType::None),
            desc("first", PropertyBagPropertyType::Float),
            desc("Unhandled", PropertyBagPropertyType::Unknown(200)),
            desc("Second", PropertyBagPropertyType::Bool),
        ];
        let schema = property_bag_schema(&descs, Option::None).expect("schema");
        let got: Vec<(&str, u16, PropertyType)> = schema
            .iter()
            .map(|p| (&*p.name, p.schema_index, p.ty.clone()))
            .collect();
        assert_eq!(
            got,
            [("First", 0, PropertyType::Int), ("Second", 1, PropertyType::Bool)]
        );
    }

    #[test]
    fn a_bulk_array_read_with_a_count_but_no_element_size_is_refused() {
        let mut bytes = 0i32.to_le_bytes().to_vec();
        bytes.extend_from_slice(&3i32.to_le_bytes());
        let names: Vec<String> = Vec::new();
        assert!(BulkArray::read(&mut Reader::new(&bytes, &names), "test").is_err());
    }

    #[test]
    fn a_bulk_array_with_data_and_no_element_size_is_refused() {
        let mut w = Writer::new();
        assert!(BulkArray { element_size: 0, data: vec![1, 2] }.write(&mut w).is_err());
        let mut w = Writer::new();
        assert!(BulkArray { element_size: 0, data: Vec::new() }.write(&mut w).is_ok());
    }

    #[test]
    fn a_per_quality_level_round_trips_with_its_overrides() {
        let bytes = le(&[
            &1u32.to_le_bytes(),
            &7i32.to_le_bytes(),
            &2i32.to_le_bytes(),
            &1i32.to_le_bytes(),
            &10i32.to_le_bytes(),
            &2i32.to_le_bytes(),
            &20i32.to_le_bytes(),
        ]);
        assert_hand_written_round_trips("PerQualityLevelInt", &bytes);
        assert_hand_written_round_trips("PerQualityLevelFloat", &bytes);
    }

    /// The mask byte says which fields follow; a partial mask and a full one
    /// both come back with the same mask and fields.
    #[test]
    fn a_pcg_point_round_trips_under_a_partial_and_a_full_mask() {
        let transform: Vec<u8> = (0..10).flat_map(|i| (i as f64 * 0.5).to_le_bytes()).collect();
        let three: Vec<u8> = (0..3).flat_map(|i| (i as f64 + 1.0).to_le_bytes()).collect();
        let four: Vec<u8> = (0..4).flat_map(|i| (i as f64 + 2.0).to_le_bytes()).collect();
        // Density, bounds max and seed.
        let partial = le(&[&[0b0010_0101], &transform, &0.25f32.to_le_bytes(), &three, &9i32.to_le_bytes()]);
        assert_hand_written_round_trips("PCGPoint", &partial);
        let full = le(&[
            &[0x7F],
            &transform,
            &0.25f32.to_le_bytes(),
            &three,
            &three,
            &four,
            &0.5f32.to_le_bytes(),
            &9i32.to_le_bytes(),
            &77u64.to_le_bytes(),
        ]);
        assert_hand_written_round_trips("PCGPoint", &full);
    }

    #[test]
    fn font_data_round_trips_with_an_asset_and_with_an_inline_face() {
        let asset = le(&[&1u32.to_le_bytes(), &5i32.to_le_bytes(), &2i32.to_le_bytes()]);
        assert_hand_written_round_trips("FontData", &asset);
        let mut file = Vec::new();
        fstr_bytes(&mut file, "a.ttf");
        let inline = le(&[&1u32.to_le_bytes(), &0i32.to_le_bytes(), &file, &[1, 2], &0i32.to_le_bytes()]);
        assert_hand_written_round_trips("FontData", &inline);
    }

    #[test]
    fn a_time_warp_variant_round_trips_as_a_literal_and_as_each_payloadless_type() {
        let literal = le(&[&1u32.to_le_bytes(), &1.5f64.to_bits().to_le_bytes()]);
        assert_hand_written_round_trips("MovieSceneTimeWarpVariant", &literal);
        let fixed_play_rate = le(&[&0u32.to_le_bytes(), &[0]]);
        assert_hand_written_round_trips("MovieSceneTimeWarpVariant", &fixed_play_rate);
        let custom = le(&[&0u32.to_le_bytes(), &[1], &9i32.to_le_bytes()]);
        assert_hand_written_round_trips("MovieSceneTimeWarpVariant", &custom);
    }

    #[test]
    fn every_ftext_history_kind_round_trips() {
        let names = vec!["Table".to_string(), "None".to_string(), "Gen".to_string()];
        let histories = vec![
            TextHistory::None { culture_invariant: None },
            TextHistory::None { culture_invariant: Some(FStr::from("x")) },
            TextHistory::Base {
                namespace: FStr::from("a"),
                key: FStr::from("b"),
                source: FStr::from("c"),
            },
            TextHistory::StringTableEntry {
                table_id: FName::new(0, 0, "Table"),
                key: FStr::from("row"),
            },
            TextHistory::OrderedFormat {
                source_fmt: plain("{0} {1}"),
                arguments: vec![TextFormatArgument::Int(-4), TextFormatArgument::Gender(1)],
            },
            TextHistory::NamedFormat {
                kind: 1,
                source_fmt: plain("{who}"),
                arguments: vec![
                    (FStr::from("who"), TextFormatArgument::Text(plain("me"))),
                    (FStr::from("n"), TextFormatArgument::UInt(9)),
                ],
            },
            TextHistory::NamedFormat {
                kind: 3,
                source_fmt: plain("{g}"),
                arguments: vec![
                    (FStr::from("g"), TextFormatArgument::Gender(2)),
                    (FStr::from("f"), TextFormatArgument::Float(1.5)),
                    (FStr::from("d"), TextFormatArgument::Double(2.5)),
                    (FStr::from("u"), TextFormatArgument::UInt(0)),
                ],
            },
            TextHistory::AsNumber {
                kind: 4,
                currency_code: None,
                source_value: TextFormatArgument::Int(12),
                options: None,
                target_culture: FStr::from("en"),
            },
            TextHistory::AsNumber {
                kind: 6,
                currency_code: Some(FStr::from("USD")),
                source_value: TextFormatArgument::Double(3.25),
                options: Some(NumberFormattingOptions {
                    always_sign: true,
                    use_grouping: false,
                    rounding_mode: 2,
                    minimum_integral_digits: 1,
                    maximum_integral_digits: 9,
                    minimum_fractional_digits: 0,
                    maximum_fractional_digits: 3,
                }),
                target_culture: FStr::from(""),
            },
            TextHistory::AsDateTime {
                kind: 7,
                source_date_time: 1234,
                date_style: Some(1),
                time_style: None,
                custom_pattern: None,
                time_zone: FStr::from("UTC"),
                target_culture: FStr::from("en"),
            },
            TextHistory::AsDateTime {
                kind: 8,
                source_date_time: 1234,
                date_style: None,
                time_style: Some(2),
                custom_pattern: None,
                time_zone: FStr::from("UTC"),
                target_culture: FStr::from("en"),
            },
            TextHistory::AsDateTime {
                kind: 9,
                source_date_time: -5,
                date_style: Some(5),
                time_style: Some(0),
                custom_pattern: Some(FStr::from("yyyy")),
                time_zone: FStr::from(""),
                target_culture: FStr::from(""),
            },
            TextHistory::Transform { source_text: plain("Hi"), transform_type: 1 },
            TextHistory::TextGenerator {
                generator_type_id: FName::new(1, 0, "None"),
                contents: None,
            },
            TextHistory::TextGenerator {
                generator_type_id: FName::new(2, 0, "Gen"),
                contents: Some(vec![1, 2, 3]),
            },
        ];
        for history in histories {
            assert_text_round_trips(&TextValue { flags: 2, history }, &names);
        }
    }

    #[test]
    fn an_argument_data_format_gender_is_one_byte_and_an_unsigned_value_carries_nothing() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&0u32.to_le_bytes()); // flags
        bytes.push(3); // ArgumentDataFormat
        bytes.extend_from_slice(&0u32.to_le_bytes()); // source format flags
        bytes.push(0xFF); // history None
        bytes.extend_from_slice(&0u32.to_le_bytes()); // no culture-invariant string
        bytes.extend_from_slice(&3i32.to_le_bytes()); // three arguments
        fstr_bytes(&mut bytes, "G");
        bytes.extend_from_slice(&[5, 1]); // Gender, one byte
        fstr_bytes(&mut bytes, "U");
        bytes.push(1); // UInt, no payload
        fstr_bytes(&mut bytes, "I");
        bytes.push(0); // Int, eight bytes
        bytes.extend_from_slice(&7u64.to_le_bytes());

        let mut r = Reader::new(&bytes, &[]);
        let text = TextValue::read(&mut r, 0).expect("reads");
        assert_eq!(r.o, bytes.len(), "the arguments lost the stream's position");
        let TextHistory::NamedFormat { kind: 3, arguments, .. } = &text.history else {
            panic!("expected an ArgumentDataFormat, got {:?}", text.history);
        };
        assert!(matches!(arguments[0].1, TextFormatArgument::Gender(1)));
        assert!(matches!(arguments[1].1, TextFormatArgument::UInt(0)));
        assert!(matches!(arguments[2].1, TextFormatArgument::Int(7)));
        assert_eq!(write_text(&text), bytes);
    }

    #[test]
    fn a_named_format_gender_keeps_the_eight_byte_value_encoding() {
        let text = TextValue {
            flags: 0,
            history: TextHistory::NamedFormat {
                kind: 1,
                source_fmt: plain(""),
                arguments: vec![(FStr::from("g"), TextFormatArgument::Gender(1))],
            },
        };
        let bytes = write_text(&text);
        assert_eq!(&bytes[bytes.len() - 9..], &[5, 1, 0, 0, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn argument_data_values_that_encoding_cannot_hold_are_refused() {
        for argument in [TextFormatArgument::UInt(5), TextFormatArgument::Gender(300)] {
            let text = TextValue {
                flags: 0,
                history: TextHistory::NamedFormat {
                    kind: 3,
                    source_fmt: plain(""),
                    arguments: vec![(FStr::from("a"), argument.clone())],
                },
            };
            let mut w = Writer::new();
            assert!(text.write(&mut w).is_err(), "{argument:?} was written lossily");
        }
    }

    #[test]
    fn mismatched_ftext_shapes_are_refused_on_write() {
        let bad = [
            TextHistory::AsNumber {
                kind: 4,
                currency_code: Some(FStr::from("USD")),
                source_value: TextFormatArgument::Int(1),
                options: None,
                target_culture: FStr::from(""),
            },
            TextHistory::AsDateTime {
                kind: 7,
                source_date_time: 0,
                date_style: Some(1),
                time_style: Some(1),
                custom_pattern: None,
                time_zone: FStr::from(""),
                target_culture: FStr::from(""),
            },
            TextHistory::AsDateTime {
                kind: 9,
                source_date_time: 0,
                date_style: Some(1),
                time_style: Some(1),
                custom_pattern: Some(FStr::from("p")),
                time_zone: FStr::from(""),
                target_culture: FStr::from(""),
            },
            TextHistory::TextGenerator {
                generator_type_id: FName::new(0, 0, "None"),
                contents: Some(vec![1]),
            },
        ];
        for history in bad {
            let mut w = Writer::new();
            let text = TextValue { flags: 0, history };
            assert!(text.write(&mut w).is_err(), "{:?} was written", text.history);
        }
    }

    /// A bag holding one `String` member named `Label`, declaring `serial`
    /// bytes for a block that really holds the string `value`.
    fn string_bag_bytes(value: &str, serial: Option<i32>) -> Vec<u8> {
        let mut block = vec![0x00, 0x03]; // one value present, is-last
        fstr_bytes(&mut block, value);
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&1u32.to_le_bytes()); // has descriptors
        bytes.extend_from_slice(&1i32.to_le_bytes()); // one descriptor
        bytes.extend_from_slice(&0i32.to_le_bytes()); // ValueTypeObject
        bytes.extend_from_slice(&[0; 16]); // ID
        bytes.extend_from_slice(&0i32.to_le_bytes()); // Name -> "Label"
        bytes.extend_from_slice(&0i32.to_le_bytes());
        bytes.push(PropertyBagPropertyType::String.to_u8());
        bytes.push(0); // no containers
        bytes.extend_from_slice(&0u32.to_le_bytes()); // no metadata
        let serial = serial.unwrap_or(block.len() as i32);
        bytes.extend_from_slice(&serial.to_le_bytes());
        bytes.extend_from_slice(&block);
        bytes
    }

    #[test]
    fn an_edited_property_bag_value_writes_the_block_length_it_actually_writes() {
        let usmap = Usmap::meteorite().expect("bundled usmap");
        let names = vec!["Label".to_string()];
        let bytes = string_bag_bytes("ab", None);
        let mut r = Reader::new(&bytes, &names);
        let Some(mut bag) =
            HandWritten::read(&mut r, "InstancedPropertyBag", &usmap, 0).expect("reads")
        else {
            panic!("the bag is modeled");
        };
        assert_eq!(r.o, bytes.len());

        let HandWritten::InstancedPropertyBag(b) = &mut bag else { panic!("a bag") };
        let values = b.values.as_mut().expect("values");
        values.entries[0].value = PropValue::Str(FStr::from("a much longer label"));

        let mut w = Writer::new();
        bag.write(&mut w, "InstancedPropertyBag", &usmap).expect("writes");
        let written = w.into_bytes();
        assert_eq!(written, string_bag_bytes("a much longer label", None));

        let mut r = Reader::new(&written, &names);
        let back = HandWritten::read(&mut r, "InstancedPropertyBag", &usmap, 0)
            .expect("the edited bag reads back")
            .expect("modeled");
        assert!(bag.semantic_eq(&back));
    }

    #[test]
    fn a_property_bag_whose_declared_size_disagrees_with_its_block_is_refused() {
        let usmap = Usmap::meteorite().expect("bundled usmap");
        let names = vec!["Label".to_string()];
        let bytes = string_bag_bytes("ab", Some(99));
        let mut r = Reader::new(&bytes, &names);
        assert!(HandWritten::read(&mut r, "InstancedPropertyBag", &usmap, 0).is_err());
    }
}
