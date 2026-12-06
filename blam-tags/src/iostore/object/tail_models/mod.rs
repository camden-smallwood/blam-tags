//! Class tails as *models* rather than retained spans.
//!
//! An export round-trips because [`super::export`] keeps its tail verbatim.
//! This module is the other half: the same bytes decoded into values and
//! written back out of them. (A skip-only walker over the same layouts used to
//! live in [`super::tails`]; it duplicated these models and had no caller, so
//! it was removed and only the skip readers the models call remain there.)
//!
//! It is the same transformation Phase 1 applied to property values, and it is
//! done **one class at a time, on demand**. Each conversion is verifiable in a
//! way a new format model normally is not: the bytes it must reproduce are
//! already there, so a model is checked against the span it would replace
//! rather than against anyone's reading of the engine. The corpus counts quoted
//! in this module come from the `ce_tail_model_roundtrip` example, since
//! removed. Its gate is now `every_corpus_modeled_tail_round_trips` in
//! `tests/ce_iostore_roundtrip.rs`, which runs when `BLAM_TEST_CE_PAKS` names an install;
//! in CI, `every_fixture_modeled_tail_round_trips` runs it over the committed
//! fixtures, and two damaged-tail cases check that the gate can fail.
//!
//! `ce_tail_census` says where the bytes are, and two orderings fall out of it:
//! a few classes hold most of the 4.77 GiB, while `StaticMeshComponent` and
//! `StaticMeshActor` are 196,000 exports with medians of 16 and 79 bytes. This
//! started with the latter, because a cheap conversion covering a sixth of all
//! exports proves the pattern before anything expensive depends on it, and then
//! took the heavy classes in order of bytes.
//!
//! That conversion is finished, including the four this note used to name as
//! outstanding — `StaticMesh` (Nanite), `SkeletalMesh`, `AnimSequence` (ACL)
//! and `GeometryCollection`. The full set of modeled classes and families is
//! the dispatch tables `CLASS_TAILS`, `FAMILY_TAILS` and [`COMPOSED_TAILS`];
//! every one
//! reads its whole tail into a typed model and writes the same bytes back.
//! [`MODELED_TAILS`] is a partial list of the headline classes, not that set.
//!
//! What that does *not* mean is that any of them can be authored from nothing.
//! A model owns a format's framing; several of these end in a payload some other
//! serializer produced, and those stay byte strings — see the table below. So
//! `StaticMesh` round-trips exactly while its Nanite cluster pages remain
//! something only Unreal can encode.
//!
//! # Every remaining `Vec<u8>`, and why
//!
//! Most of what is still `Vec<u8>` is what Unreal itself types that way — a
//! `TArray<uint8>` or the output of a codec that owns its own interior. A few
//! are spans or values this crate has not typed yet; they are listed too, with
//! the fixed-size byte arrays after the table, so the list can be checked
//! rather than trusted:
//!
//! | field | what it is |
//! |---|---|
//! | `BulkArray::data` | `BulkSerialize`d vertex/index buffers — a memory dump whose element type lives in the mesh's build settings, not the stream |
//! | `TextureMip::payload` | block-compressed pixels |
//! | `TextureCpuCopy::raw_data` | `FImage::RawData`, a `TArray64<uint8>` |
//! | `VirtualTextureDataChunk::payload`, `InlineBulkPayload::payload`, `CookedFormat::payload` | bulk payloads: virtual-texture tiles, vector fields, Chaos cooked physics |
//! | `NaniteResources::root_data` | Nanite's compressed cluster pages |
//! | `DistanceFieldVolume::always_loaded_mip` | `TArray<uint8>` brick data |
//! | `StructTail::field_chain` | the `FField` chain — structured, but with no writer in this crate |
//! | `StructTail::script` | Kismet bytecode, a `TArray<uint8>` |
//! | `ChaosPtr::Object::payload` | Chaos's recursive implicit-object or BVH encoding |
//! | `ShaderMap::frozen_image`, `InlineShaderMaps::data` | a frozen memory image and compiled shader bytecode |
//! | `NiagaraShaderResource::base_compile_hash` | `TArray<uint8>` |
//! | `LandscapeComponentTail::height_weight_data` | packed height/weight samples, `TArray<uint8>` |
//! | `VisibilityChunk::data` | compressed visibility, `TArray<uint8>` |
//! | `CompressedAnimData::compressed_byte_stream`, `compressed_curve_byte_stream` | ACL clips, `TArray<uint8>` |
//! | `DnaAssetTail::behavior`, `geometry` | RigLogic DNA streams |
//! | `SkinWeightProfile::bone_ids`, `bone_weights`, `SkelStreamedData::source_ray_tracing_geometry` | `TArray<uint8>` |
//! | the RigVM, `URigHierarchy` and dynamic-mesh spans (`rows.rs`) | read to their end and kept whole: formats with no writer here |
//! | `PcgAttribute::values` (`rows.rs`) | an attribute's `Values` then `DefaultValue`, one `Vec<u8>`, widths set by its `EPCGMetadataTypes` id |
//! | `TailValue::Bytes` | a dispatch-table piece read as raw bytes |
//! | `UnknownSchemaTail::zero_mask`, `values` | a property block whose schema is missing, so its meaning is unknown |
//!
//! Fixed-size byte arrays not typed yet: `StaticMeshLodBuffers::Streamed`'s
//! `depth_only_and_flags` and `buffer_metadata` (`[u8; 8]`, `[u8; 72]`) and
//! `RayTracingProxyLod::sections` (`[u8; 40]` each).
//!
//! # Payloads another serializer owns
//!
//! Several of these tails end in a blob a *different* serializer produced: a
//! texture mip's block-compressed pixels, a material's compiled shader map,
//! `UBodySetup`'s Chaos physics data. Those stay byte strings here, and that is
//! not the model quietly retaining a span — they are leaf data, not an encoding
//! of some richer value this layer could recover and re-emit. What the model
//! owes them is *addressing*: which format, which bulk-data index, how long.
//! Decoding them is its own work item.
//!
//! # A tail is a chain, and parts of it are property-dependent
//!
//! An export's tail is not one class's data — it is every class in the
//! inheritance chain appending its own, base to derived. A `UStaticMeshComponent`
//! export's 16 bytes are `UActorComponent`'s 4, `USceneComponent`'s 4 and
//! `UStaticMeshComponent`'s 8. Modeling "the StaticMeshComponent tail" in
//! isolation reads the wrong 8 bytes and reports success, which is exactly what
//! the first version of this module did before the gate caught it.
//!
//! No model here derives `Eq`. Nearly all of them reach a float sooner or later
//! — bounds, weights, barycentric coordinates — so equality is `PartialEq` and
//! byte-level comparison is the gate's job, not the type's.
//!
//! Worse for a writer: some of it is conditional on *property values*.
//! `USceneComponent` writes its baked bounds only when `bComputeBoundsOnceForGame`
//! is set on the live object, so the tail cannot be written without the property
//! block — the two are not independent, and any tail model has to take the block
//! as an input. See `scene_component_writes_bounds` for how far the block alone
//! can answer that.

use anyhow::{Context, Result, bail};

use super::archive::{Ar, Put, Reader, Writer};
use super::block::{flattened_schema, read_struct, write_block};
use super::common::{bulk_entry, native_count, read_bulk_array, write_i32_array};
pub use super::common::{BulkArray, WeightedRandomSampler};
use super::limits::MAX_NATIVE_COUNT;
use super::ue_struct::{
    Box3d, Box3f, BoxSphereBounds, BspSurf, ClothBufferIndexMapping, ClothingSectionData,
    DuplicatedVertexIndex, EntryToValueKey, VertexInfluenceOffset, FuncMapEntry, GeometryCollectionMeshElement,
    GeometryCollectionSection, GrassWeightOffset, Guid, HashedName, ImplementedInterface,
    Int32Vector, LightmassPrimitiveSettings, LinearColor, LumenCardBuildData,
    MemoryImageTypeDependency, MeshBoneInfo, MeshToMeshVertData, MeshUvChannelInfo, ModelVertex,
    MorphTargetDelta, NameToIndex, PackedHierarchyNode, PageStreamingState, PerPlatformFloat,
    PlatformTypeLayoutParameters, PrecomputedVisibilityCell, ShaHash, SparseDistanceFieldMip,
    StaticMaterial, StaticMeshBuffersSize, StaticMeshSection, StripDataFlags, Transform,
    UcsModifiedProperty, VTablePatch, Vector2d, Vector2f, Vector3d, Vector3f, Vector4f, read_one,
    read_vec, write_vec,
};
use super::usmap::Usmap;
use super::value::{FName, FStr, PropValue, PropertyBlock};

mod primitives;
pub use primitives::*;
mod components;
pub use components::*;
mod texture;
pub use texture::*;
mod static_mesh;
pub use static_mesh::*;
mod skeletal_mesh;
pub use skeletal_mesh::*;
mod audio;
pub use audio::*;
mod animation;
pub use animation::*;
mod reflection;
pub use reflection::*;
mod composed;
pub use composed::*;
mod chaos;
pub use chaos::*;
mod shader;
pub use shader::*;
mod level;
pub use level::*;
mod misc;
pub use misc::*;
mod rows;
use rows::*;

/// A payload behind a present flag that may itself not be written.
///
/// Several tails gate a flag on something outside it — the strip flags, the
/// property block, a cooked flag, the export's class — and the flag then gates
/// the payload. That is three states on the wire, and this names them rather
/// than nesting two `Option`s.
#[derive(Debug, Clone, PartialEq)]
pub enum Gated<T> {
    /// The gate was closed: not even the flag is written.
    Absent,
    /// The flag is written and clear; nothing follows it.
    Off,
    /// The flag is written and set, and the payload follows.
    On(T),
}

impl<T> Gated<T> {
    /// Whether the flag is written at all.
    pub fn is_present(&self) -> bool {
        !matches!(self, Gated::Absent)
    }

    /// The payload, when the flag is set.
    pub fn payload(&self) -> Option<&T> {
        match self {
            Gated::On(t) => Some(t),
            Gated::Absent | Gated::Off => None,
        }
    }
}


/// What a tail model needs beyond its own bytes.
///
/// Bulk payloads are referenced by an index into the *package's* bulk-data map,
/// and whether one is inline is decided by comparing that entry's offset against
/// the reader's position — which is a position in the whole export, not in the
/// tail. So a model that touches bulk data needs both the map and where its
/// slice starts.
#[derive(Clone, Copy)]
pub struct TailContext<'a> {
    /// `(serial offset, serial size)` per bulk-data index.
    pub bulk_data: &'a [(i64, i64)],
    /// The tail's offset within the export payload.
    pub origin: usize,
    /// Needed by any tail that embeds a reflected struct — the material caches
    /// are property blocks, so they cannot be read or written without a schema.
    pub usmap: &'a Usmap,
    /// How to find a layout the `.usmap` does not carry: a `UDataTable`'s row
    /// struct, or a user-defined struct nested inside another package's block.
    /// Both directions need it — regenerating a nested block's header needs the
    /// nested schema just as much as reading it did.
    pub resolver: Option<&'a dyn super::archive::PackageResolver>,
    /// The export's `object_flags`. Some tails are conditional on them:
    /// `FLevelInstanceActorGuid::operator<<` (LevelInstanceActorGuid.cpp) writes
    /// its GUID only `if (!Actor->IsTemplate())`, so an archetype's tail is
    /// sixteen bytes shorter than an instance's.
    pub object_flags: u32,
}

impl TailContext<'_> {
    /// `UObject::IsTemplate()` — `RF_ClassDefaultObject | RF_ArchetypeObject`.
    pub fn is_template(&self) -> bool {
        is_template_flags(self.object_flags)
    }
}

/// `UObject::IsTemplate()` on an export's raw `object_flags`:
/// `RF_ClassDefaultObject | RF_ArchetypeObject`.
pub(super) fn is_template_flags(object_flags: u32) -> bool {
    crate::iostore::package::zen::EObjectFlags(object_flags).is_template()
}

/// Headline classes whose whole tail chain this module models.
///
/// Not the complete set: the dispatch also models `GeometryCollection`, the
/// struct/class chains, the Niagara, PCG and sound classes and every
/// [`COMPOSED_TAILS`] key, among others (`CLASS_TAILS` and `FAMILY_TAILS`). A
/// gate that enumerated only this list would skip them; ask [`roundtrip_tail`]
/// instead. Every entry here is a `CLASS_TAILS` row (tested).
pub const MODELED_TAILS: &[&str] = &[
    "StaticMeshComponent",
    "InstancedStaticMeshComponent",
    "FoliageInstancedStaticMeshComponent",
    "HLODInstancedStaticMeshComponent",
    "HierarchicalInstancedStaticMeshComponent",
    "Texture2D",
    "TextureCube",
    "VolumeTexture",
    "Texture2DArray",
    "TextureLightProfile",
    "Material",
    "MaterialInstanceConstant",
    "LandscapeMaterialInstanceConstant",
    "MaterialInstanceDynamic",
    "BodySetup",
    "StaticMesh",
    "SkeletalMesh",
    "AnimSequence",
    "DNAAsset",
    "StaticMeshActor",
    "AkAudioEvent",
    "Model",
    "Level",
];

/// Decode a modeled tail and re-emit it, for verification against the span it
/// would replace. `None` when the class has no model yet.
///
/// Takes the property block because the tail's *shape* depends on it.
///
/// A class that appends no tail of its own serializes exactly its nearest
/// tail-owning ancestor's chain, so when nothing matches by name this retries
/// as that ancestor. Every Blueprint-generated class is in that position — it
/// overrides no `Serialize` — and the literal-name arms hid the fact: because
/// `UInstancedStaticMeshComponent` is dispatched by name, no *family* key was
/// ever registered for it, so `TC_InstancedStaticMesh_Sprites_C` matched
/// neither and 2,349 of its exports reported "no model" for a chain that has
/// been modeled all along.
///
/// Deliberately a last resort rather than a normalisation up front: reducing
/// every class to its nearest owner first would re-route the native classes
/// that currently resolve through the family key, and those already pass.
pub fn roundtrip_tail(
    class: &str,
    tail: &[u8],
    names: &[String],
    block: &PropertyBlock,
    ctx: TailContext,
) -> Option<Result<Vec<u8>>> {
    if let Some(got) = roundtrip_tail_exact(class, tail, names, block, ctx) {
        return Some(got);
    }
    match tail_owners(class, ctx.usmap).first() {
        Some(nearest) if nearest != class => roundtrip_tail_exact(nearest, tail, names, block, ctx),
        _ => None,
    }
}

/// What a class tail is read and written against besides its own bytes.
#[derive(Clone, Copy)]
struct TailInput<'a> {
    /// The class the dispatch matched: the export's own, or its nearest
    /// tail-owning ancestor when [`roundtrip_tail`] falls back to it. Some
    /// models branch on it (a texture's mip flag, a material instance).
    class: &'a str,
    /// The export's property block. Several tails' shapes depend on it.
    block: &'a PropertyBlock,
    ctx: TailContext<'a>,
}

/// A class tail decoded into a typed value that writes the same bytes back.
///
/// Implemented by each model whose read and write take the same inputs, so its
/// row in [`CLASS_TAILS`]/[`FAMILY_TAILS`] is just `roundtrip::<Model>` and
/// the read → check-every-byte-consumed → write sequence lives once, in
/// [`roundtrip_with`].
trait TailModel: Sized {
    fn read_tail(r: &mut Reader, input: &TailInput) -> Result<Self>;
    fn write_tail(&self, w: &mut Writer, input: &TailInput) -> Result<()>;
}

/// A model's round trip: decode `tail`, require that every byte was consumed,
/// and write the value back.
fn roundtrip<M: TailModel>(tail: &[u8], names: &[String], input: &TailInput) -> Result<Vec<u8>> {
    roundtrip_with(tail, names, input.ctx, |r| M::read_tail(r, input), |m, w| m.write_tail(w, input))
}

/// [`roundtrip`] with the read and write given directly, for a model whose
/// read takes an argument the dispatch fixes per row.
fn roundtrip_with<T>(
    tail: &[u8],
    names: &[String],
    ctx: TailContext,
    read: impl FnOnce(&mut Reader) -> Result<T>,
    write: impl FnOnce(&T, &mut Writer) -> Result<()>,
) -> Result<Vec<u8>> {
    let mut r = reader(tail, names, ctx);
    let modeled = read(&mut r)?;
    consumed_all(&r, tail)?;
    let mut w = Writer::with_resolver(ctx.resolver);
    write(&modeled, &mut w)?;
    Ok(w.into_bytes())
}

/// A model that stopped short of its span has not modeled the tail.
fn consumed_all(r: &Reader, tail: &[u8]) -> Result<()> {
    if r.o != tail.len() {
        bail!("model consumed {} of {} tail bytes", r.o, tail.len());
    }
    Ok(())
}

/// A chain written base first: each class's tail follows its base's.
impl<A: TailModel, B: TailModel> TailModel for (A, B) {
    fn read_tail(r: &mut Reader, input: &TailInput) -> Result<Self> {
        Ok((A::read_tail(r, input)?, B::read_tail(r, input)?))
    }
    fn write_tail(&self, w: &mut Writer, input: &TailInput) -> Result<()> {
        self.0.write_tail(w, input)?;
        self.1.write_tail(w, input)
    }
}

impl<A: TailModel, B: TailModel, C: TailModel> TailModel for (A, B, C) {
    fn read_tail(r: &mut Reader, input: &TailInput) -> Result<Self> {
        Ok((A::read_tail(r, input)?, B::read_tail(r, input)?, C::read_tail(r, input)?))
    }
    fn write_tail(&self, w: &mut Writer, input: &TailInput) -> Result<()> {
        self.0.write_tail(w, input)?;
        self.1.write_tail(w, input)?;
        self.2.write_tail(w, input)
    }
}

/// `impl TailModel` for models whose read and write take the same few inputs.
/// The two expressions see the reader or writer, the input and (for the
/// write) the model under the names given.
macro_rules! tail_model {
    ($ty:ty, |$r:ident, $i:ident| $read:expr, |$m:ident, $w:ident, $wi:ident| $write:expr) => {
        impl TailModel for $ty {
            fn read_tail($r: &mut Reader, $i: &TailInput) -> Result<Self> {
                $read
            }
            fn write_tail(&self, $w: &mut Writer, $wi: &TailInput) -> Result<()> {
                let $m = self;
                $write
            }
        }
    };
}

tail_model!(StaticMeshComponentChainTail, |r, i| Self::read(r, i.block), |m, w, i| m.write(w, i.block));
tail_model!(SceneComponentChainTail, |r, i| Self::read(r, i.block), |m, w, i| m.write(w, i.block));
// Only the hierarchical classes write the cluster tree, so the class decides.
tail_model!(
    InstancedStaticMeshComponentChainTail,
    |r, i| Self::read(r, i.block, is_hierarchical(i.class)),
    |m, w, i| m.write(w, i.block)
);
// A `UMaterial` always writes inline shader maps; an instance writes its own
// cache first and defers to the property block.
tail_model!(
    MaterialChainTail,
    |r, i| Self::read(r, i.block, i.ctx, i.class != "Material"),
    |m, w, i| m.write(w, i.block, i.ctx)
);
tail_model!(SkeletalMeshTail, |r, i| Self::read(r, i.block, i.ctx), |m, w, i| m.write(w, i.block));
tail_model!(AkAudioEventTail, |r, i| Self::read(r, i.ctx), |m, w, i| m.write(w, i.ctx));
tail_model!(SoundWaveTail, |r, i| Self::read(r, i.ctx), |m, w, i| m.write(w, i.ctx));
tail_model!(StaticMeshTail, |r, i| Self::read(r, i.ctx), |m, w, _i| m.write(w));
tail_model!(BodySetupTail, |r, i| Self::read(r, i.ctx), |m, w, _i| m.write(w));
tail_model!(ActorTail, |r, _i| Self::read(r), |m, w, _i| m.write(w));
tail_model!(ModelTail, |r, _i| Self::read(r), |m, w, _i| m.write(w));
tail_model!(LevelTail, |r, _i| Self::read(r), |m, w, _i| m.write(w));
tail_model!(AnimSequenceChainTail, |r, _i| Self::read(r), |m, w, _i| m.write(w));
tail_model!(DnaAssetTail, |r, _i| Self::read(r), |m, w, _i| m.write(w));
tail_model!(MorphTargetTail, |r, _i| Self::read(r), |m, w, _i| m.write(w));
tail_model!(ModelComponentTail, |r, _i| Self::read(r), |m, w, _i| m.write(w));
tail_model!(SkeletonTail, |r, _i| Self::read(r), |m, w, _i| m.write(w));
tail_model!(StructTail, |r, _i| Self::read(r), |m, w, _i| m.write(w));
tail_model!(FunctionTail, |r, _i| Self::read(r), |m, w, _i| m.write(w));
tail_model!(ClassTail, |r, _i| Self::read(r), |m, w, _i| m.write(w));
tail_model!(BlueprintGeneratedClassTail, |r, _i| Self::read(r), |m, w, _i| m.write(w));
tail_model!(GeometryCollectionTail, |r, _i| Self::read(r), |m, w, _i| m.write(w));

/// One row of the dispatch: a class name or family key, and its round trip.
type TailRoundTrip = fn(&[u8], &[String], &TailInput) -> Result<Vec<u8>>;

/// Tails matched by the class's own name, tried first.
const CLASS_TAILS: &[(&str, TailRoundTrip)] = &[
    ("AnimInstance", anim_instance_tail),
    ("StaticMeshComponent", roundtrip::<StaticMeshComponentChainTail>),
    ("InstancedStaticMeshComponent", roundtrip::<InstancedStaticMeshComponentChainTail>),
    ("FoliageInstancedStaticMeshComponent", roundtrip::<InstancedStaticMeshComponentChainTail>),
    ("HLODInstancedStaticMeshComponent", roundtrip::<InstancedStaticMeshComponentChainTail>),
    ("HierarchicalInstancedStaticMeshComponent", roundtrip::<InstancedStaticMeshComponentChainTail>),
    ("Texture2D", texture_chain_tail::<true>),
    ("TextureLightProfile", texture_chain_tail::<true>),
    ("TextureCube", texture_chain_tail::<false>),
    ("VolumeTexture", texture_chain_tail::<false>),
    ("Texture2DArray", texture_chain_tail::<false>),
    // `MaterialInstance` is listed for the ancestor fallback: any instance
    // class without its own name resolves to it, and the tail is the same.
    ("Material", roundtrip::<MaterialChainTail>),
    ("MaterialInstance", roundtrip::<MaterialChainTail>),
    ("MaterialInstanceConstant", roundtrip::<MaterialChainTail>),
    ("LandscapeMaterialInstanceConstant", roundtrip::<MaterialChainTail>),
    ("MaterialInstanceDynamic", roundtrip::<MaterialChainTail>),
    // `AStaticMeshActor` adds nothing of its own; its whole tail is `AActor`'s.
    ("StaticMeshActor", roundtrip::<ActorTail>),
    ("AkAudioEvent", roundtrip::<AkAudioEventTail>),
    ("Model", roundtrip::<ModelTail>),
    ("Level", roundtrip::<LevelTail>),
    ("AnimSequence", roundtrip::<AnimSequenceChainTail>),
    ("DNAAsset", roundtrip::<DnaAssetTail>),
    ("SkeletalMesh", roundtrip::<SkeletalMeshTail>),
    ("StaticMesh", roundtrip::<StaticMeshTail>),
    ("RigVM", rigvm_span),
    ("RigHierarchy", rig_hierarchy_span),
    ("BodySetup", roundtrip::<BodySetupTail>),
];

/// Tails matched by *chain* rather than by name: the key is
/// [`tail_owners`] joined with `+`, most-derived first. A class that appends
/// nothing of its own has exactly its ancestors' tail, and most of the long
/// tail is that — 49 actor subclasses and 42 scene-component subclasses in the
/// corpus, 242,647 exports between them, none of which needs a row naming it.
/// Keys not here are looked up in [`COMPOSED_TAILS`].
const FAMILY_TAILS: &[(&str, TailRoundTrip)] = &[
    ("LandscapeComponent+SceneComponent+ActorComponent", landscape_component_tail),
    ("LandscapeHeightfieldCollisionComponent+SceneComponent+ActorComponent", landscape_collision_tail),
    ("PCGMetadata", pcg_metadata_tail),
    ("DataTable", data_table_tail),
    ("StringTable", string_table_tail),
    ("UserDefinedStruct+ScriptStruct+Struct", user_defined_struct_tail),
    ("MorphTarget", roundtrip::<MorphTargetTail>),
    ("SoundWave", roundtrip::<SoundWaveTail>),
    ("ModelComponent+SceneComponent+ActorComponent", roundtrip::<(SceneComponentChainTail, ModelComponentTail)>),
    ("Skeleton", roundtrip::<SkeletonTail>),
    ("RecastNavMesh+Actor", recast_nav_mesh_tail),
    ("PCGLandscapeCache", pcg_landscape_cache_tail),
    ("InstancedFoliageActor+Actor", instanced_foliage_actor_tail),
    ("ComputeGraph", compute_graph_tail),
    ("DynamicMesh", dynamic_mesh_span),
    ("Struct", roundtrip::<StructTail>),
    ("Function+Struct", roundtrip::<(StructTail, FunctionTail)>),
    ("ScriptStruct+Struct", script_struct_tail),
    ("Class+Struct", roundtrip::<(StructTail, ClassTail)>),
    (
        "BlueprintGeneratedClass+Class+Struct",
        roundtrip::<(StructTail, ClassTail, BlueprintGeneratedClassTail)>,
    ),
    ("ControlRigBlueprintGeneratedClass+BlueprintGeneratedClass+Class+Struct", control_rig_class_tail),
    ("RigVMMemoryStorageGeneratorClass+Class+Struct", rigvm_memory_storage_class_tail),
    // Subclasses of `UStaticMeshComponent` that add nothing of their own.
    ("StaticMeshComponent+SceneComponent+ActorComponent", roundtrip::<StaticMeshComponentChainTail>),
    ("GeometryCollection", roundtrip::<GeometryCollectionTail>),
    ("NiagaraScript", niagara_script_tail),
    ("NiagaraSystem", niagara_system_tail),
    ("VectorFieldStatic", vector_field_static_tail),
    ("WorldPartitionRuntimeCellData", world_partition_cell_data_tail),
    // `USkeletalBodySetup` adds nothing over `UBodySetup`.
    ("BodySetup", roundtrip::<BodySetupTail>),
    ("Actor", roundtrip::<ActorTail>),
    ("SceneComponent+ActorComponent", roundtrip::<SceneComponentChainTail>),
    ("Texture2D+Texture", texture_chain_tail::<true>),
];

/// [`roundtrip_tail`] without the ancestor fallback: look the class up in
/// [`CLASS_TAILS`], then its tail-owner family key in [`FAMILY_TAILS`] and
/// [`COMPOSED_TAILS`].
fn roundtrip_tail_exact(
    class: &str,
    tail: &[u8],
    names: &[String],
    block: &PropertyBlock,
    ctx: TailContext,
) -> Option<Result<Vec<u8>>> {
    let input = TailInput { class, block, ctx };
    if let Some((_, f)) = CLASS_TAILS.iter().find(|(k, _)| *k == class) {
        return Some(f(tail, names, &input));
    }
    let key = owner_key(class, ctx.usmap);
    if let Some((_, f)) = FAMILY_TAILS.iter().find(|(k, _)| *k == key) {
        return Some(f(tail, names, &input));
    }
    // Families declared as a piece sequence rather than a bespoke type.
    let (_, pieces) = COMPOSED_TAILS.iter().find(|(k, _)| *k == key)?;
    Some(roundtrip_with(
        tail,
        names,
        ctx,
        |r| read_pieces(r, pieces, block, ctx),
        |values, w| write_pieces(w, values, pieces, block, ctx),
    ))
}

/// A reader over a tail that carries the package context.
///
/// Every tail model wants this: a nested `UUserDefinedStruct` property needs the
/// resolver to find its layout, and a bulk payload needs the map. Building a
/// bare `Reader` silently drops both, which reads as "unmodeled" when it is
/// really "unasked".
fn reader<'a>(tail: &'a [u8], names: &'a [String], ctx: TailContext<'a>) -> Reader<'a> {
    Reader::with_ctx(
        tail,
        names,
        &super::archive::ExportContext {
            bulk_data: ctx.bulk_data,
            resolver: ctx.resolver,
        },
    )
}

/// The ancestors of `class` — itself included — that append a tail of their own,
/// most-derived first.
///
/// This is what says whether a class needs a model naming it or is simply its
/// base classes' tail under a new name. It reads the `.usmap` super chain and
/// keeps the entries [`CLASSES_WITH_OWN_TAIL`](super::tails::CLASSES_WITH_OWN_TAIL)
/// lists, so it stays correct as arms are added.
pub fn tail_owners(class: &str, usmap: &Usmap) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = class.to_string();
    for _ in 0..64 {
        if super::tails::CLASSES_WITH_OWN_TAIL.contains(&cur.as_str()) {
            out.push(cur.clone());
        }
        match usmap.get(&cur).and_then(|s| s.super_name.clone()) {
            Some(s) => cur = s,
            None => break,
        }
    }
    out
}

/// [`tail_owners`] joined with `+`, so a whole family can be matched as one key.
fn owner_key(class: &str, usmap: &Usmap) -> String {
    tail_owners(class, usmap).join("+")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every family key in the dispatch must be one [`owner_key`] can
    /// produce: each `+` part a class with its own tail. A key naming a class
    /// the list lacks is a row nothing can ever reach.
    #[test]
    fn every_family_key_is_made_of_classes_with_their_own_tail() {
        let keys = FAMILY_TAILS.iter().map(|(k, _)| *k).chain(COMPOSED_TAILS.iter().map(|(k, _)| *k));
        for key in keys {
            for part in key.split('+') {
                assert!(
                    super::super::tails::CLASSES_WITH_OWN_TAIL.contains(&part),
                    "{key}: {part} is not in CLASSES_WITH_OWN_TAIL, so no class's family key can match it"
                );
            }
        }
    }

    /// Every class listed as appending a tail of its own is modeled: it is
    /// part of a family key, or in the chain of a class matched by name (as
    /// `MaterialInterface` is in `Material`'s). A class added to the list with
    /// neither would send all its exports to "no model".
    #[test]
    fn every_class_with_its_own_tail_has_a_row() {
        let usmap = Usmap::meteorite_shared().expect("bundled usmap");
        let covered: Vec<String> = FAMILY_TAILS
            .iter()
            .map(|(k, _)| *k)
            .chain(COMPOSED_TAILS.iter().map(|(k, _)| *k))
            .flat_map(|k| k.split('+').map(str::to_owned))
            .chain(CLASS_TAILS.iter().flat_map(|(k, _)| tail_owners(k, usmap)))
            .collect();
        let missing: Vec<&str> = super::super::tails::CLASSES_WITH_OWN_TAIL
            .iter()
            .copied()
            .filter(|c| !covered.iter().any(|k| k == c))
            .collect();
        assert!(missing.is_empty(), "classes with their own tail but no dispatch row: {missing:?}");
    }

    /// A key listed twice in one table leaves the second row unreachable.
    #[test]
    fn no_dispatch_key_is_listed_twice() {
        for table in [CLASS_TAILS, FAMILY_TAILS] {
            let mut keys: Vec<&str> = table.iter().map(|(k, _)| *k).collect();
            keys.sort_unstable();
            let before = keys.len();
            keys.dedup();
            assert_eq!(keys.len(), before, "a dispatch key is listed twice");
        }
        let mut keys: Vec<&str> = COMPOSED_TAILS.iter().map(|(k, _)| *k).collect();
        keys.retain(|k| FAMILY_TAILS.iter().any(|(f, _)| f == k));
        assert!(keys.is_empty(), "composed keys shadowed by a family row: {keys:?}");
    }

    /// [`MODELED_TAILS`] promises its classes are modeled by name.
    #[test]
    fn every_headline_modeled_class_has_a_class_row() {
        for class in MODELED_TAILS {
            assert!(CLASS_TAILS.iter().any(|(k, _)| k == class), "{class} is in MODELED_TAILS but has no CLASS_TAILS row");
        }
    }

    #[test]
    fn a_material_instance_with_a_force_nanite_usage_flag_is_refused() {
        let usmap = Usmap::meteorite_shared().expect("bundled usmap");
        let ctx = TailContext {
            bulk_data: &[],
            origin: 0,
            usmap,
            resolver: None,
            object_flags: 0,
        };
        let tail = MaterialChainTail {
            cached_expression_data: None,
            instance_cached_data: Gated::Off,
            shader_maps: None,
            force_nanite_usage: Some(0),
        };
        let mut w = super::super::archive::Writer::new();
        let error = tail.write(&mut w, &PropertyBlock::default(), ctx).unwrap_err();
        assert!(format!("{error:#}").contains("bForceNaniteUsage"), "{error:#}");
    }


    #[test]
    fn an_inline_bulk_payload_with_a_negative_or_out_of_range_index_is_refused() {
        let usmap = Usmap::meteorite_shared().expect("bundled usmap");
        let ctx = TailContext {
            bulk_data: &[(4, 2)],
            origin: 0,
            usmap,
            resolver: None,
            object_flags: 0,
        };
        for index in [-1i32, 1] {
            let mut bytes = index.to_le_bytes().to_vec();
            bytes.extend_from_slice(&[7, 7]);
            let mut r = Reader::new(&bytes, &[]);
            assert!(InlineBulkPayload::read(&mut r, ctx, "test").is_err(), "index {index}");
        }
        let mut bytes = 0i32.to_le_bytes().to_vec();
        bytes.extend_from_slice(&[7, 7]);
        let mut r = Reader::new(&bytes, &[]);
        let read = InlineBulkPayload::read(&mut r, ctx, "test").unwrap();
        assert_eq!(read.payload.as_deref(), Some(&[7u8, 7][..]));
    }

    /// An empty editor-tag map is a zero count the engine always writes, even
    /// when it is the last four bytes of the export.
    #[test]
    fn an_empty_editor_tag_map_at_the_end_of_a_tail_is_read_and_written() {
        let bytes = 0i32.to_le_bytes();
        let mut r = Reader::new(&bytes, &[]);
        let tail = BlueprintGeneratedClassTail::read(&mut r).expect("read");
        assert_eq!(r.o, 4, "the count was left unread");
        assert!(tail.editor_tags.is_empty());
        let mut w = super::super::archive::Writer::new();
        tail.write(&mut w).expect("write");
        assert_eq!(w.into_bytes(), bytes);
    }

    /// A remapped font's `CharRemap` pairs and a media source's `PlayerName`
    /// are read as values, not as a bare count or eight anonymous bytes.
    #[test]
    fn a_font_char_remap_and_a_media_player_name_round_trip_as_values() {
        let usmap = Usmap::meteorite_shared().expect("bundled usmap");
        let ctx = TailContext { bulk_data: &[], origin: 0, usmap, resolver: None, object_flags: 0 };
        let block = PropertyBlock::default();
        let names: Vec<String> = vec!["None".into(), "PlayerName".into()];
        let mut font = 2i32.to_le_bytes().to_vec();
        for half in [65u16, 97, 66, 98] {
            font.extend_from_slice(&half.to_le_bytes());
        }
        let mut player = 1u32.to_le_bytes().to_vec();
        player.extend_from_slice(&0u32.to_le_bytes());
        for (pieces, bytes) in [(&[TailPiece::U16PairMap][..], font), (&[TailPiece::Name][..], player)] {
            let mut r = Reader::new(&bytes, &names);
            let values = read_pieces(&mut r, pieces, &block, ctx).expect("read");
            assert_eq!(r.o, bytes.len(), "{pieces:?} left bytes unread");
            let mut w = super::super::archive::Writer::new();
            write_pieces(&mut w, &values, pieces, &block, ctx).expect("write");
            assert_eq!(w.into_bytes(), bytes, "{pieces:?}");
        }
    }

    #[test]
    fn writers_refuse_models_whose_parts_disagree() {
        let mut w = super::super::archive::Writer::new();
        let mip = TextureMip { bulk_index: 0, payload: Some(vec![1]), size_x: 1, size_y: 1, size_z: 1 };
        assert!(mip.write(&mut w, false).is_err());

        let mut w = super::super::archive::Writer::new();
        let maps = InlineShaderMaps { resources: 0, names: Vec::new(), locs: Vec::new(), data: vec![1] };
        assert!(maps.write(&mut w).is_err());

        assert!(check_managed_width(8, 1, 4).is_err());
        assert!(check_managed_width(8, 0, 4).is_ok());
        assert!(check_managed_width(4, 3, 4).is_ok());
    }
}
