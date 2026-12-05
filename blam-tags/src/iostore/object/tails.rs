//! Skip readers for the class-tail formats that have no model of their own.
//!
//! [`super::tail_models`] decodes every modeled class tail into values and
//! writes it back. A few interiors are some other serializer's format with no
//! writer here — `URigVM`'s bytecode, `URigHierarchy`, `UDynamicMesh`'s
//! attribute sets, Chaos implicit objects and BVH particles, DNA streams — so
//! the models keep those as byte spans, and these readers are how a model
//! finds where such a span ends. The PCG metadata types and the managed-array
//! types are the lookup enums the models share.
//!
//! The walker that once read every class tail here as a skipper
//! (`read_class_native_tail`) duplicated the models and had no caller, so it
//! was removed; a format fix now has one place to go.

use anyhow::{bail, Context, Result};
use std::collections::BTreeMap;

use super::archive::{tail_why, Reader};
use super::common::native_count;
use super::structs::*;
use super::usmap::Usmap;

/// `EPCGMetadataTypes` (PCGMetadataCommon.h), the id that decides how a PCG
/// attribute's values are written.
#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::FromRepr)]
#[repr(i32)]
pub(super) enum PcgMetadataType {
    Float = 0,
    Double = 1,
    Integer32 = 2,
    Integer64 = 3,
    Vector2 = 4,
    Vector = 5,
    Vector4 = 6,
    Quaternion = 7,
    Transform = 8,
    String = 9,
    Boolean = 10,
    Rotator = 11,
    Name = 12,
    SoftObjectPath = 13,
    SoftClassPath = 14,
}

impl PcgMetadataType {
    /// The type an attribute's id names, or `None` for an id this does not
    /// know, which the callers report as an unmodeled tail.
    pub(super) fn from_id(id: i32) -> Option<Self> {
        Self::from_repr(id)
    }

    /// On-disk size of one value. The vector, quaternion, rotator and
    /// transform types are the LWC double variants. `None` means the value has
    /// no fixed size: the variable-length types (`String`, `SoftObjectPath`,
    /// `SoftClassPath`), which the callers decode themselves.
    pub(super) fn value_size(self) -> Option<usize> {
        use PcgMetadataType::*;
        Some(match self {
            Float => 4,
            Double => 8,
            Integer32 => 4,
            Integer64 => 8,
            Vector2 => 16,
            Vector => 24,
            Vector4 => 32,
            Quaternion => 32,
            Transform => 80,
            // An FArchive bool is 32-bit. See `array_element_size`.
            Boolean => 4,
            Rotator => 24,
            Name => 8,
            String | SoftObjectPath | SoftClassPath => return None,
        })
    }

    /// The same value's size *inside the `Values` array*, which is not always
    /// [`Self::value_size`].
    ///
    /// `TArray<T>::operator<<` bulk-serializes whenever `sizeof(T) == 1`, so a
    /// `TArray<bool>` is written one **byte** per element — while the sibling
    /// `DefaultValue` goes through `FArchive::operator<<(bool&)` and is written
    /// as a 32-bit int. Same type, same function, two sizes four bytes apart;
    /// reading the array at 4 bytes an element sails past the end of one
    /// attribute into the next and only surfaces as an implausible count
    /// thousands of bytes later.
    pub(super) fn array_element_size(self) -> Option<usize> {
        match self {
            PcgMetadataType::Boolean => Some(1),
            other => other.value_size(),
        }
    }
}

/// A big-endian `u32` inside a RigLogic DNA stream.
///
/// The stream is what `UDNAAsset::Serialize` reads.
///
/// The DNA container is a foreign format embedded verbatim in the export: a
/// three-byte `DNA` signature, a generation/version pair, a section index, then
/// the sections themselves. Two things make it unlike anything else here —
/// **every scalar in it is big-endian**, and nothing records the stream's total
/// length. Its size is therefore the furthest section end, with section offsets
/// measured from the signature.
///
/// Measured on `SK_Samuel_Marcus_Head_Gameplay`: generation 2, version 5, nine
/// sections (`desc`, `defn`, `bhvr`, `geom`, `mlbh`, `rbfb`, `rbfe`, `jbmd`, …),
/// whose index ends at exactly `desc`'s offset of 155.
pub(super) fn dna_be32(b: &[u8], o: usize) -> Result<usize> {
    let s = b.get(o..o + 4).context("DNA read past end")?;
    Ok(u32::from_be_bytes([s[0], s[1], s[2], s[3]]) as usize)
}

/// The absolute end of the DNA stream starting at `start`, when the container
/// records section sizes — which only version 5 and later do. Returns `Ok(None)`
/// for an older header, whose length its own bytes cannot give.
pub(super) fn dna_stream_end(b: &[u8], start: usize) -> Result<Option<usize>> {
    if b.get(start..start + 3) != Some(b"DNA".as_slice()) {
        bail!("no DNA signature @ {start}");
    }
    let ver = b.get(start + 5..start + 7).context("DNA version past end")?;
    if u16::from_be_bytes([ver[0], ver[1]]) < 5 {
        return Ok(None);
    }
    let count = dna_be32(b, start + 7)?;
    if count > 256 {
        bail!("implausible DNA section count {count} @ {start}");
    }
    let mut end = 0usize;
    for i in 0..count {
        // Each index entry: a four-character id, its generation and version,
        // then the section's offset and size — offsets measured from `start`.
        let p = start + 11 + i * 16;
        end = end.max(dna_be32(b, p + 8)?.saturating_add(dna_be32(b, p + 12)?));
    }
    let stop = start.checked_add(end).filter(|e| *e > start && *e <= b.len());
    Ok(Some(stop.with_context(|| format!("DNA stream ends past the export @ {start}"))?))
}

/// The furthest section offset an unsized (pre-version-5) DNA header records.
/// Its table is eight bare `uint32` offsets and no sizes, so this only bounds
/// where the stream's data must still be running.
pub(super) fn dna_unsized_floor(b: &[u8], start: usize) -> Result<usize> {
    let mut m = 0usize;
    for i in 0..8 {
        m = m.max(dna_be32(b, start + 7 + i * 4)?);
    }
    Ok(start + m)
}

/// `FRigVMPropertyPathDescription::operator<<` (RigVMPropertyPath.h:55).
pub(super) fn read_rigvm_property_paths(r: &mut Reader) -> Result<()> {
    let n = native_count(r, "PropertyPathDescriptions")?;
    for _ in 0..n {
        r.i32()?; // PropertyIndex
        r.fstring()?; // HeadCPPType
        r.fstring()?; // SegmentPath
    }
    Ok(())
}

/// `FRigVMOperand::Serialize` (RigVMMemoryCommon.cpp:14): a `uint8` memory type
/// and two `uint16` indices.
pub(super) const RIGVM_OPERAND: usize = 5;

/// `FRigVMByteCode::Load` (RigVMByteCode.cpp:471). Instructions are *re-encoded*
/// on load rather than copied, so the stream is a sequence of tagged ops rather
/// than a byte blob: a `uint8` opcode, then that op's struct — which opens with
/// its own copy of the opcode, because every op derives from `FRigVMBaseOp`.
pub(super) fn read_rigvm_bytecode(r: &mut Reader) -> Result<()> {
    // ERigVMOpCode. Values 0..=64 are the deprecated fixed-arity `Execute`
    // forms, which `Load` folds into `Execute` before dispatching.
    const EXECUTE_64: u8 = 64;
    const ZERO: u8 = 65;
    const COPY: u8 = 68;
    const EQUALS: u8 = 71;
    const NOT_EQUALS: u8 = 72;
    const JUMP_ABSOLUTE: u8 = 73;
    const JUMP_BACKWARD: u8 = 75;
    const JUMP_ABSOLUTE_IF: u8 = 76;
    const JUMP_BACKWARD_IF: u8 = 78;
    const EXIT: u8 = 80;
    const BEGIN_BLOCK: u8 = 81;
    const END_BLOCK: u8 = 82;
    const INVOKE_ENTRY: u8 = 99;
    const JUMP_TO_BRANCH: u8 = 100;
    const EXECUTE: u8 = 101;
    const RUN_INSTRUCTIONS: u8 = 102;
    const SETUP_TRAITS: u8 = 103;

    let count = native_count(r, "RigVM instructions")?;
    for _ in 0..count {
        let op = r.u8()?;
        let op = if op <= EXECUTE_64 { EXECUTE } else { op };
        match op {
            // `FRigVMExecuteOp::Serialize`: opcode, `FunctionIndex`,
            // `ArgumentCount`, then the predicate range — all `uint16` — and
            // finally `ArgumentCount` operands.
            EXECUTE => {
                // The op's own opcode decides the layout: only `Execute` writes
                // `ArgumentCount`; the legacy `Execute_N_Operands` forms derive
                // it from the opcode and write none. No cooked 5.5 package has
                // those, so rather than read two predicate bytes as a count,
                // they are refused.
                let own = r.u8()?; // FRigVMBaseOp::OpCode
                if own != EXECUTE {
                    bail!("legacy fixed-arity RigVM execute op {own} is not modeled");
                }
                r.u16()?; // FunctionIndex
                let args = r.u16()? as usize;
                r.take(4)?; // FirstPredicateIndex, PredicateCount
                r.take(args * RIGVM_OPERAND)?;
            }
            // `FRigVMCopyOp`: source, target, `uint16 NumBytes` and a `uint8`
            // register type.
            COPY => {
                r.u8()?;
                r.take(2 * RIGVM_OPERAND + 3)?;
            }
            // Unary ops — `FRigVMUnaryOp` is opcode plus one operand. The
            // deprecated array opcodes reuse the same shapes by arity.
            ZERO..=67 | 69 | 70 | 83 | 98 => {
                r.u8()?;
                r.take(RIGVM_OPERAND)?;
            }
            // `FRigVMComparisonOp`: A, B, Result.
            EQUALS | NOT_EQUALS => {
                r.u8()?;
                r.take(3 * RIGVM_OPERAND)?;
            }
            // `FRigVMJumpOp`: an `int32` instruction index.
            JUMP_ABSOLUTE..=JUMP_BACKWARD => {
                r.u8()?;
                r.i32()?;
            }
            // `FRigVMJumpIfOp`: the condition operand, the target index, and a
            // `bool Condition` — four bytes, being an `FArchive` bool.
            JUMP_ABSOLUTE_IF..=JUMP_BACKWARD_IF => {
                r.u8()?;
                r.take(RIGVM_OPERAND + 8)?;
            }
            // `Exit` and `EndBlock` write nothing at all — `Load` calls
            // `AddExitOp`/`AddEndBlockOp` without touching the archive.
            EXIT | END_BLOCK => {}
            // Binary ops: `BeginBlock` plus the deprecated two-operand array ops.
            BEGIN_BLOCK | 84 | 85 | 90 | 92 | 93 | 95 => {
                r.u8()?;
                r.take(2 * RIGVM_OPERAND)?;
            }
            // Ternary array ops.
            86 | 87 | 88 | 89 | 96 | 97 => {
                r.u8()?;
                r.take(3 * RIGVM_OPERAND)?;
            }
            91 => {
                // ArrayFind, a quaternary op.
                r.u8()?;
                r.take(4 * RIGVM_OPERAND)?;
            }
            94 => {
                // ArrayIterator, a senary op.
                r.u8()?;
                r.take(6 * RIGVM_OPERAND)?;
            }
            // `FRigVMInvokeEntryOp::Serialize` is the one op that does **not**
            // write its opcode: it writes only the entry name, as an `FString`.
            INVOKE_ENTRY => {
                r.fstring()?;
            }
            // `FRigVMJumpToBranchOp`: operand + `int32 FirstBranchInfoIndex`.
            JUMP_TO_BRANCH => {
                r.u8()?;
                r.take(RIGVM_OPERAND + 4)?;
            }
            // `FRigVMRunInstructionsOp`: operand + start/end `int32`s.
            RUN_INSTRUCTIONS => {
                r.u8()?;
                r.take(RIGVM_OPERAND + 8)?;
            }
            // `FRigVMSetupTraitsOp` inherits `FRigVMUnaryOp::Serialize`.
            SETUP_TRAITS => {
                r.u8()?;
                r.take(RIGVM_OPERAND)?;
            }
            _ => bail!("unknown ERigVMOpCode {op} @ {}", r.o - 1),
        }
    }
    // `Entries` round-trip through `ImportText`, so they are stored as strings.
    let entries = native_count(r, "RigVM entries")?;
    for _ in 0..entries {
        r.fstring()?;
    }
    // `FRigVMBranchInfo::Serialize` (RigVMMemoryStorage.cpp:54): `int32 Index`,
    // the label as an `FString`, two `int32` indices and two `uint16`s.
    let branches = native_count(r, "RigVM branch infos")?;
    for _ in 0..branches {
        r.i32()?; // Index
        r.fstring()?; // Label
        r.take(12)?; // InstructionIndex, ArgumentIndex, FirstInstruction, LastInstruction
    }
    r.fstring()?; // PublicContextPathName — an FString, not an FName
    Ok(())
}

/// `URigVM::Load` (RigVM.cpp:157), for a package new enough that every version
/// gate is satisfied — which is every cooked CE asset.
pub(super) fn read_rigvm(r: &mut Reader, usmap: &Usmap) -> Result<()> {
    let why = tail_why();
    macro_rules! stage {
        ($s:expr) => {
            if why {
                eprintln!("  rigvm: {} @ {}", $s, r.o);
            }
        };
    }
    r.u32()?; // CachedVMHash
    read_rigvm_property_paths(r)?; // ExternalPropertyPathDescriptions
    let fns = native_count(r, "RigVM function names")?;
    r.take(fns * 8)?; // FunctionNamesStorage: TArray<FName>
    stage!("bytecode start");
    read_rigvm_bytecode(r)?;
    stage!("parameters");
    // `FRigVMParameter::Load` (RigVM.cpp:65).
    let params = native_count(r, "RigVM parameters")?;
    for _ in 0..params {
        r.u8()?; // Type
        r.name()?; // Name
        r.i32()?; // RegisterIndex
        r.fstring()?; // CPPType
        r.name()?; // ScriptStructPath
    }
    // `OperandToDebugRegisters` is reached by a bare `Ar <<` on the `TMap`, so
    // it uses `TMap`'s own operator — a plain count and that many pairs — not
    // `FMapProperty`'s delta-serialized form.
    stage!("debug register map");
    let debug = native_count(r, "RigVM debug register map")?;
    for _ in 0..debug {
        r.take(RIGVM_OPERAND)?; // key
        let n = native_count(r, "RigVM debug registers")?;
        r.take(n * RIGVM_OPERAND)?;
    }
    stage!("memory storages");
    // `FRigVMMemoryStorageStruct::Serialize` (RigVMMemoryStorageStruct.cpp:39)
    // is `FInstancedPropertyBag`'s, then the memory type and property paths.
    for _ in 0..3 {
        read_native_variable_struct(r, "InstancedPropertyBag", usmap, super::limits::TOP)?;
        r.u8()?; // MemoryType
        read_rigvm_property_paths(r)?;
    }
    Ok(())
}

/// `EManagedArrayType`, in the order `ManagedArrayTypeValues.inl` declares them
/// (`FNoneType` is 0, so 1 is the first real entry). The variant names are the
/// engine's own spellings, which the collection reader and error text print.
#[derive(Debug, Clone, Copy, PartialEq, Eq, strum::FromRepr, strum::IntoStaticStr)]
#[repr(i32)]
pub enum ManagedArrayType {
    None = 0,
    Vector,
    IntVector,
    Vector2D,
    LinearColor,
    Int32,
    Bool,
    Transform,
    String,
    Float,
    Quat,
    BoneNode,
    MeshSection,
    Box,
    IntArray,
    Guid,
    UInt8,
    VectorArrayPointer,
    VectorArrayUniquePointer,
    ImplicitObject3Pointer,
    ImplicitObject3UniquePointer,
    ImplicitObject3SerializablePtr,
    BVHParticlesFloat3Pointer,
    BVHParticlesFloat3UniquePointer,
    PBDRigidParticleHandle3fPtr,
    PBDGeometryCollectionParticleHandle3fPtr,
    GeometryParticle3fUniquePtr,
    ImplicitObject3ThreadSafeSharedPointer,
    ImplicitObject3SharedPointer,
    PBDRigidClusteredParticleHandle3fPtr,
    ConvexUniquePtr,
    Vector2DArray,
    Double,
    IntVector4,
    Vector3d,
    IntVector2,
    IntVector2Array,
    Int32Array,
    FloatArray,
    Vector4f,
    VectorArray,
    PBDRigidParticle3fUniquePtr,
    ImplicitObjectRefCountedPtr,
    ConvexRefCountedPtr,
    Transform3f,
    IntVector3Array,
    Vector4fArray,
    PMatrix33d,
    PMatrix33dArray,
    Vector3fNestedArray,
}

impl ManagedArrayType {
    /// The type an attribute's id names, or `None` for an id the engine
    /// doesn't define (including any negative one).
    pub fn from_id(id: i32) -> Option<Self> {
        Self::from_repr(id)
    }

    /// The engine's name for this type.
    pub fn name(self) -> &'static str {
        self.into()
    }
}

/// `FImplicitObject::SerializationFactory` (ImplicitObject.cpp:406) dispatches on
/// an `int8` type byte and the object then serializes itself.
/// `FImplicitObject::SerializeImp` is the shared prefix: `bIsConvex` and
/// `bDoCollide` (four bytes each, being `FArchive` bools) then a one-byte
/// `CollisionType`.
///
/// CE ships exactly two shapes across all 14 collections — 1440 spheres and
/// 1434 convex hulls — so the rest of the factory's hierarchy (level sets,
/// triangle meshes, unions, height fields and the scaled/instanced wrappers)
/// is deliberately not modelled; hitting one reports an unmodeled tail.
pub(super) fn read_chaos_implicit_object(r: &mut Reader) -> Result<()> {
    const SPHERE: i8 = 0;
    const CONVEX: i8 = 8;
    let ty = r.u8()? as i8;
    r.take(9)?; // bIsConvex, bDoCollide, CollisionType
    match ty {
        // TSphere: Center then a radius written as `FRealSingle` (it lives in
        // the base class's Margin).
        SPHERE => {
            r.take(16)?;
        }
        // FConvex::SerializeImp (Convex.h:890).
        CONVEX => {
            let planes = native_count(r, "convex planes")?;
            r.take(planes * 24)?; // TPlaneConcrete: MX + MNormal, float3 each
            let verts = native_count(r, "convex vertices")?;
            r.take(verts * 12)?;
            r.take(24)?; // LocalBoundingBox: TAABB (MMin, MMax)
            r.take(4)?; // Volume, as FRealSingle
            r.take(12)?; // CenterOfMass
            r.take(4)?; // Margin, as FRealSingle
            read_convex_structure_data(r)?;
            // Mixed precision in one struct, both measured: the inertia is a
            // float3 while the rotation is a **double** quaternion (its four
            // doubles have norm 1.0000).
            r.take(12 + 32)?; // UnitMassInertiaTensor, RotationOfMass
        }
        _ => bail!("unmodeled Chaos implicit object type {ty} @ {}", r.o - 10),
    }
    Ok(())
}

/// `FConvexStructureData::Serialize` (ConvexStructureData.h:253): an `int8`
/// index width, then the half-edge tables at that width
/// (ConvexHalfEdgeStructureData.h:556) — planes (2 indices each), half-edges
/// (3), vertices (1) and the unique edge list (1).
pub(super) fn read_convex_structure_data(r: &mut Reader) -> Result<()> {
    let w = match r.u8()? as i8 {
        0 => return Ok(()), // None: no container follows
        1 => 1,             // Small:  uint8
        2 => 2,             // Medium: int16
        3 => 4,             // Large:  int32
        n => bail!("unknown convex structure index type {n} @ {}", r.o - 1),
    };
    for per in [2usize, 3, 1, 1] {
        let n = native_count(r, "convex structure table")?;
        r.take(n * per * w)?;
    }
    Ok(())
}

/// `FBVHParticles::Serialize` (BVHParticles.cpp:62) = `FParticles::Serialize`
/// (Particles.h:122 — a four-byte `bSerialize` then the `MX` positions) followed
/// by the bounding-volume hierarchy (BoundingVolumeHierarchy.cpp:696).
///
/// Everything here is single-precision in CE's build, verified by the boxes
/// being byte-identical copies of the float3 particle positions.
pub(super) fn read_bvh_particles(r: &mut Reader) -> Result<()> {
    if r.u32()? == 0 {
        return Ok(()); // bSerialize false writes nothing more
    }
    let mx = native_count(r, "BVH particles")?;
    r.take(mx * 12)?; // FVector3f positions
    let globals = native_count(r, "BVH global objects")?;
    r.take(globals * 4)?;
    // `MWorldSpaceBoxes` is a **TMap<int32, TAABB>**, not an array (the second
    // `SerializeAsAABBs` overload, Box.h:528). A bare `Ar << TMap` uses TMap's
    // own operator — a count then key/value pairs — not `FMapProperty`'s
    // delta-serialized form, so each entry carries its int32 key.
    let boxes = native_count(r, "BVH world-space boxes")?;
    r.take(boxes * (4 + 24))?;
    r.i32()?; // MMaxLevels
    let nodes = native_count(r, "BVH nodes")?;
    for _ in 0..nodes {
        // `operator<<(TBVHNode)` (BoundingVolumeHierarchy.h:53) writes
        // LeafIndex, MAxis, MChildren, MMax, MMin — that order, **not**
        // declaration order.
        r.take(8)?; // LeafIndex, MAxis
        let children = native_count(r, "BVH node children")?;
        r.take(children * 4)?;
        r.take(24)?; // MMax, MMin
    }
    let leafs = native_count(r, "BVH leaves")?;
    for _ in 0..leafs {
        let n = native_count(r, "BVH leaf")?;
        r.take(n * 4)?;
    }
    Ok(())
}

/// `FArchive::SerializeCompressedNew`'s load path (Archive.cpp:707).
///
/// The v2 header's tag is `PACKAGE_FILE_TAG | (0x22222222 << 32)` and is
/// followed by the compressor's index; the v1 header is a bare
/// `PACKAGE_FILE_TAG` and names no compressor. The `UncompressedSize` of that
/// first `FCompressedChunkInfo` is not a size at all — it is the chunk size the
/// data was split at, which sets how many chunk infos follow.
pub(super) fn read_compressed_buffer(r: &mut Reader) -> Result<()> {
    const PACKAGE_FILE_TAG: u64 = 0x9E2A_83C1;
    const V2_HEADER_TAG: u64 = PACKAGE_FILE_TAG | (0x2222_2222u64 << 32);
    const LOADING_COMPRESSION_CHUNK_SIZE: u64 = 131072;

    let at = r.o;
    let tag = r.u64()?;
    let chunk_size_field = r.u64()?;
    match tag {
        V2_HEADER_TAG => {
            // FCompressionUtil::SerializeCompressorName: a `uint8` index, where
            // 0 means an `FString` name follows (1 None, 2 Oodle, 3 Zlib,
            // 4 Gzip, 5 LZ4).
            if r.u8()? == 0 {
                r.fstring()?;
            }
        }
        PACKAGE_FILE_TAG => {}
        _ => bail!("not a compressed-buffer header ({tag:#x}) @ {at}"),
    }
    let chunk_size = if chunk_size_field == PACKAGE_FILE_TAG {
        LOADING_COMPRESSION_CHUNK_SIZE
    } else {
        chunk_size_field
    };
    if chunk_size == 0 {
        bail!("compressed buffer declares a zero chunk size @ {at}");
    }
    r.u64()?; // Summary.CompressedSize
    let total_uncompressed = r.u64()?;
    let chunks = total_uncompressed.div_ceil(chunk_size);
    if chunks > 1_000_000 {
        bail!("implausible compressed chunk count {chunks} @ {at}");
    }
    let mut payload = 0u64;
    for _ in 0..chunks {
        // this chunk's compressed size, from the file, so the sum can overflow
        payload = payload
            .checked_add(r.u64()?)
            .with_context(|| format!("compressed payload overflows @ {at}"))?;
        r.u64()?; // and its uncompressed size
    }
    r.take(usize::try_from(payload).context("implausible compressed payload")?)?;
    Ok(())
}

/// `TDynamicVector<T>::Serialize` (DynamicVector.h:163) in its modern form: an
/// element count, and when non-zero a flag saying whether the blocks were
/// Oodle-compressed as one buffer.
/// Returns the element count `Num`, which the ref-count vector compares
/// against its used count.
pub(super) fn read_dynamic_vector(r: &mut Reader, elem: usize) -> Result<usize> {
    let n = r.u32()? as usize;
    if n == 0 {
        return Ok(0);
    }
    if r.u32()? != 0 {
        read_compressed_buffer(r)?;
        return Ok(n);
    }
    // Uncompressed, `Load` walks `ceil(Num / BlockSize)` blocks reading
    // `min(Num, BlockSize)` elements from each, but decrements `Num` by a
    // block after every one (DynamicVector.h:525-531). So the full blocks
    // come whole and the last one partial: exactly `Num` elements in all.
    r.take(n.checked_mul(elem).context("implausible dynamic vector size")?)?;
    Ok(n)
}

/// `FRefCountVector::Serialize` (RefCountVector.h:523). The free-index list is
/// written only when some ref count is unused and the data is neither
/// compacted nor compressed: with every count in use there are no free
/// indices, and otherwise they are rebuilt on load from the invalid ref-count
/// sentinels.
pub(super) fn read_ref_count_vector(r: &mut Reader) -> Result<()> {
    let compact = r.u32()? != 0;
    let compressed = r.u32()? != 0;
    let used = r.i32()?;
    let ref_counts = read_dynamic_vector(r, 2)?; // RefCounts: TDynamicVector<unsigned short>
    let all_used = usize::try_from(used).is_ok_and(|used| used == ref_counts);
    if !all_used && !compact && !compressed {
        read_dynamic_vector(r, 4)?; // FreeIndices
    }
    Ok(())
}

/// `TDynamicVector` behind the four-byte "is set" flag that
/// `SerializeOptionalVector` (DynamicMesh3_Serialization.cpp:70) writes.
pub(super) fn read_optional_dynamic_vector(r: &mut Reader, elem: usize) -> Result<()> {
    if r.u32()? != 0 {
        read_dynamic_vector(r, elem)?;
    }
    Ok(())
}

/// `TDynamicMeshOverlay::Serialize` (DynamicMeshOverlay.cpp:1745): the element
/// ref counts, the elements themselves (`ElementSize` reals apiece), the parent
/// vertex per element, and the per-triangle element indices.
pub(super) fn read_dynamic_mesh_overlay(r: &mut Reader, element_size: usize, real: usize) -> Result<()> {
    read_ref_count_vector(r)?;
    read_dynamic_vector(r, real * element_size)?; // Elements
    read_dynamic_vector(r, 4)?; // ParentVertices
    read_dynamic_vector(r, 4)?; // ElementTriangles
    Ok(())
}

/// `FDynamicMeshAttributeSet::Serialize` (DynamicMeshAttributeSet.cpp:1304).
/// Every layer list is a count followed by that many layers; each attribute
/// opens with its name, written through an `FNameAsStringProxyArchive`
/// (`TDynamicAttributeBase::Serialize`, DynamicAttribute.h:215), so it is an
/// `FString` rather than an `FName`.
pub(super) fn read_dynamic_mesh_attribute_set(r: &mut Reader) -> Result<()> {
    let t = tail_why();
    macro_rules! stage {
        ($s:expr) => {
            if t {
                eprintln!("    attrs: {} @ {}", $s, r.o);
            }
        };
    }
    r.u32()?; // bUseCompression, re-written here
    // `FDynamicMeshUVOverlay` carries two floats per element, normals three.
    stage!("uv layers");
    // Note an overlay's `Serialize` does **not** call `Super::Serialize`, so
    // unlike the vertex/triangle attributes below it writes no name.
    for (what, size) in [("UV", 2usize), ("normal", 3)] {
        let n = native_count(r, what)?;
        for _ in 0..n {
            read_dynamic_mesh_overlay(r, size, 4)?;
        }
    }
    // Polygroups are per-triangle int32s, weights per-vertex floats; both are a
    // name and a single value array.
    stage!("polygroup/weight layers");
    // A vertex/triangle attribute writes its name (via `Super::Serialize`) and
    // then **its own** `bUseCompression` flag before the value array — the
    // overlays above take that flag as a parameter and write nothing.
    for what in ["polygroup", "weight"] {
        let n = native_count(r, what)?;
        for _ in 0..n {
            r.fstring()?;
            r.u32()?; // bUseCompression
            read_dynamic_vector(r, 4)?;
        }
    }
    stage!("colour layer");
    let colours = r.i32()?;
    if colours > 0 {
        read_dynamic_mesh_overlay(r, 4, 4)?;
    }
    stage!("material id");
    if r.u32()? != 0 {
        r.fstring()?;
        r.u32()?; // bUseCompression
        read_dynamic_vector(r, 4)?;
    }
    stage!("skin weights");
    let skins = native_count(r, "skin weight attributes")?;
    for _ in 0..skins {
        r.fstring()?; // key, as a name-through-string
        if r.u32()? != 0 {
            bail!("unmodeled dynamic-mesh skin weight attribute @ {}", r.o);
        }
    }
    stage!("bones");
    if r.u32()? != 0 {
        bail!("unmodeled dynamic-mesh bone attributes @ {}", r.o);
    }
    Ok(())
}

/// `FDynamicMesh3::Serialize` (DynamicMesh3_Serialization.cpp:237). CE cooks
/// every dynamic mesh with `bCompactData` and `bUseCompression` set, which is
/// the `CompactData` variant: unique vertex data, unique triangle data, then
/// the attribute set. The compacted variants write no ref counts or edge data
/// at all — those are rebuilt on load.
pub(super) fn read_dynamic_mesh(r: &mut Reader) -> Result<()> {
    let t = tail_why();
    r.u32()?; // bPreserveDataLayout
    let compact = r.u32()? != 0;
    r.u32()?; // bUseCompression
    if !compact {
        bail!("unmodeled non-compacted FDynamicMesh3 variant @ {}", r.o - 12);
    }
    if t {
        eprintln!("    dynamic mesh: vertices @ {}", r.o);
    }
    read_dynamic_vector(r, 24)?; // Vertices: FVector3d
    read_optional_dynamic_vector(r, 12)?; // VertexNormals: FVector3f
    read_optional_dynamic_vector(r, 12)?; // VertexColors: FVector3f
    read_optional_dynamic_vector(r, 8)?; // VertexUVs: FVector2f
    if t {
        eprintln!("    dynamic mesh: triangles @ {}", r.o);
    }
    read_dynamic_vector(r, 12)?; // Triangles: FIndex3i
    read_optional_dynamic_vector(r, 4)?; // TriangleGroups
    r.i32()?; // GroupIDCounter
    if t {
        eprintln!("    dynamic mesh: attributes @ {}", r.o);
    }
    if r.u32()? != 0 {
        read_dynamic_mesh_attribute_set(r)?;
    }
    Ok(())
}

/// `URigHierarchy::Load` (RigHierarchy.cpp:251). Like `URigVM` this class never
/// calls `Super::Serialize` on the load path, so the export has no property
/// block: it opens straight at the element count.
///
/// `FRigElementKey::Load` (RigHierarchyDefines.cpp:73) writes the element
/// **type as an `FName`** and then the element's own name — two `FName`s, 16
/// bytes — so the per-element reader dispatches on a resolved string.
pub(super) fn read_rig_hierarchy(r: &mut Reader) -> Result<()> {
    let t = tail_why();
    let count = native_count(r, "rig elements")?;
    let mut types = Vec::with_capacity(crate::io::limits::prealloc(count));
    for _ in 0..count {
        let ty = r.name()?;
        r.name()?; // the element's own name
        types.push(ty);
    }
    if t {
        let mut tally: BTreeMap<&str, usize> = BTreeMap::new();
        for ty in &types {
            *tally.entry(ty.as_str()).or_default() += 1;
        }
        eprintln!("  rig hierarchy: {count} elements, keys end @ {}", r.o);
        for (k, v) in tally {
            eprintln!("    {v:5}  {k}");
        }
    }
    // Every element is then loaded twice: once for its own data, once for the
    // links between elements. CE's one hierarchy holds only bones and curves,
    // so the control/null/physics/reference/connector/socket arms are left
    // unmodeled rather than written blind.
    const BONE: &str = "ERigElementType::Bone";
    const CURVE: &str = "ERigElementType::Curve";
    for ty in &types {
        // `FRigBaseElement::Load(StaticData)` re-reads the key.
        r.take(16)?;
        match ty.as_str() {
            // `FRigTransformElement::Load` writes
            // `FRigCurrentAndInitialTransform` — four `FRigComputedTransform`s
            // (current/initial x local/global), each an 80-byte LWC `FTransform`
            // plus a four-byte dirty flag — and `FRigBoneElement::Load` adds the
            // bone type, again **as an `FName`**.
            BONE => {
                r.take(4 * (80 + 4))?;
                r.name()?; // ERigBoneType, by name
            }
            // `FRigCurveElement::Load`: a four-byte `bIsValueSet` and the value.
            CURVE => {
                r.take(8)?;
            }
            _ => bail!("unmodeled rig element type {ty} @ {}", r.o),
        }
    }
    if t {
        eprintln!("  rig hierarchy: inter-element data @ {}", r.o);
    }
    for ty in &types {
        // Only `FRigSingleParentElement::Load` writes anything in this phase:
        // its parent's key. Curves have no parent element at all.
        if ty == BONE {
            r.take(16)?;
        }
    }
    // `PreviousNameMap`, `PreviousParentMap` and the element metadata map are
    // reached by a bare `Ar <<`, so each is `TMap`'s own operator — a plain
    // count and that many pairs — not `FMapProperty`'s delta form. All three
    // are empty in CE.
    for what in ["PreviousNameMap", "PreviousParentMap", "ElementMetadata"] {
        let n = native_count(r, what)?;
        if n != 0 {
            bail!("unmodeled non-empty rig hierarchy {what} ({n}) @ {}", r.o);
        }
    }
    Ok(())
}

/// Every class whose own `Serialize` appends something after the property
/// block and the `UObject` trailer.
///
/// Exposed so a tool can ask "does this class contribute a tail of its own, or
/// is its tail entirely inherited?" — which is what says whether a subclass
/// needs a model of its own or can reuse a base class's.
/// [`super::tail_models::tail_owners`] reads it to build the family keys the
/// model dispatch matches on.
pub const CLASSES_WITH_OWN_TAIL: &[&str] = &[
    "Actor",
    "ActorComponent",
    "AkAudioEvent",
    "AkAuxBus",
    "AkInitBank",
    "AkRtpc",
    "AkStateValue",
    "AkSwitchValue",
    "AnimSequence",
    "AnimationAsset",
    "AnimInstance",
    "BaseMediaSource",
    "BlueprintGeneratedClass",
    "BodySetup",
    "Class",
    "ComputeGraph",
    "ControlRigBlueprintGeneratedClass",
    "DNAAsset",
    "DataTable",
    "DynamicMesh",
    "Enum",
    "Font",
    "FontFace",
    "Function",
    "GeometryCollection",
    "HierarchicalInstancedStaticMeshComponent",
    "InstancedFoliageActor",
    "InstancedStaticMeshComponent",
    "LandscapeComponent",
    "LandscapeHeightfieldCollisionComponent",
    "Level",
    "LevelInstance",
    "Material",
    "MaterialInstance",
    "MaterialInterface",
    "Model",
    "ModelComponent",
    "MorphTarget",
    "NiagaraDataInterfaceTexture",
    "NiagaraScript",
    "NiagaraSpriteRendererProperties",
    "NiagaraSystem",
    "PCGLandscapeCache",
    "PCGMetadata",
    "PhysicsAsset",
    "RecastNavMesh",
    "RigVMMemoryStorageGeneratorClass",
    "SceneComponent",
    "ScriptStruct",
    "SkeletalMesh",
    "Skeleton",
    "SkyAtmosphereComponent",
    "SoundCue",
    "SoundNode",
    "SoundNodeWavePlayer",
    "SoundWave",
    "StaticMesh",
    "StaticMeshComponent",
    "StringTable",
    "Struct",
    "Texture",
    "Texture2D",
    "Texture2DArray",
    "TextureCube",
    "UserDefinedStruct",
    "VectorFieldStatic",
    "VolumeTexture",
    "World",
    "WorldPartition",
    "WorldPartitionRuntimeCellData",
];

#[cfg(test)]
mod tests {
    use super::*;

    /// A PCG boolean is a byte inside `Values` and a 32-bit int as the
    /// default; the variable-length types have no fixed size; an unknown id
    /// names no type.
    #[test]
    fn pcg_metadata_types_size_their_values_as_the_engine_writes_them() {
        let boolean = PcgMetadataType::from_id(10).unwrap();
        assert_eq!(boolean.value_size(), Some(4));
        assert_eq!(boolean.array_element_size(), Some(1));
        assert_eq!(PcgMetadataType::from_id(8).unwrap().value_size(), Some(80));
        for id in [9, 13, 14] {
            assert_eq!(PcgMetadataType::from_id(id).unwrap().value_size(), None);
        }
        assert_eq!(PcgMetadataType::from_id(15), None);
        assert_eq!(PcgMetadataType::from_id(-1), None);
    }

    /// A level-instance archetype has no actor GUID after its properties;
    /// an instance has one.
    #[test]
    fn only_a_level_instance_that_is_not_a_template_carries_a_guid() {
        assert!(super::super::tail_models::is_template_flags(0x20));
        assert!(super::super::tail_models::is_template_flags(0x10));
        assert!(!super::super::tail_models::is_template_flags(0x1));
    }

    /// An uncompressed dynamic vector of 513 elements is 513 elements: the
    /// last block is partial, not padded to a whole one.
    #[test]
    fn an_uncompressed_dynamic_vector_ends_after_its_count() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&513u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&vec![0u8; 513 * 4]);
        bytes.push(0xAB);
        let names: Vec<String> = Vec::new();
        let mut r = Reader::new(&bytes, &names);
        read_dynamic_vector(&mut r, 4).unwrap();
        assert_eq!(r.o, bytes.len() - 1);
    }

    #[test]
    fn a_legacy_fixed_arity_execute_op_is_refused_rather_than_misread() {
        let op = |own: u8| {
            let mut bytes = 1i32.to_le_bytes().to_vec();
            bytes.push(101); // Execute
            bytes.push(own);
            bytes.extend_from_slice(&0u16.to_le_bytes()); // FunctionIndex
            bytes.extend_from_slice(&0u16.to_le_bytes()); // ArgumentCount
            bytes.extend_from_slice(&[0; 4]); // predicates
            bytes.extend_from_slice(&0i32.to_le_bytes()); // no entries
            bytes.extend_from_slice(&0i32.to_le_bytes()); // no branch infos
            bytes.extend_from_slice(&0i32.to_le_bytes()); // empty PublicContextPathName
            bytes
        };
        let modern = op(101);
        let mut r = Reader::new(&modern, &[]);
        read_rigvm_bytecode(&mut r).unwrap();
        assert_eq!(r.o, modern.len());
        let legacy = op(3);
        assert!(read_rigvm_bytecode(&mut Reader::new(&legacy, &[])).is_err());
    }

    #[test]
    fn a_ref_count_vector_with_every_count_used_has_no_free_index_list() {
        // Not compact, not compressed, two of two counts used, then the
        // two-element ref-count vector and nothing else.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&2i32.to_le_bytes());
        bytes.extend_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&[1, 0, 1, 0]);
        let mut r = Reader::new(&bytes, &[]);
        read_ref_count_vector(&mut r).unwrap();
        assert_eq!(r.o, bytes.len());
    }

    #[test]
    fn compressed_chunk_sizes_that_overflow_their_sum_are_refused() {
        // v1 header: the bare tag, then a chunk size of 1 and a total of 2, so
        // two chunk infos follow, each claiming u64::MAX / 2 + 1 bytes.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&0x9E2A_83C1u64.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        for _ in 0..2 {
            bytes.extend_from_slice(&(u64::MAX / 2 + 1).to_le_bytes());
            bytes.extend_from_slice(&1u64.to_le_bytes());
        }
        let mut r = Reader::new(&bytes, &[]);
        let error = read_compressed_buffer(&mut r).unwrap_err();
        assert!(format!("{error:#}").contains("overflows"), "{error:#}");
    }
}
