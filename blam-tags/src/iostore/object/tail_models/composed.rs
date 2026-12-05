//! Tails declared as a sequence of pieces rather than a bespoke type.

use super::*;

/// One element of a tail that is just a flat sequence of typed pieces.
///
/// Most of the long tail is this: 40-odd classes whose whole contribution is a
/// couple of scalars, a reflected struct, or a fixed-width array. Writing a
/// bespoke struct for each would be forty near-identical types, so the shape is
/// declared as data in [`COMPOSED_TAILS`] and decoded generically. Nothing is
/// retained — each piece becomes a value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TailPiece {
    /// `UActorComponent`'s UCS-modified-property list — 28 bytes per entry.
    UcsProperties,
    /// `USceneComponent`'s baked bounds, which exist only when the property
    /// block asks for them.
    SceneBounds,
    /// A four-byte present flag and, when set, an `FString`.
    OptStr,
    /// An `FGuid` that is written only when the export is not a template —
    /// `FLevelInstanceActorGuid::operator<<` gates on `!Actor->IsTemplate()`.
    GuidUnlessTemplate,
    /// A fixed run of bytes whose interior another serializer owns.
    Bytes(usize),
    /// An `FGuid`.
    Guid,
    I32,
    U32,
    U16,
    U8,
    Str,
    /// A reflected struct, read against the `.usmap`.
    Struct(&'static str),
    /// A `TArray<FPackageIndex>` — object references.
    ObjectArray,
    /// `UEnum::Names`: an `FName` and the `int64` value it maps to.
    EnumNameArray,
    /// `UPhysicsAsset::CollisionDisableTable`: two body indices and a flag.
    CollisionDisableArray,
    /// A `TArray<FVector2f>`.
    Vector2fArray,
    /// A `TArray` of `FString`s.
    StrArray,
    /// A `TArray` of `FString` pairs.
    StrPairArray,
    /// A four-byte present flag and, when set, an `int32`.
    OptI32,
    /// A `TMap<uint16, uint16>`: the count, then each key and value.
    U16PairMap,
    /// An `FName`.
    Name,
}

/// A decoded [`TailPiece`].
#[derive(Debug, Clone)]
pub enum TailValue {
    UcsProperties(Vec<UcsModifiedProperty>),
    SceneBounds(Option<Option<[u8; 56]>>),
    OptStr(Option<FStr>),
    Bytes(Vec<u8>),
    Guid(Guid),
    /// A piece the export's flags say is not written at all.
    Absent,
    I32(i32),
    U32(u32),
    U16(u16),
    U8(u8),
    Str(FStr),
    Struct(PropertyBlock),
    ObjectArray(Vec<i32>),
    EnumNameArray(Vec<(FName, i64)>),
    CollisionDisableArray(Vec<(i32, i32, u32)>),
    Vector2fArray(Vec<Vector2f>),
    StrArray(Vec<FStr>),
    StrPairArray(Vec<(FStr, FStr)>),
    OptI32(Option<i32>),
    U16PairMap(Vec<(u16, u16)>),
    Name(FName),
}

/// Families whose whole tail is a flat piece sequence, keyed the same way
/// [`tail_owners`] reports them.
///
/// A key naming several classes is the inheritance chain, base last, so the
/// pieces are listed base-first to match the order they are written in.
pub const COMPOSED_TAILS: &[(&str, &[TailPiece])] = &[
    // 52 classes, 19,506 exports: every component that is not a *scene*
    // component and adds nothing of its own.
    ("ActorComponent", &[TailPiece::UcsProperties]),
    (
        "SkyAtmosphereComponent+SceneComponent+ActorComponent",
        &[
            TailPiece::UcsProperties,
            TailPiece::SceneBounds,
            TailPiece::Guid,
        ],
    ),
    // `AActor`'s three pieces, then `ALevelInstance::Serialize`'s
    // `LevelInstanceActorGuid` — which `operator<<` writes only for a
    // non-template (LevelInstanceActorGuid.cpp). The corpus has exactly one
    // archetype of a `APackedLevelActor` subclass, and reading its GUID anyway
    // ran four bytes off the end.
    (
        "LevelInstance+Actor",
        &[
            TailPiece::OptStr,
            TailPiece::Guid,
            TailPiece::Guid,
            TailPiece::GuidUnlessTemplate,
        ],
    ),
    // `UWorld`: the persistent level, then two object arrays.
    (
        "World",
        &[
            TailPiece::I32,
            TailPiece::ObjectArray,
            TailPiece::ObjectArray,
        ],
    ),
    ("NiagaraDataInterfaceTexture", &[TailPiece::U32]),
    // `UFont::CharRemap` (Font.cpp:46-50).
    ("Font", &[TailPiece::U16PairMap]),
    // `UBaseMediaSource::PlayerName` (BaseMediaSource.cpp:65-95).
    ("BaseMediaSource", &[TailPiece::Name]),
    // `UTexture` alone writes its strip flags.
    ("Texture", &[TailPiece::Bytes(2)]),
    ("AnimationAsset", &[TailPiece::Guid]),
    (
        "AkRtpc",
        &[TailPiece::Struct("WwiseGameParameterCookedData")],
    ),
    (
        "AkStateValue",
        &[TailPiece::Struct("WwiseGroupValueCookedData")],
    ),
    (
        "AkSwitchValue",
        &[TailPiece::Struct("WwiseGroupValueCookedData")],
    ),
    (
        "AkInitBank",
        &[TailPiece::Struct("WwiseInitBankCookedData")],
    ),
    (
        "AkAuxBus",
        &[
            TailPiece::Struct("WwiseLocalizedAuxBusCookedData"),
            TailPiece::I32,
        ],
    ),
    // `UEnum`: an `FName` and an `int64` per entry, then `CppForm`.
    ("Enum", &[TailPiece::EnumNameArray, TailPiece::U8]),
    ("FontFace", &[TailPiece::U32, TailPiece::U32]),
    (
        "NiagaraSpriteRendererProperties",
        &[TailPiece::Vector2fArray],
    ),
    ("PhysicsAsset", &[TailPiece::CollisionDisableArray]),
    ("WorldPartition", &[TailPiece::OptI32]),
    ("SoundNode", &[TailPiece::Bytes(2)]),
    ("SoundCue", &[TailPiece::Bytes(2)]),
    (
        "SoundNodeWavePlayer+SoundNode",
        &[TailPiece::Bytes(2), TailPiece::I32],
    ),
];

/// Read a piece sequence.
pub(super) fn read_pieces(
    r: &mut Reader,
    pieces: &[TailPiece],
    block: &PropertyBlock,
    ctx: TailContext,
) -> Result<Vec<TailValue>> {
    let mut out = Vec::with_capacity(pieces.len());
    for p in pieces {
        out.push(match *p {
            TailPiece::UcsProperties => {
                let n = bounded_count(r.i32()?, "UCSModifiedProperties", r.o - 4)?;
                TailValue::UcsProperties(read_vec(r, "UCSModifiedProperties", n)?)
            }
            TailPiece::SceneBounds => {
                TailValue::SceneBounds(if scene_component_writes_bounds(block) {
                    Some(if r.u32()? != 0 {
                        Some(r.take(56)?.try_into().expect("56 bytes"))
                    } else {
                        None
                    })
                } else {
                    None
                })
            }
            TailPiece::OptStr => {
                TailValue::OptStr((r.u32()? != 0).then(|| r.fstring()).transpose()?)
            }
            TailPiece::Bytes(n) => TailValue::Bytes(r.take(n)?.to_vec()),
            TailPiece::Guid => TailValue::Guid({
                let mut g = Guid::default();
                g.serialize(r)?;
                g
            }),
            TailPiece::GuidUnlessTemplate => {
                if ctx.is_template() {
                    TailValue::Absent
                } else {
                    let mut g = Guid::default();
                    g.serialize(r)?;
                    TailValue::Guid(g)
                }
            }
            TailPiece::I32 => TailValue::I32(r.i32()?),
            TailPiece::U32 => TailValue::U32(r.u32()?),
            TailPiece::U16 => TailValue::U16(r.u16()?),
            TailPiece::U8 => TailValue::U8(r.u8()?),
            TailPiece::Str => TailValue::Str(r.fstring()?),
            TailPiece::Struct(name) => TailValue::Struct(read_struct(r, name, ctx.usmap, super::super::limits::TOP)?),
            TailPiece::ObjectArray => TailValue::ObjectArray(read_i32_array(r, "object array")?),
            TailPiece::EnumNameArray => {
                let n = bounded_count(r.i32()?, "Enum Names", r.o - 4)?;
                let mut v = Vec::with_capacity(crate::io::limits::prealloc(n));
                for _ in 0..n {
                    v.push((r.fname()?, r.u64()? as i64));
                }
                TailValue::EnumNameArray(v)
            }
            TailPiece::CollisionDisableArray => {
                let n = bounded_count(r.i32()?, "CollisionDisableTable", r.o - 4)?;
                let mut v = Vec::with_capacity(crate::io::limits::prealloc(n));
                for _ in 0..n {
                    v.push((r.i32()?, r.i32()?, r.u32()?));
                }
                TailValue::CollisionDisableArray(v)
            }
            TailPiece::Vector2fArray => {
                let n = bounded_count(r.i32()?, "BoundingGeometry", r.o - 4)?;
                TailValue::Vector2fArray(read_vec(r, "BoundingGeometry", n)?)
            }
            TailPiece::StrArray => {
                let n = {
                    let n = r.i32()?;
                    super::super::limits::bounded(n, MAX_NATIVE_COUNT, "tail string array", r.o - 4)?
                };
                TailValue::StrArray((0..n).map(|_| r.fstring()).collect::<Result<_>>()?)
            }
            TailPiece::OptI32 => TailValue::OptI32((r.u32()? != 0).then(|| r.i32()).transpose()?),
            TailPiece::U16PairMap => {
                let n = bounded_count(r.i32()?, "uint16 map", r.o - 4)?;
                let mut v = Vec::with_capacity(crate::io::limits::prealloc(n));
                for _ in 0..n {
                    v.push((r.u16()?, r.u16()?));
                }
                TailValue::U16PairMap(v)
            }
            TailPiece::Name => TailValue::Name(r.fname()?),
            TailPiece::StrPairArray => {
                let n = {
                    let n = r.i32()?;
                    super::super::limits::bounded(n, MAX_NATIVE_COUNT, "tail string pairs", r.o - 4)?
                };
                let mut v = Vec::with_capacity(n.min(1024));
                for _ in 0..n {
                    v.push((r.fstring()?, r.fstring()?));
                }
                TailValue::StrPairArray(v)
            }
        });
    }
    Ok(out)
}

/// Write a piece sequence back. Errors rather than guessing if a value does not
/// match the piece it was decoded from.
pub(super) fn write_pieces(
    ar: &mut impl Ar,
    values: &[TailValue],
    pieces: &[TailPiece],
    block: &PropertyBlock,
    ctx: TailContext,
) -> Result<()> {
    if values.len() != pieces.len() {
        bail!("{} values for {} tail pieces", values.len(), pieces.len());
    }
    for (v, p) in values.iter().zip(pieces) {
        match (v, *p) {
            (TailValue::UcsProperties(u), TailPiece::UcsProperties) => write_vec(ar, u)?,
            (TailValue::Guid(g), TailPiece::GuidUnlessTemplate) if !ctx.is_template() => {
                g.clone().serialize(ar)?
            }
            (TailValue::Absent, TailPiece::GuidUnlessTemplate) if ctx.is_template() => {}
            (TailValue::SceneBounds(b), TailPiece::SceneBounds) => {
                match (b, scene_component_writes_bounds(block)) {
                    (Some(b), true) => match b {
                        Some(bounds) => {
                            ar.u32(&mut 1)?;
                            ar.raw(&mut bounds.to_vec(), 56)?;
                        }
                        None => ar.u32(&mut 0)?,
                    },
                    (None, false) => {}
                    _ => bail!("scene component bounds disagree with the property block"),
                }
            }
            (TailValue::OptStr(s), TailPiece::OptStr) => match s {
                Some(s) => {
                    ar.u32(&mut 1)?;
                    ar.fstring(&mut s.clone())?;
                }
                None => ar.u32(&mut 0)?,
            },
            (TailValue::Bytes(b), TailPiece::Bytes(n)) => {
                if b.len() != n {
                    bail!("{} bytes for a {n}-byte piece", b.len());
                }
                ar.put_bytes(b, n)?;
            }
            (TailValue::Guid(g), TailPiece::Guid) => g.clone().serialize(ar)?,
            (TailValue::I32(x), TailPiece::I32) => ar.i32(&mut x.to_owned())?,
            (TailValue::U32(x), TailPiece::U32) => ar.u32(&mut x.to_owned())?,
            (TailValue::U16(x), TailPiece::U16) => ar.u16(&mut x.to_owned())?,
            (TailValue::U8(x), TailPiece::U8) => ar.u8(&mut x.to_owned())?,
            (TailValue::Str(s), TailPiece::Str) => ar.fstring(&mut s.clone())?,
            (TailValue::Struct(b), TailPiece::Struct(name)) => {
                let flat = flattened_schema(name, ctx.usmap)?;
                write_block(ar, b, &flat, ctx.usmap)?;
            }
            (TailValue::ObjectArray(v), TailPiece::ObjectArray) => write_i32_array(ar, v)?,
            (TailValue::EnumNameArray(v), TailPiece::EnumNameArray) => {
                ar.i32(&mut (v.len() as i32))?;
                for (n, value) in v {
                    ar.fname(&mut n.clone())?;
                    ar.u64(&mut (*value as u64))?;
                }
            }
            (TailValue::CollisionDisableArray(v), TailPiece::CollisionDisableArray) => {
                ar.i32(&mut (v.len() as i32))?;
                for (a1, b1, c1) in v {
                    ar.i32(&mut a1.to_owned())?;
                    ar.i32(&mut b1.to_owned())?;
                    ar.u32(&mut c1.to_owned())?;
                }
            }
            (TailValue::Vector2fArray(v), TailPiece::Vector2fArray) => write_vec(ar, v)?,
            (TailValue::StrArray(v), TailPiece::StrArray) => {
                ar.i32(&mut (v.len() as i32))?;
                for s in v {
                    ar.fstring(&mut s.clone())?;
                }
            }
            (TailValue::StrPairArray(v), TailPiece::StrPairArray) => {
                ar.i32(&mut (v.len() as i32))?;
                for (a, b) in v {
                    ar.fstring(&mut a.clone())?;
                    ar.fstring(&mut b.clone())?;
                }
            }
            (TailValue::OptI32(x), TailPiece::OptI32) => match x {
                Some(v) => {
                    ar.u32(&mut 1)?;
                    ar.i32(&mut v.to_owned())?;
                }
                None => ar.u32(&mut 0)?,
            },
            (TailValue::U16PairMap(v), TailPiece::U16PairMap) => {
                ar.i32(&mut i32::try_from(v.len())?)?;
                for (key, value) in v {
                    ar.u16(&mut key.to_owned())?;
                    ar.u16(&mut value.to_owned())?;
                }
            }
            (TailValue::Name(name), TailPiece::Name) => ar.fname(&mut name.clone())?,
            (v, p) => bail!("tail value {v:?} does not match piece {p:?}"),
        }
    }
    Ok(())
}
