//! Body setup, inline bulk payloads and tails with no schema.

use super::*;

/// A payload referenced through the package's bulk-data map and inlined here.
///
/// `UVectorFieldStatic`'s volume source is the only user in this corpus, but the
/// shape — an index, and the bytes when the map points at this very offset — is
/// the one every inline bulk payload has.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FByteBulkData::Serialize` (BulkData.cpp).
pub struct InlineBulkPayload {
    pub bulk_index: i32,
    pub payload: Option<Vec<u8>>,
}

impl InlineBulkPayload {
    pub(super) fn read(r: &mut Reader, ctx: TailContext, what: &str) -> Result<Self> {
        let bulk_index = r.i32()?;
        let (offset, size) = bulk_entry(ctx.bulk_data, bulk_index, what)?;
        let payload = (offset as usize == ctx.origin + r.o)
            .then(|| r.take(size.max(0) as usize).map(<[u8]>::to_vec))
            .transpose()?;
        Ok(InlineBulkPayload {
            bulk_index,
            payload,
        })
    }

    pub(super) fn write(&self, ar: &mut impl Ar) -> Result<()> {
        ar.i32(&mut self.bulk_index.to_owned())?;
        if let Some(p) = &self.payload {
            let n = p.len();
            ar.put_bytes(p, n)?;
        }
        Ok(())
    }
}

/// A tail that is demonstrably an unversioned property block whose *schema* is
/// unidentified — `UAnimInstance`'s CDO tail, 136 exports.
///
/// What is established, by measurement rather than inference:
///
///  * It is one property block, not `[i32][block]` as the leading `04 00 00 00`
///    suggests. Those four bytes are two header fragments — `(skip N, 0 values)`
///    then a wholly empty one — the same leading-empty quirk i343's writer puts
///    on every `/Game/Tags` wrapper. The header parses in all 136 cases, and the
///    smallest is unambiguous: a 22-byte export whose whole tail is
///    `05 00 00 00 7f 01`, an *empty* block over a 127-slot schema.
///  * The values are 84, 48, 0 … bytes depending on the class, and the block's
///    present indices begin at that leading skip.
///
/// What it is **not**: an `FBoneContainer`, which is what `UAnimInstance::
/// Serialize` writes (AnimInstance.cpp) — searched every offset against
/// `operator<<` (BoneContainer.h:487) and `TBitArray::Serialize`, no parse ends
/// on the last byte. Nor a block of any of the 4,217 schemas the `.usmap` and
/// the recovered generated classes know, searched *with* a resolver so a nested
/// user-defined struct could not be what refused it.
///
/// So the header is typed and regenerated and the value region is retained,
/// which is exactly [`UnreflectedBlock`](super::super::export::UnreflectedBlock)'s
/// bargain: model everything determinable, and do not invent the rest. Naming
/// the schema needs the shipping executable — this is where stock UE 5.5.4 and
/// the measured corpus stop agreeing, and the corpus wins.
#[derive(Debug, Clone, PartialEq)]
pub struct UnknownSchemaTail {
    /// The literal fragment run. Not the interpreted `Header`, because
    /// i343's writer splits fragments in a way `FUnversionedHeaderBuilder`
    /// would not and the canonical re-derivation loses it.
    pub fragments: Vec<super::super::block::HeaderFragment>,
    /// Raw zero-mask words. Their width follows from `fragments`; their
    /// *meaning* needs the schema, which is the one thing missing.
    pub zero_mask: Vec<u8>,
    /// The value region, in file order.
    pub values: Vec<u8>,
}

impl UnknownSchemaTail {
    /// The schema indices this header says carry a value, derived from the
    /// fragment run — knowable without the schema, and the useful half.
    pub fn present(&self) -> Vec<usize> {
        let mut out = Vec::new();
        let mut at = 0usize;
        for f in &self.fragments {
            at += f.skip as usize;
            for _ in 0..f.value_num {
                out.push(at);
                at += 1;
            }
        }
        out
    }

    pub fn read(tail: &[u8]) -> Result<Self> {
        let (fragments, zero_mask, used) = super::super::block::parse_header_fragments(tail)?;
        Ok(UnknownSchemaTail {
            fragments,
            zero_mask,
            values: tail[used..].to_vec(),
        })
    }

    pub fn write(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.fragments.len() * 2 + self.values.len());
        for f in &self.fragments {
            out.extend_from_slice(&f.pack().to_le_bytes());
        }
        out.extend_from_slice(&self.zero_mask);
        out.extend_from_slice(&self.values);
        out
    }
}

/// One entry of an `FFormatContainer`: a format name and the payload cooked for
/// it.
///
/// `payload` is Chaos's serialized physics geometry. It stays a byte string in
/// this layer for the same reason a texture mip does — it is a separate
/// serializer's output, and decoding it is its own work item rather than
/// something the tail model can do on the way past. What the model does supply
/// is the addressing: which format, which bulk-data index.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `FFormatContainer` (BodySetup.h).
pub struct CookedFormat {
    pub format: FName,
    pub bulk_index: i32,
    pub payload: Vec<u8>,
}

/// `UBodySetup::Serialize`: the setup GUID, then — when cooked — the per-format
/// cooked physics data.
///
/// 17,754 exports and 1,051 MiB, the second-largest tail population in the
/// corpus.
#[derive(Debug, Clone, PartialEq)]
/// Mirrors `UBodySetup::Serialize` (BodySetup.cpp:826).
pub struct BodySetupTail {
    pub guid: Guid,
    pub cooked: bool,
    /// Written only when cooked, so `None` and `Some(false)` are different
    /// files, not the same one described two ways.
    pub has_cooked_data: Option<bool>,
    pub formats: Vec<CookedFormat>,
}

impl BodySetupTail {
    pub fn read(r: &mut Reader, ctx: TailContext) -> Result<Self> {
        let guid = {
            let mut g = Guid::default();
            g.serialize(r)?;
            g
        };
        let cooked = r.u32()? != 0;
        if !cooked {
            return Ok(BodySetupTail {
                guid,
                cooked,
                has_cooked_data: None,
                formats: Vec::new(),
            });
        }
        let has_cooked_data = Some(r.u32()? != 0);
        let n = {
            let n = r.i32()?;
            super::super::limits::bounded(n, MAX_NATIVE_COUNT, "CookedFormatData", r.o - 4)?
        };
        let mut formats = Vec::with_capacity(n.min(16));
        for _ in 0..n {
            let format = r.fname()?;
            let bulk_index = r.i32()?;
            let (offset, size) = bulk_entry(ctx.bulk_data, bulk_index, "body setup")?;
            if offset as usize != ctx.origin + r.o {
                bail!(
                    "body setup payload at {offset} is not inline at {}",
                    ctx.origin + r.o
                );
            }
            formats.push(CookedFormat {
                format,
                bulk_index,
                payload: r.take(size.max(0) as usize)?.to_vec(),
            });
        }
        Ok(BodySetupTail {
            guid,
            cooked,
            has_cooked_data,
            formats,
        })
    }

    pub fn write(&self, ar: &mut impl Ar) -> Result<()> {
        self.guid.clone().serialize(ar)?;
        ar.u32(&mut u32::from(self.cooked))?;
        match (self.has_cooked_data, self.cooked) {
            (Some(v), true) => ar.u32(&mut u32::from(v))?,
            (None, false) if self.formats.is_empty() => return Ok(()),
            (None, false) => bail!("uncooked body setup carries cooked formats"),
            _ => bail!("cooked-data flag disagrees with the cooked flag"),
        }
        ar.i32(&mut (self.formats.len() as i32))?;
        for f in &self.formats {
            ar.fname(&mut f.format.clone())?;
            ar.i32(&mut f.bulk_index.to_owned())?;
            let n = f.payload.len();
            ar.put_bytes(&f.payload, n)?;
        }
        Ok(())
    }
}
