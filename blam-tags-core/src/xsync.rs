//! Parser for the `tgxc` pageable-resource xsync state.
//!
//! The xsync state is a small metadata blob inline in the tag that
//! describes where to find the resource's real payload in the
//! `cache_N` partition file. Layout for Halo 4 (v3):
//!
//! ```text
//! tgxc chunk payload:
//! ├── XSyncStateHeader (44 bytes for v3, BE)
//! │   unknown1, unknown2 (8 bytes — v3-only prefix)
//! │   cache_location_offset, cache_location_size,
//! │   optional_location_offset, optional_location_size,
//! │   control_alignment_bits, control_data_size,
//! │   control_fixup_count, interop_usage_count,
//! │   root_address (4 bytes: packed tier + offset)
//! └── chunked body (xsrc / inrc / inus / ctrl / data / page / opti)
//! ```
//!
//! For just resolving the primary-data byte range in `cache_N`, we
//! only need the cache_location offset / size from the header. The
//! chunked body materializes the control data with its fixups applied
//! ([`crate::xsync::XSyncState::apply_control_fixups`]), which
//! `blam_tags::monolithic::read_struct_into` then walks into a tag's blocks. The version-0
//! header (without the 8-byte prefix) is also defined here for
//! completeness, even though our corpus is exclusively v3.

use crate::error::TagReadError;
use crate::io::limits::MAX_CHUNK_NESTING;
use crate::io::limits::Depth;
use crate::io::Endian;
use crate::io::slice;

/// 8-byte fixup record from the `ctrl` chunk: patches a 4-byte
/// address in the control data so that what was a stub becomes a
/// valid offset (into the control data or primary/optional buffer).
///
/// On disk: `block_offset` (BE u32) followed by `address` (BE u32).
/// The high 3 bits of `address` carry the tier hint
/// ([`FixupAddress::tier`]); the low 29 bits are the byte offset
/// within that tier.
#[derive(Debug, Clone, Copy)]
pub struct ControlFixup {
    /// Byte offset within the control_data where the address word
    /// gets written.
    pub block_offset: u32,
    /// Packed `(tier << 29) | offset` value to write at that offset.
    pub address: FixupAddress,
}

/// A fixed-up address inside the resource control data. The top 3
/// bits select the buffer tier ([`FixupTier`]), the low 29 bits are
/// the offset within that tier. Mirrors TagTool's `CacheAddress`
/// (`TypeShift = 29`).
#[derive(Debug, Clone, Copy)]
pub struct FixupAddress(pub u32);

impl FixupAddress {
    /// Which tier this address points into. See [`FixupTier`].
    pub fn tier(self) -> FixupTier {
        match self.0 >> 29 {
            0 => FixupTier::Memory,
            1 => FixupTier::Control,
            2 => FixupTier::Primary,
            3 => FixupTier::Secondary,
            4 => FixupTier::Tertiary,
            _ => FixupTier::Unknown,
        }
    }

    /// Byte offset within the tier's buffer (low 29 bits).
    pub fn offset(self) -> u32 {
        self.0 & 0x1FFFFFFF
    }

    /// `true` for the null sentinel `(Memory, offset=0)` written when
    /// the resource emitter wants a stub.
    pub fn is_null(self) -> bool {
        self.0 == 0
    }
}

/// Which buffer a fixed-up address points into. Matches TagTool's
/// `CacheAddressType` enum order; the top 3 bits of the packed
/// address word select among these.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixupTier {
    /// `0` — runtime memory pointer. On serialized data this is the
    /// null sentinel (offset always `0`).
    Memory,
    /// `1` — offset within the control_data itself.
    Control,
    /// `2` — offset within the primary (always-resident) buffer.
    Primary,
    /// `3` — offset within the secondary (high-res / optional)
    /// buffer.
    Secondary,
    /// `4` — Gen4 tertiary buffer. Not observed in Halo 4 X360 but
    /// preserved for forward compatibility.
    Tertiary,
    /// Any other tier value — leave room for unobserved encodings.
    Unknown,
}

/// Fully parsed xsync state.
///
/// The chunked body is walked eagerly into [`Self::control_data`] +
/// [`Self::control_fixups`] + [`Self::interop_guids`] +
/// [`Self::pageable_fixups`] / [`Self::optional_fixups`]; the raw
/// [`Self::body`] is also kept for round-trip / debug purposes.
#[derive(Debug, Clone)]
pub struct XSyncState {
    pub header: XSyncStateHeader,
    /// Version flag — 3 for Halo 4 monolithic caches, 0 for the
    /// older shape. Drives header layout selection.
    pub version: u32,
    /// Bytes following the header — the chunked sub-section. Held
    /// verbatim for round-trip; parsed fields below come from it.
    pub body: Vec<u8>,
    /// Content of the body's `data` chunk — the in-memory dump of
    /// the resource's defining struct. Apply
    /// [`Self::control_fixups`] before walking. Empty when the
    /// resource has no control data (e.g. paged-only bitmaps).
    pub control_data: Vec<u8>,
    /// Address-fixup records from the `ctrl` chunk. Applied to
    /// `control_data` in [`Self::apply_control_fixups`].
    pub control_fixups: Vec<ControlFixup>,
    /// Address-fixup records from the `page` chunk — applied when
    /// resolving primary-buffer references at higher layers.
    pub pageable_fixups: Vec<ControlFixup>,
    /// Address-fixup records from the `opti` chunk — applied when
    /// resolving secondary-buffer references at higher layers.
    pub optional_fixups: Vec<ControlFixup>,
    /// 16-byte interop GUIDs from the `inus` chunk — one per
    /// runtime interop pointer the resource references. Order
    /// matches the appearance order of `tag_interop` fields in the
    /// resource's defining struct.
    pub interop_guids: Vec<[u8; 16]>,
}

/// 36 (v0) or 44 (v3) byte header at the start of every `tgxc`
/// payload. Layout = 9 × BE u32.
///
/// **The two regions.** BCS labels these four words as two `(offset, size)`
/// pairs (`cache_location_*` and `optional_location_*`), and each pair is one
/// region: its own offset with its own size.
///
/// - The **primary** (always-resident, e.g. a bitmap's mip chain) buffer starts
///   at `cache_location_offset` — `0` in observed corpora — and is
///   `cache_location_size` bytes long.
/// - The **secondary** (high-res, e.g. a bitmap's base level) buffer starts at
///   `optional_location_offset` and is `optional_location_size` bytes long.
///   Both are `0` on a resource that has no second region, which is every
///   geometry resource and every bitmap with no mips.
///
/// The cache_block's physical layout is
/// `[primary][alignment padding][secondary]`.
///
/// This was read the other way round until 2026-08-24 — each offset paired with
/// the other name's size. On a resource with only one region the two readings
/// agree, which is why it survived: it is exactly the mipless bitmaps and the
/// geometry that were being checked. A mipped bitmap read that way lands both
/// slices in the wrong region and every level of it comes out scrambled.
#[derive(Debug, Clone, Copy)]
pub struct XSyncStateHeader {
    /// Byte offset of the **primary** (always-resident) buffer inside the
    /// tag's cache block. Observed value is `0`. Pair with
    /// [`Self::cache_location_size`] — each named pair is one region, its own
    /// offset with its own size.
    pub cache_location_offset: u32,
    /// Byte length of the **primary** (always-resident) buffer. For a bitmap
    /// with mips this is the smaller levels; for geometry it is everything.
    pub cache_location_size: u32,
    /// Byte offset of the **secondary** (high-res) buffer inside the same
    /// cache block, which follows the primary one after alignment padding.
    /// `0` when there is no secondary buffer.
    pub optional_location_offset: u32,
    /// Byte length of the **secondary** (high-res) buffer — a bitmap's base
    /// level. `0` when there's no high-res streaming buffer for this resource.
    pub optional_location_size: u32,
    /// Alignment hint for control data — opaque, preserved for
    /// round-trip.
    pub control_alignment_bits: i32,
    /// Length of the inline `data`-chunk control data following in
    /// the chunked body.
    pub control_data_size: i32,
    /// Number of `ctrl`-chunk pointer-fixup records.
    pub control_fixup_count: i32,
    /// Number of `inus`-chunk 16-byte interop GUIDs.
    pub interop_usage_count: i32,
    /// Packed root address (type + offset). Used by the full
    /// control-data deserializer; opaque for primary-data extraction.
    pub root_address: u32,
}

impl XSyncState {
    /// Parse the xsync state from a `tgxc` chunk's content bytes.
    /// `version` is the `tgxc` chunk-header version field (0 or 3).
    pub fn parse(payload: &[u8], version: u32) -> Result<Self, TagReadError> {
        match version {
            3 => Self::parse_v3(payload),
            // v0 has the same header minus the 8-byte unknown prefix.
            // Our X360 corpus is exclusively v3, but we accept v0
            // defensively in case a different build uses it.
            0 => Self::parse_v0(payload),
            // Any other version has a header nobody has seen; reading it as
            // v0 would take its fields from guessed offsets.
            _ => Err(TagReadError::BadChunkVersion { chunk: "tgxc", version }),
        }
    }

    fn parse_v3(payload: &[u8]) -> Result<Self, TagReadError> {
        let (head, body) = payload.split_at_checked(44).ok_or(TagReadError::ChunkSizeMismatch {
            chunk: "tgxc v3 header",
            started_at: 0,
            ended_at: payload.len() as u64,
            expected_end: 44,
        })?;
        // Skip the 8-byte v3-only unknown prefix.
        let header = read_header_at(head.get(8..).unwrap_or_default())?;
        let body = body.to_vec();
        let parsed = parse_body(&body, &header)?;
        Ok(Self {
            header,
            version: 3,
            body,
            control_data: parsed.control_data,
            control_fixups: parsed.control_fixups,
            pageable_fixups: parsed.pageable_fixups,
            optional_fixups: parsed.optional_fixups,
            interop_guids: parsed.interop_guids,
        })
    }

    fn parse_v0(payload: &[u8]) -> Result<Self, TagReadError> {
        let (head, body) = payload.split_at_checked(36).ok_or(TagReadError::ChunkSizeMismatch {
            chunk: "tgxc v0 header",
            started_at: 0,
            ended_at: payload.len() as u64,
            expected_end: 36,
        })?;
        let header = read_header_at(head)?;
        let body = body.to_vec();
        let parsed = parse_body(&body, &header)?;
        Ok(Self {
            header,
            version: 0,
            body,
            control_data: parsed.control_data,
            control_fixups: parsed.control_fixups,
            pageable_fixups: parsed.pageable_fixups,
            optional_fixups: parsed.optional_fixups,
            interop_guids: parsed.interop_guids,
        })
    }

    /// Return a fixed-up copy of the control data — the `data`
    /// chunk's bytes with every `control_fixups[i]` patched in.
    ///
    /// After this, addresses inside the control data are valid as
    /// [`FixupAddress`]es: each was originally a stub (zero), and is
    /// now `(tier << 29) | offset`. Callers should pair the result
    /// with `header.root_address` and the cache-block primary /
    /// secondary buffers when walking the resource struct.
    pub fn apply_control_fixups(&self) -> Vec<u8> {
        let mut out = self.control_data.clone();
        for fixup in &self.control_fixups {
            let Ok(range) = slice::range(fixup.block_offset as usize, 4, out.len()) else {
                continue;
            };
            // Engine bytes are big-endian on Xenos.
            if let Some(word) = out.get_mut(range) {
                word.copy_from_slice(&fixup.address.0.to_be_bytes());
            }
        }
        out
    }
}

#[derive(Default)]
struct ParsedBody {
    control_data: Vec<u8>,
    control_fixups: Vec<ControlFixup>,
    pageable_fixups: Vec<ControlFixup>,
    optional_fixups: Vec<ControlFixup>,
    interop_guids: Vec<[u8; 16]>,
}

/// Walk the chunked body and pluck out the few chunks we care about.
/// Mirrors TagTool's `TagResourceXSyncState.ReadChunks` — container
/// chunks (`xsrc`, `inrc`) recurse; leaves populate the output.
/// Unknown chunks are skipped silently to leave room for future
/// platforms.
fn parse_body(body: &[u8], header: &XSyncStateHeader) -> Result<ParsedBody, TagReadError> {
    let mut out = ParsedBody::default();
    walk_body(body, header, &mut out, Depth::new(MAX_CHUNK_NESTING))?;
    Ok(out)
}

/// `depth` is how much deeper this walk may descend into containers. A nested
/// `xsrc` costs 12 bytes, so a `tgxc` of a little over a megabyte can be made of
/// nothing but container headers, and the recursion runs as deep as they are
/// stacked. That is a stack overflow, which aborts: `catch_unwind` around a
/// decode does not catch it, and a worker thread's 2 MiB stack gives out long
/// before a megabyte of payload does. The limit is the one the neighbouring
/// monolithic readers already use for the same shape of file.
fn walk_body(
    body: &[u8],
    header: &XSyncStateHeader,
    out: &mut ParsedBody,
    depth: Depth,
) -> Result<(), TagReadError> {
    let mut cursor = 0usize;
    // A 12-byte chunk header (signature, version, size) that does not fit
    // ends the walk: what is left is padding.
    while let (Ok(sig), Ok(size)) = (slice::bytes_at::<4>(body, cursor), slice::u32_at(body, cursor + 8, Endian::Be)) {
        let size = size as usize;
        // A chunk claiming more than is left holds what is left.
        let content = body.get(cursor + 12..).unwrap_or_default();
        let content = content.get(..size).unwrap_or(content);
        let content_end = cursor + 12 + content.len();

        match &sig {
            // Container chunks — walk their inner content recursively.
            b"xsrc" | b"inrc" => walk_body(content, header, out, depth.enter("xsync container chunk")?)?,

            b"inus" => {
                let n = header.interop_usage_count.max(0) as usize;
                out.interop_guids.extend(content.as_chunks::<16>().0.iter().take(n).copied());
            }

            b"ctrl" => {
                let n = header.control_fixup_count.max(0) as usize;
                out.control_fixups = read_fixups(content, n);
            }

            b"data" => {
                let n = header.control_data_size.max(0) as usize;
                out.control_data = content.get(..n).unwrap_or(content).to_vec();
            }

            b"page" => {
                out.pageable_fixups = read_fixups(content, content.len() / 8);
            }

            b"opti" => {
                out.optional_fixups = read_fixups(content, content.len() / 8);
            }

            _ => {} // Unknown chunk type — skip.
        }

        cursor = content_end;
    }
    Ok(())
}

/// Up to `count` fixups, as many as `bytes` holds. The count comes from the
/// header and can claim billions; walking the bytes rather than the count
/// stops where the data does.
fn read_fixups(bytes: &[u8], count: usize) -> Vec<ControlFixup> {
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .take(count)
        .map(|&[o0, o1, o2, o3, a0, a1, a2, a3]| ControlFixup {
            block_offset: u32::from_be_bytes([o0, o1, o2, o3]),
            address: FixupAddress(u32::from_be_bytes([a0, a1, a2, a3])),
        })
        .collect()
}

fn read_header_at(bytes: &[u8]) -> Result<XSyncStateHeader, TagReadError> {
    let word = |at: usize| {
        slice::u32_at(bytes, at, Endian::Be).map_err(|_| TagReadError::ChunkSizeMismatch {
            chunk: "tgxc header body",
            started_at: 0,
            ended_at: bytes.len() as u64,
            expected_end: 36,
        })
    };
    Ok(XSyncStateHeader {
        cache_location_offset: word(0)?,
        cache_location_size: word(4)?,
        optional_location_offset: word(8)?,
        optional_location_size: word(12)?,
        control_alignment_bits: word(16)? as i32,
        control_data_size: word(20)? as i32,
        control_fixup_count: word(24)? as i32,
        interop_usage_count: word(28)? as i32,
        root_address: word(32)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A header claiming more fixups than the bytes hold reads what is there
    /// and stops, instead of counting up to the claim.
    #[test]
    fn a_fixup_count_past_the_bytes_reads_only_what_is_there() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&1u32.to_be_bytes());
        bytes.extend_from_slice(&2u32.to_be_bytes());
        bytes.extend_from_slice(&[0xAB; 5]); // a partial record
        let fixups = read_fixups(&bytes, usize::MAX);
        assert_eq!(fixups.len(), 1);
        assert_eq!(fixups[0].block_offset, 1);
        assert_eq!(read_fixups(&bytes, 0).len(), 0);
    }

    fn chunk(signature: [u8; 4], content: &[u8]) -> Vec<u8> {
        let mut out = signature.to_vec();
        out.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(&(content.len() as u32).to_be_bytes());
        out.extend_from_slice(content);
        out
    }

    fn fixup(block_offset: u32, address: u32) -> Vec<u8> {
        [block_offset.to_be_bytes(), address.to_be_bytes()].concat()
    }

    /// A v3 payload: the 8-byte prefix, the header, then an `xsrc` holding
    /// every leaf chunk the walk reads.
    fn v3_payload() -> Vec<u8> {
        let header: [u32; 9] = [0, 100, 128, 50, 0, 8, 2, 1, 0x2000_0004];
        let mut payload = vec![0u8; 8];
        for word in header {
            payload.extend_from_slice(&word.to_be_bytes());
        }
        let control_fixups = [fixup(0, 0x2000_0010), fixup(6, 0x4000_0020)].concat();
        let mut data = vec![0xEEu8; 8];
        data.extend_from_slice(&[0x11; 4]); // past control_data_size
        let inner = [
            chunk(*b"ctrl", &control_fixups),
            chunk(*b"data", &data),
            chunk(*b"inus", &[0x5A; 16]),
            chunk(*b"page", &fixup(12, 0x4000_0000)),
            chunk(*b"opti", &[fixup(16, 0x6000_0000), fixup(20, 0x6000_0008)].concat()),
            chunk(*b"zzzz", &[1, 2, 3]),
        ]
        .concat();
        payload.extend_from_slice(&chunk(*b"xsrc", &inner));
        payload
    }

    /// Each header pair is one region, its own offset with its own size: a
    /// payload with distinct primary and secondary regions keeps them apart.
    #[test]
    fn a_v3_payload_reads_its_regions_and_every_leaf_chunk() {
        let state = XSyncState::parse(&v3_payload(), 3).unwrap();
        let header = state.header;
        assert_eq!((header.cache_location_offset, header.cache_location_size), (0, 100));
        assert_eq!((header.optional_location_offset, header.optional_location_size), (128, 50));
        assert_eq!(header.control_data_size, 8);
        assert_eq!(header.root_address, 0x2000_0004);
        assert_eq!(state.version, 3);
        assert_eq!(state.control_data, vec![0xEE; 8], "data is cut at control_data_size");
        assert_eq!(state.control_fixups.len(), 2);
        assert_eq!(state.interop_guids, vec![[0x5A; 16]]);
        assert_eq!(state.pageable_fixups.len(), 1);
        assert_eq!(state.pageable_fixups[0].address.tier(), FixupTier::Primary);
        assert_eq!(state.optional_fixups.len(), 2);
        assert_eq!(state.optional_fixups[1].address.tier(), FixupTier::Secondary);
        assert_eq!(state.optional_fixups[1].address.offset(), 8);
    }

    /// A fixup lands big-endian at its offset; one whose word would run past
    /// the control data is dropped rather than written out of bounds.
    #[test]
    fn control_fixups_patch_in_range_words_and_skip_the_rest() {
        let state = XSyncState::parse(&v3_payload(), 3).unwrap();
        let patched = state.apply_control_fixups();
        assert_eq!(patched.len(), 8);
        assert_eq!(&patched[..4], &0x2000_0010u32.to_be_bytes());
        assert_eq!(&patched[4..], &[0xEE; 4], "the fixup at 6 runs past the data");
        assert_eq!(FixupAddress(0x2000_0010).tier(), FixupTier::Control);
        assert_eq!(FixupAddress(0x2000_0010).offset(), 0x10);
    }

    /// Cut inside its header, a payload is short; cut anywhere in its body,
    /// the walk reads the chunks that are whole and stops, as it does at
    /// trailing padding. Neither panics, and nor does patching what was read.
    #[test]
    fn a_payload_cut_at_any_length_is_short_or_reads_what_is_whole() {
        let payload = v3_payload();
        for length in 0..payload.len() {
            let cut = &payload[..length];
            match XSyncState::parse(cut, 3) {
                Ok(state) => {
                    assert!(length >= 44, "cut at {length} parsed");
                    let _ = state.apply_control_fixups();
                }
                Err(error) => {
                    assert!(length < 44, "cut at {length}: {error:?}");
                    assert!(matches!(error, TagReadError::ChunkSizeMismatch { .. }), "{error:?}");
                }
            }
            // The same bytes as a v0 payload: a 36-byte header instead.
            assert_eq!(XSyncState::parse(cut, 0).is_ok(), length >= 36, "v0 cut at {length}");
        }
    }

    /// Only the two versions with a known header parse.
    #[test]
    fn an_unknown_tgxc_version_is_refused_rather_than_read_as_v0() {
        // A v0 header with every count and size zero, and no body.
        let payload = vec![0u8; 36];
        assert!(XSyncState::parse(&payload, 0).is_ok());
        assert!(matches!(
            XSyncState::parse(&payload, 2),
            Err(TagReadError::BadChunkVersion { chunk: "tgxc", version: 2 })
        ));
    }

    /// A `tgxc` body of one hundred thousand `xsrc` headers, twelve bytes apiece:
    /// each names the rest as its content, so the walk descends once per header.
    /// That is a stack overflow, and a stack overflow aborts — the `catch_unwind`
    /// a caller wraps a decode in does not see it, and a worker thread's stack
    /// gives out at a few thousand levels. A payload of 1.2 MB should be refused,
    /// the same way the monolithic cache refuses nested `mtag`s.
    #[test]
    fn containers_nested_past_any_real_resource_are_refused() {
        const DEPTH: usize = 100_000;
        let mut body = Vec::with_capacity(DEPTH * 12);
        for level in 0..DEPTH {
            body.extend_from_slice(b"xsrc");
            body.extend_from_slice(&0u32.to_be_bytes()); // chunk version
            let inner = ((DEPTH - level - 1) * 12) as u32;
            body.extend_from_slice(&inner.to_be_bytes());
        }

        let mut payload = vec![0u8; 8]; // the v3-only prefix
        payload.extend_from_slice(&[0u8; 36]); // header: every count and size zero
        payload.extend_from_slice(&body);

        let outcome = XSyncState::parse(&payload, 3);

        assert!(
            matches!(outcome, Err(TagReadError::NestingTooDeep { .. })),
            "nested containers were walked to a depth of {DEPTH}: {outcome:?}"
        );
    }

    /// The same shape at a depth any real resource uses still parses, and still
    /// finds the leaf inside the nesting — so the guard cannot become a refusal of
    /// the files it is meant to protect.
    #[test]
    fn containers_nested_as_deep_as_they_ever_are_still_parse() {
        let mut leaf = Vec::new();
        leaf.extend_from_slice(b"data");
        leaf.extend_from_slice(&0u32.to_be_bytes());
        leaf.extend_from_slice(&3u32.to_be_bytes());
        leaf.extend_from_slice(&[7u8; 3]);

        // Six levels, each naming everything inside it: real `tgxc` bodies nest a
        // couple deep, and 6 is well under MAX_CHUNK_NESTING.
        let mut nested = leaf.clone();
        for _ in 0..6 {
            let mut level = Vec::with_capacity(nested.len() + 12);
            level.extend_from_slice(b"xsrc");
            level.extend_from_slice(&0u32.to_be_bytes());
            level.extend_from_slice(&(nested.len() as u32).to_be_bytes());
            level.extend_from_slice(&nested);
            nested = level;
        }

        let mut payload = vec![0u8; 8]; // the v3-only unknown prefix
        payload.extend_from_slice(&[0u8; 36]); // header body
        payload[28..32].copy_from_slice(&3i32.to_be_bytes()); // control_data_size
        payload.extend_from_slice(&nested);

        let parsed = XSyncState::parse(&payload, 3).expect("a shallow nest parses");

        assert_eq!(parsed.control_data, vec![7u8; 3]);
    }
}
