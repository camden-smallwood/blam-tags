//! Wwise-RIFF-Vorbis → standard Ogg Vorbis reconstruction.
//!
//! A faithful port of hcs's `ww2ogg` (the parts Halo 4 needs). Wwise stores
//! Vorbis with the three Ogg headers stripped/rebuilt and the codebooks
//! replaced by 10-bit indices into an external library; audio packets have
//! their Vorbis framing bits removed ("mod packets"). This module rebuilds a
//! spec-compliant Ogg bitstream in memory from a `.wem`'s parsed fields, with
//! cumulative granule positions (ww2ogg writes zero) and the declared length
//! on the last page, and can keep the rebuilt packets for a packet-level
//! decoder (see [`super::wem`]).
//!
//! The H4 code path specifically (verified against `ww2ogg`/`vgmstream`):
//! external codebooks, stripped setup header, 2-byte packet headers with no
//! granule, and modified Vorbis packets. Other Wwise variants (inline
//! codebooks, full setup, header triads, 6/8-byte headers) are intentionally
//! not ported — they don't occur in these files.

use crate::io::slice::{bytes, u16_at, u32_at};
use crate::io::Endian::Le;

/// External codebook library bundled into the binary (aoTuV 6.03 table, the
/// standard for modern Wwise). Selected by 10-bit id from each `.wem`'s setup.
static PACKED_CODEBOOKS: &[u8] = include_bytes!("packed_codebooks_aoTuV_603.bin");

// --- LSB-first bit reader over a byte slice -------------------------------
struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_pos: u32, // bits already consumed from data[byte_pos]
    total_bits: u64,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_pos: 0,
            total_bits: 0,
        }
    }

    fn get_bit(&mut self) -> Result<u32, String> {
        let byte = *self
            .data
            .get(self.byte_pos)
            .ok_or("Wwise Vorbis: out of bits")?;
        let bit = (byte >> self.bit_pos) & 1;
        self.bit_pos += 1;
        if self.bit_pos == 8 {
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
        self.total_bits += 1;
        Ok(bit as u32)
    }

    /// Read `n` bits LSB-first into a u32 (n <= 32).
    fn read(&mut self, n: u32) -> Result<u32, String> {
        let mut v = 0u32;
        for i in 0..n {
            v |= self.get_bit()? << i;
        }
        Ok(v)
    }

    fn total_bits_read(&self) -> u64 {
        self.total_bits
    }
}

// --- LSB-first bit writer with Ogg page framing ---------------------------
const OGG_HEADER_BYTES: usize = 27;
const OGG_MAX_SEGMENTS: usize = 255;
const OGG_SEGMENT_SIZE: usize = 255;
/// The granule position of a page on which no packet ends (-1).
const NO_PACKET_ENDS: u64 = u64::MAX;

struct OggWriter {
    out: Vec<u8>,
    bit_buffer: u8,
    bits_stored: u32,
    payload: Vec<u8>,
    first: bool,
    continued: bool,
    /// The granule position (frames decoded through the end of the packet)
    /// written on the page that ends the next packet.
    granule: u64,
    seqno: u32,
    /// When set, a copy of every packet as it is framed, in stream order:
    /// the bytes a packet-level Vorbis decoder reads.
    packets: Option<Vec<Vec<u8>>>,
}

impl OggWriter {
    fn new() -> Self {
        Self {
            out: Vec::new(),
            bit_buffer: 0,
            bits_stored: 0,
            payload: Vec::new(),
            first: true,
            continued: false,
            granule: 0,
            seqno: 0,
            packets: None,
        }
    }

    /// Write `n` low bits of `v`, LSB-first — as many at a time as fit in the
    /// byte being filled, rather than one bit per call.
    fn write(&mut self, mut v: u32, mut n: u32) {
        while n > 0 {
            let take = (8 - self.bits_stored).min(n);
            let bits = (v & ((1u32 << take) - 1)) as u8;
            self.bit_buffer |= bits << self.bits_stored;
            self.bits_stored += take;
            v >>= take; // `take` is at most 8
            n -= take;
            if self.bits_stored == 8 {
                self.flush_bits();
            }
        }
    }

    /// Write whole bytes, LSB-first like [`Self::write`]. A packet's payload
    /// is almost all of a stream's bytes; when the writer is on a byte
    /// boundary they are copied as they are.
    fn write_bytes(&mut self, bytes: &[u8]) {
        if self.bits_stored == 0 {
            self.payload.extend_from_slice(bytes);
            return;
        }
        // Off a byte boundary (mod-packet mode stays there for the whole
        // stream): each byte's low bits finish the byte being filled and its
        // high bits start the next. `bits_stored` is 1..=7 here, so neither
        // shift overflows.
        let shift = self.bits_stored;
        self.payload.reserve(bytes.len());
        for &byte in bytes {
            self.payload.push(self.bit_buffer | (byte << shift));
            self.bit_buffer = byte >> (8 - shift);
        }
    }

    fn flush_bits(&mut self) {
        if self.bits_stored != 0 {
            self.payload.push(self.bit_buffer);
            self.bits_stored = 0;
            self.bit_buffer = 0;
        }
    }

    fn set_granule(&mut self, g: u64) {
        self.granule = g;
    }

    /// Write the pending payload (one packet) as Ogg pages. A page holds at
    /// most 255 lacing values of 255 bytes, so a packet of 65,025 bytes or more
    /// is split: each full page carries no packet end (granule -1) and marks
    /// the next page as continuing it, as libogg does.
    fn flush_page(&mut self, next_continued: bool, last: bool) {
        self.flush_bits();
        if self.payload.is_empty() {
            return;
        }
        let payload = std::mem::take(&mut self.payload);
        if let Some(packets) = self.packets.as_mut() {
            packets.push(payload.clone());
        }
        const FULL_PAGE: usize = OGG_MAX_SEGMENTS * OGG_SEGMENT_SIZE;
        let mut rest = &payload[..];
        while rest.len() >= FULL_PAGE {
            let (page, tail) = rest.split_at(FULL_PAGE);
            // Every lacing value is 255, so the packet runs on.
            let lacing = [OGG_SEGMENT_SIZE as u8; OGG_MAX_SEGMENTS];
            self.write_page(page, &lacing, NO_PACKET_ENDS, false);
            self.continued = true;
            rest = tail;
        }
        // The packet's last piece always ends in a lacing value under 255
        // (a lone 0 when the split left nothing).
        let mut lacing = vec![OGG_SEGMENT_SIZE as u8; rest.len() / OGG_SEGMENT_SIZE];
        lacing.push((rest.len() % OGG_SEGMENT_SIZE) as u8);
        self.write_page(rest, &lacing, self.granule, last);
        self.continued = next_continued;
        self.payload = payload;
        self.payload.clear();
    }

    /// Append one Ogg page with the given body, lacing table and granule.
    fn write_page(&mut self, body: &[u8], lacing: &[u8], granule: u64, last: bool) {
        // Built in place at the end of the stream, so no page is allocated
        // and copied on its own.
        let start = self.out.len();
        let page = &mut self.out;
        page.reserve(OGG_HEADER_BYTES + lacing.len() + body.len());
        page.extend_from_slice(b"OggS");
        page.push(0); // stream_structure_version
        let mut header_type = 0u8;
        if self.continued {
            header_type |= 1;
        }
        if self.first {
            header_type |= 2;
        }
        if last {
            header_type |= 4;
        }
        page.push(header_type);
        page.extend_from_slice(&granule.to_le_bytes()); // granule position, 64-bit
        page.extend_from_slice(&1u32.to_le_bytes()); // serial number
        page.extend_from_slice(&self.seqno.to_le_bytes()); // page sequence
        page.extend_from_slice(&0u32.to_le_bytes()); // checksum placeholder
        // `lacing` never exceeds 255 entries: full pages have exactly 255 and
        // the last piece is under 65,025 bytes.
        page.push(lacing.len() as u8);
        page.extend_from_slice(lacing);
        page.extend_from_slice(body);

        let crc = ogg_checksum(page.get(start..).unwrap_or_default());
        if let Some(field) = page.get_mut(start + 22..start + 26) {
            field.copy_from_slice(&crc.to_le_bytes());
        }

        self.seqno += 1;
        self.first = false;
    }
}

/// Ogg page CRC (poly 0x04c11db7, MSB-first, no reflection, init 0).
#[allow(clippy::indexing_slicing, reason = "a u8 index into a 256-entry table")]
fn ogg_checksum(data: &[u8]) -> u32 {
    let mut reg: u32 = 0;
    for &b in data {
        let idx = ((reg >> 24) as u8) ^ b;
        reg = (reg << 8) ^ OGG_CRC_TABLE[usize::from(idx)];
    }
    reg
}

static OGG_CRC_TABLE: [u32; 256] = build_crc_table();

#[allow(clippy::indexing_slicing, reason = "a const fn filling a 256-entry table with i below 256")]
const fn build_crc_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut r = (i as u32) << 24;
        let mut j = 0;
        while j < 8 {
            r = if r & 0x8000_0000 != 0 {
                (r << 1) ^ 0x04c1_1db7
            } else {
                r << 1
            };
            j += 1;
        }
        table[i] = r;
        i += 1;
    }
    table
}

// --- vorbis helpers (from Tremor) -----------------------------------------
fn ilog(mut v: u32) -> u32 {
    let mut ret = 0;
    while v != 0 {
        ret += 1;
        v >>= 1;
    }
    ret
}

/// The number of lookup values a type-1 codebook stores: the largest `v` with
/// `v^dimensions <= entries`. A codebook with no entries or no dimensions has
/// none to find (the search would divide by zero or never end), so it is an
/// error rather than a panic.
fn book_maptype1_quantvals(entries: u32, dimensions: u32) -> Result<u32, String> {
    if entries == 0 || dimensions == 0 {
        return Err(format!(
            "Wwise Vorbis: lookup-1 codebook with {entries} entries and {dimensions} dimensions"
        ));
    }
    let bits = ilog(entries);
    let mut vals = entries >> ((bits - 1) * (dimensions - 1) / dimensions);
    loop {
        let mut acc: u64 = 1;
        let mut acc1: u64 = 1;
        for _ in 0..dimensions {
            acc *= vals as u64;
            acc1 *= (vals + 1) as u64;
        }
        if acc <= entries as u64 && acc1 > entries as u64 {
            return Ok(vals);
        } else if acc > entries as u64 {
            vals -= 1;
        } else {
            vals += 1;
        }
    }
}

// --- external codebook library --------------------------------------------
struct CodebookLibrary {
    data: &'static [u8],
    offsets: Vec<u32>,
}

impl CodebookLibrary {
    /// The bundled library, its offset table parsed once per process rather
    /// than on every `.wem` decode.
    fn shared() -> &'static Self {
        static LIBRARY: std::sync::OnceLock<CodebookLibrary> = std::sync::OnceLock::new();
        LIBRARY.get_or_init(Self::load)
    }

    fn load() -> Self {
        // The library is bundled with the crate, so a malformed one is a build
        // fault rather than bad input; it still reads as an empty library
        // (every codebook missing) instead of indexing past its end.
        let bytes = PACKED_CODEBOOKS;
        let offset_offset = bytes
            .len()
            .checked_sub(4)
            .and_then(|at| u32_at(bytes, at, Le).ok())
            .map_or(bytes.len(), |offset| offset as usize);
        let Some((data, table)) = bytes.split_at_checked(offset_offset) else {
            return Self { data: &[], offsets: Vec::new() };
        };
        let offsets = table.as_chunks::<4>().0.iter().map(|word| u32::from_le_bytes(*word)).collect();
        Self { data, offsets }
    }

    /// Bytes of codebook `i` (valid for i in [0, count-1)).
    fn codebook(&self, i: usize) -> Option<&[u8]> {
        let a = *self.offsets.get(i)? as usize;
        let b = *self.offsets.get(i + 1)? as usize;
        self.data.get(a..b)
    }

    /// Rebuild external codebook `id` into the output Ogg setup stream.
    fn rebuild(&self, id: usize, os: &mut OggWriter) -> Result<(), String> {
        let cb = self
            .codebook(id)
            .ok_or_else(|| format!("Wwise Vorbis: invalid codebook id {id}"))?;
        let cb_size = cb.len();
        let mut bis = BitReader::new(cb);
        rebuild_codebook(&mut bis, cb_size, os)
    }
}

/// Rebuild one codebook from the packed (4-bit dim / 14-bit entries) form into
/// the standard Vorbis codebook bitstream. Mirrors `codebook_library::rebuild`.
fn rebuild_codebook(bis: &mut BitReader, cb_size: usize, os: &mut OggWriter) -> Result<(), String> {
    let dimensions = bis.read(4)?;
    let entries = bis.read(14)?;

    os.write(0x564342, 24); // "BCV" identifier
    os.write(dimensions, 16);
    os.write(entries, 24);

    let ordered = bis.read(1)?;
    os.write(ordered, 1);
    if ordered != 0 {
        let initial_length = bis.read(5)?;
        os.write(initial_length, 5);
        let mut current_entry = 0u32;
        while current_entry < entries {
            let bits = ilog(entries - current_entry);
            let number = bis.read(bits)?;
            os.write(number, bits);
            current_entry += number;
        }
        if current_entry > entries {
            return Err("Wwise Vorbis: codebook current_entry out of range".into());
        }
    } else {
        let codeword_length_length = bis.read(3)?;
        let sparse = bis.read(1)?;
        if codeword_length_length == 0 || codeword_length_length > 5 {
            return Err("Wwise Vorbis: nonsense codeword length".into());
        }
        os.write(sparse, 1);
        for _ in 0..entries {
            let present = if sparse != 0 {
                let p = bis.read(1)?;
                os.write(p, 1);
                p != 0
            } else {
                true
            };
            if present {
                let codeword_length = bis.read(codeword_length_length)?;
                os.write(codeword_length, 5);
            }
        }
    }

    let lookup_type = bis.read(1)?;
    os.write(lookup_type, 4);
    if lookup_type == 1 {
        let min = bis.read(32)?;
        let max = bis.read(32)?;
        let value_length = bis.read(4)?;
        let sequence_flag = bis.read(1)?;
        os.write(min, 32);
        os.write(max, 32);
        os.write(value_length, 4);
        os.write(sequence_flag, 1);

        let quantvals = book_maptype1_quantvals(entries, dimensions)?;
        for _ in 0..quantvals {
            let val = bis.read(value_length + 1)?;
            os.write(val, value_length + 1);
        }
    } else if lookup_type != 0 {
        return Err(format!("Wwise Vorbis: unexpected lookup type {lookup_type}"));
    }

    // exactly all bytes used (one extra 0 byte if the last byte was full)
    if cb_size != 0 && (bis.total_bits_read() / 8 + 1) as usize != cb_size {
        return Err(format!(
            "Wwise Vorbis: codebook size mismatch (expected {cb_size}, used {})",
            bis.total_bits_read() / 8 + 1
        ));
    }
    Ok(())
}

// --- Granule positions and the declared length -----------------------------

/// Frames a Vorbis decoder returns for one audio packet, by the Vorbis I
/// specification (section 4.3, audio packet decode: the data returned runs
/// from the center of the previous window to the center of this one):
/// `previous / 4 + current / 4`. The first packet only primes the overlap and
/// returns nothing. This is the count Ogg granule positions accumulate
/// (libvorbis `vorbis_synthesis_blockin`, revorb's `(lastbs + bs) / 4`).
///
/// A decoder may return its frames at different packet boundaries (Lewton
/// emits up to the start of a long-to-short overlap rather than the window
/// center), but cumulative counts agree wherever the windows meet at their
/// centers.
pub fn vorbis_packet_frames(previous_blocksize: Option<u32>, blocksize: u32) -> u64 {
    previous_blocksize.map_or(0, |previous| u64::from(previous / 4) + u64::from(blocksize / 4))
}

/// The granule position of every audio packet: the cumulative
/// [`vorbis_packet_frames`] through the end of that packet, in order.
pub fn granule_positions(blocksizes: &[u32]) -> Vec<u64> {
    let mut previous = None;
    let mut position = 0u64;
    blocksizes
        .iter()
        .map(|&blocksize| {
            position = position.saturating_add(vorbis_packet_frames(previous, blocksize));
            previous = Some(blocksize);
            position
        })
        .collect()
}

/// What a WEM's declared sample count means for its packets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameCount {
    /// The count ends inside the last packet's output: the stream's length.
    Valid(u64),
    /// No count was declared (zero).
    Missing,
    /// More frames are declared than the packets can produce. They are never
    /// padded with silence; the decoded frames stand.
    BeyondPackets { declared: u64, available: u64 },
    /// The count ends before the last packet begins, which would cut whole
    /// packets: suspicious, so it is reported, but it is still the length the
    /// game plays.
    BeforeLastPacket { declared: u64, last_packet_start: u64 },
}

impl FrameCount {
    /// The frames to keep, when the count gives a usable one.
    pub fn frames(self) -> Option<u64> {
        match self {
            FrameCount::Valid(frames) => Some(frames),
            FrameCount::BeforeLastPacket { declared, .. } => Some(declared),
            FrameCount::Missing | FrameCount::BeyondPackets { .. } => None,
        }
    }
}

/// Check a declared sample count against the codec's cumulative positions:
/// `last_packet_start` is the granule position before the last packet and
/// `codec_frames` the one after it. A valid count lies in
/// `(last_packet_start, codec_frames]`, the last packet trimmed and nothing
/// else; with a single packet (no output) any nonzero count is beyond it.
pub fn check_frame_count(declared: u64, last_packet_start: u64, codec_frames: u64) -> FrameCount {
    if declared == 0 {
        FrameCount::Missing
    } else if declared > codec_frames {
        FrameCount::BeyondPackets { declared, available: codec_frames }
    } else if declared <= last_packet_start {
        FrameCount::BeforeLastPacket { declared, last_packet_start }
    } else {
        FrameCount::Valid(declared)
    }
}

/// One audio packet of a Wwise stream, located and checked by
/// [`WwiseVorbis::scan_audio`].
struct AudioPacket<'a> {
    payload: &'a [u8],
    /// The packet's mode uses the long window.
    long: bool,
    /// The window after this one is long (meaningful for long packets; for a
    /// modified stream, whether the next packet is long, false at the end).
    next_long: bool,
}

/// A rebuilt Wwise Vorbis stream.
pub struct RebuiltVorbis {
    /// The standard Ogg Vorbis bytes, with cumulative granule positions.
    pub ogg: Vec<u8>,
    /// Every packet as framed (identification, comment, setup, then audio),
    /// when [`WwiseVorbis::rebuild`] was asked to keep them; empty otherwise.
    pub packets: Vec<Vec<u8>>,
    /// How many of [`Self::packets`] are headers (three).
    pub header_packets: usize,
    pub audio_packets: usize,
    /// The specification's cumulative frame count after the last packet.
    pub codec_frames: u64,
    /// The cumulative frame count before the last packet.
    pub last_packet_start: u64,
    /// What the declared count turned out to be.
    pub frame_count: FrameCount,
    /// The granule position written on the last page.
    pub final_granule: u64,
    /// The first audio packet is a long window whose next window is short.
    /// Lewton keeps only the overlap of such a first window, so its output
    /// would start `(long - short) / 4` frames late; libvorbis returns from
    /// the window center, as the specification says.
    pub first_window_long_to_short: bool,
}

/// The parsed Wwise-Vorbis fields needed to rebuild an Ogg (H4 path only).
pub struct WwiseVorbis<'a> {
    /// The `data` chunk body (setup + audio packets, offsets are relative here).
    pub data: &'a [u8],
    pub channels: u32,
    pub sample_rate: u32,
    pub avg_bytes_per_second: u32,
    pub setup_packet_offset: u32,
    pub first_audio_packet_offset: u32,
    pub blocksize_0_pow: u8,
    pub blocksize_1_pow: u8,
    pub mod_packets: bool,
}

impl WwiseVorbis<'_> {
    /// Rebuild a complete standard Ogg Vorbis stream in memory.
    ///
    /// No declared length is known here, so the last page's granule position
    /// is the codec's own count ([`RebuiltVorbis::codec_frames`]); use
    /// [`Self::to_ogg_with_frame_count`] with the WEM's sample count to have
    /// a standard decoder trim the end.
    pub fn to_ogg(&self) -> Result<Vec<u8>, String> {
        Ok(self.rebuild(0, false)?.ogg)
    }

    /// Rebuild a complete standard Ogg Vorbis stream whose last page states
    /// `declared_frames` (the `vorb` block's sample count, ww2ogg's
    /// `_sample_count`) when that count is valid for the packets, see
    /// [`check_frame_count`].
    pub fn to_ogg_with_frame_count(&self, declared_frames: u64) -> Result<Vec<u8>, String> {
        Ok(self.rebuild(declared_frames, false)?.ogg)
    }

    /// Rebuild the stream: the Ogg bytes with cumulative granule positions,
    /// and, when `keep_packets` is set, every rebuilt packet for a
    /// packet-level decoder.
    ///
    /// Every audio page carries the Vorbis I granule position of the packet
    /// it ends ([`granule_positions`]): ww2ogg's port wrote zero on all of
    /// them, and a reader that trims the last packet to "last page position
    /// minus the previous one" (Lewton 0.10.2 `inside_ogg.rs`) then kept
    /// nothing of it. Valhalla's WEM 828956482 lost its last 127 frames that
    /// way, and 20 more H4 WEMs 43 to 1,024 frames each
    /// (`docs/preview-audio-research/valhalla-decoder.md`,
    /// `h4-vorbis-matrix.md` in Baboon).
    pub fn rebuild(&self, declared_frames: u64, keep_packets: bool) -> Result<RebuiltVorbis, String> {
        let mut os = OggWriter::new();
        if keep_packets {
            os.packets = Some(Vec::new());
        }
        let mut mode_blockflag: Vec<bool> = Vec::new();
        let mut mode_bits = 0u32;

        self.write_headers(&mut os, &mut mode_blockflag, &mut mode_bits)?;
        let audio = self.scan_audio(&mode_blockflag, mode_bits)?;
        let blocksizes = self.packet_blocksizes(&audio)?;
        let positions = granule_positions(&blocksizes);
        let codec_frames = positions.last().copied().unwrap_or(0);
        // The output before the last packet: the position of the page before it.
        let last_packet_start = match positions.len() {
            0 | 1 => 0,
            n => positions.get(n - 2).copied().unwrap_or(0),
        };
        let frame_count = check_frame_count(declared_frames, last_packet_start, codec_frames);
        // Only a count that ends inside the last packet's output may stand on
        // the last page: positions never decrease, and a standard decoder
        // cannot lengthen a stream. Anything else keeps the codec's count and
        // is cut (or not) by the caller.
        let final_granule = match frame_count {
            FrameCount::Valid(frames) => frames,
            _ => codec_frames,
        };
        let first_window_long_to_short = audio.first().is_some_and(|first| first.long && !first.next_long);

        self.write_audio(&mut os, &audio, mode_bits, &positions, final_granule)?;
        os.flush_page(false, false);

        let packets = os.packets.take().unwrap_or_default();
        Ok(RebuiltVorbis {
            ogg: std::mem::take(&mut os.out),
            packets,
            header_packets: 3,
            audio_packets: audio.len(),
            codec_frames,
            last_packet_start,
            frame_count,
            final_granule,
            first_window_long_to_short,
        })
    }

    /// The window size of every audio packet, from its mode's block flag.
    fn packet_blocksizes(&self, audio: &[AudioPacket<'_>]) -> Result<Vec<u32>, String> {
        let size = |pow: u8| {
            1u32.checked_shl(u32::from(pow))
                .filter(|s| (64..=8192).contains(s))
                .ok_or_else(|| format!("Wwise Vorbis: blocksize exponent {pow} is out of range"))
        };
        let (short, long) = (size(self.blocksize_0_pow)?, size(self.blocksize_1_pow)?);
        if audio.is_empty() {
            return Ok(Vec::new());
        }
        if short > long {
            return Err(format!("Wwise Vorbis: short blocksize {short} exceeds long blocksize {long}"));
        }
        Ok(audio.iter().map(|p| if p.long { long } else { short }).collect())
    }

    /// Walk the audio packets once, validating their framing before any is
    /// rebuilt: every length must fit the `data` chunk, no packet may be
    /// empty and every mode number must name a mode the setup defined.
    fn scan_audio(&self, mode_blockflag: &[bool], mode_bits: u32) -> Result<Vec<AudioPacket<'_>>, String> {
        let end = self.data.len();
        let mut offset = usize::try_from(self.first_audio_packet_offset)
            .map_err(|_| "Wwise Vorbis: first audio packet offset does not fit in memory".to_owned())?;
        if offset > end {
            return Err(format!(
                "Wwise Vorbis: first audio packet offset {offset} lies beyond the {end}-byte data chunk"
            ));
        }
        let mode_mask = 1u32.checked_shl(mode_bits).map_or(u32::MAX, |m| m - 1);
        let mut packets: Vec<AudioPacket<'_>> = Vec::new();
        while offset < end {
            let (payload, size, next_offset) =
                self.packet_at(offset).map_err(|e| format!("{e} (packet at byte {offset} of {end})"))?;
            if size == 0 {
                return Err(format!("Wwise Vorbis: zero-length audio packet at byte {offset}"));
            }
            if mode_blockflag.is_empty() {
                return Err("Wwise Vorbis: mode_blockflag not loaded".into());
            }
            let mut bits = BitReader::new(payload);
            if !self.mod_packets && bits.read(1)? != 0 {
                return Err(format!("Wwise Vorbis: the audio packet at byte {offset} is marked as a header"));
            }
            let mode_number = bits.read(mode_bits)? & mode_mask;
            let long = Self::mode_flag(mode_blockflag, mode_number)?;
            // A standard long packet carries its own next-window flag; a
            // modified one gets it from the next packet when rebuilt.
            let mut next_long = false;
            if !self.mod_packets && long {
                let _previous = bits.read(1)?;
                next_long = bits.read(1)? != 0;
            }
            if self.mod_packets
                && let Some(previous) = packets.last_mut()
            {
                previous.next_long = long;
            }
            packets.push(AudioPacket { payload, long, next_long });
            offset = next_offset;
        }
        Ok(packets)
    }

    fn vorbis_head(os: &mut OggWriter, packet_type: u32) {
        os.write(packet_type, 8);
        for &c in b"vorbis" {
            os.write(c as u32, 8);
        }
    }

    fn write_headers(
        &self,
        os: &mut OggWriter,
        mode_blockflag: &mut Vec<bool>,
        mode_bits: &mut u32,
    ) -> Result<(), String> {
        // --- identification header ---
        Self::vorbis_head(os, 1);
        os.write(0, 32); // vorbis version
        os.write(self.channels, 8);
        os.write(self.sample_rate, 32);
        os.write(0, 32); // bitrate max
        os.write(self.avg_bytes_per_second.saturating_mul(8), 32); // bitrate nominal
        os.write(0, 32); // bitrate min
        os.write(self.blocksize_0_pow as u32, 4);
        os.write(self.blocksize_1_pow as u32, 4);
        os.write(1, 1); // framing
        os.flush_page(false, false);

        // --- comment header ---
        Self::vorbis_head(os, 3);
        let vendor = b"converted from Audiokinetic Wwise by blam-tags";
        os.write(vendor.len() as u32, 32);
        for &c in vendor {
            os.write(c as u32, 8);
        }
        os.write(0, 32); // user comment count (no loops handled)
        os.write(1, 1); // framing
        os.flush_page(false, false);

        // --- setup header (stripped, external codebooks) ---
        Self::vorbis_head(os, 5);
        let (setup, setup_size) = self.packet(self.setup_packet_offset)?;
        let mut ss = BitReader::new(setup);

        let codebook_count_less1 = ss.read(8)?;
        let codebook_count = codebook_count_less1 + 1;
        os.write(codebook_count_less1, 8);

        let cbl = CodebookLibrary::shared();
        for _ in 0..codebook_count {
            let codebook_id = ss.read(10)?;
            cbl.rebuild(codebook_id as usize, os)?;
        }

        // time-domain transforms (placeholder)
        os.write(0, 6); // time count - 1
        os.write(0, 16); // dummy time value

        // floors
        let floor_count_less1 = ss.read(6)?;
        let floor_count = floor_count_less1 + 1;
        os.write(floor_count_less1, 6);
        for _ in 0..floor_count {
            os.write(1, 16); // always floor type 1

            let floor1_partitions = ss.read(5)?;
            os.write(floor1_partitions, 5);

            let mut partition_class_list = Vec::with_capacity(floor1_partitions as usize);
            let mut maximum_class = 0u32;
            for _ in 0..floor1_partitions {
                let pc = ss.read(4)?;
                os.write(pc, 4);
                if pc > maximum_class {
                    maximum_class = pc;
                }
                partition_class_list.push(pc);
            }

            let mut class_dimensions = vec![0u32; (maximum_class + 1) as usize];
            for j in 0..=maximum_class {
                let dims_less1 = ss.read(3)?;
                os.write(dims_less1, 3);
                if let Some(slot) = class_dimensions.get_mut(j as usize) {
                    *slot = dims_less1 + 1;
                }

                let subclasses = ss.read(2)?;
                os.write(subclasses, 2);
                if subclasses != 0 {
                    let masterbook = ss.read(8)?;
                    os.write(masterbook, 8);
                    if masterbook >= codebook_count {
                        return Err("Wwise Vorbis: invalid floor1 masterbook".into());
                    }
                }
                for _ in 0..(1u32 << subclasses) {
                    let subclass_book_plus1 = ss.read(8)?;
                    os.write(subclass_book_plus1, 8);
                    let subclass_book = subclass_book_plus1 as i32 - 1;
                    if subclass_book >= 0 && subclass_book as u32 >= codebook_count {
                        return Err("Wwise Vorbis: invalid floor1 subclass book".into());
                    }
                }
            }

            let multiplier_less1 = ss.read(2)?;
            os.write(multiplier_less1, 2);
            let rangebits = ss.read(4)?;
            os.write(rangebits, 4);

            for &pc in &partition_class_list {
                for _ in 0..class_dimensions.get(pc as usize).copied().unwrap_or(0) {
                    let x = ss.read(rangebits)?;
                    os.write(x, rangebits);
                }
            }
        }

        // residues
        let residue_count_less1 = ss.read(6)?;
        let residue_count = residue_count_less1 + 1;
        os.write(residue_count_less1, 6);
        for _ in 0..residue_count {
            let residue_type = ss.read(2)?;
            os.write(residue_type, 16);
            if residue_type > 2 {
                return Err("Wwise Vorbis: invalid residue type".into());
            }

            let residue_begin = ss.read(24)?;
            let residue_end = ss.read(24)?;
            let residue_partition_size_less1 = ss.read(24)?;
            let residue_classifications_less1 = ss.read(6)?;
            let residue_classbook = ss.read(8)?;
            let residue_classifications = residue_classifications_less1 + 1;
            os.write(residue_begin, 24);
            os.write(residue_end, 24);
            os.write(residue_partition_size_less1, 24);
            os.write(residue_classifications_less1, 6);
            os.write(residue_classbook, 8);
            if residue_classbook >= codebook_count {
                return Err("Wwise Vorbis: invalid residue classbook".into());
            }

            let mut cascade = vec![0u32; residue_classifications as usize];
            for c in cascade.iter_mut() {
                let low_bits = ss.read(3)?;
                os.write(low_bits, 3);
                let bitflag = ss.read(1)?;
                os.write(bitflag, 1);
                let high_bits = if bitflag != 0 {
                    let hb = ss.read(5)?;
                    os.write(hb, 5);
                    hb
                } else {
                    0
                };
                *c = high_bits * 8 + low_bits;
            }
            for &c in &cascade {
                for k in 0..8 {
                    if c & (1 << k) != 0 {
                        let residue_book = ss.read(8)?;
                        os.write(residue_book, 8);
                        if residue_book >= codebook_count {
                            return Err("Wwise Vorbis: invalid residue book".into());
                        }
                    }
                }
            }
        }

        // mappings
        let mapping_count_less1 = ss.read(6)?;
        let mapping_count = mapping_count_less1 + 1;
        os.write(mapping_count_less1, 6);
        for _ in 0..mapping_count {
            os.write(0, 16); // always mapping type 0

            let submaps_flag = ss.read(1)?;
            os.write(submaps_flag, 1);
            let submaps = if submaps_flag != 0 {
                let submaps_less1 = ss.read(4)?;
                os.write(submaps_less1, 4);
                submaps_less1 + 1
            } else {
                1
            };

            let square_polar_flag = ss.read(1)?;
            os.write(square_polar_flag, 1);
            if square_polar_flag != 0 {
                let coupling_steps_less1 = ss.read(8)?;
                let coupling_steps = coupling_steps_less1 + 1;
                os.write(coupling_steps_less1, 8);
                let bits = ilog(self.channels - 1);
                for _ in 0..coupling_steps {
                    let magnitude = ss.read(bits)?;
                    let angle = ss.read(bits)?;
                    os.write(magnitude, bits);
                    os.write(angle, bits);
                    if angle == magnitude || magnitude >= self.channels || angle >= self.channels {
                        return Err("Wwise Vorbis: invalid coupling".into());
                    }
                }
            }

            let mapping_reserved = ss.read(2)?;
            os.write(mapping_reserved, 2);
            if mapping_reserved != 0 {
                return Err("Wwise Vorbis: mapping reserved field nonzero".into());
            }

            if submaps > 1 {
                for _ in 0..self.channels {
                    let mux = ss.read(4)?;
                    os.write(mux, 4);
                    if mux >= submaps {
                        return Err("Wwise Vorbis: mapping mux >= submaps".into());
                    }
                }
            }
            for _ in 0..submaps {
                let time_config = ss.read(8)?;
                os.write(time_config, 8);
                let floor_number = ss.read(8)?;
                os.write(floor_number, 8);
                if floor_number >= floor_count {
                    return Err("Wwise Vorbis: invalid floor mapping".into());
                }
                let residue_number = ss.read(8)?;
                os.write(residue_number, 8);
                if residue_number >= residue_count {
                    return Err("Wwise Vorbis: invalid residue mapping".into());
                }
            }
        }

        // modes
        let mode_count_less1 = ss.read(6)?;
        let mode_count = mode_count_less1 + 1;
        os.write(mode_count_less1, 6);
        *mode_bits = ilog(mode_count - 1);
        mode_blockflag.clear();
        for _ in 0..mode_count {
            let block_flag = ss.read(1)?;
            os.write(block_flag, 1);
            mode_blockflag.push(block_flag != 0);
            os.write(0, 16); // window type
            os.write(0, 16); // transform type
            let mapping = ss.read(8)?;
            os.write(mapping, 8);
            if mapping >= mapping_count {
                return Err("Wwise Vorbis: invalid mode mapping".into());
            }
        }

        os.write(1, 1); // framing
        os.flush_page(false, false);

        // sanity: consumed exactly the setup packet
        if ss.total_bits_read().div_ceil(8) as usize != setup_size {
            return Err("Wwise Vorbis: setup packet not fully consumed".into());
        }
        Ok(())
    }

    /// Whether the audio packet's mode number names a long window.
    ///
    /// A packet carries `mode_bits` bits for this, and that is the smallest count
    /// able to name every mode the setup header defined — so with three modes the
    /// field can also spell a fourth. The byte is audio data, from a bank shipped
    /// or hand-edited by someone else, so the reference is answered with an error
    /// rather than an index.
    fn mode_flag(flags: &[bool], number: u32) -> Result<bool, String> {
        flags.get(number as usize).copied().ok_or_else(|| {
            format!(
                "Wwise Vorbis: a packet names mode {number}, but the setup header defines {}",
                flags.len()
            )
        })
    }

    fn write_audio(
        &self,
        os: &mut OggWriter,
        audio: &[AudioPacket<'_>],
        mode_bits: u32,
        positions: &[u64],
        final_granule: u64,
    ) -> Result<(), String> {
        let mut prev_blockflag = false;
        let count = audio.len();
        for (index, packet) in audio.iter().enumerate() {
            let last = index + 1 == count;
            let position = if last { final_granule } else { positions.get(index).copied().unwrap_or(0) };
            os.set_granule(position);
            let payload = packet.payload;

            if self.mod_packets {
                let first_byte = *payload.first().ok_or("Wwise Vorbis: empty audio packet")?;
                // 1-bit packet type (0 = audio)
                os.write(0, 1);
                // N-bit mode number from the low bits of the first byte
                let mode_number = (first_byte as u32) & ((1 << mode_bits) - 1);
                os.write(mode_number, mode_bits);
                let remainder = (first_byte as u32) >> mode_bits;

                if packet.long {
                    // Long window: emit the previous and next window types.
                    // With no next packet the next window is short, as in
                    // ww2ogg; the H4 matrix's untrimmed output exceeded the
                    // declared length by `(long - short) / 4` beyond the
                    // discard for that reason, which the final cut absorbs.
                    os.write(prev_blockflag as u32, 1);
                    os.write(packet.next_long as u32, 1);
                }
                prev_blockflag = packet.long;
                // remaining bits of the first byte
                os.write(remainder, 8 - mode_bits);
                // rest of the packet bytes verbatim
                os.write_bytes(payload.get(1..).unwrap_or_default());
            } else {
                os.write_bytes(payload);
            }

            os.flush_page(false, last);
        }
        Ok(())
    }

    /// Read a 2-byte-length (no-granule) packet whose header sits at
    /// `data[rel]`; return `(payload_slice, size, next_offset)`.
    fn packet_at(&self, rel: usize) -> Result<(&[u8], usize, usize), String> {
        let size = u16_at(self.data, rel, Le).map_err(|_| "Wwise Vorbis: packet header truncated")? as usize;
        let start = rel + 2;
        let payload = bytes(self.data, start, size).map_err(|_| "Wwise Vorbis: packet body truncated")?;
        Ok((payload, size, start + size))
    }

    /// Like `packet_at` but returns `(payload, size)` (for the setup packet).
    fn packet(&self, rel: u32) -> Result<(&[u8], usize), String> {
        let (payload, size, _) = self.packet_at(rel as usize)?;
        Ok((payload, size))
    }
}

#[cfg(test)]
mod ogg_writer_tests {
    use super::OggWriter;

    /// The bit-at-a-time writer `write`/`write_bytes` replaced.
    fn reference(ops: &[(u32, u32)]) -> Vec<u8> {
        let (mut out, mut buffer, mut stored) = (Vec::new(), 0u8, 0u32);
        for &(v, n) in ops {
            for i in 0..n {
                if (v >> i) & 1 != 0 {
                    buffer |= 1 << stored;
                }
                stored += 1;
                if stored == 8 {
                    out.push(buffer);
                    (buffer, stored) = (0, 0);
                }
            }
        }
        if stored != 0 {
            out.push(buffer);
        }
        out
    }

    #[test]
    fn chunked_writes_match_bit_at_a_time() {
        // Deterministic pseudo-random widths 0..=32 and values, across
        // every alignment, plus whole-byte runs through `write_bytes`.
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..200 {
            let mut writer = OggWriter::new();
            let mut ops = Vec::new();
            for _ in 0..64 {
                let r = next();
                if r % 5 == 0 {
                    let bytes: Vec<u8> = (0..(r >> 8) % 40).map(|_| next() as u8).collect();
                    writer.write_bytes(&bytes);
                    ops.extend(bytes.iter().map(|&b| (b as u32, 8)));
                } else {
                    let n = ((r >> 8) % 33) as u32;
                    let v = (next() as u32) & if n == 32 { u32::MAX } else { (1u32 << n) - 1 };
                    writer.write(v, n);
                    ops.push((v, n));
                }
            }
            writer.flush_bits();
            assert_eq!(writer.payload, reference(&ops));
        }
    }
}

#[cfg(test)]
mod encode_feasibility {
    //! Experiment: are the codebooks our Vorbis *encoder* (vorbis_rs / aoTuV
    //! Lancer) emits the same codebooks Wwise references from the external aoTuV
    //! 6.03 library? If yes, re-encoding to Wwise-Vorbis is feasible (map each
    //! emitted codebook back to its library id). If no, it's a dead end.
    //! A probe: it prints what it finds and asserts nothing about it, so it
    //! runs only when asked (`-- --ignored`).
    use super::*;
    use crate::audio::test_support::ogg_packets;

    /// A normalized codebook for identity comparison.
    #[derive(PartialEq, Eq, Hash, Debug)]
    struct Cb {
        dims: u32,
        entries: u32,
        lengths: Vec<u8>,
        lookup: u8,
        lookup_values: Vec<u32>,
    }

    /// The codeword lengths of an *ordered* codebook: runs of one length,
    /// each run's count in `ilog(entries left)` bits, the same in both forms.
    fn ordered_lengths(bis: &mut BitReader, entries: u32) -> Result<Vec<u8>, String> {
        let mut lengths = Vec::with_capacity(entries as usize);
        let mut cur = 0u32;
        let mut len = bis.read(5)? + 1;
        while cur < entries {
            let bits = ilog(entries - cur);
            let num = bis.read(bits)?;
            for _ in 0..num {
                lengths.push(len as u8);
            }
            cur += num;
            len += 1;
        }
        Ok(lengths)
    }

    /// Parse a *standard* Vorbis codebook (as emitted in a real setup header).
    fn parse_standard(bis: &mut BitReader) -> Result<Cb, String> {
        let sync = bis.read(24)?;
        if sync != 0x564342 {
            return Err(format!("bad codebook sync {sync:#x}"));
        }
        let dims = bis.read(16)?;
        let entries = bis.read(24)?;
        let ordered = bis.read(1)?;
        let mut lengths = Vec::with_capacity(entries as usize);
        if ordered != 0 {
            lengths = ordered_lengths(bis, entries)?;
        } else {
            let sparse = bis.read(1)?;
            for _ in 0..entries {
                let present = if sparse != 0 { bis.read(1)? != 0 } else { true };
                lengths.push(if present { (bis.read(5)? + 1) as u8 } else { 0 });
            }
        }
        let lookup = bis.read(4)? as u8;
        let mut lookup_values = Vec::new();
        if lookup == 1 || lookup == 2 {
            let _min = bis.read(32)?;
            let _max = bis.read(32)?;
            let value_bits = bis.read(4)? + 1;
            let _seq = bis.read(1)?;
            let count = if lookup == 1 {
                book_maptype1_quantvals(entries, dims)?
            } else {
                entries * dims
            };
            for _ in 0..count {
                lookup_values.push(bis.read(value_bits)?);
            }
        } else if lookup != 0 {
            return Err(format!("unexpected lookup {lookup}"));
        }
        Ok(Cb { dims, entries, lengths, lookup, lookup_values })
    }

    /// Parse a *packed* aoTuV library codebook (4-bit dim / 14-bit entries form).
    fn parse_packed(bis: &mut BitReader) -> Result<Cb, String> {
        let dims = bis.read(4)?;
        let entries = bis.read(14)?;
        let ordered = bis.read(1)?;
        let mut lengths = Vec::with_capacity(entries as usize);
        if ordered != 0 {
            lengths = ordered_lengths(bis, entries)?;
        } else {
            let cll = bis.read(3)?;
            let sparse = bis.read(1)?;
            for _ in 0..entries {
                let present = if sparse != 0 { bis.read(1)? != 0 } else { true };
                lengths.push(if present { (bis.read(cll)? + 1) as u8 } else { 0 });
            }
        }
        let lookup = bis.read(1)? as u8;
        let mut lookup_values = Vec::new();
        if lookup == 1 {
            let _min = bis.read(32)?;
            let _max = bis.read(32)?;
            let value_bits = bis.read(4)? + 1;
            let _seq = bis.read(1)?;
            let count = book_maptype1_quantvals(entries, dims)?;
            for _ in 0..count {
                lookup_values.push(bis.read(value_bits)?);
            }
        }
        Ok(Cb { dims, entries, lengths, lookup, lookup_values })
    }

    #[test]
    #[ignore = "probe: prints how many encoder codebooks the aoTuV library holds"]
    fn encoder_codebooks_vs_aotuv_library() {
        // 1. Encode a real-ish signal with our Vorbis encoder.
        let pcm: Vec<i16> = (0..44_100 * 2)
            .map(|i| {
                let t = i as f64 / 44_100.0;
                let s = (2.0 * std::f64::consts::PI * 440.0 * t).sin()
                    + 0.5 * (2.0 * std::f64::consts::PI * 3000.0 * t).sin();
                (s * 9000.0) as i16
            })
            .collect();
        let ogg = crate::audio::encode_ogg_vorbis(&pcm, 1, 44_100).expect("encode");

        // 2. Pull the setup header (3rd Vorbis header packet) and parse its books.
        let packets = ogg_packets(&ogg);
        assert!(packets.len() >= 3, "expected >=3 header packets, got {}", packets.len());
        let setup = &packets[2];
        assert_eq!(setup[0], 5, "3rd packet should be the setup header");
        assert_eq!(&setup[1..7], b"vorbis");
        let mut bis = BitReader::new(&setup[7..]);
        let count = bis.read(8).expect("cb count") + 1;
        let mut encoder_books = Vec::new();
        for i in 0..count {
            encoder_books.push(parse_standard(&mut bis).unwrap_or_else(|e| panic!("enc cb {i}: {e}")));
        }

        // 3. Rebuild the aoTuV library into normalized codebooks.
        let lib = CodebookLibrary::load();
        let mut aotuv: std::collections::HashSet<Cb> = std::collections::HashSet::new();
        let mut id = 0usize;
        while let Some(cb) = lib.codebook(id) {
            let mut b = BitReader::new(cb);
            if let Ok(c) = parse_packed(&mut b) {
                aotuv.insert(c);
            }
            id += 1;
        }

        // 4. How many of the encoder's codebooks exist in the aoTuV library?
        let matched = encoder_books.iter().filter(|c| aotuv.contains(*c)).count();
        eprintln!(
            "ENCODER CODEBOOKS: {} | aoTuV LIBRARY: {} | MATCHED: {}/{}",
            encoder_books.len(),
            aotuv.len(),
            matched,
            encoder_books.len()
        );
        for (i, c) in encoder_books.iter().enumerate() {
            eprintln!(
                "  enc cb {i}: dims={} entries={} lookup={} inLib={}",
                c.dims,
                c.entries,
                c.lookup,
                aotuv.contains(c)
            );
        }
        // Not an assertion on the outcome — this test PRINTS the feasibility signal.
        assert!(!encoder_books.is_empty());
    }
}
#[cfg(test)]
mod tests {
    use super::{
        FrameCount, OggWriter, WwiseVorbis, book_maptype1_quantvals, check_frame_count, granule_positions,
        vorbis_packet_frames,
    };

    /// Unaligned bytes are copied shifted; the result has to be what writing
    /// each byte as eight bits gives.
    #[test]
    fn unaligned_byte_runs_match_bit_by_bit_writes() {
        let bytes: Vec<u8> = (0..=255u8).rev().chain(0..=40).collect();
        for lead in 1..8u32 {
            let mut fast = OggWriter::new();
            let mut slow = OggWriter::new();
            fast.write(0b101_1011, lead);
            slow.write(0b101_1011, lead);
            fast.write_bytes(&bytes);
            for &byte in &bytes {
                slow.write(u32::from(byte), 8);
            }
            fast.write(0b11, 2);
            slow.write(0b11, 2);
            fast.flush_bits();
            slow.flush_bits();
            assert_eq!(fast.payload, slow.payload, "after {lead} leading bits");
        }
    }

    #[test]
    fn an_empty_lookup_codebook_is_an_error_not_a_panic() {
        assert!(book_maptype1_quantvals(0, 2).is_err());
        assert!(book_maptype1_quantvals(16, 0).is_err());
        assert_eq!(book_maptype1_quantvals(16, 2), Ok(4));
    }

    /// Walk Ogg pages: `(header_type, lacing table, body length)` each.
    fn pages(bytes: &[u8]) -> Vec<(u8, Vec<u8>, usize)> {
        let mut out = Vec::new();
        let mut at = 0;
        while at + 27 <= bytes.len() {
            assert_eq!(&bytes[at..at + 4], b"OggS");
            let segments = usize::from(bytes[at + 26]);
            let lacing = bytes[at + 27..at + 27 + segments].to_vec();
            let body: usize = lacing.iter().map(|&l| usize::from(l)).sum();
            out.push((bytes[at + 5], lacing, body));
            at += 27 + segments + body;
        }
        assert_eq!(at, bytes.len(), "pages must tile the stream");
        out
    }

    #[test]
    fn a_packet_larger_than_one_page_is_split_across_continued_pages() {
        for size in [65_025usize, 65_100, 65_400, 140_000] {
            let mut writer = OggWriter::new();
            writer.write_bytes(&vec![7u8; size]);
            writer.flush_page(false, true);
            let pages = pages(&writer.out);
            assert!(pages.len() >= 2, "{size}: one page cannot hold the packet");
            let total: usize = pages.iter().map(|p| p.2).sum();
            assert_eq!(total, size, "{size}: every byte is framed");
            for (i, (header, lacing, _)) in pages.iter().enumerate() {
                assert_eq!(header & 1 != 0, i > 0, "{size}: page {i} continuation flag");
                let ends = lacing.last().is_some_and(|&l| l < 255);
                assert_eq!(ends, i + 1 == pages.len(), "{size}: only the last page ends the packet");
            }
        }
    }

    /// The mode field is the smallest number of bits that can name every mode the
    /// setup header defined, so a packet can spell one more than exists. The byte
    /// comes out of a shipped bank, and indexing a `Vec<bool>` with it aborted the
    /// decode: three modes and a `3` in the packet was an index past the end.
    #[test]
    fn a_packet_naming_an_undefined_mode_is_reported() {
        let flags = [false, true, false];
        assert!(!WwiseVorbis::mode_flag(&flags, 0).unwrap());
        assert!(WwiseVorbis::mode_flag(&flags, 1).unwrap());

        let outcome = WwiseVorbis::mode_flag(&flags, 3);

        assert!(outcome.is_err(), "mode 3 of 3 resolved to {outcome:?}");
        assert!(outcome.unwrap_err().contains("defines 3"));
    }

    /// The first packet only primes the overlap; every later one returns a
    /// quarter of the previous window plus a quarter of its own.
    #[test]
    fn packet_frames_follow_the_window_centers() {
        assert_eq!(vorbis_packet_frames(None, 2048), 0);
        assert_eq!(vorbis_packet_frames(None, 256), 0);
        assert_eq!(vorbis_packet_frames(Some(256), 256), 128);
        assert_eq!(vorbis_packet_frames(Some(256), 2048), 64 + 512);
        assert_eq!(vorbis_packet_frames(Some(2048), 256), 512 + 64);
        assert_eq!(vorbis_packet_frames(Some(2048), 2048), 1024);
        assert_eq!(vorbis_packet_frames(Some(512), 1024), 128 + 256);
    }

    /// Positions accumulate packet by packet, for each of the block-size pairs
    /// the H4 matrix covers.
    #[test]
    fn granule_positions_accumulate_from_the_block_sizes() {
        assert_eq!(granule_positions(&[]), Vec::<u64>::new());
        assert_eq!(granule_positions(&[2048]), vec![0]);
        assert_eq!(granule_positions(&[256, 256, 256]), vec![0, 128, 256]);
        assert_eq!(
            granule_positions(&[2048, 256, 256, 2048, 2048]),
            vec![0, 576, 704, 1280, 2304]
        );
        assert_eq!(granule_positions(&[512, 1024, 1024, 512]), vec![0, 384, 896, 1280]);
        // Every position is the sum of the packets before it, never reset.
        let sizes = [256u32, 2048, 2048, 256, 256, 2048, 256];
        let positions = granule_positions(&sizes);
        let mut expected = 0u64;
        for (i, &size) in sizes.iter().enumerate() {
            expected += vorbis_packet_frames(i.checked_sub(1).map(|p| sizes[p]), size);
            assert_eq!(positions[i], expected, "packet {i}");
        }
    }

    /// A declared count is valid only inside the last packet's output; zero is
    /// missing, more than the packets make is never padded, and one that ends
    /// before the last packet is flagged.
    #[test]
    fn a_declared_count_is_checked_against_the_last_packet() {
        // Valhalla's shape: 128 frames from the last packet, one discarded.
        assert_eq!(check_frame_count(708_479, 708_352, 708_480), FrameCount::Valid(708_479));
        assert_eq!(check_frame_count(708_480, 708_352, 708_480), FrameCount::Valid(708_480));
        assert_eq!(check_frame_count(708_353, 708_352, 708_480), FrameCount::Valid(708_353));
        assert_eq!(check_frame_count(0, 708_352, 708_480), FrameCount::Missing);
        assert_eq!(
            check_frame_count(708_481, 708_352, 708_480),
            FrameCount::BeyondPackets { declared: 708_481, available: 708_480 }
        );
        assert_eq!(
            check_frame_count(708_352, 708_352, 708_480),
            FrameCount::BeforeLastPacket { declared: 708_352, last_packet_start: 708_352 }
        );
        // A lone packet returns nothing, so any count is beyond it.
        assert_eq!(check_frame_count(5, 0, 0), FrameCount::BeyondPackets { declared: 5, available: 0 });
        assert_eq!(FrameCount::Valid(7).frames(), Some(7));
        assert_eq!(FrameCount::Missing.frames(), None);
        assert_eq!(FrameCount::BeyondPackets { declared: 9, available: 3 }.frames(), None);
        assert_eq!(FrameCount::BeforeLastPacket { declared: 2, last_packet_start: 3 }.frames(), Some(2));
    }

    /// The granule positions of a stream's pages, in order.
    fn page_granules(bytes: &[u8]) -> Vec<(u8, u64)> {
        let mut out = Vec::new();
        let mut at = 0;
        while at + 27 <= bytes.len() {
            let granule = u64::from_le_bytes(bytes[at + 6..at + 14].try_into().unwrap());
            let segments = usize::from(bytes[at + 26]);
            let body: usize = bytes[at + 27..at + 27 + segments].iter().map(|&l| usize::from(l)).sum();
            out.push((bytes[at + 5], granule));
            at += 27 + segments + body;
        }
        out
    }

    /// Each page carries the full 64-bit position of the packet it ends; a
    /// page on which no packet ends carries -1; the last page is the end of
    /// the stream. The writer used to put zero on every audio page.
    #[test]
    fn pages_carry_the_position_of_the_packet_they_end() {
        let mut writer = OggWriter::new();
        writer.packets = Some(Vec::new());
        for (granule, size, last) in [(0u64, 10usize, false), (128, 70_000, false), (5_000_000_000, 3, true)] {
            writer.set_granule(granule);
            writer.write_bytes(&vec![1u8; size]);
            writer.flush_page(false, last);
        }
        let pages = page_granules(&writer.out);
        assert_eq!(
            pages.iter().map(|p| p.1).collect::<Vec<_>>(),
            vec![0, u64::MAX, 128, 5_000_000_000],
            "the 70,000-byte packet spans two pages and only the second ends it"
        );
        assert_eq!(pages.last().map(|p| p.0 & 4), Some(4), "the last page ends the stream");
        assert!(pages.iter().rev().skip(1).all(|p| p.0 & 4 == 0), "only the last page ends it");
        let kept = writer.packets.unwrap();
        assert_eq!(kept.iter().map(Vec::len).collect::<Vec<_>>(), vec![10, 70_000, 3], "packets are kept whole");
    }
}
