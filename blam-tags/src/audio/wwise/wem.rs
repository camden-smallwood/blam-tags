//! Wwise Encoded Media (`.wem`) parsing + decode to interleaved PCM.
//!
//! A `.wem` is a RIFF/WAVE whose `fmt ` codec tag selects the encoding. Halo 4
//! (MCC/PC) uses two:
//! - `0xFFFF` — Wwise-Vorbis (97% of media); rebuilt to standard Vorbis
//!   packets by [`super::ww_vorbis`] and decoded packet by packet with one
//!   continuous overlap (lewton, with a libvorbis fallback on the rebuilt
//!   Ogg), then cut once to the validated declared length.
//! - `0xFFFE` — WAVEFORMATEXTENSIBLE PCM (the rest); interleaved 16-bit.
//!
//! XMA2 / xWMA (`0x0165`/`0x0166`) do not appear in the MCC repackage, so they
//! are reported as unsupported rather than decoded.
//!
//! A `smpl` chunk, when present, gives the recording's loop. Its end is
//! inclusive on disk and is converted once to a `[start, end)` span; the
//! one-shot length is kept separately; three of the H4 matrix recordings
//! loop over one frame fewer than they play once
//! (`docs/preview-audio-research/h4-vorbis-matrix.md` in Baboon).

use super::super::vorbis::{vorbis_to_wave_order, DecodedPcm};
use super::ww_vorbis::{FrameCount, RebuiltVorbis, WwiseVorbis};

use crate::audio::PcmSink;
use crate::io::slice::{bytes, u16_at, u32_at, u8_at};
use crate::io::Endian::Le;

use lewton::audio::{read_audio_packet, PreviousWindowRight};
use lewton::header::{read_header_ident, read_header_setup};

/// Located RIFF chunks within a `.wem` (offsets to chunk *bodies*).
struct WemChunks {
    fmt: (usize, usize),
    data: (usize, usize),
    /// The `data` chunk's size as its header declares it, before the clamp
    /// to the file: more than the body holds means a short read.
    data_declared: usize,
    smpl: Option<(usize, usize)>,
    /// The RIFF `cue ` chunk: the source's markers.
    cue: Option<(usize, usize)>,
}

fn find_chunks(wem: &[u8]) -> Result<WemChunks, String> {
    if bytes(wem, 0, 4) != Ok(&b"RIFF"[..]) || bytes(wem, 8, 4) != Ok(&b"WAVE"[..]) {
        return Err("not a RIFF/WAVE .wem".into());
    }
    let riff_end = (u32_at(wem, 4, Le)? as usize + 8).min(wem.len());
    let mut fmt = None;
    let mut data = None;
    let mut data_declared = 0;
    let mut smpl = None;
    let mut cue = None;
    let mut p = 12;
    while p + 8 <= riff_end {
        let id = bytes(wem, p, 4)?;
        let size = u32_at(wem, p + 4, Le)? as usize;
        let body = p + 8;
        let end = (body + size).min(wem.len());
        match id {
            b"fmt " => fmt = Some((body, end)),
            b"data" => {
                data = Some((body, end));
                data_declared = size;
            }
            b"smpl" => smpl = Some((body, end)),
            b"cue " => cue = Some((body, end)),
            _ => {}
        }
        p = body + size + (size & 1); // chunks are word-aligned
    }
    Ok(WemChunks {
        fmt: fmt.ok_or("no fmt chunk")?,
        data: data.ok_or("no data chunk")?,
        data_declared,
        smpl,
        cue,
    })
}

/// A decoded `.wem` with what playback needs beside the PCM.
pub struct DecodedWem {
    /// The one-shot PCM, WAVE channel order, cut to [`Self::valid_frames`]
    /// when that is known. Never padded. With [`decode_wem_media_into`],
    /// only the format is returned here; the samples went to the sink.
    pub pcm: DecodedPcm,
    /// Whole one-shot frames produced, including when samples went to a sink.
    pub decoded_frames: u64,
    /// The declared length the PCM was cut to, when the WEM declares a
    /// usable one (Wwise Vorbis); `None` when it is missing or more than the
    /// packets can produce, and for PCM, whose length is its data.
    pub valid_frames: Option<u64>,
    /// The length the WEM declares, whether or not the decode reached it:
    /// Wwise Vorbis's `vorb` sample count (`None` when zero), PCM's `data`
    /// chunk size over the frame size. A decode shorter than this is a
    /// short read (h3-stream-retirement.md: a short read must not become a
    /// reusable ready entry without an explicit valid extent; see
    /// [`Self::short_of_declared`]).
    pub declared_frames: Option<u64>,
    /// The first `smpl` loop as a `[start, end)` frame span (the chunk's
    /// inclusive end plus one), when the WEM has one inside the PCM. It may
    /// end before the one-shot does.
    pub loop_span: Option<(u64, u64)>,
    /// The Vorbis seek table's anchors: the source frames a decoder can
    /// restart at, ascending, always starting with frame 0 (the first audio
    /// packet). `None` for a Vorbis source with no seek table, which can
    /// restart only at frame 0 (H4 `0x14143DE50` / H2AMP `0x14143B500`
    /// reject a nonzero target without one: streaming.md §4). `Some` and
    /// empty for PCM, which addresses every frame (marked-seeks.md #5).
    pub seek_anchors: Option<Vec<u64>>,
    /// The `cue ` chunk's positions (source frames), in stored order: the
    /// markers an explicit seek may snap to (marked-seeks.md #4: H4
    /// `0x141421220` / H2AMP `0x14141E8D0` copy each cue's id and its
    /// second DWORD, the position). Empty without a `cue ` chunk.
    pub markers: Vec<u64>,
    /// Diagnostics: an unusable declared count, output shorter than declared,
    /// a decoder fallback, an unusable loop.
    pub notes: Vec<String>,
}

impl DecodedWem {
    /// `(decoded, declared)` frames when the decode stopped short of the
    /// declared length ([`Self::declared_frames`]); `None` when it reached it
    /// or nothing is declared.
    pub fn short_of_declared(&self) -> Option<(u64, u64)> {
        let decoded = self.decoded_frames;
        self.declared_frames.filter(|&declared| decoded < declared).map(|declared| (decoded, declared))
    }
}

/// Decode a `.wem`'s bytes to interleaved 16-bit PCM (the one-shot; see
/// [`decode_wem_media`] for the loop span and diagnostics, which this logs).
pub fn decode_wem(wem: &[u8]) -> Result<DecodedPcm, String> {
    let decoded = decode_wem_media(wem)?;
    for note in &decoded.notes {
        log::warn!("[audio] wem: {note}");
    }
    Ok(decoded.pcm)
}

/// Decode a `.wem`'s bytes: the one-shot PCM, its validated length, the
/// `smpl` loop span and any diagnostics.
pub fn decode_wem_media(wem: &[u8]) -> Result<DecodedWem, String> {
    let mut samples = Vec::new();
    let mut decoded = decode_wem_media_into(wem, &mut samples)?;
    decoded.pcm.samples = samples;
    Ok(decoded)
}

/// Decode a one-shot WEM into a sink in interleaved WAVE order. The returned
/// metadata has an empty `pcm.samples`. A Vorbis fallback can reset the
/// sink and replace samples already written. On error, discard the output.
pub fn decode_wem_media_into(wem: &[u8], sink: &mut dyn PcmSink) -> Result<DecodedWem, String> {
    check_cancelled(sink)?;
    let chunks = find_chunks(wem)?;
    let (fmt_start, fmt_end) = chunks.fmt;
    let fmt = wem.get(fmt_start..fmt_end).ok_or("fmt chunk out of range")?;
    let fmt_size = fmt.len();
    // Everything read next is a `WAVEFORMATEX` field, and the smallest one that
    // exists is 16 bytes: codec, channels, rate, bytes-per-second, block align,
    // bits. `find_chunks` clamps a chunk's end to the file it came from, so a
    // `.wem` with a truncated `fmt ` — or one whose declared size lies — reached
    // those reads with fewer bytes than that and indexed past the end.
    if fmt_size < 16 {
        return Err(format!(
            "truncated fmt chunk: {fmt_size} bytes, a WAVEFORMATEX header needs at least 16"
        ));
    }
    let codec = u16_at(fmt, 0, Le)?;
    let channels = u16_at(fmt, 2, Le)? as u32;
    // The rebuilt Vorbis identification header stores the count in a byte,
    // and the setup rebuild takes `ilog(channels - 1)`.
    if channels == 0 || channels > 255 {
        return Err(format!("unsupported channel count {channels}"));
    }
    let sample_rate = u32_at(fmt, 4, Le)?;
    let avg_bytes_per_second = u32_at(fmt, 8, Le)?;

    let (data_start, data_end) = chunks.data;
    let data = wem.get(data_start..data_end).ok_or("data chunk out of range")?;

    let mut notes = Vec::new();
    let seek_anchors;
    let declared;
    let (decoded_frames, valid_frames) = match codec {
        0xFFFF => {
            // Wwise-Vorbis. H4 has no separate `vorb` chunk; the vorb fields
            // live inside the 0x42-byte fmt at fmt+0x18 (ww2ogg "fake it out").
            if fmt_size != 0x42 {
                return Err(format!(
                    "unsupported Wwise-Vorbis fmt size 0x{fmt_size:x} (expected 0x42)"
                ));
            }
            let vorb = 0x18;
            // The vorb block's sample count (ww2ogg's `_sample_count`): the
            // stream's one-shot length, which Halo 4 plays.
            let declared_frames = u32_at(fmt, vorb, Le)?;
            declared = (declared_frames != 0).then_some(u64::from(declared_frames));
            let mod_signal = u32_at(fmt, vorb + 0x04, Le)?;
            // ww2ogg's rule (wwriff.cpp): these four signals mean standard
            // Vorbis packets; any other value means Wwise's modified packets.
            const WW2OGG_STANDARD_PACKET_SIGNALS: [u32; 4] = [0x4A, 0x4B, 0x69, 0x70];
            let mod_packets = !WW2OGG_STANDARD_PACKET_SIGNALS.contains(&mod_signal);
            let setup_packet_offset = u32_at(fmt, vorb + 0x10, Le)?;
            let first_audio_packet_offset = u32_at(fmt, vorb + 0x14, Le)?;
            seek_anchors = vorbis_seek_anchors(data, setup_packet_offset, &mut notes);
            let blocksize_0_pow = u8_at(fmt, vorb + 0x28)?;
            let blocksize_1_pow = u8_at(fmt, vorb + 0x29)?;

            let rebuilt = WwiseVorbis {
                data,
                channels,
                sample_rate,
                avg_bytes_per_second,
                setup_packet_offset,
                first_audio_packet_offset,
                blocksize_0_pow,
                blocksize_1_pow,
                mod_packets,
            }
            .rebuild(u64::from(declared_frames), true);
            check_cancelled(sink)?;
            // `channels` was checked to be 1..=255 above.
            decode_rebuilt_vorbis(&rebuilt?, channels as u16, sink, &mut notes)?
        }
        0xFFFE => {
            // WAVEFORMATEXTENSIBLE PCM. bits==0 → assume 16-bit.
            let bits = u16_at(fmt, 14, Le)?;
            if bits != 0 && bits != 16 {
                return Err(format!("unsupported PCM bit depth {bits}"));
            }
            let width = channels as usize;
            sink.reserve_samples(data.len() / 2)?;
            let block_samples = 4096 / width * width;
            let mut samples = Vec::with_capacity(block_samples.min(data.len() / 2));
            for block in data.chunks(block_samples * 2) {
                check_cancelled(sink)?;
                samples.clear();
                samples.extend(block.as_chunks::<2>().0.iter().copied().map(i16::from_le_bytes));
                if !samples.is_empty() {
                    sink.write(&samples)?;
                }
            }
            seek_anchors = Some(Vec::new());
            let frame_bytes = width * 2;
            declared = Some((chunks.data_declared / frame_bytes) as u64);
            if chunks.data_declared > data.len() {
                notes.push(format!(
                    "the data chunk declares {} bytes but the file holds {}: a short read; nothing is padded",
                    chunks.data_declared,
                    data.len()
                ));
            }
            ((data.len() / frame_bytes) as u64, None)
        }
        other => return Err(format!("unsupported .wem codec 0x{other:04x}")),
    };

    let loop_span = chunks
        .smpl
        .and_then(|(start, end)| wem.get(start..end))
        .and_then(|smpl| loop_within(smpl, decoded_frames, &mut notes));

    let markers = chunks.cue.and_then(|(start, end)| wem.get(start..end)).map(cue_positions).unwrap_or_default();

    check_cancelled(sink)?;
    Ok(DecodedWem {
        pcm: DecodedPcm { samples: Vec::new(), channels: channels as u16, sample_rate },
        decoded_frames,
        valid_frames,
        declared_frames: declared,
        loop_span,
        seek_anchors,
        markers,
        notes,
    })
}

fn check_cancelled(sink: &dyn PcmSink) -> Result<(), String> {
    if sink.cancelled() {
        return Err("WEM decode cancelled".to_owned());
    }
    Ok(())
}

/// A Wwise Vorbis source's seek anchors: the table fills the `data` chunk
/// up to the setup packet (`setup_packet_offset` is its length), rows of
/// `(u16 sample delta, u16 byte delta)`; each anchor is the running sum of
/// the sample deltas (streaming.md §4: H4 `0x14143DE50` accumulates rows
/// while the next sum is at most the target, and with no row accepted
/// starts at frame 0; WEM 10500590's anchors include 4,672 and 8,768,
/// marked-seeks.md). Frame 0 leads the list. `None` without a table.
fn vorbis_seek_anchors(data: &[u8], table_len: u32, notes: &mut Vec<String>) -> Option<Vec<u64>> {
    let table_len = usize::try_from(table_len).ok().filter(|&n| n > 0)?;
    let Some(table) = data.get(..table_len) else {
        notes.push(format!("the seek table's {table_len} bytes run past the data chunk; no seek table is used"));
        return None;
    };
    if table_len % 4 != 0 {
        notes.push(format!("the seek table is {table_len} bytes, not whole 4-byte rows; the partial row is ignored"));
    }
    let mut anchors = vec![0u64];
    let mut sum = 0u64;
    for row in table.as_chunks::<4>().0 {
        let delta = row.get(..2).and_then(|b| <[u8; 2]>::try_from(b).ok()).map_or(0, u16::from_le_bytes);
        sum += u64::from(delta);
        if anchors.last() != Some(&sum) {
            anchors.push(sum);
        }
    }
    Some(anchors)
}

/// The positions of a RIFF `cue ` chunk: a `u32` count, then 24-byte cue
/// points whose second DWORD is the position (in sample frames), in stored
/// order. A count past the chunk keeps the rows that are there.
pub fn cue_positions(cue: &[u8]) -> Vec<u64> {
    let count = u32_at(cue, 0, Le).map_or(0, |n| n as usize);
    cue.get(4..)
        .unwrap_or_default()
        .as_chunks::<24>()
        .0
        .iter()
        .take(count)
        .filter_map(|row| u32_at(row, 4, Le).ok())
        .map(u64::from)
        .collect()
}

/// The first loop of a `smpl` chunk as a `[start, end)` frame span.
///
/// The chunk is the RIFF sampler chunk: a 36-byte header whose `u32` at 28
/// counts the loops, then 24-byte loops of cue id, type, start, end, fraction
/// and play count. The end names the loop's last frame, so the span's end is
/// that plus one, converted here and nowhere else (H4 matrix WEM 674980729
/// stores `0–79614` over a 79,616-frame one-shot: the span is `[0, 79615)`).
/// `Ok(None)` when the chunk declares no loop.
pub fn smpl_loop_span(smpl: &[u8]) -> Result<Option<(u64, u64)>, String> {
    const LOOP_COUNT: usize = 28;
    const FIRST_LOOP: usize = 36;
    let count = u32_at(smpl, LOOP_COUNT, Le).map_err(|_| "smpl chunk too short for its header")?;
    if count == 0 {
        return Ok(None);
    }
    let start = u32_at(smpl, FIRST_LOOP + 8, Le).map_err(|_| "smpl chunk too short for its first loop")?;
    let last = u32_at(smpl, FIRST_LOOP + 12, Le).map_err(|_| "smpl chunk too short for its first loop")?;
    if last < start {
        return Err(format!("smpl loop ends at frame {last}, before its start {start}"));
    }
    Ok(Some((u64::from(start), u64::from(last) + 1)))
}

/// [`smpl_loop_span`], kept only when it lies inside the decoded `frames`; a
/// loop the PCM cannot play is reported rather than clamped to a guess.
fn loop_within(smpl: &[u8], frames: u64, notes: &mut Vec<String>) -> Option<(u64, u64)> {
    match smpl_loop_span(smpl) {
        Ok(Some((start, end))) if end <= frames => {
            if u32_at(smpl, 28, Le).is_ok_and(|count| count > 1) {
                notes.push("the smpl chunk declares more than one loop; only the first is used".to_owned());
            }
            Some((start, end))
        }
        Ok(Some((start, end))) => {
            notes.push(format!(
                "smpl loop [{start}, {end}) runs past the {frames} decoded frames; no loop is used"
            ));
            None
        }
        Ok(None) => None,
        Err(reason) => {
            notes.push(format!("{reason}; no loop is used"));
            None
        }
    }
}

/// Decode a rebuilt Wwise Vorbis stream to interleaved WAVE-order samples and
/// cut it once to the validated declared length, which is also returned.
///
/// The packets go through Lewton's packet API with one continuous overlap
/// state, so no Ogg position can drop a packet's output; the cut is the only
/// trim. Lewton is skipped where it is known to misplace the start (a long
/// first window followed by a short one, see
/// [`RebuiltVorbis::first_window_long_to_short`]), and libvorbis on the timed
/// Ogg is tried when Lewton fails or returns fewer frames than declared.
/// Output still shorter than the declared length is reported, never padded.
fn decode_rebuilt_vorbis(
    rebuilt: &RebuiltVorbis,
    channels: u16,
    sink: &mut dyn PcmSink,
    notes: &mut Vec<String>,
) -> Result<(u64, Option<u64>), String> {
    let width = usize::from(channels);
    match rebuilt.frame_count {
        FrameCount::Valid(_) => {}
        FrameCount::Missing => {
            notes.push("the WEM declares no sample count; the decoded length stands".to_owned());
        }
        FrameCount::BeyondPackets { declared, available } => notes.push(format!(
            "the WEM declares {declared} frames but its packets produce at most {available}; nothing is padded"
        )),
        FrameCount::BeforeLastPacket { declared, last_packet_start } => notes.push(format!(
            "the WEM declares {declared} frames, which ends before its last packet starts at frame \
             {last_packet_start}; cut to the declared count"
        )),
    }
    let valid = rebuilt.frame_count.frames();
    let sample_limit = valid.and_then(|frames| usize::try_from(frames).ok()?.checked_mul(width)).map(|n| n as u64);
    if let Some(limit) = sample_limit {
        sink.reserve_samples(limit as usize)?;
    }
    let mut output = VorbisOutput { sink, width, sample_limit, samples: 0 };
    let frames = |samples: u64| samples / width as u64;
    let enough = |samples| valid.is_none_or(|valid| frames(samples) >= valid);

    let skip_lewton = rebuilt.first_window_long_to_short;
    let decode_lewton = |output: &mut VorbisOutput<'_>| decode_packets_with_lewton(rebuilt, channels, output);
    let lewton = if skip_lewton {
        Err("the first window is long and the next short, which Lewton starts late".to_owned())
    } else {
        output.attempt(decode_lewton)?
    };
    let samples = match lewton {
        Ok(samples) if enough(samples) => samples,
        lewton => {
            let why = match &lewton {
                Ok(samples) => format!("Lewton returned {} frames", frames(*samples)),
                Err(reason) => reason.clone(),
            };
            match output.attempt(|output| decode_ogg_with_libvorbis(&rebuilt.ogg, channels, output))? {
                Ok(libvorbis) if enough(libvorbis) || lewton.is_err() => {
                    notes.push(format!("decoded with libvorbis: {why}"));
                    libvorbis
                }
                Ok(libvorbis) => {
                    // Both short: keep the longer, replaying Lewton if it won.
                    match lewton {
                        Ok(lewton) if lewton >= libvorbis => output.attempt(decode_lewton)??,
                        _ => libvorbis,
                    }
                }
                Err(libvorbis) => match lewton {
                    Ok(_) => output.attempt(decode_lewton)??,
                    // Lewton was only skipped; late audio beats none.
                    Err(_) if skip_lewton => {
                        let lewton = output.attempt(decode_lewton)?
                            .map_err(|lewton| format!("{lewton}; {libvorbis}"))?;
                        notes.push(format!(
                            "{libvorbis}; decoded with Lewton, which starts a long-then-short first window late"
                        ));
                        lewton
                    }
                    Err(lewton) => return Err(format!("{lewton}; {libvorbis}")),
                },
            }
        }
    };

    if let Some(valid) = valid {
        let decoded = frames(samples);
        if decoded < valid {
            notes.push(format!("decoded {decoded} frames of the {valid} declared; nothing is padded"));
        }
    }
    Ok((frames(samples.min(sample_limit.unwrap_or(u64::MAX))), valid))
}

enum VorbisError {
    Codec(String),
    Sink(String),
}

struct VorbisOutput<'a> {
    sink: &'a mut dyn PcmSink,
    width: usize,
    sample_limit: Option<u64>,
    /// Count even trimmed samples so fallback compares the full decodes.
    samples: u64,
}

impl VorbisOutput<'_> {
    /// Only codec failures may choose a fallback; a sink error or
    /// cancellation aborts the whole decode.
    fn attempt(&mut self, decode: impl FnOnce(&mut Self) -> Result<(), VorbisError>) -> Result<Result<u64, String>, String> {
        check_cancelled(self.sink)?;
        if self.samples != 0 {
            self.sink.reset()?;
            self.samples = 0;
            check_cancelled(self.sink)?;
        }
        let result = match decode(self) {
            Ok(()) => Ok(self.samples),
            Err(VorbisError::Codec(reason)) => Err(reason),
            Err(VorbisError::Sink(reason)) => return Err(reason),
        };
        check_cancelled(self.sink)?;
        Ok(result)
    }

    fn check_cancelled(&self) -> Result<(), VorbisError> {
        check_cancelled(self.sink).map_err(VorbisError::Sink)
    }

    fn write(&mut self, block: &mut [i16]) -> Result<(), VorbisError> {
        // Keep decoding past the cut: a later codec error can still replace
        // the selected output, and a short decode is measured before clipping.
        let remaining = self.sample_limit.unwrap_or(u64::MAX).saturating_sub(self.samples);
        self.samples += block.len() as u64;
        let keep = (block.len() as u64).min(remaining) as usize;
        if keep != 0 {
            let (kept, _) = block.split_at_mut(keep);
            vorbis_to_wave_order(kept, self.width);
            self.sink.write(kept).map_err(VorbisError::Sink)?;
        }
        Ok(())
    }
}

/// Lewton's packet API over the rebuilt packets, with one overlap state for
/// the whole stream.
fn decode_packets_with_lewton(rebuilt: &RebuiltVorbis, channels: u16, output: &mut VorbisOutput<'_>) -> Result<(), VorbisError> {
    let packet = |index: usize| {
        rebuilt
            .packets
            .get(index)
            .ok_or_else(|| VorbisError::Codec(format!("rebuilt stream lacks packet {index}")))
    };
    let ident = read_header_ident(packet(0)?).map_err(|e| VorbisError::Codec(format!("ident: {e:?}")))?;
    if u16::from(ident.audio_channels) != channels {
        return Err(VorbisError::Codec(format!(
            "rebuilt ident header has {} channels, the WEM {channels}",
            ident.audio_channels
        )));
    }
    let setup = read_header_setup(packet(2)?, ident.audio_channels, (ident.blocksize_0, ident.blocksize_1))
        .map_err(|e| VorbisError::Codec(format!("setup: {e:?}")))?;

    let width = usize::from(channels);
    let audio = rebuilt.packets.get(rebuilt.header_packets..).unwrap_or_default();
    let mut window = PreviousWindowRight::new();
    let mut samples = Vec::new();
    for (index, data) in audio.iter().enumerate() {
        output.check_cancelled()?;
        // Lewton panics on a few malformed packets (an overlap whose channel
        // count disagrees); that is an error here, not the end of the process.
        let decoded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            read_audio_packet(&ident, &setup, data, &mut window)
        }))
        .map_err(|_| VorbisError::Codec(format!("Lewton panicked on audio packet {index}")))?
        .map_err(|e| VorbisError::Codec(format!("Lewton audio packet {index}: {e:?}")))?;
        let Some(first) = decoded.first() else { continue };
        if decoded.len() != width || decoded.iter().any(|plane| plane.len() != first.len()) {
            return Err(VorbisError::Codec(format!("Lewton audio packet {index} returned mismatched channel planes")));
        }
        samples.clear();
        samples.reserve(first.len() * width);
        for frame in 0..first.len() {
            for plane in &decoded {
                samples.push(plane.get(frame).copied().unwrap_or(0));
            }
        }
        output.write(&mut samples)?;
    }
    Ok(())
}

/// libvorbis (through `vorbis_rs`) over the timed Ogg: the reference decoder,
/// which trims the end to the last page's granule position itself.
fn decode_ogg_with_libvorbis(ogg: &[u8], channels: u16, output: &mut VorbisOutput<'_>) -> Result<(), VorbisError> {
    let mut decoder =
        vorbis_rs::VorbisDecoder::new(std::io::Cursor::new(ogg)).map_err(|e| VorbisError::Codec(format!("libvorbis: {e}")))?;
    if u16::from(decoder.channels().get()) != channels {
        return Err(VorbisError::Codec(format!("libvorbis: the rebuilt stream has {} channels", decoder.channels().get())));
    }
    let mut samples = Vec::new();
    loop {
        output.check_cancelled()?;
        let Some(block) = decoder.decode_audio_block().map_err(|e| VorbisError::Codec(format!("libvorbis: {e}")))? else {
            return Ok(());
        };
        let planes = block.samples();
        let frames = planes.first().map_or(0, |plane| plane.len());
        samples.clear();
        samples.reserve(frames * usize::from(channels));
        for frame in 0..frames {
            for plane in planes {
                let sample = plane.get(frame).copied().unwrap_or(0.0);
                samples.push((sample * 32768.0).round().clamp(-32768.0, 32767.0) as i16);
            }
        }
        output.write(&mut samples)?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::test_support::{extracted_file, h4_sfx_pck, ogg_packets};
    use std::path::PathBuf;

    #[derive(Default)]
    struct RecordingSink {
        samples: Vec<i16>,
        writes: usize,
        resets: usize,
        cancel_after_write: bool,
        reject_write: bool,
    }

    impl PcmSink for RecordingSink {
        fn write(&mut self, samples: &[i16]) -> Result<(), String> {
            if self.reject_write {
                return Err("sink rejected PCM".to_owned());
            }
            self.writes += 1;
            self.samples.extend_from_slice(samples);
            Ok(())
        }

        fn reset(&mut self) -> Result<(), String> {
            self.resets += 1;
            self.samples.clear();
            Ok(())
        }

        fn cancelled(&self) -> bool {
            self.cancel_after_write && self.writes != 0
        }
    }

    #[test]
    fn pcm_wem_emits_multiple_blocks_and_keeps_short_read_metadata() {
        let samples: Vec<i16> = (-2048..=2048).collect();
        let data: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        let wem = riff(&[("fmt ", 16, &pcm_fmt(2)), ("data", 8200, &data)]);
        let mut sink = RecordingSink::default();

        let decoded = decode_wem_media_into(&wem, &mut sink).expect("decodes");

        assert_eq!(sink.writes, 2);
        assert_eq!(sink.samples, samples, "the last partial PCM frame is preserved");
        assert!(decoded.pcm.samples.is_empty());
        assert_eq!((decoded.pcm.channels, decoded.pcm.sample_rate), (2, 48_000));
        assert_eq!(decoded.decoded_frames, 2048);
        assert_eq!(decoded.short_of_declared(), Some((2048, 2050)));
    }

    #[test]
    fn late_vorbis_failure_replaces_pcm_but_sink_failures_abort() {
        let frames = 4096;
        let input: Vec<i16> = (0..frames).map(|i| if i % 64 < 32 { 12000 } else { -12000 }).collect();
        let ogg = crate::audio::encode_ogg_vorbis(&input, 1, 48_000).expect("encodes");
        let mut packets = ogg_packets(&ogg);
        packets.push(vec![1]); // A header marker where Lewton expects audio.
        let mut rebuilt = RebuiltVorbis {
            audio_packets: packets.len() - 3,
            packets,
            ogg,
            header_packets: 3,
            codec_frames: frames,
            last_packet_start: 0,
            frame_count: FrameCount::Valid(frames),
            final_granule: frames,
            first_window_long_to_short: false,
        };
        let mut notes = Vec::new();
        let mut sink = RecordingSink::default();

        assert_eq!(decode_rebuilt_vorbis(&rebuilt, 1, &mut sink, &mut notes), Ok((frames, Some(frames))));
        assert_eq!(sink.resets, 1);
        assert!(notes.iter().any(|note| note.starts_with("decoded with libvorbis: Lewton audio packet")));

        for (mut sink, reason) in [
            (RecordingSink { cancel_after_write: true, ..Default::default() }, "WEM decode cancelled"),
            (RecordingSink { reject_write: true, ..Default::default() }, "sink rejected PCM"),
        ] {
            assert_eq!(decode_rebuilt_vorbis(&rebuilt, 1, &mut sink, &mut Vec::new()), Err(reason.to_owned()));
            assert_eq!(sink.resets, 0);
        }

        rebuilt.first_window_long_to_short = true; // Select libvorbis from the start.
        let mut reference = Vec::new();
        decode_rebuilt_vorbis(&rebuilt, 1, &mut reference, &mut Vec::new()).expect("libvorbis decodes");
        assert_eq!(sink.samples, reference);
    }

    /// Set `BLAM_TEST_WEM=/path/to/file.wem` (extract with the pck/bnk readers
    /// or dump from a .pck). Optionally `BLAM_TEST_WEM_REF=/path/ref.wav` (a
    /// `vgmstream-cli -o ref.wav file.wem`) to check sample parity.
    #[test]
    #[ignore = "needs a .wem; set BLAM_TEST_WEM"]
    fn decodes_wwise_vorbis_wem() {
        let Some(path) = extracted_file("BLAM_TEST_WEM") else { return };
        let wem = std::fs::read(&path).expect("read wem");
        let pcm = decode_wem(&wem).expect("decode wem");
        eprintln!(
            "{}: {} ch, {} Hz, {} frames ({:.3}s)",
            path.display(),
            pcm.channels,
            pcm.sample_rate,
            pcm.frame_count(),
            pcm.duration_secs()
        );
        assert!(pcm.frame_count() > 0);

        if let Some(refpath) = std::env::var_os("BLAM_TEST_WEM_REF").map(PathBuf::from) {
            let wav = std::fs::read(&refpath).expect("read ref wav");
            let ref_frames = ref_wav_frames(&wav);
            let diff = (pcm.frame_count() as i64 - ref_frames as i64).abs();
            eprintln!("ref frames {ref_frames}, ours {}, diff {diff}", pcm.frame_count());
            // Vorbis decoders may differ by a small edge/padding amount.
            assert!(diff <= 2048, "frame count diverges from vgmstream reference");
        }
    }

    /// Sweep every `.wem` in a `.pck` (embedded bank media *and* streamed) and
    /// decode it, tallying hard errors vs zero-frame results by codec.
    /// Reads the Halo 4 kit's `sound/pc/sfxbank.pck` (`BLAM_TEST_H4EK`). This is the broad
    /// coverage check: does the bundled codebook library decode every
    /// codebook-id variant the game uses, with no parse/rebuild errors?
    ///
    /// A handful of ultra-short (<10ms) single-packet sounds legitimately yield
    /// zero PCM frames — a standard Vorbis decoder needs a second packet to
    /// produce overlap-add output; even ww2ogg's own Ogg behaves the same. So
    /// the assertion is "no hard errors", not "every wem has frames".
    #[test]
    #[ignore = "needs the Halo 4 kit; set BLAM_TEST_H4EK"]
    fn sweep_all_embedded_wems() {
        use super::super::bnk::Bnk;
        use super::super::pck::Pck;
        use std::collections::BTreeMap;

        let Some(path) = h4_sfx_pck() else { return };
        let pck = Pck::open(&path).expect("open pck");
        let mut ok = 0usize;
        let mut zero_frame = 0usize;
        let mut errors: BTreeMap<String, usize> = BTreeMap::new();
        let mut total = 0usize;

        let mut decode = |wem: &[u8], errors: &mut BTreeMap<String, usize>| {
            match decode_wem(wem) {
                Ok(pcm) if pcm.frame_count() > 0 => ok += 1,
                Ok(_) => zero_frame += 1,
                Err(e) => {
                    let key = e.split(['(', ':']).next().unwrap_or(&e).trim().to_owned();
                    *errors.entry(key).or_default() += 1;
                }
            }
            total += 1;
        };

        // Embedded media (bank DATA chunks).
        for entry in &pck.banks {
            let bytes = pck.read_entry(entry).expect("read bank");
            let Ok(bnk) = Bnk::parse(bytes) else { continue };
            for (_id, wem) in bnk.embedded_wems() {
                decode(wem, &mut errors);
            }
        }
        // Streamed media (loose .wem in the stream section).
        for entry in &pck.streams {
            let wem = pck.read_entry(entry).expect("read stream");
            decode(&wem, &mut errors);
        }

        eprintln!("decoded {ok}/{total} wem ({zero_frame} zero-frame <10ms blips)");
        for (k, v) in &errors {
            eprintln!("  ERROR [{k}]: {v}");
        }
        assert!(errors.is_empty(), "some wem failed to decode with a hard error");
    }

    fn ref_wav_frames(wav: &[u8]) -> usize {
        // locate `data` chunk, divide by frame size from fmt.
        let mut p = 12;
        let mut channels = 1usize;
        let mut bits = 16usize;
        let mut data_len = 0usize;
        while p + 8 <= wav.len() {
            let id = &wav[p..p + 4];
            let size = u32_at(wav, p + 4, Le).unwrap() as usize;
            let body = p + 8;
            if id == b"fmt " {
                channels = u16_at(wav, body + 2, Le).unwrap() as usize;
                bits = u16_at(wav, body + 14, Le).unwrap() as usize;
            } else if id == b"data" {
                data_len = size;
            }
            p = body + size + (size & 1);
        }
        let frame = channels * (bits / 8).max(1);
        data_len.checked_div(frame).unwrap_or(0)
    }

    /// A RIFF/WAVE from the given chunks, where a chunk's declared size is allowed
    /// to disagree with the bytes that follow it — which is the interesting case,
    /// because `find_chunks` trusts it to walk.
    fn riff(chunks: &[(&str, u32, &[u8])]) -> Vec<u8> {
        let mut out = b"RIFF\x00\x00\x00\x00WAVE".to_vec();
        for (id, declared, body) in chunks {
            out.extend_from_slice(id.as_bytes());
            out.extend_from_slice(&declared.to_le_bytes());
            out.extend_from_slice(body);
            if (*declared as usize) % 2 == 1 {
                out.push(0); // chunks are word-aligned
            }
        }
        let len = (out.len() - 8) as u32;
        out[4..8].copy_from_slice(&len.to_le_bytes());
        out
    }

    /// `decode_wem` reads the codec, the channel count and the sample rate out of
    /// `fmt ` before it knows anything else, and `find_chunks` clamps a chunk to
    /// the file it came from. A bank whose `fmt ` is cut short therefore used to
    /// index past the end of the buffer; the reads need a 16-byte WAVEFORMATEX, so
    /// that is what is asked for.
    #[test]
    fn a_truncated_fmt_chunk_is_reported_rather_than_panicking() {
        for (what, declared, body) in [
            ("cut off mid-header", 16u32, &[0xFEu8, 0xFF, 0x01, 0x00][..]),
            ("declared smaller than a header", 4, &[0u8; 4]),
            ("declared empty", 0, &[]),
        ] {
            // `data` comes first so it is still found: with a lying `fmt ` length
            // the walk would otherwise step past whatever follows it.
            let wem = riff(&[("data", 8, &[0u8; 8]), ("fmt ", declared, body)]);

            let outcome = decode_wem(&wem);

            let reason = outcome.err().unwrap_or_else(|| format!("a fmt chunk {what} decoded"));
            assert!(reason.contains("fmt"), "the failure said something else: {reason}");
        }
    }

    /// The 16-byte floor must not reject the files it exists for: a complete
    /// WAVEFORMATEXTENSIBLE header, decoded from synthetic bytes so no install is
    /// needed to check it.
    #[test]
    fn a_pcm_wem_still_decodes_from_synthetic_bytes() {
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&0xFFFEu16.to_le_bytes()); // codec: WAVEFORMATEXTENSIBLE
        fmt.extend_from_slice(&1u16.to_le_bytes()); // channels
        fmt.extend_from_slice(&44100u32.to_le_bytes()); // sample rate
        fmt.extend_from_slice(&88200u32.to_le_bytes()); // bytes per second
        fmt.extend_from_slice(&2u16.to_le_bytes()); // block align
        fmt.extend_from_slice(&16u16.to_le_bytes()); // bits
        let wem = riff(&[
            ("data", 4, &[0x2c, 0x01, 0xd4, 0xfe]),
            ("fmt ", 16, &fmt),
        ]);

        let pcm = decode_wem(&wem).expect("a complete header decodes");

        assert_eq!(pcm.samples, vec![300i16, -300]);
        assert_eq!(pcm.channels, 1);
        assert_eq!(pcm.sample_rate, 44100);

        // Cut off anywhere, the same file is refused rather than read past.
        for len in 0..wem.len() {
            let _ = decode_wem(&wem[..len]);
        }
        assert!(decode_wem(&wem[..wem.len() - 1]).is_err(), "a fmt chunk one byte short decodes");
    }

    #[test]
    fn a_wem_with_no_channels_is_refused_rather_than_underflowing() {
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&0xFFFFu16.to_le_bytes()); // codec: Wwise-Vorbis
        fmt.extend_from_slice(&0u16.to_le_bytes()); // channels
        fmt.extend_from_slice(&44100u32.to_le_bytes());
        fmt.extend_from_slice(&u32::MAX.to_le_bytes()); // bytes per second
        fmt.resize(0x42, 0);
        let wem = riff(&[("data", 4, &[0u8; 4]), ("fmt ", 0x42, &fmt)]);

        let Err(reason) = decode_wem(&wem) else { panic!("zero channels must be refused") };
        assert!(reason.contains("channel"), "{reason}");
    }

    /// A `smpl` chunk body: the 36-byte sampler header, then one 24-byte
    /// loop per `(start, inclusive end)`.
    fn smpl_body(loops: &[(u32, u32)]) -> Vec<u8> {
        let mut body = vec![0u8; 28];
        body.extend_from_slice(&(loops.len() as u32).to_le_bytes());
        body.extend_from_slice(&0u32.to_le_bytes()); // sampler data
        for (start, last) in loops {
            for field in [0u32, 0, *start, *last, 0, 0] {
                body.extend_from_slice(&field.to_le_bytes());
            }
        }
        body
    }

    /// The chunk's inclusive end becomes an exclusive one, once: H4 WEM
    /// 674980729's `0–79614` is `[0, 79615)`.
    #[test]
    fn a_smpl_loop_end_is_made_exclusive() {
        assert_eq!(smpl_loop_span(&smpl_body(&[(0, 79_614)])), Ok(Some((0, 79_615))));
        assert_eq!(smpl_loop_span(&smpl_body(&[(10, 10)])), Ok(Some((10, 11))));
        assert_eq!(smpl_loop_span(&smpl_body(&[(0, u32::MAX)])), Ok(Some((0, 1 << 32))));
        assert_eq!(smpl_loop_span(&smpl_body(&[])), Ok(None));
        assert!(smpl_loop_span(&smpl_body(&[(5, 4)])).is_err(), "an end before the start");
        let body = smpl_body(&[(0, 3)]);
        // Cut anywhere before the first loop's end field is complete, the
        // chunk is refused rather than read past.
        for len in 0..36 + 16 {
            assert!(smpl_loop_span(&body[..len]).is_err(), "{len} bytes");
        }
    }

    /// A `cue ` chunk body: the count, then 24-byte cue points with the
    /// position as the second DWORD.
    fn cue_body(positions: &[u32]) -> Vec<u8> {
        let mut body = (positions.len() as u32).to_le_bytes().to_vec();
        for (id, position) in positions.iter().enumerate() {
            for field in [id as u32 + 1, *position, u32::from_le_bytes(*b"data"), 0, 0, *position] {
                body.extend_from_slice(&field.to_le_bytes());
            }
        }
        body
    }

    /// marked-seeks.md: English US WEM 187258056's cues (0, 44,100 … at
    /// 44.1 kHz) are read in stored order, positions only; a count past the
    /// chunk keeps the rows present. A PCM WEM addresses every frame.
    #[test]
    fn cue_positions_become_markers_in_stored_order() {
        assert_eq!(cue_positions(&cue_body(&[0, 44_100, 88_200, 132_300, 176_400])), vec![0, 44_100, 88_200, 132_300, 176_400]);
        assert_eq!(cue_positions(&cue_body(&[500, 100])), vec![500, 100]);
        let mut short = cue_body(&[7, 9]);
        short[0] = 5;
        assert_eq!(cue_positions(&short), vec![7, 9]);
        assert!(cue_positions(&[1, 0]).is_empty());
        let wem = riff(&[("fmt ", 16, &pcm_fmt(1)[..16]), ("cue ", 52, &cue_body(&[3, 1])), ("data", 8, &[0u8; 8])]);
        let decoded = decode_wem_media(&wem).expect("decodes");
        assert_eq!(decoded.markers, vec![3, 1]);
        assert_eq!(decoded.seek_anchors, Some(Vec::new()));
    }

    /// h3-stream-retirement.md: a PCM WEM whose `data` chunk declares more
    /// bytes than the file holds decodes what is there, unpadded, and says
    /// it is short of its declared length; a whole one is not.
    #[test]
    fn a_truncated_pcm_wem_is_short_of_its_declared_length() {
        let whole = riff(&[("fmt ", 16, &pcm_fmt(2)[..16]), ("data", 16, &[0u8; 16])]);
        let decoded = decode_wem_media(&whole).expect("decodes");
        assert_eq!(decoded.declared_frames, Some(4));
        assert_eq!(decoded.short_of_declared(), None);
        let cut = riff(&[("fmt ", 16, &pcm_fmt(2)[..16]), ("data", 16, &[0u8; 8])]);
        let decoded = decode_wem_media(&cut).expect("decodes what is there");
        assert_eq!(decoded.pcm.frame_count(), 2);
        assert_eq!(decoded.short_of_declared(), Some((2, 4)));
        assert!(decoded.notes.iter().any(|n| n.contains("short read")), "{:?}", decoded.notes);
    }

    /// streaming.md §4: the seek table is `(u16 sample delta, u16 byte
    /// delta)` rows up to the setup packet; anchors are the running sums,
    /// after frame 0 (WEM 10500590: 4,672 then 8,768).
    #[test]
    fn seek_table_rows_accumulate_into_anchors() {
        let mut data = Vec::new();
        for (samples, bytes) in [(4_672u16, 2_000u16), (4_096, 1_900), (0, 10)] {
            data.extend_from_slice(&samples.to_le_bytes());
            data.extend_from_slice(&bytes.to_le_bytes());
        }
        data.extend_from_slice(&[0xAA; 6]); // the setup packet follows
        let mut notes = Vec::new();
        assert_eq!(vorbis_seek_anchors(&data, 12, &mut notes), Some(vec![0, 4_672, 8_768]));
        assert!(notes.is_empty());
        assert_eq!(vorbis_seek_anchors(&data, 0, &mut notes), None, "no table");
        assert_eq!(vorbis_seek_anchors(&data, 1_000, &mut notes), None, "a table past the data");
        assert_eq!(notes.len(), 1);
        assert_eq!(vorbis_seek_anchors(&data, 6, &mut notes), Some(vec![0, 4_672]));
        assert_eq!(notes.len(), 2, "a partial row is noted");
    }

    fn pcm_fmt(channels: u16) -> Vec<u8> {
        let mut fmt = Vec::new();
        fmt.extend_from_slice(&0xFFFEu16.to_le_bytes());
        fmt.extend_from_slice(&channels.to_le_bytes());
        fmt.extend_from_slice(&48_000u32.to_le_bytes());
        fmt.extend_from_slice(&(96_000 * u32::from(channels)).to_le_bytes());
        fmt.extend_from_slice(&(2 * channels).to_le_bytes());
        fmt.extend_from_slice(&16u16.to_le_bytes());
        fmt
    }

    /// The loop is reported beside the one-shot, which keeps every frame: a
    /// loop one frame shorter than the recording leaves the recording whole.
    #[test]
    fn a_wem_loop_is_kept_beside_the_whole_one_shot() {
        let fmt = pcm_fmt(1);
        let data: Vec<u8> = (1i16..=4).flat_map(|s| s.to_le_bytes()).collect();
        let smpl = smpl_body(&[(0, 2)]);
        let wem = riff(&[("fmt ", 16, &fmt), ("smpl", smpl.len() as u32, &smpl), ("data", 8, &data)]);

        let decoded = decode_wem_media(&wem).expect("decodes");

        assert_eq!(decoded.pcm.samples, vec![1, 2, 3, 4], "the one-shot keeps its last frame");
        assert_eq!(decoded.loop_span, Some((0, 3)));
        assert!(decoded.notes.is_empty(), "{:?}", decoded.notes);
        assert_eq!(decoded.valid_frames, None, "PCM's length is its data");
    }

    /// A loop the PCM cannot play is reported and dropped, not clamped.
    #[test]
    fn a_wem_loop_past_the_recording_is_reported() {
        let fmt = pcm_fmt(2);
        let data = [0u8; 8]; // two stereo frames
        let smpl = smpl_body(&[(0, 2)]);
        let wem = riff(&[("fmt ", 16, &fmt), ("smpl", smpl.len() as u32, &smpl), ("data", 8, &data)]);

        let decoded = decode_wem_media(&wem).expect("decodes");

        assert_eq!(decoded.pcm.frame_count(), 2);
        assert_eq!(decoded.loop_span, None);
        assert!(decoded.notes.iter().any(|n| n.contains("smpl")), "{:?}", decoded.notes);
    }

    /// Every `.wem` in the Halo 4 kit's packages with the given id: streamed
    /// files, then bank-embedded media.
    fn h4_wem(id: u32) -> Option<Vec<u8>> {
        use super::super::bnk::Bnk;
        use super::super::pck::Pck;
        let dir = crate::audio::wwise_package_dir(&crate::audio::test_support::h4_tags()?);
        // The shared packages, then the English (US) language packages
        // (dialogue media lives there).
        let pcks_in = |dir: &std::path::Path| -> Vec<std::path::PathBuf> {
            let mut found: Vec<_> = std::fs::read_dir(dir)
                .map(|entries| entries.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("pck"))).collect())
                .unwrap_or_default();
            found.sort();
            found
        };
        let mut packages = pcks_in(&dir);
        packages.extend(pcks_in(&dir.join("english(us)")));
        for path in &packages {
            // The kit ships 4-byte DLC stubs (`sfxbank_dlc.pck`): skipped,
            // as the runtime's package loader skips them.
            let Ok(pck) = Pck::open(path) else { continue };
            if let Some(entry) = pck.streams.iter().find(|e| e.id == id) {
                return Some(pck.read_entry(entry).expect("read stream"));
            }
        }
        for path in &packages {
            let Ok(pck) = Pck::open(path) else { continue };
            for entry in &pck.banks {
                let Ok(bnk) = Bnk::parse(pck.read_entry(entry).expect("read bank")) else { continue };
                if let Some(wem) = bnk.embedded_wem(id) {
                    return Some(wem.to_vec());
                }
            }
        }
        panic!("WEM {id} is in none of {} packages in {}", packages.len(), dir.display());
    }

    /// Valhalla's ambience, `sfxstream.pck` WEM 828956482: 36 kHz stereo,
    /// 708,479 frames. The zero page positions kept none of the last packet's
    /// 128 frames (708,352); the game keeps 127 of them
    /// (`docs/preview-audio-research/valhalla-decoder.md` in Baboon). Lengths
    /// are exact; sample values match native H4 to one PCM16 unit, which this
    /// test does not measure (no native capture here).
    #[test]
    #[ignore = "needs the Halo 4 kit; set BLAM_TEST_H4EK"]
    fn valhalla_decodes_to_its_declared_length() {
        let Some(wem) = h4_wem(828_956_482) else { return };
        assert_eq!(wem.len(), 298_454, "the research's WEM size");

        let decoded = decode_wem_media(&wem).expect("decode");

        assert_eq!((decoded.pcm.channels, decoded.pcm.sample_rate), (2, 36_000));
        assert_eq!(decoded.valid_frames, Some(708_479));
        assert_eq!(decoded.pcm.frame_count(), 708_479);
        assert!(decoded.notes.is_empty(), "{:?}", decoded.notes);
        let tail = &decoded.pcm.samples[708_352 * 2..];
        assert!(tail.iter().any(|&s| s != 0), "the restored tail is decoded audio, not silence");
    }

    /// The 20-WEM H4 matrix (`docs/preview-audio-research/h4-vorbis-matrix.md`
    /// in Baboon): `(WEM, channels, rate, native frames, smpl span)`. The old
    /// decode lost 6,744 of the 1,339,288 frames; every length must now be
    /// exact, and the three `smpl` loops end one frame before the one-shot.
    #[test]
    #[ignore = "needs the Halo 4 kit; set BLAM_TEST_H4EK"]
    fn the_h4_vorbis_matrix_decodes_to_native_lengths() {
        // (id, channels, rate, frames, loop span)
        type Row = (u32, u16, u32, usize, Option<(u64, u64)>);
        const MATRIX: [Row; 20] = [
            (384_017_362, 1, 48_000, 10_062, None),
            (386_636_610, 1, 48_000, 16_320, None),
            (74_852_465, 2, 48_000, 8_235, None),
            (474_813_428, 2, 36_000, 13_244, None),
            (164_682_282, 1, 32_000, 11_817, None),
            (669_850_680, 1, 22_050, 18_221, None),
            (943_150_943, 2, 16_000, 14_749, None),
            (1_055_974_510, 1, 24_000, 18_425, None),
            (730_333_684, 1, 6_000, 11_083, None),
            (907_308_382, 2, 8_000, 9_684, None),
            (660_951_357, 1, 12_000, 13_232, None),
            (206_324_361, 3, 48_000, 27_771, None),
            (677_705_400, 6, 48_000, 107_827, None),
            (278_064_457, 2, 48_000, 240_849, None),
            (739_991_880, 6, 48_000, 281_504, None),
            (187_258_056, 2, 44_100, 224_232, None),
            (876_947_589, 2, 44_100, 106_487, None),
            (674_980_729, 1, 48_000, 79_616, Some((0, 79_615))),
            (38_662_092, 1, 48_000, 45_546, Some((0, 45_545))),
            (91_893_280, 1, 48_000, 80_384, Some((0, 80_383))),
        ];
        if crate::audio::test_support::h4_tags().is_none() {
            return;
        }
        let mut total = 0usize;
        let mut failures = Vec::new();
        for (id, channels, rate, frames, span) in MATRIX {
            let wem = h4_wem(id).expect("the kit is present");
            let decoded = decode_wem_media(&wem).expect("decode");
            let got = (decoded.pcm.channels, decoded.pcm.sample_rate, decoded.pcm.frame_count(), decoded.loop_span);
            eprintln!("{id}: {got:?} notes {:?}", decoded.notes);
            // A note means a fallback or a repair; the research validated the
            // Lewton packet path on these files, so none is expected.
            if got != (channels, rate, frames, span)
                || decoded.valid_frames != Some(frames as u64)
                || !decoded.notes.is_empty()
            {
                failures.push(format!("{id}: {got:?}, expected {:?}", (channels, rate, frames, span)));
            }
            total += decoded.pcm.frame_count();
        }
        assert!(failures.is_empty(), "{failures:#?}");
        assert_eq!(total, 1_339_288);
    }
}
