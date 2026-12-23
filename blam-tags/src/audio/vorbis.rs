//! FMOD-Vorbis → PCM decoding for FSB5 subsounds.
//!
//! FMOD strips the Vorbis *setup* header (codebooks/floors/residues) from
//! each subsound and references it by a CRC32; the shared setup packets are
//! de-duplicated in FMOD's `VorbisCodecSetups[]` table, which we extracted
//! into a bundled blob (see `tools/extract_vorbis_books.py`). Each packet is
//! a stock libVorbis 1.3.2 setup header, so once we look it up by CRC32 and
//! synthesize the (trivial) identification header, a standard
//! Vorbis decoder (`lewton`) decodes the audio packets directly. No comment
//! header is built: `read_audio_packet` needs only identification + setup.
//!
//! On disk each subsound's data is a flat sequence of audio packets, each
//! prefixed by a little-endian `u16` length (FMOD's "V1" framing — no Ogg
//! pages). FMOD's fixed blocksizes are 256 (short) and 2048 (long).
//!
//! The file also holds what every decoder here shares: [`DecodedPcm`] and
//! [`downmix_to_stereo`]; the complete-Ogg decode [`decode_ogg_vorbis`] (Halo
//! CE's inline blobs and rebuilt Wwise streams), which tries `lewton` and
//! falls back to libvorbis (`vorbis_rs`) when lewton errors or panics, and
//! trims to the stream's final granule where it states one; Halo CE's linked
//! streams, crosslapped at every join as `ov_crosslap` does
//! ([`decode_ogg_vorbis_chain`], [`crosslap_interleaved`]); and the aoTuV encoder [`encode_ogg_vorbis`].

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::io::slice::{bytes, bytes_at, u16_at, u32_at, u64_at, u8_at};
use crate::io::Endian::Le;

use lewton::audio::{read_audio_packet, read_audio_packet_generic, PreviousWindowRight};
use lewton::header::{read_header_ident, read_header_setup, IdentHeader, SetupHeader};

/// Blocksize exponents: short = 256 (2^8), long = 2048 (2^11).
const BLOCKSIZE_BYTE: u8 = 0x08 | (0x0B << 4);

/// Bundled, de-duplicated Vorbis setup table (CRC32 → setup packet),
/// generated from FMOD's `fmod_codec_fsbvorbis_books.cpp`.
static BOOKS_BLOB: &[u8] = include_bytes!("vorbis_books.bin");

fn books() -> &'static HashMap<u32, &'static [u8]> {
    static BOOKS: OnceLock<HashMap<u32, &'static [u8]>> = OnceLock::new();
    BOOKS.get_or_init(|| {
        let mut map = HashMap::new();
        let b = BOOKS_BLOB;
        let (Ok(b"VBK1"), Ok(count)) = (bytes_at::<4>(b, 0).as_ref(), u32_at(b, 4, Le)) else {
            log::error!("[audio] vorbis_books.bin: bad magic");
            return map;
        };
        let mut pos = 8;
        for _ in 0..count {
            let (Ok(hash), Ok(len)) = (u32_at(b, pos, Le), u32_at(b, pos + 4, Le)) else {
                break;
            };
            let len = len as usize;
            pos += 8;
            let Ok(setup) = bytes(b, pos, len) else {
                break;
            };
            map.insert(hash, setup);
            pos += len;
        }
        map
    })
}

/// Synthesize the Vorbis identification header packet.
fn ident_packet(channels: u8, sample_rate: u32) -> Vec<u8> {
    let mut v = Vec::with_capacity(30);
    v.push(0x01);
    v.extend_from_slice(b"vorbis");
    v.extend_from_slice(&0u32.to_le_bytes()); // vorbis_version
    v.push(channels);
    v.extend_from_slice(&sample_rate.to_le_bytes());
    v.extend_from_slice(&0i32.to_le_bytes()); // bitrate_maximum
    v.extend_from_slice(&0i32.to_le_bytes()); // bitrate_nominal
    v.extend_from_slice(&0i32.to_le_bytes()); // bitrate_minimum
    v.push(BLOCKSIZE_BYTE);
    v.push(0x01); // framing bit
    v
}


/// Decoded PCM: interleaved 16-bit samples plus stream parameters.
///
/// **Channel order is always WAVE/SMPTE order**, whatever the codec: FL, FR,
/// C, LFE, BL, BR, then SL, SR (the order of the WAVEFORMATEXTENSIBLE channel
/// mask bits, which WAV files and players expect). For 3 channels that is FL,
/// FR, C; for 5, FL, FR, C, BL, BR. Vorbis stores its channels in its own
/// order (C second), so every Vorbis decoder here remaps through
/// [`vorbis_to_wave_order`] before returning; the PCM and ADPCM paths are WAVE
/// order already. [`downmix_to_stereo`] and anything that writes a WAV can rely
/// on it.
#[derive(Debug, Clone)]
pub struct DecodedPcm {
    pub samples: Vec<i16>,
    pub channels: u16,
    pub sample_rate: u32,
}

impl DecodedPcm {
    /// Number of per-channel sample frames.
    pub fn frame_count(&self) -> usize {
        if self.channels == 0 {
            0
        } else {
            self.samples.len() / self.channels as usize
        }
    }

    pub fn duration_secs(&self) -> f32 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.frame_count() as f32 / self.sample_rate as f32
        }
    }
}

/// Decode one FMOD-Vorbis subsound's compressed bytes to interleaved PCM.
///
/// `data` is the subsound's raw on-disk payload (length-prefixed packets),
/// `setup_hash` selects the shared codebook setup.
///
/// The output is cut to `num_samples` frames, the length FMOD's header gives:
/// the stream is padded to a whole packet, and without the cut nearly every
/// Halo 3 and Reach subsound ran up to 1,024 frames long. 0 leaves it as
/// decoded.
pub fn decode_subsound(
    data: &[u8],
    channels: u32,
    sample_rate: u32,
    setup_hash: u32,
    num_samples: u32,
) -> Result<DecodedPcm, String> {
    let mut samples = Vec::new();
    let (channels, sample_rate) =
        decode_subsound_into(data, channels, sample_rate, setup_hash, num_samples, &mut samples)?;
    Ok(DecodedPcm { samples, channels, sample_rate })
}

/// Emit whole WAVE-order frames as each FMOD packet is decoded.
pub(super) fn decode_subsound_into(
    data: &[u8],
    channels: u32,
    sample_rate: u32,
    setup_hash: u32,
    num_samples: u32,
    sink: &mut dyn super::PcmSink,
) -> Result<(u16, u32), String> {
    if sink.cancelled() {
        return Err("FMOD decode cancelled".into());
    }
    let channels = channels.clamp(1, 8) as u8;

    let setup_bytes = *books()
        .get(&setup_hash)
        .ok_or_else(|| format!("vorbis setup 0x{setup_hash:08x} not in books table"))?;

    let ident: IdentHeader =
        read_header_ident(&ident_packet(channels, sample_rate)).map_err(|e| format!("ident: {e:?}"))?;
    let setup: SetupHeader = read_header_setup(setup_bytes, channels, (8, 11))
        .map_err(|e| format!("setup 0x{setup_hash:08x}: {e:?}"))?;

    let mut pwr = PreviousWindowRight::new();
    let mut interleaved = Vec::new();
    let mut frames_left = if num_samples == 0 { u64::MAX } else { u64::from(num_samples) };
    let mut wrote_pcm = false;
    let mut pos = 0usize;
    let mut packet_index = 0u64;
    let mut failed_packets = 0u64;

    while let Ok(plen) = u16_at(data, pos, Le) {
        if sink.cancelled() {
            return Err("FMOD decode cancelled".into());
        }
        let plen = plen as usize;
        pos += 2;
        if plen == 0 {
            continue;
        }
        let Ok(packet) = bytes(data, pos, plen) else {
            // Truncated trailing packet; stop cleanly.
            break;
        };
        pos += plen;

        let decoded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            read_audio_packet(&ident, &setup, packet, &mut pwr)
        }));
        let Ok(decoded) = decoded else {
            return Err(format!("vorbis packet {packet_index} could not be decoded"));
        };
        match decoded {
            Ok(chans) if frames_left > 0 => {
                let stride = usize::from(channels);
                interleaved.clear();
                interleave_into(&mut interleaved, &chans, stride);
                let frames = frames_left.min((interleaved.len() / stride) as u64);
                if frames > 0 {
                    interleaved.truncate(frames as usize * stride);
                    vorbis_to_wave_order(&mut interleaved, stride);
                    sink.write(&interleaved)?;
                    frames_left -= frames;
                    wrote_pcm = true;
                }
            }
            // Keep decoding after the cap so trailing packet errors are reported.
            Ok(_) => {}
            Err(e) => {
                // The very first packet sometimes yields no usable output;
                // tolerate sporadic errors rather than aborting the line,
                // but count the rest so a damaged stream is reported.
                log::trace!("[audio] vorbis packet {packet_index} error: {e:?}");
                if packet_index > 0 {
                    failed_packets += 1;
                }
            }
        }
        packet_index += 1;
    }
    if failed_packets > 0 {
        log::warn!("[audio] vorbis: {failed_packets} of {packet_index} packets failed to decode; the sound has gaps");
    }

    if sink.cancelled() {
        return Err("FMOD decode cancelled".into());
    }
    if !wrote_pcm {
        return Err("decoded zero PCM samples".into());
    }

    Ok((u16::from(channels), sample_rate))
}

#[cfg(test)]
mod fmod_decode_tests {
    use super::*;

    #[derive(Default)]
    struct Chunks(Vec<Vec<i16>>);

    impl crate::audio::PcmSink for Chunks {
        fn write(&mut self, samples: &[i16]) -> Result<(), String> {
            self.0.push(samples.to_vec());
            Ok(())
        }

        fn reset(&mut self) -> Result<(), String> {
            self.0.clear();
            Ok(())
        }
    }

    #[test]
    fn fmod_emits_whole_packets_with_a_frame_exact_cap() {
        let setup_hash = books()
            .iter()
            .find_map(|(&hash, &setup)| read_header_setup(setup, 2, (8, 11)).ok().map(|_| hash))
            .expect("a bundled setup that accepts stereo");
        // An audio packet in mode zero with both channel floors unused.
        let mut data = [4, 0, 0, 0, 0, 0].repeat(16);
        data.extend_from_slice(&[4, 0, 0]); // An incomplete trailing packet.
        let full = decode_subsound(&data, 2, 48_000, setup_hash, 0).unwrap();
        let mut chunks = Chunks::default();
        let format = decode_subsound_into(&data, 2, 48_000, setup_hash, 1025, &mut chunks).unwrap();

        assert_eq!(format, (2, 48_000));
        assert!(chunks.0.len() > 1);
        assert!(chunks.0.iter().all(|chunk| !chunk.is_empty() && chunk.len() % 2 == 0));
        assert_eq!(chunks.0.last().unwrap().len(), 2, "the cap cuts the last packet to one frame");
        assert!(full.frame_count() > 1025);
        assert_eq!(chunks.0.concat().as_slice(), &full.samples[..2050]);
    }
}

/// Interleave per-channel sample columns onto the end of `out`.
fn interleave_into(out: &mut Vec<i16>, chans: &[Vec<i16>], channels: usize) {
    let Some(first) = chans.first() else {
        return;
    };
    let frames = first.len();
    out.reserve(frames * channels);
    for f in 0..frames {
        for c in 0..channels {
            // Fewer decoded channels than declared: duplicate channel 0.
            let src = chans.get(c).unwrap_or(first);
            out.push(src.get(f).copied().unwrap_or(0));
        }
    }
}

/// Where each WAVE-order slot's channel sits in a Vorbis frame, for the channel
/// counts whose orders differ (Vorbis I spec section 4.3.9). Index `w` holds
/// the Vorbis channel that belongs in WAVE slot `w`. 1, 2 and 4 channels are
/// the same in both orders; above 8 Vorbis leaves the order to the
/// application, so nothing is moved.
fn vorbis_slot_for_wave(channels: usize) -> Option<&'static [usize]> {
    match channels {
        // Vorbis FL, C, FR -> WAVE FL, FR, C.
        3 => Some(&[0, 2, 1]),
        // Vorbis FL, C, FR, BL, BR -> WAVE FL, FR, C, BL, BR.
        5 => Some(&[0, 2, 1, 3, 4]),
        // Vorbis FL, C, FR, BL, BR, LFE -> WAVE FL, FR, C, LFE, BL, BR.
        6 => Some(&[0, 2, 1, 5, 3, 4]),
        // Vorbis FL, C, FR, SL, SR, BC, LFE -> WAVE FL, FR, C, LFE, BC, SL, SR.
        7 => Some(&[0, 2, 1, 6, 5, 3, 4]),
        // Vorbis FL, C, FR, SL, SR, BL, BR, LFE -> WAVE FL, FR, C, LFE, BL, BR, SL, SR.
        8 => Some(&[0, 2, 1, 7, 5, 6, 3, 4]),
        _ => None,
    }
}

/// Reorder interleaved Vorbis-order frames into WAVE order, in place.
///
/// The one place the two orders meet: every Vorbis decoder (FMOD, Ogg, rebuilt
/// Wwise-Vorbis) calls it, so [`DecodedPcm`] is WAVE order whatever produced
/// it. A trailing partial frame is left as it is.
#[allow(clippy::indexing_slicing, reason = "vorbis_slot_for_wave answers only for 3 to 8 channels, so a chunk fits the 8-sample frame and every map entry is below channels")]
pub fn vorbis_to_wave_order(samples: &mut [i16], channels: usize) {
    let Some(map) = vorbis_slot_for_wave(channels) else {
        return;
    };
    let mut frame = [0i16; 8];
    for chunk in samples.chunks_exact_mut(channels) {
        frame[..channels].copy_from_slice(chunk);
        for (slot, &source) in chunk.iter_mut().zip(map) {
            *slot = frame[source];
        }
    }
}

/// The inverse of [`vorbis_to_wave_order`]: WAVE-order frames into Vorbis
/// order, for the encoder.
#[allow(clippy::indexing_slicing, reason = "vorbis_slot_for_wave answers only for 3 to 8 channels, so a chunk fits the 8-sample frame and every map entry is below channels")]
fn wave_to_vorbis_order(samples: &mut [i16], channels: usize) {
    let Some(map) = vorbis_slot_for_wave(channels) else {
        return;
    };
    let mut frame = [0i16; 8];
    for chunk in samples.chunks_exact_mut(channels) {
        frame[..channels].copy_from_slice(chunk);
        for (wave, &vorbis) in map.iter().enumerate() {
            chunk[vorbis] = frame[wave];
        }
    }
}

/// Downmix interleaved multi-channel PCM to stereo using ITU-R BS.775
/// coefficients. The input is in WAVE order, as every [`DecodedPcm`] is:
///
/// - 1ch : C
/// - 2ch : L, R  (returned unchanged)
/// - 3ch : FL, FR, C
/// - 4ch : FL, FR, BL, BR
/// - 5ch : FL, FR, C, BL, BR
/// - 6ch : FL, FR, C, LFE, BL, BR
/// - 7ch : FL, FR, C, LFE, BC, SL, SR
/// - 8ch : FL, FR, C, LFE, BL, BR, SL, SR
///
/// The LFE is left out of the fold-down, as BS.775 does. Returns a 2-channel
/// interleaved `Vec<i16>`; with `channels` ≤ 2 the input is returned as-is.
pub fn downmix_to_stereo(samples: &[i16], channels: usize) -> Vec<i16> {
    if channels <= 2 {
        return samples.to_vec();
    }
    let frames = samples.len() / channels;
    let mut out = Vec::with_capacity(frames * 2);

    const S: f32 = 0.707; // sqrt(0.5)

    for f in 0..frames {
        let b = f * channels;
        let get = |c: usize| -> f32 { samples.get(b + c).copied().unwrap_or(0) as f32 };

        let (l, r) = match channels {
            // FL, FR, C
            3 => (get(0) + S * get(2), get(1) + S * get(2)),
            // FL, FR, BL, BR
            4 => (get(0) + S * get(2), get(1) + S * get(3)),
            // FL, FR, C, BL, BR
            5 => (get(0) + S * get(2) + S * get(3), get(1) + S * get(2) + S * get(4)),
            // FL, FR, C, LFE, BL, BR
            6 => (get(0) + S * get(2) + S * get(4), get(1) + S * get(2) + S * get(5)),
            // FL, FR, C, LFE, BC, SL, SR: the back centre goes to both sides.
            7 => (
                get(0) + S * get(2) + S * get(4) + S * get(5),
                get(1) + S * get(2) + S * get(4) + S * get(6),
            ),
            // 8 and above: FL, FR, C, LFE, BL, BR, SL, SR (anything past the
            // eighth has no defined position and is dropped).
            _ => (
                get(0) + S * get(2) + S * get(4) + S * get(6),
                get(1) + S * get(2) + S * get(5) + S * get(7),
            ),
        };

        out.push(l.clamp(i16::MIN as f32, i16::MAX as f32) as i16);
        out.push(r.clamp(i16::MIN as f32, i16::MAX as f32) as i16);
    }
    out
}

/// Validate that the bundled books table loaded.
pub fn books_loaded() -> usize {
    books().len()
}

/// Decode a self-contained Ogg Vorbis stream to interleaved PCM.
///
/// Unlike the FMOD path ([`decode_subsound`]), which reconstructs stripped
/// setup headers, this handles a *complete* `OggS` stream — e.g. a Halo CE
/// `.sound` permutation's inline `samples` blob, which is stored as an ordinary
/// Ogg Vorbis file.
///
/// A Vorbis stream is padded out to a whole packet, and its last page's
/// granule position is its true length; `lewton` leaves the padding in, which
/// in Halo CE's tags is up to 1,020 frames on 2,833 of 7,960 permutations: a
/// fade to silence at the end, a click where a chained permutation continues
/// it, and a dip at a loop point. The output is cut to that length, where the
/// stream states one (Wwise's rebuilt streams carry no granules, and are left
/// as decoded).
///
/// `lewton` panics on a few valid streams (one in Halo CE's kit:
/// `sound/music/spooky1/in.sound`'s second permutation); those, and any it
/// cannot read, are decoded by libvorbis instead.
pub fn decode_ogg_vorbis(bytes: &[u8]) -> Result<DecodedPcm, String> {
    let decoded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| decode_with_lewton(bytes)));
    let mut pcm = match decoded {
        Ok(Ok(pcm)) => pcm,
        Ok(Err(lewton)) => decode_with_libvorbis(bytes).map_err(|libvorbis| format!("{lewton}; {libvorbis}"))?,
        Err(_) => decode_with_libvorbis(bytes)?,
    };
    if let Some(length) = final_granule(bytes) {
        trim_to_granule(&mut pcm.samples, length, usize::from(pcm.channels.max(1)));
    }
    vorbis_to_wave_order(&mut pcm.samples, usize::from(pcm.channels));
    Ok(pcm)
}

/// Cut interleaved samples down to `length` frames. A zero length, or one so
/// large its sample count overflows (a corrupt granule), leaves the samples
/// alone rather than wrapping to a small count and silently dropping audio.
pub(crate) fn trim_to_granule(samples: &mut Vec<i16>, length: u64, channels: usize) {
    if length == 0 {
        return;
    }
    let Some(keep) = usize::try_from(length).ok().and_then(|l| l.checked_mul(channels)) else {
        return;
    };
    if keep < samples.len() {
        samples.truncate(keep);
    }
}

/// The granule position of an Ogg stream's last page: its length in frames.
fn final_granule(bytes: &[u8]) -> Option<u64> {
    let mut at = 0usize;
    let mut granule = None;
    while bytes.len() >= at + 27 && bytes_at::<4>(bytes, at).as_ref() == Ok(b"OggS") {
        granule = Some(u64_at(bytes, at + 6, Le).ok()?);
        let segments = usize::from(u8_at(bytes, at + 26).ok()?);
        let table = bytes.get(at + 27..at + 27 + segments)?;
        at += 27 + segments + table.iter().map(|&b| usize::from(b)).sum::<usize>();
    }
    // `u64::MAX` (-1) marks a page on which no packet ends.
    granule.filter(|&g| g != u64::MAX)
}

/// libvorbis, through `vorbis_rs`: the reference decoder.
fn decode_with_libvorbis(bytes: &[u8]) -> Result<DecodedPcm, String> {
    let mut decoder = vorbis_rs::VorbisDecoder::new(std::io::Cursor::new(bytes))
        .map_err(|e| format!("libvorbis: {e}"))?;
    let channels = u16::from(decoder.channels().get());
    let sample_rate = decoder.sampling_frequency().get();
    let mut samples = Vec::new();
    while let Some(block) = decoder.decode_audio_block().map_err(|e| format!("libvorbis: {e}"))? {
        let planes = block.samples();
        let frames = planes.first().map_or(0, |plane| plane.len());
        for frame in 0..frames {
            for plane in planes {
                let sample = plane.get(frame).copied().unwrap_or(0.0);
                samples.push((sample * 32768.0).round().clamp(-32768.0, 32767.0) as i16);
            }
        }
    }
    Ok(DecodedPcm {
        samples,
        channels,
        sample_rate,
    })
}

fn decode_with_lewton(bytes: &[u8]) -> Result<DecodedPcm, String> {
    use lewton::inside_ogg::OggStreamReader;
    let mut reader = OggStreamReader::new(std::io::Cursor::new(bytes))
        .map_err(|e| format!("ogg header: {e:?}"))?;
    let channels = reader.ident_hdr.audio_channels as u16;
    let sample_rate = reader.ident_hdr.audio_sample_rate;
    let mut samples = Vec::new();
    while let Some(packet) = reader
        .read_dec_packet_itl()
        .map_err(|e| format!("ogg packet: {e:?}"))?
    {
        samples.extend_from_slice(&packet);
    }
    Ok(DecodedPcm {
        samples,
        channels,
        sample_rate,
    })
}

// ---- Linked streams: Halo CE's crosslap ----
//
// Halo CE plays a chained permutation (and a queued continuation) by keeping
// the outgoing libvorbisfile decoder open until the incoming one is opened,
// then calling `ov_crosslap(old, new)` before the first read of the new
// stream (haloce_mcc_tag_test `0x87B590`: `ov_crosslap` at `0x87B68A`, the
// outgoing decoder cleared at `0x87B697`, `ov_read` at `0x87B70C`). Joining
// independently decoded streams changed samples at 75 of 82 measured joins
// (Baboon `docs/preview-audio-research/ce-vorbis.md`).
//
// What `ov_crosslap` does (libvorbisfile `vorbisfile.c`):
// - `_ov_getlap(vf1)`: the next `n1 = blocksize_0(vf1) / 2` frames the
//   outgoing stream would produce past where it was read to: first any
//   decoded frames beyond its final granule (the end trim), then
//   `vorbis_synthesis_lapout`, the last block's windowed right half that a
//   following block would have overlapped (zero past it).
// - `_ov_initprime(vf2)` + `vorbis_synthesis_lapout(vf2)`: the incoming
//   stream's first output frames.
// - `_ov_splice`: over `n = min(n1, n2)` frames, with `w` the short-block
//   window slope of the smaller blocksize, `d[i] = d[i]·w[i]² + s[i]·(1 −
//   w[i]²)`; channels the outgoing stream lacks are faded in from zero.
// Nothing is added or removed: the incoming stream keeps its length.
//
// Lewton keeps the last block's right half private, so the outgoing tail is
// read by decoding one synthetic silent packet after the stream's last
// packet: every floor unused, so the block is zero and its output is the
// previous block's right half under its falling window, which is exactly
// the lap-out libvorbis exposes.

/// The state a Vorbis stream hands the next one in a crosslap
/// (`ov_crosslap`'s `vf1`/`vf2` sides).
#[derive(Debug, Clone, PartialEq)]
pub struct VorbisLap {
    pub channels: u16,
    /// Half the short blocksize (libvorbis `vorbis_info_blocksize(vi, 0) >>
    /// 1`) of the first stream, the side a predecessor crosslaps into: the
    /// incoming `n2` of `ov_crosslap`.
    pub head_half_short: usize,
    /// Half the short blocksize of the last stream, whose [`Self::tail`]
    /// this is: the outgoing `n1`.
    pub half_short: usize,
    /// The `half_short` frames the stream would produce after its last
    /// frame (its end trim, then the last block's windowed right half),
    /// interleaved in WAVE order at full scale (±1.0). Empty when the decoder
    /// could not provide them (a stream libvorbis decoded): a join from it
    /// is played without the overlap.
    pub tail: Vec<f32>,
}

impl VorbisLap {
    /// Whether a following stream can be crosslapped from this one.
    pub fn has_tail(&self) -> bool {
        !self.tail.is_empty()
    }
}

/// A chain of complete Ogg Vorbis streams decoded as Halo CE plays them:
/// each join crosslapped ([`decode_ogg_vorbis_chain`]).
#[derive(Debug, Clone)]
pub struct VorbisChain {
    /// Every stream's PCM in order, each cut to its final granule, WAVE
    /// order; the first frames of every stream after the first carry the
    /// overlap. [`decode_ogg_vorbis_chain_into`] leaves the samples empty.
    pub pcm: DecodedPcm,
    /// Joins that were crosslapped.
    pub lapped_joins: usize,
    /// Joins played back to back without the overlap, and why.
    pub plain_joins: Vec<String>,
    /// The chain's crosslap state: its first stream's short half (to be
    /// crosslapped in after another recording) and its last stream's tail
    /// (for a queued continuation after it).
    pub lap: VorbisLap,
}

/// One stream decoded for a chain: Vorbis-order planes at full scale.
struct LappedStream {
    planes: Vec<Vec<f32>>,
    channels: u16,
    sample_rate: u32,
    half_short: usize,
    /// `half_short` frames per plane, Vorbis order; `None` when unknown.
    tail: Option<Vec<Vec<f32>>>,
    /// Decoded by libvorbis (rounded to `i16`) rather than Lewton
    /// (truncated, as [`decode_ogg_vorbis`]'s Lewton path does).
    libvorbis: bool,
}

/// Decode `pieces`, complete Ogg Vorbis streams played one after another
/// (a Halo CE chain: `split long sound into permutations` and each
/// permutation's `next permutation index`), crosslapping every join as
/// `ov_crosslap` does (see the section notes above). Each stream is cut to
/// its own final granule, like [`decode_ogg_vorbis`]; nothing is faded or
/// trimmed to approximate the overlap. A stream Lewton cannot decode is
/// decoded by libvorbis and its outgoing join is plain (noted in
/// [`VorbisChain::plain_joins`]). Streams whose channel count or rate
/// differ are an error.
pub fn decode_ogg_vorbis_chain(pieces: &[&[u8]]) -> Result<VorbisChain, String> {
    let mut samples = Vec::new();
    let mut chain = decode_ogg_vorbis_chain_into(pieces, &mut samples)?;
    chain.pcm.samples = samples;
    Ok(chain)
}

/// Decode and crosslap a Halo CE chain, writing interleaved WAVE-order PCM
/// in blocks. The returned chain contains metadata and lap state, with empty
/// `pcm.samples`. On error, the sink may hold a prefix.
pub fn decode_ogg_vorbis_chain_into(
    pieces: &[&[u8]],
    sink: &mut dyn super::PcmSink,
) -> Result<VorbisChain, String> {
    let (first, rest) = pieces.split_first().ok_or("no streams to decode")?;
    let mut stream = decode_lapped(first, sink).map_err(|error| format!("stream 0: {error}"))?;
    let (channels, sample_rate, head_half_short) = (stream.channels, stream.sample_rate, stream.half_short);
    let mut lapped_joins = 0usize;
    let mut plain_joins = Vec::new();
    let mut block = Vec::new();
    let mut rest = rest.iter().enumerate();
    loop {
        write_lapped_stream(&stream, &mut block, sink)?;
        let Some((index, piece)) = rest.next() else { break };
        let index = index + 1;
        let outgoing_tail = stream.tail.take();
        let outgoing_half_short = stream.half_short;
        drop(stream);
        stream = decode_lapped(piece, sink).map_err(|error| format!("stream {index}: {error}"))?;
        if stream.channels != channels || stream.sample_rate != sample_rate {
            return Err(format!(
                "stream {index} is {} ch at {} Hz, the first is {channels} ch at {sample_rate} Hz",
                stream.channels, stream.sample_rate
            ));
        }
        match outgoing_tail {
            Some(tail) => {
                splice(&mut stream.planes, &tail, outgoing_half_short, stream.half_short);
                lapped_joins += 1;
            }
            None => plain_joins.push(format!("join {index}: the outgoing stream's lap-out could not be read (decoded by libvorbis, or its setup modes did not parse)")),
        }
    }
    let lap = VorbisLap {
        channels,
        head_half_short,
        half_short: stream.half_short,
        tail: stream.tail.as_deref().map(wave_order_f32).unwrap_or_default(),
    };
    Ok(VorbisChain {
        pcm: DecodedPcm { samples: Vec::new(), channels, sample_rate },
        lapped_joins,
        plain_joins,
        lap,
    })
}

/// Crosslap the first frames of a decoded clip `head` (interleaved, WAVE
/// order, full scale, `channels` wide; the incoming stream's short half
/// blocksize `half_in`) from the stream `outgoing` played before it: the
/// `ov_crosslap` blend [`decode_ogg_vorbis_chain`] applies inside a chain,
/// for a queued continuation between separately chosen recordings (CE
/// `0x880980` queues the next permutation with its lap flag; the battle1
/// `in` → `loops` joins crosslapped 13 of 13, ce-vorbis.md). Returns
/// whether anything was blended. Channels pair by index: the same counts
/// pair exactly; with different counts, WAVE and Vorbis order agree for
/// one, two and four channels, which is every CE recording.
pub fn crosslap_interleaved(head: &mut [f32], channels: u16, half_in: usize, outgoing: &VorbisLap) -> bool {
    let (ch_in, ch_out) = (usize::from(channels.max(1)), usize::from(outgoing.channels.max(1)));
    if !outgoing.has_tail() || half_in == 0 || outgoing.half_short == 0 {
        return false;
    }
    let n = outgoing.half_short.min(half_in);
    let window = vorbis_window_slope(n);
    for (i, w) in window.iter().enumerate() {
        let wd = w * w;
        let Some(frame) = head.get_mut(i * ch_in..(i + 1) * ch_in) else { break };
        for (j, d) in frame.iter_mut().enumerate() {
            let s = if j < ch_out { outgoing.tail.get(i * ch_out + j).copied().unwrap_or(0.0) } else { 0.0 };
            *d = *d * wd + s * (1.0 - wd);
        }
    }
    true
}

/// `_ov_splice` over Vorbis-order planes: blend the incoming `head`'s first
/// `min(half_out, half_in)` frames with the outgoing `tail`.
fn splice(head: &mut [Vec<f32>], tail: &[Vec<f32>], half_out: usize, half_in: usize) {
    let n = half_out.min(half_in);
    let window = vorbis_window_slope(n);
    for (j, plane) in head.iter_mut().enumerate() {
        let source = tail.get(j);
        for (i, (d, w)) in plane.iter_mut().zip(&window).enumerate() {
            let wd = w * w;
            let s = source.and_then(|s| s.get(i)).copied().unwrap_or(0.0);
            *d = *d * wd + s * (1.0 - wd);
        }
    }
}

/// The rising half of the Vorbis power-complementary window over `n`
/// frames (libvorbis `window.c`: `sin(π/2 · sin²((i + ½)/n · π/2))`), the
/// slope `vorbis_window(vd, 0)` returns for a short block of `2n`.
fn vorbis_window_slope(n: usize) -> Vec<f32> {
    let half_pi = std::f64::consts::FRAC_PI_2;
    (0..n)
        .map(|i| {
            let x = ((i as f64 + 0.5) / n as f64 * half_pi).sin();
            (half_pi * x * x).sin() as f32
        })
        .collect()
}

/// Append planes to `out` as interleaved `i16`: Lewton's conversion
/// (truncation, as [`decode_ogg_vorbis`] gets from Lewton) or the libvorbis
/// path's rounding.
fn interleave_planes_into(
    out: &mut Vec<i16>,
    planes: &[Vec<f32>],
    frames: std::ops::Range<usize>,
    width: usize,
    rounded: bool,
) {
    use lewton::samples::Sample;
    out.reserve(frames.len() * width);
    for frame in frames {
        for channel in 0..width {
            let value = planes.get(channel).and_then(|plane| plane.get(frame)).copied().unwrap_or(0.0);
            out.push(if rounded { (value * 32768.0).round().clamp(-32768.0, 32767.0) as i16 } else { <i16 as Sample>::from_float(value) });
        }
    }
}

fn write_lapped_stream(
    stream: &LappedStream,
    block: &mut Vec<i16>,
    sink: &mut dyn super::PcmSink,
) -> Result<(), String> {
    const BLOCK_FRAMES: usize = 4096;
    let width = usize::from(stream.channels.max(1));
    let frames = stream.planes.first().map_or(0, Vec::len);
    for start in (0..frames).step_by(BLOCK_FRAMES) {
        check_chain_cancelled(sink.cancelled())?;
        let end = start + (frames - start).min(BLOCK_FRAMES);
        block.clear();
        interleave_planes_into(block, &stream.planes, start..end, width, stream.libvorbis);
        vorbis_to_wave_order(block, width);
        sink.write(block)?;
    }
    check_chain_cancelled(sink.cancelled())
}

fn check_chain_cancelled(cancelled: bool) -> Result<(), String> {
    if cancelled {
        return Err("PCM decode cancelled".to_owned());
    }
    Ok(())
}

/// Vorbis-order planes as interleaved WAVE-order `f32`.
fn wave_order_f32(planes: &[Vec<f32>]) -> Vec<f32> {
    let width = planes.len();
    let frames = planes.first().map_or(0, Vec::len);
    let map = vorbis_slot_for_wave(width);
    let mut out = Vec::with_capacity(frames * width);
    for frame in 0..frames {
        for slot in 0..width {
            let source = map.and_then(|m| m.get(slot).copied()).unwrap_or(slot);
            out.push(planes.get(source).and_then(|plane| plane.get(frame)).copied().unwrap_or(0.0));
        }
    }
    out
}

/// Decode one complete Ogg Vorbis stream with its lap state: Lewton over
/// the stream's packets, else libvorbis (no tail).
fn decode_lapped(bytes: &[u8], sink: &dyn super::PcmSink) -> Result<LappedStream, String> {
    let mut cancelled = false;
    let mut check_cancelled = || {
        cancelled |= sink.cancelled();
        check_chain_cancelled(cancelled)
    };
    check_cancelled()?;
    let decoded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        decode_lapped_with_lewton(bytes, &mut check_cancelled)
    }));
    // A cancelled Lewton decode must not start the libvorbis fallback.
    check_cancelled()?;
    match decoded {
        Ok(Ok(stream)) => Ok(stream),
        lewton => {
            let lewton = match lewton {
                Ok(Err(error)) => error,
                _ => "Lewton panicked".to_owned(),
            };
            let decoded = decode_planes_with_libvorbis(bytes, &mut check_cancelled);
            check_cancelled()?;
            decoded.map_err(|libvorbis| format!("{lewton}; {libvorbis}"))
        }
    }
}

/// Lewton's packet API over the stream's packets with one overlap state,
/// cut to the final granule, plus the lap-out tail.
fn decode_lapped_with_lewton(
    bytes: &[u8],
    check_cancelled: &mut impl FnMut() -> Result<(), String>,
) -> Result<LappedStream, String> {
    let packets = ogg_stream_packets(bytes, check_cancelled)?;
    if packets.is_empty() {
        return Err("no Ogg packets".to_owned());
    }
    let (Some(ident_packet), Some(setup_packet)) = (packets.first(), packets.get(2)) else {
        return Err("an Ogg Vorbis stream needs its three header packets".to_owned());
    };
    let ident = read_header_ident(ident_packet).map_err(|e| format!("ident: {e:?}"))?;
    let setup = read_header_setup(setup_packet, ident.audio_channels, (ident.blocksize_0, ident.blocksize_1))
        .map_err(|e| format!("setup: {e:?}"))?;
    let width = usize::from(ident.audio_channels);
    let mut planes: Vec<Vec<f32>> = vec![Vec::new(); width];
    let mut window = PreviousWindowRight::new();
    let mut last_audio: Option<&[u8]> = None;
    for (index, packet) in packets.iter().enumerate().skip(3) {
        check_cancelled()?;
        // libvorbis skips an empty packet (`vorbis_synthesis` reads no audio
        // flag from it).
        if packet.is_empty() {
            continue;
        }
        let decoded: Vec<Vec<f32>> = read_audio_packet_generic(&ident, &setup, packet, &mut window)
            .map_err(|e| format!("audio packet {index}: {e:?}"))?;
        if decoded.len() != width {
            return Err(format!("audio packet {index} returned {} channel planes", decoded.len()));
        }
        for (plane, part) in planes.iter_mut().zip(decoded) {
            plane.extend_from_slice(&part);
        }
        last_audio = Some(packet.as_slice());
    }
    let half_short = (1usize << ident.blocksize_0) >> 1;
    // Frames past the final granule: the start of the lap-out.
    let mut tail: Vec<Vec<f32>> = vec![Vec::new(); width];
    if let Some(length) = final_granule(bytes).filter(|&g| g > 0).and_then(|g| usize::try_from(g).ok()) {
        for (plane, rest) in planes.iter_mut().zip(tail.iter_mut()) {
            if length < plane.len() {
                *rest = plane.split_off(length);
            }
        }
    }
    let lap_out = last_audio.and_then(|last| lap_out_block(&ident, &setup, setup_packet, last, &mut window));
    let tail = match lap_out {
        Some(block) => {
            for (rest, part) in tail.iter_mut().zip(block) {
                rest.extend_from_slice(&part);
                rest.resize(half_short, 0.0);
            }
            Some(tail)
        }
        // Without the last block's half, the end trim alone serves only
        // when it covers the whole lap.
        None if tail.iter().all(|rest| rest.len() >= half_short) => {
            tail.iter_mut().for_each(|rest| rest.truncate(half_short));
            Some(tail)
        }
        None => None,
    };
    Ok(LappedStream {
        planes,
        channels: u16::from(ident.audio_channels),
        sample_rate: ident.audio_sample_rate,
        half_short,
        tail,
        libvorbis: false,
    })
}

/// The last block's right half under its falling window: the output of a
/// silent packet decoded after `last`. The silent block's mode is one whose
/// left window matches the half the last block left (`None` when the setup's
/// modes cannot be read, or Lewton disagrees with the packets as read).
fn lap_out_block(
    ident: &IdentHeader,
    setup: &SetupHeader,
    setup_packet: &[u8],
    last: &[u8],
    window: &mut PreviousWindowRight,
) -> Option<Vec<Vec<f32>>> {
    let modes = setup_mode_blockflags(setup_packet)?;
    let mode_bits = ilog(modes.len().saturating_sub(1) as u32);
    let (bs0, bs1) = (1usize << ident.blocksize_0, 1usize << ident.blocksize_1);
    // The last packet: audio flag, mode, then (long blocks) the previous and
    // next window flags. It leaves a long half only when it is long and says
    // the next block is long.
    let bit = |packet: &[u8], k: usize| packet.get(k / 8).is_some_and(|b| (b >> (k % 8)) & 1 == 1);
    let mode = (0..mode_bits).fold(0usize, |m, j| m | (usize::from(bit(last, 1 + j)) << j));
    let long = *modes.get(mode)?;
    let (previous_long, next_long) = (bit(last, 1 + mode_bits), bit(last, 2 + mode_bits));
    let expected_last = window_span(long, previous_long, next_long, bs0, bs1);
    let counted = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| lewton::audio::get_decoded_sample_count(ident, setup, last))).ok()?.ok()?;
    if counted != expected_last {
        return None;
    }
    let long_half = long && next_long;
    // The silent block: a long mode with the previous-window flag set after
    // a long half; else a short mode, or a long one whose previous flag is
    // clear (both open with a short slope).
    let (silent_mode, silent_long) = if long_half {
        (modes.iter().position(|&l| l)?, true)
    } else {
        match modes.iter().position(|&l| !l) {
            Some(short) => (short, false),
            None => (modes.iter().position(|&l| l)?, true),
        }
    };
    let mut packet = vec![0u8; 64 + usize::from(ident.audio_channels) * 8];
    let mut set = |k: usize| {
        if let Some(byte) = packet.get_mut(k / 8) {
            *byte |= 1 << (k % 8);
        }
    };
    for j in 0..mode_bits {
        if (silent_mode >> j) & 1 == 1 {
            set(1 + j);
        }
    }
    if silent_long {
        if long_half {
            set(1 + mode_bits);
        }
        set(2 + mode_bits);
    }
    let expected_silent = window_span(silent_long, long_half, true, bs0, bs1);
    let counted = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| lewton::audio::get_decoded_sample_count(ident, setup, &packet))).ok()?.ok()?;
    if counted != expected_silent {
        return None;
    }
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| read_audio_packet_generic::<Vec<Vec<f32>>>(ident, setup, &packet, window)))
        .ok()?
        .ok()
}

/// Frames a block returns (Lewton's `right_win_start − left_win_start`):
/// a short block half its size; a long one from its left window start
/// (0 after a long block, `(n − bs0)/4` after a short) to its right window
/// start (`n/2` before a long block, `(3n − bs0)/4` before a short).
fn window_span(long: bool, previous_long: bool, next_long: bool, bs0: usize, bs1: usize) -> usize {
    if !long {
        return bs0 / 2;
    }
    let n = bs1;
    let left = if previous_long { 0 } else { (n - bs0) / 4 };
    let right = if next_long { n / 2 } else { (3 * n - bs0) / 4 };
    right - left
}

/// The number of bits needed to hold `value` (Vorbis `ilog`: `ilog(0) = 0`).
fn ilog(value: u32) -> usize {
    (u32::BITS - value.leading_zeros()) as usize
}

/// Each mode's block flag (`true`: long), read backwards from the end of a
/// setup header: after the last set bit (the framing flag) come the modes,
/// 41 bits each (block flag, window type 0, transform type 0, mapping
/// below 64), preceded by the 6-bit mode count less one. The largest count
/// whose header agrees is taken (FFmpeg `vorbis_parser.c` reads the modes
/// the same way, as the fields before them have no length). `None` when no
/// count agrees.
fn setup_mode_blockflags(setup: &[u8]) -> Option<Vec<bool>> {
    let bit = |k: usize| setup.get(k / 8).map(|b| (b >> (k % 8)) & 1 == 1);
    let field = |start: usize, width: usize| -> Option<u32> {
        (0..width).try_fold(0u32, |value, j| Some(value | (u32::from(bit(start + j)?) << j)))
    };
    let framing = (0..setup.len() * 8).rev().find(|&k| bit(k) == Some(true))?;
    let mut found = None;
    for count in 1..=64usize {
        let Some(start) = framing.checked_sub(41 * count) else { break };
        let is_mode = field(start + 1, 16) == Some(0) && field(start + 17, 16) == Some(0) && field(start + 33, 8).is_some_and(|m| m < 64);
        if !is_mode {
            break;
        }
        if let Some(header) = start.checked_sub(6)
            && field(header, 6).map(|c| c as usize + 1) == Some(count)
        {
            found = Some((count, start));
        }
    }
    let (count, start) = found?;
    (0..count).map(|i| bit(start + 41 * i)).collect()
}

/// The packets of an Ogg stream's first logical bitstream (segment lacing
/// across pages). Stops at the first page that is not whole.
fn ogg_stream_packets(
    bytes: &[u8],
    check_cancelled: &mut impl FnMut() -> Result<(), String>,
) -> Result<Vec<Vec<u8>>, String> {
    let mut packets = Vec::new();
    let mut current = Vec::new();
    let mut serial = None;
    let mut at = 0usize;
    'pages: while let Some(header) = bytes.get(at..at + 27) {
        check_cancelled()?;
        if header.get(..4) != Some(&b"OggS"[..]) {
            break;
        }
        let page_serial = header.get(14..18).and_then(|b| <[u8; 4]>::try_from(b).ok()).map(u32::from_le_bytes);
        let segments = usize::from(header.get(26).copied().unwrap_or(0));
        let Some(table) = bytes.get(at + 27..at + 27 + segments) else { break };
        let ours = *serial.get_or_insert(page_serial) == page_serial;
        let mut body = at + 27 + segments;
        for &lace in table {
            let Some(run) = bytes.get(body..body + usize::from(lace)) else { break 'pages };
            body += usize::from(lace);
            if ours {
                current.extend_from_slice(run);
                if lace < 255 {
                    packets.push(std::mem::take(&mut current));
                }
            }
        }
        at = body;
    }
    Ok(packets)
}

/// libvorbis (through `vorbis_rs`), as planes: it cuts the end to the
/// granule itself. Its lap-out is not exposed, so the stream has no tail.
fn decode_planes_with_libvorbis(
    bytes: &[u8],
    check_cancelled: &mut impl FnMut() -> Result<(), String>,
) -> Result<LappedStream, String> {
    let mut decoder = vorbis_rs::VorbisDecoder::new(std::io::Cursor::new(bytes)).map_err(|e| format!("libvorbis: {e}"))?;
    let channels = decoder.channels().get();
    let sample_rate = decoder.sampling_frequency().get();
    let mut planes: Vec<Vec<f32>> = vec![Vec::new(); usize::from(channels)];
    while let Some(block) = decoder.decode_audio_block().map_err(|e| format!("libvorbis: {e}"))? {
        check_cancelled()?;
        for (plane, part) in planes.iter_mut().zip(block.samples()) {
            plane.extend_from_slice(part);
        }
    }
    // The identification header's blocksize byte (offset 28: short in the
    // low nibble).
    let packets = ogg_stream_packets(bytes, check_cancelled)?;
    let exponent = packets.first().and_then(|ident| ident.get(28)).map_or(8, |b| b & 0x0F);
    Ok(LappedStream {
        planes,
        channels: u16::from(channels),
        sample_rate,
        half_short: (1usize << exponent) >> 1,
        tail: None,
        libvorbis: true,
    })
}

/// Encode interleaved 16-bit PCM to a complete Ogg Vorbis stream (inverse of
/// [`decode_ogg_vorbis`]) for Halo CE's inline `samples` blob. Uses the vendored
/// aoTuV libvorbis encoder (VBR quality-managed default). Produces a standard
/// `OggS` file that CE's runtime + [`decode_ogg_vorbis`] read back.
#[allow(clippy::indexing_slicing, reason = "planar is sized ch and indexed modulo ch, and each block's end is clamped to frames, every plane's length")]
pub fn encode_ogg_vorbis(samples: &[i16], channels: u16, sample_rate: u32) -> Result<Vec<u8>, String> {
    use std::num::{NonZeroU32, NonZeroU8};
    use vorbis_rs::VorbisEncoderBuilder;
    let ch = channels.max(1) as usize;
    if samples.len() < ch {
        return Err("no samples to encode".to_owned());
    }
    let freq = NonZeroU32::new(sample_rate).ok_or("invalid sample rate")?;
    let nch = NonZeroU8::new(ch as u8).ok_or("invalid channel count")?;
    // The input is WAVE order, like every `DecodedPcm`; the stream has to be
    // Vorbis order, or a decode (which remaps back) would move the channels.
    let mut ordered = samples.to_vec();
    wave_to_vorbis_order(&mut ordered, ch);
    // Deinterleave to per-channel f32 in [-1, 1].
    let frames = samples.len() / ch;
    let mut planar: Vec<Vec<f32>> = vec![Vec::with_capacity(frames); ch];
    for (i, &s) in ordered.iter().enumerate() {
        planar[i % ch].push(s as f32 / 32768.0);
    }
    let mut out = Vec::new();
    {
        let mut encoder = VorbisEncoderBuilder::new(freq, nch, &mut out)
            .map_err(|e| format!("vorbis init: {e}"))?
            .build()
            .map_err(|e| format!("vorbis build: {e}"))?;
        let mut start = 0usize;
        while start < frames {
            let end = (start + 8192).min(frames);
            let block: Vec<&[f32]> = planar.iter().map(|c| &c[start..end]).collect();
            encoder
                .encode_audio_block(&block)
                .map_err(|e| format!("vorbis encode: {e}"))?;
            start = end;
        }
        encoder
            .finish()
            .map_err(|e| format!("vorbis finish: {e}"))?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_granule_whose_sample_count_overflows_leaves_the_audio_whole() {
        let mut samples = vec![1i16; 64];
        trim_to_granule(&mut samples, u64::MAX - 1, 2);
        assert_eq!(samples.len(), 64, "a wrapped count must not truncate");
        trim_to_granule(&mut samples, 10, 2);
        assert_eq!(samples.len(), 20, "a sane granule still trims");
    }

    /// `encode_ogg_vorbis` → `decode_ogg_vorbis` reproduces a sine (lossy) with
    /// matching channels/rate and preserved energy, channel by channel. Each
    /// channel carries its own tone at its own level (the right a third of
    /// the left), so a swap or a mix of the channels fails the per-channel
    /// comparison where one RMS over every sample did not.
    #[test]
    fn ogg_vorbis_encode_decode_roundtrip() {
        let level = |c: usize| 9000.0 / (1 + 2 * c) as f64;
        for (ch, rate) in [(1u16, 22_050u32), (2, 44_100)] {
            let nch = usize::from(ch);
            let frames = rate as usize / 2; // 0.5 s
            let mut input = Vec::with_capacity(frames * nch);
            for i in 0..frames {
                let t = i as f64 / rate as f64;
                for c in 0..nch {
                    let tone = 330.0 * (c + 1) as f64;
                    input.push(((2.0 * std::f64::consts::PI * tone * t).sin() * level(c)) as i16);
                }
            }
            let ogg = encode_ogg_vorbis(&input, ch, rate).expect("encode");
            assert!(ogg.starts_with(b"OggS"), "output should be an Ogg stream");
            let pcm = decode_ogg_vorbis(&ogg).expect("decode");
            assert_eq!(pcm.channels, ch);
            assert_eq!(pcm.sample_rate, rate);
            let channel_rms = |s: &[i16], c: usize| {
                let samples: Vec<f64> = s.iter().skip(c).step_by(nch).map(|&x| f64::from(x)).collect();
                (samples.iter().map(|x| x * x).sum::<f64>() / samples.len().max(1) as f64).sqrt()
            };
            for c in 0..nch {
                let (a, b) = (channel_rms(&input, c), channel_rms(&pcm.samples, c));
                assert!(a > 0.0 && (a - b).abs() / a < 0.25, "ch{ch} channel {c}: rms {a} vs {b}");
            }
        }
    }

    /// A stream decodes to the length it states, not to the end of its last
    /// packet. 10,007 frames is no whole number of blocks, so the encoder pads
    /// the final packet; that padding is cut, for one channel and for two.
    #[test]
    fn ogg_vorbis_decodes_to_its_stated_length() {
        for ch in [1u16, 2] {
            let frames = 10_007usize;
            let input: Vec<i16> = (0..frames)
                .flat_map(|i| {
                    let s = ((i as f64 * 330.0 * std::f64::consts::TAU / 44_100.0).sin() * 9000.0) as i16;
                    std::iter::repeat_n(s, usize::from(ch))
                })
                .collect();
            let ogg = encode_ogg_vorbis(&input, ch, 44_100).expect("encode");
            assert_eq!(final_granule(&ogg), Some(frames as u64), "the encoder states the length");
            let pcm = decode_ogg_vorbis(&ogg).expect("decode");
            assert_eq!(pcm.samples.len(), frames * usize::from(ch), "{ch} channel(s)");
        }
    }

    /// Decode a real Halo CE inline Ogg blob, named by `BLAM_TEST_CE_OGG`.
    /// Extract one with:
    /// `blam-tag-shell extract-data --game haloce_mcc <tag> "pitch ranges[0]/permutations[0]/samples" --output ce.ogg`
    #[test]
    #[ignore = "needs a Halo CE Ogg blob; set BLAM_TEST_CE_OGG"]
    fn decode_ce_inline_ogg() {
        let Some(path) = crate::audio::test_support::extracted_file("BLAM_TEST_CE_OGG") else { return };
        let bytes = std::fs::read(&path).unwrap();
        let pcm = decode_ogg_vorbis(&bytes).expect("decode CE ogg");
        eprintln!(
            "CE inline ogg: {} frames {}ch {}Hz",
            pcm.frame_count(),
            pcm.channels,
            pcm.sample_rate
        );
        assert!(pcm.frame_count() > 0);
    }
    use crate::audio::banks::SoundBanks;

    /// A Vorbis 5.1 frame comes out in WAVE order: each distinct channel value
    /// lands in its WAVE slot. Before, the decoders returned Vorbis order and
    /// a WAV written from it had C/FR and BL/LFE swapped.
    #[test]
    fn a_vorbis_six_channel_frame_is_remapped_to_wave_order() {
        // Vorbis order: FL, C, FR, BL, BR, LFE.
        let (fl, c, fr, bl, br, lfe) = (1, 2, 3, 4, 5, 6);
        let mut frames = vec![fl, c, fr, bl, br, lfe, fl, c, fr, bl, br, lfe];
        vorbis_to_wave_order(&mut frames, 6);
        assert_eq!(frames, vec![fl, fr, c, lfe, bl, br, fl, fr, c, lfe, bl, br]);
    }

    #[test]
    fn three_five_seven_and_eight_channel_vorbis_frames_are_remapped_to_wave_order() {
        let mut three = vec![10, 20, 30]; // FL, C, FR
        vorbis_to_wave_order(&mut three, 3);
        assert_eq!(three, vec![10, 30, 20]);
        let mut five = vec![10, 20, 30, 40, 50]; // FL, C, FR, BL, BR
        vorbis_to_wave_order(&mut five, 5);
        assert_eq!(five, vec![10, 30, 20, 40, 50]);
        let mut seven = vec![1, 2, 3, 4, 5, 6, 7]; // FL, C, FR, SL, SR, BC, LFE
        vorbis_to_wave_order(&mut seven, 7);
        assert_eq!(seven, vec![1, 3, 2, 7, 6, 4, 5]);
        let mut eight = vec![1, 2, 3, 4, 5, 6, 7, 8]; // FL, C, FR, SL, SR, BL, BR, LFE
        vorbis_to_wave_order(&mut eight, 8);
        assert_eq!(eight, vec![1, 3, 2, 8, 6, 7, 4, 5]);
        // Quad and stereo are the same in both orders.
        let mut quad = vec![1, 2, 3, 4];
        vorbis_to_wave_order(&mut quad, 4);
        assert_eq!(quad, vec![1, 2, 3, 4]);
    }

    #[test]
    fn the_encoder_order_is_the_inverse_of_the_decoder_order() {
        for channels in 1..=8usize {
            let original: Vec<i16> = (0..channels as i16 * 2).collect();
            let mut round = original.clone();
            wave_to_vorbis_order(&mut round, channels);
            vorbis_to_wave_order(&mut round, channels);
            assert_eq!(round, original, "{channels} channels");
        }
    }

    /// The downmix reads WAVE order: the centre goes equally to both sides,
    /// the LFE to neither, and each back channel to its own side.
    #[test]
    fn a_wave_order_six_channel_frame_downmixes_centre_to_both_sides_and_drops_the_lfe() {
        // WAVE order: FL, FR, C, LFE, BL, BR.
        let centre = downmix_to_stereo(&[0, 0, 10000, 0, 0, 0], 6);
        assert_eq!(centre[0], centre[1], "centre must be split evenly: {centre:?}");
        assert!(centre[0] > 0);
        let lfe = downmix_to_stereo(&[0, 0, 0, 10000, 0, 0], 6);
        assert_eq!(lfe, vec![0, 0], "the LFE is left out of the fold-down");
        let back_left = downmix_to_stereo(&[0, 0, 0, 0, 10000, 0], 6);
        assert!(back_left[0] > 0 && back_left[1] == 0, "{back_left:?}");
        let front = downmix_to_stereo(&[32767, 0, 0, 0, 0, 0], 6);
        assert_eq!(front, vec![32767, 0]);
        // Three channels: FL, FR, C.
        let three = downmix_to_stereo(&[0, 0, 10000], 3);
        assert_eq!(three[0], three[1]);
        assert!(three[0] > 0);
    }

    fn stats(samples: &[i16]) -> (f64, f64) {
        if samples.len() < 2 {
            return (0.0, 0.0);
        }
        let rms = (samples.iter().map(|&s| (s as f64).powi(2)).sum::<f64>()
            / samples.len() as f64)
            .sqrt();
        let mut crossings = 0u64;
        for w in samples.windows(2) {
            if (w[0] >= 0) != (w[1] >= 0) {
                crossings += 1;
            }
        }
        let zcr = crossings as f64 / samples.len() as f64;
        (rms, zcr)
    }

    /// Decode the intro music + foley, assert the multichannel counts are
    /// detected correctly (regression for the FSB5 channel-count chunk), and
    /// write downmixed WAVs to the temp folder for listening. Reads the
    /// Halo 3 kit named by `BLAM_TEST_H3EK`.
    ///
    /// `010la_music_1_3` is 4-channel (quad) and `010la_foley_1_3` is
    /// 6-channel (5.1); both were previously mis-read as mono and decoded to
    /// noise. Per-channel output is bit-identical to vgmstream's reference.
    #[test]
    #[ignore = "needs the Halo 3 kit; set BLAM_TEST_H3EK"]
    fn render_intro_tracks() {
        let Some(root) = crate::test_kits::kit_tags("BLAM_TEST_H3EK") else { return };
        let banks = SoundBanks::open_pc(&root).expect("banks");

        for (label, path, expect_ch) in [
            ("music", "sound\\cinematics\\010_jungle\\010la\\music\\010la_music_1_3", 4),
            ("foley", "sound\\cinematics\\010_jungle\\010la\\foley\\010la_foley_1_3", 6),
        ] {
            let (bi, si) = banks.resolve(path).unwrap();
            let bank = banks.bank(bi);
            let ss = &bank.subsounds[si];
            assert_eq!(
                ss.channels, expect_ch,
                "{label} should be {expect_ch}ch, got {}",
                ss.channels
            );
            let data = bank.read_subsound_data(si).unwrap();
            let pcm = decode_subsound(&data, ss.channels, ss.frequency, ss.setup_hash, ss.num_samples).unwrap();
            assert_eq!(pcm.channels as u32, expect_ch);
            let (mut samples, mut ch) = (pcm.samples.clone(), pcm.channels);
            if ch > 2 {
                samples = downmix_to_stereo(&samples, ch as usize);
                ch = 2;
            }
            let (rms, zcr) = stats(&samples);
            let frames = samples.len() / ch as usize;
            let out = std::env::temp_dir().join(format!("protomorph_{label}.wav"));
            let out = out.to_string_lossy();
            crate::audio::test_support::write_wav(&out, &DecodedPcm { samples, channels: ch, sample_rate: pcm.sample_rate });
            println!(
                "{label}: src {}ch -> stereo {}Hz frames={frames} rms={rms:.0} zcr={zcr:.4} -> {out}",
                expect_ch, pcm.sample_rate
            );
        }
    }
}

#[cfg(test)]
mod fmod_feasibility {
    //! Experiment: FMOD keys Vorbis decoding on a CRC32 of the stored setup and
    //! only decodes setups it already has (mirrored in `vorbis_books.bin`). So
    //! FMOD re-encode needs our encoder's setup to byte-match one of those. This
    //! checks whether any (channels, rate) config reproduces a stored setup.
    //! A probe: it prints what it finds and asserts nothing about it, so it
    //! runs only when asked (`-- --ignored`).
    use super::*;
    use crate::audio::test_support::ogg_packets;

    #[test]
    #[ignore = "probe: prints whether an encoder setup matches a stored FMOD setup"]
    fn encoder_setup_vs_fmod_books() {
        let map = books();
        assert!(!map.is_empty(), "no FMOD setups loaded");
        let mut lens: Vec<usize> = map.values().map(|s| s.len()).collect();
        lens.sort_unstable();
        let (min, max) = (*lens.first().unwrap(), *lens.last().unwrap());
        eprintln!("FMOD stored setups: {} | setup byte-lengths: min {min}, max {max}", map.len());

        let configs = [
            (1u16, 44_100u32),
            (2, 44_100),
            (1, 48_000),
            (2, 48_000),
            (1, 22_050),
            (1, 32_000),
        ];
        let mut any_match = false;
        for (ch, rate) in configs {
            let n = rate as usize;
            let mut inter = Vec::with_capacity(n * ch as usize);
            for i in 0..n {
                let t = i as f64 / rate as f64;
                let s = ((2.0 * std::f64::consts::PI * 440.0 * t).sin() * 9000.0) as i16;
                for _ in 0..ch {
                    inter.push(s);
                }
            }
            let ogg = encode_ogg_vorbis(&inter, ch, rate).expect("encode");
            let packets = ogg_packets(&ogg);
            let setup = &packets[2];
            let body = &setup[7..]; // after 0x05"vorbis"
            let exact = map.values().any(|s| &s[..] == setup.as_slice());
            let body_match = map
                .values()
                .any(|s| &s[..] == body || (s.len() >= 7 && &s[7..] == body));
            any_match |= exact || body_match;
            eprintln!(
                "cfg {ch}ch {rate}Hz: our setup {} bytes | exact_match={exact} body_match={body_match}",
                setup.len()
            );
        }
        eprintln!("ANY FMOD SETUP MATCH: {any_match}");
        assert!(!map.is_empty());
    }
}

#[cfg(test)]
mod crosslap_tests {
    use super::*;

    /// A stereo stream of `frames` frames: a tone per channel at `hertz`.
    fn tone(frames: usize, hertz: f64, level: f64) -> Vec<u8> {
        let input: Vec<i16> = (0..frames)
            .flat_map(|i| {
                let s = ((i as f64 * hertz * std::f64::consts::TAU / 44_100.0).sin() * level) as i16;
                [s, s / 2]
            })
            .collect();
        encode_ogg_vorbis(&input, 2, 44_100).expect("encode")
    }

    #[test]
    fn the_window_slope_is_power_complementary() {
        let w = vorbis_window_slope(128);
        assert_eq!(w.len(), 128);
        for (i, (a, b)) in w.iter().zip(w.iter().rev()).enumerate() {
            let sum = a * a + b * b;
            assert!((sum - 1.0).abs() < 1e-5, "frame {i}: {sum}");
        }
        assert!(w[0] < 0.01 && w[127] > 0.99);
    }

    /// `_ov_splice`: the incoming frames fade in as `w²`, the outgoing tail
    /// out as `1 − w²`, over the smaller half; a channel the tail lacks fades
    /// in from zero; later frames are untouched.
    #[test]
    fn splice_blends_over_the_smaller_half() {
        let mut head = vec![vec![1.0f32; 10], vec![1.0f32; 10]];
        let tail = vec![vec![0.5f32; 8]];
        splice(&mut head, &tail, 8, 4);
        let w = vorbis_window_slope(4);
        for (i, w) in w.iter().enumerate() {
            let wd = w * w;
            assert!((head[0][i] - (wd + 0.5 * (1.0 - wd))).abs() < 1e-6);
            assert!((head[1][i] - wd).abs() < 1e-6);
        }
        assert!(head.iter().all(|plane| plane[4..].iter().all(|&s| s == 1.0)));
    }

    #[test]
    fn block_spans_follow_lewtons_windows() {
        assert_eq!(ilog(0), 0);
        assert_eq!(ilog(1), 1);
        assert_eq!(ilog(2), 2);
        assert_eq!(ilog(3), 2);
        // Short 256, long 2048.
        assert_eq!(window_span(false, false, false, 256, 2048), 128);
        assert_eq!(window_span(true, true, true, 256, 2048), 1024);
        assert_eq!(window_span(true, false, true, 256, 2048), 1024 - 448);
        assert_eq!(window_span(true, true, false, 256, 2048), 1472);
    }

    /// The encoder's setup has a short and a long mode, read back from the
    /// end of the header; Lewton agrees on the block each implies.
    #[test]
    fn setup_modes_are_read_from_the_end() {
        let ogg = tone(20_000, 440.0, 8_000.0);
        let packets = ogg_stream_packets(&ogg, &mut || Ok(())).expect("packets");
        let modes = setup_mode_blockflags(&packets[2]).expect("modes");
        assert_eq!(modes, vec![false, true]);
        let ident = read_header_ident(&packets[0]).unwrap();
        let setup = read_header_setup(&packets[2], ident.audio_channels, (ident.blocksize_0, ident.blocksize_1)).unwrap();
        // A packet of mode 1 with both window flags set: a long block.
        let packet = [0b0000_1110u8, 0, 0, 0];
        let count = lewton::audio::get_decoded_sample_count(&ident, &setup, &packet).unwrap();
        assert_eq!(count, (1usize << ident.blocksize_1) / 2);
    }

    /// A two-stream chain keeps every frame; only the incoming stream's
    /// first `min(n1, n2)` frames change (ce-vorbis.md: the overlap changed
    /// values without shortening playback); the outgoing stream and the
    /// rest of the incoming one decode exactly as alone.
    #[test]
    fn a_chain_keeps_every_frame_and_blends_only_the_lap() {
        let a = tone(30_001, 440.0, 9_000.0);
        let b = tone(25_003, 660.0, 6_000.0);
        let alone_a = decode_ogg_vorbis(&a).unwrap();
        let alone_b = decode_ogg_vorbis(&b).unwrap();
        let chain = decode_ogg_vorbis_chain(&[a.as_slice(), b.as_slice()]).expect("chain");
        assert_eq!(chain.lapped_joins, 1);
        assert!(chain.plain_joins.is_empty());
        assert_eq!(chain.pcm.samples.len(), alone_a.samples.len() + alone_b.samples.len());
        let split = alone_a.samples.len();
        assert_eq!(&chain.pcm.samples[..split], &alone_a.samples[..]);
        let lap = chain.lap.head_half_short.min(chain.lap.half_short) * 2;
        assert!(lap > 0);
        assert_eq!(&chain.pcm.samples[split + lap..], &alone_b.samples[lap..]);
        assert_ne!(&chain.pcm.samples[split..split + lap], &alone_b.samples[..lap], "the overlap changes the join");
        assert_eq!(chain.lap.tail.len(), chain.lap.half_short * 2);
        assert!(chain.lap.tail.iter().any(|&s| s != 0.0), "a tone's lap-out is not silence");
    }

    #[test]
    fn chain_sink_writes_bounded_blocks_and_preserves_lap_metadata() {
        #[derive(Default)]
        struct Blocks {
            samples: Vec<i16>,
            writes: usize,
            cancel_after_first_write: bool,
        }

        impl super::super::PcmSink for Blocks {
            fn write(&mut self, samples: &[i16]) -> Result<(), String> {
                assert!(!samples.is_empty());
                assert!(samples.len() <= 4096 * 2);
                assert_eq!(samples.len() % 2, 0);
                self.samples.extend_from_slice(samples);
                self.writes += 1;
                Ok(())
            }

            fn reset(&mut self) -> Result<(), String> {
                self.samples.clear();
                self.writes = 0;
                Ok(())
            }

            fn cancelled(&self) -> bool {
                self.cancel_after_first_write && self.writes > 0
            }
        }

        let a = tone(12_345, 300.0, 9_000.0);
        let b = tone(10_000, 500.0, 6_000.0);
        let pieces = [a.as_slice(), b.as_slice()];
        let expected = decode_ogg_vorbis_chain(&pieces).expect("collect chain");
        let mut blocks = Blocks::default();
        let actual = decode_ogg_vorbis_chain_into(&pieces, &mut blocks).expect("emit chain");
        assert!(blocks.writes > pieces.len());
        assert_eq!(blocks.samples, expected.pcm.samples);
        assert!(actual.pcm.samples.is_empty());
        assert_eq!(actual.pcm.channels, expected.pcm.channels);
        assert_eq!(actual.pcm.sample_rate, expected.pcm.sample_rate);
        assert_eq!(actual.lapped_joins, 1);
        assert_eq!(actual.plain_joins, expected.plain_joins);
        assert_eq!(actual.lap, expected.lap);

        let mut cancelled = Blocks { cancel_after_first_write: true, ..Blocks::default() };
        let pieces = [a.as_slice(), b"not ogg".as_slice()];
        let error = decode_ogg_vorbis_chain_into(&pieces, &mut cancelled).expect_err("cancelled");
        assert!(error.contains("cancelled"), "{error}");
        assert_eq!(cancelled.writes, 1);
        assert_eq!(cancelled.samples, expected.pcm.samples[..cancelled.samples.len()]);
    }

    /// The blend on a decoded clip (a queued continuation) matches the
    /// chain's, up to the `i16` rounding the clip went through.
    #[test]
    fn crosslap_on_a_decoded_clip_matches_the_chain() {
        let a = tone(12_345, 300.0, 9_000.0);
        let b = tone(10_000, 500.0, 9_000.0);
        let first = decode_ogg_vorbis_chain(&[a.as_slice()]).unwrap();
        let second = decode_ogg_vorbis_chain(&[b.as_slice()]).unwrap();
        let both = decode_ogg_vorbis_chain(&[a.as_slice(), b.as_slice()]).unwrap();
        let mut head: Vec<f32> = second.pcm.samples.iter().map(|&s| f32::from(s) / 32768.0).collect();
        assert!(crosslap_interleaved(&mut head, 2, second.lap.head_half_short, &first.lap));
        let split = first.pcm.samples.len();
        for (i, (&lapped, &chained)) in head.iter().zip(&both.pcm.samples[split..]).enumerate() {
            assert!((lapped * 32768.0 - f32::from(chained)).abs() <= 2.0, "sample {i}: {lapped} vs {chained}");
        }
        // No tail: nothing is blended.
        let silent = VorbisLap { channels: 2, head_half_short: 128, half_short: 128, tail: Vec::new() };
        assert!(!crosslap_interleaved(&mut head, 2, 128, &silent));
    }

    #[test]
    fn a_chain_of_one_stream_decodes_as_the_stream() {
        let a = tone(9_999, 440.0, 9_000.0);
        let chain = decode_ogg_vorbis_chain(&[a.as_slice()]).unwrap();
        assert_eq!(chain.pcm.samples, decode_ogg_vorbis(&a).unwrap().samples);
        assert_eq!(chain.lapped_joins, 0);
        assert!(decode_ogg_vorbis_chain(&[]).is_err());
        assert!(decode_ogg_vorbis_chain(&[&b"not ogg"[..]]).is_err());
    }
}
