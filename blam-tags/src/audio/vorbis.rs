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
//! trims to the stream's final granule where it states one; and the aoTuV encoder [`encode_ogg_vorbis`].

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::io::slice::{bytes, bytes_at, u16_at, u32_at, u64_at, u8_at};
use crate::io::Endian::Le;

use lewton::audio::{read_audio_packet, PreviousWindowRight};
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
    let channels = channels.clamp(1, 8) as u8;

    let setup_bytes = *books()
        .get(&setup_hash)
        .ok_or_else(|| format!("vorbis setup 0x{setup_hash:08x} not in books table"))?;

    let ident: IdentHeader =
        read_header_ident(&ident_packet(channels, sample_rate)).map_err(|e| format!("ident: {e:?}"))?;
    let setup: SetupHeader = read_header_setup(setup_bytes, channels, (8, 11))
        .map_err(|e| format!("setup 0x{setup_hash:08x}: {e:?}"))?;

    let mut pwr = PreviousWindowRight::new();
    let mut out: Vec<i16> = Vec::new();
    let mut pos = 0usize;
    let mut packet_index = 0u64;
    let mut failed_packets = 0u64;

    while let Ok(plen) = u16_at(data, pos, Le) {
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
            Ok(chans) => interleave_into(&mut out, &chans, channels as usize),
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

    if out.is_empty() {
        return Err("decoded zero PCM samples".into());
    }
    if num_samples > 0 {
        out.truncate(num_samples as usize * usize::from(channels));
    }
    vorbis_to_wave_order(&mut out, usize::from(channels));

    Ok(DecodedPcm {
        samples: out,
        channels: channels as u16,
        sample_rate,
    })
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

    /// Decode a real Halo CE inline Ogg blob (skip-if-absent). Extract with:
    /// `blam-tag-shell extract-data --game haloce_mcc <tag> "pitch ranges[0]/permutations[0]/samples" --output /tmp/ce.ogg`
    #[test]
    #[ignore]
    fn decode_ce_inline_ogg() {
        let path = std::env::var("CE_OGG").unwrap_or_else(|_| "/tmp/ce.ogg".to_owned());
        if !std::path::Path::new(&path).exists() {
            eprintln!("skip: no {path}");
            return;
        }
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
    use std::path::PathBuf;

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

    fn write_wav_i16(path: &str, samples: &[i16], channels: u16, rate: u32) {
        use std::io::Write;
        let data_len = (samples.len() * 2) as u32;
        let block_align = channels as u32 * 2;
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(b"RIFF").unwrap();
        f.write_all(&(36 + data_len).to_le_bytes()).unwrap();
        f.write_all(b"WAVEfmt ").unwrap();
        f.write_all(&16u32.to_le_bytes()).unwrap();
        f.write_all(&1u16.to_le_bytes()).unwrap();
        f.write_all(&channels.to_le_bytes()).unwrap();
        f.write_all(&rate.to_le_bytes()).unwrap();
        f.write_all(&(rate * block_align).to_le_bytes()).unwrap();
        f.write_all(&(block_align as u16).to_le_bytes()).unwrap();
        f.write_all(&16u16.to_le_bytes()).unwrap();
        f.write_all(b"data").unwrap();
        f.write_all(&data_len.to_le_bytes()).unwrap();
        for s in samples {
            f.write_all(&s.to_le_bytes()).unwrap();
        }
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
    /// dump downmixed WAVs to /tmp for manual listening.
    ///
    /// `010la_music_1_3` is 4-channel (quad) and `010la_foley_1_3` is
    /// 6-channel (5.1); both were previously mis-read as mono and decoded to
    /// noise. Per-channel output is bit-identical to vgmstream's reference.
    #[test]
    #[ignore]
    fn render_intro_tracks() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("H3EK/tags");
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
            let out = format!("/tmp/protomorph_{label}.wav");
            write_wav_i16(&out, &samples, ch, pcm.sample_rate);
            println!(
                "{label}: src {}ch -> stereo {}Hz frames={} rms={rms:.0} zcr={zcr:.4} -> {out}",
                expect_ch, pcm.sample_rate, samples.len() / ch as usize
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
    use super::*;

    fn ogg_packets(data: &[u8]) -> Vec<Vec<u8>> {
        let mut packets = Vec::new();
        let mut cur = Vec::new();
        let mut pos = 0usize;
        while pos + 27 <= data.len() && &data[pos..pos + 4] == b"OggS" {
            let nsegs = data[pos + 26] as usize;
            if pos + 27 + nsegs > data.len() {
                break;
            }
            let table = &data[pos + 27..pos + 27 + nsegs];
            let mut body = pos + 27 + nsegs;
            for &lace in table {
                let l = lace as usize;
                if body + l > data.len() {
                    return packets;
                }
                cur.extend_from_slice(&data[body..body + l]);
                body += l;
                if lace < 255 {
                    packets.push(std::mem::take(&mut cur));
                }
            }
            pos = body;
        }
        packets
    }

    #[test]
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
