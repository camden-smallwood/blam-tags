//! Classic inline sound codecs — Halo 2's `.sound` tags store audio in the tag
//! itself (unlike Halo 3+, which page it out to FMOD banks).
//!
//! H2 remastered audio is one of three codecs, chosen by the tag's
//! `compression` enum (no Ogg pages in any of them):
//!
//! - **Opus** (the majority): `[i16 le len][opus packet]…`, the last
//!   packet's length negated.
//! - **Xbox ADPCM**: fixed `36 * ch`-byte blocks, no length prefix; above
//!   two channels, mono streams interleaved a word at a time.
//! - **None**: raw 16-bit PCM, in either byte order.
//!
//! Each has a decoder and an encoder (`encode_opus`/`encode_opus_chunks`,
//! `encode_xbox_adpcm`, `encode_pcm`). (Halo CE's inline Ogg Vorbis is
//! handled by [`super::vorbis::decode_ogg_vorbis`].)

use super::vorbis::DecodedPcm;
use crate::io::slice::{bytes as slice_at, i16_at};
use crate::io::Endian::Le;

/// Opus is always 48 kHz internally.
const OPUS_SAMPLE_RATE: u32 = 48_000;
/// Max Opus frame at 48 kHz is 120 ms = 5760 samples per channel.
const OPUS_MAX_FRAME: usize = 5760;

/// The libopus channel layout for a stream's channel count, and the count it
/// codes. Opus here is mono or stereo only: interleaved surround fed to a
/// stereo encoder would be chunked and coded as garbage, so it is refused.
fn opus_channels(channels: u16) -> Result<(opus::Channels, usize), String> {
    match channels {
        0 | 1 => Ok((opus::Channels::Mono, 1)),
        2 => Ok((opus::Channels::Stereo, 2)),
        n => Err(format!("opus supports 1 or 2 channels, not {n}; downmix first")),
    }
}

/// Decode a length-prefixed raw Opus stream (H2) to interleaved PCM.
///
/// Layout: `[i16 le len][opus packet]…`, the last packet's length negated.
/// Decoding stops cleanly at the first zero or truncated length; a packet
/// libopus refuses is an error naming the packet, so a stream corrupt partway
/// through is never returned as a silently shorter sound.
pub fn decode_opus(bytes: &[u8], channels: u16) -> Result<DecodedPcm, String> {
    let mut samples = Vec::new();
    let (channels, sample_rate) = decode_opus_into(bytes, channels, &mut samples)?;
    Ok(DecodedPcm { samples, channels, sample_rate })
}

/// Decode a raw H2 Opus stream into the sink, one packet at a time, and return
/// its channel count and sample rate. On error, the sink may hold a prefix.
pub fn decode_opus_into(
    bytes: &[u8],
    channels: u16,
    sink: &mut dyn super::PcmSink,
) -> Result<(u16, u32), String> {
    use opus::Decoder;
    if sink.cancelled() {
        return Err("PCM decode cancelled".to_owned());
    }
    // An Opus packet carries its own mono/stereo flag and a stereo decoder
    // reads both, so a tag claiming more channels (quad) still decodes as
    // stereo rather than failing.
    let (opus_channels, nch) = opus_channels(channels.min(2))?;
    let mut decoder =
        Decoder::new(OPUS_SAMPLE_RATE, opus_channels).map_err(|e| format!("opus init: {e}"))?;

    let mut wrote_samples = false;
    let mut frame = vec![0i16; OPUS_MAX_FRAME * nch];
    let mut pos = 0usize;
    let mut packet = 0usize;
    // The final packet's length is stored negated (`0xffd4` is the last 44
    // bytes), so the prefix is signed. An Opus packet never nears 32 KiB.
    while let Ok(prefix) = i16_at(bytes, pos, Le) {
        let len = usize::from(prefix.unsigned_abs());
        pos += 2;
        let Ok(payload) = slice_at(bytes, pos, len) else {
            break;
        };
        if len == 0 {
            break;
        }
        let decoded = decoder
            .decode(payload, &mut frame[..], false)
            .map_err(|e| format!("opus packet {packet} at byte {}: {e}", pos - 2))?;
        let decoded = frame
            .get(..decoded * nch)
            .ok_or_else(|| format!("opus packet {packet} decoded {decoded} frames, past the buffer"))?;
        if !decoded.is_empty() {
            sink.write(decoded)?;
            wrote_samples = true;
        }
        if sink.cancelled() {
            return Err("PCM decode cancelled".to_owned());
        }
        pos += len;
        packet += 1;
    }
    if !wrote_samples {
        return Err("no opus packets decoded".to_owned());
    }
    Ok((nch as u16, OPUS_SAMPLE_RATE))
}

// Standard IMA/DVI ADPCM tables.
#[rustfmt::skip]
const IMA_STEP: [i32; 89] = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45,
    50, 55, 60, 66, 73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230,
    253, 279, 307, 337, 371, 408, 449, 494, 544, 598, 658, 724, 796, 876, 963,
    1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272, 2499, 2749, 3024, 3327,
    3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493, 10442,
    11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794,
    32767,
];
#[rustfmt::skip]
const IMA_INDEX: [i32; 16] = [-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8];

/// Expand one IMA ADPCM nibble, updating the running predictor + step index.
/// Uses the accumulated-shift delta form (matches vgmstream `std_ima_expand_nibble`
/// / the actual game — this rounds differently than ffmpeg's multiply-then-shift,
/// and the difference compounds into audible divergence if wrong).
#[allow(clippy::indexing_slicing, reason = "every writer keeps the step index in 0..=88, the table's range, and the nibble is four bits")]
fn ima_expand(predictor: &mut i32, index: &mut i32, nibble: u8) -> i16 {
    let step = IMA_STEP[*index as usize];
    let mut delta = step >> 3;
    if nibble & 1 != 0 {
        delta += step >> 2;
    }
    if nibble & 2 != 0 {
        delta += step >> 1;
    }
    if nibble & 4 != 0 {
        delta += step;
    }
    if nibble & 8 != 0 {
        delta = -delta;
    }
    *predictor = (*predictor + delta).clamp(-32768, 32767);
    *index = (*index + IMA_INDEX[nibble as usize]).clamp(0, 88);
    *predictor as i16
}

/// Decode a 1- or 2-channel Xbox IMA stream into per-channel sample buffers.
/// Per `36 * ch`-byte block: a 4-byte header per channel (predictor `le16` =
/// sample 0, step index `le16`), then data interleaved in 4-byte (8-sample)
/// chunks per channel; the last decoded sample per block is dropped. The
/// nibble expansion is vgmstream's (`XBOX`); ffmpeg's `adpcm_ima_xbox` rounds
/// differently (see [`ima_expand`]), so it is not a byte-exact reference.
#[allow(clippy::indexing_slicing, reason = "the state vectors are sized ch and every channel index is below ch")]
fn decode_xbox_pair(bytes: &[u8], ch: usize) -> Vec<Vec<i16>> {
    let block_align = 36 * ch;
    let header_len = 4 * ch;
    let mut per_channel: Vec<Vec<i16>> = vec![Vec::new(); ch];
    for block in bytes.chunks_exact(block_align) {
        let (headers, data) = block.split_at(header_len);
        let mut predictor = vec![0i32; ch];
        let mut index = vec![0i32; ch];
        for (c, &[p0, p1, step, _reserved]) in headers.as_chunks::<4>().0.iter().enumerate() {
            predictor[c] = i16::from_le_bytes([p0, p1]) as i32;
            index[c] = (step as i8 as i32).clamp(0, 88); // step index: signed i8, byte 3 reserved
            per_channel[c].push(predictor[c] as i16);
        }
        // Data runs in 4-byte (8-sample) groups, one per channel in turn.
        for (group, bytes) in data.as_chunks::<4>().0.iter().enumerate() {
            let c = group % ch;
            for &byte in bytes {
                per_channel[c].push(ima_expand(&mut predictor[c], &mut index[c], byte & 0x0f));
                per_channel[c].push(ima_expand(&mut predictor[c], &mut index[c], byte >> 4));
            }
        }
        for channel in &mut per_channel {
            channel.pop();
        }
    }
    per_channel
}

/// Interleave per-channel sample buffers (truncated to the shortest) into a
/// single [`DecodedPcm`].
#[allow(clippy::indexing_slicing, reason = "frames is the shortest channel's length")]
fn interleave(per_channel: &[Vec<i16>], sample_rate: u32) -> Result<DecodedPcm, String> {
    let ch = per_channel.len();
    let frames = per_channel.iter().map(Vec::len).min().unwrap_or(0);
    if frames == 0 {
        return Err("no adpcm blocks decoded".to_owned());
    }
    let mut samples = Vec::with_capacity(frames * ch);
    for i in 0..frames {
        for channel in per_channel {
            samples.push(channel[i]);
        }
    }
    Ok(DecodedPcm {
        samples,
        channels: ch as u16,
        sample_rate,
    })
}

/// Decode a raw Xbox IMA-ADPCM stream (H2 "xbox adpcm", WAV format `0x0069`) to
/// interleaved PCM.
///
/// 1–2 channels are a single Xbox IMA stream (`decode_xbox_pair`). **>2
/// channels** are stored as independent **mono** Xbox-ADPCM streams interleaved
/// one 16-bit **word (2 bytes) at a time**, round-robin per channel — reverse-
/// engineered from H2 `tool.exe` (`import_sounds.cpp`: the multichannel encoder
/// deinterleaves the PCM, ACM-encodes each channel to mono ADPCM, then writes the
/// compressed output back one word per channel). We reverse that: gather each
/// channel's words, decode each as mono, and recombine. `sample_rate` from the tag.
#[allow(clippy::indexing_slicing, reason = "channel_bytes is sized ch and indexed modulo ch")]
pub fn decode_xbox_adpcm(bytes: &[u8], channels: u16, sample_rate: u32) -> Result<DecodedPcm, String> {
    let ch = channels.max(1) as usize;
    if ch <= 2 {
        return interleave(&decode_xbox_pair(bytes, ch), sample_rate);
    }
    let mut channel_bytes: Vec<Vec<u8>> = vec![Vec::new(); ch];
    for (w, word) in bytes.as_chunks::<2>().0.iter().enumerate() {
        channel_bytes[w % ch].extend_from_slice(word);
    }
    let mut per_channel: Vec<Vec<i16>> = Vec::with_capacity(ch);
    for buf in &channel_bytes {
        per_channel.push(decode_xbox_pair(buf, 1).pop().unwrap_or_default());
    }
    interleave(&per_channel, sample_rate)
}

/// Reinterpret raw interleaved 16-bit PCM (H2 "none" compression) as samples.
/// `big_endian` distinguishes the "none (big endian)" vs "none (little endian)"
/// compression enum values.
pub fn decode_pcm(
    bytes: &[u8],
    channels: u16,
    sample_rate: u32,
    big_endian: bool,
) -> Result<DecodedPcm, String> {
    let samples: Vec<i16> = bytes
        .as_chunks::<2>().0.iter()
        .map(|b| {
            if big_endian {
                i16::from_be_bytes(*b)
            } else {
                i16::from_le_bytes(*b)
            }
        })
        .collect();
    if samples.is_empty() {
        return Err("empty pcm".to_owned());
    }
    Ok(DecodedPcm {
        samples,
        channels: channels.max(1),
        sample_rate,
    })
}

/// Samples per channel in every Opus packet Halo 2 stores: 5 ms at 48 kHz. The
/// H2 MCC tool's chunk encoder (`sub_71FDF0`) passes this frame size to
/// `opus_encode`, and its decoder (`sub_71FB90`) calls `opus_decode(.., 240, 0)`
/// and asserts every packet comes back at exactly this many samples, so a
/// longer packet does not decode in the tool.
pub const H2_OPUS_FRAME_SAMPLES: usize = 240;
/// The largest packet the H2 tool lets `opus_encode` write (`sub_71FDF0`).
const H2_OPUS_MAX_PACKET: usize = 3828;
/// PCM bytes per stored chunk: the H2 tool cuts a permutation's 16-bit PCM into
/// runs of this many bytes and encodes each as its own packet run ending in a
/// negated length, carrying the encoder state across (`sub_7200D0`). It is a
/// whole number of frames for mono and stereo alike.
pub const H2_OPUS_CHUNK_PCM_BYTES: usize = 262_080;

/// Encode interleaved 16-bit PCM to H2's length-prefixed Opus stream (inverse of
/// [`decode_opus`]), cut into the chunks the H2 tool stores: each chunk is
/// `[i16 le len][opus packet]…` over [`H2_OPUS_CHUNK_PCM_BYTES`] of PCM, in
/// 240-sample (5 ms) frames, with its last packet's length negated. One encoder
/// codes every chunk, so the chunks are slices of one continuous stream and
/// decode back to back without a click at the cuts. A final partial frame is
/// padded with silence, as the tool rounds a permutation up to whole frames.
/// Input must already be 48 kHz (Opus is always 48 kHz; the extractor writes
/// 48 kHz) and mono or stereo.
#[allow(clippy::indexing_slicing, reason = "a run is a chunk of the frame's length, n is what the encoder wrote into the packet buffer, and the prefix at was pushed a line above")]
pub fn encode_opus_chunks(samples: &[i16], channels: u16) -> Result<Vec<Vec<u8>>, String> {
    use opus::{Application, Encoder};
    let (opus_channels, nch) = opus_channels(channels)?;
    if samples.is_empty() {
        return Err("no samples to encode".to_owned());
    }
    let mut encoder = Encoder::new(OPUS_SAMPLE_RATE, opus_channels, Application::Audio)
        .map_err(|e| format!("opus init: {e}"))?;
    let frame_samples = H2_OPUS_FRAME_SAMPLES * nch;
    let chunk_samples = H2_OPUS_CHUNK_PCM_BYTES / 2;
    let mut packet = vec![0u8; H2_OPUS_MAX_PACKET];
    let mut frame = vec![0i16; frame_samples];
    let mut chunks = Vec::with_capacity(samples.len().div_ceil(chunk_samples));
    for pcm in samples.chunks(chunk_samples) {
        let mut out = Vec::new();
        let mut last_prefix = None;
        for run in pcm.chunks(frame_samples) {
            frame[..run.len()].copy_from_slice(run);
            frame[run.len()..].fill(0);
            let n = encoder
                .encode(&frame, &mut packet)
                .map_err(|e| format!("opus encode: {e}"))?;
            // The packet buffer is 3828 bytes, so a length always fits an `i16`.
            let len = i16::try_from(n).map_err(|_| format!("opus packet of {n} bytes"))?;
            last_prefix = Some((out.len(), len));
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&packet[..n]);
        }
        if let Some((at, len)) = last_prefix {
            out[at..at + 2].copy_from_slice(&(-len).to_le_bytes());
        }
        chunks.push(out);
    }
    Ok(chunks)
}

/// Encode interleaved 16-bit PCM to H2's length-prefixed Opus stream: the
/// chunks of [`encode_opus_chunks`] laid end to end, so every chunk's last
/// packet length is negated, the stream's last one included.
pub fn encode_opus(samples: &[i16], channels: u16) -> Result<Vec<u8>, String> {
    Ok(encode_opus_chunks(samples, channels)?.concat())
}

/// Choose the IMA nibble for `sample` given the running predictor/step, then
/// advance the state via the *same* [`ima_expand`] the decoder uses — so an
/// encode→decode round-trip stays bit-synchronised.
#[allow(clippy::indexing_slicing, reason = "every writer keeps the step index in 0..=88, the table's range")]
fn encode_ima_nibble(predictor: &mut i32, index: &mut i32, sample: i16) -> u8 {
    let step = IMA_STEP[*index as usize];
    let mut diff = sample as i32 - *predictor;
    let mut nibble = 0u8;
    if diff < 0 {
        nibble = 8;
        diff = -diff;
    }
    if diff >= step {
        nibble |= 4;
        diff -= step;
    }
    if diff >= step >> 1 {
        nibble |= 2;
        diff -= step >> 1;
    }
    if diff >= step >> 2 {
        nibble |= 1;
    }
    ima_expand(predictor, index, nibble); // reconstruct exactly as decode does
    nibble
}

/// Encode 1–2 per-channel buffers into an Xbox IMA stream (inverse of
/// [`decode_xbox_pair`]): per `36*ch` block, a 4-byte header/ch (predictor `le16`
/// = the block's first sample, `i8` step index, reserved 0), then 8×(4-byte/ch)
/// data chunks. Each block spans 64 samples/ch (first verbatim + 63 nibbles + 1
/// padding nibble, matching the decoder's drop-last). Step index carries across
/// blocks for quality.
#[allow(clippy::indexing_slicing, reason = "the state vectors are sized ch, every channel index is below ch, sample indices are clamped below frames, and nibble indices stay below 64")]
fn encode_xbox_pair(per_channel: &[Vec<i16>], ch: usize) -> Vec<u8> {
    let frames = per_channel.iter().map(Vec::len).min().unwrap_or(0);
    let mut out = Vec::new();
    let mut predictor = vec![0i32; ch];
    let mut index = vec![0i32; ch];
    let mut start = 0usize;
    while start < frames {
        // Header: predictor = sample 0 (verbatim); step index carries over.
        for c in 0..ch {
            let sample0 = per_channel[c][start];
            predictor[c] = sample0 as i32;
            out.extend_from_slice(&sample0.to_le_bytes());
            out.push(index[c].clamp(0, 88) as u8);
            out.push(0); // reserved
        }
        // 64 nibbles/ch: nibbles 0..62 encode samples start+1..=start+63, 63 = pad.
        let mut nibbles = vec![[0u8; 64]; ch];
        for c in 0..ch {
            for (j, slot) in nibbles[c].iter_mut().enumerate() {
                let sidx = start + 1 + j;
                // Past the end, the last real sample is coded again so the
                // predictor holds there; a literal nibble 0 still adds
                // `step >> 3` per sample and ramps away from it.
                *slot = if j < 63 {
                    let sample = per_channel[c][sidx.min(frames - 1)];
                    encode_ima_nibble(&mut predictor[c], &mut index[c], sample)
                } else {
                    0
                };
            }
        }
        for it in 0..8 {
            // The channel index interleaves into the output frame.
            #[allow(clippy::needless_range_loop)]
            for c in 0..ch {
                for b in 0..4 {
                    let lo = nibbles[c][it * 8 + b * 2] & 0x0f;
                    let hi = nibbles[c][it * 8 + b * 2 + 1] & 0x0f;
                    out.push(lo | (hi << 4));
                }
            }
        }
        start += 64;
    }
    out
}

/// Encode interleaved 16-bit PCM to an Xbox IMA-ADPCM stream (inverse of
/// [`decode_xbox_adpcm`]). 1–2 ch = one interleaved stream; >2 ch = per-channel
/// mono streams interleaved one 16-bit word at a time (matching the decoder).
///
/// The sample rate is carried by the tag, not the ADPCM stream, so it is not
/// an input.
#[allow(clippy::indexing_slicing, reason = "per_channel is sized ch and indexed modulo ch")]
pub fn encode_xbox_adpcm(samples: &[i16], channels: u16) -> Result<Vec<u8>, String> {
    let ch = channels.max(1) as usize;
    if samples.len() < ch {
        return Err("no samples to encode".to_owned());
    }
    let mut per_channel: Vec<Vec<i16>> = vec![Vec::with_capacity(samples.len() / ch); ch];
    for (i, &s) in samples.iter().enumerate() {
        per_channel[i % ch].push(s);
    }
    if ch <= 2 {
        return Ok(encode_xbox_pair(&per_channel, ch));
    }
    // >2 channels: encode each as mono, interleave words round-robin.
    let streams: Vec<Vec<u8>> = per_channel
        .iter()
        .map(|c| encode_xbox_pair(std::slice::from_ref(c), 1))
        .collect();
    let words = streams.iter().map(|s| s.len() / 2).max().unwrap_or(0);
    let mut out = Vec::with_capacity(words * ch * 2);
    for w in 0..words {
        for s in &streams {
            match s.get(w * 2..w * 2 + 2) {
                Some(word) => out.extend_from_slice(word),
                None => out.extend_from_slice(&[0, 0]),
            }
        }
    }
    Ok(out)
}

/// Encode interleaved 16-bit PCM back to raw bytes (inverse of [`decode_pcm`])
/// for H2 "none" compression. `big_endian` matches the tag's compression variant.
pub fn encode_pcm(samples: &[i16], big_endian: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &sample in samples {
        if big_endian {
            out.extend_from_slice(&sample.to_be_bytes());
        } else {
            out.extend_from_slice(&sample.to_le_bytes());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::test_support::{extracted_file, write_wav};

    fn stats(pcm: &DecodedPcm) -> String {
        let s = &pcm.samples;
        if s.is_empty() {
            return "empty".to_owned();
        }
        let ch = pcm.channels.max(1) as usize;
        let rms = (s.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / s.len() as f64).sqrt();
        let full = s.iter().filter(|&&x| (x as i32).abs() > 30000).count() * 100 / s.len();
        // Per-channel zero-crossing rate (channel 0 only) — real audio is smooth
        // (low zcr); noise/garbage alternates sign (~50%).
        let ch0: Vec<i16> = s.iter().step_by(ch).copied().collect();
        let zc = if ch0.len() > 1 {
            ch0.windows(2).filter(|w| (w[0] >= 0) != (w[1] >= 0)).count() * 100 / ch0.len()
        } else {
            0
        };
        // L/R correlation for stereo — real stereo (esp. reflections) is highly
        // correlated (~0.7-0.95); a wrong deinterleave gives ~0.
        let corr = if ch == 2 {
            let (mut sll, mut srr, mut slr) = (0f64, 0f64, 0f64);
            for f in s.as_chunks::<2>().0.iter() {
                let (l, r) = (f[0] as f64, f[1] as f64);
                sll += l * l;
                srr += r * r;
                slr += l * r;
            }
            if sll > 0.0 && srr > 0.0 {
                slr / (sll.sqrt() * srr.sqrt())
            } else {
                0.0
            }
        } else {
            f64::NAN
        };
        format!(
            "{} frames {}ch {}Hz rms={rms:.0} near_full={full}% zcr(ch0)={zc}% L/R_corr={corr:.2}",
            pcm.frame_count(),
            pcm.channels,
            pcm.sample_rate
        )
    }

    /// Try several interpretations of a blob and compare stats to find the right
    /// stereo layout, writing a WAV per guess to the temp folder.
    /// `BLAM_TEST_AUDIO_BLOB=h2_x.bin BLAM_TEST_AUDIO_CODEC=opus|adpcm cargo test debug_blob_interpretations -- --ignored --nocapture`
    #[test]
    #[ignore = "probe: needs a sound blob; set BLAM_TEST_AUDIO_BLOB"]
    fn debug_blob_interpretations() {
        let Some(path) = extracted_file("BLAM_TEST_AUDIO_BLOB") else { return };
        let codec = std::env::var("BLAM_TEST_AUDIO_CODEC").unwrap_or_else(|_| "adpcm".to_owned());
        let bytes = std::fs::read(&path).unwrap();
        let stem = path.file_stem().unwrap().to_str().unwrap();
        let out = |name: String| std::env::temp_dir().join(name).to_string_lossy().into_owned();
        eprintln!("=== {} ({} bytes) codec={codec} ===", path.display(), bytes.len());
        if codec == "opus" {
            for ch in [1u16, 2] {
                if let Ok(pcm) = decode_opus(&bytes, ch) {
                    eprintln!("  opus ch={ch}: {}", stats(&pcm));
                    write_wav(&out(format!("dbg_{stem}_opus{ch}.wav")), &pcm);
                }
            }
        } else {
            for ch in [1u16, 2] {
                if let Ok(pcm) = decode_xbox_adpcm(&bytes, ch, 44_100) {
                    eprintln!("  adpcm ch={ch}: {}", stats(&pcm));
                    write_wav(&out(format!("dbg_{stem}_adpcm{ch}.wav")), &pcm);
                }
            }
            // Hypothesis: decode as mono, then reinterpret the PCM samples as
            // interleaved L,R,R (stereo interleaved at the sample level).
            if let Ok(mono) = decode_xbox_adpcm(&bytes, 1, 44_100) {
                let pcm = DecodedPcm {
                    samples: mono.samples,
                    channels: 2,
                    sample_rate: 44_100,
                };
                eprintln!("  adpcm mono->relabel stereo: {}", stats(&pcm));
                write_wav(&out(format!("dbg_{stem}_relabel.wav")), &pcm);
            }
            // planar hypothesis: first half = L, second half = R (each mono)
            let half = bytes.len() / 2 / 36 * 36; // block-align the split
            if half > 0 {
                let l = decode_xbox_adpcm(&bytes[..half], 1, 44_100);
                let r = decode_xbox_adpcm(&bytes[half..half * 2], 1, 44_100);
                if let (Ok(l), Ok(r)) = (l, r) {
                    let frames = l.frame_count().min(r.frame_count());
                    let mut inter = Vec::with_capacity(frames * 2);
                    for i in 0..frames {
                        inter.push(l.samples[i]);
                        inter.push(r.samples[i]);
                    }
                    let pcm = DecodedPcm { samples: inter, channels: 2, sample_rate: 44_100 };
                    eprintln!("  adpcm PLANAR(L|R): {}", stats(&pcm));
                    write_wav(&out(format!("dbg_{stem}_planar.wav")), &pcm);
                }
            }
        }
    }

    /// Verify the native IMA-Xbox decoder matches a vgmstream (`XBOX`) decode
    /// sample for sample, length included. ffmpeg's `adpcm_ima_xbox` is not a
    /// valid reference: it expands nibbles by multiply-then-shift, which
    /// rounds differently from [`ima_expand`] and compounds. Prep: extract the
    /// blob (h2 dump probe) and decode the reference with `vgmstream-cli -o
    /// ref.wav <wav with fmt 0x0069>`. Env: `BLAM_TEST_ADPCM_BLOB`,
    /// `BLAM_TEST_ADPCM_REF` (16-bit PCM wav), `BLAM_TEST_ADPCM_CH`.
    #[test]
    #[ignore = "needs an Xbox ADPCM blob and its vgmstream decode; set BLAM_TEST_ADPCM_BLOB and BLAM_TEST_ADPCM_REF"]
    fn ima_xbox_matches_vgmstream() {
        let Some(blob) = extracted_file("BLAM_TEST_ADPCM_BLOB") else { return };
        let Some(reff) = extracted_file("BLAM_TEST_ADPCM_REF") else { return };
        let ch: u16 = std::env::var("BLAM_TEST_ADPCM_CH").ok().and_then(|s| s.parse().ok()).unwrap_or(2);
        let bytes = std::fs::read(&blob).unwrap();
        let mine = decode_xbox_adpcm(&bytes, ch, 44_100).unwrap();
        // reference wav: locate the `data` chunk (ffmpeg emits a LIST chunk
        // before it, so the header isn't a fixed 44 bytes), then read i16 LE PCM.
        let ref_bytes = std::fs::read(&reff).unwrap();
        let data_at = ref_bytes
            .windows(4)
            .position(|w| w == b"data")
            .map(|p| p + 8)
            .expect("data chunk");
        let ref_pcm: Vec<i16> = ref_bytes[data_at..]
            .as_chunks::<2>().0.iter()
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect();
        let n = mine.samples.len().min(ref_pcm.len());
        let mut max_diff = 0i32;
        let mut mism = 0usize;
        for i in 0..n {
            let d = (mine.samples[i] as i32 - ref_pcm[i] as i32).abs();
            max_diff = max_diff.max(d);
            if d != 0 {
                mism += 1;
            }
        }
        eprintln!(
            "mine={} ref={} compared={n} mismatches={mism} max_diff={max_diff}",
            mine.samples.len(),
            ref_pcm.len()
        );
        eprintln!("mine[0..12]={:?}", &mine.samples[..12.min(mine.samples.len())]);
        eprintln!("ref [0..12]={:?}", &ref_pcm[..12.min(ref_pcm.len())]);
        assert_eq!(mine.samples.len(), ref_pcm.len(), "decoded length differs from the reference");
        assert_eq!(max_diff, 0, "decode differs from the reference by {max_diff}");
    }

    /// Decode a blob at N channels, downmix to stereo, write a WAV to listen.
    /// The WAV goes to the temp folder.
    /// `BLAM_TEST_AUDIO_BLOB=quad.bin BLAM_TEST_ADPCM_CH=4 cargo test decode_channels_to_wav -- --ignored --nocapture`
    #[test]
    #[ignore = "probe: needs a sound blob; set BLAM_TEST_AUDIO_BLOB"]
    fn decode_channels_to_wav() {
        let Some(blob) = extracted_file("BLAM_TEST_AUDIO_BLOB") else { return };
        let ch: u16 = std::env::var("BLAM_TEST_ADPCM_CH").ok().and_then(|s| s.parse().ok()).unwrap_or(4);
        let bytes = std::fs::read(&blob).unwrap();
        let pcm = decode_xbox_adpcm(&bytes, ch, 44_100).unwrap();
        eprintln!("decoded {}", stats(&pcm));
        let stereo = crate::audio::downmix_to_stereo(&pcm.samples, pcm.channels as usize);
        let out = DecodedPcm { samples: stereo, channels: 2, sample_rate: 44_100 };
        let path = std::env::temp_dir().join("adpcm_ch_mine.wav").to_string_lossy().into_owned();
        write_wav(&path, &out);
        eprintln!("wrote {path} ({})", stats(&out));
    }

    /// Decode a real H2 Xbox-ADPCM blob extracted from a tag, named by
    /// `BLAM_TEST_H2_ADPCM`.
    #[test]
    #[ignore = "needs a Halo 2 ADPCM blob; set BLAM_TEST_H2_ADPCM"]
    fn decode_h2_adpcm_blob() {
        let Some(path) = extracted_file("BLAM_TEST_H2_ADPCM") else { return };
        let bytes = std::fs::read(&path).unwrap();
        let pcm = decode_xbox_adpcm(&bytes, 1, 48_000).expect("decode h2 adpcm");
        eprintln!(
            "H2 adpcm: {} bytes -> {} frames {}ch {}Hz ({:.2}s)",
            bytes.len(),
            pcm.frame_count(),
            pcm.channels,
            pcm.sample_rate,
            pcm.duration_secs()
        );
        assert!(pcm.frame_count() > 0);
    }

    /// Decode a real H2 Opus blob extracted from a tag, named by
    /// `BLAM_TEST_H2_OPUS`. Write it with the Baboon `h2_dump_data_fields`
    /// probe first.
    #[test]
    #[ignore = "needs a Halo 2 Opus blob; set BLAM_TEST_H2_OPUS"]
    fn decode_h2_opus_blob() {
        let Some(path) = extracted_file("BLAM_TEST_H2_OPUS") else { return };
        let bytes = std::fs::read(&path).unwrap();
        let pcm = decode_opus(&bytes, 1).expect("decode h2 opus");
        eprintln!(
            "H2 opus: {} bytes -> {} frames {}ch {}Hz ({:.2}s)",
            bytes.len(),
            pcm.frame_count(),
            pcm.channels,
            pcm.sample_rate,
            pcm.duration_secs()
        );
        assert!(pcm.frame_count() > 0);
    }

    /// `encode_opus` → `decode_opus` reproduces a sine within lossy tolerance
    /// (proves the length-prefixed framing round-trips through libopus).
    #[test]
    fn opus_encode_decode_roundtrip() {
        // 1 s mono 440 Hz sine at 48 kHz.
        let n = 48_000;
        let input: Vec<i16> = (0..n)
            .map(|i| {
                let t = i as f64 / 48_000.0;
                (( (2.0 * std::f64::consts::PI * 440.0 * t).sin()) * 12000.0) as i16
            })
            .collect();
        let encoded = encode_opus(&input, 1).expect("encode");
        // Framed as [i16 len][packet]…
        assert!(encoded.len() > 4);
        let pcm = decode_opus(&encoded, 1).expect("decode");
        assert_eq!(pcm.channels, 1);
        assert_eq!(pcm.sample_rate, 48_000);
        // Within ~50 ms of the original length (Opus lookahead + frame padding).
        assert!(
            (pcm.samples.len() as i64 - n as i64).abs() < 2400,
            "len {} vs {}",
            pcm.samples.len(),
            n
        );
        // Energy preserved (lossy, so compare RMS, not samples).
        let rms = |s: &[i16]| (s.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / s.len() as f64).sqrt();
        let (a, b) = (rms(&input), rms(&pcm.samples));
        assert!((a - b).abs() / a < 0.2, "rms {a} vs {b}");
    }

    /// Halo 2 stores a stream's last packet length negated (`0xffd4` for the
    /// final 44 bytes). Read unsigned it overran the buffer and the decoder
    /// stopped a packet early; read signed, the last packet decodes too.
    #[test]
    fn opus_last_packet_length_is_negated() {
        let input: Vec<i16> = (0..9_600)
            .map(|i| ((i as f64 * 0.05).sin() * 8000.0) as i16)
            .collect();
        let encoded = encode_opus(&input, 1).expect("encode");

        // Walk the packets: every length but the last is positive, the last
        // is negated, as the tool writes it.
        let mut pos = 0usize;
        let mut prefixes = Vec::new();
        while pos + 2 <= encoded.len() {
            let prefix = i16::from_le_bytes([encoded[pos], encoded[pos + 1]]);
            prefixes.push(prefix);
            pos += 2 + usize::from(prefix.unsigned_abs());
        }
        assert_eq!(pos, encoded.len());
        let (last, rest) = prefixes.split_last().expect("packets");
        assert!(*last < 0, "the encoder must negate the final length");
        assert!(rest.iter().all(|&p| p > 0));

        let pcm = decode_opus(&encoded, 1).expect("decode");
        assert_eq!(
            pcm.frame_count(),
            prefixes.len() * H2_OPUS_FRAME_SAMPLES,
            "the negated last packet must still decode"
        );
    }

    /// The H2 tool's decoder hands `opus_decode` room for 240 samples per
    /// channel and nothing more, so every packet the encoder writes has to
    /// decode into exactly that, in mono and stereo, and fit the tool's
    /// 3828-byte packet limit.
    #[test]
    fn every_opus_packet_decodes_at_the_h2_tools_240_samples() {
        for channels in [1u16, 2] {
            let nch = usize::from(channels);
            let input: Vec<i16> = (0..4_800 * nch)
                .map(|i| ((i as f64 * 0.03).sin() * 9000.0) as i16)
                .collect();
            let encoded = encode_opus(&input, channels).expect("encode");
            let layout = if channels == 1 { opus::Channels::Mono } else { opus::Channels::Stereo };
            let mut decoder = opus::Decoder::new(48_000, layout).expect("decoder");
            let mut frame = vec![0i16; H2_OPUS_FRAME_SAMPLES * nch];
            let mut pos = 0usize;
            let mut packets = 0usize;
            while pos + 2 <= encoded.len() {
                let len = usize::from(i16::from_le_bytes([encoded[pos], encoded[pos + 1]]).unsigned_abs());
                assert!(len <= H2_OPUS_MAX_PACKET, "packet {packets} is {len} bytes");
                let packet = &encoded[pos + 2..pos + 2 + len];
                let decoded = decoder.decode(packet, &mut frame, false).expect("a 240-sample decode");
                assert_eq!(decoded, H2_OPUS_FRAME_SAMPLES, "packet {packets} ({channels} ch)");
                pos += 2 + len;
                packets += 1;
            }
            assert_eq!(packets, 4_800 / H2_OPUS_FRAME_SAMPLES);
        }
    }

    /// The tool cuts a permutation's PCM into 262,080-byte chunks, each its own
    /// packet run whose last length is negated. Two seconds of stereo is 384,000
    /// bytes: one full chunk of 273 packets and a remainder of 127.
    #[test]
    fn opus_chunks_cut_the_pcm_where_the_h2_tool_does() {
        let input: Vec<i16> = (0..96_000 * 2)
            .map(|i| ((i as f64 * 0.02).sin() * 7000.0) as i16)
            .collect();
        let chunks = encode_opus_chunks(&input, 2).expect("encode");
        let packet_lengths = |chunk: &[u8]| {
            let mut pos = 0usize;
            let mut lengths = Vec::new();
            while pos + 2 <= chunk.len() {
                let prefix = i16::from_le_bytes([chunk[pos], chunk[pos + 1]]);
                lengths.push(prefix);
                pos += 2 + usize::from(prefix.unsigned_abs());
            }
            assert_eq!(pos, chunk.len());
            lengths
        };
        let counts: Vec<usize> = chunks
            .iter()
            .map(|chunk| {
                let lengths = packet_lengths(chunk);
                let (last, rest) = lengths.split_last().expect("packets");
                assert!(*last < 0, "every chunk ends in a negated length");
                assert!(rest.iter().all(|&p| p > 0));
                lengths.len()
            })
            .collect();
        assert_eq!(counts, [273, 127]);
        assert_eq!(encode_opus(&input, 2).expect("encode"), chunks.concat());
    }

    #[test]
    fn opus_refuses_more_than_two_channels_rather_than_coding_them_as_stereo() {
        let input = vec![0i16; 960 * 6];
        assert!(encode_opus(&input, 6).is_err());
    }

    #[test]
    fn a_corrupt_opus_packet_midstream_is_an_error_not_a_short_sound() {
        let input: Vec<i16> = (0..9_600)
            .map(|i| ((i as f64 * 0.05).sin() * 8000.0) as i16)
            .collect();
        let encoded = encode_opus(&input, 1).expect("encode");
        let first = usize::from(i16::from_le_bytes([encoded[0], encoded[1]]).unsigned_abs());
        // Keep the first packet, then a one-byte code-3 packet missing its
        // frame-count byte, which libopus refuses, then the rest.
        let mut corrupt = encoded[..2 + first].to_vec();
        corrupt.extend_from_slice(&1i16.to_le_bytes());
        corrupt.push(0x03);
        corrupt.extend_from_slice(&encoded[2 + first..]);
        let Err(error) = decode_opus(&corrupt, 1) else { panic!("the bad packet must surface") };
        assert!(error.contains("packet 1"), "{error}");
    }

    #[test]
    fn opus_sink_can_cancel_after_one_packet() {
        #[derive(Default)]
        struct FirstPacket(Vec<i16>);

        impl super::super::PcmSink for FirstPacket {
            fn write(&mut self, samples: &[i16]) -> Result<(), String> {
                assert!(self.0.is_empty());
                self.0.extend_from_slice(samples);
                Ok(())
            }

            fn reset(&mut self) -> Result<(), String> {
                self.0.clear();
                Ok(())
            }

            fn cancelled(&self) -> bool {
                !self.0.is_empty()
            }
        }

        let input: Vec<i16> = (0..9_600)
            .map(|i| ((i as f64 * 0.05).sin() * 8000.0) as i16)
            .collect();
        let encoded = encode_opus(&input, 1).expect("encode");
        let mut sink = FirstPacket::default();
        let error = decode_opus_into(&encoded, 1, &mut sink).expect_err("cancelled after writing");
        assert!(error.contains("cancelled"), "{error}");
        let pcm = decode_opus(&encoded, 1).expect("decode");
        assert!(!sink.0.is_empty());
        assert!(sink.0.len() < pcm.samples.len());
        assert_eq!(sink.0, pcm.samples[..sink.0.len()]);
    }

    #[test]
    fn four_channel_xbox_adpcm_round_trips_each_channel_in_place() {
        let frames = 2048;
        let amplitudes = [12_000.0, 6_000.0, 3_000.0, 1_500.0];
        let mut input = Vec::with_capacity(frames * 4);
        for i in 0..frames {
            let s = (2.0 * std::f64::consts::PI * 250.0 * i as f64 / 22_050.0).sin();
            for a in amplitudes {
                input.push((s * a) as i16);
            }
        }
        let enc = encode_xbox_adpcm(&input, 4).expect("encode");
        let pcm = decode_xbox_adpcm(&enc, 4, 22_050).expect("decode");
        assert_eq!(pcm.channels, 4);
        let rms = |c: usize, s: &[i16]| {
            let v: Vec<f64> = s.iter().skip(c).step_by(4).take(frames).map(|&x| f64::from(x)).collect();
            (v.iter().map(|x| x * x).sum::<f64>() / v.len().max(1) as f64).sqrt()
        };
        for c in 0..4 {
            let (a, b) = (rms(c, &input), rms(c, &pcm.samples));
            assert!((a - b).abs() / a < 0.15, "channel {c}: rms {a} vs {b}");
        }
    }

    #[test]
    fn xbox_adpcm_padding_holds_the_last_sample() {
        // A loud ending drives the step index high, where a literal padding
        // nibble 0 ramps by thousands per sample.
        let frames = 70;
        let input: Vec<i16> = (0..frames).map(|i| if i % 2 == 0 { 20_000 } else { -20_000 }).collect();
        let enc = encode_xbox_adpcm(&input, 1).expect("encode");
        let pcm = decode_xbox_adpcm(&enc, 1, 22_050).expect("decode");
        let held = input[frames - 1];
        assert!(pcm.samples.len() > frames + 16);
        for (i, &s) in pcm.samples.iter().enumerate().skip(frames + 16) {
            assert!(
                (i32::from(s) - i32::from(held)).abs() < 2_000,
                "padding frame {i} drifted to {s} from {held}"
            );
        }
    }

    /// `encode_xbox_adpcm` → `decode_xbox_adpcm` reproduces a sine within IMA
    /// tolerance for mono and stereo (proves block framing + encoder/decoder sync).
    #[test]
    fn xbox_adpcm_encode_decode_roundtrip() {
        let rms = |s: &[i16]| {
            (s.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / s.len().max(1) as f64).sqrt()
        };
        for ch in [1u16, 2] {
            let frames = 4096;
            let mut input = Vec::with_capacity(frames * ch as usize);
            for i in 0..frames {
                let t = i as f64 / 22_050.0;
                let s = ((2.0 * std::f64::consts::PI * 300.0 * t).sin() * 10000.0) as i16;
                for c in 0..ch {
                    input.push(if c == 0 { s } else { s / 2 });
                }
            }
            let enc = encode_xbox_adpcm(&input, ch).expect("encode");
            let pcm = decode_xbox_adpcm(&enc, ch, 22_050).expect("decode");
            assert_eq!(pcm.channels, ch);
            // Length within a block of the original (padding at the tail).
            assert!(
                (pcm.samples.len() as i64 - input.len() as i64).abs() <= 64 * ch as i64,
                "ch{ch}: len {} vs {}",
                pcm.samples.len(),
                input.len()
            );
            let (a, b) = (rms(&input), rms(&pcm.samples));
            assert!((a - b).abs() / a < 0.15, "ch{ch}: rms {a} vs {b}");
            // Per channel too: the right channel is half the left, so a
            // decoder that swapped or mixed them fails here.
            let channel = |s: &[i16], c: usize| -> Vec<i16> {
                s.iter().skip(c).step_by(ch as usize).copied().collect()
            };
            for c in 0..ch as usize {
                let (a, b) = (rms(&channel(&input, c)), rms(&channel(&pcm.samples, c)));
                assert!((a - b).abs() / a < 0.15, "ch{ch} channel {c}: rms {a} vs {b}");
            }
        }
    }

    /// `encode_pcm` is the exact inverse of `decode_pcm` (both endiannesses).
    #[test]
    fn pcm_encode_decode_roundtrip() {
        let samples: Vec<i16> = vec![0, 1, -1, 32767, -32768, 12345, -6789, 100];
        for big_endian in [false, true] {
            let bytes = encode_pcm(&samples, big_endian);
            assert_eq!(bytes.len(), samples.len() * 2);
            let pcm = decode_pcm(&bytes, 2, 44_100, big_endian).unwrap();
            assert_eq!(pcm.samples, samples, "big_endian={big_endian}");
        }
    }
}
