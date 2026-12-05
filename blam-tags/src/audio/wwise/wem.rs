//! Wwise Encoded Media (`.wem`) parsing + decode to interleaved PCM.
//!
//! A `.wem` is a RIFF/WAVE whose `fmt ` codec tag selects the encoding. Halo 4
//! (MCC/PC) uses two:
//! - `0xFFFF` — Wwise-Vorbis (97% of media); rebuilt to standard Ogg by
//!   [`super::ww_vorbis`] and decoded by [`decode_ogg_vorbis`] (lewton, with
//!   a libvorbis fallback).
//! - `0xFFFE` — WAVEFORMATEXTENSIBLE PCM (the rest); interleaved 16-bit.
//!
//! XMA2 / xWMA (`0x0165`/`0x0166`) do not appear in the MCC repackage, so they
//! are reported as unsupported rather than decoded.

use super::super::vorbis::{decode_ogg_vorbis, trim_to_granule, DecodedPcm};
use super::ww_vorbis::WwiseVorbis;

use crate::io::slice::{bytes, u16_at, u32_at, u8_at};
use crate::io::Endian::Le;

/// Located RIFF chunks within a `.wem` (offsets to chunk *bodies*).
struct WemChunks {
    fmt: (usize, usize),
    data: (usize, usize),
}

fn find_chunks(wem: &[u8]) -> Result<WemChunks, String> {
    if bytes(wem, 0, 4) != Ok(&b"RIFF"[..]) || bytes(wem, 8, 4) != Ok(&b"WAVE"[..]) {
        return Err("not a RIFF/WAVE .wem".into());
    }
    let riff_end = (u32_at(wem, 4, Le)? as usize + 8).min(wem.len());
    let mut fmt = None;
    let mut data = None;
    let mut p = 12;
    while p + 8 <= riff_end {
        let id = bytes(wem, p, 4)?;
        let size = u32_at(wem, p + 4, Le)? as usize;
        let body = p + 8;
        let end = (body + size).min(wem.len());
        match id {
            b"fmt " => fmt = Some((body, end)),
            b"data" => data = Some((body, end)),
            _ => {}
        }
        p = body + size + (size & 1); // chunks are word-aligned
    }
    Ok(WemChunks {
        fmt: fmt.ok_or("no fmt chunk")?,
        data: data.ok_or("no data chunk")?,
    })
}

/// Decode a `.wem`'s bytes to interleaved 16-bit PCM.
pub fn decode_wem(wem: &[u8]) -> Result<DecodedPcm, String> {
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

    match codec {
        0xFFFF => {
            // Wwise-Vorbis. H4 has no separate `vorb` chunk; the vorb fields
            // live inside the 0x42-byte fmt at fmt+0x18 (ww2ogg "fake it out").
            if fmt_size != 0x42 {
                return Err(format!(
                    "unsupported Wwise-Vorbis fmt size 0x{fmt_size:x} (expected 0x42)"
                ));
            }
            let vorb = 0x18;
            let mod_signal = u32_at(fmt, vorb + 0x04, Le)?;
            // ww2ogg's rule (wwriff.cpp): these four signals mean standard
            // Vorbis packets; any other value means Wwise's modified packets.
            const WW2OGG_STANDARD_PACKET_SIGNALS: [u32; 4] = [0x4A, 0x4B, 0x69, 0x70];
            let mod_packets = !WW2OGG_STANDARD_PACKET_SIGNALS.contains(&mod_signal);
            let setup_packet_offset = u32_at(fmt, vorb + 0x10, Le)?;
            let first_audio_packet_offset = u32_at(fmt, vorb + 0x14, Le)?;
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
            .to_ogg()?;
            let mut pcm = decode_ogg_vorbis(&rebuilt)?;
            // The rebuilt pages carry no granule, so the last packet's padding
            // survives the decode; the vorb block's sample count (ww2ogg's
            // `_sample_count`) is the stream's true length.
            let sample_count = u32_at(fmt, vorb, Le)?;
            trim_to_granule(&mut pcm.samples, u64::from(sample_count), usize::from(pcm.channels.max(1)));
            Ok(pcm)
        }
        0xFFFE => {
            // WAVEFORMATEXTENSIBLE PCM. bits==0 → assume 16-bit.
            let bits = u16_at(fmt, 14, Le)?;
            if bits != 0 && bits != 16 {
                return Err(format!("unsupported PCM bit depth {bits}"));
            }
            let mut samples = Vec::with_capacity(data.len() / 2);
            for s in data.as_chunks::<2>().0.iter() {
                samples.push(i16::from_le_bytes(*s));
            }
            Ok(DecodedPcm {
                samples,
                channels: channels as u16,
                sample_rate,
            })
        }
        other => Err(format!("unsupported .wem codec 0x{other:04x}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// Set `WWISE_WEM=/path/to/file.wem` (extract with the pck/bnk readers or
    /// dump from a .pck). Optionally `WWISE_WEM_REF=/path/ref.wav` (a
    /// `vgmstream-cli -o ref.wav file.wem`) to check sample parity.
    #[test]
    fn decodes_wwise_vorbis_wem() {
        let Some(path) = std::env::var_os("WWISE_WEM").map(PathBuf::from) else {
            eprintln!("WWISE_WEM unset; skipping");
            return;
        };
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

        if let Some(refpath) = std::env::var_os("WWISE_WEM_REF").map(PathBuf::from) {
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
    /// `WWISE_PCK=/path/to/sfxbank.pck` (or sfxstream.pck). This is the broad
    /// coverage check: does the bundled codebook library decode every
    /// codebook-id variant the game uses, with no parse/rebuild errors?
    ///
    /// A handful of ultra-short (<10ms) single-packet sounds legitimately yield
    /// zero PCM frames — a standard Vorbis decoder needs a second packet to
    /// produce overlap-add output; even ww2ogg's own Ogg behaves the same. So
    /// the assertion is "no hard errors", not "every wem has frames".
    #[test]
    #[ignore]
    fn sweep_all_embedded_wems() {
        use super::super::bnk::Bnk;
        use super::super::pck::Pck;
        use std::collections::BTreeMap;

        let Some(path) = std::env::var_os("WWISE_PCK").map(PathBuf::from) else {
            eprintln!("WWISE_PCK unset; skipping");
            return;
        };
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
}

