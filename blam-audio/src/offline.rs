//! Offline rendering (spec §9: "Offline rendering runs the same code on one
//! thread"): the same session, serviced and rendered block by block with
//! service time derived from the mix frame, so a render is deterministic
//! given the same batches and a deterministic media service.
//!
//! A render is in the session's layout (`SessionConfig::output_layout`,
//! stereo unless the session was built for another or
//! [`AudioSession::set_output_layout`] changed it); [`write_wav_layout`]
//! writes it with its speaker mask.

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

use crate::MIX_RATE;
use crate::mix::layout::OutputLayout;
use crate::session::AudioSession;

/// Render `frames` frames interleaved in the session's layout in blocks of
/// `block` frames (the last block may be shorter), servicing the session
/// before each block with the service time its mix frame stands for.
pub fn render_offline(session: &mut AudioSession, frames: u64, block: usize) -> Vec<f32> {
    let block = block.max(1);
    let ch = session.output_layout().channels();
    let total = usize::try_from(frames).unwrap_or(usize::MAX / ch / 2).saturating_mul(ch);
    let mut out = vec![0.0f32; total];
    let mut done = 0usize;
    while done < total {
        let n = (block * ch).min(total - done);
        session.service(session.frame() * 1000 / u64::from(MIX_RATE));
        if let Some(slice) = out.get_mut(done..done + n) {
            session.render_into(slice);
        }
        done += n;
    }
    session.service(session.frame() * 1000 / u64::from(MIX_RATE));
    out
}

/// [`render_offline`] onto `layout`: the session mixes onto it from now
/// ([`AudioSession::set_output_layout`]) and stays on it.
pub fn render_offline_in(session: &mut AudioSession, layout: OutputLayout, frames: u64, block: usize) -> Vec<f32> {
    session.set_output_layout(layout);
    render_offline(session, frames, block)
}

/// Write interleaved `samples` of `layout` as a 32-bit float WAV file: the
/// plain IEEE float header for stereo ([`write_wav`]), a
/// `WAVE_FORMAT_EXTENSIBLE` one carrying the layout's speaker mask for quad
/// and wider, so a player puts each channel on its speaker.
pub fn write_wav_layout(path: impl AsRef<Path>, samples: &[f32], layout: OutputLayout, rate: u32) -> io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    write_wav_layout_to(&mut w, samples, layout, rate)?;
    w.flush()
}

/// [`write_wav_layout`] into any writer.
pub fn write_wav_layout_to(w: &mut impl Write, samples: &[f32], layout: OutputLayout, rate: u32) -> io::Result<()> {
    let channels = layout.channels() as u16;
    if layout == OutputLayout::Stereo {
        return write_wav_to(w, samples, channels, rate);
    }
    let data_bytes = u32::try_from(samples.len().saturating_mul(4)).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "too many samples for a WAV file"))?;
    let block_align = u32::from(channels) * 4;
    w.write_all(b"RIFF")?;
    w.write_all(&(60u32.saturating_add(data_bytes)).to_le_bytes())?;
    w.write_all(b"WAVE")?;
    w.write_all(b"fmt ")?;
    w.write_all(&40u32.to_le_bytes())?;
    // WAVE_FORMAT_EXTENSIBLE.
    w.write_all(&0xFFFEu16.to_le_bytes())?;
    w.write_all(&channels.to_le_bytes())?;
    w.write_all(&rate.to_le_bytes())?;
    w.write_all(&rate.saturating_mul(block_align).to_le_bytes())?;
    w.write_all(&(block_align as u16).to_le_bytes())?;
    w.write_all(&32u16.to_le_bytes())?;
    // cbSize, valid bits, channel mask, KSDATAFORMAT_SUBTYPE_IEEE_FLOAT.
    w.write_all(&22u16.to_le_bytes())?;
    w.write_all(&32u16.to_le_bytes())?;
    w.write_all(&layout.mask().to_le_bytes())?;
    w.write_all(&[0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71])?;
    w.write_all(b"data")?;
    w.write_all(&data_bytes.to_le_bytes())?;
    for s in samples {
        w.write_all(&s.to_le_bytes())?;
    }
    Ok(())
}

/// Write interleaved `samples` as a 32-bit IEEE float WAV file.
pub fn write_wav(path: impl AsRef<Path>, samples: &[f32], channels: u16, rate: u32) -> io::Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    write_wav_to(&mut w, samples, channels, rate)?;
    w.flush()
}

/// [`write_wav`] into any writer.
pub fn write_wav_to(w: &mut impl Write, samples: &[f32], channels: u16, rate: u32) -> io::Result<()> {
    let channels = channels.max(1);
    let data_bytes = u32::try_from(samples.len().saturating_mul(4)).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "too many samples for a WAV file"))?;
    let block_align = u32::from(channels) * 4;
    w.write_all(b"RIFF")?;
    w.write_all(&(36u32.saturating_add(data_bytes)).to_le_bytes())?;
    w.write_all(b"WAVE")?;
    w.write_all(b"fmt ")?;
    w.write_all(&16u32.to_le_bytes())?;
    // WAVE_FORMAT_IEEE_FLOAT.
    w.write_all(&3u16.to_le_bytes())?;
    w.write_all(&channels.to_le_bytes())?;
    w.write_all(&rate.to_le_bytes())?;
    w.write_all(&rate.saturating_mul(block_align).to_le_bytes())?;
    w.write_all(&(block_align as u16).to_le_bytes())?;
    w.write_all(&32u16.to_le_bytes())?;
    w.write_all(b"data")?;
    w.write_all(&data_bytes.to_le_bytes())?;
    for s in samples {
        w.write_all(&s.to_le_bytes())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_wav_header_describes_float_stereo() {
        let mut bytes = Vec::new();
        write_wav_to(&mut bytes, &[0.0, 0.5, -0.5, 1.0], 2, 48_000).unwrap_or_default();
        assert_eq!(bytes.len(), 44 + 16);
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(u16::from_le_bytes([bytes[20], bytes[21]]), 3);
        assert_eq!(u16::from_le_bytes([bytes[22], bytes[23]]), 2);
        assert_eq!(u32::from_le_bytes([bytes[40], bytes[41], bytes[42], bytes[43]]), 16);
        assert_eq!(f32::from_le_bytes([bytes[48], bytes[49], bytes[50], bytes[51]]), 0.5);
    }

    #[test]
    fn a_surround_wav_carries_its_speaker_mask() {
        let mut bytes = Vec::new();
        write_wav_layout_to(&mut bytes, &[0.25; 12], OutputLayout::Surround51, 48_000).unwrap_or_default();
        assert_eq!(bytes.len(), 68 + 48);
        assert_eq!(u16::from_le_bytes([bytes[20], bytes[21]]), 0xFFFE);
        assert_eq!(u16::from_le_bytes([bytes[22], bytes[23]]), 6);
        assert_eq!(u32::from_le_bytes([bytes[40], bytes[41], bytes[42], bytes[43]]), 0x3f);
        assert_eq!(&bytes[60..64], b"data");
        assert_eq!(u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize, bytes.len() - 8);
    }

    #[test]
    fn a_render_picks_its_layout() {
        let mut session = AudioSession::new(crate::session::SessionConfig::default(), crate::media::MediaService::deterministic());
        let out = render_offline_in(&mut session, OutputLayout::Surround71, 1000, 256);
        assert_eq!(out.len(), 8000);
        assert_eq!(session.output_layout(), OutputLayout::Surround71);
    }

    #[test]
    fn an_empty_session_renders_silence_of_the_asked_length() {
        let mut session = AudioSession::new(crate::session::SessionConfig::default(), crate::media::MediaService::deterministic());
        let out = render_offline(&mut session, 2500, 1024);
        assert_eq!(out.len(), 5000);
        assert!(out.iter().all(|&v| v == 0.0));
        assert_eq!(session.frame(), 2500);
    }
}
