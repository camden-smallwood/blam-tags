//! Decoding a recording ([`PlannedMedia`]) into a [`Clip`] (spec §7.1): every
//! route the plan can register, through `blam_tags::audio`'s decoders. Banks
//! and packages come open from the
//! [`MediaLibrary`]; nothing here opens one.
//!
//! - **In the tag** (Halo CE, Halo 2): the samples' range of the tag, per
//!   codec. Halo CE's Ogg pieces are decoded as one chain with every join
//!   crosslapped as the game's `ov_crosslap` does (ce-vorbis.md; blam-tags
//!   `decode_ogg_vorbis_chain`), and the clip keeps the lap state a queued
//!   continuation needs; other chained codecs are joined; Halo 2's chunks
//!   are one stream for Opus and decoded chunk by chunk for the other
//!   codecs.
//! - **FMOD** (Halo 3, ODST, Reach): the subsound in the kit's banks, by the
//!   engine's `fmod bank subsound id hash`, in the bank tree the sound's
//!   class selects when the plan knows it (classic-language.md); the
//!   leaf-name lookup only where the plan allows it. Scene clips end at the
//!   `.fsb.info` submitted length; an audition keeps the whole subsound.
//! - **Wwise events**: not executed here; the session's Wwise runtime
//!   resolves them (`wwise-execution.md`).
//! - **Wwise WEMs** the runtime registered: an embedded source from its
//!   bank's `DATA` (by `DIDX`), a streamed or prefetched one read whole from
//!   the stream package, decoded by `decode_wem_media` (its validated length
//!   and `smpl` loop span kept; a looping source's clip ends at its loop
//!   end).
//! - **Synthetic**: a deterministic sine for tests and replay fixtures.
//!
//! Every decoder gives 16-bit samples and the clip keeps them as they are;
//! the mixer divides by 32,768 when it reads one ([`Clip::sample`]).
//!
//! A decode short of its declared length and one that is all zeros say so in
//! the clip's notes, and the library does not keep the first kind.
//!
//! Nothing here panics on data: a malformed recording is an error carrying a
//! [`SilenceReason`] and a detail line.

use std::path::Path;
use std::sync::Arc;

use blam_sim::sound::sound_commands::SilenceReason;
use blam_sim::sound::sound_ids::MediaId;
use blam_sim::sound::sound_media::{InlineCodec, InlineSamples, MediaSource, PlannedMedia, WemLocation};
use blam_tags::audio::{DecodedPcm, PcmSink};
use blam_tags::audio::banks::BankRole;
use blam_tags::audio::fsb5::FsbInfoRow;
use blam_tags::audio::vorbis::{decode_ogg_vorbis_chain_into, VorbisLap};
use blam_tags::audio::wwise::wem::decode_wem_media_into;
use blam_tags::game::GameId;

use super::Clip;
use super::library::MediaLibrary;
use super::pcm::{Pcm, PcmWriter};

/// Why a recording could not be decoded, and the detail for the trace.
pub type DecodeError = (SilenceReason, String);

/// The most samples (all channels) one clip may hold: 2^28 `i16`s, 512 MiB.
/// A length past it is a corrupt header, not a recording.
const MAX_SAMPLES: u64 = 1 << 28;

/// Provisional PCM, held in a bounded buffer or spilled to a private file
/// until validation finishes.
struct Recording<'a> {
    samples: PcmWriter,
    stop: &'a dyn Fn() -> bool,
    failed: bool,
}

impl<'a> Recording<'a> {
    fn new(stop: &'a dyn Fn() -> bool) -> Self {
        Self { samples: PcmWriter::default(), stop, failed: false }
    }

    fn frame_count(&self, channels: u16) -> u64 {
        self.samples.len().checked_div(usize::from(channels)).unwrap_or(0) as u64
    }

    fn finish(self, id: MediaId, channels: u16, sample_rate: u32, notes: Vec<String>) -> Result<Clip, DecodeError> {
        let mut samples = self.samples;
        let len = samples.len();
        clip_from_samples(id, channels, sample_rate, len, notes, |valid| {
            if valid != len {
                samples.resize(valid)?;
            }
            samples.finish()
        })
    }
}

fn corrupt_pcm(detail: String) -> DecodeError {
    (SilenceReason::CorruptData, detail)
}

impl PcmSink for Recording<'_> {
    fn reserve_samples(&mut self, count: usize) -> Result<(), String> {
        if count as u64 <= MAX_SAMPLES {
            self.samples.reserve(count).inspect_err(|_| self.failed = true)?;
        }
        Ok(())
    }

    fn write(&mut self, samples: &[i16]) -> Result<(), String> {
        if self.cancelled() {
            return Err("recording withdrawn".into());
        }
        if self.samples.len().saturating_add(samples.len()) as u64 > MAX_SAMPLES {
            self.failed = true;
            return Err("decoded length out of range".into());
        }
        self.samples.extend(samples).inspect_err(|_| self.failed = true)
    }

    fn reset(&mut self) -> Result<(), String> {
        self.samples.reset().inspect_err(|_| self.failed = true)
    }

    fn cancelled(&self) -> bool {
        self.failed || (self.stop)()
    }
}

/// The read size of the H3, ODST and Reach FMOD stream cache: one chunk is
/// at most `0xC0000` bytes (research `loop-scheduler.md` "PCM boundaries",
/// `sync-pcm.md`).
pub const FSB_CHUNK_BYTES: u64 = 0xC0000;

/// The chunks a Reach recording of `frames` frames is submitted in
/// (`reach_tag_test` `0x1405B5DC0`): each starts at `index * (0xC0000 /
/// stride)`. FMOD clears `can transition` on interior chunks and sets it on
/// the last. `frames` is at most what the row submits, so the row's own count
/// of chunks bounds nothing more.
fn reach_chunks(row: &FsbInfoRow, frames: u64) -> Vec<(u64, bool)> {
    let stride = match u64::from(row.channels) * u64::from(row.width) {
        // A row with no format: four bytes a frame, as the submitted length
        // takes it.
        0 => 4,
        stride => stride,
    };
    let step = FSB_CHUNK_BYTES / stride;
    if step == 0 || row.size == 0 || frames == 0 {
        return Vec::new();
    }
    let mut chunks: Vec<(u64, bool)> = (1u64..).map(|chunk| chunk * step).take_while(|&end| end < frames).map(|end| (end, false)).collect();
    chunks.push((frames, true));
    chunks
}

/// `(decoded, declared)` frames when a decode stopped short of the length the
/// recording declares: a short read. h3-stream-retirement.md (H3
/// `0x1800ac23c` leaves a short success resident while zero/error entries are
/// evicted): such a clip must not become a reusable ready entry without an
/// explicit valid extent.
///
/// `decoded` counts what the decoder produced, before any cut for playback (a
/// looping WEM's body, an ODST submission). `declared` is an FMOD subsound's
/// header sample count, a WEM's `vorb` count or `data` size; `None` where
/// nothing is declared apart from the data (samples of a tag, whose stored
/// count the game itself fills to; synthetic media).
fn short_of_declared(decoded: u64, declared: Option<u64>) -> Option<(u64, u64)> {
    declared.filter(|&declared| decoded < declared).map(|declared| (decoded, declared))
}

/// Decode `media` completely, here: for tools and an extractor that writes
/// each recording once. See the module documentation for each route. Banks and
/// packages are the library's open ones; the clip is not kept in it.
pub fn decode(media: &PlannedMedia, library: &MediaLibrary) -> Result<Clip, DecodeError> {
    decode_measured(media, library).map(|(clip, _)| clip)
}

/// [`decode`], with [`short_of_declared`]: a clip to play but not to keep.
pub(super) fn decode_measured(planned: &PlannedMedia, library: &MediaLibrary) -> Result<(Clip, Option<(u64, u64)>), DecodeError> {
    decode_cancellable(planned, library, &|| false)
}

pub(super) fn decode_cancellable(planned: &PlannedMedia, library: &MediaLibrary, cancelled: &dyn Fn() -> bool) -> Result<(Clip, Option<(u64, u64)>), DecodeError> {
    let media = &planned.media;
    let (mut clip, declared, decoded) = decode_route(planned, library, cancelled)?;
    if let Some(last) = media.reach_chunks.last()
        && clip.reach_chunks.is_empty()
    {
        // A bank without its manifest: the fixed-block PC codecs have equal
        // frames per codec block, so the tag's chunks keep their place.
        let mut previous = 0;
        for chunk in &media.reach_chunks {
            let end = (f64::from(chunk.end) * clip.frames as f64).round() as u64;
            if end > previous && end < clip.frames {
                clip.reach_chunks.push((end, chunk.can_transition));
                previous = end;
            }
        }
        if clip.frames != 0 {
            clip.reach_chunks.push((clip.frames, last.can_transition));
        }
    }
    let short = short_of_declared(decoded, declared);
    if let Some((decoded, declared)) = short {
        clip.notes.push(format!("short read: decoded {decoded} of the {declared} declared frames; not a reusable ready entry (h3-stream-retirement.md)"));
    }
    if !matches!(media.source, MediaSource::Synthetic { .. }) {
        note_silence(&mut clip, decoded);
    }
    Ok((clip, short))
}

/// Say so when every sample is zero (h2amp-voice.md #2: a source can advance
/// while returning silence, so cursor movement alone does not prove playback).
fn note_silence(clip: &mut Clip, decoded: u64) {
    if clip.samples.is_silent() {
        clip.notes.push(format!("decoded to silence: all {decoded} frames are zero"));
    }
}

/// Each route of [`decode`]: the clip, the declared length when the
/// recording states one, and the frames decoded before any playback cut.
fn decode_route(planned: &PlannedMedia, library: &MediaLibrary, cancelled: &dyn Fn() -> bool) -> Result<(Clip, Option<u64>, u64), DecodeError> {
    let media = &planned.media;
    let notes = Vec::new();
    match &media.source {
        MediaSource::InTag { samples, codec, channels, sample_rate, stored_frames } => {
            let layout = if samples.store.game() == Some(GameId::Halo2) { Pieces::Chunks } else { Pieces::Streams };
            let samples = samples.read()?;
            library.note_encoded(samples.bytes.len() as u64);
            let clip = decode_inline(media.id, samples, layout, *codec, *channels, *sample_rate, *stored_frames, notes, cancelled)?;
            let frames = clip.frames;
            Ok((clip, None, frames))
        }
        MediaSource::Fmod { tags_root, subsound_id, key, language, allow_name_fallback, audition } => {
            let request = FmodRequest {
                tags_root,
                subsound_id: *subsound_id,
                key,
                language: language.as_deref(),
                allow_name_fallback: *allow_name_fallback,
                localized: planned.localized,
                audition: *audition,
            };
            let FmodDecode { mut clip, declared, decoded, row } = decode_fmod(media.id, library, &request, notes, cancelled)?;
            // Only Reach's recordings have chunks of their own; for those the
            // bank's layout is the one that plays.
            if !media.reach_chunks.is_empty()
                && !*audition
                && let Some(row) = &row
            {
                clip.reach_chunks = reach_chunks(row, clip.frames);
            }
            Ok((clip, declared, decoded))
        }
        MediaSource::WwiseEvent { event, .. } => Err((SilenceReason::UnsupportedVersion, format!("Wwise event `{event}`: Wwise execution: see wwise-execution.md"))),
        MediaSource::Wem { packages, language, file_id, bank_id, location, looping } => decode_wem_source(media.id, library, packages, language.as_deref(), *file_id, *bank_id, *location, *looping, cancelled),
        MediaSource::Synthetic { frames, channels, sample_rate, hertz, amplitude } => {
            let clip = synthesize(media.id, *frames, *channels, *sample_rate, *hertz, *amplitude)?;
            let frames = clip.frames;
            Ok((clip, None, frames))
        }
    }
}

/// A Wwise WEM: its bytes from the packages, decoded, its length validated
/// and its loop span kept. `looping` asks for the *loop body*: the clip
/// ends at the loop end, so every lap but the last of a loop wraps there
/// (later laps start at the loop start). Without it nothing is trimmed: a
/// one-shot, and a finite loop's last lap, play to the recording's end (the
/// outro after the last repeat: marked-seeks.md #5; the runtime asks for
/// both clips of a finite loop, `wwise::runtime` `sound_media`). Returns
/// the clip, the WEM's declared length and the frames decoded.
#[allow(clippy::too_many_arguments)]
fn decode_wem_source(id: MediaId, library: &MediaLibrary, dir: &Path, language: Option<&str>, file_id: u32, bank_id: Option<u32>, location: WemLocation, looping: bool, cancelled: &dyn Fn() -> bool) -> Result<(Clip, Option<u64>, u64), DecodeError> {
    let packages = library.packages(dir, language)?;
    let (bytes, package) = match location {
        WemLocation::Embedded => {
            let bank = bank_id.ok_or_else(|| (SilenceReason::MissingMedia, format!("embedded WEM {file_id} names no bank")))?;
            (packages.read_embedded(bank, file_id)?, packages.bank_package(bank))
        }
        // A prefetched source's prefix and continuation are one file in
        // the stream package: read it whole. An id no mounted package lists
        // is `MissingPackageEntry`; a read cut short is `ShortRead`, a
        // failed seek `SeekFailed` (`WwisePackages::read_stream` /
        // `read_external`; streaming.md #3).
        WemLocation::Streamed | WemLocation::Prefetch => (packages.read_stream(file_id)?, packages.stream_package(file_id)),
        // An external source's bound file id: `%u.wem` in the packages'
        // external table (external-tags.md #4-5), never the stream table.
        WemLocation::External => (packages.read_external(file_id)?, packages.external_package(file_id)),
    };
    library.note_encoded(bytes.len() as u64);
    let mut out = Recording::new(cancelled);
    let decoded = decode_wem_media_into(&bytes, &mut out).map_err(|e| (SilenceReason::CorruptData, format!("WEM {file_id}: {e}")))?;
    drop(bytes);
    let channels = decoded.pcm.channels;
    let mut notes = decoded.notes;
    let frames = out.frame_count(channels);
    let loop_span = decoded.loop_span.filter(|&(start, end)| start < end && end <= frames);
    if looping
        && let Some((_, end)) = loop_span
        && end < frames
    {
        out.samples.resize(end as usize * usize::from(channels)).map_err(corrupt_pcm)?;
        notes.push(format!("looping: the clip ends at the loop end, frame {end} of {frames}"));
    }
    let mut clip = out.finish(id, channels, decoded.pcm.sample_rate, notes)?;
    clip.loop_span = loop_span;
    clip.seek_anchors = decoded.seek_anchors.map(Arc::from);
    clip.markers = decoded.markers;
    clip.bank = package.map(Arc::from);
    Ok((clip, decoded.declared_frames, frames))
}

/// A sine of `hertz` (`0`: silence) at `amplitude`, the same on every
/// channel. The phase is computed from the frame index in `f64`, so every run
/// writes the same samples.
fn synthesize(id: MediaId, frames: u64, channels: u16, sample_rate: u32, hertz: f32, amplitude: f32) -> Result<Clip, DecodeError> {
    if channels == 0 {
        return Err((SilenceReason::CorruptData, "synthetic media with no channels".to_owned()));
    }
    if sample_rate == 0 {
        return Err((SilenceReason::CorruptData, "synthetic media at a 0 Hz sample rate".to_owned()));
    }
    let total = frames
        .checked_mul(u64::from(channels))
        .filter(|&n| n <= MAX_SAMPLES)
        .ok_or_else(|| (SilenceReason::CorruptData, format!("synthetic media too long: {frames} frames × {channels} channels")))?;
    let total = usize::try_from(total).map_err(|_| (SilenceReason::CorruptData, "synthetic media too long for this machine".to_owned()))?;
    let ch = usize::from(channels);
    let mut samples = Vec::with_capacity(total);
    if hertz == 0.0 || !hertz.is_finite() || !amplitude.is_finite() {
        samples.resize(total, 0i16);
    } else {
        let step = f64::from(hertz) / f64::from(sample_rate);
        for frame in 0..frames {
            let phase = (frame as f64 * step).fract() * std::f64::consts::TAU;
            // Saturates: a full scale peak is 32,767.
            let value = (phase.sin() * f64::from(amplitude) * 32_768.0).round() as i16;
            for _ in 0..ch {
                samples.push(value);
            }
        }
    }
    clip_from_pcm(id, DecodedPcm { samples, channels, sample_rate }, Vec::new())
}

/// One inline codec over one run of bytes.
fn decode_run(codec: InlineCodec, bytes: &[u8], channels: u16, sample_rate: u32, out: &mut Recording<'_>) -> Result<(u16, u32), String> {
    use blam_tags::audio;
    match codec {
        InlineCodec::OggVorbis => {
            let pcm = audio::decode_ogg_vorbis(bytes)?;
            out.write(&pcm.samples)?;
            Ok((pcm.channels, pcm.sample_rate))
        }
        InlineCodec::Opus => audio::decode_opus_into(bytes, channels, out),
        InlineCodec::XboxAdpcm => {
            // Each 36-byte block restarts the predictor. Interleaved
            // multichannel words must end on the same group boundary.
            let group = 36 * usize::from(channels.max(1));
            let complete = bytes.len() / group * group;
            if complete == 0 {
                return Err("no adpcm blocks decoded".into());
            }
            for chunk in bytes[..complete].chunks(group * (128 / usize::from(channels.max(1))).max(1)) {
                out.write(&audio::decode_xbox_adpcm(chunk, channels, sample_rate)?.samples)?;
            }
            Ok((channels.max(1), sample_rate))
        }
        InlineCodec::Pcm { big_endian } => {
            for chunk in bytes[..bytes.len() / 2 * 2].chunks(16384) {
                out.write(&audio::decode_pcm(chunk, channels, sample_rate, big_endian)?.samples)?;
            }
            if bytes.len() < 2 {
                return Err("empty pcm".into());
            }
            Ok((channels.max(1), sample_rate))
        }
    }
}

/// What the pieces of samples in a tag are to each other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pieces {
    /// Halo CE's chain of permutations, each a stream of its own.
    Streams,
    /// Halo 2's chunks of one language entry. Opus chunks are slices of one
    /// stream and arrive here as one piece.
    Chunks,
}

/// The route of samples in a tag: every piece, then the length the tag
/// stores.
#[allow(clippy::too_many_arguments)]
fn decode_inline(id: MediaId, samples: InlineSamples, layout: Pieces, codec: InlineCodec, channels: u16, sample_rate: u32, stored_frames: Option<u64>, mut notes: Vec<String>, cancelled: &dyn Fn() -> bool) -> Result<Clip, DecodeError> {
    let mut out = Recording::new(cancelled);
    if let Some(count) = stored_frames.and_then(|n| n.checked_mul(u64::from(channels))).filter(|&n| n <= MAX_SAMPLES) {
        out.reserve_samples(count as usize).map_err(corrupt_pcm)?;
    }
    let (channels, sample_rate, lap) = decode_pieces(&samples, layout, codec, channels, sample_rate, &mut notes, &mut out)?;
    // Release compressed input before fitting the final length.
    drop(samples);
    if let Some(stored) = stored_frames {
        fit_to_stored_frames(&mut out.samples, channels, stored, &mut notes).map_err(corrupt_pcm)?;
    }
    let mut clip = out.finish(id, channels, sample_rate, notes)?;
    clip.vorbis_lap = lap.map(Arc::new);
    Ok(clip)
}

/// Each piece in play order, one for most sounds. One of several Halo 2
/// chunks that will not decode is skipped and noted while the rest still
/// play; any other piece that will not decode fails the recording.
///
/// Halo CE's Ogg pieces decode as one crosslapped chain
/// ([`decode_ogg_chain`]), with the lap state the clip keeps; if that
/// fails the pieces are decoded one by one and joined, and the note says
/// the joins were not crosslapped.
fn decode_pieces(samples: &InlineSamples, layout: Pieces, codec: InlineCodec, channels: u16, sample_rate: u32, notes: &mut Vec<String>, out: &mut Recording<'_>) -> Result<(u16, u32, Option<VorbisLap>), DecodeError> {
    let corrupt = |detail: String| (SilenceReason::CorruptData, format!("{}: {detail}", codec.label()));
    let InlineSamples { bytes, pieces: ends } = samples;
    if bytes.is_empty() {
        return Err((SilenceReason::MissingMedia, format!("{} permutation has no sample data", codec.label())));
    }
    let mut pieces = Vec::with_capacity(ends.len());
    let mut start = 0;
    for (index, &end) in ends.iter().enumerate() {
        pieces.push(bytes.get(start..end).ok_or_else(|| corrupt(format!("piece {index} spans bytes {start}..{end} of {}", bytes.len())))?);
        start = end;
    }
    let mut chain_error = None;
    if codec == InlineCodec::OggVorbis && layout == Pieces::Streams {
        match decode_ogg_chain(&pieces, notes, out) {
            Ok(Some((pcm, lap))) => return Ok((pcm.channels, pcm.sample_rate, lap)),
            Ok(None) => {}
            Err(error) if out.cancelled() => return Err(corrupt(error)),
            Err(error) => {
                out.reset().map_err(corrupt)?;
                chain_error = Some(error);
            }
        }
    }
    let mut format = None;
    let mut skipped = 0usize;
    let mut first_error: Option<String> = None;
    for (index, piece) in pieces.iter().enumerate().filter(|(_, piece)| !piece.is_empty()) {
        let checkpoint = out.samples.len();
        match decode_run(codec, piece, channels, sample_rate, out) {
            Ok((ch, hz)) => {
                let (first_ch, first_hz) = *format.get_or_insert((ch, hz));
                if (first_ch, first_hz) != (ch, hz) {
                    return Err(corrupt(format!("piece {index} is {ch} ch at {hz} Hz, the first is {first_ch} ch at {first_hz} Hz")));
                }
            }
            Err(error) => {
                let detail = format!("piece {index}: {error}");
                if out.cancelled() || layout == Pieces::Streams || pieces.len() == 1 {
                    return Err(corrupt(detail));
                }
                out.samples.resize(checkpoint).map_err(corrupt)?;
                skipped += 1;
                first_error.get_or_insert(detail);
            }
        }
    }
    let Some((ch, hz)) = format else {
        return Err(corrupt(first_error.unwrap_or_else(|| "no decodable data".to_owned())));
    };
    if pieces.len() > 1 && codec == InlineCodec::OggVorbis && layout == Pieces::Streams {
        // ce-vorbis.md: Halo CE continues a chained permutation with
        // ov_crosslap; this fallback joins the pieces without it.
        let why = chain_error.map(|error| format!(": {error}")).unwrap_or_default();
        notes.push(format!("{} chained pieces decoded independently and joined, not crosslapped as the game does{why}", pieces.len()));
    }
    if skipped > 0 {
        let detail = first_error.unwrap_or_default();
        notes.push(match skipped {
            1 => format!("1 chunk could not be decoded and was skipped ({detail})"),
            n => format!("{n} chunks could not be decoded and were skipped (first: {detail})"),
        });
    }
    if ch != channels && codec != InlineCodec::OggVorbis {
        notes.push(format!("decoder reported {ch} channels, the tag {channels}"));
    }
    Ok((ch, hz, None))
}

/// Halo CE's Ogg pieces as the game plays them: one chain, every join
/// crosslapped (haloce_mcc_tag_test `0x87B590` calls `ov_crosslap` before
/// the first read of each continuation; joining independently decoded
/// pieces changed 75 of 82 measured joins, ce-vorbis.md). Nothing is faded
/// or trimmed beyond each stream's own granule end. `Ok(None)` when a piece
/// is empty (the caller's join path skips it); `Err` when the chain will not
/// decode (the caller falls back to joining).
fn decode_ogg_chain(pieces: &[&[u8]], notes: &mut Vec<String>, out: &mut Recording<'_>) -> Result<Option<(DecodedPcm, Option<VorbisLap>)>, String> {
    if pieces.iter().any(|piece| piece.is_empty()) {
        return Ok(None);
    }
    let chain = decode_ogg_vorbis_chain_into(pieces, out)?;
    if chain.lapped_joins > 0 {
        notes.push(format!("{} chained pieces crosslapped at {} join(s), as the game's ov_crosslap", pieces.len(), chain.lapped_joins));
    }
    for join in &chain.plain_joins {
        notes.push(format!("{join}; played without the crosslap"));
    }
    Ok(Some((chain.pcm, Some(chain.lap))))
}

/// What [`decode_fmod`] is asked for: `MediaSource::Fmod`'s fields and what the
/// class table says.
struct FmodRequest<'a> {
    tags_root: &'a Path,
    subsound_id: Option<u32>,
    key: &'a str,
    language: Option<&'a str>,
    allow_name_fallback: bool,
    localized: Option<bool>,
    audition: bool,
}

/// What [`decode_fmod`] produced.
struct FmodDecode {
    clip: Clip,
    /// The subsound header's sample count (`None` when zero).
    declared: Option<u64>,
    /// Frames decoded, before the `.fsb.info` submission cut.
    decoded: u64,
    row: Option<FsbInfoRow>,
}

/// classic.md #31: the `.fsb.info` manifest's decoded length must agree
/// with the FSB subsound's sample count (`verify_loop_scheduler.py` reads
/// the row's `size` as decoded bytes at `channels × width` per frame:
/// `old_mombasa_quiet`'s 847,060 bytes are its 211,765 stereo frames).
/// Only a row with a format and a size, and a subsound with a count, is
/// compared. `Err` names both lengths.
fn check_manifest_length(row: &FsbInfoRow, num_samples: u32) -> Result<(), String> {
    let stride = u64::from(row.channels) * u64::from(row.width);
    if stride == 0 || row.size == 0 || num_samples == 0 {
        return Ok(());
    }
    let expected = u64::from(num_samples) * stride;
    if u64::from(row.size) == expected {
        Ok(())
    } else {
        Err(format!(
            "the .fsb.info row declares {} decoded bytes ({} ch × {} bytes), the FSB subsound {num_samples} frames ({expected} bytes)",
            row.size, row.channels, row.width
        ))
    }
}

/// The FMOD route: the subsound by exact id, in the bank tree the class
/// selects when the plan knows it (a multilingual class the language bank,
/// a nonlocalized one `sfx.fsb`; a miss is not retried in the other tree,
/// classic-language.md, language-route.md); by leaf name only when the plan
/// allows it and there is no ID (never in scene mode, spec §7.1).
/// A manifest row that disagrees with the subsound's length is corrupt data
/// ([`check_manifest_length`]).
fn decode_fmod(id: MediaId, library: &MediaLibrary, request: &FmodRequest<'_>, mut notes: Vec<String>, cancelled: &dyn Fn() -> bool) -> Result<FmodDecode, DecodeError> {
    let FmodRequest { tags_root, subsound_id, key, language, allow_name_fallback, localized, audition } = *request;
    let set = library.fmod(tags_root, language).map_err(|error| (SilenceReason::BankUnavailable, error))?;
    let role = localized.map(BankRole::of_class);
    if let Some(role) = role
        && !set.has_role(role)
    {
        let which = match role {
            BankRole::Localized => format!("{} bank", language.unwrap_or("english")),
            BankRole::Shared => "sfx bank".to_owned(),
        };
        return Err((SilenceReason::BankUnavailable, format!("no {which} is open for `{key}` (its class selects that bank)")));
    }
    let by_id = subsound_id.and_then(|id| set.resolve_by_id_in(id, role));
    let (bank, sub) = match by_id {
        Some(found) => found,
        None if allow_name_fallback && subsound_id.is_none() => {
            let found = set
                .resolve_for_audition(None, key, role)
                .map_err(|error| (SilenceReason::MissingMedia, error))?;
            notes.push(format!("resolved by leaf name `{key}` (id {} not in the banks)", id_text(subsound_id)));
            found
        }
        None => {
            return Err((SilenceReason::MissingMedia, format!("no subsound for id {} (`{key}`; name fallback off)", id_text(subsound_id))));
        }
    };
    let fsb = set.bank(bank);
    let num_samples = fsb.subsounds.get(sub).map_or(0, |s| s.num_samples);
    let row = fsb.info(sub).copied();
    if let Some(row) = &row {
        check_manifest_length(row, num_samples).map_err(|error| (SilenceReason::CorruptData, format!("`{key}` (bank {bank} subsound {sub}): {error}")))?;
    }
    let mut out = Recording::new(cancelled);
    let count = u64::from(num_samples) * u64::from(fsb.subsounds[sub].channels);
    if count <= MAX_SAMPLES {
        out.reserve_samples(count as usize).map_err(corrupt_pcm)?;
    }
    let (channels, rate) = set.decode_into(bank, sub, &mut out).map_err(|error| (SilenceReason::CorruptData, format!("bank {bank} subsound {sub}: {error}")))?;
    library.note_encoded(fsb.subsounds[sub].data_len);
    let decoded = out.frame_count(channels);
    // Scene playback submits only the chunks the `.fsb.info` row counts; an
    // audition plays the whole recording.
    if !audition && let Some(frames) = row.and_then(|r| r.submitted_frames()) {
        cap_frames(&mut out.samples, channels, frames, &mut notes).map_err(corrupt_pcm)?;
    }
    let mut clip = out.finish(id, channels, rate, notes)?;
    clip.bank = set.bank_paths().get(bank).map(|path| Arc::from(path.as_path()));
    Ok(FmodDecode { clip, declared: (num_samples != 0).then_some(u64::from(num_samples)), decoded, row })
}

/// Check a decode against the length the tag stores and play exactly that
/// length, as Halo CE's Ogg wrapper does: it reads until the produced bytes
/// reach the permutation's decoded count (`+56`), and a stream that ends
/// early takes its silence-fill branch (ce-vorbis.md). A longer decode is
/// cut at the count; a shorter one is padded with silence. Either mismatch
/// is noted with both counts (audit: "validate against the permutation's
/// stored decoded length"). A zero count is no count.
fn fit_to_stored_frames(samples: &mut PcmWriter, channels: u16, stored: u64, notes: &mut Vec<String>) -> Result<(), String> {
    let ch = usize::from(channels.max(1));
    let decoded = (samples.len() / ch) as u64;
    if stored == 0 || decoded == stored {
        return Ok(());
    }
    let Some(want) = usize::try_from(stored).ok().and_then(|f| f.checked_mul(ch)).filter(|&n| n as u64 <= MAX_SAMPLES) else {
        notes.push(format!("the tag stores {stored} frames, out of range; {decoded} decoded frames kept"));
        return Ok(());
    };
    samples.resize(want)?;
    let what = if decoded > stored { "cut to it" } else { "the rest filled with silence, as the game does" };
    notes.push(format!("decoded {decoded} frames, the tag stores {stored}: {what}"));
    Ok(())
}

/// Keep at most `frames` frames (the game's submitted length),
/// noting the cut.
fn cap_frames(samples: &mut PcmWriter, channels: u16, frames: u64, notes: &mut Vec<String>) -> Result<(), String> {
    let ch = usize::from(channels.max(1));
    let decoded = (samples.len() / ch) as u64;
    if frames >= decoded {
        return Ok(());
    }
    samples.resize(frames as usize * ch)?;
    notes.push(format!("the game submits {frames} of {decoded} frames (.fsb.info end hint, {FSB_CHUNK_BYTES}-byte chunks: odst-submission.md)"));
    Ok(())
}

fn id_text(id: Option<u32>) -> String {
    match id {
        Some(id) => format!("{id:#010x}"),
        None => "(none)".to_owned(),
    }
}

/// Publish synthetic or externally decoded PCM already held in memory.
pub(super) fn clip_from_pcm(id: MediaId, pcm: DecodedPcm, notes: Vec<String>) -> Result<Clip, DecodeError> {
    let DecodedPcm { mut samples, channels, sample_rate } = pcm;
    clip_from_samples(id, channels, sample_rate, samples.len(), notes, |valid| {
        samples.truncate(valid);
        if samples.len() > super::pcm::INLINE {
            let mut writer = PcmWriter::default();
            writer.extend(&samples)?;
            return writer.finish();
        }
        samples.shrink_to_fit();
        Ok(Pcm::from(samples))
    })
}

/// Validate the format and length before publishing the whole frames.
fn clip_from_samples(id: MediaId, channels: u16, sample_rate: u32, len: usize, mut notes: Vec<String>, finish: impl FnOnce(usize) -> Result<Pcm, String>) -> Result<Clip, DecodeError> {
    if channels == 0 {
        return Err((SilenceReason::CorruptData, "decoded with no channels".to_owned()));
    }
    if sample_rate == 0 {
        return Err((SilenceReason::CorruptData, "decoded at a 0 Hz sample rate".to_owned()));
    }
    let ch = usize::from(channels);
    let frames = len / ch;
    if frames == 0 {
        return Err((SilenceReason::CorruptData, "decoded to no frames".to_owned()));
    }
    let valid = frames * ch;
    if valid as u64 > MAX_SAMPLES {
        return Err((SilenceReason::CorruptData, format!("decoded length out of range: {frames} frames × {ch} channels")));
    }
    let extra = len - valid;
    if extra > 0 {
        notes.push(format!("{extra} trailing samples past the last whole frame dropped"));
    }
    Ok(Clip {
        media: id,
        channels,
        sample_rate,
        frames: frames as u64,
        samples: Arc::new(finish(valid).map_err(corrupt_pcm)?),
        loop_span: None,
        seek_anchors: None,
        markers: Vec::new(),
        reach_chunks: Vec::new(),
        vorbis_lap: None,
        bank: None,
        notes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::sound::sound_definitions::{SoundDefinition, SoundParams};
    use blam_sim::sound::sound_media::MediaRef;
    use blam_sim::tag_files::test_kits::kit;

    use crate::media::library::LibraryConfig;

    /// A library that decodes in the call and starts no thread.
    fn library() -> MediaLibrary {
        MediaLibrary::new(LibraryConfig { workers: 0, ..LibraryConfig::default() })
    }

    fn planned(media: MediaRef) -> PlannedMedia {
        PlannedMedia { media: Arc::new(media), localized: None }
    }

    /// Stereo samples in a tag at 44.1 kHz, their pieces ending at `ends`.
    fn inline(codec: InlineCodec, layout: Pieces, bytes: Vec<u8>, ends: Vec<usize>, stored_frames: Option<u64>) -> Result<Clip, DecodeError> {
        decode_inline(MediaId(1), InlineSamples { bytes, pieces: ends }, layout, codec, 2, 44_100, stored_frames, Vec::new(), &|| false)
    }

    const PCM: InlineCodec = InlineCodec::Pcm { big_endian: false };

    #[test]
    fn cancellation_inside_a_piece_is_never_a_skippable_bad_chunk() {
        let checks = std::cell::Cell::new(0);
        let cancelled = || {
            checks.set(checks.get() + 1);
            checks.get() >= 3
        };
        let samples = InlineSamples { bytes: vec![1; 65536], pieces: vec![4, 65536] };
        let result = decode_inline(MediaId(1), samples, Pieces::Chunks, PCM, 2, 44100, None, Vec::new(), &cancelled);
        assert!(matches!(result, Err((_, reason)) if reason.contains("withdrawn")));
    }

    #[test]
    fn aligned_adpcm_blocks_match_one_pass_even_with_a_partial_tail() {
        for channels in [1, 2, 4, 6] {
            let bytes: Vec<_> = (0..50001).map(|i| (i * 43) as u8).collect();
            let reference = blam_tags::audio::decode_xbox_adpcm(&bytes, channels, 44100).unwrap();
            let mut out = Recording::new(&|| false);
            decode_run(InlineCodec::XboxAdpcm, &bytes, channels, 44100, &mut out).unwrap();
            let samples = out.samples.finish().unwrap();
            assert_eq!(samples.read(0..samples.len()).as_ref(), reference.samples.as_slice());
        }
    }

    #[test]
    fn publishing_exact_pcm_keeps_the_decoder_allocation() {
        let samples = vec![42; 1 << 18];
        let ptr = samples.as_ptr();
        let clip = clip_from_pcm(MediaId(1), DecodedPcm { samples, channels: 2, sample_rate: 48000 }, Vec::new()).unwrap();
        assert_eq!(clip.samples.read(0..clip.samples.len()).as_ptr(), ptr);
    }

    #[test]
    fn synthetic_decodes_deterministically() {
        let media = planned(MediaRef::synthetic("tone", 480, 2, 48_000, 1_000.0));
        let a = decode(&media, &library()).unwrap();
        let b = decode(&media, &library()).unwrap();
        assert_eq!(a.frames, 480);
        assert_eq!(a.channels, 2);
        assert_eq!(a.samples.len(), 960);
        assert_eq!(a.samples.read(0..a.samples.len()), b.samples.read(0..b.samples.len()));
        // A quarter period in (12 frames of a 48-frame period) is the peak.
        assert_eq!(a.sample(12, 0), 0.25);
        assert_eq!(a.sample(12, 0), a.sample(12, 1));
    }

    #[test]
    fn zero_hertz_is_silence() {
        let clip = decode(&planned(MediaRef::synthetic("quiet", 100, 1, 48_000, 0.0)), &library()).unwrap();
        assert_eq!(clip.frames, 100);
        assert!(clip.samples.is_silent());
        assert!(clip.notes.is_empty(), "a silence that was asked for");
    }

    #[test]
    fn pcm_pieces_join_in_play_order() {
        // Two pieces of one stereo frame each, little-endian.
        let clip = inline(PCM, Pieces::Streams, vec![1, 0, 2, 0, 3, 0, 4, 0], vec![4, 8], None).unwrap();
        assert_eq!(clip.frames, 2);
        assert_eq!(clip.samples.read(0..4).as_ref(), &[1, 2, 3, 4]);
        assert_eq!(clip.sample(0, 0), 1.0 / 32768.0);
        assert_eq!(clip.sample(1, 1), 4.0 / 32768.0);
    }

    #[test]
    fn the_stored_length_cuts_or_fills_the_decode() {
        let with_stored = |stored: Option<u64>| inline(PCM, Pieces::Streams, vec![1, 0, 2, 0, 3, 0, 4, 0], vec![8], stored).unwrap();
        // Agreeing: untouched, no note.
        let same = with_stored(Some(2));
        assert_eq!(same.frames, 2);
        assert!(same.notes.is_empty());
        // Shorter in the tag: cut.
        let cut = with_stored(Some(1));
        assert_eq!(cut.frames, 1);
        assert!(cut.notes.iter().any(|n| n.contains("the tag stores 1")));
        // Longer in the tag: silence after the decode.
        let filled = with_stored(Some(4));
        assert_eq!(filled.frames, 4);
        assert_eq!(filled.sample(1, 1), 4.0 / 32768.0);
        assert_eq!(filled.sample(3, 1), 0.0);
        assert!(filled.notes.iter().any(|n| n.contains("silence")));
    }

    #[test]
    fn a_piece_past_the_bytes_is_corrupt_not_a_panic() {
        let Err((reason, _)) = inline(PCM, Pieces::Streams, vec![0; 4], vec![64], None) else { panic!("decoded") };
        assert_eq!(reason, SilenceReason::CorruptData);
    }

    /// One bad chunk of a Halo 2 entry leaves a gap; one bad stream of a
    /// Halo CE chain ends the recording, and so does an entry's only chunk.
    #[test]
    fn only_a_bad_chunk_among_others_is_skipped() {
        let bad = b"not an Ogg stream".to_vec();
        let mut bytes = ogg_tone(4_000, 440.0);
        let first = bytes.len();
        bytes.extend_from_slice(&bad);
        let ends = vec![first, bytes.len()];
        let clip = inline(InlineCodec::OggVorbis, Pieces::Chunks, bytes.clone(), ends.clone(), None).unwrap();
        assert!(clip.notes.iter().any(|n| n.contains("1 chunk could not be decoded")), "{:?}", clip.notes);
        assert!(inline(InlineCodec::OggVorbis, Pieces::Streams, bytes, ends, None).is_err());
        assert!(inline(InlineCodec::OggVorbis, Pieces::Chunks, bad.clone(), vec![bad.len()], None).is_err());
    }

    #[test]
    fn wwise_is_unsupported_here() {
        let mut media = MediaRef::synthetic("w", 1, 1, 48_000, 0.0);
        media.source = MediaSource::WwiseEvent { packages: Arc::from(Path::new("")), event: Arc::from("play_x"), event_id: 1, language: None, external: None };
        let Err((reason, _)) = decode(&planned(media), &library()) else { panic!("decoded") };
        assert_eq!(reason, SilenceReason::UnsupportedVersion);
    }

    #[test]
    fn missing_wwise_packages_are_unavailable() {
        let mut media = MediaRef::synthetic("w", 1, 1, 48_000, 0.0);
        media.source = MediaSource::Wem { packages: Arc::from(Path::new("/nonexistent/blam-audio-test/sound/pc")), language: None, file_id: 828_956_482, bank_id: None, location: WemLocation::Streamed, looping: true };
        let Err((reason, _)) = decode(&planned(media), &library()) else { panic!("decoded") };
        assert_eq!(reason, SilenceReason::BankUnavailable);
    }

    /// `odst-submission.md` / `sync-pcm.md`: the first `old_mombasa_quiet`
    /// permutation (847,060 bytes of stereo PCM16).
    #[test]
    fn fsb_info_rows_give_the_submitted_length() {
        let row = |last| FsbInfoRow { id: 0, size: 847_060, channels: 2, width: 2, first: 0, last };
        // ODST: one chunk.
        assert_eq!(row(194_496).submitted_frames(), Some(196_608));
        // H3 and Reach: two chunks, the whole recording.
        assert_eq!(row(211_648).submitted_frames(), Some(211_765));
        assert_eq!(row(211_764).submitted_frames(), Some(211_765));
        // No hint: the byte length counts.
        assert_eq!(row(0).submitted_frames(), Some(211_765));
        // A row with no format: four bytes a frame.
        let bare = FsbInfoRow { id: 0, size: 1_000_000, channels: 0, width: 0, first: 0, last: 1 };
        assert_eq!(bare.submitted_frames(), Some(196_608));
        let mut samples = PcmWriter::default();
        samples.extend(&vec![1; 2 * 211_765]).unwrap();
        let mut notes = Vec::new();
        cap_frames(&mut samples, 2, 196_608, &mut notes).unwrap();
        assert_eq!(samples.len(), 2 * 196_608);
        assert_eq!(notes.len(), 1);
    }

    #[test]
    fn reach_fsb_chunks_use_pcm_stride_and_the_submitted_end() {
        let row = FsbInfoRow { id: 0, size: (2 * FSB_CHUNK_BYTES + 400) as u32, channels: 2, width: 2, first: 0, last: 0 };
        let step = FSB_CHUNK_BYTES / 4;
        let end = row.submitted_frames().unwrap();
        assert_eq!(reach_chunks(&row, end), vec![(step, false), (2 * step, false), (2 * step + 100, true)]);

        let row = FsbInfoRow { last: (step - 1) as u32, ..row };
        assert_eq!(reach_chunks(&row, row.submitted_frames().unwrap()), vec![(step, true)]);
    }

    /// reach-timing.md: the bank's chunk layout plays where the loose rows of
    /// the permutation are empty.
    #[test]
    #[ignore = "needs Reach's Boneyard tags and sfx.fsb; set BLAM_TEST_HREK"]
    fn reach_boneyard_wind_uses_the_bank_chunk_layout_with_empty_loose_rows() {
        use blam_sim::sound::looping_sound_definitions::LoopingSoundDefinition;

        let Some(kit) = kit(GameId::HaloReach) else { return };
        let tags = kit.tags();
        let looping = tags.runtime::<LoopingSoundDefinition>(("sound_looping", "sound\\levels\\solo\\m70\\boneyard_wind\\boneyard_wind"), &()).unwrap();
        assert_eq!(looping.tracks.len(), 2);
        let library = library();
        for track in &looping.tracks {
            let sound = tags.runtime::<SoundDefinition>(("sound", track.r#loop.as_deref().unwrap()), &SoundParams::default()).unwrap();
            let first = sound.media.first().expect("the first loose permutation");
            let clip = decode(&PlannedMedia { media: Arc::clone(first), localized: None }, &library).unwrap();
            // The first pair have 425,761 stereo frames.
            assert_eq!(clip.reach_chunks, vec![(196_608, false), (393_216, false), (425_761, true)]);
        }
    }

    /// classic.md #31: the manifest's decoded bytes against the FSB
    /// sample count.
    #[test]
    fn the_manifest_length_must_agree_with_the_fsb() {
        let row = FsbInfoRow { id: 0, size: 847_060, channels: 2, width: 2, first: 0, last: 194_496 };
        assert_eq!(check_manifest_length(&row, 211_765), Ok(()));
        assert!(check_manifest_length(&row, 211_764).is_err());
        // Nothing to compare: no format, no size, no count.
        assert_eq!(check_manifest_length(&FsbInfoRow { channels: 0, ..row }, 1), Ok(()));
        assert_eq!(check_manifest_length(&FsbInfoRow { size: 0, ..row }, 1), Ok(()));
        assert_eq!(check_manifest_length(&row, 0), Ok(()));
    }

    /// h3-stream-retirement.md: only a decode short of a declared length is a
    /// short read.
    #[test]
    fn a_short_read_is_short_of_a_declared_length() {
        assert_eq!(short_of_declared(10, Some(10)), None);
        assert_eq!(short_of_declared(4, Some(10)), Some((4, 10)));
        assert_eq!(short_of_declared(10, None), None);
    }

    /// h2amp-voice.md #2: a recording of zeros says so.
    #[test]
    fn a_silent_decode_is_noted() {
        let noted = |bytes: Vec<u8>| {
            let end = bytes.len();
            let mut clip = inline(PCM, Pieces::Streams, bytes, vec![end], None).unwrap();
            note_silence(&mut clip, 1);
            clip.notes.iter().any(|n| n.contains("decoded to silence"))
        };
        assert!(noted(vec![0; 4]));
        assert!(!noted(vec![1, 0, 2, 0]));
    }

    #[test]
    fn missing_banks_are_unavailable() {
        let mut media = MediaRef::synthetic("f", 1, 1, 48_000, 0.0);
        media.source = MediaSource::Fmod {
            tags_root: Arc::from(Path::new("/nonexistent/blam-audio-test/tags")),
            subsound_id: Some(7),
            key: Arc::from("loop"),
            language: None,
            allow_name_fallback: false,
            audition: false,
        };
        let media = PlannedMedia { localized: Some(true), ..planned(media) };
        let Err((reason, _)) = decode(&media, &library()) else { panic!("decoded") };
        assert_eq!(reason, SilenceReason::BankUnavailable);
    }

    /// A stereo 44.1 kHz Ogg stream of a tone.
    fn ogg_tone(frames: usize, hertz: f64) -> Vec<u8> {
        let pcm: Vec<i16> = (0..frames)
            .flat_map(|i| {
                let s = ((i as f64 * hertz * std::f64::consts::TAU / 44_100.0).sin() * 9_000.0) as i16;
                [s, s]
            })
            .collect();
        blam_tags::audio::encode_ogg_vorbis(&pcm, 2, 44_100).expect("encode")
    }

    /// ce-vorbis.md: a CE chain is crosslapped at its join (no frames added
    /// or removed), and the clip keeps its lap state; a queued continuation
    /// crosslaps from the clip before it the same way.
    #[test]
    fn ce_ogg_pieces_are_crosslapped() {
        let (a, b) = (ogg_tone(20_001, 440.0), ogg_tone(15_000, 660.0));
        let alone_a = blam_tags::audio::decode_ogg_vorbis(&a).unwrap();
        let alone_b = blam_tags::audio::decode_ogg_vorbis(&b).unwrap();
        let mut bytes = a.clone();
        bytes.extend_from_slice(&b);
        let ends = vec![a.len(), bytes.len()];
        let clip = inline(InlineCodec::OggVorbis, Pieces::Streams, bytes, ends, None).unwrap();
        assert_eq!(clip.frames as usize, alone_a.frame_count() + alone_b.frame_count());
        assert!(clip.notes.iter().any(|n| n.contains("crosslapped at 1 join")), "{:?}", clip.notes);
        let lap = clip.vorbis_lap.as_deref().expect("lap state");
        assert!(lap.has_tail());
        // The same two recordings queued one after the other.
        let whole = |bytes: &[u8]| inline(InlineCodec::OggVorbis, Pieces::Streams, bytes.to_vec(), vec![bytes.len()], None).unwrap();
        let (first, second) = (whole(&a), whole(&b));
        let head = second.crosslapped_head(&first).expect("a crosslapped head");
        let split = alone_a.samples.len();
        assert_eq!(head.len(), lap.head_half_short.min(lap.half_short) * 2);
        let level = |sample: i16| f32::from(sample) / 32768.0;
        let joined = clip.samples.read(split..split + head.len());
        for (i, (&h, &s)) in head.iter().zip(joined.iter()).enumerate() {
            assert!((h - level(s)).abs() <= 2.0 / 32768.0, "sample {i}");
        }
        let unjoined = second.samples.read(0..head.len());
        assert!(head.iter().zip(unjoined.iter()).any(|(&h, &s)| h != level(s)), "the overlap changes the head");
        // A clip with no lap state (another codec) is played as decoded.
        let pcm = inline(PCM, Pieces::Streams, vec![0; 8], vec![8], None).unwrap();
        assert!(pcm.crosslapped_head(&first).is_none());
        assert!(second.crosslapped_head(&pcm).is_none());
    }

    /// The Halo CE kit's `sound\music\battle1\in` (a30 `a30_03`): its
    /// chain decodes crosslapped, every frame kept, and its join differs
    /// from the independently decoded pieces only inside the lap
    /// (ce-vorbis.md: 1 of 1 join changed).
    #[test]
    #[ignore = "needs the Halo CE kit; set BLAM_TEST_HCEEK"]
    fn ce_battle1_in_is_crosslapped() {
        let Some(kit) = kit(GameId::HaloCe) else { return };
        let definition = kit.tags().runtime::<SoundDefinition>(("sound", "sound\\music\\battle1\\in"), &SoundParams::default()).unwrap();
        let (media, samples) = definition
            .media
            .iter()
            .find_map(|media| match &media.source {
                MediaSource::InTag { samples, codec: InlineCodec::OggVorbis, .. } if samples.pieces.len() > 1 => Some((media, samples)),
                _ => None,
            })
            .unwrap_or_else(|| panic!("no chained Ogg permutation: {:?}", definition.notes));
        let InlineSamples { bytes, pieces } = samples.read().unwrap();
        let clip = decode(&PlannedMedia { media: Arc::clone(media), localized: None }, &library()).expect("decodes");
        assert!(clip.notes.iter().any(|n| n.contains("crosslapped")), "{:?}", clip.notes);
        let starts = std::iter::once(0).chain(pieces.iter().copied());
        let alone: Vec<DecodedPcm> = starts.zip(&pieces).map(|(a, &b)| blam_tags::audio::decode_ogg_vorbis(&bytes[a..b]).expect("piece")).collect();
        let total: usize = alone.iter().map(DecodedPcm::frame_count).sum();
        assert_eq!(clip.frames as usize, total, "the crosslap keeps every frame");
        let ch = usize::from(clip.channels);
        let lap = clip.vorbis_lap.as_deref().expect("lap state");
        let n = lap.head_half_short.min(lap.half_short);
        let split = alone[0].frame_count();
        let joined = |frame: usize, c: usize| f32::from(alone[1].samples[frame * ch + c]) / 32768.0;
        let changed = (0..n).any(|f| (0..ch).any(|c| (clip.sample((split + f) as u64, c) - joined(f, c)).abs() > 1.0 / 32768.0));
        assert!(changed, "the first join changes inside the lap");
        let after = (n..n + 4_096).all(|f| (0..ch).all(|c| clip.sample((split + f) as u64, c) == joined(f, c)));
        assert!(after, "past the lap the second piece decodes as alone");
        eprintln!("battle1/in: {} pieces, {} frames, lap {n} frames", pieces.len(), clip.frames);
    }

    /// reach-end.md #2 against the Reach kit: `terminal_cursorr` (the first
    /// permutation of `sound\device_machines\omaha\terminals_reach\right_bump`,
    /// `fmod/pc/sfx.fsb` subsound 2255) is one stereo buffer of exactly
    /// 9,957 frames at its source rate. The scene clip a voice plays holds
    /// those frames and nothing after them: no appended silence, no fixed
    /// 10 ms tail, so a voice ending at the clip's valid frames mixes
    /// exactly 9,957 frames.
    #[test]
    #[ignore = "needs the Reach kit; set BLAM_TEST_HREK"]
    fn reach_terminal_cursorr_is_exactly_9957_frames() {
        use blam_sim::tag_files::test_kits::{kit_root, skip_missing};

        let Some(root) = kit_root(GameId::HaloReach) else { return };
        let tag = root.join("sound").join("device_machines").join("omaha").join("terminals_reach").join("right_bump.sound");
        if !tag.is_file() {
            skip_missing("BLAM_TEST_HREK", &tag);
            return;
        }
        let Some(kit) = kit(GameId::HaloReach) else { return };
        let definition = kit.tags().runtime::<SoundDefinition>(("sound", "sound\\device_machines\\omaha\\terminals_reach\\right_bump"), &SoundParams::default()).unwrap();
        let labels = || definition.media.iter().map(|media| media.label(Some(&definition))).collect::<Vec<_>>();
        let media = definition
            .media
            .iter()
            .find(|media| media.label(Some(&definition)).contains("terminal_cursorr"))
            .unwrap_or_else(|| panic!("no terminal_cursorr permutation: {:?} {:?}", labels(), definition.notes));
        assert!(matches!(&media.source, MediaSource::Fmod { audition: false, .. }), "{:?}", media.source);
        let (clip, short) = decode_measured(&PlannedMedia { media: Arc::clone(media), localized: None }, &library()).expect("decodes");
        eprintln!("terminal_cursorr: {} frames, {} ch, {} Hz, notes {:?}", clip.frames, clip.channels, clip.sample_rate, clip.notes);
        assert_eq!(clip.channels, 2);
        assert_eq!(clip.frames, 9_957);
        assert_eq!(clip.samples.len(), 9_957 * 2, "no frames past the recording");
        assert_eq!(short, None);
        assert!(!clip.samples.is_silent(), "decoded audio, not silence");
    }
}
