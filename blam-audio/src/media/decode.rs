//! Decoding a [`MediaRef`] into a [`Clip`] (spec §7.1): every route the
//! plan can register, through `blam_tags::audio`'s decoders.
//!
//! - **Inline** (Halo CE, Halo 2): the tag's bytes, per codec. Halo CE's
//!   Ogg pieces are decoded as one chain with every join crosslapped as the
//!   game's `ov_crosslap` does (ce-vorbis.md; blam-tags
//!   `decode_ogg_vorbis_chain`), and the clip keeps the lap state a queued
//!   continuation needs; other chained codecs are joined; Halo 2's chunks are
//!   one stream for Opus and decoded chunk by chunk for the other codecs
//!   (Baboon `src/app/audio/mod.rs` `decode_inline_chunked`, issue #96).
//! - **FMOD** (Halo 3, ODST, Reach): the subsound in the kit's banks, by the
//!   engine's `fmod bank subsound id hash`, in the bank tree the sound's
//!   class selects when the plan knows it (classic-language.md); the
//!   leaf-name lookup only where the plan allows it (Baboon
//!   `resolve_bank`). Scene clips end at the `.fsb.info` submitted length;
//!   an audition keeps the whole subsound.
//! - **Wwise events**: not executed here; the session's Wwise runtime
//!   resolves them (`wwise-execution.md`).
//! - **Wwise WEMs** the runtime registered: an embedded source from its
//!   bank's `DATA` (by `DIDX`), a streamed or prefetched one read whole from
//!   the stream package, decoded by `decode_wem_media` (its validated length
//!   and `smpl` loop span kept; a looping source's clip ends at its loop
//!   end).
//! - **Synthetic**: a deterministic sine for tests and replay fixtures.
//!
//! [`decode_with_extent`] also returns the [`DecodeExtent`]: a decode short
//! of its declared length (not to be cached as ready) and one that decoded
//! to all zeros (flagged in the notes).
//!
//! Nothing here panics on data: a malformed recording is an error carrying a
//! [`SilenceReason`] and a detail line.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use blam_sim::sound::sound_commands::SilenceReason;
use blam_sim::sound::sound_media::{InlineCodec, MediaRef, MediaSource, WemLocation};
use blam_tags::audio::banks::{bank_files, BankRole};
use blam_tags::audio::vorbis::{decode_ogg_vorbis_chain, VorbisLap};
use blam_tags::audio::wwise::Bnk;
use blam_tags::audio::wwise::wem::decode_wem_media;
use blam_tags::audio::{DecodedPcm, Fsb5, SoundBanks};

use super::Clip;
use crate::wwise::WwisePackages;

/// Why a recording could not be decoded, and the detail for the trace.
pub type DecodeError = (SilenceReason, String);

/// A cached Wwise bank's key: its folder, language and bank id.
type BankKey = (PathBuf, Option<String>, u32);

/// The most samples (all channels) one clip may hold: 2^28 `f32`s, 1 GiB.
/// A length past it is a corrupt header, not a recording.
const MAX_SAMPLES: u64 = 1 << 28;

/// FMOD banks opened per `(tags root, language)`, each once. Only sets that
/// opened are kept: one that failed is opened again on the next decode, in
/// case its files were put back (Baboon `AudioState::ensure_banks`). Each
/// decode worker owns one, so no lock is held while a subsound decodes (a
/// set's directory is ~1 MB per bank, `Fsb5::open`).
#[derive(Default)]
pub struct BankCache {
    sets: HashMap<(PathBuf, Option<String>), Arc<SoundBanks>>,
    /// Every bank file the sets opened, shared between them: a set for
    /// another language reuses the open `sfx.fsb`.
    files: HashMap<PathBuf, Arc<Fsb5>>,
    /// Wwise packages per `(package folder, language)`.
    wwise: HashMap<(PathBuf, Option<String>), Arc<WwisePackages>>,
    /// The last Wwise bank read for embedded media: `(folder, language,
    /// bank)` and the bank.
    last_bank: Option<(BankKey, Arc<Bnk>)>,
    /// Each FMOD bank's `.fsb.info` rows, read once (`None`: no usable
    /// sidecar).
    infos: HashMap<PathBuf, Option<Arc<Vec<FsbInfoRow>>>>,
}

/// The read size of the H3, ODST and Reach FMOD stream cache: one chunk is
/// at most `0xC0000` bytes (research `loop-scheduler.md` "PCM boundaries",
/// `sync-pcm.md`).
pub const FSB_CHUNK_BYTES: u64 = 0xC0000;

/// One 280-byte `.fsb.info` record's header: `<6I` then the 256-byte debug
/// path (research `verify_loop_scheduler.py`: id, decoded bytes, channels,
/// bytes per sample, loop start, end hint).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FsbInfoRow {
    pub id: u32,
    pub size: u32,
    pub channels: u32,
    pub width: u32,
    pub first: u32,
    pub last: u32,
}

impl FsbInfoRow {
    fn stride(&self) -> u64 {
        match u64::from(self.channels) * u64::from(self.width) {
            0 => 4,
            n => n,
        }
    }

    fn chunk_count(&self) -> u64 {
        let bytes = if self.last != 0 { u64::from(self.last).saturating_mul(self.stride()) } else { u64::from(self.size) };
        bytes.div_ceil(FSB_CHUNK_BYTES)
    }

    /// The frames the game submits for this recording (H3 `0x180172824`,
    /// ODST `0x14055B13C`, Reach `0x140257EBC` count the chunks; the worker
    /// `0x14055D3E0` reads `min(size − offset, 0xC0000)` per chunk): the
    /// stride is `channels × width` (4 when the row has none); the chunk
    /// count comes from `last × stride` when the end hint is set, else from
    /// `size`; the bytes submitted are `min(size, chunks × 0xC0000)`.
    /// ODST's `old_mombasa_quiet` (hint 194,496 stereo frames, 847,060
    /// bytes) submits one chunk, 196,608 frames, not its 211,765 decoded
    /// ones; H3 (211,648) and Reach (211,764) count two and submit all
    /// (`odst-submission.md`, `sync-pcm.md`). An end hint alone is never a
    /// loop pair. `None` for a row with no size.
    pub fn submitted_frames(&self) -> Option<u64> {
        let stride = self.stride();
        let size = u64::from(self.size);
        if size == 0 {
            return None;
        }
        let chunks = self.chunk_count();
        Some(size.min(chunks.saturating_mul(FSB_CHUNK_BYTES)) / stride)
    }

    /// `reach_tag_test` `0x1405B5DC0`: each decoded PCM chunk starts at
    /// `index * (0xC0000 / stride)`. FMOD clears `can transition` on
    /// interior chunks and sets it on the last.
    fn reach_chunks(&self, frames: u64) -> Vec<(u64, bool)> {
        let step = FSB_CHUNK_BYTES / self.stride();
        if step == 0 || self.size == 0 || frames == 0 {
            return Vec::new();
        }
        let mut chunks: Vec<_> = (1..self.chunk_count()).map(|i| i * step).take_while(|&end| end < frames).map(|end| (end, false)).collect();
        chunks.push((frames, true));
        chunks
    }
}

/// The rows of `<bank>.fsb.info` when it holds exactly one 280-byte record
/// per subsound (anything else is another bank's sidecar).
fn read_fsb_info(bank: &Path, subsounds: usize) -> Option<Vec<FsbInfoRow>> {
    const RECORD: usize = 280;
    let bytes = std::fs::read(bank.with_extension("fsb.info")).ok()?;
    if bytes.len() % RECORD != 0 || bytes.len() / RECORD != subsounds {
        return None;
    }
    let word = |r: &[u8], i: usize| r.get(i * 4..i * 4 + 4).and_then(|b| <[u8; 4]>::try_from(b).ok()).map_or(0, u32::from_le_bytes);
    Some(
        bytes
            .as_chunks::<RECORD>()
            .0
            .iter()
            .map(|r| FsbInfoRow { id: word(r, 0), size: word(r, 1), channels: word(r, 2), width: word(r, 3), first: word(r, 4), last: word(r, 5) })
            .collect(),
    )
}

impl BankCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// The banks beside `tags_root` for `language` (`None`: the default set).
    pub fn open(&mut self, tags_root: &Path, language: Option<&str>) -> Result<Arc<SoundBanks>, String> {
        let key = (tags_root.to_path_buf(), language.map(str::to_owned));
        if let Some(banks) = self.sets.get(&key) {
            return Ok(Arc::clone(banks));
        }
        let files = &self.files;
        let banks = Arc::new(SoundBanks::open_pc_language_reusing(tags_root, language, &mut |path| files.get(path).cloned())?);
        for (path, bank, _) in banks.opened() {
            self.files.entry(path.to_path_buf()).or_insert_with(|| Arc::clone(bank));
        }
        self.sets.insert(key, Arc::clone(&banks));
        Ok(banks)
    }

    /// Forget `<language>.fsb`: the open file, its `.fsb.info` rows, and
    /// every set that holds it or would open it. `sfx.fsb` and the other
    /// languages' banks stay open (odst-chunk-cache.md: what a replaced
    /// bank generation derived goes with it, and nothing else).
    pub fn invalidate_language_bank(&mut self, language: &str) {
        let file = format!("{language}.fsb");
        let is_file = |path: &Path| path.file_name().is_some_and(|name| name.to_string_lossy().eq_ignore_ascii_case(&file));
        self.files.retain(|path, _| !is_file(path));
        self.infos.retain(|path, _| !is_file(path));
        self.sets.retain(|(_, set_language), _| !bank_files(set_language.as_deref()).iter().any(|(name, _)| name.eq_ignore_ascii_case(&file)));
    }

    /// The Wwise packages in `dir` for `language`, opened once (a set that
    /// failed is tried again next time).
    pub fn wwise(&mut self, dir: &Path, language: Option<&str>) -> Result<Arc<WwisePackages>, DecodeError> {
        let key = (dir.to_path_buf(), language.map(str::to_owned));
        if let Some(p) = self.wwise.get(&key) {
            return Ok(Arc::clone(p));
        }
        let packages = Arc::new(WwisePackages::open(dir, language)?);
        self.wwise.insert(key, Arc::clone(&packages));
        Ok(packages)
    }

    /// One bank of a Wwise package set (the last one read is kept: a bank's
    /// embedded media tend to be asked for together).
    fn wwise_bank(&mut self, dir: &Path, language: Option<&str>, bank: u32) -> Result<Arc<Bnk>, DecodeError> {
        let key = (dir.to_path_buf(), language.map(str::to_owned), bank);
        if let Some((k, b)) = &self.last_bank
            && *k == key
        {
            return Ok(Arc::clone(b));
        }
        let packages = self.wwise(dir, language)?;
        let bnk = Arc::new(packages.read_bank(bank)?);
        self.last_bank = Some((key, Arc::clone(&bnk)));
        Ok(bnk)
    }

    /// The `.fsb.info` row of subsound `sub` of the bank at `bank`.
    fn info_row(&mut self, bank: &Path, subsounds: usize, sub: usize) -> Option<FsbInfoRow> {
        let rows = self.infos.entry(bank.to_path_buf()).or_insert_with(|| read_fsb_info(bank, subsounds).map(Arc::new));
        rows.as_ref().and_then(|r| r.get(sub).copied())
    }

    /// Drop every opened set (a kit changed on disk).
    pub fn clear(&mut self) {
        self.sets.clear();
        self.files.clear();
        self.wwise.clear();
        self.last_bank = None;
        self.infos.clear();
    }

    /// Opened sets.
    pub fn len(&self) -> usize {
        self.sets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sets.is_empty()
    }
}

/// How much of its declared length a decode produced, beside the clip
/// (which may be cut further: a looping WEM's body, an ODST submission).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeExtent {
    /// Frames the decoder produced, before any cut for playback.
    pub decoded: u64,
    /// The length the recording declares: an FMOD subsound's header sample
    /// count, a WEM's `vorb` count or `data` size. `None` where nothing is
    /// declared apart from the data (inline tags, whose stored count the
    /// game itself fills to; synthetic media).
    pub declared: Option<u64>,
    /// Every decoded sample is zero (h2amp-voice.md #2: a source can advance
    /// while returning silence, so cursor movement alone does not prove
    /// playback). Never set for synthetic media.
    pub silent: bool,
}

impl DecodeExtent {
    /// `(decoded, declared)` when the decode stopped short of the declared
    /// length: a short read. h3-stream-retirement.md (H3 `0x1800ac23c`
    /// leaves a short success resident while zero/error entries are
    /// evicted): such a clip must not become a reusable ready entry without
    /// an explicit valid extent, so the cache should not keep it.
    pub fn short_of_declared(&self) -> Option<(u64, u64)> {
        self.declared.filter(|&declared| self.decoded < declared).map(|declared| (self.decoded, declared))
    }
}

/// Decode `media` completely. See the module documentation for each route.
pub fn decode(media: &MediaRef, banks: &mut BankCache) -> Result<Clip, DecodeError> {
    decode_with_extent(media, banks).map(|(clip, _)| clip)
}

/// [`decode`], with the [`DecodeExtent`] the clip came from: whether it is
/// short of its declared length (a clip to play but not to cache) and
/// whether it decoded to silence. Both are also noted on the clip.
pub fn decode_with_extent(media: &MediaRef, banks: &mut BankCache) -> Result<(Clip, DecodeExtent), DecodeError> {
    let (mut clip, declared, decoded) = decode_route(media, banks)?;
    if let Some(chunks) = &media.reach_chunks
        && clip.reach_chunks.is_empty()
    {
        // Loose tags (or a bank without its manifest): the fixed-block PC
        // codecs have equal frames per codec block. With neither source
        // for the layout the only known boundary is the recording's end.
        let mut previous = 0;
        for chunk in chunks.iter() {
            let end = (f64::from(chunk.end) * clip.frames as f64).round() as u64;
            if end > previous && end < clip.frames {
                clip.reach_chunks.push((end, chunk.can_transition));
                previous = end;
            }
        }
        if clip.frames != 0 {
            let can_transition = chunks.last().is_none_or(|chunk| chunk.can_transition);
            clip.reach_chunks.push((clip.frames, can_transition));
        }
    }
    let silent = !matches!(media.source, MediaSource::Synthetic { .. }) && clip.samples.iter().all(|&s| s == 0.0);
    if silent {
        clip.notes.push(format!("decoded to silence: all {decoded} frames are zero"));
    }
    let extent = DecodeExtent { decoded, declared, silent };
    if let Some((decoded, declared)) = extent.short_of_declared() {
        clip.notes.push(format!("short read: decoded {decoded} of the {declared} declared frames; not a reusable ready entry (h3-stream-retirement.md)"));
    }
    Ok((clip, extent))
}

/// Each route of [`decode`]: the clip, the declared length when the
/// recording states one, and the frames decoded before any playback cut.
fn decode_route(media: &MediaRef, banks: &mut BankCache) -> Result<(Clip, Option<u64>, u64), DecodeError> {
    let mut notes = Vec::new();
    let mut declared = None;
    let mut decoded = None;
    let mut vorbis_lap = None;
    let mut language_bank = None;
    let mut reach_chunks = Vec::new();
    let pcm = match &media.source {
        MediaSource::Inline { codec, channels, sample_rate, bytes, pieces, chunks, stored_frames } => {
            let (mut pcm, lap) = decode_inline_source(*codec, *channels, *sample_rate, bytes, pieces, chunks, &mut notes)?;
            if let Some(stored) = stored_frames {
                fit_to_stored_frames(&mut pcm, *stored, &mut notes);
            }
            vorbis_lap = lap.map(Arc::new);
            pcm
        }
        MediaSource::Fmod { tags_root, subsound_id, key, language, allow_name_fallback, localized, audition } => {
            let request = FmodRequest {
                tags_root,
                subsound_id: *subsound_id,
                key,
                language: language.as_deref(),
                allow_name_fallback: *allow_name_fallback,
                localized: *localized,
                audition: *audition,
            };
            let fmod = decode_fmod(banks, &request, &mut notes)?;
            language_bank = fmod.language_bank;
            declared = fmod.declared;
            decoded = Some(fmod.decoded);
            if media.reach_chunks.is_some() && !*audition
                && let Some(row) = fmod.row
            {
                reach_chunks = row.reach_chunks(fmod.pcm.frame_count() as u64);
            }
            fmod.pcm
        }
        MediaSource::WwiseEvent { event, .. } => {
            return Err((SilenceReason::UnsupportedVersion, format!("Wwise event `{event}`: Wwise execution: see wwise-execution.md")));
        }
        MediaSource::Wem { packages, language, file_id, bank_id, location, looping } => {
            return decode_wem_source(media, banks, packages, language.as_deref(), *file_id, *bank_id, *location, *looping);
        }
        MediaSource::Synthetic { frames, channels, sample_rate, hertz, amplitude } => {
            let clip = synthesize(media, *frames, *channels, *sample_rate, *hertz, *amplitude)?;
            let frames = clip.frames;
            return Ok((clip, None, frames));
        }
    };
    let mut clip = clip_from_pcm(media, &pcm, notes)?;
    clip.vorbis_lap = vorbis_lap;
    clip.reach_chunks = reach_chunks;
    clip.language_bank = language_bank;
    let decoded = decoded.unwrap_or(clip.frames);
    Ok((clip, declared, decoded))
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
fn decode_wem_source(media: &MediaRef, banks: &mut BankCache, dir: &Path, language: Option<&str>, file_id: u32, bank_id: Option<u32>, location: WemLocation, looping: bool) -> Result<(Clip, Option<u64>, u64), DecodeError> {
    let bytes = match location {
        WemLocation::Embedded => {
            let bank = bank_id.ok_or_else(|| (SilenceReason::MissingMedia, format!("embedded WEM {file_id} names no bank")))?;
            let bnk = banks.wwise_bank(dir, language, bank)?;
            bnk.embedded_wem(file_id).map(<[u8]>::to_vec).ok_or_else(|| (SilenceReason::MissingMedia, format!("bank {bank} has no embedded WEM {file_id} in its DATA")))?
        }
        // A prefetched source's prefix and continuation are one file in
        // the stream package: read it whole. An id no mounted package lists
        // is `MissingPackageEntry`; a read cut short is `ShortRead`, a
        // failed seek `SeekFailed` (`WwisePackages::read_stream` /
        // `read_external`; streaming.md #3).
        WemLocation::Streamed | WemLocation::Prefetch => banks.wwise(dir, language)?.read_stream(file_id)?,
        // An external source's bound file id: `%u.wem` in the packages'
        // external table (external-tags.md #4–5), never the stream table.
        WemLocation::External => banks.wwise(dir, language)?.read_external(file_id)?,
    };
    let decoded = decode_wem_media(&bytes).map_err(|e| (SilenceReason::CorruptData, format!("WEM {file_id}: {e}")))?;
    let declared = decoded.declared_frames;
    let decoded_frames = decoded.pcm.frame_count() as u64;
    let mut clip = clip_from_pcm(media, &decoded.pcm, decoded.notes)?;
    clip.loop_span = decoded.loop_span.filter(|&(start, end)| start < end && end <= clip.frames);
    clip.seek_anchors = decoded.seek_anchors.map(Arc::from);
    clip.markers = decoded.markers;
    if looping
        && let Some((_, end)) = clip.loop_span
        && end < clip.frames
    {
        let keep = usize::try_from(end).unwrap_or(usize::MAX).saturating_mul(usize::from(clip.channels.max(1)));
        if let Some(trimmed) = clip.samples.get(..keep) {
            clip.samples = Arc::from(trimmed);
            clip.notes.push(format!("looping: the clip ends at the loop end, frame {end} of {}", clip.frames));
            clip.frames = end;
        }
    }
    Ok((clip, declared, decoded_frames))
}

/// A sine of `hertz` (`0`: silence) at `amplitude`, the same on every
/// channel. The phase is computed from the frame index in `f64`, so every run
/// writes the same samples.
fn synthesize(media: &MediaRef, frames: u64, channels: u16, sample_rate: u32, hertz: f32, amplitude: f32) -> Result<Clip, DecodeError> {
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
        samples.resize(total, 0.0f32);
    } else {
        let step = f64::from(hertz) / f64::from(sample_rate);
        for frame in 0..frames {
            let phase = (frame as f64 * step).fract() * std::f64::consts::TAU;
            let value = (phase.sin() * f64::from(amplitude)) as f32;
            for _ in 0..ch {
                samples.push(value);
            }
        }
    }
    Ok(Clip {
        media: media.id,
        channels,
        sample_rate,
        frames,
        samples: Arc::from(samples),
        loop_span: None,
        seek_anchors: None,
        markers: Vec::new(),
        reach_chunks: Vec::new(),
        vorbis_lap: None,
        language_bank: None,
        label: media.label.clone(),
        notes: Vec::new(),
    })
}

/// One inline codec over one byte run (Baboon `decode_inline`).
fn decode_inline(codec: InlineCodec, bytes: &[u8], channels: u16, sample_rate: u32) -> Result<DecodedPcm, String> {
    match codec {
        InlineCodec::OggVorbis => blam_tags::audio::decode_ogg_vorbis(bytes),
        InlineCodec::Opus => blam_tags::audio::decode_opus(bytes, channels),
        InlineCodec::XboxAdpcm => blam_tags::audio::decode_xbox_adpcm(bytes, channels, sample_rate),
        InlineCodec::Pcm { big_endian } => blam_tags::audio::decode_pcm(bytes, channels, sample_rate, big_endian),
    }
}

/// Append `next` to `acc`, which must have the same channels and rate.
fn join(acc: &mut Option<DecodedPcm>, next: DecodedPcm, what: &str) -> Result<(), DecodeError> {
    match acc {
        None => *acc = Some(next),
        Some(x) => {
            if x.channels != next.channels || x.sample_rate != next.sample_rate {
                return Err((
                    SilenceReason::CorruptData,
                    format!("{what} is {} ch at {} Hz, the first is {} ch at {} Hz", next.channels, next.sample_rate, x.channels, x.sample_rate),
                ));
            }
            x.samples.extend_from_slice(&next.samples);
        }
    }
    Ok(())
}

/// The inline route: each piece in play order (one for most sounds; a Halo
/// CE chain otherwise), each piece split at the Halo 2 chunk offsets that
/// fall inside it, except for Opus, whose chunks are slices of one
/// continuous stream and decode as one (Baboon `decode_inline_chunked`: a
/// decoder per chunk clicked at every boundary, issue #96). A chunk that
/// will not decode is skipped and noted while the rest still play, as in
/// Baboon; a whole piece that will not decode fails the recording.
///
/// Halo CE's Ogg pieces (no chunks) decode as one crosslapped chain
/// ([`decode_ogg_chain`]), with the lap state the clip keeps; if that
/// fails the pieces are decoded one by one and joined, and the note says
/// the joins were not crosslapped.
fn decode_inline_source(
    codec: InlineCodec,
    channels: u16,
    sample_rate: u32,
    bytes: &[u8],
    pieces: &[(usize, usize)],
    chunks: &[usize],
    notes: &mut Vec<String>,
) -> Result<(DecodedPcm, Option<VorbisLap>), DecodeError> {
    if bytes.is_empty() {
        return Err((SilenceReason::MissingMedia, format!("{} permutation has no sample data", codec.label())));
    }
    let whole = [(0usize, bytes.len())];
    let pieces: &[(usize, usize)] = if pieces.is_empty() { &whole } else { pieces };
    let mut chain_error = None;
    if matches!(codec, InlineCodec::OggVorbis) && chunks.is_empty() {
        match decode_ogg_chain(bytes, pieces, notes) {
            Ok(Some(decoded)) => return Ok(decoded),
            Ok(None) => {}
            Err(error) => chain_error = Some(error),
        }
    }
    let mut acc: Option<DecodedPcm> = None;
    let mut skipped_chunks = 0usize;
    let mut first_error: Option<String> = None;
    for (index, &(start, end)) in pieces.iter().enumerate() {
        let piece = bytes
            .get(start..end)
            .ok_or_else(|| (SilenceReason::CorruptData, format!("piece {index} spans bytes {start}..{end} of {}", bytes.len())))?;
        if piece.is_empty() {
            continue;
        }
        // Chunk bounds inside this piece, relative to it.
        let mut bounds: Vec<usize> = vec![0];
        if !matches!(codec, InlineCodec::Opus) {
            bounds.extend(chunks.iter().filter(|&&o| o > start && o < end).map(|&o| o - start));
            bounds.sort_unstable();
            bounds.dedup();
        }
        bounds.push(piece.len());
        let split = bounds.len() > 2;
        let mut piece_pcm: Option<DecodedPcm> = None;
        let mut piece_error: Option<String> = None;
        for w in bounds.windows(2) {
            let (Some(&a), Some(&b)) = (w.first(), w.get(1)) else { continue };
            let Some(run) = piece.get(a..b).filter(|r| !r.is_empty()) else { continue };
            match decode_inline(codec, run, channels, sample_rate) {
                Ok(pcm) => join(&mut piece_pcm, pcm, &format!("piece {index} at byte {}", start + a))?,
                Err(error) => {
                    if split {
                        skipped_chunks += 1;
                    }
                    piece_error.get_or_insert(format!("piece {index} at byte {}: {error}", start + a));
                }
            }
        }
        match piece_pcm {
            Some(pcm) => join(&mut acc, pcm, &format!("piece {index}"))?,
            None => {
                let detail = piece_error.unwrap_or_else(|| format!("piece {index} decoded to nothing"));
                return Err((SilenceReason::CorruptData, format!("{}: {detail}", codec.label())));
            }
        }
        if let Some(error) = piece_error {
            first_error.get_or_insert(error);
        }
    }
    let pcm = acc.ok_or_else(|| (SilenceReason::CorruptData, format!("{}: no decodable data", codec.label())))?;
    if pieces.len() > 1 && matches!(codec, InlineCodec::OggVorbis) {
        // ce-vorbis.md: Halo CE continues a chained permutation with
        // ov_crosslap; this fallback joins the pieces without it.
        let why = chain_error.map(|error| format!(": {error}")).unwrap_or_default();
        notes.push(format!("{} chained pieces decoded independently and joined, not crosslapped as the game does{why}", pieces.len()));
    }
    if skipped_chunks > 0 {
        let detail = first_error.unwrap_or_default();
        notes.push(match skipped_chunks {
            1 => format!("1 chunk could not be decoded and was skipped ({detail})"),
            n => format!("{n} chunks could not be decoded and were skipped (first: {detail})"),
        });
    }
    if pcm.channels != channels && !matches!(codec, InlineCodec::OggVorbis) {
        notes.push(format!("decoder reported {} channels, the tag {channels}", pcm.channels));
    }
    Ok((pcm, None))
}

/// Halo CE's Ogg pieces as the game plays them: one chain, every join
/// crosslapped (haloce_mcc_tag_test `0x87B590` calls `ov_crosslap` before
/// the first read of each continuation; joining independently decoded
/// pieces changed 75 of 82 measured joins, ce-vorbis.md). Nothing is faded
/// or trimmed beyond each stream's own granule end. `Ok(None)` when a piece
/// is empty (the caller's join path skips it); `Err` when the chain will not
/// decode (the caller falls back to joining).
fn decode_ogg_chain(bytes: &[u8], pieces: &[(usize, usize)], notes: &mut Vec<String>) -> Result<Option<(DecodedPcm, Option<VorbisLap>)>, String> {
    let mut streams = Vec::with_capacity(pieces.len());
    for (index, &(start, end)) in pieces.iter().enumerate() {
        let piece = bytes.get(start..end).ok_or_else(|| format!("piece {index} spans bytes {start}..{end} of {}", bytes.len()))?;
        if piece.is_empty() {
            return Ok(None);
        }
        streams.push(piece);
    }
    let chain = decode_ogg_vorbis_chain(&streams)?;
    if chain.lapped_joins > 0 {
        notes.push(format!("{} chained pieces crosslapped at {} join(s), as the game's ov_crosslap", streams.len(), chain.lapped_joins));
    }
    for join in &chain.plain_joins {
        notes.push(format!("{join}; played without the crosslap"));
    }
    Ok(Some((chain.pcm, Some(chain.lap))))
}

/// What [`decode_fmod`] is asked for (`MediaSource::Fmod`'s fields).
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
    pcm: DecodedPcm,
    /// The language bank's file stem, when the subsound came from one.
    language_bank: Option<String>,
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
/// Returns the PCM and, when it came from a language bank, that bank's
/// file stem; a manifest row that disagrees with the subsound's length is
/// corrupt data ([`check_manifest_length`]).
fn decode_fmod(banks: &mut BankCache, request: &FmodRequest<'_>, notes: &mut Vec<String>) -> Result<FmodDecode, DecodeError> {
    let FmodRequest { tags_root, subsound_id, key, language, allow_name_fallback, localized, audition } = *request;
    let set = banks.open(tags_root, language).map_err(|error| (SilenceReason::BankUnavailable, error))?;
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
    let row = set.bank_paths().get(bank).and_then(|path| banks.info_row(path, fsb.subsounds.len(), sub));
    if let Some(row) = &row {
        check_manifest_length(row, num_samples).map_err(|error| (SilenceReason::CorruptData, format!("`{key}` (bank {bank} subsound {sub}): {error}")))?;
    }
    let mut pcm = set.decode(bank, sub).map_err(|error| (SilenceReason::CorruptData, format!("bank {bank} subsound {sub}: {error}")))?;
    let decoded = pcm.frame_count() as u64;
    // Scene playback submits only the chunks the `.fsb.info` row counts; an
    // audition plays the whole recording.
    if !audition && let Some(frames) = row.and_then(|r| r.submitted_frames()) {
        cap_frames(&mut pcm, frames, notes);
    }
    let language_bank = if set.role(bank) == Some(BankRole::Localized) {
        set.bank_paths().get(bank).and_then(|path| path.file_stem()).map(|stem| stem.to_string_lossy().into_owned())
    } else {
        None
    };
    Ok(FmodDecode { pcm, language_bank, declared: (num_samples != 0).then_some(u64::from(num_samples)), decoded, row })
}

/// Check a decode against the length the tag stores and play exactly that
/// length, as Halo CE's Ogg wrapper does: it reads until the produced bytes
/// reach the permutation's decoded count (`+56`), and a stream that ends
/// early takes its silence-fill branch (ce-vorbis.md). A longer decode is
/// cut at the count; a shorter one is padded with silence. Either mismatch
/// is noted with both counts (audit: "validate against the permutation's
/// stored decoded length"). A zero count is no count.
fn fit_to_stored_frames(pcm: &mut DecodedPcm, stored: u64, notes: &mut Vec<String>) {
    let ch = usize::from(pcm.channels.max(1));
    let decoded = (pcm.samples.len() / ch) as u64;
    if stored == 0 || decoded == stored {
        return;
    }
    let Some(want) = usize::try_from(stored).ok().and_then(|f| f.checked_mul(ch)).filter(|&n| n as u64 <= MAX_SAMPLES) else {
        notes.push(format!("the tag stores {stored} frames, out of range; {decoded} decoded frames kept"));
        return;
    };
    pcm.samples.resize(want, 0);
    let what = if decoded > stored { "cut to it" } else { "the rest filled with silence, as the game does" };
    notes.push(format!("decoded {decoded} frames, the tag stores {stored}: {what}"));
}

/// Keep at most `frames` frames of `pcm` (the game's submitted length),
/// noting the cut.
fn cap_frames(pcm: &mut DecodedPcm, frames: u64, notes: &mut Vec<String>) {
    let ch = usize::from(pcm.channels.max(1));
    let decoded = (pcm.samples.len() / ch) as u64;
    if frames >= decoded {
        return;
    }
    let keep = usize::try_from(frames).unwrap_or(usize::MAX).saturating_mul(ch);
    pcm.samples.truncate(keep);
    notes.push(format!("the game submits {frames} of {decoded} frames (.fsb.info end hint, {FSB_CHUNK_BYTES}-byte chunks: odst-submission.md)"));
}

fn id_text(id: Option<u32>) -> String {
    match id {
        Some(id) => format!("{id:#010x}"),
        None => "(none)".to_owned(),
    }
}

/// Interleaved `i16` → interleaved `f32` in `[-1, 1)`, trimmed to whole
/// frames, with its length checked.
fn clip_from_pcm(media: &MediaRef, pcm: &DecodedPcm, mut notes: Vec<String>) -> Result<Clip, DecodeError> {
    if pcm.channels == 0 {
        return Err((SilenceReason::CorruptData, "decoded with no channels".to_owned()));
    }
    if pcm.sample_rate == 0 {
        return Err((SilenceReason::CorruptData, "decoded at a 0 Hz sample rate".to_owned()));
    }
    let ch = usize::from(pcm.channels);
    let frames = pcm.samples.len() / ch;
    if frames == 0 {
        return Err((SilenceReason::CorruptData, "decoded to no frames".to_owned()));
    }
    let valid = frames
        .checked_mul(ch)
        .filter(|&n| n as u64 <= MAX_SAMPLES)
        .ok_or_else(|| (SilenceReason::CorruptData, format!("decoded length out of range: {frames} frames × {ch} channels")))?;
    let extra = pcm.samples.len().saturating_sub(valid);
    if extra > 0 {
        notes.push(format!("{extra} trailing samples past the last whole frame dropped"));
    }
    let samples: Vec<f32> = pcm.samples.get(..valid).unwrap_or(&[]).iter().map(|&s| f32::from(s) / 32768.0).collect();
    Ok(Clip {
        media: media.id,
        channels: pcm.channels,
        sample_rate: pcm.sample_rate,
        frames: frames as u64,
        samples: Arc::from(samples),
        loop_span: None,
        seek_anchors: None,
        markers: Vec::new(),
        reach_chunks: Vec::new(),
        vorbis_lap: None,
        language_bank: None,
        label: media.label.clone(),
        notes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_sim::sound::sound_media::ResourceStamp;

    fn inline(codec: InlineCodec, bytes: Vec<u8>, pieces: Vec<(usize, usize)>) -> MediaRef {
        let stamp = ResourceStamp { source: "test".to_owned(), tag: "t".to_owned(), ..ResourceStamp::default() };
        MediaRef {
            id: MediaRef::id_of(&stamp, 0, 0, 0),
            source: MediaSource::Inline {
                codec,
                channels: 2,
                sample_rate: 44_100,
                bytes: Arc::from(bytes),
                pieces: Arc::from(pieces),
                chunks: Arc::from(Vec::<usize>::new()),
                stored_frames: None,
            },
            stamp,
            label: "t".to_owned(),
            pitch_range: 0,
            permutation: 0,
            marker_chunk_ends: Vec::new().into(),
            reach_chunks: None,
        }
    }

    #[test]
    fn synthetic_decodes_deterministically() {
        let media = MediaRef::synthetic("tone", 480, 2, 48_000, 1_000.0);
        let a = decode(&media, &mut BankCache::new()).unwrap();
        let b = decode(&media, &mut BankCache::new()).unwrap();
        assert_eq!(a.frames, 480);
        assert_eq!(a.channels, 2);
        assert_eq!(a.samples.len(), 960);
        assert_eq!(a.samples, b.samples);
        // A quarter period in (12 frames of a 48-frame period) is the peak.
        assert!((a.sample(12, 0) - 0.25).abs() < 1e-6);
        assert_eq!(a.sample(12, 0), a.sample(12, 1));
    }

    #[test]
    fn zero_hertz_is_silence() {
        let media = MediaRef::synthetic("quiet", 100, 1, 48_000, 0.0);
        let clip = decode(&media, &mut BankCache::new()).unwrap();
        assert_eq!(clip.frames, 100);
        assert!(clip.samples.iter().all(|&s| s == 0.0));
    }

    #[test]
    fn pcm_pieces_join_in_play_order() {
        // Two pieces of one stereo frame each, little-endian, played second
        // half first.
        let bytes = vec![1, 0, 2, 0, 3, 0, 4, 0];
        let media = inline(InlineCodec::Pcm { big_endian: false }, bytes, vec![(4, 8), (0, 4)]);
        let clip = decode(&media, &mut BankCache::new()).unwrap();
        assert_eq!(clip.frames, 2);
        assert_eq!(clip.sample(0, 0), 3.0 / 32768.0);
        assert_eq!(clip.sample(1, 1), 2.0 / 32768.0);
    }

    #[test]
    fn the_stored_length_cuts_or_fills_the_decode() {
        let bytes = vec![1, 0, 2, 0, 3, 0, 4, 0];
        let with_stored = |stored: Option<u64>| {
            let mut media = inline(InlineCodec::Pcm { big_endian: false }, bytes.clone(), vec![(0, 8)]);
            if let MediaSource::Inline { stored_frames, .. } = &mut media.source {
                *stored_frames = stored;
            }
            decode(&media, &mut BankCache::new()).unwrap()
        };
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
        let media = inline(InlineCodec::Pcm { big_endian: false }, vec![0; 4], vec![(0, 64)]);
        let Err((reason, _)) = decode(&media, &mut BankCache::new()) else { panic!("decoded") };
        assert_eq!(reason, SilenceReason::CorruptData);
    }

    #[test]
    fn wwise_is_unsupported_here() {
        let mut media = MediaRef::synthetic("w", 1, 1, 48_000, 0.0);
        media.source = MediaSource::WwiseEvent { packages: PathBuf::new(), event: "play_x".to_owned(), event_id: 1, language: None };
        let Err((reason, _)) = decode(&media, &mut BankCache::new()) else { panic!("decoded") };
        assert_eq!(reason, SilenceReason::UnsupportedVersion);
    }

    #[test]
    fn missing_wwise_packages_are_unavailable() {
        let mut media = MediaRef::synthetic("w", 1, 1, 48_000, 0.0);
        media.source = MediaSource::Wem { packages: PathBuf::from("/nonexistent/blam-audio-test/sound/pc"), language: None, file_id: 828_956_482, bank_id: None, location: WemLocation::Streamed, looping: true };
        let Err((reason, _)) = decode(&media, &mut BankCache::new()) else { panic!("decoded") };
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
        let mut pcm = DecodedPcm { samples: vec![1; 2 * 211_765], channels: 2, sample_rate: 48_000 };
        let mut notes = Vec::new();
        cap_frames(&mut pcm, 196_608, &mut notes);
        assert_eq!(pcm.samples.len(), 2 * 196_608);
        assert_eq!(notes.len(), 1);
    }

    #[test]
    fn reach_fsb_chunks_use_pcm_stride_and_the_submitted_end() {
        let row = FsbInfoRow { id: 0, size: (2 * FSB_CHUNK_BYTES + 400) as u32, channels: 2, width: 2, first: 0, last: 0 };
        let step = FSB_CHUNK_BYTES / 4;
        let end = row.submitted_frames().unwrap();
        assert_eq!(row.reach_chunks(end), vec![(step, false), (2 * step, false), (2 * step + 100, true)]);

        let row = FsbInfoRow { last: (step - 1) as u32, ..row };
        assert_eq!(row.reach_chunks(row.submitted_frames().unwrap()), vec![(step, true)]);
    }

    #[test]
    #[ignore = "needs Reach's Boneyard tags and sfx.fsb; set BLAM_TEST_HREK"]
    fn reach_boneyard_wind_uses_the_bank_chunk_layout_with_empty_loose_rows() {
        use blam_sim::sound::looping_sound_definitions::read_looping_sound;
        use blam_sim::sound::sound_definitions::{SoundReadOptions, read_sound_definition};
        use blam_sim::tag_files::BackendTags;
        use blam_tags::game::GameId;
        use blam_tags::test_kits::{definitions_root, kit_tags};

        let Some(root) = kit_tags("BLAM_TEST_HREK") else { return };
        let options = SoundReadOptions { tags_root: root.clone(), ..SoundReadOptions::default() };
        let tags = BackendTags::kit_folder(GameId::HaloReach, root, definitions_root());
        let looping = read_looping_sound(&tags, "sound\\levels\\solo\\m70\\boneyard_wind\\boneyard_wind").unwrap();
        assert_eq!(looping.tracks.len(), 2);
        let mut banks = BankCache::new();
        for track in &looping.tracks {
            let sound = read_sound_definition(&tags, track.r#loop.as_deref().unwrap(), &options);
            let first = sound.media.first().expect("the first loose permutation");
            assert!(first.reach_chunks.as_ref().is_some_and(|chunks| chunks.is_empty()));
            let clip = decode(first, &mut banks).unwrap();
            // reach-timing.md: the first pair have 425,761 stereo frames.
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

    /// h3-stream-retirement.md / h2amp-voice.md: the extent says when a
    /// decode is short of its declared length and when it is all zero.
    #[test]
    fn the_extent_flags_short_and_silent_decodes() {
        let full = DecodeExtent { decoded: 10, declared: Some(10), silent: false };
        assert_eq!(full.short_of_declared(), None);
        assert_eq!(DecodeExtent { decoded: 4, ..full }.short_of_declared(), Some((4, 10)));
        assert_eq!(DecodeExtent { declared: None, ..full }.short_of_declared(), None);
        // A zero PCM tag decodes to silence and says so; a synthetic
        // silence is intended and does not.
        let (clip, extent) = decode_with_extent(&inline(InlineCodec::Pcm { big_endian: false }, vec![0; 8], Vec::new()), &mut BankCache::new()).unwrap();
        assert!(extent.silent);
        assert_eq!(extent.declared, None);
        assert!(clip.notes.iter().any(|n| n.contains("decoded to silence")), "{:?}", clip.notes);
        let (clip, extent) = decode_with_extent(&MediaRef::synthetic("quiet", 100, 1, 48_000, 0.0), &mut BankCache::new()).unwrap();
        assert!(!extent.silent);
        assert!(clip.notes.is_empty());
        let (_, extent) = decode_with_extent(&inline(InlineCodec::Pcm { big_endian: false }, vec![1, 0, 2, 0], Vec::new()), &mut BankCache::new()).unwrap();
        assert!(!extent.silent);
        assert_eq!(extent.decoded, 1);
    }

    #[test]
    fn missing_banks_are_unavailable() {
        let mut media = MediaRef::synthetic("f", 1, 1, 48_000, 0.0);
        media.source = MediaSource::Fmod {
            tags_root: PathBuf::from("/nonexistent/blam-audio-test/tags"),
            subsound_id: Some(7),
            key: "loop".to_owned(),
            language: None,
            allow_name_fallback: false,
            localized: Some(true),
            audition: false,
        };
        let Err((reason, _)) = decode(&media, &mut BankCache::new()) else { panic!("decoded") };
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
        let chain = inline(InlineCodec::OggVorbis, bytes, vec![(0, a.len()), (a.len(), a.len() + b.len())]);
        let clip = decode(&chain, &mut BankCache::new()).unwrap();
        assert_eq!(clip.frames as usize, alone_a.frame_count() + alone_b.frame_count());
        assert!(clip.notes.iter().any(|n| n.contains("crosslapped at 1 join")), "{:?}", clip.notes);
        let lap = clip.vorbis_lap.as_deref().expect("lap state");
        assert!(lap.has_tail());
        // The same two recordings queued one after the other.
        let first = decode(&inline(InlineCodec::OggVorbis, a, Vec::new()), &mut BankCache::new()).unwrap();
        let second = decode(&inline(InlineCodec::OggVorbis, b.clone(), Vec::new()), &mut BankCache::new()).unwrap();
        let head = second.crosslapped_head(&first).expect("a crosslapped head");
        let split = alone_a.samples.len();
        assert_eq!(head.len(), lap.head_half_short.min(lap.half_short) * 2);
        for (i, h) in head.iter().enumerate() {
            assert!((h - clip.samples[split + i]).abs() <= 2.0 / 32768.0, "sample {i}");
        }
        assert_ne!(&head[..], &second.samples[..head.len()], "the overlap changes the head");
        // A clip with no lap state (another codec) is played as decoded.
        let pcm = decode(&inline(InlineCodec::Pcm { big_endian: false }, vec![0; 8], Vec::new()), &mut BankCache::new()).unwrap();
        assert!(pcm.crosslapped_head(&first).is_none());
        assert!(second.crosslapped_head(&pcm).is_none());
    }

    /// A changed language bank drops its own `.fsb.info` rows and keeps
    /// `sfx.fsb`'s.
    #[test]
    fn a_language_bank_change_keeps_the_sfx_rows() {
        let mut banks = BankCache::new();
        let row = FsbInfoRow { id: 1, size: 4, channels: 1, width: 2, first: 0, last: 0 };
        banks.infos.insert(PathBuf::from("fmod/pc/German.fsb"), Some(Arc::new(vec![row])));
        banks.infos.insert(PathBuf::from("fmod/pc/sfx.fsb"), Some(Arc::new(vec![row])));
        banks.invalidate_language_bank("german");
        assert!(!banks.infos.contains_key(Path::new("fmod/pc/German.fsb")));
        assert!(banks.infos.contains_key(Path::new("fmod/pc/sfx.fsb")));
    }

    /// The Halo CE kit's `sound\music\battle1\in` (a30 `a30_03`): its
    /// chain decodes crosslapped, every frame kept, and its join differs
    /// from the independently decoded pieces only inside the lap
    /// (ce-vorbis.md: 1 of 1 join changed).
    #[test]
    #[ignore = "needs the Halo CE kit; set BLAM_TEST_HCEEK"]
    fn ce_battle1_in_is_crosslapped() {
        use blam_sim::sound::sound_definitions::{read_sound_definition, SoundReadOptions};
        let Some(tags) = blam_tags::test_kits::kit_tags("BLAM_TEST_HCEEK") else { return };
        let backend = blam_sim::tag_files::BackendTags::kit_folder(blam_tags::game::GameId::HaloCe, tags.clone(), blam_tags::test_kits::definitions_root());
        let options = SoundReadOptions { tags_root: tags, ..SoundReadOptions::default() };
        let definition = read_sound_definition(&backend, "sound\\music\\battle1\\in", &options);
        let media = definition
            .media
            .iter()
            .find(|m| matches!(&m.source, MediaSource::Inline { codec: InlineCodec::OggVorbis, pieces, .. } if pieces.len() > 1))
            .unwrap_or_else(|| panic!("no chained Ogg permutation: {:?}", definition.notes));
        let MediaSource::Inline { bytes, pieces, .. } = &media.source else { unreachable!() };
        let clip = decode(media, &mut BankCache::new()).expect("decodes");
        assert!(clip.notes.iter().any(|n| n.contains("crosslapped")), "{:?}", clip.notes);
        let alone: Vec<DecodedPcm> = pieces.iter().map(|&(a, b)| blam_tags::audio::decode_ogg_vorbis(&bytes[a..b]).expect("piece")).collect();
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
        use blam_sim::sound::sound_definitions::{read_sound_definition, SoundReadOptions};
        let Some(tags) = blam_tags::test_kits::kit_tags("BLAM_TEST_HREK") else { return };
        let tag = tags.join("sound").join("device_machines").join("omaha").join("terminals_reach").join("right_bump.sound");
        if !tag.is_file() {
            blam_tags::test_kits::skip_missing("BLAM_TEST_HREK", &tag);
            return;
        }
        let backend = blam_sim::tag_files::BackendTags::kit_folder(blam_tags::game::GameId::HaloReach, tags.clone(), blam_tags::test_kits::definitions_root());
        let options = SoundReadOptions { tags_root: tags, ..SoundReadOptions::default() };
        let definition = read_sound_definition(&backend, "sound\\device_machines\\omaha\\terminals_reach\\right_bump", &options);
        let media = definition
            .media
            .iter()
            .find(|m| m.label.contains("terminal_cursorr"))
            .unwrap_or_else(|| panic!("no terminal_cursorr permutation: {:?} {:?}", definition.media.iter().map(|m| &m.label).collect::<Vec<_>>(), definition.notes));
        assert!(matches!(&media.source, MediaSource::Fmod { audition: false, .. }), "{:?}", media.source);
        let (clip, extent) = decode_with_extent(media, &mut BankCache::new()).expect("decodes");
        eprintln!("terminal_cursorr: {} frames, {} ch, {} Hz, notes {:?}", clip.frames, clip.channels, clip.sample_rate, clip.notes);
        assert_eq!(clip.channels, 2);
        assert_eq!(clip.frames, 9_957);
        assert_eq!(clip.samples.len(), 9_957 * 2, "no frames past the recording");
        assert_eq!(extent.short_of_declared(), None);
        assert!(clip.samples.iter().any(|&s| s != 0.0), "decoded audio, not silence");
    }
}
