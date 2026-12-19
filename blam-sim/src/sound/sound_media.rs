//! Where a recording's bytes live (spec §7.1): what the plan hands the
//! session so its media service can find, read and decode a recording. The
//! simulation never decodes; it only describes.
//!
//! - **Inline** (Halo CE, Halo 2): the bytes are in the `sound` tag. Halo CE
//!   stores one stream per permutation (Ogg Vorbis, Xbox ADPCM, PCM), and a
//!   long sound as a chain of pieces; Halo 2 stores a permutation per
//!   language, each split into chunks (Opus chunks are one stream).
//! - **FMOD** (Halo 3, ODST, Reach): the bytes are a subsound in
//!   `<game>/fmod/pc/*.fsb`, found by the engine's subsound id hash (exact)
//!   or the permutation's leaf name (legacy fallback, never in scene mode).
//! - **Wwise** (Halo 4, Halo 2 Anniversary MP): an event in the game's
//!   packages; executed by the Wwise spec's runtime.

use std::path::PathBuf;
use std::sync::Arc;

use crate::sound::sound_ids::{MediaId, StableHasher};

/// A codec for tag-inline audio.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InlineCodec {
    OggVorbis,
    /// Halo 2's Opus: an entry's chunks are one stream.
    Opus,
    XboxAdpcm,
    /// Interleaved 16-bit PCM.
    Pcm { big_endian: bool },
}

impl InlineCodec {
    pub fn label(self) -> &'static str {
        match self {
            InlineCodec::OggVorbis => "Ogg Vorbis",
            InlineCodec::Opus => "Opus",
            InlineCodec::XboxAdpcm => "Xbox ADPCM",
            InlineCodec::Pcm { .. } => "PCM",
        }
    }
}

/// Where a recording comes from.
#[derive(Debug, Clone, PartialEq)]
pub enum MediaSource {
    /// Bytes stored in the tag. `pieces` holds each piece's byte range in
    /// `bytes` in play order (a Halo CE chain); one piece for most sounds.
    /// `chunks` are Halo 2's chunk offsets into `bytes` (empty: one stream).
    /// `stored_frames` is the decoded length the tag records, when it
    /// records one (Halo CE Ogg: the `+56` byte counts of the chain's
    /// pieces; Halo 2: the language entry's stored count): the decode plays
    /// exactly that many frames, as CE's wrapper reads to its count
    /// (ce-vorbis.md).
    Inline { codec: InlineCodec, channels: u16, sample_rate: u32, bytes: Arc<[u8]>, pieces: Arc<[(usize, usize)]>, chunks: Arc<[usize]>, stored_frames: Option<u64> },
    /// A Halo 3 / ODST / Reach FMOD subsound. `tags_root` is the kit's tags
    /// folder (the banks sit beside it); `subsound_id` the engine's
    /// `fmod bank subsound id hash` when the tag path is known; `key` the
    /// permutation's leaf name; `language` the selected language (`None`:
    /// the default).
    ///
    /// `localized` is the sound class's multilingual flag: `Some(true)`
    /// looks the id up in the language bank only, `Some(false)` in
    /// `sfx.fsb` only, and a miss is never retried in the other bank
    /// (classic-language.md; Reach routes by the same flag,
    /// language-route.md); `None` (the class is unknown) searches the
    /// language bank, then `sfx.fsb`.
    ///
    /// `audition` keeps the whole decoded subsound: an explicit audition
    /// plays the recording as stored. Scene playback (`false`, what the
    /// world builds) submits only the chunks the bank's `.fsb.info` row
    /// counts (ODST's `old_mombasa_quiet` submits 196,608 of 211,765
    /// frames: odst-submission.md, sync-pcm.md).
    Fmod { tags_root: PathBuf, subsound_id: Option<u32>, key: String, language: Option<String>, allow_name_fallback: bool, localized: Option<bool>, audition: bool },
    /// A Halo 4 / H2AMP Wwise event, by name and hashed id. Executed only by
    /// the Wwise runtime; the classic path reports `UnsupportedVersion`.
    WwiseEvent { packages: PathBuf, event: String, event_id: u32, language: Option<String> },
    /// A WEM the Wwise runtime registered for a Sound object it resolved
    /// (`wwise-execution.md` W1): `file_id` is the source's media id (the
    /// `DIDX` entry of an embedded source, the stream package entry of a
    /// streamed one); `bank_id` the bank whose `DATA` holds an embedded
    /// source; `location` where the bytes are. A prefetched source is read
    /// whole from the stream package (its prefix and continuation are the
    /// same file). With `looping` the clip ends at the WEM's `smpl` loop end
    /// (the first lap plays `[0, loop end)`, later laps `[loop start, loop
    /// end)`; valhalla-wrap.md uses the measured native loop bounds).
    Wem { packages: PathBuf, language: Option<String>, file_id: u32, bank_id: Option<u32>, location: WemLocation, looping: bool },
    /// Synthetic test media: `frames` of a sine at `hertz` (`0`: silence),
    /// `channels` wide at `sample_rate`. Replay fixtures use it so they need
    /// no kit.
    Synthetic { frames: u64, channels: u16, sample_rate: u32, hertz: f32, amplitude: f32 },
}

/// Where a Wwise source's bytes are (`hirc_records::MediaLocation`, as the
/// simulation names it: it does not depend on the audio feature).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WemLocation {
    /// In a bank's `DATA` chunk, indexed by `DIDX`.
    Embedded,
    /// A loose `.wem` in a stream package.
    Streamed,
    /// Streamed, with a prefix held in a bank: read whole from the stream
    /// package.
    Prefetch,
    /// An external source's WEM, bound at post time: looked up in the
    /// packages' AKPK external table by FNV-1 64 of `%u.wem`
    /// (external-tags.md #4-5).
    External,
}

/// A Wwise short id: the 32-bit FNV-1 hash of the lowercased name (Wwise's
/// `GetIDFromString`; ported from blam-tags `audio::wwise::fnv::hash_name`,
/// which sits behind the `audio` feature this crate does not use).
pub fn wwise_short_id(name: &str) -> u32 {
    const OFFSET_BASIS: u32 = 2_166_136_261;
    const PRIME: u32 = 16_777_619;
    name.bytes().fold(OFFSET_BASIS, |h, b| h.wrapping_mul(PRIME) ^ u32::from(b.to_ascii_lowercase()))
}

/// The Wwise package folder beside a kit's tags folder: `<game>/sound/pc`
/// (blam-tags `audio::wwise_package_dir`, copied for the same reason as
/// [`wwise_short_id`]).
pub fn wwise_package_dir(tags_root: &std::path::Path) -> PathBuf {
    tags_root.parent().unwrap_or(tags_root).join("sound").join("pc")
}

/// What a recording depends on, so an edit or a language change replaces
/// exactly the recordings it affects (spec §3.1 `ResourceStamp`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct ResourceStamp {
    /// The kit / backend identity (its tags folder).
    pub source: String,
    /// The sound tag's path and the revision it was read at (bumped by the
    /// host on every edit of an open document; 0 for a file on disk).
    pub tag: String,
    pub revision: u64,
    /// The selected language and the H2 edition, where they apply.
    pub language: Option<String>,
    pub edition: Option<String>,
}

/// One recording the plan knows: its id, source, and a label for traces.
#[derive(Debug, Clone, PartialEq)]
pub struct MediaRef {
    pub id: MediaId,
    pub source: MediaSource,
    pub stamp: ResourceStamp,
    /// `sound\…\loop` · pitch range · permutation, for traces and the card.
    pub label: String,
    /// The pitch range and permutation it was read from.
    pub pitch_range: u16,
    pub permutation: u16,
    /// Where the recording's marker chunks end, as fractions of its length
    /// (`0..=1`, ascending): Reach's permutation chunks whose `encoded size
    /// and flags` word has bit 27 (`can transition`) or bit 29 set, each at
    /// the cumulative encoded size through it over the total
    /// (`sound_definitions::reach_marker_chunk_ends`). The sound source
    /// stamps the marker counter when it retires such a chunk
    /// (`reach_tag_test` `0x1405B8D40`, loop-scheduler.md); the session
    /// reports each crossing as `PlaybackFeedback::ChunkMarker`. Empty for
    /// every other title and for a recording with no marker chunk.
    pub marker_chunk_ends: Arc<[f32]>,
    /// Reach's authored chunk layout, including unmarked chunks. `Some`
    /// identifies a Reach recording even when its loose language block is
    /// empty; the runtime bank's `.fsb.info` layout takes precedence.
    pub reach_chunks: Option<Arc<[ReachChunk]>>,
}

/// One Reach tag chunk. The end is a fraction of the decoded recording
/// for the fixed-block PC encodings; runtime FMOD chunks use frame indices.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReachChunk {
    pub end: f32,
    pub can_transition: bool,
}

impl MediaRef {
    /// The id of a recording: a stable hash of its stamp and the identity
    /// inside the tag (pitch range, permutation, language entry).
    pub fn id_of(stamp: &ResourceStamp, pitch_range: u16, permutation: u16, entry: u32) -> MediaId {
        let mut h = StableHasher::default();
        h.str(&stamp.source).str(&stamp.tag).u64(stamp.revision);
        h.str(stamp.language.as_deref().unwrap_or("")).str(stamp.edition.as_deref().unwrap_or(""));
        h.u64(u64::from(pitch_range)).u64(u64::from(permutation)).u64(u64::from(entry));
        MediaId(h.finish())
    }

    /// A synthetic recording for tests and replay fixtures.
    pub fn synthetic(label: &str, frames: u64, channels: u16, sample_rate: u32, hertz: f32) -> Self {
        let stamp = ResourceStamp { source: "synthetic".to_owned(), tag: label.to_owned(), ..ResourceStamp::default() };
        let id = Self::id_of(&stamp, 0, 0, 0);
        MediaRef { id, source: MediaSource::Synthetic { frames, channels, sample_rate, hertz, amplitude: 0.25 }, stamp, label: label.to_owned(), pitch_range: 0, permutation: 0, marker_chunk_ends: Vec::new().into(), reach_chunks: None }
    }

    /// The same recording for an explicit audition: an FMOD subsound keeps
    /// its whole decoded length (`MediaSource::Fmod::audition`), under an id
    /// of its own so the scene's capped clip and the audition's full one
    /// never share a cache entry. Other sources are returned unchanged.
    pub fn for_audition(&self) -> MediaRef {
        let mut media = self.clone();
        if let MediaSource::Fmod { audition, .. } = &mut media.source
            && !*audition
        {
            *audition = true;
            media.reach_chunks = None;
            let mut h = StableHasher::default();
            h.u64(self.id.0).str("audition");
            media.id = MediaId(h.finish());
        }
        media
    }

    /// Whether the recording is known before it is read to be playable by
    /// the classic path.
    pub fn is_classic(&self) -> bool {
        !matches!(self.source, MediaSource::WwiseEvent { .. } | MediaSource::Wem { .. })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_audition_keeps_the_whole_subsound_under_its_own_id() {
        let mut scene = MediaRef::synthetic("f", 1, 1, 48_000, 0.0);
        scene.source = MediaSource::Fmod {
            tags_root: PathBuf::from("tags"),
            subsound_id: Some(7),
            key: "loop".to_owned(),
            language: None,
            allow_name_fallback: false,
            localized: None,
            audition: false,
        };
        let audition = scene.for_audition();
        assert!(matches!(audition.source, MediaSource::Fmod { audition: true, .. }));
        assert_ne!(audition.id, scene.id);
        assert_eq!(audition.for_audition().id, audition.id, "idempotent");
        let tone = MediaRef::synthetic("t", 1, 1, 48_000, 0.0);
        assert_eq!(tone.for_audition(), tone);
    }

    #[test]
    fn wwise_short_ids_match_the_banks() {
        // blam-tags `fnv.rs` vector (the H4 sfxbank HIRC), and the
        // `player_type` switch values of wwise-runtime.md §3.
        assert_eq!(wwise_short_id("play_m30_a_60_sfx"), 848_788_103);
        assert_eq!(wwise_short_id("PLAY_M30_A_60_SFX"), 848_788_103);
        assert_eq!(wwise_short_id("player_type"), 2_880_364_041);
        assert_eq!(wwise_short_id("player"), 1_069_431_850);
        assert_eq!(wwise_short_id("non_player"), 4_050_553_174);
    }
}
