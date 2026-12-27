//! Where a recording's bytes live (spec §7.1): what the plan hands the
//! session so its media service can find, read and decode a recording. The
//! simulation never decodes; it only describes.
//!
//! - **In the tag** (Halo CE, Halo 2): the bytes are in the `sound` tag. Halo
//!   CE stores one stream per permutation (Ogg Vorbis, Xbox ADPCM, PCM), and
//!   a long sound as a chain of pieces; Halo 2 stores a permutation per
//!   language, each split into chunks (Opus chunks are one stream). A
//!   description says where they are ([`TagSamples`]) and holds none of them:
//!   whoever decodes reads just that range of the tag.
//! - **FMOD** (Halo 3, ODST, Reach): the bytes are a subsound in
//!   `<game>/fmod/pc/*.fsb`, found by the engine's subsound id hash (exact)
//!   or the permutation's leaf name (legacy fallback, never in scene mode).
//! - **Wwise** (Halo 4, Halo 2 Anniversary MP): an event in the game's
//!   packages; executed by the Wwise spec's runtime.
//!
//! **A recording is named by what it is.** Its id ([`MediaRef::id_of`]) is
//! made from its place and from its content, never from the version of the tag
//! or from the plan that named it. A plan made again after an edit, a save or
//! an undo gives every untouched recording the id it had, so nothing that
//! plays is cut and nothing is decoded twice.

use std::fmt::Write as _;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::tag_files::TagFileName;
use blam_tags::{StoreId, TagBytes, TagDataAt, TagField, TagLoadError, TagStore};

use crate::sound::sound_commands::{ExternalSourceBinding, SilenceReason};
use crate::sound::sound_definitions::SoundDefinition;
use crate::sound::sound_ids::{MediaId, StableHasher};
use crate::sound::{sound_definitions_halo1, sound_definitions_halo2};
use crate::tag_files::runtime_tag::BuildContext;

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

/// One piece of a recording as a reader found it in an open tag: its place,
/// and its bytes where the tag has them in memory.
pub(crate) struct Piece {
    pub at: TagDataAt,
    read: Option<TagBytes>,
}

impl Piece {
    /// The bytes of the data field `field`, one piece. `None` when it is no
    /// data field, or an empty one.
    pub(crate) fn whole(field: &TagField<'_>) -> Option<Piece> {
        Some(Piece { at: field.data_at()?, read: field.data_shared() })
    }

    /// Part `range` of this piece.
    fn part(&self, range: Range<usize>) -> Piece {
        Piece { at: self.at.part(range.clone()), read: self.read.as_ref().and_then(|bytes| bytes.part(range)) }
    }

    /// This piece cut at `offsets` (from its start, in any order; those at or
    /// past its ends cut nothing).
    pub(crate) fn split(self, offsets: &[usize]) -> Vec<Piece> {
        let len = self.at.len();
        let mut bounds: Vec<usize> = offsets.iter().copied().filter(|&offset| offset > 0 && offset < len).collect();
        if bounds.is_empty() {
            return vec![self];
        }
        bounds.extend([0, len]);
        bounds.sort_unstable();
        bounds.dedup();
        bounds.windows(2).map(|bound| self.part(bound[0]..bound[1])).collect()
    }
}

/// Adds one piece to the hash of a recording's samples. The length is part of
/// it: the same bytes cut elsewhere are another chain of streams.
fn hash_piece(hasher: &mut StableHasher, bytes: &[u8]) {
    hasher.u64(bytes.len() as u64).write(bytes);
}

/// Where Halo CE's and Halo 2's samples lie. Holds no tag and no samples.
#[derive(Clone)]
pub struct TagSamples {
    pub store: TagStore,
    pub tag: TagFileName,
    /// The recording's pieces in play order, each a range of the tag: Halo
    /// CE's chained permutations, each a stream of its own; Halo 2's chunks.
    /// Opus chunks are one stream and are one piece here.
    pub pieces: Arc<[TagDataAt]>,
    /// [`StableHasher`] over the pieces' lengths and bytes, as
    /// [`MediaRef::content`] has it.
    pub hash: u64,
    /// To find the pieces again when the tag was saved meanwhile: `(pitch
    /// range, permutation, entry)`, language and edition. The entry is Halo
    /// 2's language row (`sound_definitions_halo2::entry_id`), 0 elsewhere.
    pub place: (u16, u16, u32),
    /// The language of Halo 2's row; `None` for a layout without rows.
    pub language: Option<Arc<str>>,
    pub h2_remastered: bool,
}

impl std::fmt::Debug for TagSamples {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TagSamples")
            .field("tag", &self.tag.name)
            .field("place", &self.place)
            .field("language", &self.language)
            .field("h2_remastered", &self.h2_remastered)
            .field("pieces", &self.pieces.len())
            .field("hash", &format_args!("{:016x}", self.hash))
            .finish_non_exhaustive()
    }
}

/// The same samples of the same tag, whatever version of it they were found
/// in: a definition read again after a save equals the one before.
impl PartialEq for TagSamples {
    fn eq(&self, other: &Self) -> bool {
        self.tag == other.tag && self.place == other.place && self.hash == other.hash && self.language == other.language && self.h2_remastered == other.h2_remastered
    }
}

/// The samples of a recording, read.
#[derive(Debug, Clone, PartialEq)]
pub struct InlineSamples {
    /// One piece after the other.
    pub bytes: Vec<u8>,
    /// Where each piece ends in `bytes`.
    pub pieces: Vec<usize>,
}

impl TagSamples {
    /// Describe `pieces` of `tag`, reading those the tag does not have in
    /// memory once for their hash.
    pub(crate) fn describe(cx: &BuildContext<'_>, tag: TagFileName, pieces: Vec<Piece>, place: (u16, u16, u32), language: Option<Arc<str>>, h2_remastered: bool) -> Result<Self, TagLoadError> {
        let mut hasher = StableHasher::default();
        for piece in &pieces {
            match &piece.read {
                Some(bytes) => hash_piece(&mut hasher, bytes),
                None => hash_piece(&mut hasher, &cx.read_data(&piece.at)?),
            }
        }
        Ok(TagSamples {
            store: cx.kit().store().clone(),
            tag,
            pieces: pieces.into_iter().map(|piece| piece.at).collect(),
            hash: hasher.finish(),
            place,
            language,
            h2_remastered,
        })
    }

    /// The bytes, one piece after the other, with the piece ends. If the tag
    /// is another version now, the pieces are looked up again; other samples
    /// give [`SilenceReason::Stale`] (not tried again: the plan that follows
    /// the edit names the new recording). Any thread; blocks on the disk.
    pub fn read(&self) -> Result<InlineSamples, (SilenceReason, String)> {
        let read = match self.gather(&self.pieces) {
            Err(TagLoadError::Changed { .. }) => match self.find_again() {
                Ok(Some(pieces)) => self.gather(&pieces),
                Ok(None) => return Err(self.stale("the tag has no such recording any more")),
                Err(error) => Err(error),
            },
            read => read,
        };
        // A disk that did not answer, or a save in between, may be over the
        // next time: a reason that is tried again.
        let (samples, hash) = read.map_err(|error| (SilenceReason::MissingMedia, error.to_string()))?;
        if hash != self.hash {
            return Err(self.stale("the tag holds other samples now"));
        }
        Ok(samples)
    }

    fn stale(&self, why: &str) -> (SilenceReason, String) {
        (SilenceReason::Stale, format!("sound {}: {why}", self.tag.name))
    }

    /// The bytes of `pieces`, and their hash.
    fn gather(&self, pieces: &[TagDataAt]) -> Result<(InlineSamples, u64), TagLoadError> {
        let mut hasher = StableHasher::default();
        // A single inline stream (including concatenated H2 Opus chunks)
        // already has the final byte order. Keep the source range allocation.
        if let [at] = pieces {
            let bytes = self.store.read_data(at)?.into_vec();
            hash_piece(&mut hasher, &bytes);
            return Ok((InlineSamples { pieces: vec![bytes.len()], bytes }, hasher.finish()));
        }
        let mut out = InlineSamples { bytes: Vec::with_capacity(pieces.iter().map(TagDataAt::len).sum()), pieces: Vec::with_capacity(pieces.len()) };
        for at in pieces {
            let bytes = self.store.read_data(at)?;
            hash_piece(&mut hasher, &bytes);
            out.bytes.extend_from_slice(&bytes);
            out.pieces.push(out.bytes.len());
        }
        Ok((out, hasher.finish()))
    }

    /// The pieces in the tag as it is now. `Ok(None)`: it has no such place.
    fn find_again(&self) -> Result<Option<Vec<TagDataAt>>, TagLoadError> {
        let skim = self.store.view().skim(&self.tag)?;
        let found = match self.store.game() {
            Some(GameId::HaloCe) => sound_definitions_halo1::pieces_at(&skim.root(), self.place),
            Some(GameId::Halo2) => sound_definitions_halo2::pieces_at(&skim.root(), self.place, self.language.as_deref()),
            // No other game keeps samples in its tags.
            Some(GameId::Halo2Amp | GameId::Halo3 | GameId::Halo3Odst | GameId::HaloReach | GameId::Halo4 | GameId::CampaignEvolved | GameId::Halo5 | GameId::HaloCeSpeartest) | None => None,
        };
        Ok(found.map(|pieces| pieces.into_iter().map(|piece| piece.at).collect()))
    }
}

/// Where a recording comes from.
#[derive(Debug, Clone, PartialEq)]
pub enum MediaSource {
    /// Samples stored in the tag. `stored_frames` is the decoded length the
    /// tag records, when it records one (Halo CE Ogg: the `+56` byte counts
    /// of the chain's pieces; Halo 2: the language entry's stored count): the
    /// decode plays exactly that many frames, as CE's wrapper reads to its
    /// count (ce-vorbis.md).
    InTag { samples: TagSamples, codec: InlineCodec, channels: u16, sample_rate: u32, stored_frames: Option<u64> },
    /// A Halo 3 / ODST / Reach FMOD subsound. `tags_root` is the kit's tags
    /// folder (the banks sit beside it); `subsound_id` the engine's
    /// `fmod bank subsound id hash` when the tag path is known; `key` the
    /// permutation's leaf name; `language` the selected language (`None`:
    /// the default). Which bank has it is not the recording's to say
    /// ([`PlannedMedia::localized`]).
    ///
    /// `audition` keeps the whole decoded subsound: an explicit audition
    /// plays the recording as stored. Scene playback (`false`, what the
    /// world builds) submits only the chunks the bank's `.fsb.info` row
    /// counts (ODST's `old_mombasa_quiet` submits 196,608 of 211,765
    /// frames: odst-submission.md, sync-pcm.md).
    Fmod { tags_root: Arc<Path>, subsound_id: Option<u32>, key: Arc<str>, language: Option<Arc<str>>, allow_name_fallback: bool, audition: bool },
    /// A Halo 4 / H2AMP Wwise event, by name and hashed id. Executed only by
    /// the Wwise runtime; the classic path reports `UnsupportedVersion`.
    /// `external` is the voice line for the event's external source, which a
    /// player of single clips names here; a scene names it with the post
    /// ([`crate::sound::sound_commands::SoundOp::PostEvent`]) and leaves this
    /// `None`.
    WwiseEvent { packages: Arc<Path>, event: Arc<str>, event_id: u32, language: Option<Arc<str>>, external: Option<ExternalSourceBinding> },
    /// A WEM the Wwise runtime registered for a Sound object it resolved
    /// (`wwise-execution.md` W1): `file_id` is the source's media id (the
    /// `DIDX` entry of an embedded source, the stream package entry of a
    /// streamed one); `bank_id` the bank whose `DATA` holds an embedded
    /// source; `location` where the bytes are. A prefetched source is read
    /// whole from the stream package (its prefix and continuation are the
    /// same file). With `looping` the clip ends at the WEM's `smpl` loop end
    /// (the first lap plays `[0, loop end)`, later laps `[loop start, loop
    /// end)`; valhalla-wrap.md uses the measured native loop bounds).
    Wem { packages: Arc<Path>, language: Option<Arc<str>>, file_id: u32, bank_id: Option<u32>, location: WemLocation, looping: bool },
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
pub fn wwise_package_dir(tags_root: &Path) -> PathBuf {
    tags_root.parent().unwrap_or(tags_root).join("sound").join("pc")
}

/// Which tag a recording belongs to. No version of the tag is in it, or every
/// save would make every recording of the tag another one.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ResourceStamp {
    /// The store the tag is read from ([`Self::source_of`]), or what stands
    /// in its place for a recording of no tag.
    pub source: Arc<str>,
    /// The tag's name as tags compare: `\`, lower case, no extension.
    pub tag: Arc<str>,
    /// The language, for a recording there may be one of per language.
    pub language: Option<Arc<str>>,
    /// Halo 2: remastered.
    pub edition: bool,
}

impl ResourceStamp {
    /// [`Self::source`] of the recordings in the tags of `store`.
    pub fn source_of(store: StoreId) -> Arc<str> {
        Arc::from(format!("{store:?}"))
    }
}

/// One recording the plan knows: its id, its source, and what the tag says
/// about it beside the samples.
#[derive(Debug, Clone, PartialEq)]
pub struct MediaRef {
    pub id: MediaId,
    pub stamp: Arc<ResourceStamp>,
    pub source: MediaSource,
    /// Part of [`Self::id`]: hash of the samples ([`TagSamples::hash`]), of
    /// id and key of an FMOD subsound, of the event or file id of a Wwise
    /// one. The same for the same recording in two tags.
    pub content: u64,
    /// Sample frames, when the tag records them
    /// (`SoundPermutation::sample_count`).
    pub sample_count: Option<u64>,
    /// Where the recording's marker chunks end, as fractions of its length
    /// (`0..=1`, ascending): Reach's permutation chunks whose `encoded size
    /// and flags` word has bit 27 (`can transition`) or bit 29 set, each at
    /// the cumulative encoded size through it over the total
    /// (`sound_definitions::reach_marker_chunk_ends`). The sound source
    /// stamps the marker counter when it retires such a chunk
    /// (`reach_tag_test` `0x1405B8D40`, loop-scheduler.md); the session
    /// reports each crossing as `PlaybackFeedback::ChunkMarker`. `None` for
    /// every other title and for a recording with no marker chunk.
    pub marker_chunk_ends: Option<Arc<[f32]>>,
    /// Reach's authored chunk layout, including unmarked chunks. Reach has
    /// at least one chunk even without loose rows; every other title has
    /// none. The runtime bank's `.fsb.info` layout takes precedence.
    pub reach_chunks: Vec<ReachChunk>,
    /// `(pitch range, permutation, entry)` as the tag stores them: the label
    /// is made from it when something shows it ([`Self::label`]).
    pub place: (u16, u16, u32),
}

/// One Reach tag chunk. The end is a fraction of the decoded recording
/// for the fixed-block PC encodings; runtime FMOD chunks use frame indices.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReachChunk {
    pub end: f32,
    pub can_transition: bool,
}

impl MediaRef {
    /// The recording at `place` of the tag `stamp` names, without chunks.
    pub(crate) fn at(stamp: &Arc<ResourceStamp>, source: MediaSource, content: u64, place: (u16, u16, u32), sample_count: Option<u64>) -> Self {
        MediaRef { id: Self::id_of(stamp, place, content), stamp: Arc::clone(stamp), source, content, sample_count, marker_chunk_ends: None, reach_chunks: Vec::new(), place }
    }

    /// The id of a recording: a hash of its stamp, its place in the tag and
    /// its content.
    pub fn id_of(stamp: &ResourceStamp, place: (u16, u16, u32), content: u64) -> MediaId {
        let mut h = StableHasher::default();
        h.str(&stamp.source).str(&stamp.tag).str(stamp.language.as_deref().unwrap_or("")).u64(u64::from(stamp.edition));
        h.u64(u64::from(place.0)).u64(u64::from(place.1)).u64(u64::from(place.2)).u64(content);
        MediaId(h.finish())
    }

    /// `sound\…\loop · pitch range · permutation`, for traces and cards. The
    /// names come from `sound`, the definition the recording is of; without
    /// it, or for what has none, positions stand in.
    pub fn label(&self, sound: Option<&SoundDefinition>) -> String {
        let (key, language) = match &self.source {
            MediaSource::Synthetic { .. } => return self.stamp.tag.to_string(),
            MediaSource::WwiseEvent { event, .. } => return event.to_string(),
            MediaSource::Wem { file_id, location, looping, .. } => return format!("wem {file_id} ({location:?}{})", if *looping { ", looping" } else { "" }),
            MediaSource::Fmod { key, .. } => (&**key, None),
            MediaSource::InTag { samples, .. } => ("", samples.language.as_deref()),
        };
        let (range_index, permutation_index, _) = self.place;
        // Reach orders its permutations by itself: the recording's own is the
        // one that names it, not the one at its stored position.
        let range = sound.and_then(|sound| sound.pitch_ranges.get(usize::from(range_index)));
        let permutation = range.and_then(|range| range.permutations.iter().find(|permutation| permutation.media == Some(self.id))).map_or(key, |permutation| permutation.name.as_str());
        let range = range.map_or("", |range| range.name.as_str());
        let mut label = format!("{} \u{b7} ", self.stamp.tag);
        if range.is_empty() {
            let _ = write!(label, "pitch range {range_index}");
        } else {
            label.push_str(range);
        }
        label.push_str(" \u{b7} ");
        if permutation.is_empty() {
            let _ = write!(label, "#{permutation_index}");
        } else {
            label.push_str(permutation);
        }
        if let Some(language) = language {
            label.push_str(" \u{b7} ");
            label.push_str(language);
        }
        label
    }

    /// A synthetic recording for tests and replay fixtures.
    pub fn synthetic(label: &str, frames: u64, channels: u16, sample_rate: u32, hertz: f32) -> Self {
        let stamp = ResourceStamp { source: Arc::from("synthetic"), tag: Arc::from(label), language: None, edition: false };
        let mut h = StableHasher::default();
        h.str("synthetic").u64(frames).u64(u64::from(channels)).u64(u64::from(sample_rate)).u64(u64::from(hertz.to_bits()));
        let source = MediaSource::Synthetic { frames, channels, sample_rate, hertz, amplitude: 0.25 };
        Self::at(&Arc::new(stamp), source, h.finish(), (0, 0, 0), None)
    }

    /// The same recording for an explicit audition: an FMOD subsound keeps
    /// its whole decoded length (`MediaSource::Fmod::audition`), as another
    /// content under an id of its own, so the scene's capped clip and the
    /// audition's full one never stand for each other. Other sources are
    /// returned unchanged.
    pub fn for_audition(&self) -> MediaRef {
        let mut media = self.clone();
        if let MediaSource::Fmod { audition, .. } = &mut media.source
            && !*audition
        {
            *audition = true;
            media.reach_chunks.clear();
            let mut h = StableHasher::default();
            h.u64(self.content).str("audition");
            media.content = h.finish();
            media.id = Self::id_of(&media.stamp, media.place, media.content);
        }
        media
    }

    /// Whether the recording is known before it is read to be playable by
    /// the classic path.
    pub fn is_classic(&self) -> bool {
        !matches!(self.source, MediaSource::WwiseEvent { .. } | MediaSource::Wem { .. })
    }
}

/// A recording with what the class table says about it.
#[derive(Debug, Clone, PartialEq)]
pub struct PlannedMedia {
    pub media: Arc<MediaRef>,
    /// The sound class's multilingual flag
    /// ([`crate::sound::sound_classes::SoundClass::multilingual`]), for an
    /// FMOD subsound: `Some(true)` looks the id up in the language bank only,
    /// `Some(false)` in `sfx.fsb` only, and a miss is never retried in the
    /// other bank (classic-language.md; Reach routes by the same flag,
    /// `0x1405B5DC0`, language-route.md); `None` (the class is unknown)
    /// searches the language bank, then `sfx.fsb`.
    pub localized: Option<bool>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_audition_keeps_the_whole_subsound_under_its_own_id() {
        let mut scene = MediaRef::synthetic("f", 1, 1, 48_000, 0.0);
        scene.source = MediaSource::Fmod {
            tags_root: Arc::from(Path::new("tags")),
            subsound_id: Some(7),
            key: Arc::from("loop"),
            language: None,
            allow_name_fallback: false,
            audition: false,
        };
        let audition = scene.for_audition();
        assert!(matches!(audition.source, MediaSource::Fmod { audition: true, .. }));
        assert_ne!((audition.id, audition.content), (scene.id, scene.content));
        assert_eq!(audition.for_audition().id, audition.id, "idempotent");
        let tone = MediaRef::synthetic("t", 1, 1, 48_000, 0.0);
        assert_eq!(tone.for_audition(), tone);
    }

    #[test]
    fn an_id_is_the_place_and_the_content() {
        let stamp = |tag: &str, language: Option<&str>, edition| ResourceStamp { source: Arc::from("kit"), tag: Arc::from(tag), language: language.map(Arc::from), edition };
        let id = MediaRef::id_of(&stamp("a", None, false), (0, 1, 0), 7);
        assert_eq!(id, MediaRef::id_of(&stamp("a", None, false), (0, 1, 0), 7));
        for other in [
            MediaRef::id_of(&stamp("a", None, false), (0, 1, 0), 8),
            MediaRef::id_of(&stamp("a", None, false), (1, 0, 0), 7),
            MediaRef::id_of(&stamp("a", None, false), (0, 1, 1), 7),
            MediaRef::id_of(&stamp("b", None, false), (0, 1, 0), 7),
            MediaRef::id_of(&stamp("a", Some("german"), false), (0, 1, 0), 7),
            MediaRef::id_of(&stamp("a", None, true), (0, 1, 0), 7),
        ] {
            assert_ne!(id, other);
        }
    }

    #[test]
    fn a_label_names_what_the_definition_names() {
        use crate::sound::sound_definitions::{SkipFraction, SoundPermutation, SoundPitchRange};
        let mut media = MediaRef::synthetic("sound\\a", 1, 1, 48_000, 0.0);
        assert_eq!(media.label(None), "sound\\a");
        media.source = MediaSource::Fmod { tags_root: Arc::from(Path::new("tags")), subsound_id: Some(7), key: Arc::from("shot2"), language: None, allow_name_fallback: false, audition: false };
        media.place = (0, 4, 0);
        assert_eq!(media.label(None), "sound\\a \u{b7} pitch range 0 \u{b7} shot2");
        // Stored fifth, first of the runtime order.
        let permutation = |name: &str, id| SoundPermutation { name: name.to_owned(), skip: SkipFraction::Fixed(0.0), gain_db: 0.0, media: Some(id), next_piece: None, sample_count: None, language_sample_counts: Vec::new() };
        let mut sound = SoundDefinition::empty("sound\\a", GameId::HaloReach);
        sound.pitch_ranges.push(SoundPitchRange {
            name: "near".to_owned(),
            natural_pitch: 0.0,
            bend_bounds: (0.0, 0.0),
            max_gain_pitch_bounds: (0.0, 0.0),
            playback_bend_bounds: (0.0, 0.0),
            actual_permutation_count: 2,
            permutations: vec![permutation("shot2", media.id), permutation("shot1", MediaId(1))],
        });
        assert_eq!(media.label(Some(&sound)), "sound\\a \u{b7} near \u{b7} shot2");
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
