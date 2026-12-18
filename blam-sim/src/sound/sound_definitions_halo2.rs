//! Ares `sound/sound_definitions` for Halo 2: inline, per-language audio,
//! and the edition redirect.
//!
//! **Languages.** A permutation does not hold its samples. It holds an index
//! into the tag's `language permutation info` block, and each element there
//! carries one entry per language: its own `language`, its own
//! `compression`, the samples, mouth data and chunk table. English is the
//! entry every tag has. The index is the permutation's unnamed `custom short
//! block index`; when it is unset or names an empty element, the
//! permutation's ordinal in tag order is used (memory
//! `h2-sound-language-mapping`; classic.md §1: rows use language-permutation
//! ordinals). The language played is the selected one, else English, else
//! the permutation's first entry, with a note on any fallback (Baboon
//! `h2.rs` `H2Sound::entry_for`).
//!
//! **Legacy entries.** The tool writes every language at the tag's own
//! sample rate, but tags also carry entries it did not write (Portuguese
//! Xbox ADPCM under a 48 kHz Opus tag) whose rate is recovered from their
//! mouth data against the same permutation's own-rate entries (Baboon
//! `H2Sound::infer_legacy_rate`, checked over every entry of the kit).
//!
//! **Chunks.** An entry's audio is split into chunks (`file offset` per
//! chunk); [`MediaSource::Inline`] carries the offsets and the decoder joins
//! them (Opus chunks are one stream).
//!
//! **Editions** (classic.md §1, halo2_tag_test `0x450F10`). In remastered mode
//! a valid `remastered sound` reference replaces the sound; without one a
//! `play only in legacy mode` sound is rejected. In legacy mode a `play only
//! in remastered mode` sound is rejected, except the one special sound
//! `0x4D1A50` names (a cached id or a globals entry; not modelled here). A
//! rejected sound reads with no media and a `Disabled:` note.
//!
//! Halo 2's older layout keeps samples on the permutation, like Halo CE but
//! in cents and dB; it is read by
//! [`crate::sound::sound_definitions_halo1::read_inline_pitch_ranges`].

use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::{TagBlock, TagFieldData, TagFieldType, TagFile, TagStruct};

use crate::sound::sound_definitions::{
    MediaSink, ReadContext, SoundDefinition, enum_name, flag, index_u16, media_label, named, permutation_header, pitch_range_header, read_class, read_flags, read_playback, read_scale, struct_named,
};
use crate::sound::sound_definitions_halo1::{Units, channels_for, codec_for, rate_for, read_inline_pitch_ranges};
use crate::sound::sound_media::{InlineCodec, MediaSource};
use crate::tag_files::BackendTags;

/// The engine's sample rates (`sound_definitions.h`), the only ones a tag
/// can hold.
const SAMPLE_RATES: [u32; 4] = [22_050, 32_000, 44_100, 48_000];

/// The language every Halo 2 sound carries, and the one a missing language
/// falls back to.
pub const DEFAULT_LANGUAGE: &str = "english";

/// Read a Halo 2 `sound` tag for the edition and language `context` asks
/// for, following the `remastered sound` redirect in remastered mode.
pub(crate) fn read(tags: &BackendTags, tag: &TagFile, context: &ReadContext<'_>) -> SoundDefinition {
    let root = tag.root();
    let remastered_mode = context.options.h2_remastered;
    let redirect = named(&root, "remastered sound").and_then(|field| match field.value()? {
        TagFieldData::TagReference(reference) => reference.group_tag_and_name.map(|(_, path)| crate::sound::sound_definitions::sound_tag_path(&path)),
        _ => None,
    });
    let redirect = redirect.filter(|path| !path.is_empty());
    // Legacy mode spares one remastered-only sound: `0x450F10` skips the
    // rejection for the sound `0x4D1A50` returns, `globals\globals`
    // `custom references[1]` (cached at map init `0x4D1BB0`).
    let exempt = !remastered_mode
        && crate::sound::game_sound::halo2_legacy_exempt_sound(tags).is_some_and(|path| crate::tag_files::normalize_tag_path(&path) == crate::tag_files::normalize_tag_path(context.path));
    if remastered_mode && let Some(redirect_path) = &redirect {
        match tags.read_tag_shared("sound", redirect_path) {
            Ok(redirected) => {
                let redirect_context = context.for_path(redirect_path);
                let mut definition = read_body(&redirected, &redirect_context, true);
                context.path.clone_into(&mut definition.path);
                definition.remastered = Some(redirect_path.clone());
                definition.notes.insert(0, format!("remastered: {} plays its redirect {redirect_path}", context.path));
                return definition;
            }
            // A redirect that does not resolve is no redirect (`0x450F10`
            // tests the reference's validity, not its name).
            Err(error) => {
                let mut definition = read_body(tag, context, remastered_mode);
                definition.remastered = Some(redirect_path.clone());
                definition.notes.push(format!("MissingTag: sound {redirect_path} (remastered redirect of {}): {error}", context.path));
                return reject_by_edition(definition, remastered_mode, exempt);
            }
        }
    }
    let mut definition = read_body(tag, context, remastered_mode);
    definition.remastered = redirect;
    reject_by_edition(definition, remastered_mode, exempt)
}

/// Drop every recording of a sound the edition rejects (classic.md §1): a
/// legacy-only sound without a redirect in remastered mode, a
/// remastered-only one in legacy mode. (A followed redirect is never
/// rejected: the selector takes it before the legacy-only test.)
///
/// `exempt`: this is the sound legacy mode spares (`halo2_tag_test`
/// `0x450F10` tests the remastered-only bit `0x800` except for the sound
/// `0x4D1A50` returns, `globals\globals` `custom references[1]`); it
/// lifts only the legacy-mode rejection.
fn reject_by_edition(mut definition: SoundDefinition, remastered_mode: bool, exempt: bool) -> SoundDefinition {
    let rejected = if remastered_mode { definition.flags.legacy_only } else { definition.flags.remastered_only && !exempt };
    if rejected {
        for range in &mut definition.pitch_ranges {
            for permutation in &mut range.permutations {
                permutation.media = None;
            }
        }
        definition.media.clear();
        let why = if remastered_mode { "plays only in legacy mode and has no remastered redirect" } else { "plays only in remastered mode" };
        definition.notes.push(format!("Disabled: sound {} {why} (halo2_tag_test 0x450F10)", definition.path));
    }
    definition
}

/// Everything but the redirect: class, flags (with the class-distance bits),
/// playback, scale and pitch ranges with their recordings.
fn read_body(tag: &TagFile, context: &ReadContext<'_>, remastered_mode: bool) -> SoundDefinition {
    let root = tag.root();
    let mut definition = SoundDefinition::empty(context.path, GameId::Halo2);
    (definition.class, definition.class_name) = read_class(&root);
    definition.flags = read_flags(&root);
    definition.flags.legacy_only = flag(&root, "flags", "play only in legacy mode");
    definition.flags.remastered_only = flag(&root, "flags", "play only in remastered mode");
    // native.md §1 (sapien `0x67F3EC`–`0x67F4F6`; `0x685970` / `0x685A20`):
    // sound +16 masks `0x1000` and `0x2000` take the class's minimum and
    // maximum distance instead of the local +24/+28. In the MCC layout +16
    // is this `flags` field (after the 16-byte `remastered sound`
    // reference) and +24/+28 the playback minimum and maximum, so the bits
    // the engine tests are this field's bits 12 and 13. The definitions name
    // only the flags' first twelve bits, so these two are read as bits — the
    // one place this reader cannot go by option name.
    let bits = named(&root, "flags").and_then(|field| field.flag_bits()).unwrap_or(0);
    definition.flags.use_class_minimum_distance = bits & 0x1000 != 0;
    definition.flags.use_class_maximum_distance = bits & 0x2000 != 0;
    let playback = struct_named(&root, "playback").unwrap_or(root);
    definition.playback = read_playback(&playback);
    definition.playback.inner_silence_distance = crate::sound::sound_definitions::number(&root, "inner_silence_distance").filter(|v| v.is_finite()).unwrap_or(0.0);
    definition.scale = read_scale(struct_named(&root, "scale").as_ref());
    crate::sound::sound_definitions::read_admission_inputs(&root, GameId::Halo2, &mut definition);
    let edition = if remastered_mode { "remastered" } else { "legacy" };
    let language = context.options.language.clone().unwrap_or_else(|| DEFAULT_LANGUAGE.to_owned());
    let mut sink = MediaSink::new(context.stamp(Some(language.clone()), Some(edition)));
    let mut notes = Vec::new();
    let Some(ranges) = root.block_containing("pitch range") else {
        definition.notes.push(format!("EmptyEvent: sound {}: no pitch ranges block", context.path));
        return definition;
    };
    match LanguageEntries::read(&root) {
        Some(entries) => definition.pitch_ranges = read_language_ranges(&ranges, &entries, &language, context, &mut sink, &mut notes),
        None => {
            definition.pitch_ranges = read_inline_pitch_ranges(&root, &ranges, Units::CentsDecibels, definition.flags.split_long_sound, context, &mut sink, &mut notes);
        }
    }
    definition.notes.extend(notes);
    definition.media = sink.media;
    definition
}

/// The pitch ranges of a layout with `language permutation info`: each
/// permutation's recording in `language` (Baboon `model.rs`
/// `sound_permutation_rows_for_game`, `InlineH2`).
fn read_language_ranges(
    ranges: &TagBlock<'_>,
    entries: &LanguageEntries<'_>,
    language: &str,
    context: &ReadContext<'_>,
    sink: &mut MediaSink,
    notes: &mut Vec<String>,
) -> Vec<crate::sound::sound_definitions::SoundPitchRange> {
    let mut ordinal = 0usize;
    let mut out = Vec::with_capacity(ranges.len());
    for pr_index in 0..ranges.len() {
        let Some(range_struct) = ranges.element(pr_index) else { continue };
        let mut range = pitch_range_header(&range_struct);
        if let Some(permutations) = range_struct.block_containing("permutation") {
            for perm_index in 0..permutations.len() {
                let Some(perm_struct) = permutations.element(perm_index) else { continue };
                let mut permutation = permutation_header(&perm_struct);
                let lpi = stored_entry_index(&perm_struct).filter(|&index| !entries.entries(index).is_empty()).unwrap_or(ordinal);
                ordinal += 1;
                match entries.entry_for(lpi, language) {
                    Some((entry, fallback)) => {
                        if fallback {
                            notes.push(format!("language: sound {} pitch range {pr_index} permutation {perm_index} has no {language}; plays {}", context.path, entry.language));
                        }
                        match (entry.codec, entries.samples(entry)) {
                            (Some(codec), Some((bytes, chunks))) => {
                                let len = bytes.len();
                                permutation.sample_count = entries.frames(entry).map(|frames| frames.max(0.0) as u64);
                                let source = MediaSource::Inline {
                                    codec,
                                    channels: entries.channels,
                                    sample_rate: entries.rate_of(entry),
                                    bytes: Arc::from(bytes),
                                    pieces: Arc::from(vec![(0, len)]),
                                    chunks: Arc::from(chunks),
                                    stored_frames: entries.stored_frames(entry),
                                };
                                let entry_id = (u32::from(index_u16(entry.lpi)) << 16) | u32::from(entry.raw.map_or(u16::MAX, index_u16));
                                let label = media_label(context.path, &range.name, pr_index, &permutation.name, perm_index);
                                permutation.media = Some(sink.add(source, index_u16(pr_index), index_u16(perm_index), entry_id, format!("{label} \u{b7} {}", entry.language)));
                            }
                            (None, _) => notes.push(format!(
                                "UnsupportedCodec: sound {} pitch range {pr_index} permutation {perm_index} ({}): compression {:?} has no decoder",
                                context.path, entry.language, entry.compression
                            )),
                            (Some(_), None) => notes.push(format!("MissingMedia: sound {} pitch range {pr_index} permutation {perm_index}: entry has no samples", context.path)),
                        }
                    }
                    None => notes.push(format!("MissingMedia: sound {} pitch range {pr_index} permutation {perm_index}: no language entry {lpi}", context.path)),
                }
                range.permutations.push(permutation);
            }
        }
        range.actual_permutation_count = index_u16(range.permutations.len());
        out.push(range);
    }
    out
}

/// The index a permutation keeps into `language permutation info` (its
/// unnamed `custom short block index`), `None` when unset (Baboon
/// `permutation_lpi_index`).
fn stored_entry_index(permutation: &TagStruct<'_>) -> Option<usize> {
    permutation.fields().filter(|field| field.field_type() == TagFieldType::CustomShortBlockIndex).find_map(|field| match field.value() {
        Some(TagFieldData::CustomShortBlockIndex(index)) => usize::try_from(index).ok(),
        _ => None,
    })
}

/// One language's audio for one permutation.
#[derive(Debug, Clone)]
struct Entry {
    /// The `language` option's name, e.g. `english`.
    language: String,
    /// The `compression` option's name, e.g. `opus`.
    compression: String,
    codec: Option<InlineCodec>,
    mouth_bytes: usize,
    /// The engine's sample count (16-bit PCM bytes, `sound_definitions.cpp`).
    stored_count: Option<i64>,
    lpi: usize,
    /// The entry's index in `raw info block`; `None` for the layout whose
    /// `language permutation info` element is itself the entry.
    raw: Option<usize>,
}

/// A Halo 2 sound's per-language audio, read without copying samples
/// (Baboon `h2.rs` `H2Sound`).
struct LanguageEntries<'a> {
    lpi: TagBlock<'a>,
    channels: u16,
    tag_rate: u32,
    tag_compression: String,
    /// `encoding` → the engine's samples-per-byte factor (mono 1, stereo ½,
    /// codec 1, quad ¼; `sound_definitions.cpp`).
    encoding_factor: f64,
    legacy_rate: Option<u32>,
    groups: Vec<Vec<Entry>>,
}

/// The `language permutation info` block, in whichever root block's element
/// holds it.
fn language_permutation_info<'a>(root: &TagStruct<'a>) -> Option<TagBlock<'a>> {
    root.fields().find_map(|field| {
        let block = field.as_block()?;
        (0..block.len()).find_map(|index| block.element(index)?.block_containing("language permutation info"))
    })
}

/// The engine's sample count: the entry's last direct `long integer`.
fn stored_count(element: &TagStruct<'_>) -> Option<i64> {
    element
        .fields()
        .filter(|field| field.field_type() == TagFieldType::LongInteger)
        .filter_map(|field| match field.value() {
            Some(TagFieldData::LongInteger(value)) => Some(i64::from(value)),
            _ => None,
        })
        .last()
        .filter(|&count| count > 0)
}

/// The length of the `nth` data field.
fn data_len(element: &TagStruct<'_>, nth: usize) -> usize {
    element.fields().filter_map(|field| field.as_data()).nth(nth).map_or(0, <[u8]>::len)
}

/// The `file offset` of each chunk: the first non-empty block whose first
/// element has a field named like `file offset` (Baboon `chunk_offsets_of`).
fn chunk_offsets(entry: &TagStruct<'_>) -> Vec<usize> {
    for field in entry.fields() {
        let Some(block) = field.as_block() else { continue };
        let Some(first) = block.element(0) else { continue };
        let Some(offset_field) = first.fields().find(|f| !f.name().is_empty() && f.clean_name().to_ascii_lowercase().contains("file offset")) else { continue };
        let offset_name = offset_field.name();
        return (0..block.len())
            .filter_map(|index| block.element(index)?.read_int_any(offset_name))
            .map(|offset| usize::try_from(offset.max(0)).unwrap_or(0))
            .collect();
    }
    Vec::new()
}

impl<'a> LanguageEntries<'a> {
    /// `None` when the tag has no `language permutation info` (the older
    /// layout).
    fn read(root: &TagStruct<'a>) -> Option<Self> {
        let lpi = language_permutation_info(root)?;
        let tag_compression = enum_name(root, "compression").unwrap_or_default();
        let encoding = enum_name(root, "encoding").unwrap_or_default();
        let channels = channels_for(&encoding).unwrap_or(2);
        let encoding_factor = match channels {
            1 => 1.0,
            4 => 0.25,
            _ if encoding.to_ascii_lowercase().contains("codec") => 1.0,
            _ => 0.5,
        };
        let tag_rate = enum_name(root, "sample rate").and_then(|name| rate_for(&name)).unwrap_or(48_000);
        let mut groups = Vec::with_capacity(lpi.len());
        for group in 0..lpi.len() {
            let Some(element) = lpi.element(group) else {
                groups.push(Vec::new());
                continue;
            };
            let raws: Vec<Option<usize>> = match element.block_containing("raw info block") {
                Some(raw) => (0..raw.len()).map(Some).collect(),
                None => vec![None],
            };
            let mut entries = Vec::with_capacity(raws.len());
            for raw in raws {
                let Some(entry) = entry_struct(&lpi, group, raw) else { continue };
                let language = enum_name(&entry, "language").map(|name| blam_tags::option_display_name(&name).into_owned()).unwrap_or_else(|| DEFAULT_LANGUAGE.to_owned());
                let compression = enum_name(&entry, "compression").unwrap_or_else(|| tag_compression.clone());
                // A language slot with no audio in it.
                if data_len(&entry, 0) == 0 {
                    continue;
                }
                entries.push(Entry { codec: codec_for(&compression), language, compression, mouth_bytes: data_len(&entry, 1), stored_count: stored_count(&entry), lpi: group, raw });
            }
            groups.push(entries);
        }
        let mut sound = LanguageEntries { lpi, channels, tag_rate, tag_compression, encoding_factor, legacy_rate: None, groups };
        sound.legacy_rate = sound.infer_legacy_rate();
        Some(sound)
    }

    fn entries(&self, lpi: usize) -> &[Entry] {
        self.groups.get(lpi).map_or(&[], Vec::as_slice)
    }

    /// The entry for `language`, falling back to English, then to the
    /// permutation's first; the flag is true when it is not the language
    /// asked for.
    fn entry_for(&self, lpi: usize, language: &str) -> Option<(&Entry, bool)> {
        let entries = self.entries(lpi);
        if let Some(entry) = entries.iter().find(|entry| entry.language.eq_ignore_ascii_case(language)) {
            return Some((entry, false));
        }
        entries.iter().find(|entry| entry.language.eq_ignore_ascii_case(DEFAULT_LANGUAGE)).or_else(|| entries.first()).map(|entry| (entry, true))
    }

    /// Whether `entry` was encoded by something other than the tool.
    fn is_legacy(&self, entry: &Entry) -> bool {
        !entry.compression.eq_ignore_ascii_case(&self.tag_compression)
    }

    /// Sample frames from the stored count (`count × ½ × encoding factor`).
    fn frames(&self, entry: &Entry) -> Option<f64> {
        entry.stored_count.map(|count| count as f64 * 0.5 * self.encoding_factor)
    }

    /// The entry's stored length in whole frames, for the decode check
    /// (`MediaSource::Inline` `stored_frames`): [`Self::frames`] when it is
    /// a whole positive number; `None` otherwise, so a count this reader
    /// cannot place never cuts audio.
    fn stored_frames(&self, entry: &Entry) -> Option<u64> {
        self.frames(entry).filter(|f| *f > 0.0 && f.fract() == 0.0).map(|f| f as u64)
    }

    /// The legacy entries' shared rate: each entry's mouth-data duration
    /// against its permutation's tag-rate entries, snapped to the nearest
    /// engine rate; the tag's majority wins.
    fn infer_legacy_rate(&self) -> Option<u32> {
        let mut votes = [0usize; SAMPLE_RATES.len()];
        for entries in &self.groups {
            let reference: Vec<f64> = entries
                .iter()
                .filter(|entry| !self.is_legacy(entry) && entry.mouth_bytes > 0)
                .filter_map(|entry| {
                    let seconds = self.frames(entry)? / f64::from(self.tag_rate);
                    (seconds > 0.0).then(|| entry.mouth_bytes as f64 / seconds)
                })
                .collect();
            if reference.is_empty() {
                continue;
            }
            let mouth_per_second = reference.iter().sum::<f64>() / reference.len() as f64;
            for entry in entries.iter().filter(|entry| self.is_legacy(entry)) {
                let Some(frames) = self.frames(entry) else { continue };
                if entry.mouth_bytes == 0 {
                    continue;
                }
                let implied = frames * mouth_per_second / entry.mouth_bytes as f64;
                let nearest = SAMPLE_RATES
                    .iter()
                    .enumerate()
                    .min_by(|(_, a), (_, b)| (implied / f64::from(**a)).ln().abs().total_cmp(&(implied / f64::from(**b)).ln().abs()))
                    .map(|(index, _)| index);
                if let Some(vote) = nearest.and_then(|index| votes.get_mut(index)) {
                    *vote += 1;
                }
            }
        }
        let (index, count) = votes.iter().enumerate().max_by_key(|(_, count)| **count)?;
        if *count > 0 { SAMPLE_RATES.get(index).copied() } else { None }
    }

    /// The rate `entry` plays at: the tag's, or the inferred legacy rate.
    fn rate_of(&self, entry: &Entry) -> u32 {
        if self.is_legacy(entry) { self.legacy_rate.unwrap_or(self.tag_rate) } else { self.tag_rate }
    }

    /// The samples and chunk offsets of `entry`, copied out of the tag.
    fn samples(&self, entry: &Entry) -> Option<(Vec<u8>, Vec<usize>)> {
        let element = entry_struct(&self.lpi, entry.lpi, entry.raw)?;
        let bytes = element.fields().find_map(|field| field.as_data().filter(|data| !data.is_empty()))?.to_vec();
        Some((bytes, chunk_offsets(&element)))
    }
}

/// The struct holding one entry's fields: a `raw info block` element, or the
/// `language permutation info` element itself.
fn entry_struct<'a>(lpi: &TagBlock<'a>, group: usize, raw: Option<usize>) -> Option<TagStruct<'a>> {
    let element = lpi.element(group)?;
    match raw {
        Some(raw) => element.block_containing("raw info block")?.element(raw),
        None => Some(element),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sound::sound_definitions::{SoundPermutation, SoundPitchRange};
    use crate::sound::sound_ids::MediaId;

    fn definition(legacy_only: bool, remastered_only: bool) -> SoundDefinition {
        let mut d = SoundDefinition::empty("sound\\a", GameId::Halo2);
        d.flags.legacy_only = legacy_only;
        d.flags.remastered_only = remastered_only;
        d.pitch_ranges.push(SoundPitchRange {
            name: String::new(),
            natural_pitch: 0.0,
            bend_bounds: (0.0, 0.0),
            max_gain_pitch_bounds: (0.0, 0.0),
            playback_bend_bounds: (0.0, 0.0),
            actual_permutation_count: 1,
            permutations: vec![SoundPermutation { name: "1".into(), skip_fraction: 0.0, gain_db: 0.0, media: Some(MediaId(1)), next_piece: None, sample_count: None, language_sample_counts: Vec::new() }],
        });
        d
    }

    #[test]
    fn editions_reject_by_flag() {
        let legacy_in_remastered = reject_by_edition(definition(true, false), true, false);
        assert!(!legacy_in_remastered.has_media());
        assert!(legacy_in_remastered.notes.iter().any(|n| n.starts_with("Disabled:")));
        assert!(reject_by_edition(definition(true, false), false, false).has_media());
        assert!(!reject_by_edition(definition(false, true), false, false).has_media());
        assert!(reject_by_edition(definition(false, true), true, false).has_media());
        assert!(reject_by_edition(definition(false, false), true, false).has_media());
    }

    #[test]
    fn legacy_mode_spares_the_exempt_remastered_only_sound() {
        // `0x450F10` / `0x4D1A50`: `custom references[1]` plays in legacy mode.
        let spared = reject_by_edition(definition(false, true), false, true);
        assert!(spared.has_media());
        assert!(!spared.notes.iter().any(|n| n.starts_with("Disabled:")));
        // The exemption lifts only the legacy-mode test.
        assert!(!reject_by_edition(definition(true, false), true, true).has_media());
    }
}
