//! Ares `sound/sound_definitions` for Halo CE (and Halo 2's older layout,
//! which keeps its samples on the permutation the same way): a `sound` tag
//! whose recordings are stored in it, one stream per permutation, in one of
//! four `compression`s (PCM, Xbox ADPCM, IMA ADPCM, Ogg Vorbis).
//!
//! **Chained pieces.** CE stores a long sound, mostly music, as a chain: a
//! pitch range's first `actual permutation count` permutations are the ones
//! a sound plays, and each names the piece that continues it in `next
//! permutation index` until −1. The chain is folded into the head's
//! [`TagSamples::pieces`] (each piece a whole stream of its own, decoded in
//! turn; CE crosslaps Ogg pieces, ce-vorbis.md), so the selector only ever
//! chooses heads. Baboon `src/app/editor/sound/model.rs`
//! (`inline_permutation_chain`, `chained_pieces`, `permutation_inline_params`,
//! `sound_permutation_rows_for_game`) is the tested audition rule this ports.
//!
//! **Units.** CE stores pitches as ratios (1.0 = recorded) and gains as
//! amplitude fractions; the definition keeps cents and dB like every later
//! game, converted here. The game's load steps work on the ratios and
//! fractions, so they are done here too, before the conversion
//! (haloce_mcc_tag_test):
//!
//! - the sound, `0x87BFA0`: nonpositive distances take the class's (left
//!   `None` here; the class table applies them), a zero `gain modifier` is
//!   1.0, an outer cone angle of 0 means no cone, a scale pair stored as two
//!   zeros means 1.0 (its gain pair: the class's default, table
//!   `0xC5BFA8`/`0xC5BFAC`) (`read_playback`, `read_scale`);
//! - a pitch range, `0x87C510` (`pitch_range_postprocess`);
//! - a permutation, `0x87C5F0` (`permutation_postprocess`).

use std::sync::Arc;

use blam_tags::game::GameId;
use blam_tags::tag_files::TagFileName;
use blam_tags::{TagBlock, TagField, TagFieldType, TagKey, TagLoadError, TagStruct};

use crate::sound::sound_classes::halo1_class_default_scale_gain;
use crate::sound::sound_definitions::{
    DistanceEnvelope, ReadContext, SkipFraction, SoundDefinition, SoundPermutation, SoundPitchRange, SoundPlayback, SoundScale, all_named, bounds, cents_i16, enum_name, flag, index_u16, named,
    number, number_of, read_admission_inputs, read_class, text,
};
use crate::sound::sound_media::{InlineCodec, MediaRef, MediaSource, Piece, TagSamples};

/// Read a Halo CE `sound` tag.
pub(crate) fn read(root: &TagStruct<'_>, context: &ReadContext<'_>) -> Result<SoundDefinition, TagLoadError> {
    let mut definition = SoundDefinition::empty(context.path, GameId::HaloCe);
    (definition.class, definition.class_name) = read_class(root);
    definition.flags.split_long_sound = flag(root, "flags", "split long sound into permutations");
    definition.playback = read_playback(root);
    definition.scale = read_scale(root, definition.class, definition.playback.skip_fraction_modifier);
    read_admission_inputs(root, GameId::HaloCe, &mut definition);
    match root.block_containing("pitch range") {
        Some(ranges) => read_inline_pitch_ranges(root, &ranges, Units::HaloCe, context, context.cx.file_name(), &mut definition)?,
        None => definition.notes.push(format!("EmptyEvent: sound {}: no pitch ranges block", context.path)),
    }
    Ok(definition)
}

/// How a layout stores pitch and gain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Units {
    /// Halo CE: pitch ratios, gain fractions.
    HaloCe,
    /// Halo 2's older layout: cents and dB.
    CentsDecibels,
}

/// A pitch ratio (1.0 = recorded) as cents; a nonpositive ratio (unset)
/// reads as the recorded pitch.
pub(crate) fn ratio_to_cents(ratio: f32) -> f32 {
    if ratio > 0.0 && ratio.is_finite() { 1200.0 * ratio.log2() } else { 0.0 }
}

/// An amplitude fraction as dB, floored at −96 dB (silence: a stored zero).
pub(crate) fn amplitude_to_db(amplitude: f32) -> f32 {
    if amplitude > 0.0 && amplitude.is_finite() { (20.0 * amplitude.log10()).max(-96.0) } else { -96.0 }
}

/// A Halo CE cone's outside amplitude as dB, floored at −100 dB (the
/// −10000 mB DirectSound clamp `0x880740` applies; a zero amplitude is
/// that floor).
pub(crate) fn cone_gain_db(amplitude: f32) -> f32 {
    if amplitude > 0.0 && amplitude.is_finite() { (20.0 * amplitude.log10()).max(-100.0) } else { -100.0 }
}

/// CE's root playback fields (no `playback` struct): distances, skip, random
/// pitch (ratios → cents), cone, and the root `gain modifier` as the base
/// gain. haloce_mcc_tag_test `0x87BFA0`: cone angles clamp to `[0, 2π]`, an
/// outer angle of 0 means no directional attenuation, a zero gain is 1.0.
/// Each `random pitch bounds` value (+20, +24) at or below 0 is set to 1.0
/// on its own (`0x87BFA0`).
fn read_playback(root: &TagStruct<'_>) -> SoundPlayback {
    let positive = |name: &str| number(root, name).filter(|value| *value > 0.0);
    let (pitch_low, pitch_high) = bounds(root, "random pitch bounds").unwrap_or((1.0, 1.0));
    let one_if_unset = |ratio: f32| if ratio > 0.0 { ratio } else { 1.0 };
    let angle = |name: &str| number(root, name).unwrap_or(0.0).clamp(0.0, std::f32::consts::TAU);
    let outer = angle("outer cone angle");
    let gain = all_named(root, "gain modifier").next().and_then(number_of).filter(|gain| *gain != 0.0).unwrap_or(1.0);
    SoundPlayback {
        minimum_distance: positive("minimum distance"),
        maximum_distance: positive("maximum distance"),
        skip_fraction_modifier: number(root, "skip fraction").unwrap_or(0.0),
        gain_base_db: amplitude_to_db(gain),
        gain_variance_db: 0.0,
        random_pitch_bounds: (ratio_to_cents(one_if_unset(pitch_low)), ratio_to_cents(one_if_unset(pitch_high))),
        // A ratio per second; one or less is no limit (`0x87C0CC`).
        maximum_bend_per_second: number(root, "maximum bend per second").filter(|bend| *bend > 1.0 && bend.is_finite()).map_or(0.0, ratio_to_cents),
        inner_cone_angle: angle("inner cone angle"),
        outer_cone_angle: outer,
        // The cone's outside level goes to DirectSound as `2000·log10(g)`
        // mB clamped to −10000 (`0x880740`, acoustics.md): a −100 dB floor,
        // so the −96 dB tag floor must not cut it short.
        outer_cone_gain_db: cone_gain_db(number(root, "outer cone gain").unwrap_or(1.0).clamp(0.0, 1.0)),
        has_cone: outer > 0.0 && outer < std::f32::consts::TAU - 1.0e-4,
        azimuth: None,
        positional_gain_db: 0.0,
        first_person_gain_db: 0.0,
        envelope: DistanceEnvelope::default(),
        inner_silence_distance: 0.0,
    }
}

/// CE's two scale rows (at scale 0, then 1): `skip fraction modifier`,
/// `gain modifier`, `pitch modifier`, repeated in that order after the root
/// `gain modifier` (stored negatives clamp to 0, `0x87BFA0`). CE's values
/// are multipliers; they are kept as the later games' additive terms: gain
/// and pitch as dB and cents, the skip multiplier as what it adds to the
/// sound's own `skip fraction` (`skip × (m − 1)`). The pitch pair is also
/// kept as ratios ([`SoundScale::pitch_modifier_ratio`]): CE interpolates
/// the multiplier, and the cents form only serves the trace.
fn read_scale(root: &TagStruct<'_>, class: Option<u16>, skip_fraction: f32) -> SoundScale {
    let nth = |name: &str, n: usize| all_named(root, name).nth(n).and_then(number_of).unwrap_or(0.0).max(0.0);
    let pair = |a: f32, b: f32, default: (f32, f32)| if a == 0.0 && b == 0.0 { default } else { (a, b) };
    let skip = pair(nth("skip fraction modifier", 0), nth("skip fraction modifier", 1), (1.0, 1.0));
    let gain = pair(nth("gain modifier", 1), nth("gain modifier", 2), halo1_class_default_scale_gain(class));
    let pitch = pair(nth("pitch modifier", 0), nth("pitch modifier", 1), (1.0, 1.0));
    SoundScale {
        gain_modifier_db: (amplitude_to_db(gain.0), amplitude_to_db(gain.1)),
        pitch_modifier_cents: (cents_i16(ratio_to_cents(pitch.0)), cents_i16(ratio_to_cents(pitch.1))),
        skip_fraction_modifier: (skip_fraction * (skip.0 - 1.0), skip_fraction * (skip.1 - 1.0)),
        present: true,
        pitch_modifier_ratio: Some(pitch),
    }
}

/// The pitch range load step (`0x87C510`), in ratios: the bend interval is
/// widened to include the recording's natural pitch, even for a narrow bend
/// range. An unset natural pitch is 1.
fn pitch_range_postprocess(natural: f32, bend: (f32, f32)) -> (f32, f32) {
    let center = if natural > 0.0 { natural } else { 1.0 };
    (bend.0.min(center), bend.1.max(center))
}

/// The permutation load step (`0x87C5F0`, registered on the block
/// definition): `skip fraction` (+0x20) clamped to `0..=1`, and a `gain`
/// (+0x24) of 0 set to 1. The kit stores a gain of 0 on every permutation;
/// playback multiplies this gain in (`0x886C50`: permutation gain × scale ×
/// the sound's `gain modifier`).
fn permutation_postprocess(skip: f32, gain: f32) -> (f32, f32) {
    let skip = if skip.is_finite() { skip.clamp(0.0, 1.0) } else { 0.0 };
    (skip, if gain > 0.0 { gain } else { 1.0 })
}

/// The codec a `compression` option name denotes, matched by the exact name
/// (letter case aside; Baboon `h2.rs` `h2_codec_for`). Halo 2's options are
/// `none (big endian)`, `xbox adpcm`, `ima adpcm`, `none (little endian)`,
/// `wma`, `opus`; Halo CE's `none`, `xbox adpcm`, `ima adpcm`, `ogg`. CE's
/// plain `none` is little-endian. `None` for those without a decoder (`ima
/// adpcm`, `wma`) and any other name.
pub fn codec_for(compression: &str) -> Option<InlineCodec> {
    match blam_tags::option_display_name(compression.trim()).to_ascii_lowercase().as_str() {
        "none (big endian)" => Some(InlineCodec::Pcm { big_endian: true }),
        "none (little endian)" | "none" => Some(InlineCodec::Pcm { big_endian: false }),
        "xbox adpcm" => Some(InlineCodec::XboxAdpcm),
        "opus" => Some(InlineCodec::Opus),
        "ogg" => Some(InlineCodec::OggVorbis),
        _ => None,
    }
}

/// Channels for an `encoding` option name (Baboon `h2_channels_for`): `codec`
/// plays as two.
pub fn channels_for(encoding: &str) -> Option<u16> {
    match blam_tags::option_display_name(encoding.trim()).to_ascii_lowercase().as_str() {
        "mono" => Some(1),
        "stereo" | "codec" => Some(2),
        "quad" => Some(4),
        _ => None,
    }
}

/// Hz for a `sample rate` option name (Baboon `h2_rate_for`).
pub fn rate_for(sample_rate: &str) -> Option<u32> {
    match blam_tags::option_display_name(sample_rate.trim()).to_ascii_lowercase().as_str() {
        "22khz" => Some(22_050),
        "32khz" => Some(32_000),
        "44khz" => Some(44_100),
        "48khz" => Some(48_000),
        _ => None,
    }
}

/// Sample frames in `bytes` of a fixed-rate codec; `None` for Opus and Ogg,
/// whose length only a decode reveals (Baboon `fixed_rate_duration`: Xbox
/// ADPCM is 36 bytes per channel per 64-sample block).
pub(crate) fn fixed_rate_frames(codec: InlineCodec, bytes: usize, channels: u16) -> Option<u64> {
    let channels = usize::from(channels.max(1));
    let frames = match codec {
        InlineCodec::XboxAdpcm => bytes / (36 * channels) * 64,
        InlineCodec::Pcm { .. } => bytes / (2 * channels),
        InlineCodec::Opus | InlineCodec::OggVorbis => return None,
    };
    u64::try_from(frames).ok()
}

/// Halo CE: the decoded byte count a permutation keeps at `+56` (inside the
/// 20 bytes the definitions call padding after `next permutation index`),
/// little-endian even in the big-endian tag: the count the game's Ogg
/// wrapper reads to (ce-vorbis.md: produced bytes are compared with `+56`,
/// not the compressed length at `+64`). Read from the struct's raw bytes
/// because no field names it; checked against the kit: Ogg permutations
/// store `granule × channels × 2` (`sound\music\anfast_lp\alt_loops`:
/// 931,840 bytes), Xbox ADPCM ones 0. `None` when zero or not whole frames.
fn ce_decoded_bytes(permutation: &TagStruct<'_>, channels: u16) -> Option<u64> {
    ce_decoded_bytes_of(permutation.raw(), channels)
}

/// [`ce_decoded_bytes`] over a permutation's raw bytes.
fn ce_decoded_bytes_of(raw: &[u8], channels: u16) -> Option<u64> {
    const DECODED_BYTES_OFFSET: usize = 56;
    let word: [u8; 4] = raw.get(DECODED_BYTES_OFFSET..DECODED_BYTES_OFFSET + 4)?.try_into().ok()?;
    let bytes = u64::from(u32::from_le_bytes(word));
    let frame = 2 * u64::from(channels.max(1));
    (bytes > 0 && bytes % frame == 0).then_some(bytes)
}

/// The data field with a permutation's samples, in CE and the older Halo 2
/// layout. The H2 large permutation has three unnamed data fields; only the
/// sample definition holds audio. Never substitute the mouth or lipsync data
/// for an empty clip.
fn permutation_samples<'a>(permutation: &TagStruct<'a>) -> Option<TagField<'a>> {
    named(permutation, "samples")
        .or_else(|| permutation.fields_all().find(|field| field.data_definition_name() == Some("large_permutation_sound_samples")))
        .filter(|field| field.field_type() == TagFieldType::Data)
}

/// A permutation's samples, of a tag that was read whole.
pub fn inline_permutation_samples<'a>(permutation: &TagStruct<'a>) -> Option<&'a [u8]> {
    permutation_samples(permutation)?.as_data().filter(|data| !data.is_empty())
}

/// The permutation chained after each of a range's permutations, and how
/// many are heads. A stored `actual permutation count` above zero is the
/// tool's result and its `next permutation index` fields hold (Baboon
/// `actual_permutation_count`, `next_permutation`). A zero count is what the
/// engine's postprocess fills in (haloce_mcc_tag_test `0x87BFA0`): with
/// `split long sound into permutations`, one head chaining every
/// permutation in order; else every permutation a head with no chain.
/// (Baboon chains nothing for a zero count; the game is followed here.)
pub fn chain_layout(range: &TagStruct<'_>, permutations: &TagBlock<'_>, split: bool) -> (usize, Vec<Option<usize>>) {
    let count = permutations.len();
    // Halo 2 Sapien 0x793FA0 / Tool 0x821DB0 upgrade each large
    // permutation separately, even with the split flag set. The older
    // v0 layout still follows CE's head/next rules (Sapien 0x7943A0).
    if permutations.definition().name() == "large_sound_permutations_block" {
        return (count, vec![None; count]);
    }
    let stored = named(range, "actual permutation count").and_then(number_of).map_or(0, |value| value.max(0.0) as usize);
    if stored > 0 {
        let next = (0..count)
            .map(|index| {
                let permutation = permutations.element(index)?;
                let next = named(&permutation, "next permutation index").and_then(number_of)?;
                (next >= 0.0).then_some(next as usize).filter(|&next| next < count)
            })
            .collect();
        return (stored.min(count), next);
    }
    if split {
        let next = (0..count).map(|index| Some(index + 1).filter(|&next| next < count)).collect();
        (usize::from(count > 0), next)
    } else {
        (count, vec![None; count])
    }
}

/// The pieces chained after `head`, in order, each once.
pub fn chained_pieces(head: usize, next: &[Option<usize>]) -> Vec<usize> {
    let mut pieces = Vec::new();
    let mut seen = std::collections::HashSet::from([head]);
    let mut current = head;
    while let Some(following) = next.get(current).copied().flatten()
        && seen.insert(following)
    {
        pieces.push(following);
        current = following;
    }
    pieces
}

/// The permutations whose samples play when `head` does, in order: itself
/// and what is chained after it, up to one without samples.
fn chain_samples<'a>(permutations: &TagBlock<'a>, head: usize, next: &[Option<usize>]) -> Vec<(TagStruct<'a>, Piece)> {
    let chain = std::iter::once(head).chain(chained_pieces(head, next));
    chain
        .map_while(|index| {
            let permutation = permutations.element(index)?;
            let samples = Piece::whole(&permutation_samples(&permutation)?)?;
            Some((permutation, samples))
        })
        .collect()
}

/// The pieces of the recording at `place` in the tag at `root`, when it has
/// one there ([`TagSamples::read`] after the tag was saved).
pub(crate) fn pieces_at(root: &TagStruct<'_>, (range, permutation, _): (u16, u16, u32)) -> Option<Vec<Piece>> {
    let split = flag(root, "flags", "split long sound into permutations");
    let range = root.block_containing("pitch range")?.element(usize::from(range))?;
    let permutations = range.block_containing("permutation")?;
    let (heads, next) = chain_layout(&range, &permutations, split);
    let head = usize::from(permutation);
    let pieces: Vec<Piece> = if head < heads { chain_samples(&permutations, head, &next).into_iter().map(|(_, piece)| piece).collect() } else { Vec::new() };
    (!pieces.is_empty()).then_some(pieces)
}

/// Every pitch range of a layout that keeps samples on its permutations
/// (Halo CE; Halo 2's older layout), added to `definition`: each head
/// permutation's recording with its chained pieces, codec from `compression`
/// (the permutation's, else the tag's), channels from `encoding`, rate from
/// `sample rate` (Baboon `permutation_inline_params`). A permutation without
/// samples has no media; one whose compression has no decoder has none
/// either, with an `UnsupportedCodec` note. `file` is the tag that is read.
pub(crate) fn read_inline_pitch_ranges(
    root: &TagStruct<'_>,
    ranges: &TagBlock<'_>,
    units: Units,
    context: &ReadContext<'_>,
    file: &TagFileName,
    definition: &mut SoundDefinition,
) -> Result<(), TagLoadError> {
    let channels = enum_name(root, "encoding").and_then(|name| channels_for(&name)).unwrap_or(1);
    let sample_rate = enum_name(root, "sample rate").and_then(|name| rate_for(&name)).unwrap_or(22_050);
    let tag_compression = enum_name(root, "compression");
    let split = definition.flags.split_long_sound;
    let stamp = context.stamp(&TagKey::of(context.cx.key().store, file), None);
    for (pr_index, range_struct) in ranges.iter().enumerate() {
        let stored_bend = bounds(&range_struct, "bend bounds");
        let stored_natural = number(&range_struct, "natural pitch");
        let (natural_pitch, bend_bounds) = match units {
            Units::HaloCe => {
                let natural = stored_natural.unwrap_or(1.0);
                let bend = pitch_range_postprocess(natural, stored_bend.unwrap_or((1.0, 1.0)));
                (ratio_to_cents(natural), (ratio_to_cents(bend.0), ratio_to_cents(bend.1)))
            }
            Units::CentsDecibels => (stored_natural.unwrap_or(0.0), stored_bend.unwrap_or((0.0, 0.0))),
        };
        let mut range = SoundPitchRange {
            name: text(&range_struct, "name"),
            natural_pitch,
            bend_bounds,
            max_gain_pitch_bounds: (0.0, 0.0),
            playback_bend_bounds: (0.0, 0.0),
            actual_permutation_count: 0,
            permutations: Vec::new(),
        };
        let Some(permutations) = range_struct.block_containing("permutation") else {
            definition.pitch_ranges.push(range);
            continue;
        };
        let (actual, next) = chain_layout(&range_struct, &permutations, split);
        range.actual_permutation_count = index_u16(actual);
        for (perm_index, perm_struct) in permutations.iter().enumerate() {
            let stored_skip = number(&perm_struct, "skip fraction").unwrap_or(0.0);
            let stored_gain = number(&perm_struct, "gain").unwrap_or(0.0);
            let (skip, gain_db) = match units {
                Units::HaloCe => {
                    let (skip, gain) = permutation_postprocess(stored_skip, stored_gain);
                    (skip, amplitude_to_db(gain.min(1.0)))
                }
                Units::CentsDecibels => (stored_skip, stored_gain),
            };
            let mut permutation = SoundPermutation {
                name: text(&perm_struct, "name"),
                skip: SkipFraction::Fixed(skip),
                gain_db,
                media: None,
                next_piece: next.get(perm_index).copied().flatten().map(index_u16),
                sample_count: None,
                language_sample_counts: Vec::new(),
            };
            // Past the actual count are the pieces the heads chain into.
            let chain = if perm_index < actual { chain_samples(&permutations, perm_index, &next) } else { Vec::new() };
            if !chain.is_empty() {
                let compression = enum_name(&perm_struct, "compression").or_else(|| tag_compression.clone()).unwrap_or_default();
                let Some(codec) = codec_for(&compression) else {
                    definition.notes.push(format!("UnsupportedCodec: sound {} pitch range {pr_index} permutation {perm_index}: compression {compression:?} has no decoder", context.path));
                    range.permutations.push(permutation);
                    continue;
                };
                // Halo CE Ogg: every piece's stored decoded count (`+56`),
                // summed over the chain; any piece without one leaves the
                // whole length unknown.
                let stored_frames = match (units, codec) {
                    (Units::HaloCe, InlineCodec::OggVorbis) => {
                        let decoded: Option<u64> = chain.iter().map(|(piece, _)| ce_decoded_bytes(piece, channels)).sum();
                        decoded.map(|bytes| bytes / (2 * u64::from(channels.max(1))))
                    }
                    (Units::HaloCe | Units::CentsDecibels, _) => None,
                };
                let bytes: usize = chain.iter().map(|(_, piece)| piece.at.len()).sum();
                permutation.sample_count = stored_frames.or_else(|| fixed_rate_frames(codec, bytes, channels));
                let place = (index_u16(pr_index), index_u16(perm_index), 0);
                let pieces = chain.into_iter().map(|(_, piece)| piece).collect();
                let samples = TagSamples::describe(context.cx, file.clone(), pieces, place, None, context.params.h2_remastered);
                match samples {
                    Ok(samples) => {
                        let content = samples.hash;
                        let media = MediaRef::at(&stamp, MediaSource::InTag { samples, codec, channels, sample_rate, stored_frames }, content, place, permutation.sample_count);
                        permutation.media = Some(media.id);
                        definition.media.push(Arc::new(media));
                    }
                    Err(error) => definition.notes.push(unread_samples(context.path, pr_index, perm_index, error)?),
                }
            }
            range.permutations.push(permutation);
        }
        definition.pitch_ranges.push(range);
    }
    Ok(())
}

/// The note of samples that could not be read for their hash. A tag that
/// changed under the job, and a cancel, stay errors.
pub(crate) fn unread_samples(path: &str, range: usize, permutation: usize, error: TagLoadError) -> Result<String, TagLoadError> {
    match error {
        TagLoadError::Changed { .. } | TagLoadError::Cancelled => Err(error),
        TagLoadError::NoReference
        | TagLoadError::UnknownGroup(_)
        | TagLoadError::NotFound { .. }
        | TagLoadError::Unreadable { .. }
        | TagLoadError::NotUsable { .. }
        | TagLoadError::Cyclic { .. } => Ok(format!("MissingMedia: sound {path} pitch range {range} permutation {permutation}: {error}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// acoustics.md (`0x880740`): a CE cone's outside gain of 0 reaches
    /// −10000 mB (−100 dB), past the tag's −96 dB amplitude floor.
    #[test]
    fn a_ce_cone_outside_gain_floors_at_minus_100_db() {
        assert_eq!(cone_gain_db(0.0), -100.0);
        assert_eq!(cone_gain_db(1.0), 0.0);
        assert!((cone_gain_db(0.5) - 20.0 * 0.5f32.log10()).abs() < 1e-5);
        assert_eq!(cone_gain_db(1.0e-9), -100.0);
        assert_eq!(amplitude_to_db(0.0), -96.0, "other levels keep their floor");
    }

    #[test]
    fn a_ce_load_step_widens_the_bend_and_fills_an_unset_gain() {
        assert_eq!(pitch_range_postprocess(1.5, (0.9, 1.1)), (0.9, 1.5));
        assert_eq!(pitch_range_postprocess(0.0, (1.2, 1.4)), (1.0, 1.4), "an unset natural pitch is the recorded one");
        assert_eq!(permutation_postprocess(1.5, 0.0), (1.0, 1.0));
        assert_eq!(permutation_postprocess(-1.0, 0.25), (0.0, 0.25));
    }

    #[test]
    fn compression_options_map_by_exact_name() {
        assert_eq!(codec_for("none (big endian)"), Some(InlineCodec::Pcm { big_endian: true }));
        assert_eq!(codec_for("none"), Some(InlineCodec::Pcm { big_endian: false }));
        assert_eq!(codec_for("Xbox ADPCM"), Some(InlineCodec::XboxAdpcm));
        assert_eq!(codec_for("ogg"), Some(InlineCodec::OggVorbis));
        assert_eq!(codec_for("opus"), Some(InlineCodec::Opus));
        assert_eq!(codec_for("ima adpcm"), None);
        assert_eq!(codec_for("wma"), None);
        assert_eq!(channels_for("codec"), Some(2));
        assert_eq!(channels_for("5.1"), None);
        assert_eq!(rate_for("44kHz"), Some(44_100));
        assert_eq!(rate_for("11kHz"), None);
    }

    #[test]
    fn chains_follow_next_indices_once() {
        let next = vec![Some(2), None, Some(3), Some(0)];
        assert_eq!(chained_pieces(0, &next), vec![2, 3]);
        assert_eq!(chained_pieces(1, &next), Vec::<usize>::new());
        let looping = vec![Some(1), Some(0)];
        assert_eq!(chained_pieces(0, &looping), vec![1]);
    }

    #[test]
    fn units_convert_to_cents_and_decibels() {
        assert!((ratio_to_cents(2.0) - 1200.0).abs() < 1e-3);
        assert_eq!(ratio_to_cents(1.0), 0.0);
        assert_eq!(ratio_to_cents(0.0), 0.0);
        assert!((amplitude_to_db(0.5) + 6.0206).abs() < 1e-3);
        assert_eq!(amplitude_to_db(0.0), -96.0);
        assert_eq!(fixed_rate_frames(InlineCodec::XboxAdpcm, 72, 1), Some(128));
        assert_eq!(fixed_rate_frames(InlineCodec::Pcm { big_endian: false }, 8, 2), Some(2));
        assert_eq!(fixed_rate_frames(InlineCodec::OggVorbis, 8, 2), None);
    }

    #[test]
    fn ce_decoded_count_is_little_endian_at_56() {
        // alt_loops permutation 0: `00 38 0e 00` at +56 → 931,840 bytes.
        let mut raw = vec![0u8; 124];
        raw[56..60].copy_from_slice(&[0x00, 0x38, 0x0e, 0x00]);
        assert_eq!(ce_decoded_bytes_of(&raw, 2), Some(931_840));
        // Zero (Xbox ADPCM), a partial frame, or a short struct: unknown.
        assert_eq!(ce_decoded_bytes_of(&[0u8; 124], 2), None);
        raw[56..60].copy_from_slice(&6u32.to_le_bytes());
        assert_eq!(ce_decoded_bytes_of(&raw, 2), None);
        assert_eq!(ce_decoded_bytes_of(&raw[..58], 1), None);
    }
}
