//! Turning an Xbox 360 animation blob round into the byte order a PC tag reads.
//!
//! It owns the map of where an `animation_data` blob keeps its multi-byte
//! values; decoding those values is [`super::codec`]'s business and reading the
//! blob out of a 360 resource is [`super::resource`]'s.
//!
//! A blob is a run of sections whose byte sizes the member's `data sizes` gives,
//! laid end to end in that order. Each section's shape is the one the game's
//! own `c_animation_data::byte_swap` gives it: three codec streams, flat arrays,
//! and structured sections (blend screen, object-space offsets, extended blocks,
//! FIK anchors) whose headers say where their words lie. Nothing in the blob
//! says which section is which, so the section index is the map, and a section
//! this does not recognise is refused rather than swapped on a guess -- a
//! wrongly swapped animation plays, which is a worse failure than one that does
//! not convert.

use super::codec::{Codec, curve_word_offsets};
use crate::io::slice::{i16_at, u32_at, u8_at};
use crate::io::Endian::Be;

/// Why a blob could not be turned round.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SwapRefusal {
    /// The section sizes do not add up to the blob.
    SizesDisagree { sections: usize, blob: usize },
    /// A codec whose stream shape this does not know.
    UnknownCodec(u8),
    /// A codec that is known but whose stream would not walk.
    UnreadableStream(Codec),
    /// A section that carries something, at an index with no known shape.
    UnknownSection { index: usize, size: usize },
    /// A stream ran past the end of its section.
    Truncated { section: usize },
    /// A section whose contents break a rule the game asserts on swapping it.
    UnreadableSection { index: usize },
}

impl std::fmt::Display for SwapRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SizesDisagree { sections, blob } => write!(
                f,
                "the section sizes add up to {sections} bytes but the blob is {blob}",
            ),
            Self::UnknownCodec(byte) => {
                write!(f, "animation codec {byte} is not one this knows the shape of")
            }
            Self::UnreadableStream(codec) => {
                write!(f, "the {codec:?} stream would not read back")
            }
            Self::UnknownSection { index, size } => write!(
                f,
                "section {index} carries {size} bytes and this does not know its shape",
            ),
            Self::Truncated { section } => {
                write!(f, "section {section} runs past the end of the blob")
            }
            Self::UnreadableSection { index } => {
                write!(f, "section {index} does not hold what the game would swap there")
            }
        }
    }
}

/// The `data sizes` index of each section, in the order they sit in the blob:
/// the game's `e_internal_data_type`, which `c_animation_data::byte_swap`
/// (Reach 360 0x83295a50) walks.
///
/// From `blend_screen_data` on, the schema's names (`packed_data_sizes_struct`)
/// say what each holds. The first seven keep the names an older engine used
/// and hold something else -- `static_node_flags` is the static codec stream's
/// byte size, not the static flags' -- so those are named for what the game
/// reads there (its asserts name 2, 3 and 5 `_data_type_static_node_flags`,
/// `_data_type_animated_node_flags` and `_data_type_pill_offset`). Matches
/// the positional reading in [`super::codec`].
const STATIC_CODEC: usize = 0;
const ANIMATED_CODEC: usize = 1;
const STATIC_FLAGS: usize = 2;
const ANIMATED_FLAGS: usize = 3;
const MOVEMENT: usize = 4;
const PILL_OFFSET: usize = 5;
/// The uncompressed source stream the tools compress from
/// (`animation_convert_uncompressed_data` reads it); a codec stream like the
/// first two.
const UNCOMPRESSED_CODEC: usize = 6;
const BLEND_SCREEN_DATA: usize = 7;
const OBJECT_SPACE_OFFSET_DATA: usize = 8;
const IK_CHAIN_EVENT_DATA: usize = 9;
const IK_CHAIN_CONTROL_DATA: usize = 10;
const IK_CHAIN_PROXY_DATA: usize = 11;
const IK_CHAIN_POLE_VECTOR_DATA: usize = 12;
const UNCOMPRESSED_OBJECT_SPACE_DATA: usize = 13;
const FIK_ANCHOR_DATA: usize = 14;
const UNCOMPRESSED_OBJECT_SPACE_NODE_FLAGS: usize = 15;
const COMPRESSED_EVENT_CURVE: usize = 16;

/// Sections that are flat arrays of 32-bit values: flag words, the per-frame
/// movement structs (every member a float) and the pill offsets (points).
const WORD_ARRAY_SECTIONS: &[usize] = &[STATIC_FLAGS, ANIMATED_FLAGS, MOVEMENT, PILL_OFFSET];

/// Turn one `animation_data` blob round in place.
///
/// `data_sizes` is the member's own, in schema order; `frame_count` is what the
/// member declares, which the keyframe and curve codecs need to walk their
/// streams and the object-space offsets need to size theirs.
///
/// `uncompressed_object_space_data` and its node flags are the only sections
/// the game's own swap leaves alone (the tools read them in
/// `compress_fik_data_with_codec`); carrying them is refused rather than
/// guessed at.
///
/// The blob changes only when every section turns round: the section
/// walkers swap headers before later checks can refuse, so they work on a
/// copy and an `Err` leaves `blob` exactly as it came in.
pub fn swap_animation_blob(
    blob: &mut [u8],
    data_sizes: &[i32],
    frame_count: u16,
) -> Result<(), SwapRefusal> {
    let sections: usize = data_sizes.iter().map(|size| (*size).max(0) as usize).sum();
    if sections != blob.len() {
        return Err(SwapRefusal::SizesDisagree { sections, blob: blob.len() });
    }
    let mut work = blob.to_vec();
    swap_sections(&mut work, data_sizes, frame_count)?;
    blob.copy_from_slice(&work);
    Ok(())
}

/// The section walk behind [`swap_animation_blob`], which may leave `blob`
/// half-turned when it refuses.
fn swap_sections(blob: &mut [u8], data_sizes: &[i32], frame_count: u16) -> Result<(), SwapRefusal> {
    let mut at = 0usize;
    for (index, size) in data_sizes.iter().enumerate() {
        let size = (*size).max(0) as usize;
        if size == 0 {
            continue;
        }
        let end = at + size;
        let section = blob.get_mut(at..end).ok_or(SwapRefusal::Truncated { section: index })?;
        match index {
            STATIC_CODEC => swap_codec_stream(section, frame_count, true)?,
            ANIMATED_CODEC | UNCOMPRESSED_CODEC => swap_codec_stream(section, frame_count, false)?,
            _ if WORD_ARRAY_SECTIONS.contains(&index) => swap_words(section, 4),
            BLEND_SCREEN_DATA => swap_blend_screen(section)?,
            OBJECT_SPACE_OFFSET_DATA => swap_object_space_offsets(section, frame_count)?,
            IK_CHAIN_EVENT_DATA | IK_CHAIN_PROXY_DATA => {
                swap_extended_block(section, index, Element::Orientation, false)?
            }
            IK_CHAIN_CONTROL_DATA => swap_extended_block(section, index, Element::Float, false)?,
            IK_CHAIN_POLE_VECTOR_DATA => {
                swap_extended_block(section, index, Element::Point, false)?
            }
            // Always the curve form, whatever its codec byte says.
            COMPRESSED_EVENT_CURVE => swap_extended_block(section, index, Element::Float, true)?,
            FIK_ANCHOR_DATA => swap_fik_anchors(section)?,
            // The game leaves these two alone (see above).
            UNCOMPRESSED_OBJECT_SPACE_DATA | UNCOMPRESSED_OBJECT_SPACE_NODE_FLAGS => {
                return Err(SwapRefusal::UnknownSection { index, size });
            }
            _ => return Err(SwapRefusal::UnknownSection { index, size }),
        }
        at = end;
    }
    Ok(())
}

/// Turn round the `width`-byte values of `bytes[at..at + len]`, or refuse when
/// the run leaves the section.
fn swap_run(
    bytes: &mut [u8],
    at: usize,
    len: usize,
    width: usize,
    index: usize,
) -> Result<(), SwapRefusal> {
    let run = at
        .checked_add(len)
        .and_then(|end| bytes.get_mut(at..end))
        .ok_or(SwapRefusal::Truncated { section: index })?;
    swap_words(run, width);
    Ok(())
}

/// Turn `blend_screen_data` round, as `c_animation_data::byte_swap` does.
///
/// An `s_blend_screen_data` opens it: the screen's kind, point count and
/// element count as single bytes, a spare byte, then the offsets of the points
/// and of the elements. The points are `vector2d`s, two floats each. The
/// elements -- 4-byte linear segments for kind 0, 8-byte triangles for the
/// others -- are single bytes throughout and stay as they are.
fn swap_blend_screen(section: &mut [u8]) -> Result<(), SwapRefusal> {
    const HEADER: usize = 12;
    let index = BLEND_SCREEN_DATA;
    let truncated = SwapRefusal::Truncated { section: index };
    if section.len() < HEADER {
        return Err(truncated);
    }
    let points = u8_at(section, 1).map_err(|_| truncated.clone())? as usize;
    let points_at = u32_at(section, 4, Be).map_err(|_| truncated)? as usize;
    swap_run(section, 4, HEADER - 4, 4, index)?;
    swap_run(section, points_at, points * 8, 4, index)
}

/// Turn `object_space_offset_data` round, as `c_animation_data::byte_swap`
/// does: an `s_object_space_offset_data` (node count, three spare bytes, the
/// offsets of the node indices and of the orientations), an `i16` node index
/// per node, then a `real_orientation` -- eight floats -- per node per frame.
fn swap_object_space_offsets(section: &mut [u8], frame_count: u16) -> Result<(), SwapRefusal> {
    const HEADER: usize = 12;
    const ORIENTATION: usize = 32;
    let index = OBJECT_SPACE_OFFSET_DATA;
    let truncated = SwapRefusal::Truncated { section: index };
    if section.len() < HEADER {
        return Err(truncated);
    }
    let nodes = u8_at(section, 0).map_err(|_| truncated.clone())? as usize;
    let nodes_at = u32_at(section, 4, Be).map_err(|_| truncated.clone())? as usize;
    let orientations_at = u32_at(section, 8, Be).map_err(|_| truncated)? as usize;
    swap_run(section, 4, HEADER - 4, 4, index)?;
    swap_run(section, nodes_at, nodes * 2, 2, index)?;
    swap_run(
        section,
        orientations_at,
        nodes * frame_count as usize * ORIENTATION,
        4,
        index,
    )
}

/// What one entry of an extended block holds per frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Element {
    /// A `real_orientation`: in the curve form, three entries in turn --
    /// rotation, translation, scale.
    Orientation,
    Float,
    Point,
}

impl Element {
    fn size(self) -> usize {
        match self {
            Self::Orientation => 32,
            Self::Float => 4,
            Self::Point => 12,
        }
    }
}

/// Turn an extended block round, as `byte_swap_extended_block_data<T>` does.
///
/// An `s_extended_block_data_header` opens it: the codec byte, the entry
/// count, two spare bytes, then the offsets of an `i16` frame count and an
/// `i32` stream offset per entry. Codec 0 and 255 store each entry's frames
/// raw, all floats; codec 1 stores each as a packed curve stream.
/// `force_curve` is the game's own override for `compressed_event_curve`.
fn swap_extended_block(
    section: &mut [u8],
    index: usize,
    element: Element,
    force_curve: bool,
) -> Result<(), SwapRefusal> {
    const HEADER: usize = 12;
    let truncated = SwapRefusal::Truncated { section: index };
    if section.len() < HEADER {
        return Err(truncated);
    }
    let codec = if force_curve { 1 } else { u8_at(section, 0).map_err(|_| truncated.clone())? };
    let count = u8_at(section, 1).map_err(|_| truncated.clone())? as usize;
    let frames_at = u32_at(section, 4, Be).map_err(|_| truncated.clone())? as usize;
    let offsets_at = u32_at(section, 8, Be).map_err(|_| truncated.clone())? as usize;
    let mut entries = Vec::with_capacity(count);
    for entry in 0..count {
        let frames = i16_at(section, frames_at + 2 * entry, Be).map_err(|_| truncated.clone())?;
        let offset = u32_at(section, offsets_at + 4 * entry, Be).map_err(|_| truncated.clone())? as usize;
        entries.push((offset, frames.max(0) as usize));
    }
    swap_run(section, 4, HEADER - 4, 4, index)?;
    swap_run(section, frames_at, count * 2, 2, index)?;
    swap_run(section, offsets_at, count * 4, 4, index)?;
    match codec {
        0 | 0xFF => {
            for (offset, frames) in entries {
                swap_run(section, offset, frames * element.size(), 4, index)?;
            }
        }
        1 => {
            // `byte_swap_entries<real_orientation>` asserts the entries come
            // in threes.
            if element == Element::Orientation && !count.is_multiple_of(3) {
                return Err(SwapRefusal::UnreadableSection { index });
            }
            for (entry, (offset, _)) in entries.into_iter().enumerate() {
                let packed = match element {
                    Element::Orientation => match entry % 3 {
                        0 => Packed::Rotation,
                        1 => Packed::Translation,
                        _ => Packed::Scale,
                    },
                    Element::Float => Packed::Scale,
                    Element::Point => Packed::Translation,
                };
                swap_packed_stream(section, offset, packed, index)?;
            }
        }
        _ => return Err(SwapRefusal::UnreadableSection { index }),
    }
    Ok(())
}

/// Turn `fik_anchor_data` round, as `c_animation_data::byte_swap` does.
///
/// Four `i16`s open it: the anchor count, a spare, the `FI` signature and the
/// offset of the anchor table. Without the signature there is nothing past
/// them to turn. Each anchor is three `i16`s, the last two the offsets of its
/// rotation and translation streams.
fn swap_fik_anchors(section: &mut [u8]) -> Result<(), SwapRefusal> {
    const SIGNATURE: i16 = 0x4649;
    let index = FIK_ANCHOR_DATA;
    let truncated = SwapRefusal::Truncated { section: index };
    let count = i16_at(section, 0, Be).map_err(|_| truncated.clone())?;
    let signature = i16_at(section, 4, Be).map_err(|_| truncated.clone())?;
    let table = i16_at(section, 6, Be).map_err(|_| truncated.clone())?;
    swap_run(section, 0, 8, 2, index)?;
    if signature != SIGNATURE {
        return Ok(());
    }
    let table = usize::try_from(table).map_err(|_| truncated.clone())?;
    for anchor in 0..count.max(0) as usize {
        let at = table + 6 * anchor;
        let rotation = i16_at(section, at + 2, Be).map_err(|_| truncated.clone())?;
        let translation = i16_at(section, at + 4, Be).map_err(|_| truncated.clone())?;
        swap_run(section, at, 6, 2, index)?;
        let rotation = usize::try_from(rotation).map_err(|_| truncated.clone())?;
        let translation = usize::try_from(translation).map_err(|_| truncated.clone())?;
        swap_packed_stream(section, rotation, Packed::Rotation, index)?;
        swap_packed_stream(section, translation, Packed::Translation, index)?;
    }
    Ok(())
}

/// The three `t_packed_animation_stream_header` shapes.
#[derive(Debug, Clone, Copy)]
enum Packed {
    Rotation,
    Translation,
    Scale,
}

impl Packed {
    /// The type byte the game asserts, the floats of its range (which start at
    /// byte 8; a rotation's two range bytes at 6 are single bytes), where its
    /// values start, a value's size (all `i16`s), and its tangents' bytes.
    fn shape(self) -> (u8, usize, usize, usize, usize) {
        match self {
            Self::Rotation => (b'R', 0, 8, 6, 4),
            Self::Translation => (b'T', 4, 24, 6, 3),
            Self::Scale => (b'S', 2, 16, 2, 1),
        }
    }
}

/// Turn one packed curve stream round, as
/// `t_packed_animation_stream_header<..>::byte_swap` does.
///
/// Its header is the type byte, a spare, an `i16` spline count, a flags byte
/// and a spare, then the range floats. With flag 1 the stream is `count + 1`
/// values back to back; otherwise a byte per spline, then `count + 1` value
/// and tangent-byte pairs. Only the count, the range and the values' `i16`s
/// are words.
fn swap_packed_stream(
    section: &mut [u8],
    at: usize,
    packed: Packed,
    index: usize,
) -> Result<(), SwapRefusal> {
    let (type_id, range_floats, data, value, tangents) = packed.shape();
    let truncated = SwapRefusal::Truncated { section: index };
    if *section.get(at).ok_or(truncated.clone())? != type_id {
        return Err(SwapRefusal::UnreadableSection { index });
    }
    swap_run(section, at + 8, range_floats * 4, 4, index)?;
    let count = i16_at(section, at + 2, Be).map_err(|_| truncated.clone())?;
    if count <= 0 {
        return Err(SwapRefusal::UnreadableSection { index });
    }
    swap_run(section, at + 2, 2, 2, index)?;
    let count = count as usize;
    let flags = *section.get(at + 4).ok_or(truncated)?;
    for key in 0..=count {
        let value_at = if flags & 1 != 0 {
            at + data + value * key
        } else {
            at + count + data + (tangents + value) * key
        };
        swap_run(section, value_at, value, 2, index)?;
    }
    Ok(())
}

/// Turn one codec stream round.
///
/// The static stream is one frame of rest pose whatever its header says, which
/// is why the frame count is not enough on its own to place a fullframe
/// stream's payload.
fn swap_codec_stream(
    stream: &mut [u8],
    frame_count: u16,
    is_static: bool,
) -> Result<(), SwapRefusal> {
    let byte = *stream.first().ok_or(SwapRefusal::Truncated { section: 0 })?;
    let codec = Codec::from_byte(byte).ok_or(SwapRefusal::UnknownCodec(byte))?;
    let frames = if is_static { 1 } else { frame_count.max(1) };
    match codec {
        // The three node counts and the codec byte are the first four bytes and
        // stay as they are; everything else in a fullframe header is a word.
        Codec::UncompressedStatic
        | Codec::UncompressedAnimated
        | Codec::EightByteQuantizedRotationOnly
        | Codec::BlendScreen => swap_fullframe(stream, codec, frames),
        Codec::ByteKeyframeLightlyQuantized | Codec::ReverseByteKeyframeLightlyQuantized => {
            swap_keyframe(stream, codec, 1)
        }
        Codec::WordKeyframeLightlyQuantized | Codec::ReverseWordKeyframeLightlyQuantized => {
            swap_keyframe(stream, codec, 2)
        }
        Codec::Curve | Codec::RevisedCurve => {
            let revised = codec == Codec::RevisedCurve;
            let words = curve_word_offsets(stream, codec, frames, revised)
                .ok_or(SwapRefusal::UnreadableStream(codec))?;
            for (at, width) in words {
                swap_one(stream, at, width as usize);
            }
            Ok(())
        }
        // Indices into a graph-level pool, behind a header whose offsets
        // the decoder reads as 32-bit words (at 12 and 16). There is no
        // big-endian sample to say how the rest of that header and the
        // index tables are laid out, so it is refused rather than turned
        // round as halves throughout, which would scramble those words.
        Codec::SharedStatic => Err(SwapRefusal::UnreadableStream(codec)),
        Codec::NoCompression => Err(SwapRefusal::UnknownCodec(byte)),
    }
}

/// Header of 32 bytes, then rotations, translations and scales, each a run of
/// per-node arrays whose stride the header gives.
#[allow(clippy::indexing_slicing, reason = "component runs over 0..3 and every per-component table is a [_; 3]")]
fn swap_fullframe(stream: &mut [u8], codec: Codec, frames: u16) -> Result<(), SwapRefusal> {
    const HEADER: usize = 32;
    if stream.len() < HEADER {
        return Err(SwapRefusal::UnreadableStream(codec));
    }
    let unreadable = SwapRefusal::UnreadableStream(codec);
    let byte = |at: usize| u8_at(stream, at).map(usize::from).map_err(|_| unreadable.clone());
    let counts = [byte(1)?, byte(2)?, byte(3)?];
    // Read before the header is turned round, because these are its own words.
    let word = |at: usize| u32_at(stream, at, Be).map(|word| word as usize).map_err(|_| unreadable.clone());
    let translation_offset = word(12)?;
    let scale_offset = word(16)?;
    let strides = [word(20)?, word(24)?, word(28)?];
    swap_stream_run(stream, 4, HEADER, 4, codec)?;

    // A quaternion is four 16-bit values in the quantized codecs and four
    // floats in the raw ones; a translation is three floats and a scale one.
    let quat_width = match codec {
        Codec::UncompressedAnimated | Codec::BlendScreen => 4,
        _ => 2,
    };
    let quat_size = quat_width * 4;
    let element = [quat_size, 12, 4];
    let width = [quat_width, 4, 4];
    let starts = [HEADER, translation_offset, scale_offset];
    // Strides the header gives may overlap (a node's run reaching into the
    // next one's), and a value swapped twice is a value not swapped at all,
    // the failure the curve walk dedups against; so each value turns once.
    let mut swapped = std::collections::HashSet::new();
    for component in 0..3 {
        let count = counts[component];
        if count == 0 {
            continue;
        }
        // A zero stride means the stream is written sequentially, which is what
        // a static pose does -- one frame per node, back to back.
        let stride = if strides[component] == 0 {
            element[component] * frames as usize
        } else {
            strides[component]
        };
        let start = starts[component];
        for node in 0..count {
            let at = start + node * stride;
            for frame in 0..frames as usize {
                let at = at + frame * element[component];
                if at + element[component] > stream.len() {
                    return Err(SwapRefusal::UnreadableStream(codec));
                }
                if !swapped.insert(at) {
                    continue;
                }
                swap_stream_run(stream, at, at + element[component], width[component], codec)?;
            }
        }
    }
    Ok(())
}

/// Header of 48 bytes, a packed word per node, then a key-time table and a
/// payload table per component.
#[allow(clippy::indexing_slicing, reason = "component runs over 0..3 and every per-component table is a [_; 3]")]
fn swap_keyframe(
    stream: &mut [u8],
    codec: Codec,
    time_width: usize,
) -> Result<(), SwapRefusal> {
    const HEADER: usize = 48;
    if stream.len() < HEADER {
        return Err(SwapRefusal::UnreadableStream(codec));
    }
    let unreadable = SwapRefusal::UnreadableStream(codec);
    let byte = |at: usize| u8_at(stream, at).map(usize::from).map_err(|_| unreadable.clone());
    let counts = [byte(1)?, byte(2)?, byte(3)?];
    let word = |at: usize| u32_at(stream, at, Be).map_err(|_| unreadable.clone());
    let time_starts = [word(20)? as usize, word(24)? as usize, word(28)? as usize];
    let payload_starts = [word(32)? as usize, word(36)? as usize, word(40)? as usize];
    swap_stream_run(stream, 4, HEADER, 4, codec)?;

    let packed_count = counts.iter().sum::<usize>();
    let packed_end = HEADER + packed_count * 4;
    if packed_end > stream.len() {
        return Err(SwapRefusal::UnreadableStream(codec));
    }
    // How far each component's tables run: the last key of the last node.
    let mut keys_end = [0usize; 3];
    let mut index = 0usize;
    for (component, count) in counts.iter().enumerate() {
        for _ in 0..*count {
            let at = HEADER + index * 4;
            let packed = u32_at(stream, at, Be).map_err(|_| SwapRefusal::UnreadableStream(codec))?;
            let end = (packed >> 12) as usize + (packed & 0xFFF) as usize;
            keys_end[component] = keys_end[component].max(end);
            index += 1;
        }
    }
    swap_stream_run(stream, HEADER, packed_end, 4, codec)?;

    let element = [8usize, 12, 4];
    let width = [2usize, 4, 4];
    for component in 0..3 {
        if keys_end[component] == 0 {
            continue;
        }
        if time_width > 1 {
            let start = time_starts[component];
            let end = start + keys_end[component] * time_width;
            if end > stream.len() {
                return Err(SwapRefusal::UnreadableStream(codec));
            }
            swap_stream_run(stream, start, end, time_width, codec)?;
        }
        let start = payload_starts[component];
        let end = start + keys_end[component] * element[component];
        if end > stream.len() {
            return Err(SwapRefusal::UnreadableStream(codec));
        }
        swap_stream_run(stream, start, end, width[component], codec)?;
    }
    Ok(())
}

/// Turn round the `width`-byte values of `stream[start..end]`, or refuse the
/// codec stream when the run leaves it.
fn swap_stream_run(stream: &mut [u8], start: usize, end: usize, width: usize, codec: Codec) -> Result<(), SwapRefusal> {
    swap_words(stream.get_mut(start..end).ok_or(SwapRefusal::UnreadableStream(codec))?, width);
    Ok(())
}

/// Reverse each `width`-byte group. A trailing part-group is left alone: it is
/// not a whole value, so there is nothing to turn round.
fn swap_words(bytes: &mut [u8], width: usize) {
    if width < 2 {
        return;
    }
    for word in bytes.chunks_exact_mut(width) {
        word.reverse();
    }
}

fn swap_one(bytes: &mut [u8], at: usize, width: usize) {
    if width < 2 {
        return;
    }
    if let Some(word) = bytes.get_mut(at..at + width) {
        word.reverse();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shared_static_stream_is_refused_rather_than_swapped_as_halves() {
        for len in [1usize, 3, 40] {
            let mut stream = vec![0u8; len];
            stream[0] = Codec::SharedStatic as u8;
            assert_eq!(
                swap_codec_stream(&mut stream, 1, true),
                Err(SwapRefusal::UnreadableStream(Codec::SharedStatic)),
                "{len} bytes"
            );
        }
    }

    /// `data sizes` with one section carrying `size` bytes.
    fn sizes_with(index: usize, size: usize) -> [i32; 17] {
        let mut sizes = [0; 17];
        sizes[index] = size as i32;
        sizes
    }

    #[test]
    fn a_one_dimensional_blend_screen_turns_every_point_and_no_segment_byte() {
        // Kind 0, two points, one 4-byte linear segment.
        let mut blob = vec![0u8, 2, 1, 0];
        blob.extend_from_slice(&12u32.to_be_bytes());
        blob.extend_from_slice(&28u32.to_be_bytes());
        for value in [1.0f32, 2.0, 3.0, 4.0] {
            blob.extend_from_slice(&value.to_be_bytes());
        }
        blob.extend_from_slice(&[5, 6, 7, 8]);
        let sizes = sizes_with(BLEND_SCREEN_DATA, blob.len());
        swap_animation_blob(&mut blob, &sizes, 1).unwrap();
        let mut want = vec![0u8, 2, 1, 0];
        want.extend_from_slice(&12u32.to_le_bytes());
        want.extend_from_slice(&28u32.to_le_bytes());
        for value in [1.0f32, 2.0, 3.0, 4.0] {
            want.extend_from_slice(&value.to_le_bytes());
        }
        want.extend_from_slice(&[5, 6, 7, 8]);
        assert_eq!(blob, want);
    }

    /// Every section and codec walker, handed a section cut off anywhere,
    /// refuses or turns what it holds; none reads or writes past the end.
    #[test]
    fn a_section_cut_off_anywhere_is_refused_never_a_panic() {
        let mut blend = vec![0u8, 2, 1, 0];
        blend.extend_from_slice(&12u32.to_be_bytes());
        blend.extend_from_slice(&28u32.to_be_bytes());
        blend.extend_from_slice(&[0x3F; 20]);
        let mut fullframe = vec![Codec::UncompressedStatic as u8, 1, 1, 1];
        fullframe.extend_from_slice(&[0; 8]);
        for word in [40u32, 52, 0, 0, 0] {
            fullframe.extend_from_slice(&word.to_be_bytes());
        }
        fullframe.extend_from_slice(&[0x11; 24]);
        let mut keyframe = vec![Codec::WordKeyframeLightlyQuantized as u8, 1, 0, 0];
        keyframe.extend_from_slice(&[0; 16]);
        for word in [52u32, 0, 0, 56, 0, 0] {
            keyframe.extend_from_slice(&word.to_be_bytes());
        }
        keyframe.extend_from_slice(&[0; 4]);
        keyframe.extend_from_slice(&1u32.to_be_bytes());
        keyframe.extend_from_slice(&[0x22; 12]);
        let mut fik = 1i16.to_be_bytes().to_vec();
        fik.extend_from_slice(&[0, 0, 0x46, 0x49, 0, 8, 0, 0, 0, 14, 0, 14]);
        fik.extend_from_slice(&[b'T', 0, 0, 1, 1, 0]);
        for len in 0..64 {
            let cut = |bytes: &[u8]| bytes[..len.min(bytes.len())].to_vec();
            let _ = swap_blend_screen(&mut cut(&blend));
            let _ = swap_object_space_offsets(&mut cut(&blend), 2);
            let _ = swap_extended_block(&mut cut(&blend), 0, Element::Point, false);
            let _ = swap_extended_block(&mut cut(&blend), 0, Element::Orientation, true);
            let _ = swap_fik_anchors(&mut cut(&fik));
            let _ = swap_codec_stream(&mut cut(&fullframe), 2, false);
            let _ = swap_codec_stream(&mut cut(&keyframe), 2, false);
        }
        assert!(swap_codec_stream(&mut fullframe.clone(), 1, true).is_ok());
        assert!(swap_codec_stream(&mut fullframe[..fullframe.len() - 1].to_vec(), 1, true).is_err());
        assert!(swap_codec_stream(&mut keyframe.clone(), 2, false).is_ok());
        assert!(swap_blend_screen(&mut blend[..11].to_vec()).is_err());
    }

    #[test]
    fn a_curve_extended_block_turns_its_words_and_leaves_its_bytes() {
        // Codec 1, one entry: frame counts at 12, offsets at 14, the stream at 18.
        let mut blob = vec![1u8, 1, 0, 0];
        blob.extend_from_slice(&12u32.to_be_bytes());
        blob.extend_from_slice(&14u32.to_be_bytes());
        blob.extend_from_slice(&3i16.to_be_bytes());
        blob.extend_from_slice(&18u32.to_be_bytes());
        // A scale stream of one spline: header, two range floats, a byte per
        // spline, then two value-and-tangent pairs (value first).
        blob.extend_from_slice(&[b'S', 9]);
        blob.extend_from_slice(&1i16.to_be_bytes());
        blob.extend_from_slice(&[0, 0, 0xAA, 0xBB]);
        blob.extend_from_slice(&0.5f32.to_be_bytes());
        blob.extend_from_slice(&2.0f32.to_be_bytes());
        blob.push(2);
        blob.extend_from_slice(&0x0102i16.to_be_bytes());
        blob.push(0x77);
        blob.extend_from_slice(&0x0304i16.to_be_bytes());
        blob.push(0x88);
        let sizes = sizes_with(IK_CHAIN_CONTROL_DATA, blob.len());
        swap_animation_blob(&mut blob, &sizes, 3)
            .unwrap();
        let mut want = vec![1u8, 1, 0, 0];
        want.extend_from_slice(&12u32.to_le_bytes());
        want.extend_from_slice(&14u32.to_le_bytes());
        want.extend_from_slice(&3i16.to_le_bytes());
        want.extend_from_slice(&18u32.to_le_bytes());
        want.extend_from_slice(&[b'S', 9]);
        want.extend_from_slice(&1i16.to_le_bytes());
        want.extend_from_slice(&[0, 0, 0xAA, 0xBB]);
        want.extend_from_slice(&0.5f32.to_le_bytes());
        want.extend_from_slice(&2.0f32.to_le_bytes());
        want.push(2);
        want.extend_from_slice(&0x0102i16.to_le_bytes());
        want.push(0x77);
        want.extend_from_slice(&0x0304i16.to_le_bytes());
        want.push(0x88);
        assert_eq!(blob, want);
    }

    #[test]
    fn object_space_offsets_turn_their_node_indices_as_halves_and_orientations_as_words() {
        // One node over two frames: its index at 12, its orientations at 14.
        let mut blob = vec![1u8, 0, 0, 0];
        blob.extend_from_slice(&12u32.to_be_bytes());
        blob.extend_from_slice(&14u32.to_be_bytes());
        blob.extend_from_slice(&7i16.to_be_bytes());
        for value in 0..16 {
            blob.extend_from_slice(&(value as f32).to_be_bytes());
        }
        let sizes = sizes_with(OBJECT_SPACE_OFFSET_DATA, blob.len());
        swap_animation_blob(&mut blob, &sizes, 2)
            .unwrap();
        let mut want = vec![1u8, 0, 0, 0];
        want.extend_from_slice(&12u32.to_le_bytes());
        want.extend_from_slice(&14u32.to_le_bytes());
        want.extend_from_slice(&7i16.to_le_bytes());
        for value in 0..16 {
            want.extend_from_slice(&(value as f32).to_le_bytes());
        }
        assert_eq!(blob, want);
    }

    #[test]
    fn a_section_the_game_leaves_alone_is_refused_not_swept_as_words() {
        let mut blob = vec![0u8; 8];
        assert_eq!(
            swap_animation_blob(&mut blob, &sizes_with(UNCOMPRESSED_OBJECT_SPACE_DATA, 8), 1),
            Err(SwapRefusal::UnknownSection { index: UNCOMPRESSED_OBJECT_SPACE_DATA, size: 8 })
        );
    }

    #[test]
    fn a_refused_blob_is_left_exactly_as_it_came_in() {
        // A valid blend screen followed by an extended block whose curve
        // stream is the wrong kind: the first section swaps, the second
        // refuses after swapping its own header.
        let mut blend = vec![0u8, 1, 0, 0];
        blend.extend_from_slice(&12u32.to_be_bytes());
        blend.extend_from_slice(&12u32.to_be_bytes());
        blend.extend_from_slice(&1.0f32.to_be_bytes());
        blend.extend_from_slice(&2.0f32.to_be_bytes());
        let mut pole = vec![1u8, 1, 0, 0];
        pole.extend_from_slice(&12u32.to_be_bytes());
        pole.extend_from_slice(&14u32.to_be_bytes());
        pole.extend_from_slice(&1i16.to_be_bytes());
        pole.extend_from_slice(&18u32.to_be_bytes());
        pole.extend_from_slice(&[b'S'; 8]);
        let mut sizes = [0i32; 17];
        sizes[BLEND_SCREEN_DATA] = blend.len() as i32;
        sizes[IK_CHAIN_POLE_VECTOR_DATA] = pole.len() as i32;
        let mut blob = blend;
        blob.extend_from_slice(&pole);
        let before = blob.clone();
        assert_eq!(
            swap_animation_blob(&mut blob, &sizes, 1),
            Err(SwapRefusal::UnreadableSection { index: IK_CHAIN_POLE_VECTOR_DATA })
        );
        assert_eq!(blob, before);
    }

    #[test]
    fn overlapping_fullframe_strides_turn_each_value_once() {
        // An uncompressed static stream with one scale node over two frames
        // whose stride (4) is smaller than its two-frame run (8): the second
        // node's first frame is the first node's second frame.
        let mut stream = vec![Codec::UncompressedStatic as u8, 0, 0, 2];
        stream.extend_from_slice(&[0u8; 4]);
        stream.extend_from_slice(&[0u8; 4]);
        stream.extend_from_slice(&32u32.to_be_bytes()); // translations
        stream.extend_from_slice(&32u32.to_be_bytes()); // scales
        stream.extend_from_slice(&0u32.to_be_bytes());
        stream.extend_from_slice(&0u32.to_be_bytes());
        stream.extend_from_slice(&4u32.to_be_bytes()); // scale stride
        for value in [1.0f32, 2.0, 3.0] {
            stream.extend_from_slice(&value.to_be_bytes());
        }
        swap_fullframe(&mut stream, Codec::UncompressedStatic, 2).unwrap();
        let scales: Vec<f32> = stream[32..44]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect();
        assert_eq!(scales, [1.0, 2.0, 3.0]);
    }

    #[test]
    fn a_curve_stream_of_the_wrong_kind_is_refused() {
        // A pole vector entry must be a translation stream.
        let mut blob = vec![1u8, 1, 0, 0];
        blob.extend_from_slice(&12u32.to_be_bytes());
        blob.extend_from_slice(&14u32.to_be_bytes());
        blob.extend_from_slice(&1i16.to_be_bytes());
        blob.extend_from_slice(&18u32.to_be_bytes());
        blob.extend_from_slice(&[b'S'; 8]);
        let size = blob.len();
        assert_eq!(
            swap_animation_blob(&mut blob, &sizes_with(IK_CHAIN_POLE_VECTOR_DATA, size), 1),
            Err(SwapRefusal::UnreadableSection { index: IK_CHAIN_POLE_VECTOR_DATA })
        );
    }
}
