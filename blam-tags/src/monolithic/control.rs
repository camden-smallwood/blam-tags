//! Reading a monolithic build's resource control data into a tag's own blocks.
//!
//! It owns the walk from a resource's flat, address-linked control buffer into
//! the block tree a loose tag holds inline; which resources are worth walking,
//! and what to do with what comes out, is the converter's business.
//!
//! A `tgxc` resource is the engine's own memory image: struct bytes laid out
//! big-endian, with every pointer stubbed to zero and a fixup list that turns
//! the stubs back into `(tier, offset)` addresses. A loose tag says the same
//! thing as a tree of chunks. The two agree about the *shape* -- both are the
//! schema's structs -- so this walks the target's own field declarations and,
//! for each one, reads the matching bytes out of the control buffer:
//!
//! - a scalar is at the field's offset, in the source's byte order;
//! - a block is a 12-byte `(count, address, runtime)` triple, and its elements
//!   sit end to end at that address;
//! - a `data` field is a 20-byte descriptor whose address names a buffer;
//! - a nested struct or an inline array is where the schema says it is.
//!
//! Nothing here interprets what it copies. A field the schema does not describe
//! as one of those is counted and reported rather than guessed at.

use crate::tag_files::tag_groups::TagStructMut;
use crate::tag_files::tag_fields::TagFieldType;
use crate::io::Endian;
use crate::io::limits::{Depth, TooDeep};
use crate::io::slice::{self, OutOfBounds};

use super::{FixupAddress, FixupTier};

/// Why a control-data walk stopped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ControlReadError {
    /// A struct or block element reached past the end of its buffer.
    OutOfRange { at: usize, size: usize, available: usize },
    /// An address named a buffer this walk was not given.
    UnreadableTier { tier: FixupTier },
    /// The tree nested deeper than any real one does.
    TooDeep,
    /// A block declared more elements than the schema permits.
    ImplausibleCount { field: String, count: u32 },
}

impl std::fmt::Display for ControlReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OutOfRange { at, size, available } => write!(
                f,
                "a {size}-byte read at {at} runs past the {available} bytes there are",
            ),
            Self::UnreadableTier { tier } => {
                write!(f, "an address points into the {tier:?} buffer, which is not here")
            }
            Self::TooDeep => write!(f, "the struct tree nests deeper than this will follow"),
            Self::ImplausibleCount { field, count } => {
                write!(f, "{field} declares {count} elements, which its schema does not allow")
            }
        }
    }
}

impl From<OutOfBounds> for ControlReadError {
    fn from(error: OutOfBounds) -> Self {
        Self::OutOfRange { at: error.offset, size: error.size, available: error.length }
    }
}

impl From<TooDeep> for ControlReadError {
    fn from(_: TooDeep) -> Self {
        Self::TooDeep
    }
}

/// How deep a real resource tree goes, with room to spare.
const MAX_DEPTH: u32 = 16;

/// What was copied, for the report.
#[derive(Debug, Default, Clone, Copy)]
pub struct ControlReadTally {
    pub structs: usize,
    pub block_elements: usize,
    pub data_bytes: usize,
    /// Fields whose shape this walk has no reading for. None have been seen in
    /// the corpus; counted so a build that has one says so instead of writing a
    /// silent zero.
    pub skipped: usize,
    /// Values read but refused by the target field (a width or type the
    /// target does not take). Counted for the same reason as `skipped`.
    pub set_failed: usize,
}

/// Copy one struct out of the control data into `target`.
///
/// `at` is the struct's offset within `control`; `primary` is the resource's
/// always-resident buffer, which is where `data` payloads live.
pub fn read_struct_into(
    control: &[u8],
    primary: &[u8],
    at: usize,
    target: &mut TagStructMut<'_>,
    tally: &mut ControlReadTally,
) -> Result<(), ControlReadError> {
    read_struct_at(control, primary, control, at, target, tally, Depth::new(MAX_DEPTH))
}

fn read_struct_at(
    control: &[u8],
    primary: &[u8],
    // Which buffer *this* struct's own bytes are in. A block's address names
    // the buffer its elements live in, and for a BSP the big arrays -- the
    // collision nodes, the surfaces -- are in the primary one while the structs
    // pointing at them stay in the control data.
    here: &[u8],
    at: usize,
    target: &mut TagStructMut<'_>,
    tally: &mut ControlReadTally,
    depth: Depth,
) -> Result<(), ControlReadError> {
    let size = target.as_ref().definition().size();
    let raw = slice::bytes(here, at, size)?;
    tally.structs += 1;

    // Scalars first, straight off the raw bytes in the source's order (the
    // control image is always big-endian). The view keeps the target's own
    // sub-chunk tree, so a sub-chunk field reads back the target's freshly
    // defaulted value and is set to itself; the fields that do not live in
    // the bytes are filled from their addresses below.
    //
    // Fields are addressed by position, never by name: a struct can declare
    // two fields with the same clean name, and a name lookup finds the first
    // for both, reading it twice and writing the second's value over it.
    let values: Vec<(usize, crate::tag_files::tag_fields::TagFieldData)> = {
        let view = target.as_ref().over_raw(raw, Endian::Be);
        view.fields()
            .enumerate()
            .filter_map(|(ordinal, field)| field.value().map(|value| (ordinal, value)))
            .collect()
    };
    for (ordinal, value) in values {
        if let Some(mut field) = target.field_at_mut(ordinal)
            && field.set(value).is_err()
        {
            tally.set_failed += 1;
        }
    }

    // Then the fields that are somewhere else. Driven by the declaration
    // rather than by the names read above: those skip padding, and pairing the
    // two by position would read every field after the first pad at the wrong
    // offset.
    //
    // Everything the walk needs from a field's definition is taken in this one
    // pass -- an element's size and a block's limit included -- so the loop
    // below never goes back to the definition for the n-th field, which made
    // every struct quadratic in its field count.
    //
    // Each field also gets its position among the non-padding fields, which
    // is how `field_at_mut` addresses it (see the scalar pass for why not by
    // name). Padding never needs one: it has no value to fill.
    let mut next_ordinal = 0usize;
    let declared: Vec<_> = target
        .as_ref()
        .definition()
        .fields()
        .enumerate()
        .map(|(declared_index, field)| {
            let ordinal = next_ordinal;
            if !field.is_padding() {
                next_ordinal += 1;
            }
            // Only an error needs the field's name, so the walk keeps its
            // declaration index and looks the name up then, instead of
            // building a String for every field of every struct.
            (
                declared_index,
                ordinal,
                field.offset() as usize,
                field.field_type(),
                field
                    .as_block()
                    .map(|block| (block.struct_definition().size(), block.max_count())),
                field.as_array().map(|array| array.struct_definition().size()),
            )
        })
        .collect();
    for (declared_index, ordinal, offset, field_type, block_shape, array_element_size) in declared {
        match field_type {
            TagFieldType::Block => {
                let Some((element_size, limit)) = block_shape else { continue };
                let (count, address) = read_tag_block(here, at + offset)?;
                if count == 0 {
                    continue;
                }
                if limit > 0 && count > limit {
                    // The declared name carries the schema's own markers --
                    // a trailing `*`, a `{alias}`, a `!` -- and an error wants
                    // the name a reader sees.
                    let field = target
                        .as_ref()
                        .definition()
                        .fields()
                        .nth(declared_index)
                        .map(|field| crate::tag_files::tag_field_names::clean_field_name(field.name()).into_owned())
                        .unwrap_or_default();
                    return Err(ControlReadError::ImplausibleCount { field, count });
                }
                let elements = buffer_for(address, control, primary)?;
                let base = address.offset() as usize;
                // Every element must be there before any is added: an
                // unlimited block's count can claim billions.
                slice::table_end(base, count as usize, element_size, elements.len())?;
                let depth = depth.enter("control struct")?;
                let Some(mut field) = target.field_at_mut(ordinal) else { continue };
                let Some(mut block) = field.as_block_mut() else { continue };
                block.clear();
                for element in 0..count as usize {
                    let index = block.add_element();
                    let Some(mut element_target) = block.element_mut(index) else { continue };
                    tally.block_elements += 1;
                    read_struct_at(
                        control,
                        primary,
                        elements,
                        base + element * element_size,
                        &mut element_target,
                        tally,
                        depth,
                    )?;
                }
            }
            TagFieldType::Struct => {
                let Some(mut field) = target.field_at_mut(ordinal) else { continue };
                let Some(mut nested) = field.as_struct_mut() else { continue };
                read_struct_at(control, primary, here, at + offset, &mut nested, tally, depth.enter("control struct")?)?;
            }
            TagFieldType::Array => {
                let Some(element_size) = array_element_size else { continue };
                let Some(mut field) = target.field_at_mut(ordinal) else { continue };
                let Some(mut array) = field.as_array_mut() else { continue };
                for element in 0..array.len() {
                    let Some(mut element_target) = array.element_mut(element) else { continue };
                    read_struct_at(
                        control,
                        primary,
                        here,
                        at + offset + element * element_size,
                        &mut element_target,
                        tally,
                        depth.enter("control struct")?,
                    )?;
                }
            }
            TagFieldType::Data => {
                let (length, address) = read_tag_data(here, at + offset)?;
                let bytes = if length == 0 {
                    Vec::new()
                } else {
                    let base = address.offset() as usize;
                    let source = buffer_for(address, control, primary)?;
                    slice::bytes(source, base, length as usize)?.to_vec()
                };
                tally.data_bytes += bytes.len();
                if let Some(mut field) = target.field_at_mut(ordinal)
                    && field.set(crate::tag_files::tag_fields::TagFieldData::Data(bytes)).is_err()
                {
                    tally.set_failed += 1;
                }
            }
            // Nothing in the observed corpus, and a wrong guess would be worse
            // than an honest count.
            TagFieldType::TagReference
            | TagFieldType::StringId
            | TagFieldType::OldStringId
            | TagFieldType::PageableResource
            | TagFieldType::ApiInterop => tally.skipped += 1,
            _ => {}
        }
    }
    Ok(())
}

/// Which buffer an address names, and where in it.
fn buffer_for<'a>(
    address: FixupAddress,
    control: &'a [u8],
    primary: &'a [u8],
) -> Result<&'a [u8], ControlReadError> {
    match address.tier() {
        FixupTier::Control => Ok(control),
        FixupTier::Primary => Ok(primary),
        tier => Err(ControlReadError::UnreadableTier { tier }),
    }
}

/// `s_tag_block`: a count, an address, and a word the engine fills in.
fn read_tag_block(bytes: &[u8], at: usize) -> Result<(u32, FixupAddress), ControlReadError> {
    let raw = slice::bytes(bytes, at, 12)?;
    Ok((slice::u32_at(raw, 0, Endian::Be)?, FixupAddress(slice::u32_at(raw, 4, Endian::Be)?)))
}

/// `s_tag_data`: a size, two words the engine fills in, then the address.
fn read_tag_data(bytes: &[u8], at: usize) -> Result<(u32, FixupAddress), ControlReadError> {
    let raw = slice::bytes(bytes, at, 20)?;
    Ok((slice::u32_at(raw, 0, Endian::Be)?, FixupAddress(slice::u32_at(raw, 12, Endian::Be)?)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TagFile;
    use crate::tag_files::tag_fields::TagFieldData;

    /// Halo 3's `hs_source_files_block`: a 32-byte name at 0, a `data` field
    /// at 32, a block of 16-byte tag references at 52 (512 at most) and flags
    /// at 64. Small, and it has one of every shape the walk handles.
    fn source_file() -> TagFile {
        TagFile::new(crate::test_kits::definition("halo3_mcc/scenario_hs_source_file.json")).unwrap()
    }

    fn address(tier: u32, offset: u32) -> [u8; 4] {
        ((tier << 29) | offset).to_be_bytes()
    }

    /// A control image of one source file whose data sits in the primary
    /// buffer and whose `count` references follow it in the control data.
    fn control_image(count: u32, block_tier: u32) -> Vec<u8> {
        let mut control = vec![0u8; 68];
        control[..3].copy_from_slice(b"abc");
        control[32..36].copy_from_slice(&4u32.to_be_bytes());
        control[44..48].copy_from_slice(&address(2, 0));
        control[52..56].copy_from_slice(&count.to_be_bytes());
        control[56..60].copy_from_slice(&address(block_tier, 68));
        control[64..68].copy_from_slice(&1u32.to_be_bytes());
        control.resize(68 + 16 * count.min(4) as usize, 0);
        control
    }

    #[test]
    fn a_control_image_fills_the_scalars_data_and_block_of_its_struct() {
        let mut tag = source_file();
        let mut tally = ControlReadTally::default();
        read_struct_into(&control_image(2, 1), b"(hi)", 0, &mut tag.root_mut(), &mut tally).unwrap();

        let root = tag.root();
        assert_eq!(root.read_string("name").as_deref(), Some("abc"));
        assert_eq!(root.field("source").and_then(|field| field.as_data()), Some(&b"(hi)"[..]));
        assert_eq!(root.field("external references").and_then(|field| field.as_block()).map(|block| block.len()), Some(2));
        assert!(
            matches!(root.field("flags").and_then(|field| field.value()), Some(TagFieldData::LongFlags { value: 1, .. })),
            "the flags word is read big-endian"
        );
        assert_eq!((tally.structs, tally.block_elements, tally.data_bytes), (3, 2, 4));
        // Each reference element's tag reference has no reading here, and says so.
        assert_eq!(tally.skipped, 2);
    }

    #[test]
    fn a_struct_past_the_end_of_its_buffer_is_out_of_range() {
        let mut tag = source_file();
        let error = read_struct_into(&[0u8; 40], &[], 0, &mut tag.root_mut(), &mut ControlReadTally::default())
            .unwrap_err();
        assert_eq!(error, ControlReadError::OutOfRange { at: 0, size: 68, available: 40 });
    }

    /// Cut at any length, the control data or the primary buffer is out of
    /// range: the struct, the block's elements and the data payload are all
    /// needed. No cut panics.
    #[test]
    fn a_control_image_or_primary_buffer_cut_at_any_length_is_out_of_range() {
        let control = control_image(2, 1);
        let primary = b"(hi)";
        for length in 0..control.len() {
            let mut tag = source_file();
            let outcome = read_struct_into(&control[..length], primary, 0, &mut tag.root_mut(), &mut ControlReadTally::default());
            assert!(matches!(outcome, Err(ControlReadError::OutOfRange { .. })), "control cut at {length}: {outcome:?}");
        }
        for length in 0..primary.len() {
            let mut tag = source_file();
            let outcome = read_struct_into(&control, &primary[..length], 0, &mut tag.root_mut(), &mut ControlReadTally::default());
            assert!(matches!(outcome, Err(ControlReadError::OutOfRange { .. })), "primary cut at {length}: {outcome:?}");
        }
    }

    /// A struct offset or data address near the top of the address space is
    /// out of range, not an overflowed sum.
    #[test]
    fn a_struct_at_an_offset_too_large_to_add_to_is_out_of_range() {
        let mut tag = source_file();
        let outcome = read_struct_into(&control_image(0, 1), b"", usize::MAX - 4, &mut tag.root_mut(), &mut ControlReadTally::default());
        assert!(matches!(outcome, Err(ControlReadError::OutOfRange { .. })), "{outcome:?}");
    }

    #[test]
    fn a_block_in_a_buffer_the_walk_was_not_given_is_unreadable() {
        let mut tag = source_file();
        let error = read_struct_into(&control_image(1, 3), b"(hi)", 0, &mut tag.root_mut(), &mut ControlReadTally::default())
            .unwrap_err();
        assert_eq!(error, ControlReadError::UnreadableTier { tier: FixupTier::Secondary });
    }

    #[test]
    fn a_block_counting_past_its_schema_limit_is_refused() {
        let mut tag = source_file();
        let error = read_struct_into(&control_image(513, 1), b"(hi)", 0, &mut tag.root_mut(), &mut ControlReadTally::default())
            .unwrap_err();
        assert!(
            matches!(&error, ControlReadError::ImplausibleCount { field, count: 513 } if field == "external references"),
            "{error:?}"
        );
    }
}
