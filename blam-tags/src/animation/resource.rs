//! Reading a `model_animation_graph`'s runtime payload out of an Xbox 360
//! monolithic build's pageable resource.
//!
//! It owns the control-data walk that turns `tag resource groups[i]/tag_resource`
//! into the `group_members` a loose tag holds inline; the codec stream inside
//! each member's `animation_data` is [`super::codec`]'s business, and writing
//! the members back into a tag is the converter's.
//!
//! A loose MCC tag keeps the same struct tree as a chunked resource payload:
//! `model_animation_tag_resource_struct` is one `tag_block` of
//! `model_animation_tag_resource_member`, each 100 bytes of header plus a
//! `tag_data` pointing at the animation blob. A monolithic 360 build instead
//! keeps that tree as the engine had it in memory — a flat control-data buffer
//! with the pointers stubbed out and a fixup list to fill them back in — so the
//! same shape has to be read by address rather than by chunk.

use crate::io::limits::count_within;
use crate::io::slice::{bytes, i16_at, i32_at, u32_at, u8_at};
use crate::io::Endian::Be;
use crate::monolithic::{FixupAddress, FixupTier, XSyncState};

/// One `group_members[m]` element read out of a 360 resource.
///
/// Field names follow the schema. `data_sizes` is left as the raw seventeen
/// words rather than a named struct: what each one means shifts between engine
/// versions, and [`crate::animation::PackedDataSizes`] is the thing that knows.
#[derive(Debug, Clone)]
pub struct AnimationResourceMember {
    pub animation_index: i32,
    pub animation_checksum: i32,
    pub frame_count: i16,
    pub node_count: i8,
    pub movement_data_type: i8,
    /// `data sizes`, in schema order.
    pub data_sizes: [i32; DATA_SIZE_COUNT],
    /// The codec stream, in the byte order the 360 wrote it.
    pub animation_data: Vec<u8>,
}

/// How many words `packed_data_sizes_struct` declares in Reach.
pub const DATA_SIZE_COUNT: usize = 17;

/// On-disk size of one `model_animation_tag_resource_member`.
const MEMBER_SIZE: usize = 100;
/// `s_tag_block`: count, address, and a runtime word.
const TAG_BLOCK_SIZE: usize = 12;
/// `s_tag_data`: size, then flags and stream position, then the address.
const TAG_DATA_ADDRESS: usize = 12;

/// Walk a 360 animation resource and return its members.
///
/// `primary` is the resource's always-resident buffer, which is where the blobs
/// themselves live; the control data holds only the structs pointing at them.
/// Returns `None` when the state carries no control data or its root does not
/// point where a resource root has to.
pub fn read_members(state: &XSyncState, primary: &[u8]) -> Option<Vec<AnimationResourceMember>> {
    let control = state.apply_control_fixups();
    let root = FixupAddress(state.header.root_address);
    if root.tier() != FixupTier::Control {
        return None;
    }
    let (count, address) = read_tag_block(&control, root.offset() as usize)?;
    // A resource with no members is a real thing -- an inheriting graph carries
    // one and leaves it empty -- so an empty list is a success, not a miss.
    if count == 0 {
        return Some(Vec::new());
    }
    if address.tier() != FixupTier::Control {
        return None;
    }
    read_member_array(&control, primary, address.offset() as usize, count)
}

/// Read `count` members laid end to end from `first` in `control`.
///
/// `count` is an unchecked word from the file, so it is bounded by the members
/// the control data can actually hold before anything is reserved for it: a
/// garbage count must miss, not ask the allocator for gigabytes.
fn read_member_array(control: &[u8], primary: &[u8], first: usize, count: u32) -> Option<Vec<AnimationResourceMember>> {
    let count = count_within(count.into(), MEMBER_SIZE, control.len().saturating_sub(first)).ok()?;
    let mut members = Vec::with_capacity(count);
    for index in 0..count {
        let at = first.checked_add(index.checked_mul(MEMBER_SIZE)?)?;
        members.push(read_member(control, primary, at)?);
    }
    Some(members)
}

fn read_member(
    control: &[u8],
    primary: &[u8],
    at: usize,
) -> Option<AnimationResourceMember> {
    let raw = bytes(control, at, MEMBER_SIZE).ok()?;
    let mut data_sizes = [0i32; DATA_SIZE_COUNT];
    for (index, size) in data_sizes.iter_mut().enumerate() {
        *size = i32_at(raw, 12 + index * 4, Be).ok()?;
    }
    let (length, address) = read_tag_data(raw, 80)?;
    // The blob is in whichever buffer the address names. Control-tier is
    // unobserved for animation data but costs nothing to accept.
    let source: &[u8] = match address.tier() {
        FixupTier::Primary => primary,
        FixupTier::Control => control,
        // A zero-length blob has a null address, which is not a failure.
        _ if length == 0 => &[],
        _ => return None,
    };
    let start = address.offset() as usize;
    let animation_data = bytes(source, start, length as usize).ok()?.to_vec();
    Some(AnimationResourceMember {
        animation_index: i32_at(raw, 0, Be).ok()?,
        animation_checksum: i32_at(raw, 4, Be).ok()?,
        frame_count: i16_at(raw, 8, Be).ok()?,
        node_count: u8_at(raw, 10).ok()? as i8,
        movement_data_type: u8_at(raw, 11).ok()? as i8,
        data_sizes,
        animation_data,
    })
}

fn read_tag_block(data: &[u8], at: usize) -> Option<(u32, FixupAddress)> {
    let raw = bytes(data, at, TAG_BLOCK_SIZE).ok()?;
    Some((u32_at(raw, 0, Be).ok()?, FixupAddress(u32_at(raw, 4, Be).ok()?)))
}

fn read_tag_data(data: &[u8], at: usize) -> Option<(u32, FixupAddress)> {
    let raw = bytes(data, at, 20).ok()?;
    Some((u32_at(raw, 0, Be).ok()?, FixupAddress(u32_at(raw, TAG_DATA_ADDRESS, Be).ok()?)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_member_count_past_the_control_data_misses_rather_than_reserving_it() {
        let control = vec![0u8; MEMBER_SIZE * 2];
        assert!(read_member_array(&control, &[], 0, u32::MAX).is_none());
        assert!(read_member_array(&control, &[], MEMBER_SIZE, 2).is_none());
        assert!(read_member_array(&control, &[], usize::MAX, 1).is_none());
    }

    /// A member cut off anywhere, or whose blob runs past its buffer, misses
    /// rather than panicking; a whole one reads its fields and its blob.
    #[test]
    fn a_member_cut_short_misses_and_a_whole_one_reads() {
        let mut control = vec![0u8; MEMBER_SIZE];
        control[..4].copy_from_slice(&7i32.to_be_bytes());
        control[8..10].copy_from_slice(&30i16.to_be_bytes());
        control[10] = 5;
        control[80..84].copy_from_slice(&3u32.to_be_bytes());
        let primary_address = FixupAddress((2 << 29) | 2);
        assert_eq!(primary_address.tier(), FixupTier::Primary);
        control[92..96].copy_from_slice(&primary_address.0.to_be_bytes());
        let primary = [0, 0, 0xA, 0xB, 0xC];
        let member = read_member(&control, &primary, 0).expect("a whole member");
        assert_eq!((member.animation_index, member.frame_count, member.node_count), (7, 30, 5));
        assert_eq!(member.animation_data, [0xA, 0xB, 0xC]);
        for len in 0..control.len() {
            assert!(read_member(&control[..len], &primary, 0).is_none(), "a member cut at {len}");
        }
        assert!(read_member(&control, &primary[..4], 0).is_none(), "a blob past its buffer");
        assert!(read_member(&control, &primary, usize::MAX).is_none());
    }
}
