//! Storage shared by the particle and corner vertex programs.

use crate::render_methods::render_method_submit::StorageData;

use super::effect_feed::{CornerRecord, ParticleCornerDetail, ParticleRecord};

/// The particle base, in records, and the shared buffer. Each vertex program
/// addresses its array in units of its own stride. Corners live at zero;
/// particles start at the first particle-aligned byte after the corners.
pub(super) fn packed_storage_with_details(
    corners: &[CornerRecord],
    particles: &[ParticleRecord],
    details: &[ParticleCornerDetail],
) -> Option<(u32, u32, StorageData)> {
    let corners: &[u8] = bytemuck::cast_slice(corners);
    let particles: &[u8] = bytemuck::cast_slice(particles);
    let details: &[u8] = bytemuck::cast_slice(details);
    let stride = size_of::<ParticleRecord>();
    let first = corners.len().div_ceil(stride);
    let first_record = u32::try_from(first).ok()?;
    let first_byte = first.checked_mul(stride)?;
    let detail_byte = first_byte.checked_add(particles.len())?;
    let detail_word = u32::try_from(detail_byte / 4).ok()?;
    let mut bytes = Vec::with_capacity(detail_byte.checked_add(details.len())?);
    bytes.extend_from_slice(corners);
    bytes.resize(first_byte, 0);
    bytes.extend_from_slice(particles);
    bytes.extend_from_slice(details);
    Some((first_record, detail_word, StorageData::new(bytes.into())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_vertex_programs_index_the_same_allocation() {
        let corner = CornerRecord { position: [1.0, 2.0, 3.0], ..CornerRecord::default() };
        let particle = ParticleRecord { center: [4.0, 5.0, 6.0], ..ParticleRecord::default() };
        let (base, _, storage) = packed_storage_with_details(&[corner; 3], &[particle], &[]).expect("the ranges fit");
        assert_eq!(base, 2);
        let first_particle = 2 * size_of::<ParticleRecord>();
        assert_eq!(&storage.bytes[..size_of::<CornerRecord>()], bytemuck::bytes_of(&corner));
        assert_eq!(&storage.bytes[3 * size_of::<CornerRecord>()..first_particle], &[0; 16]);
        assert_eq!(&storage.bytes[first_particle..], bytemuck::bytes_of(&particle));
    }

    #[test]
    fn explicit_particle_attributes_follow_both_record_arrays() {
        let detail = ParticleCornerDetail {
            next_sprite: [0.25, 0.75], billboard: [1.0, 0.0], lean: [[1.0; 3], [2.0; 3]],
            normal: [0.0, 0.0, 1.0], add: [0.0; 3], frame_blend: 0.25,
        };
        let (particle_base, detail_word, storage) =
            packed_storage_with_details(&[CornerRecord::default()], &[ParticleRecord::default()], &[detail]).expect("valid sizes");
        assert_eq!(particle_base, 1);
        assert_eq!(detail_word, 40);
        assert_eq!(size_of::<ParticleCornerDetail>(), 68);
        assert_eq!(&storage.bytes[detail_word as usize * 4..], bytemuck::bytes_of(&detail));
    }
}
