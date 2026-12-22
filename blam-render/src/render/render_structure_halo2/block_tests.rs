use super::*;

#[test]
fn a_bucket_replaces_only_the_section_channels_it_has() {
    let mut vertex = [0u8; 32];
    let original = [0.25f32; 8].map(f32::to_le_bytes);
    vertex.copy_from_slice(original.as_flattened());
    let color = [0.75, -0.0, 1.0];
    let incident = [-0.25, 2.0, -1.0];
    let mut words = [0u16; 12];
    for (out, value) in words.chunks_exact_mut(2).zip(color.into_iter().chain(incident)) {
        let bits = f32::to_bits(value);
        out.copy_from_slice(&[bits as u16, (bits >> 16) as u16]);
    }

    apply_bucket(&mut vertex, &words, true, false);
    assert_eq!(&vertex[..20], &original.as_flattened()[..20]);
    assert_eq!(&vertex[20..], color.map(f32::to_le_bytes).as_flattened());

    apply_bucket(&mut vertex, &words, false, true);
    assert_eq!(&vertex[..8], &original.as_flattened()[..8]);
    assert_eq!(&vertex[8..20], incident.map(f32::to_le_bytes).as_flattened());
    assert_eq!(&vertex[20..], color.map(f32::to_le_bytes).as_flattened());
}

#[test]
fn transparent_plane_keys_distinguish_clusters_and_definitions() {
    assert_eq!(plane_key(7, 11, false), Some((7, 22)));
    assert_eq!(plane_key(7, 11, true), Some((7, 23)));
    assert_eq!(plane_key(7, 16_383, true), Some((7, 32_767)));
    assert_eq!(plane_key(7, 16_384, false), None);
}
