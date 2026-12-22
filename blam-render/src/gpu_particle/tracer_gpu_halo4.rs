//! Packed profile state for Halo 4 and H2A's tracer vertex shader.

use blam_sim::effects::tracers_halo4::ProfileState;

use crate::gpu_particle::common_gpu::{pack_argb8, pack_half2, pack_ushort2n};

/// `RawTracerProfileState`'s sixteen words (`tracer_parameters.fxh`).
pub(crate) fn pack_profile(profile: &ProfileState) -> [u32; 16] {
    let [x, y, z] = profile.position.map(f32::to_bits);
    let [vx, vy, vz] = profile.velocity;
    let [r0, r1, r2, r3] = profile.random;
    [
        x,
        y,
        z,
        profile.age.to_bits(),
        pack_half2(vx, vy),
        pack_half2(vz, profile.initial_alpha),
        pack_ushort2n(r0, r1),
        pack_ushort2n(r2, r3),
        pack_half2(profile.size, profile.intensity),
        pack_half2(profile.offset[0], profile.offset[1]),
        pack_ushort2n(profile.rotation, profile.black_point),
        pack_ushort2n(profile.palette, profile.percentile),
        pack_half2(profile.length, profile.lifespan),
        pack_argb8(profile.color),
        pack_argb8(profile.initial_color),
        0,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `RawTracerProfileState`: position and age as they are, velocity and
    /// initial alpha, size and intensity, offset, length and lifespan as
    /// halves, random, rotation, black point, palette and place as
    /// truncated ushorts, the colours as ARGB8.
    #[test]
    fn a_profile_packs_as_the_card_reads_it() {
        let profile = ProfileState {
            position: [1.0, 2.0, 3.0],
            age: 0.5,
            velocity: [0.0, 0.0, 2.0],
            initial_alpha: 1.0,
            random: [1.0, 0.0, 0.5, 0.0],
            size: 0.5,
            intensity: 2.0,
            rotation: 0.25,
            palette: 0.5,
            percentile: 1.0,
            length: 3.0,
            lifespan: 2.0,
            color: [1.0, 0.0, 0.0, 0.5],
            initial_color: [1.0, 1.0, 1.0, 0.0],
            ..Default::default()
        };
        let words = pack_profile(&profile);
        assert_eq!(words[..4], [1.0f32, 2.0, 3.0, 0.5].map(f32::to_bits));
        assert_eq!(
            words[5],
            0x4000 | (0x3C00 << 16),
            "velocity z 2, initial alpha 1"
        );
        assert_eq!(words[6], 65535);
        assert_eq!(words[7], 32767);
        assert_eq!(words[8], 0x3800 | (0x4000 << 16), "size 0.5, intensity 2");
        assert_eq!(words[10] & 0xFFFF, 16383, "a quarter turn");
        assert_eq!(words[11] >> 16, 65535, "the last profile's place");
        assert_eq!(words[12], 0x4200 | (0x4000 << 16), "length 3, lifespan 2");
        assert_eq!(words[13], (127 << 24) | (255 << 16));
        assert_eq!(words[14], 0x00FF_FFFF, "white at an exponent of 0");
        let other = pack_profile(&ProfileState {
            rotation: 0.5,
            ..profile
        });
        assert_ne!(other[10], words[10]);
    }
}
