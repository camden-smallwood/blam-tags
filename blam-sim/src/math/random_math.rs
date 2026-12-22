//! The games' linear congruential generator, and the ways each turns a state
//! into a number. The maps are kept apart: they differ in which bits they take
//! and whether they divide or multiply, and so in the last bit of what comes
//! out.

use blam_tags::math::real_math::{checked_unit, cross};

/// One step of the generator every game uses.
pub fn lcg_step(state: u32) -> u32 {
    state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223)
}

/// The state's high 16 bits.
pub fn high_bits(state: u32) -> u32 {
    state >> 16
}

/// The high 16 bits over 65536: `[0, 1)`.
pub fn high16_over_65536(state: u32) -> f32 {
    high_bits(state) as f32 / 65_536.0
}

/// The high 16 bits over 65535: `[0, 1]`.
pub fn high16_over_65535(state: u32) -> f32 {
    high_bits(state) as f32 / 65_535.0
}

/// The high 16 bits times the `f32` nearest 1/65535: `[0, 1]`, but rounded
/// as a product rather than a quotient.
pub fn high16_times_inverse_65535(state: u32) -> f32 {
    high_bits(state) as f32 * 1.525_902_2e-5
}

/// The high 24 bits over 2^24: `[0, 1)`.
pub fn high24_over_2_24(state: u32) -> f32 {
    (state >> 8) as f32 / 16_777_216.0
}

/// A stand-in for `real_random`, new each frame and each call site: `time`'s
/// bits and `salt` hashed, then [`high24_over_2_24`]. Not a game generator;
/// the shield and Reach's composite use it for draws that change every frame.
pub fn hashed_real(time: f32, salt: u32) -> f32 {
    let mut bits = time.to_bits() ^ salt.wrapping_mul(0x9E37_79B9);
    bits ^= bits >> 16;
    bits = bits.wrapping_mul(0x7FEB_352D);
    bits ^= bits >> 15;
    bits = bits.wrapping_mul(0x846C_A68B);
    bits ^= bits >> 16;
    high24_over_2_24(bits)
}

/// The seeds of the `index`th strip or tracer: the generator seeded by a hash
/// of `index`, stepped once for each seed, each read by [`high24_over_2_24`].
pub fn indexed_seeds<const N: usize>(index: usize) -> [f32; N] {
    let mut random = (index as u32).wrapping_mul(2_654_435_761) | 1;
    std::array::from_fn(|_| {
        random = lcg_step(random);
        high24_over_2_24(random)
    })
}

/// `real_internal_random_range`'s generator, seeded so a preview repeats. One
/// for the games from Halo 2 on; Halo CE's draws are
/// [`CeRandom`](crate::math::random_math_halo1::CeRandom)'s.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Random(pub u32);

impl Random {
    /// A generator of its own for whatever `parts` name (a placement, an
    /// attachment, a marker): the same numbers in the same order start the same
    /// one, any other an unrelated one. The game draws these seeds from its
    /// global generator, whose state at that moment nobody can know.
    pub fn seeded(parts: &[u32]) -> Self {
        let mut state = 0x9E37_79B9u32;
        for part in parts {
            state = (state ^ part).wrapping_mul(0x7FEB_352D);
            state ^= state >> 15;
            state = state.wrapping_mul(0x846C_A68B);
            state ^= state >> 16;
        }
        Self(state)
    }

    /// The next state's high 16 bits over 65535: `[0, 1]`.
    pub fn unit(&mut self) -> f32 {
        self.0 = lcg_step(self.0);
        high16_over_65535(self.0)
    }

    /// [`Self::unit`], as the readers of levels, fog and decorators call it.
    #[allow(clippy::should_implement_trait, reason = "the engine generator's step, not an iterator")]
    pub fn next(&mut self) -> f32 {
        self.unit()
    }

    /// `_random`: the next state's high 16 bits, which [`Self::unit`] scales.
    pub fn bits(&mut self) -> u32 {
        self.0 = lcg_step(self.0);
        high_bits(self.0)
    }

    pub fn range(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.unit()
    }

    /// Halo 3's `_real_random_range`: the next state's high 16 bits *times*
    /// the `f32` nearest 1/65535, then `· (high − low) + low` — not
    /// [`Self::range`]'s quotient, which differs in the last bit.
    pub fn real_random_range(&mut self, low: f32, high: f32) -> f32 {
        self.0 = lcg_step(self.0);
        high16_times_inverse_65535(self.0) * (high - low) + low
    }

    /// `_random_boolean`: bit 31 of the next state.
    pub fn random_boolean(&mut self) -> bool {
        self.0 = lcg_step(self.0);
        self.0 & 0x8000_0000 != 0
    }

    /// `_random_range` for integers: `low + ((high − low) · high16) >> 16`.
    pub fn random_range(&mut self, low: i16, high: i16) -> i16 {
        self.0 = lcg_step(self.0);
        (i32::from(low) + (((i32::from(high) - i32::from(low)) * high_bits(self.0) as i32) >> 16)) as i16
    }

    /// Halo CE's and Halo 2's `random_boolean`: true when the next state,
    /// read as signed, is not negative (bit 31 clear) — the opposite sense of
    /// [`Self::random_boolean`]'s Halo 3 reading.
    pub fn non_negative(&mut self) -> bool {
        self.0 = lcg_step(self.0);
        (self.0 as i32) >= 0
    }

    /// Steps past `count` draws whose values are not used.
    pub fn skip(&mut self, count: usize) {
        for _ in 0..count {
            self.0 = lcg_step(self.0);
        }
    }

    /// One of `count` things, evenly: the next state's high 16 bits times
    /// `count`, shifted down 16, in `[0, count)`. 0 for none.
    pub fn index(&mut self, count: usize) -> usize {
        ((count as u64 * u64::from(self.bits())) >> 16) as usize
    }

    /// A direction picked evenly over the sphere ([`random_direction3d`]).
    pub fn direction(&mut self) -> [f32; 3] {
        random_direction3d(|| self.unit())
    }

    /// A direction up to `angle` off `forward` (a unit vector), any way round
    /// it: how far off is one draw, which way round the next, both even
    /// (`random_vector3d_in_cone`). With an `angle` of 0 it is `forward`, and
    /// both numbers are drawn all the same.
    pub fn in_cone(&mut self, forward: [f32; 3], angle: f32) -> [f32; 3] {
        let (sin, cos) = (angle * self.unit()).sin_cos();
        let (turn_sin, turn_cos) = (self.unit() * std::f32::consts::TAU).sin_cos();
        let side = checked_unit(cross(forward, [0.0, 0.0, 1.0])).unwrap_or([0.0, 1.0, 0.0]);
        let lift = cross(side, forward);
        std::array::from_fn(|axis| forward[axis] * cos + (side[axis] * turn_cos + lift[axis] * turn_sin) * sin)
    }
}

/// `random_direction3d`: a direction picked evenly over the sphere from two of
/// `next`'s draws in `0..1`, a height and then a turn. `-1 + 2n` and `2n - 1`
/// (and `0 + τn` and `nτ`) round alike, so every game's draws go through it.
pub fn random_direction3d(mut next: impl FnMut() -> f32) -> [f32; 3] {
    let z = next() * 2.0 - 1.0;
    let (sin, cos) = (next() * std::f32::consts::TAU).sin_cos();
    let flat = (1.0 - z * z).max(0.0).sqrt();
    [flat * cos, flat * sin, z]
}

#[cfg(test)]
mod tests {
    use crate::math::random_math::*;

    #[test]
    fn hashed_real_moves_with_time_and_call() {
        let a = hashed_real(1.0, 0);
        assert!((0.0..1.0).contains(&a));
        assert_ne!(a, hashed_real(1.0, 1));
        assert_ne!(a, hashed_real(2.0, 0));
    }

    /// The shared sphere draw gives the bits each game's own spelling gave:
    /// `range(-1, 1)` and `range(0, τ)` against `2n - 1` and `nτ`.
    #[test]
    fn a_random_direction_rounds_as_the_ranges_did() {
        for seed in 0..4096 {
            let (mut shared, mut ranged) = (Random(seed), Random(seed));
            let z = ranged.range(-1.0, 1.0);
            let around = ranged.range(0.0, std::f32::consts::TAU);
            let ring = (1.0 - z * z).max(0.0).sqrt();
            let expected = [ring * around.cos(), ring * around.sin(), z];
            assert_eq!(shared.direction().map(f32::to_bits), expected.map(f32::to_bits), "seed {seed}");
        }
    }

    /// Whatever its width, a cone's directions are unit and inside it, straight
    /// up too, where the cross with the world's up gives no side.
    #[test]
    fn a_cone_holds_its_directions() {
        for forward in [[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [0.6, 0.0, 0.8]] {
            let mut random = Random::seeded(&[1, 2, 3]);
            for _ in 0..200 {
                let to: [f32; 3] = random.in_cone(forward, 0.4);
                let along: f32 = (0..3).map(|axis| to[axis] * forward[axis]).sum();
                let length: f32 = to.iter().map(|axis| axis * axis).sum::<f32>().sqrt();
                assert!((length - 1.0).abs() < 1e-4, "{to:?}");
                assert!(along >= 0.4f32.cos() - 1e-4, "{to:?} around {forward:?}");
            }
            assert_eq!(random.in_cone(forward, 0.0), forward);
        }
    }

    /// Neighbors get unrelated numbers, and the order of the parts counts.
    #[test]
    fn seeds_of_neighbors_do_not_meet() {
        let mut seen = std::collections::HashSet::new();
        for placement in 0..64 {
            for attachment in 0..16 {
                assert!(seen.insert(Random::seeded(&[placement, attachment, 0]).0));
            }
        }
        assert_ne!(Random::seeded(&[1, 2]), Random::seeded(&[2, 1]));
        for seed in 0..2000 {
            assert!(Random(seed).index(3) < 3);
        }
        assert_eq!(Random(5).index(0), 0);
    }

    #[test]
    fn the_generator_steps_as_the_games_do() {
        assert_eq!(lcg_step(0), 1_013_904_223);
        assert_eq!(lcg_step(1), 1_015_568_748);
        assert_eq!(lcg_step(u32::MAX), 1_012_239_698);
    }

    #[test]
    fn each_map_keeps_its_bits_at_the_ends() {
        assert_eq!(
            high16_over_65536(0xFFFF_FFFF).to_bits(),
            (65_535.0f32 / 65_536.0).to_bits()
        );
        assert_eq!(high16_over_65535(0xFFFF_FFFF), 1.0);
        assert_eq!(
            high24_over_2_24(0xFFFF_FFFF).to_bits(),
            (16_777_215.0f32 / 16_777_216.0).to_bits()
        );
        assert_eq!(high24_over_2_24(0), 0.0);
        for map in [
            high16_over_65536,
            high16_over_65535,
            high16_times_inverse_65535,
        ] {
            assert_eq!(map(0), 0.0);
            assert_eq!(
                map(0xFFFF),
                0.0,
                "the low 16 bits never reach the 16-bit maps"
            );
        }
    }

    /// Maps that look alike give different bits, which is why they are kept.
    #[test]
    fn maps_that_look_alike_disagree() {
        let differs = (0..=u16::MAX)
            .map(|high| u32::from(high) << 16)
            .find(|&state| {
                high16_over_65535(state).to_bits() != high16_times_inverse_65535(state).to_bits()
            });
        assert!(
            differs.is_some(),
            "dividing by 65535 and multiplying by its inverse part somewhere"
        );
        assert_ne!(
            high16_over_65536(0x8000_0000),
            high16_over_65535(0x8000_0000)
        );
        assert_ne!(
            high24_over_2_24(0x0000_0100),
            high16_over_65536(0x0000_0100)
        );
    }

    /// Halo 3's decal draws (`0x1801C0380`): the real map multiplies by the
    /// rounded 1/65535 and the boolean is bit 31 of the new state.
    #[test]
    fn halo3_real_and_boolean_maps() {
        let mut random = Random(12345);
        let state = lcg_step(12345);
        let real = random.real_random_range(2.0, 5.0);
        assert_eq!(real.to_bits(), ((state >> 16) as f32 * 1.525_902_2e-5 * 3.0 + 2.0).to_bits());
        let mut random = Random(state);
        assert_eq!(random.random_boolean(), lcg_step(state) & 0x8000_0000 != 0);
        let mut random = Random(7);
        assert_eq!(random.random_range(0, 10), ((10 * (lcg_step(7) >> 16)) >> 16) as i16);
        let mut skipped = Random(7);
        skipped.skip(3);
        assert_eq!(skipped.0, lcg_step(lcg_step(lcg_step(7))));
    }
}
