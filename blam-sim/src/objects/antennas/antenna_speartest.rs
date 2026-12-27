//! The antennas of the 1999 Halo CE ("Speartest"), from `blambeta.exe`: the
//! chain (0x442E70) and how it fades with the distance (0x443430).
//!
//! Past the `lod distance` the game has lines in place of the sprites; in every
//! tag of the kit their color is transparent.

use blam_tags::TagStruct;
use blam_tags::math::real_math::{minus, nonzero_unit, plus, scaled};

use super::antenna_halo1::Chain;
use super::{AntennaDefinition, aimed};
use crate::math::random_math_halo1::CeRandom;

/// World units a tick, each tick, at a mass of 1.
const WEIGHT: f32 = 0.12;
/// What the wind has besides its own, at the most, which is all of it where
/// there is no weather.
const BREATH: [f32; 3] = [0.01, 0.01, 0.005];

/// What moves the points of an antenna: the tag's own coefficients times those
/// of each vertex.
#[derive(Debug, Clone, PartialEq)]
pub struct ChainForces {
    lod_distance: f32,
    points: Vec<PointForces>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct PointForces {
    pull: f32,
    damping: f32,
    wind: f32,
    mass: f32,
    length: f32,
}

impl ChainForces {
    pub(super) fn read(root: &TagStruct<'_>) -> Self {
        let points = root.elements("vertices").iter().map(|vertex| {
            let both = |name: &str| root.real(name) * vertex.real(name);
            PointForces {
                pull: both("spring strength coefficient"),
                damping: both("spring damping coefficient"),
                wind: both("wind coefficient"),
                mass: both("mass coefficient"),
                length: vertex.real("length"),
            }
        }).collect();
        Self { lod_distance: root.real("lod distance"), points }
    }

    /// What is left of the sprites from `distance` away.
    pub(super) fn left(&self, distance: f32) -> f32 {
        if self.lod_distance > 0.0 { (1.0 - distance / self.lod_distance).clamp(0.0, 1.0) } else { 0.0 }
    }
}

impl Chain {
    pub(super) fn step_speartest(&mut self, def: &AntennaDefinition, forces: &ChainForces, marker: [f32; 3], forward: [f32; 3], ticks: f32) {
        let random = self.random.get_or_insert_with(|| CeRandom::for_slot(0));
        let breath = BREATH.map(|most| random.range(0.0, most));
        self.follow(marker);
        let (mut before, mut rest) = (marker, marker);
        let mut along = forward;
        for (index, (place, velocity)) in self.places.iter_mut().zip(&mut self.velocities).enumerate() {
            // The last point goes by the last vertex.
            let at = index.min(def.vertices.len().saturating_sub(1));
            let (Some(own), Some(vertex)) = (forces.points.get(at), def.vertices.get(at)) else { return };
            let old = *place;
            if index == 0 {
                *place = marker;
            } else {
                let mut moved = plus(plus(old, scaled(*velocity, 1.0 - own.damping)), scaled(breath, own.wind));
                moved[2] -= own.mass * WEIGHT;
                let held = nonzero_unit(minus(moved, before)).map_or(rest, |unit| plus(before, scaled(unit, own.length)));
                *place = plus(scaled(held, 1.0 - own.pull), scaled(rest, own.pull));
                along = nonzero_unit(minus(*place, before)).unwrap_or(along);
            }
            rest = plus(*place, aimed(vertex.offset, along));
            before = *place;
            *velocity = scaled(minus(*place, old), ticks.recip());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blam_tags::math::real_math::length;
    use crate::objects::antennas::tests::halo2_antenna;

    #[test]
    fn a_chain_droops_by_its_mass_and_comes_to_rest() {
        let def = halo2_antenna();
        let point = |mass| PointForces { pull: 0.7, damping: 0.7, wind: 0.0, mass, length: length(def.vertices[0].offset) };
        let settle = |mass| {
            let forces = ChainForces { lod_distance: 5.0, points: vec![point(mass); def.vertices.len()] };
            let mut chain = Chain::default();
            chain.reset([0.0; 3], [1.0, 0.0, 0.0], &def.vertices);
            for _ in 0..200 {
                chain.step_speartest(&def, &forces, [0.0; 3], [1.0, 0.0, 0.0], 1.0);
            }
            let before = chain.points().to_vec();
            chain.step_speartest(&def, &forces, [0.0; 3], [1.0, 0.0, 0.0], 1.0);
            let moved = length(minus(*chain.points().last().expect("a tip"), *before.last().expect("a tip")));
            assert!(moved < 1e-3, "it still moves by {moved}");
            chain.points().last().expect("a tip")[2]
        };
        assert!(settle(0.3) < settle(0.0) - 1e-3, "weight pulls it down");
    }

    #[test]
    fn it_fades_with_the_distance() {
        let forces = ChainForces { lod_distance: 5.0, points: Vec::new() };
        assert_eq!([0.0, 2.5, 5.0, 9.0].map(|away| forces.left(away)), [1.0, 0.5, 0.0, 0.0]);
    }
}
