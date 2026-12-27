//! Halo CE and Halo 2 antenna link physics.

/// What `antenna_render_proper` measures an antenna's `falloff pixels` and
/// `cutoff pixels` against: a constant (`flt_A2AFDC` in MCC tag_test), not
/// the antenna's size on screen, so its fade,
/// `(100 - cutoff) / (falloff - cutoff)`, is the same at any distance.
pub const ANTENNA_FADE_PIXELS: f32 = 100.0;

use blam_tags::math::real_math::{length, minus, nonzero_unit, plus, scaled};
use crate::effects::surroundings::Surroundings;
use crate::math::random_math_halo1::CeRandom;
use super::{AntennaDefinition, AntennaVertex, aimed, rest_chain};
use super::spring::{TELEPORT, step_point};

#[derive(Default)]
pub(super) struct Chain {
    attach: [f32; 3],
    pub(super) places: Vec<[f32; 3]>,
    pub(super) velocities: Vec<[f32; 3]>,
    /// The 1999 build's breath of wind.
    pub(super) random: Option<CeRandom>,
}

impl Chain {
    pub(super) fn is_empty(&self) -> bool {
        self.places.is_empty()
    }

    pub(super) fn reset(&mut self, marker: [f32; 3], forward: [f32; 3], vertices: &[AntennaVertex]) {
        self.attach = marker;
        rest_chain(marker, forward, vertices, &mut self.places);
        self.velocities.clear();
        self.velocities.resize(self.places.len(), [0.0; 3]);
    }

    pub(super) fn points(&self) -> &[[f32; 3]] {
        &self.places
    }

    /// A jump of the marker carries the chain with it.
    pub(super) fn follow(&mut self, marker: [f32; 3]) {
        let jump = minus(marker, self.attach);
        if jump.iter().any(|axis| axis.abs() > TELEPORT) {
            for place in &mut self.places {
                *place = plus(*place, jump);
            }
        }
        self.attach = marker;
    }

    /// 0x734E30, Halo 2's 0xA66FA0 the same: pin the first point, then move, constrain and spring each
    /// endpoint in order. The spring coefficient uses the endpoint's row,
    /// with the final endpoint reusing the last row.
    pub(super) fn step(&mut self, def: &AntennaDefinition, marker: [f32; 3], mut forward: [f32; 3], around: &dyn Surroundings, time: f64, dt: f32) {
        let Some(spring) = &def.spring else { return };
        self.follow(marker);
        self.places[0] = marker;
        for (index, vertex) in def.vertices.iter().enumerate() {
            let from = self.places[index];
            let old = self.places[index + 1];
            let velocity = &mut self.velocities[index + 1];
            let rest = aimed(vertex.offset, forward);
            let mut place = old;
            if let Some(physics) = &spring.physics {
                step_point(physics, &mut place, velocity, around, def.constants, time, dt);
            }
            let constrained = nonzero_unit(minus(place, from)).map_or(rest, |unit| scaled(unit, length(rest)));
            let pull = spring.strength * def.vertices.get(index + 1).unwrap_or(vertex).strength;
            let link = plus(scaled(constrained, 1.0 - pull), scaled(rest, pull));
            place = plus(from, link);
            self.places[index + 1] = place;
            *velocity = scaled(minus(place, old), dt.recip());
            forward = nonzero_unit(link).unwrap_or(forward);
        }
    }
}
