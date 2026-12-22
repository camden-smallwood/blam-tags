//! What Halo 4's particle update adds to each emitter over Reach's.

use blam_tags::TagStruct;

use crate::effects::particles::property::{ParticleProperty, ParticleState};

/// What Halo 4's and Halo 2 Anniversary's `particle_update.fx` adds over
/// Reach's: its system's `particles live forever` and `disable velocity`, its
/// size scale, and the emitter's scale x and y and alpha white point.
#[derive(Debug, Clone)]
pub struct EmitterTerms {
    pub live_forever: bool,
    pub disable_velocity: bool,
    /// `m_scaleMultiplier`: `c_particle_system::GetSizeScale` (X 0x834ED3A8),
    /// which `c_particle_emitter_gpu::SetMaterialUpdateState` (X 0x82A7F570)
    /// hands the update as vertex constant 37's w: the effect's `global size
    /// scale` times the system's `size scale`.
    pub size_scale: f32,
    pub scale: Option<[ParticleProperty; 2]>,
    pub white_point: Option<ParticleProperty>,
}

impl EmitterTerms {
    /// Seconds a particle that lives forever lives (Sapien 0x140C65A70).
    pub const FOREVER: f32 = 10_000.0;

    /// The emitter adds these to its seed allocation in block order.
    pub(crate) fn read(emitter: TagStruct<'_>, live_forever: bool, disable_velocity: bool, size_scale: f32) -> Self {
        let property = |name: &str| {
            let mut property = ParticleProperty::unallocated(emitter.descend(name)?)?.one_where_empty();
            property.only_states(0x0FFF_FFFF);
            Some(property)
        };
        Self {
            live_forever,
            disable_velocity,
            size_scale,
            scale: property("particle scale x").zip(property("particle scale y")).map(|(x, y)| [x, y]),
            white_point: property("particle alpha white point"),
        }
    }

    /// `liveForever`: the age comes round, and from just short of 1 back to 0.
    pub fn age(&self, age: f32) -> f32 {
        if !self.live_forever {
            return age;
        }
        let age = age.fract();
        if age > 0.99 { 0.0 } else { age }
    }

    /// The step a frame of `dt` moves a particle along its velocity.
    pub fn travel(&self, dt: f32) -> f32 {
        if self.disable_velocity { 0.0 } else { dt * self.size_scale }
    }

    /// `m_size`'s and `m_aspect`'s factors: scale y and the size scale, and
    /// scale x over scale y.
    pub fn size_and_aspect(&self, state: &ParticleState) -> [f32; 2] {
        let [x, y] = self.scale.as_ref().map_or([1.0; 2], |[x, y]| [x.scalar(state), y.scalar(state)]);
        let aspect = if y != 0.0 { x / y } else { 1.0 };
        [y * self.size_scale, aspect]
    }

    /// The alpha white point, where the emitter names one.
    pub fn white_point(&self) -> Option<&ParticleProperty> {
        self.white_point.as_ref()
    }

    /// `c_particle_emitter::spawn_particle` (X 0x82A74FC8) scales the place
    /// `initialize_particle` gave a new particle by the system's `GetSizeScale`
    /// before the emitter's matrix takes it.
    pub fn spawn_scale(&self) -> f32 {
        self.size_scale
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Terms of their own, with no scale or white point.
    fn terms(live_forever: bool, disable_velocity: bool, size_scale: f32) -> EmitterTerms {
        EmitterTerms { live_forever, disable_velocity, size_scale, scale: None, white_point: None }
    }

    /// `liveForever` brings the age round, and from past 0.99 back to 0; without
    /// it the age runs on to death.
    #[test]
    fn a_particle_that_lives_forever_comes_round() {
        let forever = terms(true, false, 1.0);
        assert!((forever.age(1.25) - 0.25).abs() < 1e-6);
        assert_eq!(forever.age(0.995), 0.0);
        assert_eq!(forever.age(0.5), 0.5);
        assert_eq!(terms(false, false, 1.0).age(1.25), 1.25);
    }

    /// `disableVelocity` holds it in place; otherwise the size scale multiplies
    /// the step.
    #[test]
    fn velocity_moves_by_the_size_scale_unless_disabled() {
        assert_eq!(terms(false, true, 2.0).travel(0.5), 0.0);
        assert_eq!(terms(false, false, 2.0).travel(0.5), 1.0);
    }

    /// Scale y and the size scale go into the size, scale x over scale y into
    /// the aspect; with neither the size scale alone.
    #[test]
    fn scale_x_and_y_bake_into_size_and_aspect() {
        let base = ParticleState::default();
        assert_eq!(terms(false, false, 3.0).size_and_aspect(&base), [3.0, 1.0]);
        let constant = |value: f32| ParticleProperty::fixed(value).expect("a constant");
        let scaled = EmitterTerms { scale: Some([constant(2.0), constant(0.5)]), ..terms(false, false, 1.0) };
        assert_eq!(scaled.size_and_aspect(&base), [0.5, 4.0]);
    }
}
