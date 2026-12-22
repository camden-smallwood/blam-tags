//! Halo 4's light volumes a frame at a time: `light_volume_update.fx`'s
//! outputs worked out over the shared layout ([`VolumeLayout`]), each
//! profile's state as `light_volume_main` writes it, before the packing the
//! card reads (blam-render `gpu_particle::light_volume_gpu_halo4`).

use super::light_volume_definitions::{ProfileCache, ProfileValues};
use super::{Gen3VolumeDefinition, Gen3VolumeInput, SEEDS, VolumeLayout, percentile};
use crate::effects::effect_world::CarriedNow;
use crate::render::render_view::View;

/// `light_volume_state_input_enum`'s order, the order of
/// `LightVolumeOverallState.inputs`; `allocate_random_seed` leaves nothing
/// reading `random`.
pub const H4_STATE_ORDER: [Gen3VolumeInput; 10] = [
    Gen3VolumeInput::Percentile,
    Gen3VolumeInput::GameTime,
    Gen3VolumeInput::Age,
    Gen3VolumeInput::Random,
    Gen3VolumeInput::Seed(0),
    Gen3VolumeInput::Seed(1),
    Gen3VolumeInput::Lod,
    Gen3VolumeInput::EffectA,
    Gen3VolumeInput::EffectB,
    Gen3VolumeInput::Invalid,
];

/// `ProfileMemexportedState`, as `light_volume_main` writes it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct H4ProfileState {
    pub position: [f32; 3],
    pub percentile: f32,
    /// Unclamped; the packing saturates it.
    pub color: [f32; 4],
    pub thickness: f32,
    pub intensity: f32,
}

/// One Halo 4 volume's frame: `LightVolumeOverallState` and its profiles'
/// states, in row order.
#[derive(Debug, Clone)]
pub struct VolumeFrame {
    pub appearance: f32,
    pub brightness_ratio: f32,
    pub offset: f32,
    /// `numProfiles`: `length × density`, whole or not.
    pub profiles: f32,
    /// `profileDistance`.
    pub distance: f32,
    /// `profileLength`.
    pub side_length: f32,
    pub origin: [f32; 3],
    pub direction: [f32; 3],
    pub inputs: [f32; 10],
    pub states: Vec<H4ProfileState>,
}

impl Gen3VolumeDefinition {
    pub(super) fn frame(
        &self,
        now: &CarriedNow<'_>,
        progress: Option<f32>,
        seeds: [f32; SEEDS],
        view: &View,
    ) -> Option<VolumeFrame> {
        let VolumeLayout {
            mut state,
            origin,
            direction,
            count,
            profiles,
            distance,
            offset,
            side_length,
        } = self.layout(now, progress, seeds, view)?;
        if count <= 0 {
            return None;
        }
        // `inputs[]`: every state but the profile's own place, which the
        // update reads from the profile.
        let inputs = H4_STATE_ORDER.map(|input| match input {
            Gen3VolumeInput::Percentile => 0.0,
            other => other.of(&state),
        });
        let mut cache = ProfileCache::default();
        let baked = self.precompiled.as_deref();
        let rows = baked.map_or(count, |rows| rows.len() as i32);
        let states = (0..rows)
            .map(|index| {
                state.percentile = percentile(index, profiles);
                let along = offset + distance * index as f32;
                let position: [f32; 3] =
                    std::array::from_fn(|axis| origin[axis] + direction[axis] * along);
                let profile = match baked {
                    Some(rows) => {
                        let (color, thickness) = rows[index as usize];
                        ProfileValues { color, thickness, alpha: 1.0, intensity: 1.0 }
                    }
                    None => self.profile(index, &state, &mut cache),
                };
                let [red, green, blue] = profile.color;
                H4ProfileState {
                    position,
                    percentile: state.percentile,
                    color: [red, green, blue, profile.alpha],
                    thickness: profile.thickness,
                    intensity: profile.intensity,
                }
            })
            .collect();
        Some(VolumeFrame {
            appearance: self.appearance as f32,
            brightness_ratio: if self.game == blam_tags::game::GameId::HaloReach { 1.0 } else { self.brightness_ratio },
            offset,
            profiles,
            distance,
            side_length,
            origin,
            direction,
            inputs,
            states,
        })
    }
}
